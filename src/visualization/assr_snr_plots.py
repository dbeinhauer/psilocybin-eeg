"""
Figures for the stage-06 ASSR SNR / condition-contrast grid.

Four figures, each drawn once per grid cell (frequency selection x stimulus window):
the per-source trial courses, the p-value summary, the SNR-versus-reference panel, and
the forest panel the first two are built from. Stage 06b adds the per-participant
trial courses (:func:`plot_participant_courses`).

Extracted from ``scripts/run_assr_snr_grid.py`` so the notebook and the CLI draw the
same figures rather than two implementations of them. Behaviour is unchanged from the
script's originals.
"""

from __future__ import annotations

import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

from src.analysis import assr_trials as at
from src.definitions.constants import AssrEpoch
from src.definitions.fields import ConditionVariants
from src.visualization.iva_quality_plots import participant_sort_key

_logger = logging.getLogger(__name__)

#: The reference rows every figure keeps distinct from the learned ones.
MASK_LABELS = at.MASK_LABELS

#: One colour per condition, shared by every condition figure in the project: the
#: Okabe-Ito blue and vermillion, which stay apart under all three colour-vision
#: deficiencies (simulated OKLab distance >= 0.2) and hold 3:1 contrast on white.
CONDITION_COLORS = {
    ConditionVariants.PLACEBO.value: "#0072B2",
    ConditionVariants.PSILOCYBIN.value: "#D55E00",
}

#: Diverging map between the same two hues through a neutral near-white, for signed maps
#: (TF maps, topographies). Both ends sit at the same OKLab lightness (0.42 -> 0.97 ->
#: 0.42), so neither sign reads as the stronger one.
DIVERGING_CMAP = LinearSegmentedColormap.from_list(
    "okabe_ito_diverging",
    [
        "#015181",
        "#0771B0",
        "#3D93D3",
        "#7FB4E0",
        "#BBD5EB",
        "#F5F5F5",
        "#F0C7B3",
        "#E79870",
        "#D9661D",
        "#AC4B01",
        "#7D3502",
    ],
)


def plot_condition_tf_grid(
    maps: dict[str, np.ndarray],
    notes: dict[str, list[str]],
    conditions: list[str],
    epoch_times: np.ndarray,
    freqs: np.ndarray,
    assr_freq: float,
    title: str,
    save_path: Path | None,
    *,
    show_difference: bool = True,
    dpi: int = 150,
    close: bool = True,
    component_prefix: str = "PC",
    colorbar_label: str = "z vs recording",
) -> plt.Figure:
    """One column per component: each condition's TF map, then their difference.

    The conditions of a column share one symmetric scale, so their intensities
    compare directly; the difference has its own.

    :param maps: condition → ``(K, F, W)``.
    :param notes: condition → per-component panel-title suffix.
    :param conditions: One or two conditions, one row each.
    :param save_path: Output path, its extension picking the format; ``None`` skips
        saving.
    :param show_difference: Add the difference row; ignored for a single condition.
    :param dpi: Resolution of the saved figure.
    :param close: Close the figure once drawn; ``False`` keeps it open for the caller.
    :param component_prefix: Names the columns (``"PC"``, ``"CC"``, ``"IC"``).
    :param colorbar_label: The maps' unit, on every colour bar.
    :return: The figure.
    """
    show_difference = show_difference and len(conditions) == 2
    n_components = maps[conditions[0]].shape[0]
    n_rows = len(conditions) + show_difference
    extent = [epoch_times[0], epoch_times[-1], freqs[0], freqs[-1]]
    fig, axes = plt.subplots(
        n_rows, n_components, figsize=(4.6 * n_components, 3.3 * n_rows), squeeze=False
    )
    for k in range(n_components):
        shared = max(float(np.nanmax(np.abs(maps[c][k]))) for c in conditions)
        panels = [(f"{c}{notes[c][k]}", maps[c][k], shared) for c in conditions]
        if show_difference:
            first, second = conditions
            diff = maps[first][k] - maps[second][k]
            panels.append((f"{first} − {second}", diff, float(np.nanmax(np.abs(diff)))))
        for row, (label, grid, vmax) in enumerate(panels):
            ax = axes[row, k]
            vmax = vmax if vmax > 0 else 1e-12
            im = ax.imshow(
                grid,
                aspect="auto",
                origin="lower",
                extent=extent,
                cmap="RdBu_r",
                vmin=-vmax,
                vmax=vmax,
            )
            ax.axvline(0.0, color="k", ls="--", lw=0.7)
            ax.axvline(AssrEpoch.STIMULUS_DURATION_S, color="k", ls=":", lw=0.7)
            ax.axhline(assr_freq, color="green", ls=":", lw=0.9)
            ax.set_title(f"{component_prefix}{k + 1} — {label}", fontsize=9)
            fig.colorbar(im, ax=ax, shrink=0.85, label=colorbar_label)
            if k == 0:
                ax.set_ylabel("Frequency (Hz)")
            if row == n_rows - 1:
                ax.set_xlabel("Time rel. onset (s)")
    fig.suptitle(title, y=1.0)
    fig.tight_layout()
    if save_path is not None:
        fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
    if close:
        plt.close(fig)
    return fig


def bootstrap_ci(values: np.ndarray, alpha: float, rng) -> tuple[float, float]:
    finite = values[np.isfinite(values)]
    if finite.size < 2:
        return (np.nan, np.nan)
    draws = np.median(
        finite[rng.integers(0, finite.size, size=(10_000, finite.size))], axis=1
    )
    return tuple(np.percentile(draws, [100 * alpha / 2, 100 * (1 - alpha / 2)]))


def forest(ax, rows, alpha, xlabel, title, rng):
    """A minimal forest: (label, per-participant diffs, table row) tuples."""
    medians = [r[2]["median"] for r in rows]
    cis = [bootstrap_ci(r[1], alpha, rng) for r in rows]
    edges = [b for ci in cis for b in ci] + medians
    span = (np.nanmax(edges) - np.nanmin(edges)) or 1.0
    lo, hi = np.nanmin(edges) - 0.18 * span, np.nanmax(edges) + 0.22 * span
    for i, (label, diffs, row) in enumerate(rows):
        y = len(rows) - 1 - i
        sig = row["p"] <= alpha
        colour = "#1B5E20" if sig else "0.45"
        low, high = cis[i]
        ax.plot(
            [low, high], [y, y], color=colour, lw=2.3, solid_capstyle="round", zorder=3
        )
        ax.scatter(
            [row["median"]], [y], s=80, color=colour, edgecolor="white", zorder=4
        )
        ax.text(
            0.99,
            y,
            f"p={row['p']:.3f}",
            transform=ax.get_yaxis_transform(),
            va="center",
            ha="right",
            fontsize=8.5,
            family="monospace",
            fontweight="bold" if sig else "normal",
            color=colour,
        )
    ax.set_xlim(lo, hi)
    ax.axvline(0.0, color="0.3", lw=1.2, zorder=1)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in reversed(rows)])
    ax.set_xlabel(xlabel)
    ax.set_title(title, loc="left", fontsize=11)


def _contrast_box(ax, row, conditions, alpha):
    """The condition-contrast p-value box in a course panel's top-right corner."""
    ax.text(
        0.985,
        0.955,
        f"{conditions[0]} > {conditions[1]}\np = {row['p']:.3f}   {row['same sign']}",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=8.5,
        family="monospace",
        color="0.25" if row["p"] > alpha else "black",
        bbox=dict(
            boxstyle="round,pad=0.3",
            facecolor="white",
            edgecolor="0.75" if row["p"] > alpha else "black",
            alpha=0.85,
        ),
    )


def plot_courses(
    course,
    times,
    window_interval,
    contrast,
    labels,
    conditions,
    alpha,
    title,
    path,
    mask_labels=MASK_LABELS,
    close=True,
    colors=None,
    ncols=None,
):
    """Per-source epoch trial course, both conditions overlaid.

    The line is the mean across participants of each participant's median-over-trials
    course; the band is +/- SEM ACROSS PARTICIPANTS (never across trials, which are
    correlated within a participant). The paradigm's stimulus interval is shaded grey and
    the cell's test window gold, and each panel carries its 4b p-value. Rows named in
    *mask_labels* are titled as references. A ``None`` *path* skips saving;
    ``close=False`` keeps the returned figure open.

    The overlaid series are the keys of *course* named in *conditions*, coloured by
    *colors* (default :data:`CONDITION_COLORS`), so other series — methods, say — can
    be overlaid instead. A ``None`` *contrast* drops the p-value box. *ncols* sets the
    panels per row (default up to 4).
    """
    colors = CONDITION_COLORS if colors is None else colors
    by_source = None if contrast is None else contrast.set_index("source")
    n_src = len(labels)
    ncols = min(4 if ncols is None else ncols, n_src)
    nrows = int(np.ceil(n_src / ncols))
    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(5.1 * ncols, 3.6 * nrows),
        sharex=True,
        sharey=True,
        squeeze=False,
    )
    axflat = axes.flat
    for s, source in enumerate(labels):
        ax = axflat[s]
        ax.axvspan(
            0.0, AssrEpoch.STIMULUS_DURATION_S, color="0.55", alpha=0.10, lw=0, zorder=0
        )
        ax.axvspan(
            window_interval[0],
            window_interval[1],
            color="#B8860B",
            alpha=0.13,
            lw=0,
            zorder=0,
        )
        ax.axhline(0.0, color="0.45", lw=0.8, zorder=1)
        ax.axvline(0.0, color="0.35", lw=0.9, ls="--", zorder=1)
        for cond in conditions:
            vals = course[cond][:, s]  # (P, W)
            centre = np.nanmean(vals, axis=0)
            n = np.sum(~np.isnan(vals), axis=0)
            half = np.nanstd(vals, axis=0, ddof=1) / np.sqrt(np.maximum(n, 1))
            colour = colors.get(cond, "0.3")
            ax.fill_between(
                times,
                centre - half,
                centre + half,
                color=colour,
                alpha=0.18,
                lw=0,
                zorder=2,
            )
            ax.plot(times, centre, color=colour, lw=1.8, zorder=3, label=cond)
        is_ref = source in mask_labels
        ax.set_title(
            f"{source}{'  (reference)' if is_ref else ''}",
            loc="left",
            fontsize=11,
            fontweight="bold" if is_ref else "normal",
        )
        if by_source is not None:
            _contrast_box(ax, by_source.loc[source], conditions, alpha)
        if s + ncols >= n_src:
            ax.set_xlabel("Time from onset (s)")
        if s % ncols == 0:
            ax.set_ylabel("response (a.u.)")
    for j in range(n_src, nrows * ncols):
        axflat[j].axis("off")
    axflat[0].legend(loc="lower right", frameon=True, fontsize=9)
    fig.suptitle(title, y=1.0, fontsize=12.5)
    fig.tight_layout()
    if path is not None:
        fig.savefig(path, dpi=150, bbox_inches="tight")
    if close:
        plt.close(fig)
    return fig


#: Per-participant line identity: ten hues crossed with four dash patterns, so up to
#: 40 participants stay distinct without inventing hues past a validated set.
_PARTICIPANT_HUES = plt.get_cmap("tab10").colors
_PARTICIPANT_DASHES = ("-", "--", ":", "-.")


def _participant_style(index: int) -> dict:
    n_hues = len(_PARTICIPANT_HUES)
    return {
        "color": _PARTICIPANT_HUES[index % n_hues],
        "ls": _PARTICIPANT_DASHES[(index // n_hues) % len(_PARTICIPANT_DASHES)],
    }


def plot_participant_courses(
    course,
    times,
    window_interval,
    labels,
    participants,
    conditions,
    sources,
    title,
    path,
    mask_labels=MASK_LABELS,
    close=True,
    sharey="col",
):
    """Every participant's trial course, one row per condition, one column per source.

    Each thin line is one participant's median-over-trials course (the input to
    :func:`plot_courses`); the bold black line is their mean, the centre line of that
    figure. A participant keeps one colour and dash pattern in every panel, so their
    two conditions can be followed down a column.

    :param course: condition -> ``(participants, len(labels), times)``.
    :param labels: Row names of *course*'s second axis.
    :param participants: Names of *course*'s first axis, in order.
    :param sources: The *labels* drawn, one column each.
    :param sharey: ``"col"`` (default): a source's conditions share a y scale;
        ``"row"``: a condition's sources do, so the sources compare within it.
    :return: The figure (closed unless ``close=False``).
    """
    columns = [labels.index(s) for s in sources]
    order = sorted(
        range(len(participants)), key=lambda p: participant_sort_key(participants[p])
    )
    fig, axes = plt.subplots(
        len(conditions),
        len(sources),
        figsize=(4.8 * len(sources) + 1.6, 3.4 * len(conditions)),
        sharex=True,
        sharey=sharey,
        squeeze=False,
    )
    for r, cond in enumerate(conditions):
        for c, (source, col) in enumerate(zip(sources, columns)):
            ax = axes[r, c]
            ax.axvspan(
                0.0,
                AssrEpoch.STIMULUS_DURATION_S,
                color="0.55",
                alpha=0.10,
                lw=0,
                zorder=0,
            )
            ax.axvspan(*window_interval, color="#B8860B", alpha=0.13, lw=0, zorder=0)
            ax.axhline(0.0, color="0.45", lw=0.8, zorder=1)
            ax.axvline(0.0, color="0.35", lw=0.9, ls="--", zorder=1)
            vals = course[cond][:, col]  # (P, W)
            for rank, p in enumerate(order):
                ax.plot(
                    times,
                    vals[p],
                    lw=0.9,
                    alpha=0.75,
                    zorder=2,
                    label=participants[p],
                    **_participant_style(rank),
                )
            n = int(np.sum(np.any(~np.isnan(vals), axis=-1)))
            ax.plot(
                times,
                np.nanmean(vals, axis=0),
                color="black",
                lw=2.6,
                zorder=4,
                label=f"mean (n={n})",
            )
            is_ref = source in mask_labels
            ax.set_title(
                f"{cond} — {source}{'  (reference)' if is_ref else ''}",
                loc="left",
                fontsize=10.5,
                fontweight="bold" if is_ref else "normal",
            )
            if r == len(conditions) - 1:
                ax.set_xlabel("Time from onset (s)")
            if c == 0:
                ax.set_ylabel("response (a.u.)")
    handles, names = axes[0, 0].get_legend_handles_labels()
    fig.suptitle(title, y=1.0, fontsize=12.5)
    fig.tight_layout(rect=(0, 0, 0.87, 1))
    fig.legend(
        handles,
        names,
        loc="center left",
        bbox_to_anchor=(0.87, 0.5),
        fontsize=8,
        frameon=False,
        ncol=1 if len(names) <= 26 else 2,
        title="participant",
    )
    if path is not None:
        fig.savefig(path, dpi=150, bbox_inches="tight")
    if close:
        plt.close(fig)
    return fig


def plot_cell(
    cell_tables,
    value,
    conditions,
    labels,
    ic_labels,
    alpha,
    title,
    path,
    component_prefix="IC",
    mask_labels=MASK_LABELS,
):
    """The p-value summary (contrast + one versus panel per reference) for one grid cell.

    *component_prefix* names the learned rows on the axes: ``"IC"`` (IVA) or ``"CC"``
    (CorrCA, stage 06b). *mask_labels* are the reference rows, one versus panel each.
    """
    rng = np.random.default_rng(42)
    contrast = cell_tables["contrast"].set_index("source")
    fig, axes = plt.subplots(
        1, 1 + len(mask_labels), figsize=(7.6 + 5.6 * len(mask_labels), 5.0)
    )
    rows = [
        (
            src,
            at.condition_contrast(value, conditions, labels.index(src)),
            contrast.loc[src],
        )
        for src in labels
    ]
    forest(
        axes[0],
        rows,
        alpha,
        f"{conditions[0]} - {conditions[1]}",
        f"Is {conditions[1]} lower than {conditions[0]}?",
        rng,
    )
    for ax, mask in zip(axes[1:], mask_labels):
        table = cell_tables[f"discrimination:{mask}"].set_index("source")
        ref = labels.index(mask)
        rows = [
            (
                src,
                at.discrimination_gain(value, conditions, labels.index(src), ref),
                table.loc[src],
            )
            for src in ic_labels
        ]
        forest(
            ax,
            rows,
            alpha,
            f"({component_prefix} - {mask}) contrast",
            f"Better than {mask}?\ntwo-sided; 0 = as good",
            rng,
        )
    fig.suptitle(title, y=1.02, fontsize=12.5)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_snr(
    cell_tables,
    value,
    conditions,
    ic_labels,
    alpha,
    title,
    path,
    component_prefix="IC",
    mask_labels=MASK_LABELS,
):
    """SNR-by-condition: one panel per reference, both conditions overlaid.

    Source columns of ``value[cond]`` are the IC rows first, then the *mask_labels*
    rows, so an IC row *i* is column *i* and a mask is ``len(ic_labels) + its offset``.
    *component_prefix* names the learned rows on the x axis (``"IC"`` / ``"CC"``).
    """
    rng = np.random.default_rng(42)
    offsets = np.linspace(0.2, -0.2, len(conditions))
    n_ic = len(ic_labels)
    fig, axes = plt.subplots(
        1,
        len(mask_labels),
        figsize=(6.6 * len(mask_labels), 0.8 + 0.7 * n_ic),
        squeeze=False,
    )
    for ax, mask in zip(axes[0], mask_labels):
        ref_col = n_ic + mask_labels.index(mask)
        drawn, edges = [], []
        for ci, cond in enumerate(conditions):
            table = cell_tables[f"snr:{mask}:{cond}"].set_index("source")
            m = value[cond]
            for i, src in enumerate(ic_labels):
                interval = bootstrap_ci(m[:, i] - m[:, ref_col], alpha, rng)
                edges += list(interval)
                drawn.append((ci, i, interval, table.loc[src]))
        span = (np.nanmax(edges) - np.nanmin(edges)) or 1.0
        lo, hi = np.nanmin(edges) - 0.18 * span, np.nanmax(edges) + 0.18 * span
        for ci, i, (low, high), row in drawn:
            y = n_ic - 1 - i + offsets[ci]
            colour = CONDITION_COLORS[conditions[ci]]
            sig = row["p"] <= alpha
            ax.plot(
                [low, high],
                [y, y],
                color=colour,
                lw=2.1,
                solid_capstyle="round",
                alpha=0.9,
                zorder=3,
            )
            ax.scatter(
                [row["median"]],
                [y],
                s=64,
                marker="o",
                color=colour if sig else "white",
                edgecolor=colour,
                linewidth=1.5,
                zorder=4,
            )
            ax.text(
                0.985,
                y,
                f"p={row['p']:.3f}",
                transform=ax.get_yaxis_transform(),
                va="center",
                ha="right",
                fontsize=8,
                family="monospace",
                fontweight="bold" if sig else "normal",
                color=colour,
            )
        ax.set_xlim(lo, hi)
        ax.axvline(0.0, color="0.3", lw=1.3, zorder=1)
        ax.set_yticks(range(n_ic))
        ax.set_yticklabels(list(reversed(ic_labels)))
        ax.set_xlabel(f"{component_prefix} SNR - {mask} SNR")
        ax.set_title(f"vs {mask}", loc="left", fontsize=11)
    handles = [
        plt.Line2D([0], [0], marker="o", color=CONDITION_COLORS[c], lw=0, label=c)
        for c in conditions
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=len(conditions),
        fontsize=9,
        bbox_to_anchor=(0.5, -0.03),
    )
    fig.suptitle(title, y=1.03, fontsize=12.5)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


#: Replicates whose verdict differs from the full cohort's.
_FLIP_COLOR = "#c0392b"
#: The robustness figure's replicate families: test -> (label, bar colour).
_ROBUSTNESS_TESTS = {"fixed_drop": ("fixed", "0.6"), "refit_drop": ("refit", "0.15")}
#: Lowest-|r| flagged refits named per subset size, so a large size stays legible.
_NAMED_TOPOGRAPHIES = 5


def plot_contrast_robustness(
    table,
    sources: list[str],
    participants: list[str],
    alpha: float,
    title: str,
    path: Path,
) -> None:
    """How far the condition contrast of one grid cell rests on a few participants.

    One column per source, rows top to bottom:

    - **p-values** of every replicate, by how many participants it leaves out and how
      (``fixed``: the same filters, their differences dropped; ``refit``: CorrCA
      refitted without them), red where the verdict at *alpha* differs from the full
      cohort's (dashed line), ringed where the refit's topography is flagged (last
      row); the held-out reading (each participant through the refit that never saw
      them) last;
    - **one row per subset size**: each participant's share of that size's
      verdict-changing replicates that leave them out, ``fixed`` and ``refit`` side
      by side, against the ``k / P`` share every participant has by chance (dashed);
    - **refit topography**: the |r| of every refit's topography with the full fit's,
      per subset size; flagged low ones
      (:func:`~src.analysis.corrca.low_topography_flags`) in red, the lowest named.

    :param table: The cell's ``run_corrca_snr_grid.py`` robustness rows: ``source``,
        ``test`` (``full``, ``fixed_drop``, ``refit_drop``, ``held_out``), ``k``,
        ``dropped``, ``p``, ``sign_p``, ``same sign``, and ``pattern_r`` on the
        ``refit_drop`` rows.
    """
    from src.analysis.corrca import low_topography_flags

    sources = [s for s in sources if (table["source"] == s).any()]
    if not sources:
        return
    order = sorted(participants, key=participant_sort_key)
    drops = table[table["test"].isin(list(_ROBUSTNESS_TESTS))]
    sizes = sorted(int(k) for k in drops["k"].unique())
    has_topography = "pattern_r" in table.columns and (
        table.loc[table["test"] == "refit_drop", "pattern_r"].notna().any()
    )
    heights = [3.0] + [1.8] * len(sizes) + ([2.6] if has_topography else [])
    fig, axes = plt.subplots(
        len(heights),
        len(sources),
        figsize=(max(4.8, 0.32 * len(order) + 1.5) * len(sources), sum(heights) + 1.0),
        squeeze=False,
        gridspec_kw={"height_ratios": heights},
    )
    for j, source in enumerate(sources):
        rows = table[table["source"] == source]
        full = rows[rows["test"] == "full"].iloc[0]
        full_significant = full["p"] < alpha
        refit = rows[rows["test"] == "refit_drop"]
        flagged_topography: dict[int, np.ndarray] = {}
        if has_topography:
            for k, group in refit.groupby("k"):
                flagged_topography[int(k)] = low_topography_flags(
                    group["pattern_r"].to_numpy(dtype=float)
                )

        # ---- p-values ------------------------------------------------------
        top = axes[0, j]
        position, ticks, fragility_notes = 0, [], []
        for test, (name, _colour) in _ROBUSTNESS_TESTS.items():
            family = rows[rows["test"] == test]
            if not len(family):
                continue
            fragile = at.fragility(family, full["p"], alpha)
            fragility_notes.append(
                f"{name} {fragile if fragile else '>' + str(int(family['k'].max()))}"
            )
            for k, group in family.groupby("k", sort=True):
                p = group["p"].to_numpy(dtype=float)
                flipped = (p < alpha) != full_significant
                x = position + np.random.default_rng(position).uniform(
                    -0.25, 0.25, p.size
                )
                top.scatter(
                    x,
                    p,
                    s=9,
                    color=np.where(flipped, _FLIP_COLOR, "0.45"),
                    alpha=0.6,
                    lw=0,
                )
                ringed = (
                    flagged_topography.get(int(k)) if test == "refit_drop" else None
                )
                if ringed is not None and ringed.any():
                    top.scatter(
                        x[ringed],
                        p[ringed],
                        s=40,
                        facecolors="none",
                        edgecolors="black",
                        lw=0.8,
                    )
                ticks.append((position, f"{name}\n−{int(k)}"))
                position += 1
        held = rows[rows["test"] == "held_out"]
        if len(held):
            p = float(held["p"].iloc[0])
            top.scatter(
                [position],
                [p],
                marker="D",
                s=28,
                color=_FLIP_COLOR if (p < alpha) != full_significant else "0.15",
            )
            ticks.append((position, "held-\nout"))
            position += 1
        top.axhline(full["p"], color="0.2", ls="--", lw=1.0)
        top.axhline(alpha, color=_FLIP_COLOR, ls=":", lw=1.0)
        top.set_yscale("log")
        top.set_xticks([t for t, _ in ticks])
        top.set_xticklabels([label for _, label in ticks], fontsize=7)
        top.set_xlim(-0.6, max(position - 0.4, 0.6))
        top.set_title(
            f"{source}\np {full['p']:.3g} ({full['same sign']}), sign test "
            f"{full['sign_p']:.3g}\nfragility: {', '.join(fragility_notes) or '-'}",
            fontsize=8,
        )
        if j == 0:
            top.set_ylabel("p (replicate)", fontsize=8)

        # ---- flip shares, one row per subset size ---------------------------
        x = np.arange(len(order))
        for i, k in enumerate(sizes):
            ax = axes[1 + i, j]
            families = [
                t
                for t in _ROBUSTNESS_TESTS
                if ((rows["test"] == t) & (rows["k"] == k)).any()
            ]
            width = 0.8 / max(len(families), 1)
            drawn = []
            for f, test in enumerate(families):
                family = rows[rows["test"] == test]
                shares = at.flip_shares(family, order, full["p"], alpha, k)
                values = np.array([shares[p] for p in order])
                name, colour = _ROBUSTNESS_TESTS[test]
                n_flips = int(
                    (
                        (family.loc[family["k"] == k, "p"] < alpha) != full_significant
                    ).sum()
                )
                n_total = int((family["k"] == k).sum())
                if not np.isnan(values).all():
                    ax.bar(
                        x + (f - (len(families) - 1) / 2) * width,
                        values,
                        width=width,
                        color=colour,
                        label=f"{name}: {n_flips}/{n_total} change",
                    )
                drawn.append(f"{name} {n_flips}/{n_total}")
            ax.axhline(k / len(order), color="0.4", ls="--", lw=0.8)
            ax.set_ylim(0, 1.05)
            ax.set_xticks(x)
            ax.set_xticklabels(
                order if i == len(sizes) - 1 else [], rotation=90, fontsize=6
            )
            ax.tick_params(axis="y", labelsize=7)
            if ax.get_legend_handles_labels()[0]:
                ax.legend(fontsize=6, loc="upper right")
            else:
                ax.text(
                    0.5,
                    0.55,
                    "no replicate changes the verdict (" + ", ".join(drawn) + ")",
                    ha="center",
                    va="center",
                    fontsize=7,
                    transform=ax.transAxes,
                )
            ax.set_title(f"leave {k} out", fontsize=8, loc="left")
            if j == 0:
                ax.set_ylabel("share of\nverdict changes", fontsize=7)

        # ---- refit topography ----------------------------------------------
        if not has_topography:
            continue
        ax = axes[-1, j]
        refit_sizes = sorted(int(k) for k in refit["k"].unique())
        lowest = 1.0
        n_flagged = 0
        for i, k in enumerate(refit_sizes):
            group = refit[refit["k"] == k]
            r = group["pattern_r"].to_numpy(dtype=float)
            flags = flagged_topography[k]
            n_flagged += int(flags.sum())
            xs = i + np.random.default_rng(100 + i).uniform(-0.25, 0.25, r.size)
            ax.scatter(
                xs, r, s=9, color=np.where(flags, _FLIP_COLOR, "0.45"), alpha=0.7, lw=0
            )
            if np.isfinite(r).any():
                ax.hlines(np.nanmedian(r), i - 0.35, i + 0.35, color="black", lw=1.5)
                lowest = min(lowest, float(np.nanmin(r)))
            named = np.flatnonzero(flags)
            named = named[np.argsort(r[named])][:_NAMED_TOPOGRAPHIES]
            for idx in named:
                ax.annotate(
                    str(group["dropped"].iloc[idx]),
                    (xs[idx], r[idx]),
                    xytext=(4, 0),
                    textcoords="offset points",
                    va="center",
                    fontsize=5.5,
                    color=_FLIP_COLOR,
                )
        ax.set_xticks(range(len(refit_sizes)))
        ax.set_xticklabels([f"refit −{k}" for k in refit_sizes], fontsize=7)
        ax.set_xlim(-0.6, len(refit_sizes) - 0.4)
        ax.set_ylim(max(-0.05, lowest - 0.05), 1.01)
        ax.tick_params(axis="y", labelsize=7)
        ax.set_title(
            f"refit topography vs full fit: {n_flagged} flagged (red)",
            fontsize=8,
            loc="left",
        )
        if j == 0:
            ax.set_ylabel("|r| topography", fontsize=8)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
