"""
Stage-09 figures: how the equal-weight component mixes rank, and how far the pick holds.

The TF maps, topographies and SNR courses of the chosen mixes are drawn with the stage
06/06b plotters (``iva_condition_plots``, ``corrca_plots``, ``assr_snr_plots``); this
module draws only what those have no counterpart for.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.visualization.iva_quality_plots import safe_vlim, save_fig

_PLUS_COLOR = "#0072B2"
_MINUS_COLOR = "#D55E00"
_BEST_COLOR = "#B8860B"
_CONTINUOUS_COLOR = "#CC79A7"


def plot_mix_landscape(
    table: pd.DataFrame,
    best: Mapping[str, int],
    *,
    x: str = "snr_placebo",
    y: str = "separation",
    xlabel: str = "mean Placebo 40 Hz value (pre-stimulus SD)",
    ylabel: str = "mean Placebo − Psilocybin (pre-stimulus SD)",
    title: str,
    points: Optional[Mapping[str, tuple[float, float]]] = None,
    save_path: Optional[Path] = None,
):
    """Every mix as a point, *x* against *y*; the single components ringed and named.

    With the defaults (``snr40``), a score ``separation + λ · SNR_Placebo`` is constant
    along a line of slope ``−λ``, so the best mix at ``λ`` is where such a line last
    touches the cloud. With ``tf_energy``, x is the TF energy score and y the 40 Hz t,
    which shows whether the mixes that separate the whole map also separate 40 Hz.

    :param table: One row per mix with ``mix``, ``members``, ``n_members``, *x* and
        *y* (e.g. one ``λ``'s rows of
        :func:`~src.analysis.component_combination.mix_table`).
    :param best: A label (e.g. ``"λ=0"``) → the ``mix`` it picked, drawn as a star.
    :param points: A label → an ``(x, y)`` not in *table*, drawn as a diamond: e.g.
        the continuous-weight optimum, so the binary picks read against that ceiling.
    """
    by_mix = table.drop_duplicates("mix").set_index("mix")
    fig, ax = plt.subplots(figsize=(7.2, 5.6), layout="constrained")
    sizes = by_mix["n_members"].to_numpy()
    cloud = ax.scatter(
        by_mix[x],
        by_mix[y],
        c=sizes,
        cmap="viridis",
        s=14,
        alpha=0.75,
        lw=0,
    )
    fig.colorbar(cloud, ax=ax, label="components in the mix")
    singles = by_mix[by_mix["n_members"] == 1]
    ax.scatter(
        singles[x],
        singles[y],
        facecolor="none",
        edgecolor="black",
        s=70,
        lw=1.1,
    )
    for _, row in singles.iterrows():
        ax.annotate(
            row["members"],
            (row[x], row[y]),
            xytext=(5, -9),
            textcoords="offset points",
            fontsize=8,
        )
    # One star and one label per chosen mix, naming every label that picked it.
    labels_of: dict[int, list[str]] = {}
    for label, mix in best.items():
        labels_of.setdefault(mix, []).append(label)
    for mix, labels in labels_of.items():
        row = by_mix.loc[mix]
        ax.scatter(
            row[x],
            row[y],
            marker="*",
            s=220,
            color=_BEST_COLOR,
            edgecolor="black",
            lw=0.8,
            zorder=5,
        )
        ax.annotate(
            f"{', '.join(labels)}: {row['members']}",
            (row[x], row[y]),
            xytext=(8, 6),
            textcoords="offset points",
            fontsize=8.5,
            fontweight="bold",
        )
    for label, (px, py) in (points or {}).items():
        ax.scatter(
            px,
            py,
            marker="D",
            s=90,
            color=_CONTINUOUS_COLOR,
            edgecolor="black",
            lw=0.8,
            zorder=6,
        )
        ax.annotate(
            label,
            (px, py),
            xytext=(8, -12),
            textcoords="offset points",
            fontsize=8.5,
            fontweight="bold",
            color="#8B3A6B",
        )
    if points:
        ax.margins(0.1)
    ax.axhline(0.0, color="0.5", lw=0.8)
    ax.axvline(0.0, color="0.5", lw=0.8)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=10.5)
    save_fig(fig, save_path)
    return fig


def plot_mix_membership(
    sign_vectors: np.ndarray,
    mix_names: Sequence[str],
    component_names: Sequence[str],
    scores: np.ndarray,
    *,
    title: str,
    save_path: Optional[Path] = None,
):
    """Which components, with which sign, make up each drawn mix.

    :param sign_vectors: ``(n, K)`` in ``{−1, 0, +1}``, or continuous weights in
        ``[−1, 1]``, whose rows are written out as numbers.
    :param scores: ``(n,)`` each mix's score, shown beside its row.
    """
    sign_vectors = np.asarray(sign_vectors, dtype=float)
    n_mix, n_comp = sign_vectors.shape
    fig, ax = plt.subplots(
        figsize=(1.0 + 0.62 * n_comp + 1.6, 0.8 + 0.42 * n_mix), layout="constrained"
    )
    ax.imshow(sign_vectors, cmap="RdBu_r", vmin=-1.6, vmax=1.6, aspect="auto")
    for i in range(n_mix):
        binary = bool(np.isin(sign_vectors[i], (-1.0, 0.0, 1.0)).all())
        for k in range(n_comp):
            weight = sign_vectors[i, k]
            if binary and not weight:
                continue
            sign = "+" if weight >= 0 else "−"
            ax.text(
                k,
                i,
                sign if binary else f"{sign}{abs(weight):.2f}",
                ha="center",
                va="center",
                fontsize=11 if binary else 8.5,
                fontweight="bold",
            )
    ax.set_xticks(range(n_comp), component_names, rotation=45, ha="right")
    ax.set_yticks(
        range(n_mix), [f"{name}  ({s:+.3f})" for name, s in zip(mix_names, scores)]
    )
    ax.set_title(title, fontsize=10.5)
    save_fig(fig, save_path)
    return fig


def plot_selection_null(
    null: np.ndarray,
    scores: Sequence[float],
    names: Sequence[str],
    p_values: Sequence[float],
    *,
    xlabel: str = "score; histogram: best score over all mixes per relabelling",
    title: str,
    save_path: Optional[Path] = None,
):
    """A selection-aware null, the observed top mixes marked.

    Each line is one of the observed top mixes. With ``snr40`` its p is the share of
    relabellings whose *best* mix scored at least as high; with ``tf_energy`` the
    histogram is the 40 Hz t of each relabelling's own pick. Either way the p accounts
    for the whole search.

    :param null: ``(N,)`` one value per relabelling, row 0 the observed labelling.
    :param scores: Observed score of each marked mix, best first.
    :param names: Each mix's legend name, e.g. ``"Mix 1: +CC 3 −CC 4"``.
    :param p_values: Each mix's p against *null*.
    """
    null = np.asarray(null, dtype=float)
    fig, ax = plt.subplots(figsize=(7.6, 4.0), layout="constrained")
    ax.hist(null, bins=min(60, max(10, null.size // 40)), color="0.75", lw=0)
    colors = plt.get_cmap("tab10").colors
    for r, (score, name, p) in enumerate(zip(scores, names, p_values)):
        ax.axvline(
            score,
            color=_BEST_COLOR if r == 0 else colors[(r + 1) % len(colors)],
            lw=2.4 if r == 0 else 1.6,
            ls="-" if r == 0 else (0, (4, 2)),
            label=f"{name}   p = {p:.4f}",
        )
    ax.set_xlabel(xlabel)
    ax.set_ylabel("relabellings")
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=8.5, frameon=False)
    ax.set_title(title, fontsize=10.5)
    save_fig(fig, save_path)
    return fig


def plot_leave_one_out(
    picks: pd.DataFrame,
    held_out: np.ndarray,
    in_sample: np.ndarray,
    participants: Sequence[str],
    p_value: float,
    *,
    component_prefix: str = "CC",
    value_label: str = "Placebo − Psilocybin",
    title: str,
    save_path: Optional[Path] = None,
):
    """How stable the pick is without each participant, and what it reads held out.

    Left, per component, how many of the leave-one-out picks hold it (``+`` / ``−``).
    Right, per participant, the Placebo − Psilocybin through the mix picked without
    them (filled) beside the same through the mix picked on everyone (open).

    :param picks: :func:`~src.analysis.component_combination.component_pick_counts`.
    :param held_out: ``(P,)`` held-out differences.
    :param in_sample: ``(P,)`` differences through the all-participant pick.
    :param p_value: Wilcoxon on *held_out*.
    :param value_label: The right panel's y label.
    """
    fig, (left, right) = plt.subplots(
        1,
        2,
        figsize=(11.5, 3.9),
        layout="constrained",
        gridspec_kw={"width_ratios": [1, 1.6]},
    )
    names = [f"{component_prefix} {c}" for c in picks["component"]]
    left.bar(names, picks["plus"], color=_PLUS_COLOR, label="+")
    left.bar(names, picks["minus"], bottom=picks["plus"], color=_MINUS_COLOR, label="−")
    left.axhline(len(participants), color="0.4", lw=0.8, ls="--")
    left.set_ylabel("leave-one-out picks holding it")
    left.legend(fontsize=9)
    left.tick_params(axis="x", rotation=45)

    x = np.arange(len(participants))
    right.axhline(0.0, color="0.5", lw=0.8)
    right.scatter(
        x, in_sample, facecolor="none", edgecolor="0.3", s=46, label="in-sample"
    )
    right.scatter(x, held_out, color=_BEST_COLOR, s=34, label="held out", zorder=3)
    right.set_xticks(x, participants, rotation=45, ha="right")
    right.set_ylabel(value_label)
    right.legend(fontsize=9, title=f"held-out Wilcoxon p = {p_value:.4f}")
    fig.suptitle(title, fontsize=10.5)
    save_fig(fig, save_path)
    return fig


def plot_t_maps(
    t_maps: np.ndarray,
    freqs: np.ndarray,
    times: np.ndarray,
    names: Sequence[str],
    scores: Sequence[float],
    *,
    score_label: str = "S",
    xlabel: str = "time from onset (s)",
    title: str,
    save_path: Optional[Path] = None,
):
    """The t map of each drawn mix, Placebo − Psilocybin, one shared colour scale.

    :param t_maps: ``(n, F, W)`` t, signed for each (oriented) mix.
    :param scores: Each mix's score, shown in its title as ``<score_label> = ...``.
    """
    t_maps = np.asarray(t_maps, dtype=float)
    n = t_maps.shape[0]
    vlim = safe_vlim(t_maps)
    fig, axes = plt.subplots(
        1, n, figsize=(0.4 + 3.6 * n, 3.6), layout="constrained", squeeze=False
    )
    freqs = np.asarray(freqs, dtype=float)
    times = np.asarray(times, dtype=float)
    # Pixel centres on the samples.
    dt = (times[-1] - times[0]) / max(times.size - 1, 1) / 2
    df = (freqs[-1] - freqs[0]) / max(freqs.size - 1, 1) / 2
    extent = [times[0] - dt, times[-1] + dt, freqs[0] - df, freqs[-1] + df]
    image = None
    for ax, t, name, score in zip(axes[0], t_maps, names, scores):
        image = ax.imshow(
            t,
            origin="lower",
            aspect="auto",
            extent=extent,
            cmap="RdBu_r",
            vmin=-vlim,
            vmax=vlim,
            interpolation="nearest",
        )
        ax.set_title(f"{name}\n{score_label} = {score:.3f}", fontsize=9)
        ax.set_xlabel(xlabel)
    axes[0, 0].set_ylabel("frequency (Hz)")
    bar = fig.colorbar(image, ax=axes[0].tolist(), shrink=0.9)
    bar.set_label("moderated paired t (Pl − Ps)")
    fig.suptitle(title, fontsize=10.5)
    save_fig(fig, save_path)
    return fig


def plot_frequency_profiles(
    profiles: np.ndarray,
    freqs: np.ndarray,
    names: Sequence[str],
    *,
    marks: Sequence[float] = (),
    ylabel: str = "mean moderated t² over the window",
    title: str,
    save_path: Optional[Path] = None,
):
    """Where on the frequency axis each drawn mix's TF energy sits.

    :param profiles: ``(n, F)`` mean ``t̃²`` over the window's time, per frequency row;
        its mean over frequency is the mix's score.
    :param marks: Frequencies to mark, e.g. the 40 Hz stimulation rate.
    """
    profiles = np.asarray(profiles, dtype=float)
    fig, ax = plt.subplots(figsize=(8.6, 4.0), layout="constrained")
    colors = plt.get_cmap("tab10").colors
    for r, (profile, name) in enumerate(zip(profiles, names)):
        ax.plot(
            freqs,
            profile,
            color=_BEST_COLOR if r == 0 else colors[(r + 1) % len(colors)],
            lw=2.2 if r == 0 else 1.3,
            label=f"{name}   S = {profile.mean():.3f}",
        )
    for mark in marks:
        ax.axvline(mark, color="0.3", lw=0.9, ls="--")
    ax.set_xlabel("frequency (Hz)")
    ax.set_ylabel(ylabel)
    ax.set_ylim(bottom=0.0)
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=8.5, frameon=False)
    ax.set_title(title, fontsize=10.5)
    save_fig(fig, save_path)
    return fig


def plot_paired_values(
    placebo: np.ndarray,
    psilocybin: np.ndarray,
    names: Sequence[str],
    conditions: Sequence[str],
    p_values: Sequence[float],
    *,
    value_label: str = "40 Hz value (pre-stimulus SD)",
    title: str,
    save_path: Optional[Path] = None,
):
    """Each participant's two conditions through each drawn mix, joined by a line.

    :param placebo: ``(P, n)`` values through the (oriented) mixes.
    :param psilocybin: ``(P, n)``.
    :param conditions: The two condition names, Placebo first.
    :param p_values: Each mix's p, shown in its title.
    """
    placebo = np.asarray(placebo, dtype=float)
    psilocybin = np.asarray(psilocybin, dtype=float)
    n = placebo.shape[1]
    fig, axes = plt.subplots(
        1, n, figsize=(0.6 + 2.5 * n, 4.0), layout="constrained", sharey=True
    )
    axes = np.atleast_1d(axes)
    for ax, pl, ps, name, p in zip(axes, placebo.T, psilocybin.T, names, p_values):
        up = pl > ps
        for a, b, agrees in zip(pl, ps, up):
            ax.plot(
                [0, 1],
                [a, b],
                color=_PLUS_COLOR if agrees else _MINUS_COLOR,
                alpha=0.6,
                lw=1.0,
                marker="o",
                ms=3.5,
            )
        ax.plot([0, 1], [pl.mean(), ps.mean()], color="k", lw=2.6, marker="o", ms=6)
        ax.axhline(0.0, color="0.5", lw=0.8)
        ax.set_xticks([0, 1], list(conditions))
        ax.set_xlim(-0.3, 1.3)
        ax.set_title(
            f"{name}\n{int(up.sum())}/{up.size} Pl > Ps, p = {p:.4f}", fontsize=9
        )
    axes[0].set_ylabel(value_label)
    fig.suptitle(title, fontsize=10.5)
    save_fig(fig, save_path)
    return fig


#: Colours of the two criteria in the pick comparison.
_CRITERION_COLORS = {"separation": _PLUS_COLOR, "snr": _MINUS_COLOR}
#: Markers of the kinds of pick.
_KIND_MARKERS = {"binary": "s", "single": "^", "continuous": "D"}
#: The colour of a pick made on no criterion (CC 1).
_NO_CRITERION_COLOR = "0.3"


def plot_pick_comparison(
    table: pd.DataFrame,
    *,
    alpha: float = 0.05,
    title: str,
    save_path: Optional[Path] = None,
):
    """Every pick of one test cell side by side, per test: its Placebo response with
    the selection-aware p of Placebo > 0, then its Placebo − Psilocybin with that of
    Placebo > Psilocybin.

    Filled markers are in-sample; open ones the leave-one-out reads (each participant
    through the pick made without them), when the table has them.

    :param table: One row per pick with ``label``, ``criterion``, ``kind``,
        ``placebo40``, ``separation40``, ``p_joint`` and optionally ``p_joint_snr``,
        ``loo_placebo40`` and ``loo_separation40``.
    """
    rows = table.reset_index(drop=True)
    y = np.arange(len(rows))[::-1]
    fig, axes = plt.subplots(
        1,
        4,
        figsize=(18.0, 1.2 + 0.42 * len(rows)),
        layout="constrained",
        sharey=True,
        gridspec_kw={"width_ratios": [1, 0.7, 1, 0.7]},
    )
    panels = (
        (
            "placebo40",
            "loo_placebo40",
            "mean Placebo 40 Hz (pre-stimulus SD)",
            "p_joint_snr",
            "−log10 selection-aware p (Placebo > 0)",
        ),
        (
            "separation40",
            "loo_separation40",
            "mean Placebo − Psilocybin, 40 Hz",
            "p_joint",
            "−log10 selection-aware p (Pl > Ps)",
        ),
    )
    for k, (column, loo_column, xlabel, p_column, p_label) in enumerate(panels):
        ax, right = axes[2 * k], axes[2 * k + 1]
        for yi, (_, row) in zip(y, rows.iterrows()):
            color = _CRITERION_COLORS.get(row["criterion"], _NO_CRITERION_COLOR)
            marker = _KIND_MARKERS.get(row["kind"], "o")
            ax.scatter(row[column], yi, color=color, marker=marker, s=60, zorder=3)
            if loo_column in rows and np.isfinite(row[loo_column]):
                ax.scatter(
                    row[loo_column],
                    yi,
                    facecolor="none",
                    edgecolor=color,
                    marker=marker,
                    s=60,
                    lw=1.3,
                    zorder=3,
                )
                ax.plot([row[column], row[loo_column]], [yi, yi], color=color, lw=0.8)
        ax.axvline(0.0, color="0.5", lw=0.8)
        ax.set_xlabel(xlabel)
        ax.grid(axis="y", color="0.92")
        _p_bars(right, rows, y, p_column, alpha)
        right.set_xlabel(p_label)
    axes[0].set_yticks(y, rows["label"])
    handles = [
        plt.Line2D([], [], color=c, marker="o", ls="", label=f"picked on {k}")
        for k, c in _CRITERION_COLORS.items()
    ]
    if not rows["criterion"].isin(list(_CRITERION_COLORS)).all():
        handles.append(
            plt.Line2D(
                [],
                [],
                color=_NO_CRITERION_COLOR,
                marker="o",
                ls="",
                label="no selection",
            )
        )
    handles += [
        plt.Line2D([], [], color="0.3", marker=m, ls="", label=k)
        for k, m in _KIND_MARKERS.items()
    ]
    handles.append(
        plt.Line2D(
            [], [], color="0.3", marker="o", mfc="none", ls="", label="held out (LOO)"
        )
    )
    fig.legend(
        handles=handles, loc="outside lower center", ncol=len(handles), fontsize=8.5
    )
    fig.suptitle(title, fontsize=10.5)
    save_fig(fig, save_path)
    return fig


def _p_bars(
    ax: plt.Axes, rows: pd.DataFrame, y: np.ndarray, column: str, alpha: float
) -> None:
    """−log10 of *column* per row, coloured by criterion; empty if it is absent."""
    if column not in rows:
        ax.text(0.5, 0.5, "not run", transform=ax.transAxes, ha="center", color="0.5")
        return
    p = rows[column].to_numpy(dtype=float)
    finite = np.isfinite(p)
    ax.barh(
        y[finite],
        -np.log10(p[finite]),
        color=[
            _CRITERION_COLORS.get(c, _NO_CRITERION_COLOR)
            for c in rows["criterion"][finite]
        ],
        height=0.6,
    )
    for yi, value in zip(y[finite], p[finite]):
        ax.annotate(
            f"{value:.4f}",
            (-np.log10(value), yi),
            xytext=(4, -3),
            textcoords="offset points",
            fontsize=8,
        )
    ax.axvline(-np.log10(alpha), color="0.3", lw=0.9, ls="--")


def plot_null_grid(
    nulls: Sequence[tuple[str, np.ndarray, float]],
    *,
    xlabel: str = "40 Hz paired t, Pl − Ps",
    title: str,
    save_path: Optional[Path] = None,
):
    """One selection-aware null per pick: each relabelling's own pick, its tested t.

    :param nulls: ``(label, t_null, p)`` per pick; ``t_null[0]`` is the observed t.
    """
    n = len(nulls)
    n_cols = min(4, max(1, n))
    n_rows = int(np.ceil(n / n_cols))
    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=(3.4 * n_cols, 2.6 * n_rows),
        layout="constrained",
        squeeze=False,
    )
    for ax, (label, t_null, p) in zip(axes.flat, nulls):
        t_null = np.asarray(t_null, dtype=float)
        ax.hist(t_null, bins=min(50, max(10, t_null.size // 40)), color="0.75", lw=0)
        ax.axvline(t_null[0], color=_BEST_COLOR, lw=2.2)
        ax.set_title(f"{label}\nt = {t_null[0]:+.2f}, p = {p:.4f}", fontsize=8.5)
        ax.set_xlabel(xlabel, fontsize=8)
    for ax in list(axes.flat)[n:]:
        ax.set_visible(False)
    fig.suptitle(title, fontsize=10.5)
    save_fig(fig, save_path)
    return fig
