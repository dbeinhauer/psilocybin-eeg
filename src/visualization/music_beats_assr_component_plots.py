"""
Figures of stage 10 that the stage-06b plotters do not already draw.

The event-locked TF maps, the filter / pattern topomaps and the per-component ISC are
drawn with :mod:`src.visualization.iva_condition_plots` and
:mod:`src.visualization.corrca_plots`. Added here: the component's ISC on the music as
a function of frequency and over time, and the time-shift null laid out one row per
analysis with the conditions side by side.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.visualization.assr_snr_plots import CONDITION_COLORS
from src.visualization.iva_quality_plots import save_fig


def plot_frequency_isc(
    group: pd.DataFrame,
    per_participant: pd.DataFrame,
    conditions: Sequence[str],
    components: Sequence[int],
    *,
    label: str,
    component_prefix: str = "CC",
    freq_marks: Optional[Sequence[float]] = None,
    save_path: Optional[Path] = None,
):
    """ISC against frequency, one panel per component, one line per condition.

    The solid line is the group ISC; the band the mean ± SEM of the participants'
    leave-one-out ISC, the faint lines each participant's.

    :param group: First frame of
        :func:`~src.analysis.music_beats_assr_component.frequency_isc`.
    :param per_participant: Its second frame.
    :param components: 1-based components, one panel each.
    :param freq_marks: Frequencies (Hz) to mark, e.g. 40.
    :return: The figure, or ``None`` when *components* is empty.
    """
    components = list(components)
    if not components:
        return None
    fig, axes = plt.subplots(
        1,
        len(components),
        figsize=(4.2 * len(components), 3.4),
        squeeze=False,
        sharey=True,
        layout="constrained",
    )
    for ax, component in zip(axes[0], components):
        for condition in conditions:
            color = CONDITION_COLORS.get(condition, "0.4")
            rows = per_participant[
                (per_participant["component"] == component)
                & (per_participant["condition"] == condition)
            ]
            wide = rows.pivot_table(
                index="participant", columns="frequency", values="loo_isc"
            )
            freqs = wide.columns.to_numpy(dtype=float)
            for _participant, values in wide.iterrows():
                ax.plot(freqs, values.to_numpy(), color=color, lw=0.4, alpha=0.25)
            mean = wide.mean(axis=0).to_numpy()
            sem = wide.std(axis=0, ddof=1).to_numpy() / np.sqrt(max(len(wide), 1))
            ax.fill_between(freqs, mean - sem, mean + sem, color=color, alpha=0.25)
            line = group[
                (group["component"] == component) & (group["condition"] == condition)
            ].sort_values("frequency")
            ax.plot(
                line["frequency"],
                line["isc"],
                color=color,
                lw=1.8,
                label=f"{condition} (n={len(wide)})",
            )
        for mark in freq_marks or []:
            ax.axvline(mark, ls=":", lw=0.8, color="0.3")
        ax.axhline(0.0, ls="--", lw=0.6, color="0.5")
        ax.set_title(f"{component_prefix} {component}", fontsize=9)
        ax.set_xlabel("Frequency (Hz)")
        ax.legend(fontsize=7, frameon=False)
    axes[0, 0].set_ylabel("ISC")
    fig.suptitle(
        f"Component ISC on the music, per frequency — {label}\n"
        "line = group ISC; band = mean ± SEM of leave-one-out ISC; faint = participants",
        fontsize=10,
    )
    save_fig(fig, save_path)
    return fig


def plot_isc_time(
    times: np.ndarray,
    isc: dict[str, np.ndarray],
    components: Sequence[int],
    *,
    label: str,
    null_band: Optional[dict[str, tuple[np.ndarray, np.ndarray]]] = None,
    time_marks: Optional[Sequence[float]] = None,
    component_prefix: str = "CC",
    save_path: Optional[Path] = None,
):
    """Sliding-window ISC over the piece, one row per component.

    :param times: ``(W,)`` window centres in seconds.
    :param isc: Condition (or ``joined``) → ``(K, W)`` windowed ISC.
    :param null_band: The same keys → ``(lo, hi)`` each ``(K, W)``, the pointwise
        shift-null quantiles, drawn as a band in the condition's colour.
    :param time_marks: Times (s) to mark, e.g. the section boundaries.
    :return: The figure, or ``None`` when *components* is empty.
    """
    components = list(components)
    if not components:
        return None
    fig, axes = plt.subplots(
        len(components),
        1,
        figsize=(12, 2.8 * len(components)),
        squeeze=False,
        sharex=True,
        layout="constrained",
    )
    for row, (ax, component) in enumerate(zip(axes[:, 0], components)):
        for name, values in isc.items():
            color = CONDITION_COLORS.get(name, "0.15")
            if null_band is not None and name in null_band:
                lo, hi = null_band[name]
                ax.fill_between(times, lo[row], hi[row], color=color, alpha=0.15, lw=0)
            ax.plot(times, values[row], color=color, lw=1.2, label=name)
        for mark in time_marks or []:
            ax.axvline(mark, ls=":", lw=0.8, color="0.3")
        ax.axhline(0.0, ls="--", lw=0.6, color="0.5")
        ax.set_ylabel(f"{component_prefix} {component}\nISC")
        ax.legend(fontsize=7, frameon=False, ncol=len(isc), loc="upper right")
    axes[-1, 0].set_xlabel("Time in the cropped recording (s)")
    band = "" if null_band is None else "; band = pointwise shift-null 2.5-97.5 %"
    fig.suptitle(
        f"ISC over time — {label}\n"
        f"CorrCA ratio per window over its every frequency and frame{band}; "
        "dotted = section boundaries",
        fontsize=10,
    )
    save_fig(fig, save_path)
    return fig


def plot_shift_null_rows(
    observed: Mapping[str, np.ndarray],
    null: Mapping[str, np.ndarray],
    table: pd.DataFrame,
    rows: Sequence[tuple[str, Sequence[Optional[str]]]],
    column_titles: Sequence[str],
    components: Sequence[int],
    *,
    title: str,
    component_prefix: str = "CC",
    save_path: Optional[Path] = None,
    bins: int = 30,
    null_label: str = "shifted recordings",
    two_sided: Sequence[str] = (),
    share_x: bool = True,
):
    """A null (time shifts, condition swaps) of one metric family, a row per analysis.

    Each panel is the null histogram, its 95th percentile dashed (the 2.5 and 97.5th
    for a *two_sided* metric) and the observed value solid, titled with the table's
    ``p`` and ``z``. With *share_x* the panels of a row share their x-axis, so the
    conditions side by side compare directly.

    :param observed: Metric → ``(K,)``.
    :param null: Metric → ``(N, K)``.
    :param table: :func:`~src.analysis.corrca.shift_null_table` (or
        :func:`~src.analysis.music_beats_assr_component.swap_null_table`) of the two,
        its components named ``"<prefix> <position>"``.
    :param rows: ``(row label, metric per column)``; ``None`` or a metric missing
        from *observed* leaves the panel empty.
    :param column_titles: One per column.
    :param components: 1-based store numbers of the ``K`` components; each adds a
        set of rows.
    :param null_label: What one null draw is, for the legend.
    :param two_sided: Metrics whose null is read two-sided.
    :param share_x: One x-axis per row (off when a row's metrics differ in kind).
    :return: The figure, or ``None`` when nothing is drawn.
    """
    rows = [
        (name, [m if m in observed else None for m in metrics])
        for name, metrics in rows
        if any(m in observed for m in metrics if m is not None)
    ]
    if not rows or not components:
        return None
    n_cols = len(column_titles)
    grid = [
        (name, metrics, i) for i, _ in enumerate(components) for name, metrics in rows
    ]
    fig, axes = plt.subplots(
        len(grid),
        n_cols,
        figsize=(3.0 * n_cols, 2.3 * len(grid)),
        squeeze=False,
        layout="constrained",
    )
    indexed = table.set_index(["metric", "component"])
    for r, (name, metrics, i) in enumerate(grid):
        for c, metric in enumerate(metrics):
            ax = axes[r, c]
            if metric is None:
                ax.axis("off")
                continue
            shown = [m for m in (metrics if share_x else [metric]) if m]
            edges = _edges(
                [null[m][:, i] for m in shown]
                + [observed[m][i : i + 1] for m in shown],
                bins,
            )
            sample = null[metric][:, i]
            sample = sample[np.isfinite(sample)]
            ax.hist(sample, bins=edges, color="0.72", edgecolor="white")
            quantiles = [0.025, 0.975] if metric in two_sided else [0.95]
            for q in np.quantile(sample, quantiles) if sample.size else []:
                ax.axvline(q, color="0.35", ls="--", lw=1.0)
            ax.axvline(observed[metric][i], color="black", lw=2.0)
            row = indexed.loc[(metric, f"{component_prefix} {i + 1}")]
            ax.set_title(f"p = {row['p']:.3g}, z = {row['z']:.1f}", fontsize=8)
            ax.set_xlim(edges[0], edges[-1])
            ax.tick_params(labelsize=7)
            if r == 0:
                ax.set_title(
                    f"{column_titles[c]}\np = {row['p']:.3g}, z = {row['z']:.1f}",
                    fontsize=8,
                )
        first_drawn = next(c for c, m in enumerate(metrics) if m is not None)
        axes[r, first_drawn].set_ylabel(
            f"{name}\n{component_prefix} {components[i]}", fontsize=9
        )
    n_surrogates = next(iter(null.values())).shape[0]
    handles = [
        plt.Rectangle((0, 0), 1, 1, color="0.72"),
        plt.Line2D([], [], color="0.35", ls="--", lw=1.0),
        plt.Line2D([], [], color="black", lw=2.0),
    ]
    fig.legend(
        handles,
        [
            f"{null_label} (n = {n_surrogates})",
            "null 95th percentile" + (" (2.5 / 97.5th two-sided)" if two_sided else ""),
            "observed",
        ],
        loc="outside lower center",
        ncol=3,
        frameon=False,
        fontsize=8,
    )
    fig.suptitle(title, fontsize=10)
    save_fig(fig, save_path)
    return fig


def _edges(values: Sequence[np.ndarray], bins: int) -> np.ndarray:
    finite = np.concatenate([np.ravel(v) for v in values])
    finite = finite[np.isfinite(finite)]
    lo, hi = (finite.min(), finite.max()) if finite.size else (0.0, 1.0)
    pad = 0.05 * (hi - lo) if hi > lo else 0.5
    return np.linspace(lo - pad, hi + pad, bins + 1)
