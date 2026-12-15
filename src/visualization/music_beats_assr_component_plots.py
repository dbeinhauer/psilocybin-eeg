"""
Figures of stage 10 that the stage-06b plotters do not already draw.

The event-locked TF maps, the filter / pattern topomaps and the per-component ISC are
drawn with :mod:`src.visualization.iva_condition_plots` and
:mod:`src.visualization.corrca_plots`. Added here: the component's ISC on the music as
a function of frequency.
"""

from __future__ import annotations

from collections.abc import Sequence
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
