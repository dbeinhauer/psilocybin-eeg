"""Figures for the music-label alignment (:mod:`src.preprocessing.music_labels`)."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from src.preprocessing.music_labels import (
    KIND_COLUMN,
    TIME_COLUMN,
    OffsetEstimate,
)
from src.visualization.iva_quality_plots import save_fig

_KIND_COLORS = {
    "beat": "tab:blue",
    "kick": "tab:red",
    "bass": "tab:green",
    "section": "black",
    "start": "grey",
}


def plot_offset_search(
    estimate: OffsetEstimate,
    title: str = "",
    zoom_s: float = 2.0,
    save_path: Path | None = None,
) -> Figure:
    """The three steps of one recording's offset estimate.

    Panels: the coarse score over the whole search range, the same zoomed on its peak
    (with the edge candidates marked), the edge rise per candidate, and the fine onset
    rise.

    :param estimate: One :class:`~src.preprocessing.music_labels.OffsetEstimate`.
    :param title: Figure title.
    :param zoom_s: Half-width of the zoomed panel.
    :param save_path: Where to write the figure; ``None`` writes nothing.
    :return: The figure.
    """
    fig, axes = plt.subplots(1, 4, figsize=(18, 3.6))
    lags = estimate.coarse_lags_s
    for ax, span in ((axes[0], None), (axes[1], zoom_s)):
        keep = (
            np.ones_like(lags, dtype=bool)
            if span is None
            else np.abs(lags - estimate.coarse_s) <= span
        )
        ax.plot(lags[keep], estimate.onset_z[keep], lw=0.8, label="onset z")
        ax.plot(lags[keep], estimate.structure_z[keep], lw=0.8, label="structure z")
        ax.plot(lags[keep], estimate.coarse_score[keep], lw=1.2, color="k", label="sum")
        ax.axvline(estimate.offset_s, color="tab:red", ls="--", lw=1)
        ax.set_xlabel("offset (s)")
    for c in estimate.edge_candidates_s:
        axes[1].axvline(c, color="grey", ls=":", lw=1)
    axes[0].set_title(f"coarse score (margin {estimate.coarse_margin:.2f} z)")
    axes[0].legend(fontsize=8, loc="upper left")
    axes[1].set_title("coarse, zoomed")

    if estimate.edge_candidates_s.size:
        axes[2].bar(
            np.round(estimate.edge_candidates_s, 3).astype(str),
            estimate.edge_rise,
            color=[
                "tab:red" if np.isclose(c, estimate.edge_s) else "grey"
                for c in estimate.edge_candidates_s
            ],
        )
        axes[2].tick_params(axis="x", labelrotation=45)
        axes[2].set_title("section-edge rise per candidate")
        axes[2].set_xlabel("offset (s)")
    else:
        axes[2].text(
            0.5,
            0.5,
            "edge step skipped\n(too few section edges)",
            ha="center",
            va="center",
            transform=axes[2].transAxes,
        )
        axes[2].set_axis_off()

    axes[3].plot(
        (estimate.fine_offsets_s - estimate.offset_s) * 1000,
        estimate.fine_rise,
        color="k",
    )
    axes[3].axvline(0, color="tab:red", ls="--", lw=1)
    axes[3].set_title(f"fine: onset rise (best {estimate.offset_s:+.3f} s)")
    axes[3].set_xlabel("offset - best (ms)")
    fig.suptitle(title)
    fig.tight_layout()
    save_fig(fig, save_path)
    return fig


def plot_event_locked_envelopes(
    estimates: Sequence[OffsetEstimate],
    labels: Sequence[str],
    title: str = "",
    save_path: Path | None = None,
) -> Figure:
    """Every recording's event-locked TAG envelope at its own offset, overlaid.

    A correct alignment puts one sharp onset at 0 ms in every recording.

    :param estimates: The recordings' estimates.
    :param labels: A legend entry per estimate.
    :param title: Figure title.
    :param save_path: Where to write the figure; ``None`` writes nothing.
    :return: The figure.
    """
    fig, ax = plt.subplots(figsize=(8, 4))
    for est, label in zip(estimates, labels):
        peak = est.locked_mean.max()
        ax.plot(est.locked_times_s * 1000, est.locked_mean / peak, lw=0.8, label=label)
    ax.axvline(0, color="k", ls="--", lw=1)
    ax.set_xlabel("time from labelled event (ms)")
    ax.set_ylabel("TAG envelope (max-normalised)")
    ax.set_title(title)
    if len(labels) <= 20:
        ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    save_fig(fig, save_path)
    return fig


def plot_label_overlay(
    envelope: np.ndarray,
    sfreq: float,
    placed_events: pd.DataFrame,
    window_s: tuple[float, float],
    title: str = "",
    save_path: Path | None = None,
) -> Figure:
    """A stretch of the TAG envelope with the placed events drawn over it.

    :param envelope: TAG envelope of one cropped recording
        (:func:`~src.preprocessing.music_labels.tag_envelope`).
    :param sfreq: Its sampling rate.
    :param placed_events: :func:`~src.preprocessing.music_labels.place_events` output.
    :param window_s: ``(start, stop)`` on the cropped clock.
    :param title: Figure title.
    :param save_path: Where to write the figure; ``None`` writes nothing.
    :return: The figure.
    """
    i0, i1 = (int(round(t * sfreq)) for t in window_s)
    i0, i1 = max(i0, 0), min(i1, envelope.size)
    t = np.arange(i0, i1) / sfreq
    fig, ax = plt.subplots(figsize=(14, 3.5))
    ax.plot(t, envelope[i0:i1], color="0.4", lw=0.5)
    top = float(envelope[i0:i1].max())
    in_window = placed_events[
        (placed_events[TIME_COLUMN] >= window_s[0])
        & (placed_events[TIME_COLUMN] < window_s[1])
    ]
    handles = []
    for kind, group in in_window.groupby(KIND_COLUMN):
        color = _KIND_COLORS.get(kind, "m")
        ax.vlines(group[TIME_COLUMN], 0, top, color=color, lw=0.9, alpha=0.8)
        handles.append(Line2D([], [], color=color, lw=1.5, label=kind))
    ax.set_xlim(*window_s)
    ax.set_xlabel("time on the cropped / store clock (s)")
    ax.set_ylabel("TAG envelope")
    ax.set_title(title)
    if handles:
        ax.legend(handles=handles, fontsize=8, loc="upper right")
    fig.tight_layout()
    save_fig(fig, save_path)
    return fig
