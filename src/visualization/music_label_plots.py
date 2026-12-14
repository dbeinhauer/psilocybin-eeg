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
    (with the edge candidates marked), the edge rise per candidate, the fine onset
    rise (rate 0) and the best onset rise per clock rate.

    :param estimate: One :class:`~src.preprocessing.music_labels.OffsetEstimate`.
    :param title: Figure title.
    :param zoom_s: Half-width of the zoomed panel.
    :param save_path: Where to write the figure; ``None`` writes nothing.
    :return: The figure.
    """
    fig, axes = plt.subplots(1, 5, figsize=(22, 3.6))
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

    best_fine = estimate.fine_offsets_s[int(np.nanargmax(estimate.fine_rise))]
    axes[3].plot(
        (estimate.fine_offsets_s - best_fine) * 1000, estimate.fine_rise, color="k"
    )
    axes[3].axvline(0, color="tab:red", ls="--", lw=1)
    axes[3].set_title(f"fine: onset rise at rate 0 (best {best_fine:+.3f} s)")
    axes[3].set_xlabel("offset - best (ms)")

    axes[4].plot(estimate.rate_grid_ppm, estimate.rate_rise, color="k")
    axes[4].axvline(estimate.rate_ppm, color="tab:red", ls="--", lw=1)
    axes[4].set_title(
        f"rate: onset rise (best {estimate.rate_ppm:+.1f} ppm, "
        f"offset {estimate.offset_s:+.3f} s)"
    )
    axes[4].set_xlabel("clock rate (ppm)")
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


#: Recording colours, apart from the event kinds' (:data:`_KIND_COLORS`). Up to this
#: many envelopes are drawn in colour with a legend; more go grey under their median.
_RECORDING_COLORS = (
    "tab:purple",
    "tab:orange",
    "tab:brown",
    "tab:pink",
    "tab:olive",
    "tab:cyan",
)
_MAX_COLOURED = len(_RECORDING_COLORS)


def _draw_envelopes(
    ax: plt.Axes,
    x: np.ndarray,
    curves: dict[str, np.ndarray],
    reference: np.ndarray | None,
) -> None:
    if reference is not None:
        ax.plot(x, reference, color="0.35", ls="--", lw=0.9, label="median, all")
    if len(curves) > _MAX_COLOURED:
        for curve in curves.values():
            ax.plot(x, curve, color="0.6", lw=0.4, alpha=0.5)
        median = np.median(np.stack(list(curves.values())), axis=0)
        ax.plot(x, median, color="k", lw=0.9, label=f"median of {len(curves)}")
    else:
        for (name, curve), color in zip(curves.items(), _RECORDING_COLORS):
            ax.plot(x, curve, color=color, lw=0.8, label=name)


def _event_handles(kinds: Sequence[str]) -> list[Line2D]:
    return [
        Line2D([], [], color=_KIND_COLORS.get(k, "m"), lw=1.5, label=k) for k in kinds
    ]


def plot_alignment_parts(
    envelopes: dict[str, np.ndarray],
    sfreq: float,
    placed_events: pd.DataFrame,
    alignment_kinds: Sequence[str],
    parts: dict[str, tuple[float, float]],
    *,
    locked_span_s: float = 20.0,
    locked_window_s: tuple[float, float] = (-0.1, 0.2),
    reference: np.ndarray | None = None,
    title: str = "",
    save_path: Path | None = None,
) -> Figure:
    """The placed events over stretches of the TAG envelopes, one row per stretch.

    Left: the envelopes over the stretch, with every event drawn at its placed time.
    Right: the envelopes averaged around the alignment events within
    ``±locked_span_s / 2`` of the stretch's centre. A correct placement puts the
    steepest rise of every curve at 0 ms (the peak follows ~10-20 ms later). The left panel shows whether the right events sit on the
    right sounds, the right one how precisely, to the millisecond.

    :param envelopes: TAG envelopes on the shared cropped clock
        (:func:`~src.preprocessing.music_labels.tag_envelope`), by legend name. Up to
        six are drawn in colour, more in grey under their median.
    :param sfreq: Their sampling rate.
    :param placed_events: :func:`~src.preprocessing.music_labels.place_events` output,
        at *sfreq*.
    :param alignment_kinds: Event kinds the right panels average over.
    :param parts: Row title -> ``(start, stop)`` in s on the cropped clock.
    :param locked_span_s: Span of events averaged per row, centred on the stretch.
    :param locked_window_s: Window of the event-locked average around each event.
    :param reference: An envelope drawn dashed under the others in both panels (e.g.
        the median of all recordings, beside a few selected ones).
    :param title: Figure title.
    :param save_path: Where to write the figure; ``None`` writes nothing.
    :return: The figure.
    """
    n = min(e.size for e in envelopes.values())
    w = np.arange(round(locked_window_s[0] * sfreq), round(locked_window_s[1] * sfreq))
    align_times = placed_events.loc[
        placed_events[KIND_COLUMN].isin(alignment_kinds), TIME_COLUMN
    ].to_numpy()
    fig, axes = plt.subplots(
        len(parts),
        2,
        figsize=(18, 2.8 * len(parts)),
        gridspec_kw={"width_ratios": [3, 1]},
        squeeze=False,
    )
    for (name, (start, stop)), (ax_trace, ax_locked) in zip(parts.items(), axes):
        i0, i1 = max(int(round(start * sfreq)), 0), min(int(round(stop * sfreq)), n)
        t = np.arange(i0, i1) / sfreq
        _draw_envelopes(
            ax_trace,
            t,
            {k: e[i0:i1] for k, e in envelopes.items()},
            None if reference is None else reference[i0:i1],
        )
        top = ax_trace.get_ylim()[1]
        inside = placed_events[
            (placed_events[TIME_COLUMN] >= start) & (placed_events[TIME_COLUMN] < stop)
        ]
        for kind, group in inside.groupby(KIND_COLUMN):
            # Behind the envelopes, so the onset each one marks stays visible.
            ax_trace.vlines(
                group[TIME_COLUMN],
                0,
                top,
                color=_KIND_COLORS.get(kind, "m"),
                lw=1.6 if kind in alignment_kinds else 1.0,
                ls="-" if kind in alignment_kinds else ":",
                alpha=0.45,
                zorder=0,
            )
        ax_trace.set_xlim(start, stop)
        ax_trace.set_ylim(0, top)
        ax_trace.set_title(name, loc="left", fontsize=10)
        ax_trace.set_ylabel("TAG envelope")
        handles, _ = ax_trace.get_legend_handles_labels()
        legend = ax_trace.legend(
            handles=handles + _event_handles(sorted(inside[KIND_COLUMN].unique())),
            fontsize=7,
            loc="upper right",
            ncol=2,
        )
        for line in legend.get_lines():
            line.set_linewidth(2.0)

        centre = 0.5 * (start + stop)
        span = np.abs(align_times - centre) <= locked_span_s / 2
        idx = np.round(align_times[span] * sfreq).astype(int)
        idx = idx[(idx + w[0] >= 0) & (idx + w[-1] < n)]
        if idx.size:
            ms = w / sfreq * 1000
            _draw_envelopes(
                ax_locked,
                ms,
                {k: e[idx[:, None] + w].mean(axis=0) for k, e in envelopes.items()},
                None if reference is None else reference[idx[:, None] + w].mean(axis=0),
            )
            ax_locked.axvline(0, color="tab:red", lw=1)
        ax_locked.set_title(
            f"locked to {idx.size} events, ±{locked_span_s / 2:.0f} s", fontsize=10
        )
        ax_locked.set_xlabel("time from placed event (ms)")
    axes[-1, 0].set_xlabel("time on the cropped / store clock (s)")
    fig.suptitle(title)
    fig.tight_layout()
    save_fig(fig, save_path)
    return fig


def plot_alignment_overview(
    envelopes: dict[str, np.ndarray],
    sfreq: float,
    placed_events: pd.DataFrame,
    parts: dict[str, tuple[float, float]] | None = None,
    *,
    bin_s: float = 0.1,
    title: str = "",
    save_path: Path | None = None,
) -> Figure:
    """The whole track: the envelope's loudness with every placed event under it.

    Top: the median envelope over the recordings, max-pooled in *bin_s* bins (the
    music's sections). Bottom: one rug per event kind. Shaded: the stretches
    :func:`plot_alignment_parts` zooms into.

    :param envelopes: TAG envelopes on the shared cropped clock, by name.
    :param sfreq: Their sampling rate.
    :param placed_events: :func:`~src.preprocessing.music_labels.place_events` output.
    :param parts: Stretches to shade, name -> ``(start, stop)``.
    :param bin_s: Max-pooling bin of the envelope.
    :param title: Figure title.
    :param save_path: Where to write the figure; ``None`` writes nothing.
    :return: The figure.
    """
    n = min(e.size for e in envelopes.values())
    median = np.median(np.stack([e[:n] for e in envelopes.values()]), axis=0)
    width = max(1, int(round(bin_s * sfreq)))
    pooled = median[: n // width * width].reshape(-1, width).max(axis=1)
    kinds = sorted(placed_events[KIND_COLUMN].unique())
    fig, (ax, ax_rug) = plt.subplots(
        2,
        1,
        figsize=(18, 4.5),
        sharex=True,
        gridspec_kw={"height_ratios": [3, 1]},
    )
    ax.plot((np.arange(pooled.size) + 0.5) * width / sfreq, pooled, color="0.3", lw=0.6)
    ax.set_ylabel(f"TAG envelope\n(median of {len(envelopes)}, {bin_s:g} s max)")
    ax_rug.eventplot(
        [
            placed_events.loc[placed_events[KIND_COLUMN] == k, TIME_COLUMN].to_numpy()
            for k in kinds
        ],
        colors=[_KIND_COLORS.get(k, "m") for k in kinds],
        lineoffsets=np.arange(len(kinds)),
        linelengths=0.8,
        linewidths=0.5,
    )
    ax_rug.set_yticks(np.arange(len(kinds)), kinds)
    ax_rug.set_xlabel("time on the cropped / store clock (s)")
    for name, (start, stop) in (parts or {}).items():
        for a in (ax, ax_rug):
            a.axvspan(start, stop, color="tab:orange", alpha=0.25)
        ax.text(start, ax.get_ylim()[1], name, fontsize=8, va="top", rotation=90)
    ax.set_xlim(0, n / sfreq)
    fig.suptitle(title)
    fig.tight_layout()
    save_fig(fig, save_path)
    return fig
