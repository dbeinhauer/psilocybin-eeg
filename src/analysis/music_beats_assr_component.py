"""
Stage 10 — an ASSR CorrCA component read on the music, locked to the music's beats.

A stage-06b CorrCA store holds spatial filters fitted on the ASSR wavelet power. Here
one of them (CC 1 by default) is applied, unchanged, to the music-listening recordings:
every recording's wavelet power is z-scored along time per (channel, frequency), as the
fit's input was, and projected through the filter, giving one ``(F, T)`` component
power map per recording. Around every annotated music event (psytrance kicks,
classical beats, ...) the map is cut into trials, each trial normalised by its
pre-event window (:func:`~src.analysis.assr_trials.baseline_normalise`) and the median
over trials kept: the stage-06b/09 onset-locked TF map, with music events as onsets.

Besides the maps it computes the component's inter-subject correlation on the music
(per frequency and over the whole map) and its forward pattern on the music data,
``A = R w / (wᵀ R w)``, ``R`` the channel covariance of the z-scored music power. The
pattern shows how the ASSR-fitted filter's output projects onto the scalp *during
music*, beside the pattern stored with the ASSR fit.

**Is anything locked?** Every metric — the onset map's and the whole recording's TF
energies (Placebo SNR, Placebo − Psilocybin) and the ISC — is recomputed with the
*same* filter on the same data, each recording circularly shifted by its own random
lag (:class:`MetricContext`): the shift destroys the alignment with the events and
across listeners, and nothing else (each recording keeps its spectrum and its own
dynamics). The ISC over time (:func:`windowed_loo_isc`, on the frequency-mean of the
z-scored rows) gets a pointwise band from the same shifts.

Shapes: projected sources are ``(P, K, F, T)`` (recordings, components, frequencies,
times), onset maps ``(P, K, F, W)`` with ``W = pre + post`` epoch samples.

Method and caveats: ``docs/analyses/10-music-beats-assr-component/README.md``.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.analysis import assr_trials as at
from src.analysis import pick_comparison as pc
from src.analysis.assr_variants import store_channel_index
from src.analysis.corrca import forward_patterns, leave_one_out_isc, projected_isc
from src.analysis.wavelet_ica import log10_power
from src.definitions.fields import MusicTypeVariants
from src.io.wavelet_store import STORE_DTYPE, WaveletSet
from src.preprocessing.music_labels import FRAME_COLUMN, UNCERTAIN_COLUMN

_logger = logging.getLogger(__name__)

STAGE = "10-music-beats-assr-component"
#: Fewer usable events than this in a recording is refused: a median over a handful
#: of trials is not a TF map.
MIN_EVENTS = 5
#: Frequency bins read from the memory-mapped store at once (bounds peak memory: one
#: 195-channel, 120k-frame recording is ~0.5 GB per 5 bins in float32).
DEFAULT_FREQ_CHUNK = 5
#: Pseudo-condition of every recording of both conditions pooled.
JOINED = "joined"


@dataclass(frozen=True)
class EpochDefaults:
    """An epoch ``[-pre_s, post_s)`` and its pre-event baseline ``(lo, hi)`` (s)."""

    pre_s: float
    post_s: float
    baseline: tuple[float, float]


#: Per piece, the epoch that fits between two events. Kicks and off-beat bass notes
#: alternate ~205 ms apart (146 BPM), so one event's epoch spans 200 ms; classical
#: beats come >= ~0.8 s apart. The baseline stops short of the onset.
EPOCH_DEFAULTS: dict[MusicTypeVariants, EpochDefaults] = {
    MusicTypeVariants.PSYTRANCE: EpochDefaults(0.05, 0.15, (-0.05, -0.02)),
    MusicTypeVariants.CLASSICAL: EpochDefaults(0.25, 0.53, (-0.25, -0.05)),
}


# ---------------------------------------------------------------------------
# Events and epochs
# ---------------------------------------------------------------------------


def event_frames(
    events: pd.DataFrame,
    *,
    drop_uncertain: bool = True,
    min_gap_s: float | None = None,
    sfreq: float | None = None,
) -> np.ndarray:
    """The onset frames of a :func:`~src.preprocessing.music_labels.load_music_events`
    table (loaded with ``sfreq``), sorted and unique.

    :param events: Events with a ``frame`` column.
    :param drop_uncertain: Drop the events the labellers marked as doubtful.
    :param min_gap_s: Drop every event closer than this to the previous kept one
        (needs *sfreq*); ``None`` keeps them all.
    :param sfreq: Frame rate, for *min_gap_s*.
    :return: ``(N,)`` int frames.
    :raises ValueError: If *events* has no ``frame`` column, or *min_gap_s* is given
        without *sfreq*.
    """
    if FRAME_COLUMN not in events:
        raise ValueError(
            f"events need a {FRAME_COLUMN!r} column (load them with sfreq=...)."
        )
    kept = events
    if drop_uncertain and UNCERTAIN_COLUMN in kept:
        kept = kept[~kept[UNCERTAIN_COLUMN].astype(bool)]
    frames = np.unique(kept[FRAME_COLUMN].to_numpy(dtype=int))
    if min_gap_s is None or frames.size < 2:
        return frames
    if sfreq is None:
        raise ValueError("min_gap_s needs sfreq.")
    gap = min_gap_s * sfreq
    selected = [int(frames[0])]
    for frame in frames[1:]:
        if frame - selected[-1] >= gap:
            selected.append(int(frame))
    return np.asarray(selected, dtype=int)


def epoch_samples(pre_s: float, post_s: float, sfreq: float) -> tuple[int, int]:
    """``(pre, post)`` sample counts of an epoch ``[-pre_s, post_s)``.

    :raises ValueError: If either side is not positive.
    """
    if pre_s <= 0 or post_s <= 0:
        raise ValueError(f"pre_s and post_s must be positive; got {pre_s}, {post_s}.")
    return int(round(pre_s * sfreq)), int(round(post_s * sfreq))


def usable_onsets(onsets: np.ndarray, n_times: int, pre: int, post: int) -> np.ndarray:
    """The onsets whose whole ``[-pre, post)`` window lies on an ``n_times`` axis.

    :raises ValueError: If fewer than :data:`MIN_EVENTS` remain.
    """
    onsets = np.asarray(onsets, dtype=int)
    kept = onsets[(onsets - pre >= 0) & (onsets + post <= n_times)]
    if kept.size < MIN_EVENTS:
        raise ValueError(
            f"only {kept.size} event window(s) of {pre + post} samples fit the "
            f"{n_times}-sample axis; at least {MIN_EVENTS} are needed."
        )
    return kept


# ---------------------------------------------------------------------------
# Projection through the stored filters
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ComponentProjection:
    """One condition's recordings read through fixed spatial filters.

    :ivar sources: ``(P, K, F, T)`` float32 projections of the z-scored power.
    :ivar covariances: ``(F, C, C)`` channel covariance of the z-scored power per
        frequency, summed over recordings and times (divide by :attr:`n_samples`).
    :ivar n_samples: Samples summed into each frequency's covariance.
    :ivar participants: Participant per row of :attr:`sources`.
    """

    sources: np.ndarray
    covariances: np.ndarray
    n_samples: int
    participants: list[str]


def project_components(
    wavelet_set: WaveletSet,
    participants: Sequence[str],
    filters: np.ndarray,
    store_channels: Sequence[str],
    *,
    n_times: int | None = None,
    log_power: bool = False,
    freq_chunk: int = DEFAULT_FREQ_CHUNK,
) -> ComponentProjection:
    """Read every recording at every frequency once and project it through *filters*.

    Each recording's power is z-scored along time per (channel, frequency), after
    ``log10`` with *log_power* — what a stage-06b fit was handed — and the z-score is
    per bin, so reading a few bins at a time changes nothing. The channel covariance
    of the same z-scored block is accumulated per bin for the music forward pattern.

    :param filters: ``(K, C)`` filters on *store_channels*.
    :param store_channels: The store's channel axis; the cache is read on it.
    :param n_times: Keep only the first this many frames (a quick run).
    :param log_power: The store was fitted on ``log10`` power.
    :param freq_chunk: Bins read at once.
    :return: A :class:`ComponentProjection`.
    :raises ValueError: If *filters* does not match *store_channels*, or a store
        channel is missing from the cache.
    """
    filters = np.asarray(filters, dtype=np.float64)
    if filters.ndim != 2 or filters.shape[1] != len(store_channels):
        raise ValueError(
            f"filters must be (K, {len(store_channels)}); got {filters.shape}."
        )
    if freq_chunk < 1:
        raise ValueError(f"freq_chunk must be >= 1; got {freq_chunk}.")
    participants = list(participants)
    channel_index = store_channel_index(wavelet_set, list(store_channels))
    available = wavelet_set.open(participants[0]).shape[-1]
    keep = available if n_times is None else min(n_times, available)
    n_freqs, n_channels = wavelet_set.n_freqs, len(store_channels)
    sources = np.empty(
        (len(participants), filters.shape[0], n_freqs, keep), STORE_DTYPE
    )
    covariances = np.zeros((n_freqs, n_channels, n_channels))
    weights = filters.astype(STORE_DTYPE)
    started = time.time()
    for row, participant in enumerate(participants):
        array = wavelet_set.open(participant)
        if array.shape[-1] < keep:
            raise ValueError(
                f"{participant}: {array.shape[-1]} frames, fewer than the {keep} "
                "of the first recording; one label shares one time base."
            )
        for lo in range(0, n_freqs, freq_chunk):
            hi = min(lo + freq_chunk, n_freqs)
            block = np.asarray(array[:, lo:hi, :keep], dtype=np.float64)
            if channel_index is not None:
                block = block[channel_index]
            if log_power:
                block = log10_power(block)
            mean = block.mean(axis=-1, keepdims=True)
            std = block.std(axis=-1, keepdims=True)
            block = ((block - mean) / np.where(std == 0, 1.0, std)).astype(STORE_DTYPE)
            sources[row, :, lo:hi] = np.tensordot(weights, block, axes=(1, 0))
            for j in range(hi - lo):
                chan = block[:, j, :]
                covariances[lo + j] += (chan @ chan.T).astype(np.float64)
        _logger.info(
            f"  {participant} ({row + 1}/{len(participants)}, "
            f"{time.time() - started:.0f}s)"
        )
    return ComponentProjection(
        sources=sources,
        covariances=covariances,
        n_samples=len(participants) * keep,
        participants=participants,
    )


def music_patterns(
    covariances: np.ndarray,
    n_samples: int,
    filters: np.ndarray,
    freq_indices: Sequence[int] | None = None,
) -> np.ndarray:
    """Forward patterns of *filters* under the music data's channel covariance.

    ``A = R W (Wᵀ R W)⁻¹``, ``R`` averaged over the chosen bins: for one filter the
    covariance of the channels with the component, scaled to unit component variance.

    :param covariances: ``(F, C, C)`` summed per-bin covariances
        (:attr:`ComponentProjection.covariances`, or several conditions' summed).
    :param n_samples: Samples summed into each bin.
    :param filters: ``(K, C)``.
    :param freq_indices: Bins to pool; ``None`` pools all.
    :return: ``(K, C)`` patterns.
    """
    covariances = np.asarray(covariances, dtype=np.float64)
    if covariances.ndim != 3 or covariances.shape[1] != covariances.shape[2]:
        raise ValueError(f"covariances must be (F, C, C); got {covariances.shape}.")
    picked = covariances if freq_indices is None else covariances[list(freq_indices)]
    cov = picked.sum(axis=0) / (n_samples * picked.shape[0])
    return forward_patterns(cov, np.asarray(filters, dtype=np.float64).T)


def pattern_correlation(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Row-wise Pearson correlation of two ``(K, C)`` map stacks → ``(K,)``."""
    a = np.asarray(a, dtype=float) - np.mean(a, axis=-1, keepdims=True)
    b = np.asarray(b, dtype=float) - np.mean(b, axis=-1, keepdims=True)
    den = np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1)
    return np.einsum("kc,kc->k", a, b) / np.where(den == 0, 1.0, den)


# ---------------------------------------------------------------------------
# Event-locked maps
# ---------------------------------------------------------------------------


def onset_tf_maps(
    sources: np.ndarray,
    onsets: np.ndarray,
    pre: int,
    post: int,
    baseline_mask: np.ndarray,
) -> np.ndarray:
    """Every recording's event-locked TF map in units of its pre-event SD.

    :func:`~src.analysis.assr_trials.baseline_tf_map` per recording: each trial
    minus its own pre-event mean, over the pre-event SD pooled across the recording's
    trials, and the median over trials.

    :param sources: ``(P, K, F, T)``.
    :param onsets: Event frames on the time axis; all must fit (:func:`usable_onsets`).
    :param baseline_mask: ``(pre + post,)`` pre-event samples.
    :return: ``(P, K, F, pre + post)``.
    """
    if np.ndim(sources) != 4:
        raise ValueError(f"sources must be (P, K, F, T); got {np.shape(sources)}.")
    if np.size(baseline_mask) != pre + post:
        raise ValueError(
            f"baseline_mask has {np.size(baseline_mask)} samples; the epoch "
            f"has {pre + post}."
        )
    return np.stack(
        [at.baseline_tf_map(row, onsets, pre, post, baseline_mask) for row in sources]
    ).astype(np.float32)


def window_values(
    maps: np.ndarray,
    participants: Sequence[str],
    condition: str,
    freqs: np.ndarray,
    epoch_times: np.ndarray,
    interval: tuple[float, float],
) -> pd.DataFrame:
    """Mean of each onset map over a post-event window, per frequency.

    :param maps: ``(P, K, F, W)`` :func:`onset_tf_maps`.
    :param interval: ``(lo, hi)`` seconds after the event, ``hi`` exclusive.
    :return: Columns ``participant``, ``condition``, ``component`` (1-based),
        ``frequency``, ``window``, ``value``.
    :raises ValueError: If the window holds no epoch sample.
    """
    maps = np.asarray(maps, dtype=float)
    lo, hi = interval
    mask = (epoch_times >= lo - 1e-9) & (epoch_times < hi - 1e-9)
    if not mask.any():
        raise ValueError(f"window {lo:g}-{hi:g} s holds no epoch sample.")
    values = maps[..., mask].mean(axis=-1)  # (P, K, F)
    n_p, n_k, n_f = values.shape
    return pd.DataFrame(
        {
            "participant": np.repeat(list(participants), n_k * n_f),
            "condition": condition,
            "component": np.tile(np.repeat(np.arange(1, n_k + 1), n_f), n_p),
            "frequency": np.tile(np.asarray(freqs, dtype=float), n_p * n_k),
            "window": f"{lo:g}-{hi:g}s",
            "value": values.ravel(),
        }
    )


# ---------------------------------------------------------------------------
# Synchrony on the music
# ---------------------------------------------------------------------------


def frequency_isc(
    sources_by_condition: Mapping[str, np.ndarray],
    participants_by_condition: Mapping[str, Sequence[str]],
    freqs: np.ndarray,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The ISC of each component at each frequency, within each condition.

    Every recording of a condition shares the music's clock, so a component's power
    at one frequency can be correlated across listeners frame by frame. Group ISC is
    the CorrCA ratio (:func:`~src.analysis.corrca.projected_isc`), per participant
    the leave-one-out correlation with the others' mean.

    :param sources_by_condition: Condition → ``(P_c, K, F, T)``.
    :param participants_by_condition: Condition → participant per row.
    :return: ``(group, per_participant)``: ``component`` (1-based), ``frequency``,
        ``condition``, ``isc``, ``n_subjects``; and ``component``, ``frequency``,
        ``condition``, ``participant``, ``loo_isc``.
    """
    freqs = np.asarray(freqs, dtype=float)
    group_frames, subject_frames = [], []
    for condition, sources in sources_by_condition.items():
        participants = list(participants_by_condition[condition])
        n_p, n_k, n_f, n_t = np.shape(sources)
        if n_p != len(participants) or n_f != freqs.size:
            raise ValueError(
                f"{condition!r}: sources {np.shape(sources)} do not match "
                f"{len(participants)} participant(s) and {freqs.size} frequencies."
            )
        flat = np.asarray(sources).reshape(n_p, n_k * n_f, n_t)
        isc = projected_isc(flat).reshape(n_k, n_f)
        loo = leave_one_out_isc(flat).reshape(n_p, n_k, n_f)
        component = np.repeat(np.arange(1, n_k + 1), n_f)
        frequency = np.tile(freqs, n_k)
        group_frames.append(
            pd.DataFrame(
                {
                    "component": component,
                    "frequency": frequency,
                    "condition": condition,
                    "isc": isc.ravel(),
                    "n_subjects": n_p,
                }
            )
        )
        subject_frames.append(
            pd.DataFrame(
                {
                    "component": np.tile(component, n_p),
                    "frequency": np.tile(frequency, n_p),
                    "condition": condition,
                    "participant": np.repeat(participants, n_k * n_f),
                    "loo_isc": loo.ravel(),
                }
            )
        )
    return (
        pd.concat(group_frames, ignore_index=True),
        pd.concat(subject_frames, ignore_index=True),
    )


# ---------------------------------------------------------------------------
# Bookkeeping
# ---------------------------------------------------------------------------


def stack_conditions(
    by_condition: Mapping[str, np.ndarray],
    participants_by_condition: Mapping[str, Sequence[str]],
    conditions: Sequence[str],
) -> tuple[np.ndarray, list[str], list[str]]:
    """Lay per-condition ``(P_c, ...)`` arrays on one recording axis.

    Unlike :func:`~src.analysis.iva_condition_comparison.stack_conditions_on_subject_axis`
    the conditions may hold different participants (an unpaired cohort).

    :return: ``(stacked, row participants, row conditions)``.
    """
    stacked = np.concatenate([np.asarray(by_condition[c]) for c in conditions])
    rows_participants = [p for c in conditions for p in participants_by_condition[c]]
    rows_conditions = [c for c in conditions for _ in participants_by_condition[c]]
    return stacked, rows_participants, rows_conditions


def cohort(
    participants_by_condition: Mapping[str, Sequence[str]],
    *,
    paired: bool,
    n_subjects: int | None = None,
) -> dict[str, list[str]]:
    """Each condition's participants: all of them, or only those in every condition.

    :param n_subjects: Keep the first this many (sorted) of each condition.
    :raises ValueError: If a condition is left with fewer than two participants.
    """
    lists = {c: sorted(set(ps)) for c, ps in participants_by_condition.items()}
    if paired and len(lists) > 1:
        shared = sorted(set.intersection(*(set(ps) for ps in lists.values())))
        lists = {c: list(shared) for c in lists}
    if n_subjects is not None:
        lists = {c: ps[:n_subjects] for c, ps in lists.items()}
    for condition, ps in lists.items():
        if len(ps) < 2:
            raise ValueError(f"{condition}: need at least two participants; got {ps}.")
    return lists


# ---------------------------------------------------------------------------
# Metrics under circular shifts (the fixed-filter time-shift null)
# ---------------------------------------------------------------------------


def circular_onset_maps(
    sources: np.ndarray,
    onsets: np.ndarray,
    pre: int,
    post: int,
    baseline_mask: np.ndarray,
    shifts: np.ndarray | None = None,
) -> np.ndarray:
    """:func:`onset_tf_maps` of every recording circularly shifted along time.

    ``shifts[p]`` is the roll applied to recording *p* (``np.roll(x, s)``): its
    trial at onset ``o`` reads the unshifted samples ``o - s``, wrapping at the ends.
    With no shift and every window inside the recording this is :func:`onset_tf_maps`.

    :param sources: ``(P, K, F, T)``.
    :param shifts: ``(P,)`` samples; ``None`` shifts nothing.
    :return: ``(P, K, F, pre + post)`` float32.
    """
    if np.ndim(sources) != 4:
        raise ValueError(f"sources must be (P, K, F, T); got {np.shape(sources)}.")
    n_rec, n_times = sources.shape[0], sources.shape[-1]
    shifts = np.zeros(n_rec, dtype=int) if shifts is None else np.asarray(shifts)
    if shifts.shape != (n_rec,):
        raise ValueError(f"shifts must be ({n_rec},); got {shifts.shape}.")
    windows = np.asarray(onsets, dtype=int)[:, None] + np.arange(-pre, post)  # (N, W)
    out = np.empty((*sources.shape[:3], pre + post), dtype=np.float32)
    for row in range(n_rec):
        index = (windows - int(shifts[row])) % n_times
        trials = np.asarray(sources[row], dtype=np.float64)[..., index]  # (K,F,N,W)
        z, _rel, _pos = at.baseline_normalise(trials, baseline_mask)
        out[row] = np.median(z, axis=-2)
    return out


def binned_maps(sources: np.ndarray, width: int) -> np.ndarray:
    """``(P, K, F, B)`` the whole recording averaged in ``width``-sample bins (the
    tail that fills no bin is dropped).

    :raises ValueError: If fewer than two bins fit.
    """
    n_bins = np.shape(sources)[-1] // width
    if width < 1 or n_bins < 2:
        raise ValueError(f"{np.shape(sources)[-1]} samples leave {n_bins} bin(s).")
    cut = np.asarray(sources[..., : n_bins * width], dtype=np.float64)
    return cut.reshape(*cut.shape[:-1], n_bins, width).mean(axis=-1)


def _roll_rows(array: np.ndarray, shifts: np.ndarray | None) -> np.ndarray:
    if shifts is None:
        return array
    return np.stack([np.roll(row, int(s), axis=-1) for row, s in zip(array, shifts)])


def _roll_add(acc: np.ndarray, y: np.ndarray, shift: int) -> None:
    """``acc += np.roll(y, shift, axis=-1)`` without materialising the roll."""
    n = y.shape[-1]
    shift %= n
    if shift == 0:
        acc += y
        return
    acc[..., shift:] += y[..., : n - shift]
    acc[..., :shift] += y[..., n - shift :]


class ShiftedIsc:
    """The group ISC of ``(K, ...)`` recordings, each optionally rolled along time.

    The CorrCA ratio of :func:`~src.analysis.corrca.projected_isc`, every trailing
    axis counting as samples. A roll changes no recording's own mean or variance,
    so only the sum across recordings is recomputed per set of shifts.

    :param recordings: ``(K, ..., T)`` arrays (views are fine; never copied whole).
    """

    def __init__(self, recordings: Sequence[np.ndarray]) -> None:
        if len(recordings) < 2:
            raise ValueError(f"ISC needs >= 2 recordings; got {len(recordings)}.")
        self.recordings = list(recordings)
        n_k = self.recordings[0].shape[0]
        self.within = np.zeros(n_k)
        self.mean_sum = np.zeros(self.recordings[0].shape[:-1])
        for y in self.recordings:
            y = np.asarray(y, dtype=np.float64)
            mean = y.mean(axis=-1)
            self.within += ((y - mean[..., None]) ** 2).reshape(n_k, -1).sum(axis=-1)
            self.mean_sum += mean

    def __call__(self, shifts: Sequence[int] | None = None) -> np.ndarray:
        """``(K,)`` ISC with recording *i* rolled by ``shifts[i]``."""
        shifts = [0] * len(self.recordings) if shifts is None else list(shifts)
        if len(shifts) != len(self.recordings):
            raise ValueError(
                f"{len(shifts)} shifts for {len(self.recordings)} recordings."
            )
        total = np.zeros(self.recordings[0].shape)
        for y, shift in zip(self.recordings, shifts):
            _roll_add(total, np.asarray(y, dtype=np.float64), int(shift))
        total -= self.mean_sum[..., None]  # a roll keeps every mean: centre once
        n_k = total.shape[0]
        between = ((total**2).reshape(n_k, -1).sum(axis=-1) - self.within) / (
            len(self.recordings) - 1
        )
        return between / np.where(self.within == 0, 1.0, self.within)


def frequency_mean_signal(sources: np.ndarray) -> np.ndarray:
    """``(P, K, T)``: each ``(p, k, f)`` row z-scored along time, then averaged over
    frequencies, so every frequency row weighs the same."""
    if np.ndim(sources) != 4:
        raise ValueError(f"sources must be (P, K, F, T); got {np.shape(sources)}.")
    out = np.empty((*np.shape(sources)[:2], np.shape(sources)[-1]))
    for row, recording in enumerate(sources):
        x = np.asarray(recording, dtype=np.float64)
        std = x.std(axis=-1, keepdims=True)
        out[row] = (
            (x - x.mean(axis=-1, keepdims=True)) / np.where(std == 0, 1, std)
        ).mean(axis=1)
    return out


def windowed_loo_isc(
    signals: np.ndarray,
    width: int,
    step: int,
    shifts: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Sliding-window leave-one-out ISC, the mean over participants per window.

    The same quantity as :func:`~src.analysis.isc.compute_sliding_window_isc`
    (Pearson r of each participant with the mean of the others), vectorised so a
    null can recompute it hundreds of times.

    :param signals: ``(P, K, T)``.
    :param width: Window length in samples.
    :param step: Hop in samples.
    :param shifts: ``(P,)`` circular roll of each recording first; ``None`` none.
    :return: ``(K, n_windows)`` ISC and ``(n_windows,)`` window start samples.
    """
    signals = _roll_rows(np.asarray(signals, dtype=np.float64), shifts)
    n_p, _n_k, n_t = signals.shape
    if n_p < 2:
        raise ValueError(f"ISC needs >= 2 recordings; got {n_p}.")
    if width < 2 or step < 1 or width > n_t:
        raise ValueError(f"width={width}, step={step} do not fit {n_t} samples.")
    starts = np.arange(0, n_t - width + 1, step)
    views = np.lib.stride_tricks.sliding_window_view(signals, width, axis=-1)[
        :, :, starts
    ]  # (P, K, W, width)
    y = views - views.mean(axis=-1, keepdims=True)
    others = y.sum(axis=0, keepdims=True) - y
    num = np.einsum("pkwt,pkwt->pkw", y, others)
    den = np.sqrt(
        np.einsum("pkwt,pkwt->pkw", y, y) * np.einsum("pkwt,pkwt->pkw", others, others)
    )
    r = num / np.where(den == 0, 1.0, den)
    return r.mean(axis=0), starts


def draw_shifts(
    n_surrogates: int,
    n_recordings: Mapping[str, int],
    n_times: int,
    min_shift: int,
    rng: np.random.Generator,
) -> dict[str, np.ndarray]:
    """Condition → ``(N, P_c)`` independent shifts in ``[min_shift, T - min_shift]``.

    Every recording, of either condition, gets its own lag, so a surrogate keeps no
    alignment with the events, across listeners or between a participant's two
    recordings.
    """
    if n_surrogates < 1:
        raise ValueError(f"n_surrogates must be >= 1; got {n_surrogates}.")
    if min_shift < 0 or n_times - 2 * min_shift < 0:
        raise ValueError(f"min_shift={min_shift} leaves no shift in {n_times} samples.")
    return {
        c: rng.integers(
            min_shift, n_times - min_shift, size=(n_surrogates, n), endpoint=True
        )
        for c, n in n_recordings.items()
    }


class MetricContext:
    """Every stage-10 metric of one music type, for any set of circular shifts.

    Metrics (each ``(K,)``, one value per component):

    * ``onset_snr__<c>`` — the energy (mean moderated t², :func:`pc.map_energy`)
      of the one-sample t of condition *c*'s onset maps over *window_mask*; also
      for :data:`JOINED`, every recording of both conditions;
    * ``onset_contrast`` — the same of the paired first − second condition t;
    * ``whole_snr__<c>``, ``whole_contrast`` — the same on the whole recording's
      binned maps (time-z-scored, so a nonzero mean bin is one shared by listeners);
    * ``isc__<c>`` — the group ISC over every frequency and frame.

    The contrasts need a paired cohort (the same participants, in order). Both
    conditions are cut to the shorter timeline, so their frames are the same moments
    of the music.

    :param sources_by_condition: Condition → ``(P_c, K, F, T)``.
    :param onsets_by_condition: Condition → event frames, all windows inside.
    :param window_mask: ``(pre + post,)`` epoch samples the onset metrics read.
    :param bin_width: Samples per whole-recording bin.
    """

    def __init__(
        self,
        sources_by_condition: Mapping[str, np.ndarray],
        onsets_by_condition: Mapping[str, np.ndarray],
        conditions: Sequence[str],
        *,
        pre: int,
        post: int,
        baseline_mask: np.ndarray,
        window_mask: np.ndarray,
        bin_width: int,
        paired: bool,
    ) -> None:
        self.conditions = list(conditions)
        self.n_times = min(np.shape(sources_by_condition[c])[-1] for c in conditions)
        self.sources = {
            c: sources_by_condition[c][..., : self.n_times] for c in self.conditions
        }
        self.onsets = {c: np.asarray(onsets_by_condition[c]) for c in self.conditions}
        self.pre, self.post = pre, post
        self.baseline_mask = np.asarray(baseline_mask, dtype=bool)
        self.window_mask = np.asarray(window_mask, dtype=bool)
        self.bin_width = int(bin_width)
        self.paired = paired and len(self.conditions) == 2
        self.binned = {
            c: binned_maps(self.sources[c], bin_width) for c in self.conditions
        }
        groups = {
            c: [self.sources[c][p] for p in range(len(self.sources[c]))]
            for c in self.conditions
        }
        if len(self.conditions) > 1:
            groups[JOINED] = [y for c in self.conditions for y in groups[c]]
        self.isc = {name: ShiftedIsc(rows) for name, rows in groups.items()}

    def onset_maps(
        self, shifts: Mapping[str, np.ndarray] | None = None
    ) -> dict[str, np.ndarray]:
        """Condition → ``(P_c, K, F, W)`` onset maps under *shifts*."""
        return {
            c: circular_onset_maps(
                self.sources[c],
                self.onsets[c],
                self.pre,
                self.post,
                self.baseline_mask,
                None if shifts is None else shifts[c],
            )
            for c in self.conditions
        }

    def _map_metrics(
        self, maps: Mapping[str, np.ndarray], prefix: str
    ) -> dict[str, np.ndarray]:
        out = {}
        for c in self.conditions:
            out[f"{prefix}_snr__{c}"] = pc.map_energy(maps[c], maps[c], "snr")
        if len(self.conditions) > 1:
            pooled = np.concatenate([maps[c] for c in self.conditions])
            out[f"{prefix}_snr__{JOINED}"] = pc.map_energy(pooled, pooled, "snr")
        if self.paired:
            first, second = (maps[c] for c in self.conditions)
            out[f"{prefix}_contrast"] = pc.map_energy(first, second, "separation")
        return out

    def __call__(
        self,
        shifts: Mapping[str, np.ndarray] | None = None,
        onset_maps: Mapping[str, np.ndarray] | None = None,
    ) -> dict[str, np.ndarray]:
        """Metric → ``(K,)`` with recording *p* of condition *c* rolled by
        ``shifts[c][p]`` samples (``None``: unshifted). *onset_maps* reuses maps
        already built for the same shifts."""
        if onset_maps is None:
            onset_maps = self.onset_maps(shifts)
        out = self._map_metrics(
            {c: m[..., self.window_mask] for c, m in onset_maps.items()}, "onset"
        )
        whole = {
            c: self.binned[c]
            if shifts is None
            else _roll_rows(
                self.binned[c], np.round(shifts[c] / self.bin_width).astype(int)
            )
            for c in self.conditions
        }
        out.update(self._map_metrics(whole, "whole"))
        for name, isc in self.isc.items():
            if shifts is None:
                out[f"isc__{name}"] = isc()
            elif name == JOINED:
                out[f"isc__{name}"] = isc(
                    np.concatenate([shifts[c] for c in self.conditions])
                )
            else:
                out[f"isc__{name}"] = isc(shifts[name])
        return out
