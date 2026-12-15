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

**References** (:data:`REFERENCES`, :func:`reference_map`). ``baseline`` is the one just
described. The music has no silent gap before an event, and the wavelet's time spread
(σ ≈ 80 ms) puts part of the event's own response into a short pre-event window, so
``centred`` drops the pre-event window: the mean over trials of the component
power, each frequency row minus its mean over the epoch and over the row's SD over
the whole recording (linear in the trials, so centring each trial first gives the
same map). The channels' time z-score makes the recording's mean the zero, but a
component's variance still depends on its filter and on the recording (``wᵀ R w``):
the SD puts every recording's map in its own SDs, as the baseline's pooled SD does. The centring removes what the beat-locked passages differ
from it by (kick passages against breakdowns), leaving only the rise and fall around
the event. It is meant for an epoch with the event in the middle that spans one
inter-event cycle (:data:`CENTRED_EPOCH_DEFAULTS`), where the epoch mean is the cycle
mean.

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
dynamics). The ISC over time (:func:`windowed_isc`, CorrCA's ratio in each window over
its every frequency and frame) gets a pointwise band from the same shifts.

**Is the difference the drug's?** The shift null tests locking, not the condition. The
condition-swap null of stage 09 does: under no condition effect a participant's two
recordings are exchangeable, so every pattern of swapped participants is an equally
likely relabelling (:meth:`MetricContext.swap_null`; :func:`swap_flips` draws them).

**A music-PCA-restricted filter** (:func:`pca_restricted_filters`). The music data
reduced to its leading principal components and read through the ASSR filter is the
filter projected onto that subspace, ``wᵀ(U Uᵀ x) = (U Uᵀ w)ᵀ x``: the part of the
filter along low-variance music directions is dropped. The basis is the channel
covariance of every recording of the piece (:func:`pooled_channel_covariance`, both
conditions, label-blind), so one restricted filter serves every condition and view.

Shapes: projected sources are ``(P, K, F, T)`` (recordings, components, frequencies,
times), onset maps ``(P, K, F, W)`` with ``W = pre + post`` epoch samples.

Method and caveats: ``docs/analyses/10-music-beats-assr-component/README.md``.
"""

from __future__ import annotations

import hashlib
import logging
import os
import time
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from src.analysis import assr_trials as at
from src.analysis import component_combination as cc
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

#: How an event-locked map is referenced (:func:`reference_map`).
REFERENCES = ("baseline", "centred")

#: Per piece, ``(pre_s, post_s)`` of the ``centred`` epoch, the event in the middle:
#: PSYTRANCE one kick period (410.9 ms, to within a sample), CLASSIC half the
#: shortest gap between beats (~0.8 s) either side.
CENTRED_EPOCH_DEFAULTS: dict[MusicTypeVariants, tuple[float, float]] = {
    MusicTypeVariants.PSYTRANCE: (0.205, 0.205),
    MusicTypeVariants.CLASSICAL: (0.4, 0.4),
}
#: Per piece, the read-outs a run makes when no epoch or reference is asked for:
#: ``(reference, pre_s, post_s)``, ``None`` for the piece's default of that reference.
#: Both references, and for PSYTRANCE the centred map also over CLASSIC's ±400 ms.
DEFAULT_READOUTS: dict[
    MusicTypeVariants, tuple[tuple[str, float | None, float | None], ...]
] = {
    MusicTypeVariants.PSYTRANCE: (
        ("centred", None, None),
        ("centred", 0.4, 0.4),
        ("baseline", None, None),
    ),
    MusicTypeVariants.CLASSICAL: (("centred", None, None), ("baseline", None, None)),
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
    :ivar recording_covariances: ``(P, C, C)`` each recording's channel covariance,
        summed over every frequency and time.
    :ivar frequency_covariances: ``(P, F, C, C)`` each recording's per-bin channel
        covariance (summed over times), from which :meth:`subset` rebuilds
        :attr:`covariances` for any subset of the recordings.
    """

    sources: np.ndarray
    covariances: np.ndarray
    n_samples: int
    participants: list[str]
    recording_covariances: np.ndarray
    frequency_covariances: np.ndarray

    def subset(self, participants: Sequence[str]) -> "ComponentProjection":
        """The projection of *participants* alone, as if only they had been read.

        :raises ValueError: If a participant was not read.
        """
        missing = [p for p in participants if p not in self.participants]
        if missing:
            raise ValueError(f"not projected: {missing}.")
        rows = [self.participants.index(p) for p in participants]
        frequency = self.frequency_covariances[rows]
        return ComponentProjection(
            sources=self.sources[rows],
            covariances=frequency.sum(axis=0),
            n_samples=self.n_samples // len(self.participants) * len(rows),
            participants=list(participants),
            recording_covariances=self.recording_covariances[rows],
            frequency_covariances=frequency,
        )


def zscored_block(
    array: np.ndarray,
    lo: int,
    hi: int,
    keep: int,
    channel_index: np.ndarray | None = None,
    log_power: bool = False,
) -> np.ndarray:
    """Bins ``lo:hi`` of one ``(C, F, T)`` recording, its first *keep* frames,
    z-scored along time per (channel, frequency) → ``(C, hi - lo, keep)`` float32.

    The input a stage-06b fit is handed (``log10`` first with *log_power*), read on
    the channels of *channel_index* (``None``: every channel, in order).
    """
    block = np.asarray(array[:, lo:hi, :keep], dtype=np.float64)
    if channel_index is not None:
        block = block[channel_index]
    if log_power:
        block = log10_power(block)
    mean = block.mean(axis=-1, keepdims=True)
    std = block.std(axis=-1, keepdims=True)
    return ((block - mean) / np.where(std == 0, 1.0, std)).astype(STORE_DTYPE)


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
    frequency_covariances = np.zeros(
        (len(participants), n_freqs, n_channels, n_channels)
    )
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
            block = zscored_block(array, lo, hi, keep, channel_index, log_power)
            sources[row, :, lo:hi] = np.tensordot(weights, block, axes=(1, 0))
            for j in range(hi - lo):
                chan = block[:, j, :]
                frequency_covariances[row, lo + j] = (chan @ chan.T).astype(np.float64)
        _logger.info(
            f"  {participant} ({row + 1}/{len(participants)}, "
            f"{time.time() - started:.0f}s)"
        )
    return ComponentProjection(
        sources=sources,
        covariances=frequency_covariances.sum(axis=0),
        n_samples=len(participants) * keep,
        participants=participants,
        recording_covariances=frequency_covariances.sum(axis=1),
        frequency_covariances=frequency_covariances,
    )


def recording_channel_covariance(
    wavelet_set: WaveletSet,
    participant: str,
    store_channels: Sequence[str],
    *,
    n_times: int | None = None,
    log_power: bool = False,
    freq_chunk: int = DEFAULT_FREQ_CHUNK,
) -> tuple[np.ndarray, int]:
    """One recording's ``(C, C)`` channel covariance of the z-scored power (the input
    :func:`project_components` projects), summed over every bin and frame, and the
    number of samples summed (bins × frames)."""
    channel_index = store_channel_index(wavelet_set, list(store_channels))
    array = wavelet_set.open(participant)
    keep = array.shape[-1] if n_times is None else min(n_times, array.shape[-1])
    n_channels = len(store_channels)
    total = np.zeros((n_channels, n_channels))
    for lo in range(0, wavelet_set.n_freqs, freq_chunk):
        hi = min(lo + freq_chunk, wavelet_set.n_freqs)
        block = zscored_block(array, lo, hi, keep, channel_index, log_power)
        flat = block.reshape(n_channels, -1).astype(np.float64)
        total += flat @ flat.T
    return total, wavelet_set.n_freqs * keep


def _covariance_cache_path(
    cache_dir: Path,
    label: str,
    participant: str,
    store_channels: Sequence[str],
    n_times: int | None,
    log_power: bool,
) -> Path:
    channels = hashlib.sha1("|".join(store_channels).encode()).hexdigest()[:8]
    frames = "full" if n_times is None else f"t{n_times}"
    power = "log" if log_power else "raw"
    return cache_dir / label / f"{participant}__{frames}__{power}__ch{channels}.npz"


def pooled_channel_covariance(
    wavelet_sets: Mapping[str, WaveletSet],
    participants: Mapping[str, Sequence[str]],
    store_channels: Sequence[str],
    *,
    n_times: int | None = None,
    log_power: bool = False,
    freq_chunk: int = DEFAULT_FREQ_CHUNK,
    cache_dir: Path | None = None,
) -> tuple[np.ndarray, int]:
    """The ``(C, C)`` channel covariance of the z-scored power, every recording
    pooled (a recording weighs by its samples), and the recordings pooled.

    Each recording's covariance is read from *cache_dir* when there, else computed
    (:func:`recording_channel_covariance`, a full read of the recording) and written
    there. The cache is keyed by the wavelet label (``<Condition>_<Music>``),
    participant, frame count, power scale and channel set.

    :param wavelet_sets: Condition → its store.
    :param participants: Condition → the recordings pooled.
    :param cache_dir: Where per-recording covariances are kept; ``None`` keeps none.
    """
    total, samples, n_recordings = None, 0, 0
    started = time.time()
    for condition, names in participants.items():
        wavelet_set = wavelet_sets[condition]
        for participant in names:
            path = None
            if cache_dir is not None:
                path = _covariance_cache_path(
                    cache_dir,
                    wavelet_set.directory.name,
                    participant,
                    store_channels,
                    n_times,
                    log_power,
                )
            if path is not None and path.exists():
                with np.load(path) as stored:
                    cov, n = stored["covariance"], int(stored["n_samples"])
            else:
                cov, n = recording_channel_covariance(
                    wavelet_set,
                    participant,
                    store_channels,
                    n_times=n_times,
                    log_power=log_power,
                    freq_chunk=freq_chunk,
                )
                if path is not None:
                    path.parent.mkdir(parents=True, exist_ok=True)
                    # A name of its own: jobs on the same piece may write at once.
                    partial = path.with_name(f"{path.stem}.{uuid.uuid4().hex}.npz")
                    np.savez(
                        partial,
                        covariance=cov,
                        n_samples=np.asarray(n),
                        channel_names=np.asarray(list(store_channels)),
                    )
                    os.replace(partial, path)
                _logger.info(
                    f"  covariance {condition} {participant} "
                    f"({time.time() - started:.0f}s)"
                )
            total = cov if total is None else total + cov
            samples += n
            n_recordings += 1
    if total is None:
        raise ValueError("no recording to pool.")
    return total / samples, n_recordings


def pca_restricted_filters(
    filters: np.ndarray, covariance: np.ndarray, n_components: int
) -> tuple[np.ndarray, np.ndarray]:
    """*filters* projected onto the leading *n_components* eigenvectors of
    *covariance*: ``w' = U Uᵀ w``, so ``w'ᵀ x = wᵀ (U Uᵀ x)`` reads the data reduced
    to those principal components.

    :param filters: ``(K, C)``.
    :param covariance: ``(C, C)`` the data's channel covariance.
    :return: ``(K, C)`` restricted filters and ``(K,)`` the correlation of each
        restricted component with the unrestricted one on data of that covariance,
        ``sqrt(Σ_{i≤N} λ_i a_i² / Σ_i λ_i a_i²)``, ``a = Uᵀ w`` (1: nothing changes).
    :raises ValueError: If *n_components* is not in ``[1, C]``.
    """
    filters = np.asarray(filters, dtype=np.float64)
    n_channels = filters.shape[1]
    if not 1 <= n_components <= n_channels:
        raise ValueError(
            f"n_components must lie in [1, {n_channels}]; got {n_components}."
        )
    evals, evecs = np.linalg.eigh(np.asarray(covariance, dtype=np.float64))
    order = np.argsort(evals)[::-1]
    evals, evecs = np.clip(evals[order], 0.0, None), evecs[:, order]
    kept = evecs[:, :n_components]
    restricted = filters @ kept @ kept.T
    weight = evals * (filters @ evecs) ** 2  # (K, C) each direction's variance share
    total = weight.sum(axis=1)
    kept_share = weight[:, :n_components].sum(axis=1)
    correlation = np.sqrt(
        np.divide(kept_share, total, out=np.ones_like(total), where=total > 0)
    )
    return restricted, correlation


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


def _check_reference(
    reference: str, baseline_mask: np.ndarray | None, n_samples: int
) -> None:
    if reference not in REFERENCES:
        raise ValueError(f"reference must be one of {REFERENCES}; got {reference!r}.")
    if reference == "baseline" and np.size(baseline_mask) != n_samples:
        raise ValueError(
            f"baseline_mask has {np.size(baseline_mask)} samples; the epoch "
            f"has {n_samples}."
        )


def recording_scale(sources: np.ndarray) -> np.ndarray:
    """``(..., 1)`` each row's SD over the whole time axis, the ``centred`` maps'
    unit; a constant row gets 1. A circular shift leaves it unchanged."""
    sd = np.asarray(sources, dtype=np.float64).std(axis=-1, keepdims=True)
    return np.where(sd > 0, sd, 1.0)


def reference_map(
    trials: np.ndarray,
    reference: str,
    baseline_mask: np.ndarray | None = None,
    scale: np.ndarray | None = None,
) -> np.ndarray:
    """One event-locked map from its trials, referenced as *reference* says.

    * ``baseline``: every trial through
      :func:`~src.analysis.assr_trials.baseline_normalise` (its own pre-event mean
      off, over the pre-event SD pooled across trials), then the median over trials.
    * ``centred``: the mean over trials, each row minus its mean over the epoch and
      over *scale*: linear in the trials, the same whichever step comes first. No
      pre-event window.

    :param trials: ``(..., N, W)`` trials, time last.
    :param baseline_mask: ``(W,)`` pre-event samples; ``baseline`` only.
    :param scale: ``centred`` only: ``(..., 1)`` the rows' unit
        (:func:`recording_scale` of the recording); ``None`` keeps the input's.
    :return: ``(..., W)`` float64.
    """
    _check_reference(reference, baseline_mask, np.shape(trials)[-1])
    if reference == "baseline":
        z, _rel, _pos = at.baseline_normalise(trials, baseline_mask)
        return np.median(z, axis=-2)
    mean = np.asarray(trials, dtype=np.float64).mean(axis=-2)
    centred = mean - mean.mean(axis=-1, keepdims=True)
    return centred if scale is None else centred / scale


def onset_tf_maps(
    sources: np.ndarray,
    onsets: np.ndarray,
    pre: int,
    post: int,
    baseline_mask: np.ndarray | None,
    reference: str = "baseline",
) -> np.ndarray:
    """Every recording's event-locked TF map (:func:`reference_map`).

    ``baseline`` is :func:`~src.analysis.assr_trials.baseline_tf_map` per recording:
    each trial minus its own pre-event mean, over the pre-event SD pooled across the
    recording's trials, and the median over trials.

    :param sources: ``(P, K, F, T)``.
    :param onsets: Event frames on the time axis; all must fit (:func:`usable_onsets`).
    :param baseline_mask: ``(pre + post,)`` pre-event samples; ``None`` for
        ``centred``.
    :return: ``(P, K, F, pre + post)``.
    """
    if np.ndim(sources) != 4:
        raise ValueError(f"sources must be (P, K, F, T); got {np.shape(sources)}.")
    _check_reference(reference, baseline_mask, pre + post)
    if reference == "baseline":
        maps = [
            at.baseline_tf_map(row, onsets, pre, post, baseline_mask) for row in sources
        ]
    else:
        maps = [
            reference_map(
                at.cut_trials(row, onsets, pre, post)[0],
                reference,
                scale=recording_scale(row),
            )
            for row in sources
        ]
    return np.stack(maps).astype(np.float32)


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
    baseline_mask: np.ndarray | None,
    shifts: np.ndarray | None = None,
    reference: str = "baseline",
) -> np.ndarray:
    """:func:`onset_tf_maps` of every recording circularly shifted along time.

    ``shifts[p]`` is the roll applied to recording *p* (``np.roll(x, s)``): its
    trial at onset ``o`` reads the unshifted samples ``o - s``, wrapping at the ends.
    With no shift and every window inside the recording this is :func:`onset_tf_maps`.

    :param sources: ``(P, K, F, T)``.
    :param shifts: ``(P,)`` samples; ``None`` shifts nothing.
    :param reference: How each map is referenced (:func:`reference_map`).
    :return: ``(P, K, F, pre + post)`` float32.
    """
    if np.ndim(sources) != 4:
        raise ValueError(f"sources must be (P, K, F, T); got {np.shape(sources)}.")
    _check_reference(reference, baseline_mask, pre + post)
    n_rec, n_times = sources.shape[0], sources.shape[-1]
    shifts = np.zeros(n_rec, dtype=int) if shifts is None else np.asarray(shifts)
    if shifts.shape != (n_rec,):
        raise ValueError(f"shifts must be ({n_rec},); got {shifts.shape}.")
    windows = np.asarray(onsets, dtype=int)[:, None] + np.arange(-pre, post)  # (N, W)
    out = np.empty((*sources.shape[:3], pre + post), dtype=np.float32)
    for row in range(n_rec):
        index = (windows - int(shifts[row])) % n_times
        recording = np.asarray(sources[row], dtype=np.float64)
        trials = recording[..., index]  # (K, F, N, W)
        scale = recording_scale(recording) if reference == "centred" else None
        out[row] = reference_map(trials, reference, baseline_mask, scale)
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
    axis counting as samples and each component centred over all of them, as there.
    A roll changes no recording's own mean or variance, so only the sum across
    recordings is recomputed per set of shifts.

    :param recordings: ``(K, ..., T)`` arrays (views are fine; never copied whole).
    """

    def __init__(self, recordings: Sequence[np.ndarray]) -> None:
        if len(recordings) < 2:
            raise ValueError(f"ISC needs >= 2 recordings; got {len(recordings)}.")
        self.recordings = list(recordings)
        n_k = self.recordings[0].shape[0]
        self.within = np.zeros(n_k)
        self.mean_sum = np.zeros(n_k)
        n_t = self.recordings[0].shape[-1]
        #: ``(R, K, T)`` each recording's sum, and sum of squares, over its
        #: non-time axes: what a window's within term needs (:meth:`window_within`).
        self.frame_sum = np.empty((len(self.recordings), n_k, n_t))
        self.frame_sq = np.empty_like(self.frame_sum)
        for row, y in enumerate(self.recordings):
            y = np.asarray(y, dtype=np.float64).reshape(n_k, -1, n_t)
            mean = y.mean(axis=(1, 2))
            self.within += ((y - mean[:, None, None]) ** 2).sum(axis=(1, 2))
            self.mean_sum += mean
            self.frame_sum[row] = y.sum(axis=1)
            self.frame_sq[row] = (y**2).sum(axis=1)
        self.n_rows = int(np.prod(self.recordings[0].shape[1:-1], dtype=int))

    def total(self, shifts: Sequence[int] | None = None) -> np.ndarray:
        """``(K, ..., T)`` the centred sum over recordings, *i* rolled by
        ``shifts[i]``."""
        shifts = [0] * len(self.recordings) if shifts is None else list(shifts)
        if len(shifts) != len(self.recordings):
            raise ValueError(
                f"{len(shifts)} shifts for {len(self.recordings)} recordings."
            )
        total = np.zeros(self.recordings[0].shape)
        for y, shift in zip(self.recordings, shifts):
            _roll_add(total, y, int(shift))  # float32 adds into float64, no copy
        n_k = total.shape[0]
        # A roll keeps every mean: centre the sum once.
        total -= self.mean_sum.reshape(n_k, *([1] * (total.ndim - 1)))
        return total

    @staticmethod
    def ratio(total: np.ndarray, within: np.ndarray, n_recordings: int) -> np.ndarray:
        """``(K,)`` the ISC from a centred sum, its within term and its count."""
        n_k = total.shape[0]
        between = ((total**2).reshape(n_k, -1).sum(axis=-1) - within) / (
            n_recordings - 1
        )
        return between / np.where(within == 0, 1.0, within)

    def __call__(self, shifts: Sequence[int] | None = None) -> np.ndarray:
        """``(K,)`` ISC with recording *i* rolled by ``shifts[i]``."""
        return self.ratio(self.total(shifts), self.within, len(self.recordings))

    def window_within(
        self, starts: np.ndarray, width: int, shifts: Sequence[int] | None = None
    ) -> np.ndarray:
        """``(K, W)`` the within term of every window, each recording centred
        over the window's samples (every non-time row and frame)."""
        frame_sum = _roll_rows(self.frame_sum, shifts)
        frame_sq = _roll_rows(self.frame_sq, shifts)
        n = self.n_rows * width
        w_sum = _window_sums(frame_sum, starts, width)
        return (_window_sums(frame_sq, starts, width) - w_sum**2 / n).sum(axis=0)

    @staticmethod
    def window_ratio(
        total: np.ndarray,
        within: np.ndarray,
        n_recordings: int,
        starts: np.ndarray,
        width: int,
    ) -> np.ndarray:
        """``(K, W)`` the ISC of every window from a (rolled) sum over recordings and
        :meth:`window_within`. A constant offset of *total* cancels in each window."""
        n_k, n_t = total.shape[0], total.shape[-1]
        flat = total.reshape(n_k, -1, n_t)
        n = flat.shape[1] * width
        t_sum = _window_sums(flat.sum(axis=1), starts, width)
        t_sq = _window_sums((flat**2).sum(axis=1), starts, width)
        between = (t_sq - t_sum**2 / n - within) / (n_recordings - 1)
        return between / np.where(within == 0, 1.0, within)


def _window_sums(x: np.ndarray, starts: np.ndarray, width: int) -> np.ndarray:
    """Every window's sum along the last axis from one cumulative sum."""
    c = np.concatenate([np.zeros((*x.shape[:-1], 1)), np.cumsum(x, axis=-1)], -1)
    return c[..., starts + width] - c[..., starts]


def window_starts(n_times: int, width: int, step: int) -> np.ndarray:
    """Start samples of the ``width``-sample windows, ``step`` apart.

    :raises ValueError: If no window fits.
    """
    if width < 2 or step < 1 or width > n_times:
        raise ValueError(f"width={width}, step={step} do not fit {n_times} samples.")
    return np.arange(0, n_times - width + 1, step)


def windowed_isc(
    sources: np.ndarray,
    width: int,
    step: int,
    shifts: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """The CorrCA ISC of every sliding window, as the fit measures it.

    In each window, :func:`~src.analysis.corrca.projected_isc` of the window's
    slice: every frequency and frame of the window a sample, each recording's
    component centred over them, between- over within-recording covariance. The
    rows are the projections of the per-(channel, frequency) z-scored power, as the
    CorrCA fit's input was. Computed from cumulative sums, so a null can afford it.

    :param sources: ``(P, K, F, T)``.
    :param width: Window length in samples.
    :param step: Hop in samples.
    :param shifts: ``(P,)`` circular roll of each recording; ``None`` none.
    :return: ``(K, n_windows)`` ISC and ``(n_windows,)`` window start samples.
    """
    isc = ShiftedIsc(list(sources))
    starts = window_starts(np.shape(sources)[-1], width, step)
    shifts_list = None if shifts is None else list(shifts)
    return (
        isc.window_ratio(
            isc.total(shifts_list),
            isc.window_within(starts, width, shifts_list),
            len(isc.recordings),
            starts,
            width,
        ),
        starts,
    )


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
    :param baseline_mask: ``(pre + post,)`` pre-event samples; ``None`` for
        ``centred``.
    :param window_mask: ``(pre + post,)`` epoch samples the onset metrics read.
    :param bin_width: Samples per whole-recording bin.
    :param isc_window: ``(width, step)`` samples of the ISC over time
        (:meth:`evaluate`); ``None`` skips it.
    :param reference: How the onset maps are referenced (:func:`reference_map`).
    """

    def __init__(
        self,
        sources_by_condition: Mapping[str, np.ndarray],
        onsets_by_condition: Mapping[str, np.ndarray],
        conditions: Sequence[str],
        *,
        pre: int,
        post: int,
        baseline_mask: np.ndarray | None,
        window_mask: np.ndarray,
        bin_width: int,
        paired: bool,
        isc_window: tuple[int, int] | None = None,
        reference: str = "baseline",
    ) -> None:
        _check_reference(reference, baseline_mask, pre + post)
        self.conditions = list(conditions)
        self.n_times = min(np.shape(sources_by_condition[c])[-1] for c in conditions)
        self.sources = {
            c: sources_by_condition[c][..., : self.n_times] for c in self.conditions
        }
        self.onsets = {c: np.asarray(onsets_by_condition[c]) for c in self.conditions}
        self.pre, self.post = pre, post
        self.reference = reference
        self.baseline_mask = (
            None if baseline_mask is None else np.asarray(baseline_mask, dtype=bool)
        )
        self.window_mask = np.asarray(window_mask, dtype=bool)
        self.bin_width = int(bin_width)
        self.paired = paired and len(self.conditions) == 2
        self.binned = {
            c: binned_maps(self.sources[c], bin_width) for c in self.conditions
        }
        self.isc = {
            c: ShiftedIsc([self.sources[c][p] for p in range(len(self.sources[c]))])
            for c in self.conditions
        }
        self.isc_width = None if isc_window is None else int(isc_window[0])
        self.isc_starts = (
            None
            if isc_window is None
            else window_starts(self.n_times, int(isc_window[0]), int(isc_window[1]))
        )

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
                self.reference,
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
        """Metric → ``(K,)``; :meth:`evaluate` without the ISC over time."""
        return self.evaluate(shifts, onset_maps)[0]

    def evaluate(
        self,
        shifts: Mapping[str, np.ndarray] | None = None,
        onset_maps: Mapping[str, np.ndarray] | None = None,
    ) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
        """Every metric with recording *p* of condition *c* rolled by
        ``shifts[c][p]`` samples (``None``: unshifted). *onset_maps* reuses maps
        already built for the same shifts.

        :return: Metric → ``(K,)``, and group (each condition, :data:`JOINED`) →
            ``(K, windows)`` the ISC over time (empty without *isc_window*).
        """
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

        rolls = {
            c: None if shifts is None else list(shifts[c]) for c in self.conditions
        }
        totals = {c: isc.total(rolls[c]) for c, isc in self.isc.items()}
        groups = {
            c: (totals[c], isc.within, len(isc.recordings))
            for c, isc in self.isc.items()
        }
        if len(self.conditions) > 1:
            # The pooled ISC from the conditions' own sums, read once.
            groups[JOINED] = (
                sum(totals.values()),
                sum(isc.within for isc in self.isc.values()),
                sum(len(isc.recordings) for isc in self.isc.values()),
            )
        for name, (total, within, n_rec) in groups.items():
            out[f"isc__{name}"] = ShiftedIsc.ratio(total, within, n_rec)

        isc_time: dict[str, np.ndarray] = {}
        if self.isc_starts is not None:
            starts, width = self.isc_starts, self.isc_width
            within_t = {
                c: isc.window_within(starts, width, rolls[c])
                for c, isc in self.isc.items()
            }
            if len(self.conditions) > 1:
                within_t[JOINED] = sum(within_t.values())
            for name, (total, _within, n_rec) in groups.items():
                isc_time[name] = ShiftedIsc.window_ratio(
                    total, within_t[name], n_rec, starts, width
                )
        return out, isc_time

    def swap_null(
        self, flips: np.ndarray, onset_maps: Mapping[str, np.ndarray] | None = None
    ) -> dict[str, np.ndarray]:
        """The condition metrics under every relabelling of the paired cohort.

        :param flips: ``(M, P)`` boolean, 1 = the participant's conditions swapped
            (:func:`swap_flips`; row 0 the observed labelling).
        :param onset_maps: The unshifted :meth:`onset_maps`, if already built.
        :return: Metric → ``(M, K)``: ``onset_contrast``, ``whole_contrast`` (as in
            :meth:`evaluate`), ``onset_snr_difference``, ``whole_snr_difference`` and
            ``isc_difference`` (first condition's minus second's).
        :raises ValueError: Without a paired two-condition cohort.
        """
        if not self.paired:
            raise ValueError("the swap null needs a paired two-condition cohort.")
        first, second = self.conditions
        if onset_maps is None:
            onset_maps = self.onset_maps()
        out = {}
        for prefix, maps in (
            (
                "onset",
                {c: onset_maps[c][..., self.window_mask] for c in self.conditions},
            ),
            ("whole", self.binned),
        ):
            null = swap_map_null(maps[first], maps[second], flips)
            out[f"{prefix}_contrast"] = null["contrast"]
            out[f"{prefix}_snr_difference"] = null["snr_difference"]
        isc_first, isc_second = SwapIsc(self.sources[first], self.sources[second])(
            flips
        )
        out["isc_difference"] = isc_first - isc_second
        return out


# ---------------------------------------------------------------------------
# The condition-swap null (stage 09's relabelling)
# ---------------------------------------------------------------------------

#: Relabellings the swap null draws by default. A cohort with no more than this many
#: (``2^P <= N``; P <= 13) is enumerated exactly instead. 10,000 resolve p to 1e-4 at a
#: tenth of the cost of all 2^17 (the whole-recording maps dominate: ~1.5 vs ~20 min
#: per component on PSYTRANCE).
DEFAULT_N_SWAPS = 10_000
#: The largest cohort ``n_swaps=None`` enumerates (2^17 = 131,072 relabellings).
MAX_EXACT_SWAP_PARTICIPANTS = 17
#: Relabellings handled at once by :func:`swap_map_null` (bounds its memory).
_SWAP_BLOCK = 256
#: Swap-null metrics read two-sided: signed differences with no expected direction.
SWAP_TWO_SIDED = ("onset_snr_difference", "whole_snr_difference", "isc_difference")


def swap_flips(
    n_participants: int,
    n_swaps: int | None = DEFAULT_N_SWAPS,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, bool]:
    """``(flips, exact)``: ``(M, P)`` boolean relabellings, row 0 the observed one.

    All ``2^P`` when that is no more than *n_swaps*, otherwise *n_swaps* drawn at
    random. ``n_swaps=None`` enumerates all ``2^P`` up to
    :data:`MAX_EXACT_SWAP_PARTICIPANTS`, and draws ``2^17`` above it.
    """
    limit = 2**MAX_EXACT_SWAP_PARTICIPANTS if n_swaps is None else n_swaps
    if 2**n_participants <= limit:
        return cc.swap_patterns(n_participants), True
    n = 2**MAX_EXACT_SWAP_PARTICIPANTS if n_swaps is None else n_swaps
    return cc.swap_patterns(n_participants, n, rng), False


def _energy(total: np.ndarray, sum_sq: np.ndarray, n: int) -> np.ndarray:
    return (cc.moderated_t_from_sums(total, sum_sq, n) ** 2).mean(axis=-1)


def swap_map_null(
    first: np.ndarray, second: np.ndarray, flips: np.ndarray
) -> dict[str, np.ndarray]:
    """The map energies of every relabelling of a paired cohort.

    A swapped participant gives its second map to the first condition and vice versa:
    the paired difference changes sign and each condition's sums move by that
    participant's difference, so a block of relabellings is one matrix product.

    :param first: ``(P, K, ...)`` maps of the first condition (e.g. Placebo).
    :param second: The same of the second, participants in the same order.
    :param flips: ``(M, P)`` boolean, 1 = swapped (:func:`swap_flips`).
    :return: ``contrast`` ``(M, K)``, the energy of the paired first − second t
        (:func:`pc.map_energy` ``separation``); ``snr_difference`` ``(M, K)``, the
        first condition's SNR energy minus the second's.
    """
    first = np.asarray(first, dtype=np.float64)
    second = np.asarray(second, dtype=np.float64)
    if first.shape != second.shape:
        raise ValueError(f"paired maps differ: {first.shape} vs {second.shape}.")
    n_p, n_k = first.shape[:2]
    flips = np.asarray(flips, dtype=np.float64)
    if flips.ndim != 2 or flips.shape[1] != n_p:
        raise ValueError(f"flips must be (M, {n_p}); got {flips.shape}.")
    out = {k: np.empty((flips.shape[0], n_k)) for k in ("contrast", "snr_difference")}
    for k in range(n_k):
        x1 = first[:, k].reshape(n_p, -1)
        x2 = second[:, k].reshape(n_p, -1)
        diff, moved, moved_sq = x1 - x2, x2 - x1, x2**2 - x1**2
        diff_sq = (diff**2).sum(axis=0)
        s1, q1 = x1.sum(axis=0), (x1**2).sum(axis=0)
        s2, q2 = x2.sum(axis=0), (x2**2).sum(axis=0)
        for lo in range(0, flips.shape[0], _SWAP_BLOCK):
            block = flips[lo : lo + _SWAP_BLOCK]
            rows = slice(lo, lo + block.shape[0])
            out["contrast"][rows, k] = _energy((1.0 - 2.0 * block) @ diff, diff_sq, n_p)
            shift, shift_sq = block @ moved, block @ moved_sq
            out["snr_difference"][rows, k] = _energy(
                s1 + shift, q1 + shift_sq, n_p
            ) - _energy(s2 - shift, q2 - shift_sq, n_p)
    return out


class SwapIsc:
    """Both conditions' group ISC under any relabelling of a paired cohort.

    With every recording centred (per component, over all its samples), a swap moves
    ``d_p = c_second,p − c_first,p`` from one group's sum to the other's:

        ||T_1'||² = ||T_1||² + 2 Σ_p f_p <T_1, d_p> + Σ_pq f_p f_q <d_p, d_q>

    and ``T_2' = T_2 − Σ_p f_p d_p``, so every relabelling's ISC follows from ``(P, P)``
    inner products read once, in frequency rows. Exact: equals
    :func:`~src.analysis.corrca.projected_isc` of the relabelled groups.

    :param first: ``(P, K, F, T)`` the first condition's sources.
    :param second: The same of the second, participants in the same order.
    """

    def __init__(self, first: np.ndarray, second: np.ndarray) -> None:
        if np.shape(first) != np.shape(second) or np.ndim(first) != 4:
            raise ValueError(
                f"need two (P, K, F, T) arrays of one shape; got {np.shape(first)} "
                f"and {np.shape(second)}."
            )
        n_p, n_k, n_f, _ = np.shape(first)
        if n_p < 2:
            raise ValueError(f"ISC needs >= 2 participants; got {n_p}.")
        self.n_participants = n_p
        means = [
            np.stack(
                [
                    np.asarray(x[p], dtype=np.float64).mean(axis=(1, 2))
                    for p in range(n_p)
                ]
            )
            for x in (first, second)
        ]  # (P, K) each
        self.gram = np.zeros((n_k, n_p, n_p))
        self.cross_first = np.zeros((n_k, n_p))
        self.cross_second = np.zeros((n_k, n_p))
        self.norm_first = np.zeros(n_k)
        self.norm_second = np.zeros(n_k)
        self.within_first = np.zeros((n_p, n_k))
        self.within_second = np.zeros((n_p, n_k))
        for f in range(n_f):
            c1 = np.asarray(first[:, :, f], dtype=np.float64) - means[0][..., None]
            c2 = np.asarray(second[:, :, f], dtype=np.float64) - means[1][..., None]
            t1, t2, d = c1.sum(axis=0), c2.sum(axis=0), c2 - c1  # (K,T), (P,K,T)
            self.gram += np.einsum("pkt,qkt->kpq", d, d)
            self.cross_first += np.einsum("kt,pkt->kp", t1, d)
            self.cross_second += np.einsum("kt,pkt->kp", t2, d)
            self.norm_first += (t1**2).sum(axis=-1)
            self.norm_second += (t2**2).sum(axis=-1)
            self.within_first += (c1**2).sum(axis=-1)
            self.within_second += (c2**2).sum(axis=-1)

    def __call__(self, flips: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """``(isc_first, isc_second)``, each ``(M, K)``, for ``(M, P)`` *flips*."""
        f = np.asarray(flips, dtype=np.float64)
        quad = np.einsum("mp,kpq,mq->mk", f, self.gram, f)
        moved = f @ (self.within_second - self.within_first)  # (M, K)
        w1 = self.within_first.sum(axis=0) + moved
        w2 = self.within_second.sum(axis=0) - moved
        tot1 = self.norm_first + 2.0 * f @ self.cross_first.T + quad
        tot2 = self.norm_second - 2.0 * f @ self.cross_second.T + quad
        return _isc_from_norms(tot1, w1, self.n_participants), _isc_from_norms(
            tot2, w2, self.n_participants
        )


def _isc_from_norms(total_sq: np.ndarray, within: np.ndarray, n: int) -> np.ndarray:
    return (total_sq - within) / (n - 1) / np.where(within == 0, 1.0, within)


def swap_null_table(
    null: Mapping[str, np.ndarray],
    *,
    exact: bool,
    two_sided: Sequence[str] = SWAP_TWO_SIDED,
    component_prefix: str = "CC",
) -> pd.DataFrame:
    """Every swap-null metric against its relabellings; row 0 is the observed one.

    ``p`` is ``mean(null >= observed)``, or ``mean(|null| >= |observed|)`` for the
    *two_sided* metrics; the observed labelling counts, so ``p >= 1 / M``.

    :param null: Metric → ``(M, K)`` (:meth:`MetricContext.swap_null`).
    :return: One row per (metric, component), components named by position.
    """
    records = []
    for metric, values in null.items():
        values = np.asarray(values, dtype=float)
        sided = metric in two_sided
        for k in range(values.shape[1]):
            sample, obs = values[:, k], values[0, k]
            tol = 1e-9 * max(1.0, abs(obs))
            hits = np.abs(sample) >= abs(obs) - tol if sided else sample >= obs - tol
            sd = sample.std(ddof=1)
            records.append(
                {
                    "metric": metric,
                    "component": f"{component_prefix} {k + 1}",
                    "observed": obs,
                    "null_mean": sample.mean(),
                    "null_sd": sd,
                    "null_q025": np.quantile(sample, 0.025),
                    "null_q95": np.quantile(sample, 0.95),
                    "null_q975": np.quantile(sample, 0.975),
                    "z": (obs - sample.mean()) / sd if sd > 0 else np.nan,
                    "p": float(hits.mean()),
                    "two_sided": sided,
                    "n_relabellings": int(sample.size),
                    "exact": exact,
                }
            )
    return pd.DataFrame.from_records(records)
