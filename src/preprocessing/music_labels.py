"""
Align the hand-labelled music events (beats, kicks, bass, sections) to the EEG.

The labels live in ``data/events/psilo_music/events_<MusicType>.csv``, one file per
piece (:meth:`~src.definitions.constants.ProjectPaths.get_music_labels_path`):
``time_ms`` holds the event time in ms on the audio file's own clock, ``label`` the
label text. The
EEG never saw that clock. Each recording's TAG channel carries the music as it was
played, and stage 00 cropped every recording of one ``<Condition>_<MusicType>`` label
to a common window (:mod:`src.preprocessing.time_alignment`). One offset and one clock
rate per label therefore map the label clock onto the cropped clock::

    t_cropped = (1 + rate_ppm * 1e-6) * t_label + offset

The rate is there because the TAG is the music as the sound card played it, sampled by
the EEG amplifier: two independent crystal clocks. Against the label (audio-file) clock
the music in every recording runs ~22 ppm short, the same in both pieces, both
conditions and every session. A single offset leaves that as a linear drift of ~8-10 ms
over the piece (±4-5 ms around its middle). With the rate the event-locked lag stays
within ~1 ms of the TAG from the first event to the last.

Both are estimated per recording from the recording's cropped TAG in four steps:

1. **coarse**: over ``±max_offset_s``, add two z-scored cross-correlations of the TAG
   with the labels, each decisive where the other is blind:

   - *onset*: TAG onset strength against an impulse train at the label times. It
     pins an expressively timed piece (the classical one) to one beat. Against a
     strictly periodic kick (146 BPM) every 411 ms lag scores almost the same.
   - *structure*: slow TAG loudness (~1 s smoothing) against the label-event
     density. Breakdowns make it peak at the right offset, which breaks that tie, but
     it is too smooth to resolve one beat, and it is nearly flat where the beat
     density never changes.

   For the psytrance track the two still leave the neighbouring kicks within a few
   hundredths of a z of the peak. Over ~1000 periodic kicks a one-beat shift
   changes almost nothing.
2. **edges**: the events at section edges are what a one-beat shift does break.
   Shifted early, the first kick after a breakdown lands in the breakdown. Shifted
   late, the last kick before one does. Among ``coarse + k * beat`` for
   ``|k| <= edge_beats``, keep the one whose weaker edge (entry or exit) still shows
   an onset. This needs ``min_edges`` breakdowns. Fewer (the classical piece has one)
   leave the coarse pick, whose onset term already pinned the beat.
3. **fine**: within ``±fine_search_s`` of the coarse offset, keep the offset at which
   the event-locked TAG envelope rises most sharply at 0 ms. ``fine_search_s`` stays
   below half the median interval between alignment events, so this step cannot hop
   to a neighbouring beat. (The median, not the minimum: the psytrance labels hold
   a syncopated passage, 253-272 s, whose kicks fall half a beat off the main grid.
   A few close pairs cannot pull an average over ~1000 kicks.)
4. **rate**: the same onset rise, maximised jointly over the clock rate
   (``±max_rate_ppm``) and the offset (``±rate_search_s`` around the fine pick). The
   rate stretches the labels about their middle, so the two barely trade off. Over a
   ~400 s piece, 60 ppm moves the ends by 12 ms, far less than half a beat.

Every recording of one label shares the cropped clock, so their offsets must agree to
a few ms, and their rates to a few ppm. That agreement is the check that both the TAG
alignment and this one held.
In absolute terms the offset runs a few ms early (~7 ms on synthetic bursts): the
zero-phase band-pass spreads each onset's envelope slightly ahead of it. The bias is the
same in every recording, so it never misaligns them, and it is under two 250 Hz frames.

The cropped clock is also the store's: the concatenated array and the wavelet store
are the cropped recordings resampled to 250 Hz with time zero kept, so an event at
``t_cropped`` sits at frame ``round(t_cropped * sfreq_store)``. The 1000 -> 250 Hz
resampling is an exact factor with time zero kept, so it adds no drift of its own.
"""

from __future__ import annotations

import logging
import os
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import mne
import numpy as np
import pandas as pd
from scipy.signal import butter, hilbert, sosfiltfilt

from src.definitions.constants import ProjectPaths
from src.definitions.fields import (
    ChannelTypes,
    ConditionVariants,
    ExclusionCategories,
    ExperimentNames,
    MusicEventKinds,
    MusicTypeVariants,
    PreprocessedDataVariants,
    SingleDataMetadata,
)
from src.definitions.mappings import RAW_CHANNEL_NAMES
from src.io.loading import concatenated_dir, get_preprocessing_results_path
from src.io.parsing import DatasetParser
from src.preprocessing.time_alignment import TimeAligner

_logger = logging.getLogger(__name__)

#: Event kinds the offset is fitted on, per piece: the sharpest, most regular onsets.
ALIGNMENT_EVENT_KINDS: dict[MusicTypeVariants, tuple[MusicEventKinds, ...]] = {
    MusicTypeVariants.CLASSICAL: (MusicEventKinds.BEAT,),
    MusicTypeVariants.PSYTRANCE: (MusicEventKinds.KICK,),
}

#: Minimum non-music time (s) every track keeps before and after its music: the coarse
#: preprocessing crop never trims into it, and the time alignment refuses a crop
#: without it (:func:`check_music_margins`).
MUSIC_MARGIN_S = 1.0

#: Columns of a label file (:meth:`ProjectPaths.get_music_labels_path`).
FILE_TIME_COLUMN = "time_ms"
FILE_LABEL_COLUMN = "label"
#: Columns of the events table :func:`load_music_labels` returns.
LABEL_TIME_COLUMN = "label_time_s"
KIND_COLUMN = "kind"
TEXT_COLUMN = "text"
ACCENT_COLUMN = "accent"
UNCERTAIN_COLUMN = "uncertain"
#: Columns :func:`place_events` adds.
TIME_COLUMN = "time_s"
FRAME_COLUMN = "frame"

_SECTION_RE = re.compile(r"^E\d+\b")


# ---------------------------------------------------------------------------
# Label files
# ---------------------------------------------------------------------------


def classify_label(text: str) -> MusicEventKinds:
    """The event kind of one label text.

    Classical rows are ``"Samples  Location N"`` / ``"Ticks    Location N"`` beat
    markers, with ``*``/``+`` accents and ``?`` doubts written in. Psytrance rows start
    with ``Kick``, ``Basa`` (bass) or a section id ``E01 - ...``, often followed by a
    note in Czech.

    :raises ValueError: If the text fits none of these.
    """
    stripped = text.strip()
    if stripped == "Start":
        return MusicEventKinds.START
    if "Location" in stripped:
        return MusicEventKinds.BEAT
    if _SECTION_RE.match(stripped):
        return MusicEventKinds.SECTION
    if stripped.startswith("Kick"):
        return MusicEventKinds.KICK
    if stripped.startswith("Basa"):
        return MusicEventKinds.BASS
    raise ValueError(f"Unrecognised music label {text!r}.")


def load_music_labels(
    music_type: MusicTypeVariants, path: Path | None = None
) -> pd.DataFrame:
    """The hand-labelled events of one piece, on the label file's own clock.

    A section row whose text names a kick (``"E01 - Kick, bassline"``) also opens on a
    kick, so it adds a :attr:`~MusicEventKinds.KICK` row at the same time. Without
    that row, the kick grid would miss the first beat of every section.

    :param music_type: The piece.
    :param path: The label file. ``None`` uses
        :meth:`~src.definitions.constants.ProjectPaths.get_music_labels_path`.
    :return: One row per event, sorted by time: ``label_time_s``, ``kind`` (a
        :class:`MusicEventKinds` value), ``text`` (the raw label), ``accent`` (a ``*``
        or ``+`` mark) and ``uncertain`` (a ``?`` mark).
    :raises FileNotFoundError: If the label file has not been exported.
    :raises ValueError: If a row has no numeric time or the times are not increasing.
    """
    path = ProjectPaths.get_music_labels_path(music_type) if path is None else path
    if not Path(path).exists():
        raise FileNotFoundError(
            f"No music labels at {path}; export them from the original spreadsheets "
            "with scripts/run_music_labels_export.py."
        )
    table = pd.read_csv(path, dtype=str, keep_default_na=False)
    missing = {FILE_TIME_COLUMN, FILE_LABEL_COLUMN} - set(table.columns)
    if missing:
        raise ValueError(f"{path}: no {sorted(missing)} column(s).")
    records = []
    # Line numbers as an editor shows them: the header is line 1.
    for line, raw_time, text in zip(
        range(2, len(table) + 2), table[FILE_TIME_COLUMN], table[FILE_LABEL_COLUMN]
    ):
        try:
            time_s = float(raw_time) / 1000.0
        except ValueError as err:
            raise ValueError(
                f"{path}: line {line} has no numeric time ({raw_time!r})."
            ) from err
        kind = classify_label(text)
        marks = {
            ACCENT_COLUMN: "*" in text or "+" in text,
            UNCERTAIN_COLUMN: "?" in text,
        }
        records.append(
            {
                LABEL_TIME_COLUMN: time_s,
                KIND_COLUMN: kind.value,
                TEXT_COLUMN: text,
                **marks,
            }
        )
        if kind == MusicEventKinds.SECTION and "kick" in text.lower():
            records.append({**records[-1], KIND_COLUMN: MusicEventKinds.KICK.value})
    events = pd.DataFrame.from_records(records)
    if not events[LABEL_TIME_COLUMN].is_monotonic_increasing:
        raise ValueError(f"{path}: event times are not increasing.")
    return events.sort_values(LABEL_TIME_COLUMN, kind="stable").reset_index(drop=True)


def alignment_times(events: pd.DataFrame, music_type: MusicTypeVariants) -> np.ndarray:
    """Label-clock times (s) of the events the offset is fitted on."""
    kinds = {k.value for k in ALIGNMENT_EVENT_KINDS[music_type]}
    times = events.loc[events[KIND_COLUMN].isin(kinds), LABEL_TIME_COLUMN]
    return np.unique(times.to_numpy(dtype=float))


def music_span(
    events: pd.DataFrame, music_type: MusicTypeVariants
) -> tuple[float, float]:
    """Label-clock start and end (s) of the music.

    From the first alignment event (first beat / kick) to one median interval after
    the last, since the last beat lasts a beat. Against the TAG loudness this matches
    the sound to a few hundred ms: Boyce 0.34-378.3 s (TAG: 0-378), Prasense
    20.27-479.3 s (TAG: 20.7-479.0, ~1 s smoothing).
    """
    times = alignment_times(events, music_type)
    return float(times[0]), float(times[-1] + np.median(np.diff(times)))


# ---------------------------------------------------------------------------
# Offset estimate
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class OffsetEstimate:
    """One recording's label-clock -> cropped-clock mapping, with its diagnostics.

    :ivar offset_s: The final offset, at ``t_label = 0``
        (``t_cropped = (1 + rate_ppm * 1e-6) * t_label + offset_s``,
        :func:`label_to_cropped`).
    :ivar rate_ppm: The final clock rate, in ppm.
    :ivar coarse_s: The coarse offset (peak of :attr:`coarse_score`).
    :ivar coarse_margin: Peak score minus the best score farther than
        ``fine_search_s`` from it, in z units. Near 0 means the neighbouring beat fits
        about as well: the coarse pick is ambiguous.
    :ivar coarse_lags_s: Offsets the coarse score was evaluated at.
    :ivar coarse_score: ``onset_z + structure_z`` at each.
    :ivar onset_z: The z-scored onset cross-correlation.
    :ivar structure_z: The z-scored structure cross-correlation, on the same offsets.
    :ivar edge_candidates_s: Offsets ``coarse + k * beat`` the edge step compared;
        empty when the labels hold fewer than ``min_edges`` breakdowns.
    :ivar edge_rise: Per candidate, the smaller of the mean onset rise at the entry
        events and at the exit events.
    :ivar edge_s: The edge step's pick (= :attr:`coarse_s` when it was skipped).
    :ivar fine_offsets_s: Offsets the onset rise was evaluated at (rate 0).
    :ivar fine_rise: Event-locked envelope rise at 0 ms (post minus pre window), in
        units of the envelope's median.
    :ivar rate_grid_ppm: Rates the rate step evaluated.
    :ivar rate_rise: Per rate, the best onset rise over the step's offsets.
    :ivar locked_times_s: Times of the event-locked envelope average.
    :ivar locked_mean: The event-locked envelope average at the final mapping.
    :ivar n_events: Alignment events inside the recording at the final mapping.
    """

    offset_s: float
    rate_ppm: float
    coarse_s: float
    coarse_margin: float
    coarse_lags_s: np.ndarray
    coarse_score: np.ndarray
    onset_z: np.ndarray
    structure_z: np.ndarray
    edge_candidates_s: np.ndarray
    edge_rise: np.ndarray
    edge_s: float
    fine_offsets_s: np.ndarray
    fine_rise: np.ndarray
    rate_grid_ppm: np.ndarray
    rate_rise: np.ndarray
    locked_times_s: np.ndarray
    locked_mean: np.ndarray
    n_events: int


def label_to_cropped(
    label_times_s: np.ndarray | pd.Series | float,
    offset_s: float,
    rate_ppm: float = 0.0,
) -> np.ndarray | pd.Series | float:
    """Label-clock times on the cropped clock: ``(1 + rate_ppm * 1e-6) * t + offset``."""
    return label_times_s * (1.0 + rate_ppm * 1e-6) + offset_s


def tag_envelope(
    tag: np.ndarray, sfreq: float, band: tuple[float, float] = (20.0, 450.0)
) -> np.ndarray:
    """Amplitude envelope of the band-passed TAG, normalised to its median."""
    high = min(band[1], 0.45 * sfreq)
    sos = butter(4, [band[0], high], btype="band", fs=sfreq, output="sos")
    env = np.abs(hilbert(sosfiltfilt(sos, np.asarray(tag, dtype=float))))
    return env / np.median(env)


def _xcorr_offsets(
    signal: np.ndarray, train: np.ndarray, rate: float, max_offset_s: float
) -> tuple[np.ndarray, np.ndarray]:
    # train is on the label clock, signal on the cropped clock:
    # r(o) = corr(signal(t), train(t - o)) over the zero-padded overlap.
    a = (signal - signal.mean()) / signal.std()
    b = (train - train.mean()) / train.std()
    n = a.size + b.size
    cc = np.fft.irfft(np.fft.rfft(a, n) * np.conj(np.fft.rfft(b, n)), n) / a.size
    lags = np.arange(n)
    lags[lags > n // 2] -= n
    offsets = lags / rate
    keep = np.abs(offsets) <= max_offset_s
    order = np.argsort(offsets[keep])
    return offsets[keep][order], cc[keep][order]


def _event_train(
    event_times_s: np.ndarray, rate: float, pad_s: float, kernel: np.ndarray
) -> np.ndarray:
    train = np.zeros(int(np.ceil((event_times_s.max() + pad_s) * rate)) + 1)
    np.add.at(train, np.round(event_times_s * rate).astype(int), 1.0)
    return np.convolve(train, kernel, mode="same")


def _zscore(x: np.ndarray) -> np.ndarray:
    return (x - x.mean()) / x.std()


def onset_xcorr(
    envelope: np.ndarray,
    sfreq: float,
    event_times_s: np.ndarray,
    *,
    max_offset_s: float = 60.0,
    rate: float = 100.0,
    jitter_s: float = 0.015,
) -> tuple[np.ndarray, np.ndarray]:
    """Correlation of the TAG onset strength with the label events, per offset.

    Onset strength is the half-wave rectified time derivative of the log envelope
    (low-passed at 30 Hz), the standard novelty curve. The label events are impulses
    blurred by a Gaussian of *jitter_s*, the labels' own timing precision.

    :param envelope: TAG envelope at *sfreq* (:func:`tag_envelope`).
    :param sfreq: Its sampling rate.
    :param event_times_s: Label-clock event times.
    :param max_offset_s: Offsets searched, ``±``.
    :param rate: Rate (Hz) the correlation is evaluated at.
    :param jitter_s: Gaussian blur of the event impulses.
    :return: ``(offsets_s, r)``.
    """
    step = max(1, int(round(sfreq / rate)))
    rate = sfreq / step
    sos = butter(4, min(30.0, 0.45 * rate), fs=sfreq, output="sos")
    log_env = np.log(np.maximum(sosfiltfilt(sos, envelope)[::step], 1e-6))
    onset = np.maximum(np.diff(log_env, prepend=log_env[0]), 0.0)

    sigma = jitter_s * rate
    half = int(np.ceil(4 * sigma))
    kernel = np.exp(-0.5 * (np.arange(-half, half + 1) / sigma) ** 2)
    train = _event_train(event_times_s, rate, 1.0, kernel)
    return _xcorr_offsets(onset, train, rate, max_offset_s)


def structure_xcorr(
    envelope: np.ndarray,
    sfreq: float,
    event_times_s: np.ndarray,
    *,
    max_offset_s: float = 60.0,
    smooth_s: float = 1.0,
    rate: float = 20.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Correlation of the slow TAG loudness with the label-event density, per offset.

    :param envelope: TAG envelope at *sfreq* (:func:`tag_envelope`).
    :param sfreq: Its sampling rate.
    :param event_times_s: Label-clock event times.
    :param max_offset_s: Offsets searched, ``±``.
    :param smooth_s: Smoothing of both sides; longer than a beat, shorter than a
        section.
    :param rate: Rate (Hz) the correlation is evaluated at.
    :return: ``(offsets_s, r)``.
    """
    step = max(1, int(round(sfreq / rate)))
    rate = sfreq / step
    sos = butter(2, 1.0 / smooth_s, fs=sfreq, output="sos")
    loud = np.log(np.maximum(sosfiltfilt(sos, envelope)[::step], 1e-6))

    width = max(1, int(round(smooth_s * rate)))
    train = _event_train(event_times_s, rate, smooth_s, np.ones(width) / width)
    return _xcorr_offsets(loud, train, rate, max_offset_s)


def mean_rise(
    cumsum: np.ndarray, times_s: np.ndarray, sfreq: float, width: int
) -> float:
    """Mean onset rise of the envelope at *times_s*: post minus pre window mean.

    The alignment criterion of the fine and rate steps, and the least content-biased
    lag measure of the three tried (onset correlation, envelope peak, rise).

    :param cumsum: ``np.concatenate([[0], np.cumsum(envelope)])``.
    :param times_s: Event times on the envelope's clock.
    :param sfreq: The envelope's sampling rate.
    :param width: Pre/post window length in samples.
    :return: The mean rise, NaN if no event has both windows inside the envelope.
    """
    # Mean over events of env[i : i+w].mean() - env[i-w : i].mean(), via the cumsum.
    starts = np.round(times_s * sfreq).astype(int)
    starts = starts[(starts - width >= 0) & (starts + width < cumsum.size - 1)]
    if starts.size == 0:
        return float("nan")
    post = cumsum[starts + width] - cumsum[starts]
    pre = cumsum[starts] - cumsum[starts - width]
    return float(((post - pre) / width).mean())


def section_edges(
    event_times_s: np.ndarray, gap_s: float
) -> tuple[np.ndarray, np.ndarray]:
    """The events right after (entries) and right before (exits) a gap of *gap_s*."""
    t = np.sort(np.asarray(event_times_s, dtype=float))
    before = np.diff(t, prepend=-np.inf)
    after = np.diff(t, append=np.inf)
    entries = t[(before >= gap_s) & np.isfinite(before)]
    exits = t[(after >= gap_s) & np.isfinite(after)]
    return entries, exits


def estimate_offset(
    tag: np.ndarray,
    sfreq: float,
    event_times_s: np.ndarray,
    *,
    max_offset_s: float = 60.0,
    smooth_s: float = 1.0,
    edge_gap_s: float = 1.5,
    edge_beats: int = 2,
    min_edges: int = 3,
    fine_search_s: float = 0.15,
    rise_s: float = 0.03,
    band: tuple[float, float] = (20.0, 450.0),
    max_rate_ppm: float = 60.0,
    rate_step_ppm: float = 0.5,
    rate_search_s: float = 0.02,
    locked_window_s: tuple[float, float] = (-0.3, 0.5),
) -> OffsetEstimate:
    """Label-clock -> cropped-clock offset and clock rate of one recording.

    :param tag: The cropped recording's TAG channel.
    :param sfreq: Its sampling rate.
    :param event_times_s: Label-clock times of the alignment events
        (:func:`alignment_times`).
    :param max_offset_s: Coarse search range, ``±``.
    :param smooth_s: Smoothing of the structure term (see :func:`structure_xcorr`).
    :param edge_gap_s: A pause this long between alignment events is a section edge.
    :param edge_beats: Edge step candidates, ``±`` this many beats.
    :param min_edges: Fewer entries or exits than this skip the edge step.
    :param fine_search_s: Fine search range around the coarse offset, ``±``.
    :param rise_s: Width of the pre/post windows of the onset rise.
    :param band: TAG band-pass before the envelope.
    :param max_rate_ppm: Rate step search range, ``±`` ppm; 0 fits the offset alone.
    :param rate_step_ppm: Rate step resolution.
    :param rate_search_s: Offset range of the rate step around the fine pick, ``±``.
    :param locked_window_s: Span of the returned event-locked average.
    :return: The :class:`OffsetEstimate`.
    :raises ValueError: If *fine_search_s* reaches half the median interval between
        alignment events, where the fine step could land on the neighbouring one.
    """
    event_times_s = np.sort(np.asarray(event_times_s, dtype=float))
    typical_gap = float(np.median(np.diff(event_times_s)))
    if fine_search_s >= typical_gap / 2:
        raise ValueError(
            f"fine_search_s={fine_search_s} s reaches half the median event interval "
            f"({typical_gap:.3f} s); the fine step could hop a beat."
        )
    env = tag_envelope(tag, sfreq, band)

    lags, onset_r = onset_xcorr(env, sfreq, event_times_s, max_offset_s=max_offset_s)
    s_lags, s_r = structure_xcorr(
        env, sfreq, event_times_s, max_offset_s=max_offset_s, smooth_s=smooth_s
    )
    onset_z = _zscore(onset_r)
    structure_z = _zscore(np.interp(lags, s_lags, s_r))
    score = onset_z + structure_z
    best = int(np.argmax(score))
    coarse = float(lags[best])
    far = np.abs(lags - coarse) > fine_search_s
    margin = float(score[best] - score[far].max()) if far.any() else float("nan")

    width = max(1, int(round(rise_s * sfreq)))
    cumsum = np.concatenate([[0.0], np.cumsum(env)])

    entries, exits = section_edges(event_times_s, edge_gap_s)
    candidates = np.empty(0)
    edge_rise = np.empty(0)
    edge = coarse
    if min(entries.size, exits.size) >= min_edges:
        candidates = coarse + typical_gap * np.arange(-edge_beats, edge_beats + 1)
        edge_rise = np.array(
            [
                min(
                    mean_rise(cumsum, entries + c, sfreq, width),
                    mean_rise(cumsum, exits + c, sfreq, width),
                )
                for c in candidates
            ]
        )
        edge = float(candidates[int(np.nanargmax(edge_rise))])

    fine = edge + np.arange(-fine_search_s, fine_search_s + 0.5 / sfreq, 1 / sfreq)
    rise = np.array([mean_rise(cumsum, event_times_s + o, sfreq, width) for o in fine])
    fine_offset = float(fine[int(np.nanargmax(rise))])

    # Rate step: stretch about the events' middle, so the offset found at rate 0 stays
    # the centre of the joint search.
    centre_s = 0.5 * (event_times_s[0] + event_times_s[-1])
    n_rates = int(round(max_rate_ppm / rate_step_ppm))
    rates = rate_step_ppm * np.arange(-n_rates, n_rates + 1)
    shifts = np.arange(-rate_search_s, rate_search_s + 0.5 / sfreq, 1 / sfreq)
    joint = np.empty((rates.size, shifts.size))
    for i, r in enumerate(rates):
        stretched = event_times_s + fine_offset + r * 1e-6 * (event_times_s - centre_s)
        joint[i] = [mean_rise(cumsum, stretched + d, sfreq, width) for d in shifts]
    i_rate, i_shift = np.unravel_index(int(np.nanargmax(joint)), joint.shape)
    rate = float(rates[i_rate])
    offset = fine_offset + float(shifts[i_shift]) - rate * 1e-6 * centre_s
    if n_rates and i_rate in (0, rates.size - 1):
        _logger.warning(
            f"Clock rate {rate:+.1f} ppm is at the edge of the search range "
            f"(±{max_rate_ppm} ppm); widen max_rate_ppm."
        )

    w = np.arange(round(locked_window_s[0] * sfreq), round(locked_window_s[1] * sfreq))
    final_times_s = label_to_cropped(event_times_s, offset, rate)
    centres = np.round(final_times_s * sfreq).astype(int)
    centres = centres[(centres + w[0] >= 0) & (centres + w[-1] < env.size)]
    locked = env[centres[:, None] + w[None, :]].mean(axis=0)

    return OffsetEstimate(
        offset_s=offset,
        rate_ppm=rate,
        coarse_s=coarse,
        coarse_margin=margin,
        coarse_lags_s=lags,
        coarse_score=score,
        onset_z=onset_z,
        structure_z=structure_z,
        edge_candidates_s=candidates,
        edge_rise=edge_rise,
        edge_s=edge,
        fine_offsets_s=fine,
        fine_rise=rise,
        rate_grid_ppm=rates,
        rate_rise=np.nanmax(joint, axis=1),
        locked_times_s=w / sfreq,
        locked_mean=locked,
        n_events=int(centres.size),
    )


# ---------------------------------------------------------------------------
# Recordings of one label
# ---------------------------------------------------------------------------


def dataset_label(condition: ConditionVariants, music_type: MusicTypeVariants) -> str:
    """``<Condition>_<MusicType>``, the name of a label's concatenated array."""
    return f"{condition.value}_{music_type.value}"


def label_recordings(
    condition: ConditionVariants,
    music_type: MusicTypeVariants,
    experiment: ExperimentNames = ExperimentNames.PSILO_MUSIC,
) -> pd.DataFrame:
    """The recordings in one label's concatenated array, in its subject order.

    Read from the concatenated array's metadata sidecar, so the list is exactly the
    store's, not whatever the exclusion files say today. Before the store is built
    (a new time alignment, ``store_wavelets`` not yet run) there is no sidecar. The
    list is then every recording of the label the time alignment cropped, in
    participant order (:func:`cropped_recordings`). That can hold recordings the store
    will exclude for other reasons (e.g. ``artifacts``), which is the right set for
    checking the alignment.

    :return: Columns ``participant_id`` and ``filename``.
    :raises FileNotFoundError: If neither the sidecar nor a cropped recording of the
        label exists.
    """
    path = concatenated_dir(experiment) / (
        f"{dataset_label(condition, music_type)}.metadata.csv"
    )
    if not path.exists():
        recordings = cropped_recordings(condition, music_type, experiment)
        if recordings.empty:
            raise FileNotFoundError(
                f"No concatenated-array sidecar at {path} and no cropped recording of "
                f"{dataset_label(condition, music_type)}."
            )
        _logger.warning(
            f"No concatenated-array sidecar at {path} (store not built yet): using the "
            f"{len(recordings)} cropped recordings of "
            f"{dataset_label(condition, music_type)}."
        )
        return recordings
    sidecar = pd.read_csv(path, index_col=0, dtype=str)
    out = {}
    for field in (SingleDataMetadata.PARTICIPANT_ID, SingleDataMetadata.FILENAME):
        # The sidecar spells a column as the enum's repr or its value.
        for name in (f"{type(field).__name__}.{field.name}", field.value):
            if name in sidecar.columns:
                out[field.value] = sidecar[name].to_numpy()
                break
        else:
            raise ValueError(f"{path} has no {field.value} column.")
    return pd.DataFrame(out)


def cropped_recordings(
    condition: ConditionVariants,
    music_type: MusicTypeVariants,
    experiment: ExperimentNames = ExperimentNames.PSILO_MUSIC,
) -> pd.DataFrame:
    """Every recording of one label in the time alignment's cropped directory.

    The condition comes from the participant mapping, as in preprocessing
    (:class:`~src.io.parsing.DatasetParser`).

    :return: Columns ``participant_id`` and ``filename`` (the raw ``.edf`` name), in
        participant order; empty if nothing of the label is cropped.
    """
    processed_dir, mapping_path = ProjectPaths.get_experiment_data_dir(experiment)
    cropped_dir = get_preprocessing_results_path(
        processed_dir, "", PreprocessedDataVariants.RAW_CROPPED
    ).parent
    parser = DatasetParser(experiment, mapping_path)
    rows = []
    for path in sorted(cropped_dir.glob("*.fif")):
        metadata = parser.parse_filename(f"{path.stem}.edf")
        if (
            metadata is not None
            and metadata[SingleDataMetadata.CONDITION] == condition
            and metadata[SingleDataMetadata.MUSIC_TYPE] == music_type
        ):
            rows.append(
                {
                    SingleDataMetadata.PARTICIPANT_ID.value: metadata[
                        SingleDataMetadata.PARTICIPANT_ID
                    ],
                    SingleDataMetadata.FILENAME.value: metadata[
                        SingleDataMetadata.FILENAME
                    ],
                }
            )
    columns = [
        SingleDataMetadata.PARTICIPANT_ID.value,
        SingleDataMetadata.FILENAME.value,
    ]
    return pd.DataFrame(rows, columns=columns).sort_values(
        columns[0], ignore_index=True
    )


def load_cropped_tag(
    filename: str, experiment: ExperimentNames = ExperimentNames.PSILO_MUSIC
) -> tuple[np.ndarray, float]:
    """The TAG channel of one cropped recording and its sampling rate."""
    processed_dir, _ = ProjectPaths.get_experiment_data_dir(experiment)
    path = get_preprocessing_results_path(
        processed_dir, Path(filename).stem, PreprocessedDataVariants.RAW_CROPPED
    )
    raw = mne.io.read_raw_fif(path, preload=False, verbose="ERROR")
    tag_name = RAW_CHANNEL_NAMES[ChannelTypes.TAG]
    return raw.get_data(picks=[tag_name])[0], float(raw.info["sfreq"])


def estimate_label_offsets(
    condition: ConditionVariants,
    music_type: MusicTypeVariants,
    events: pd.DataFrame,
    *,
    n_recordings: int | None = None,
    experiment: ExperimentNames = ExperimentNames.PSILO_MUSIC,
    **estimate_kwargs,
) -> tuple[pd.DataFrame, list[OffsetEstimate]]:
    """:func:`estimate_offset` for every recording of one label.

    :param condition: The label's condition.
    :param music_type: The label's music type.
    :param events: :func:`load_music_labels` of *music_type*.
    :param n_recordings: Only the first *n* recordings (a quick look).
    :param experiment: The experiment.
    :param estimate_kwargs: Passed to :func:`estimate_offset`.
    :return: A per-recording table (participant, filename, offset_s, rate_ppm,
        coarse_s, coarse_margin, edge_s, edge_margin, peak_rise, n_events) and the
        estimates in
        the same order. ``edge_margin`` is the best edge rise minus the runner-up
        (NaN when the edge step was skipped).
    """
    times = alignment_times(events, music_type)
    recordings = label_recordings(condition, music_type, experiment)
    if n_recordings is not None:
        recordings = recordings.iloc[:n_recordings]
    estimates, rows = [], []
    for participant, filename in recordings.itertuples(index=False):
        tag, sfreq = load_cropped_tag(filename, experiment)
        est = estimate_offset(tag, sfreq, times, **estimate_kwargs)
        estimates.append(est)
        rows.append(
            {
                SingleDataMetadata.PARTICIPANT_ID.value: participant,
                SingleDataMetadata.FILENAME.value: filename,
                "offset_s": est.offset_s,
                "rate_ppm": est.rate_ppm,
                "coarse_s": est.coarse_s,
                "coarse_margin": est.coarse_margin,
                "edge_s": est.edge_s,
                "edge_margin": _edge_margin(est.edge_rise),
                "peak_rise": float(np.nanmax(est.rate_rise)),
                "n_events": est.n_events,
            }
        )
        _logger.info(
            f"[{dataset_label(condition, music_type)}] {filename}: offset "
            f"{est.offset_s:+.3f} s, rate {est.rate_ppm:+.1f} ppm (coarse "
            f"{est.coarse_s:+.2f} s, margin "
            f"{est.coarse_margin:.1f} z)"
        )
    return pd.DataFrame(rows), estimates


def _edge_margin(edge_rise: np.ndarray) -> float:
    if edge_rise.size < 2:
        return float("nan")
    top = np.sort(edge_rise[np.isfinite(edge_rise)])[::-1]
    return float(top[0] - top[1]) if top.size >= 2 else float("nan")


def consensus_offset(offsets_s: Sequence[float], tolerance_s: float = 0.005) -> float:
    """The label's offset: the median over its recordings.

    The recordings share one cropped clock, so a spread beyond *tolerance_s* means
    either the TAG alignment or one estimate failed. That is logged, not raised: the
    table says which recording.
    """
    offsets = np.asarray(offsets_s, dtype=float)
    median = float(np.median(offsets))
    worst = float(np.max(np.abs(offsets - median)))
    if worst > tolerance_s:
        _logger.warning(
            f"Recording offsets spread {worst * 1000:.1f} ms around the median "
            f"{median:+.3f} s (tolerance {tolerance_s * 1000:.0f} ms)."
        )
    return median


def consensus_rate(rates_ppm: Sequence[float], tolerance_ppm: float = 5.0) -> float:
    """The label's clock rate: the median over its recordings.

    The rate is the playback and EEG hardware's, the same in every session, so a
    spread beyond *tolerance_ppm* (~1 ms over a 400 s piece) means one estimate
    failed. Logged, not raised, as in :func:`consensus_offset`.
    """
    rates = np.asarray(rates_ppm, dtype=float)
    median = float(np.median(rates))
    worst = float(np.max(np.abs(rates - median)))
    if worst > tolerance_ppm:
        _logger.warning(
            f"Recording clock rates spread {worst:.1f} ppm around the median "
            f"{median:+.1f} ppm (tolerance {tolerance_ppm:.0f} ppm)."
        )
    return median


def place_events(
    events: pd.DataFrame,
    offset_s: float,
    sfreq: float,
    n_frames: int,
    rate_ppm: float = 0.0,
) -> pd.DataFrame:
    """The events on a label's time base (cropped clock = store clock).

    :param events: :func:`load_music_labels` output.
    :param offset_s: The label's offset (:func:`consensus_offset`).
    :param sfreq: The store's sampling rate.
    :param n_frames: The store's length in frames.
    :param rate_ppm: The label's clock rate (:func:`consensus_rate`).
    :return: *events* restricted to the recording, with ``time_s`` (s on the cropped
        clock) and ``frame`` (store frame index) added.
    """
    placed = events.copy()
    placed[TIME_COLUMN] = label_to_cropped(
        placed[LABEL_TIME_COLUMN], offset_s, rate_ppm
    )
    placed[FRAME_COLUMN] = np.round(placed[TIME_COLUMN] * sfreq).astype(int)
    inside = (placed[FRAME_COLUMN] >= 0) & (placed[FRAME_COLUMN] < n_frames)
    return placed.loc[inside].reset_index(drop=True)


# ---------------------------------------------------------------------------
# The music inside a recording (coarse crop, alignment check)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MusicLocation:
    """The music span on one recording's own clock.

    :ivar start_s: Music start.
    :ivar end_s: Music end.
    :ivar offset_s: The label-clock -> recording-clock offset it came from.
    :ivar rate_ppm: The clock rate it came from (:func:`label_to_cropped`).
    :ivar duration_s: The recording's length.
    """

    start_s: float
    end_s: float
    offset_s: float
    rate_ppm: float
    duration_s: float

    @property
    def pre_s(self) -> float:
        """Recording time before the music (negative: it started after the music)."""
        return self.start_s

    @property
    def post_s(self) -> float:
        """Recording time after the music (negative: it stopped before the end)."""
        return self.duration_s - self.end_s


def locate_music(
    tag: np.ndarray,
    sfreq: float,
    music_type: MusicTypeVariants,
    events: pd.DataFrame | None = None,
    *,
    max_offset_s: float = 120.0,
    **estimate_kwargs,
) -> MusicLocation:
    """Where the music lies in one recording, from its TAG channel.

    :param tag: The recording's TAG channel (raw, after ICA or cropped).
    :param sfreq: Its sampling rate.
    :param music_type: The piece.
    :param events: :func:`load_music_labels` of *music_type*; ``None`` loads them.
    :param max_offset_s: Search range of the label offset, ``±``. A raw recording
        holds the music start somewhere in its first ~40 s.
    :param estimate_kwargs: Passed to :func:`estimate_offset`.
    :return: The :class:`MusicLocation`.
    :raises ValueError: If the offset lands on the edge of the search range, where the
        music was not found.
    """
    events = load_music_labels(music_type) if events is None else events
    estimate = estimate_offset(
        tag,
        sfreq,
        alignment_times(events, music_type),
        max_offset_s=max_offset_s,
        **estimate_kwargs,
    )
    if abs(estimate.offset_s) > max_offset_s - 1.0:
        raise ValueError(
            f"Label offset {estimate.offset_s:+.2f} s is at the edge of the search "
            f"range (±{max_offset_s} s): the music was not found in this TAG."
        )
    start, end = music_span(events, music_type)
    return MusicLocation(
        start_s=label_to_cropped(start, estimate.offset_s, estimate.rate_ppm),
        end_s=label_to_cropped(end, estimate.offset_s, estimate.rate_ppm),
        offset_s=estimate.offset_s,
        rate_ppm=estimate.rate_ppm,
        duration_s=np.asarray(tag).size / sfreq,
    )


def music_margins(
    aligner: TimeAligner,
    music_type: MusicTypeVariants,
    events: pd.DataFrame | None = None,
    **locate_kwargs,
) -> pd.DataFrame:
    """The music in every recording of a fitted time alignment, before and after the crop.

    :param aligner: A fitted :class:`~src.preprocessing.time_alignment.TimeAligner`,
        on the recordings it will crop.
    :param music_type: The piece.
    :param events: :func:`load_music_labels` of *music_type*; ``None`` loads them.
    :param locate_kwargs: Passed to :func:`locate_music`.
    :return: One row per recording: ``filename``, ``own_pre_s`` / ``own_post_s`` (the
        recording's own time before / after the music), ``music_start_s`` /
        ``music_end_s`` (the music on the cropped clock), ``crop_pre_s`` /
        ``crop_post_s`` (the crop's time before / after the music), ``offset_s`` and
        ``rate_ppm`` (label clock -> cropped clock, :func:`label_to_cropped`, at the
        shared rate) and ``own_rate_ppm`` (the recording's own rate estimate).

    Every row uses the **shared** rate (:func:`consensus_rate`), the one the events
    file is written with, so :func:`check_music_margins` checks that mapping. Each
    recording keeps its own fit at the middle of the alignment events, where the fit
    is best determined, and is extended from there at the shared rate. Extended at
    its own rate instead, a few ppm of estimation scatter would grow to 1-2 ms at the
    music's ends.
    """
    events = load_music_labels(music_type) if events is None else events
    sfreq = aligner.sfreq
    crop_length_s = (aligner.end - aligner.start) / sfreq
    located = [
        (
            tag.filename,
            aligner.get_crop_indices_for_signal(shift)[0] / sfreq,
            locate_music(tag.tag_signal, sfreq, music_type, events, **locate_kwargs),
        )
        for tag, shift in zip(aligner.all_tags, aligner.shifts)
    ]
    rate = consensus_rate([location.rate_ppm for _, _, location in located])
    times = alignment_times(events, music_type)
    middle = 0.5 * (times[0] + times[-1])
    label_start, label_end = music_span(events, music_type)
    rows = []
    for filename, crop_start_s, location in located:
        own_middle = label_to_cropped(middle, location.offset_s, location.rate_ppm)
        offset = own_middle - label_to_cropped(middle, 0.0, rate)
        own_start = label_to_cropped(label_start, offset, rate)
        own_end = label_to_cropped(label_end, offset, rate)
        start, end = own_start - crop_start_s, own_end - crop_start_s
        rows.append(
            {
                SingleDataMetadata.FILENAME.value: filename,
                "own_pre_s": own_start,
                "own_post_s": location.duration_s - own_end,
                "music_start_s": start,
                "music_end_s": end,
                "crop_pre_s": start,
                "crop_post_s": crop_length_s - end,
                "offset_s": offset - crop_start_s,
                "rate_ppm": rate,
                "own_rate_ppm": location.rate_ppm,
            }
        )
    return pd.DataFrame(rows)


def check_music_margins(
    margins: pd.DataFrame,
    margin_s: float = MUSIC_MARGIN_S,
    tolerance_s: float = 0.005,
) -> tuple[float, float]:
    """Refuse a crop that misaligns the music or leaves it without its margin.

    :param margins: :func:`music_margins` of the alignment.
    :param margin_s: Minimum time required before and after the music.
    :param tolerance_s: Allowed spread of the music start across the recordings,
        which share the cropped clock.
    :return: The music's ``(start_s, end_s)`` on the cropped clock (medians).
    :raises ValueError: If a recording lacks the margin in its own data (it needs
        an :attr:`~src.definitions.fields.ExclusionCategories.INCOMPLETE_MUSIC`
        exclusion), if the recordings disagree on where the music is, or if the crop
        leaves less than *margin_s* on a side.
    """
    name = SingleDataMetadata.FILENAME.value
    short = margins[
        (margins["own_pre_s"] < margin_s) | (margins["own_post_s"] < margin_s)
    ]
    if not short.empty:
        rows = short[[name, "own_pre_s", "own_post_s"]].round(2).to_string(index=False)
        raise ValueError(
            f"{len(short)} recording(s) hold less than {margin_s} s before or after the "
            f"music, so no crop shared with them can keep that margin. Add them to the "
            f"excluded-participants CSV as "
            f"'{ExclusionCategories.INCOMPLETE_MUSIC.value}':\n{rows}"
        )
    spread = float(margins["music_start_s"].max() - margins["music_start_s"].min())
    if spread > tolerance_s:
        raise ValueError(
            f"The music starts {spread * 1000:.1f} ms apart across the aligned "
            f"recordings (tolerance {tolerance_s * 1000:.0f} ms): the TAG alignment "
            "failed for some of them.\n"
            + margins[[name, "music_start_s"]].round(3).to_string(index=False)
        )
    pre, post = float(margins["crop_pre_s"].min()), float(margins["crop_post_s"].min())
    if min(pre, post) < margin_s - tolerance_s:
        raise ValueError(
            f"The crop keeps {pre:.2f} s before and {post:.2f} s after the music, "
            f"less than the {margin_s} s margin."
        )
    return float(margins["music_start_s"].median()), float(
        margins["music_end_s"].median()
    )


# ---------------------------------------------------------------------------
# The events file (the music counterpart of ASSR's ``.stimulus_onsets.npy``)
# ---------------------------------------------------------------------------


def music_events_path(
    condition: ConditionVariants,
    music_type: MusicTypeVariants,
    experiment: ExperimentNames = ExperimentNames.PSILO_MUSIC,
    root: Path | None = None,
) -> Path:
    """``<Condition>_<MusicType>.music_events.csv`` next to the label's array.

    :param root: Processed-data root; ``None`` uses the project's.
    """
    return concatenated_dir(experiment, root) / (
        f"{dataset_label(condition, music_type)}{ProjectPaths.MUSIC_EVENTS_SUFFIX}"
    )


def save_music_events(
    events: pd.DataFrame,
    offset_s: float,
    duration_s: float,
    path: Path,
    rate_ppm: float = 0.0,
) -> pd.DataFrame:
    """Write the events that fall inside the cropped track, on its clock.

    Written to a temporary file and renamed, so a full disk never leaves a truncated
    table behind.

    :param events: :func:`load_music_labels` output.
    :param offset_s: Label clock -> cropped clock (:func:`consensus_offset`).
    :param duration_s: Length of the cropped track.
    :param path: Destination (:func:`music_events_path`).
    :param rate_ppm: Label clock rate (:func:`consensus_rate`).
    :return: The table written: *events* with ``time_s`` (s on the cropped clock).
    """
    placed = events.copy()
    placed[TIME_COLUMN] = label_to_cropped(
        placed[LABEL_TIME_COLUMN], offset_s, rate_ppm
    )
    inside = (placed[TIME_COLUMN] >= 0) & (placed[TIME_COLUMN] < duration_s)
    placed = placed.loc[inside].reset_index(drop=True)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    placed.to_csv(tmp, index=False)
    os.replace(tmp, path)
    return placed


def load_music_events(
    condition: ConditionVariants,
    music_type: MusicTypeVariants,
    *,
    sfreq: float | None = None,
    n_frames: int | None = None,
    kinds: Sequence[MusicEventKinds] | None = None,
    experiment: ExperimentNames = ExperimentNames.PSILO_MUSIC,
    root: Path | None = None,
) -> pd.DataFrame:
    """The music events of one label, on its cropped clock (= the store's).

    Both conditions of a music type share one clock, so their tables are identical.

    :param condition: The label's condition.
    :param music_type: The label's music type.
    :param sfreq: When given, add ``frame``, the sample index at this rate (250 Hz
        for the concatenated array and the wavelet store).
    :param n_frames: With *sfreq*, keep only the events whose frame is inside an axis
        of this length (a run cut short with ``--n_times``).
    :param kinds: Keep only these event kinds.
    :param experiment: The experiment.
    :param root: Processed-data root; ``None`` uses the project's.
    :return: Columns ``label_time_s``, ``kind``, ``text``, ``accent``, ``uncertain``,
        ``time_s`` and, with *sfreq*, ``frame``.
    :raises FileNotFoundError: If the time alignment has not written the file.
    """
    path = music_events_path(condition, music_type, experiment, root)
    if not path.exists():
        raise FileNotFoundError(
            f"No music events at {path}; scripts/run_time_alignment.py writes them."
        )
    events = pd.read_csv(path)
    if kinds is not None:
        events = events[events[KIND_COLUMN].isin({k.value for k in kinds})]
    if sfreq is not None:
        events = events.assign(
            **{FRAME_COLUMN: np.round(events[TIME_COLUMN] * sfreq).astype(int)}
        )
        if n_frames is not None:
            events = events[events[FRAME_COLUMN] < n_frames]
    return events.reset_index(drop=True)
