"""
Stage 11 — CorrCA fitted on the music, read around the music's beats.

Stage 06b fits CorrCA on the ASSR wavelet power and stage 10 applies one of those ASSR
filters to the music. Here the filters are fitted on the music recordings themselves:
the spatial combinations of channels whose wavelet power is most synchronised across
listeners of the same piece. They are then read the stage-10 way, around the annotated
music events and over the whole piece.

The music store is too large to hold (~5 GB per recording, ~150 GB for a paired
PSYTRANCE join), so the fit is streamed. CorrCA needs only sums over samples of outer
products (:func:`~src.analysis.corrca.jackknife_statistics`), so every recording is
read a few frequency bins at a time, z-scored along time per (channel, frequency) as
the stage-06b fit's input was, and accumulated (:func:`fit_chunks`). The same pass
gives every leave-one-participant-out refit in closed form.

The fits (:data:`FITS`) are the stage-06b ones:

* ``separate`` — every recording of the paired participants is one subject;
* ``tracks`` — every paired participant is one subject, its Placebo and Psilocybin
  recordings laid end to end along time (each z-scored on its own);
* ``placebo_fit`` / ``psilocybin_fit`` — the paired recordings of one condition;
  ``placebo_fit_all`` — every recording of Placebo.

The filters are fitted on the data they are read on, so every in-sample number is
inflated. The time-shift null therefore **refits** CorrCA on every surrogate
(:func:`~src.analysis.corrca.shift_null_fits`: exact in the fit's own component space)
and reads the surrogate fit's components on the shifted recordings, the whole
procedure redone with the alignment broken (:func:`refit_null_metrics`).

Shapes: per-condition sources ``(P, K, F, T)``; the fit's subjects ``(S, K, F, G·T)``
with ``G`` time segments per subject (2 for ``tracks``, else 1).

Method and caveats: ``docs/analyses/11-music-beats-corrca/README.md``.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from src.analysis import music_beats_assr_component as mb
from src.analysis.corrca import ShiftNull, participant_groups
from src.definitions.fields import ConditionVariants, IvaVariants

_logger = logging.getLogger(__name__)

STAGE = "11-music-beats-corrca"

#: Frequency bins read from every recording at once in the fit pass. Every recording
#: of the fit is held for these bins (~3 GB per bin for a 30-recording PSYTRANCE join
#: in float32), so the fit reads fewer bins at once than the projection does.
DEFAULT_FIT_FREQ_CHUNK = 2
#: Float64 values of one sample chunk handed to the accumulation (bounds its memory).
_CHUNK_VALUES = 2**25

TRACKS, SEPARATE, CONDITION = "tracks", "separate", "condition"
_PLACEBO = ConditionVariants.PLACEBO.value
_PSILOCYBIN = ConditionVariants.PSILOCYBIN.value

#: One recording: ``(condition, participant)``.
Recording = tuple[str, str]


@dataclass(frozen=True)
class FitSpec:
    """Which recordings a fit is made on.

    :ivar join: :data:`TRACKS`, :data:`SEPARATE` or :data:`CONDITION`.
    :ivar condition: The one condition fitted, for :data:`CONDITION`.
    :ivar cohort: ``paired`` (participants with both conditions) or ``all`` (every
        recording of *condition*).
    :ivar label: Plot label, the stage-06b one.
    """

    join: str
    condition: str | None = None
    cohort: str = "paired"
    label: str = ""

    @property
    def relabelling_invariant(self) -> bool:
        """Whether the fit ignores the condition labels, so a relabelling of the
        conditions leaves its filters unchanged and the condition-swap null can hold
        them fixed. Only the subject-axis join does: the tracks join sums the
        listeners per condition segment, a one-condition fit picks its condition."""
        return self.join == SEPARATE


FITS: dict[str, FitSpec] = {
    "separate": FitSpec(SEPARATE, label=ConditionVariants.JOINED_SEPARATE.value),
    "tracks": FitSpec(TRACKS, label=ConditionVariants.JOINED_TRACKS.value),
    "placebo_fit": FitSpec(CONDITION, _PLACEBO, label="JoinedPlaceboFitted"),
    "placebo_fit_all": FitSpec(
        CONDITION, _PLACEBO, cohort="all", label="JoinedPlaceboFitted"
    ),
    "psilocybin_fit": FitSpec(CONDITION, _PSILOCYBIN, label="JoinedPsilocybinFitted"),
}


#: Each fit's stage-06b store variant (raw power; ``CORRCA_LOG_OF`` maps the log twin).
STORE_VARIANTS: dict[str, IvaVariants] = {
    "separate": IvaVariants.CORRCA_CHANNEL_JOINED_SEPARATE,
    "tracks": IvaVariants.CORRCA_CHANNEL_JOINED_TRACKS,
    "placebo_fit": IvaVariants.CORRCA_CHANNEL_PLACEBO_FIT,
    "placebo_fit_all": IvaVariants.CORRCA_CHANNEL_PLACEBO_FIT_ALL,
    "psilocybin_fit": IvaVariants.CORRCA_CHANNEL_PSILOCYBIN_FIT,
}


@dataclass(frozen=True)
class FitLayout:
    """The recordings of a fit and how they form its subjects.

    :ivar subjects: Per fit subject, its recordings, one per time segment: Placebo
        then Psilocybin for :data:`TRACKS`, one recording otherwise.
    """

    subjects: tuple[tuple[Recording, ...], ...]

    @property
    def n_segments(self) -> int:
        return len(self.subjects[0])

    @property
    def participants(self) -> list[str]:
        return [subject[0][1] for subject in self.subjects]

    @property
    def conditions(self) -> list[str] | None:
        """Condition per subject; ``None`` when a subject spans both (tracks)."""
        if self.n_segments > 1:
            return None
        return [subject[0][0] for subject in self.subjects]

    @property
    def recordings(self) -> list[Recording]:
        return sorted({r for subject in self.subjects for r in subject})

    @property
    def groups(self) -> tuple[tuple[int, ...], ...]:
        """Subject rows per participant: what a leave-one-out refit drops together."""
        return participant_groups(self.participants)


def _paired(available: Mapping[str, Sequence[str]]) -> list[str]:
    missing = [c for c in (_PLACEBO, _PSILOCYBIN) if c not in available]
    if missing:
        raise ValueError(f"a paired fit needs both conditions; {missing} not loaded.")
    return sorted(set(available[_PLACEBO]) & set(available[_PSILOCYBIN]))


def fit_layout(
    spec: FitSpec,
    available: Mapping[str, Sequence[str]],
    n_subjects: int | None = None,
) -> FitLayout:
    """The :class:`FitLayout` of *spec* on the recordings *available*.

    :param available: Condition → participants with a recording.
    :param n_subjects: Keep the first this many (sorted) participants.
    :raises ValueError: If a needed condition is missing or fewer than three
        participants remain (a leave-one-out refit must leave two to fit on).
    """
    if spec.join == CONDITION and spec.cohort == "all":
        participants = sorted(set(available[spec.condition]))
    else:
        participants = _paired(available)
    if n_subjects is not None:
        participants = participants[:n_subjects]
    if len(participants) < 3:
        raise ValueError(
            f"{spec.join} fit: {len(participants)} participant(s) {participants}; "
            "at least three are needed."
        )
    if spec.join == TRACKS:
        subjects = [((_PLACEBO, p), (_PSILOCYBIN, p)) for p in participants]
    elif spec.join == SEPARATE:
        subjects = [((c, p),) for c in (_PLACEBO, _PSILOCYBIN) for p in participants]
    elif spec.join == CONDITION:
        subjects = [((spec.condition, p),) for p in participants]
    else:
        raise ValueError(f"unknown join {spec.join!r}.")
    return FitLayout(subjects=tuple(subjects))


def store_layout(
    spec: FitSpec,
    layout: FitLayout,
    available: Mapping[str, Sequence[str]],
    n_subjects: int | None = None,
) -> FitLayout:
    """The rows of the fit's stage-06b component store, as a :class:`FitLayout`.

    The store holds what 06b's own run of the same fit holds: the tracks join one row
    per participant (both segments), the subject-axis join every paired recording. A
    one-condition fit is stored as the subject-axis join it reads, every paired
    recording of both conditions plus any extra recording it was fitted on
    (``placebo_fit_all``'s unpaired Placebo ones): Placebo rows first, then Psilocybin,
    each by participant.

    :param available: Condition → participants with a recording; both conditions.
    """
    if spec.join != CONDITION:
        return layout
    paired = _paired(available)
    if n_subjects is not None:
        paired = paired[:n_subjects]
    keys = {(c, p) for c in (_PLACEBO, _PSILOCYBIN) for p in paired}
    keys |= set(layout.recordings)
    ordered = sorted(keys, key=lambda r: (r[0] != _PLACEBO, r[1]))
    return FitLayout(subjects=tuple((r,) for r in ordered))


def fit_chunks(
    open_recording: Callable[[Recording], np.ndarray],
    layout: FitLayout,
    *,
    n_freqs: int,
    n_times: int,
    channel_index: np.ndarray | None = None,
    log_power: bool = False,
    freq_chunk: int = DEFAULT_FIT_FREQ_CHUNK,
) -> Iterator[np.ndarray]:
    """The fit's ``(S, C, n)`` sample chunks, streamed from the recordings.

    Every recording is z-scored along time per (channel, frequency) over its first
    *n_times* frames (:func:`~src.analysis.music_beats_assr_component.zscored_block`),
    *freq_chunk* bins at a time. Each bin, and each time segment of a subject, is
    then cut along time into chunks of at most :data:`_CHUNK_VALUES` values. Fed to
    :func:`~src.analysis.corrca.jackknife_statistics` this gives exactly the
    covariances of the stage-06b input ``(S, C, G·F·T)``: the sums over samples do not
    depend on their order.

    :param open_recording: Recording → its ``(C, F, T)`` power (memory-mapped).
    :param n_freqs: Bins to read, from the first.
    :param n_times: Frames kept per recording, from the first.
    :param channel_index: Channels read, in order; ``None`` all.
    :raises ValueError: If *freq_chunk* < 1.
    """
    if freq_chunk < 1:
        raise ValueError(f"freq_chunk must be >= 1; got {freq_chunk}.")
    arrays = {key: open_recording(key) for key in layout.recordings}
    n_subjects = len(layout.subjects)
    for lo in range(0, n_freqs, freq_chunk):
        hi = min(lo + freq_chunk, n_freqs)
        blocks = {
            key: mb.zscored_block(array, lo, hi, n_times, channel_index, log_power)
            for key, array in arrays.items()
        }
        n_channels = next(iter(blocks.values())).shape[0]
        t_step = max(1, _CHUNK_VALUES // (n_subjects * n_channels))
        for j in range(hi - lo):
            for g in range(layout.n_segments):
                x = np.stack([blocks[subject[g]][:, j] for subject in layout.subjects])
                for t0 in range(0, n_times, t_step):
                    yield x[:, :, t0 : t0 + t_step]
        del blocks


def fit_sources(
    sources_by_condition: Mapping[str, np.ndarray],
    participants_by_condition: Mapping[str, Sequence[str]],
    layout: FitLayout,
) -> np.ndarray:
    """``(S, K, F, G·T)`` the subjects of *layout* through the filters, segments end
    to end.

    For the fit's layout, what :func:`~src.analysis.corrca.shift_null_fits` refits
    on: the same samples the fit read, in the fit's subject order. For
    :func:`store_layout`, the stored TF maps.

    :param sources_by_condition: Condition → ``(P_c, K, F, T)`` projected sources.
    :param participants_by_condition: Condition → participant per row.
    """
    row = {
        c: {p: i for i, p in enumerate(ps)}
        for c, ps in participants_by_condition.items()
    }
    return np.stack(
        [
            np.concatenate(
                [sources_by_condition[c][row[c][p]] for c, p in subject], axis=-1
            )
            for subject in layout.subjects
        ]
    )


def fit_segments(layout: FitLayout, n_times: int) -> list[tuple[int, int]] | None:
    """``[start, stop)`` of each time segment of a fit subject; ``None`` for one."""
    if layout.n_segments == 1:
        return None
    return [(g * n_times, (g + 1) * n_times) for g in range(layout.n_segments)]


def fit_shifts(
    shifts_by_condition: Mapping[str, np.ndarray],
    participants_by_condition: Mapping[str, Sequence[str]],
    layout: FitLayout,
) -> np.ndarray:
    """Every fit subject's shift, taken from its recordings' → ``(N, S)``, or
    ``(N, S, G)`` with several segments.

    A recording keeps one shift whether it is fitted or only read, so a surrogate
    fit and its read-out see the same shifted data.

    :param shifts_by_condition: Condition → ``(N, P_c)``, columns in the order of
        *participants_by_condition*.
    """
    row = {
        c: {p: i for i, p in enumerate(ps)}
        for c, ps in participants_by_condition.items()
    }
    shifts = np.stack(
        [
            np.stack([shifts_by_condition[c][:, row[c][p]] for c, p in subject], -1)
            for subject in layout.subjects
        ],
        axis=1,
    )  # (N, S, G)
    return shifts[..., 0] if layout.n_segments == 1 else shifts


def rotate_sources(sources: np.ndarray, rotation: np.ndarray) -> np.ndarray:
    """``(P, J, F, T)`` float32: components ``sources @ rotation``, *rotation* ``(K, J)``.

    A surrogate fit's components are weightings of the fit's own
    (:attr:`~src.analysis.corrca.ShiftNull.rotations`), so its sources follow
    without going back to the channels.
    """
    return np.einsum("kj,pkft->pjft", rotation, sources, optimize=True).astype(
        np.float32
    )


def refit_null_metrics(
    sources_by_condition: Mapping[str, np.ndarray],
    null: ShiftNull,
    shifts_by_condition: Mapping[str, np.ndarray],
    components: Sequence[int],
    make_context: Callable[[Mapping[str, np.ndarray]], mb.MetricContext],
    *,
    log_every: int = 20,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Every stage-10 metric of every refitted surrogate, on its shifted data.

    Surrogate *i* shifts every recording by ``shifts_by_condition[c][i]``, the
    surrogate fit (``null.rotations[i]``) was made on those shifted recordings, and
    its components of rank *components* are read on them. The whole procedure, fit
    and read-out, is thereby redone without the alignment, so the in-sample bias of
    the observed metrics is in the null as well. Components are matched by rank.

    :param sources_by_condition: Condition → ``(P_c, K, F, T)`` unshifted sources
        through the fit's filters.
    :param null: :func:`~src.analysis.corrca.shift_null_fits` on the same shifts.
    :param shifts_by_condition: Condition → ``(N, P_c)``.
    :param components: 0-based component ranks read.
    :param make_context: Sources → the :class:`MetricContext` the observed metrics
        came from (same onsets, epoch, bins, cohort).
    :return: Metric → ``(N, J)``; group → ``(N, J, windows)`` the ISC over time.
    """
    components = list(components)
    out: dict[str, list] = {}
    out_time: dict[str, list] = {}
    started = time.time()
    n = null.n_surrogates
    for i in range(n):
        rotation = null.rotations[i][:, components]
        rotated = {
            c: rotate_sources(s, rotation) for c, s in sources_by_condition.items()
        }
        context = make_context(rotated)
        metrics, isc_time = context.evaluate(
            {c: shifts_by_condition[c][i] for c in rotated}
        )
        for metric, values in metrics.items():
            out.setdefault(metric, []).append(values)
        for name, values in isc_time.items():
            out_time.setdefault(name, []).append(values)
        del rotated, context
        if (i + 1) % log_every == 0 or i + 1 == n:
            _logger.info(
                f"refit shift null: {i + 1}/{n} surrogates "
                f"({time.time() - started:.0f}s)"
            )
    return (
        {m: np.stack(v) for m, v in out.items()},
        {g: np.stack(v) for g, v in out_time.items()},
    )
