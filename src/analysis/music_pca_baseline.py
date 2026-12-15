"""
Stage 00 — a plain music PCA baseline for the event-locked component maps.

Stages 10 and 11 read a spatial filter (an ASSR CorrCA component, or one fitted on
the music) around the music's beats. This module gives the same read-out with no
fitted filter at all, to compare against: PCA on the music itself. The music's
wavelet power is z-scored along time per (channel, frequency), exactly as for the
CorrCA workflows, and the channel covariance pooled over every recording of the piece
(:func:`~src.analysis.music_beats_assr_component.pooled_channel_covariance`, both
conditions, label-blind). Two filters come from its eigenvectors ``U``
(:func:`baseline_filters`):

* ``PC 1``: the leading eigenvector, its sign set so that its mean over the ASSR
  electrodes (every channel without them) is positive;
* ``PCA <N> mean``: the music kept in its *N* leading PCs and averaged over every
  channel, ``w = U_N U_Nᵀ 1 / C``, so ``wᵀx`` is the channel mean of ``U_N U_Nᵀ x``.
  It is linear and has no sign to choose.

Both are applied like any stage-10 filter, and their event-locked maps are stored per
view (:func:`save_baseline`) for stages 10 and 11 to draw beside their own
(:func:`baseline_columns`).
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np

from src.io.saving import save_npz_atomic

_logger = logging.getLogger(__name__)

STAGE = "00-preprocessing"
ANALYSIS_TYPE = "music_pca_baseline"
#: The default PCA dimension of the ``PCA <N> mean`` filter.
DEFAULT_N_PCA = 3


def baseline_names(n_pca: int) -> list[str]:
    """Column titles of the two baseline filters, in :func:`baseline_filters` order."""
    return ["PC 1 (music)", f"PCA {n_pca} mean (music)"]


def baseline_filters(
    covariance: np.ndarray,
    n_pca: int,
    anchor_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """The ``PC 1`` and ``PCA <N> mean`` filters of a channel covariance.

    :param covariance: ``(C, C)`` channel covariance of the z-scored music power.
    :param n_pca: PCs the ``PCA <N> mean`` filter keeps.
    :param anchor_mask: ``(C,)`` channels whose mean ``PC 1`` is made positive on;
        ``None`` uses every channel.
    :return: ``(2, C)`` filters, and ``(C,)`` each PC's share of the variance, in
        decreasing order.
    :raises ValueError: If *n_pca* is not in ``[1, C]``, or *anchor_mask* does not
        match the channels.
    """
    covariance = np.asarray(covariance, dtype=np.float64)
    n_channels = covariance.shape[0]
    if covariance.shape != (n_channels, n_channels):
        raise ValueError(f"covariance must be square; got {covariance.shape}.")
    if not 1 <= n_pca <= n_channels:
        raise ValueError(f"n_pca must lie in [1, {n_channels}]; got {n_pca}.")
    if anchor_mask is not None:
        anchor_mask = np.asarray(anchor_mask, dtype=bool)
        if anchor_mask.shape != (n_channels,) or not anchor_mask.any():
            raise ValueError(
                f"anchor_mask must be ({n_channels},) with a channel set; got "
                f"{anchor_mask.shape}."
            )
    evals, evecs = np.linalg.eigh(covariance)
    order = np.argsort(evals)[::-1]
    evals, evecs = np.clip(evals[order], 0.0, None), evecs[:, order]
    first = evecs[:, 0]
    anchor = first if anchor_mask is None else first[anchor_mask]
    if anchor.mean() < 0:
        first = -first
    kept = evecs[:, :n_pca]
    mean_filter = kept @ (kept.T @ np.full(n_channels, 1.0 / n_channels))
    total = evals.sum()
    explained = evals / total if total > 0 else np.zeros_like(evals)
    return np.stack([first, mean_filter]), explained


def baseline_path(
    results_dir: Path,
    music_type: str,
    view: str,
    events_token: str,
    epoch_token: str,
    n_pca: int,
    *,
    n_times: int | None = None,
    log_power: bool = False,
) -> Path:
    """Where the baseline maps of one piece, view, event set and epoch live."""
    power = "log" if log_power else "raw"
    frames = "" if n_times is None else f"__t{n_times}"
    return Path(results_dir) / (
        f"{ANALYSIS_TYPE}__{power}__pca{n_pca}__{music_type}__{view}__"
        f"{events_token}__{epoch_token}{frames}.npz"
    )


def save_baseline(
    path: Path,
    maps: Mapping[str, np.ndarray],
    participants: Mapping[str, Sequence[str]],
    *,
    freqs: np.ndarray,
    epoch_times: np.ndarray,
    filters: np.ndarray,
    explained: np.ndarray,
    names: Sequence[str],
    n_trials: Mapping[str, int],
    channel_names: Sequence[str],
) -> None:
    """Write one view's baseline maps (condition → ``(P_c, 2, F, W)``)."""
    conditions = list(maps)
    for c in conditions:
        if np.shape(maps[c])[0] != len(participants[c]):
            raise ValueError(
                f"{c}: {np.shape(maps[c])[0]} maps for {len(participants[c])} "
                "participant(s)."
            )
    path.parent.mkdir(parents=True, exist_ok=True)
    save_npz_atomic(
        path,
        conditions=np.asarray(conditions),
        freqs=np.asarray(freqs, dtype=float),
        epoch_times=np.asarray(epoch_times, dtype=float),
        filters=np.asarray(filters, dtype=float),
        explained=np.asarray(explained, dtype=float),
        names=np.asarray(list(names)),
        channel_names=np.asarray(list(channel_names)),
        **{f"maps__{c}": np.asarray(maps[c], dtype=np.float32) for c in conditions},
        **{f"participants__{c}": np.asarray(list(participants[c])) for c in conditions},
        **{f"n_trials__{c}": np.asarray(n_trials[c]) for c in conditions},
    )


def baseline_columns(
    path: Path,
    rows_participants: Sequence[str],
    rows_conditions: Sequence[str],
    freqs: np.ndarray,
    epoch_times: np.ndarray,
) -> tuple[np.ndarray, list[str]] | None:
    """The stored baseline maps of the given recordings, row for row.

    :param rows_participants: Participant per row of the maps they go beside.
    :param rows_conditions: Condition per row.
    :return: ``(S, 2, F, W)`` maps and their column titles; ``None`` (logged) when
        there is no file, its axes differ, or it lacks a recording.
    """
    if not Path(path).exists():
        _logger.warning(f"no music PCA baseline at {path}; drawn without it.")
        return None
    with np.load(path) as stored:
        if stored["freqs"].shape != np.shape(freqs) or not np.allclose(
            stored["freqs"], freqs
        ):
            _logger.warning(f"{Path(path).name}: other frequencies; drawn without it.")
            return None
        if stored["epoch_times"].shape != np.shape(epoch_times) or not np.allclose(
            stored["epoch_times"], epoch_times
        ):
            _logger.warning(f"{Path(path).name}: another epoch; drawn without it.")
            return None
        conditions = set(stored["conditions"].tolist())
        index = {
            c: {p: i for i, p in enumerate(stored[f"participants__{c}"].tolist())}
            for c in conditions
        }
        missing = [
            f"{c} {p}"
            for p, c in zip(rows_participants, rows_conditions)
            if p not in index.get(c, {})
        ]
        if missing:
            _logger.warning(
                f"{Path(path).name} lacks {', '.join(missing)}; drawn without it."
            )
            return None
        maps = {c: stored[f"maps__{c}"] for c in conditions}
        rows = np.stack(
            [maps[c][index[c][p]] for p, c in zip(rows_participants, rows_conditions)]
        )
        return rows, stored["names"].tolist()
