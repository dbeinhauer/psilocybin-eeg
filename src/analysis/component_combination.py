"""
Equal-weight combinations of spatial components (stage 09).

A decomposition gives ``K`` spatial filters. Each is scaled to ``[-1, 1]`` (divided by
its largest absolute weight) and every signed subset of them is averaged into one
*mixed* filter::

    v_s = Σ_k s_k w_k / ‖s‖₀,    s ∈ {−1, 0, +1}^K,  s ≠ 0

Each mixed filter is read like any single component (the ASSR grid's per-participant
40 Hz value), and the mixes are ranked by::

    score = mean_p (Placebo_p − Psilocybin_p)  +  λ · mean_p Placebo_p

``λ = 0`` is the pure condition separation; ``λ > 0`` adds the Placebo response.

The grid's value is odd in the filter (a negated filter negates every value), so
``s`` and ``−s`` carry the same information: only the half whose first non-zero entry
is ``+1`` (:func:`enumerate_sign_vectors`) has to be read, and :func:`with_negations`
supplies the other half.

Picking the best of many mixes on the same participants inflates a plain test of the
winner. Swapping the two conditions of a participant only exchanges that
participant's two values, so the exact selection-aware null
(:func:`sign_flip_null`) and the leave-one-participant-out read
(:func:`leave_one_out`) come from the value table alone.

All functions are pure (no I/O, no plotting) and never mutate their inputs.
"""

from __future__ import annotations

import itertools
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

#: Above this many components the signed enumeration (``(3^K − 1) / 2`` mixes) gets
#: expensive to read from the cache.
MANY_COMPONENTS: int = 10

#: Sign alphabets of :func:`enumerate_sign_vectors`.
SIGN_MODES: tuple[str, ...] = ("both", "plus")

#: Sign patterns scored at once by :func:`sign_flip_null`, which bounds its memory.
_NULL_BLOCK: int = 256


def normalise_filters(filters: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Scale every filter to ``[-1, 1]`` by its largest absolute weight.

    :param filters: ``(K, C)`` spatial filters, one row per component.
    :return: ``(normalised, scales)``, ``normalised = filters / scales[:, None]``.
    :raises ValueError: If *filters* is not 2-D or a filter is all zero.
    """
    filters = np.asarray(filters, dtype=float)
    if filters.ndim != 2:
        raise ValueError(f"filters must be (K, C); got {filters.shape}.")
    scales = np.abs(filters).max(axis=1)
    if not (scales > 0).all():
        raise ValueError(
            f"filter(s) {np.flatnonzero(scales <= 0).tolist()} are all zero."
        )
    return filters / scales[:, None], scales


def enumerate_sign_vectors(n_components: int, *, signs: str = "both") -> np.ndarray:
    """Every mix to read, smallest first.

    :param n_components: ``K``.
    :param signs: ``"plus"``: subsets, ``s ∈ {0, +1}^K`` (``2^K − 1`` mixes);
        ``"both"``: signed subsets up to a global sign, ``s ∈ {−1, 0, +1}^K`` with the
        first non-zero entry ``+1`` (``(3^K − 1) / 2`` mixes).
    :return: ``(M, K)`` int8, ordered by subset size, then lexicographically, so the
        single components ``e_k`` come first, in component order.
    :raises ValueError: If *signs* is unknown or *n_components* < 1.
    """
    if signs not in SIGN_MODES:
        raise ValueError(f"signs must be one of {SIGN_MODES}; got {signs!r}.")
    if n_components < 1:
        raise ValueError(f"need at least one component; got {n_components}.")
    alphabet = (0, 1) if signs == "plus" else (0, 1, -1)
    vectors = []
    for vector in itertools.product(alphabet, repeat=n_components):
        nonzero = [v for v in vector if v != 0]
        if nonzero and nonzero[0] == 1:
            vectors.append(vector)
    vectors.sort(
        key=lambda v: (
            sum(x != 0 for x in v),
            [k for k, x in enumerate(v) if x != 0],
            [x < 0 for x in v if x != 0],
        )
    )
    return np.asarray(vectors, dtype=np.int8)


def subset_mean_filters(filters: np.ndarray, sign_vectors: np.ndarray) -> np.ndarray:
    """``(M, C)`` mixed filters, the signed mean of each mix's member filters."""
    sign_vectors = np.asarray(sign_vectors, dtype=float)
    counts = np.count_nonzero(sign_vectors, axis=1)
    if (counts == 0).any():
        raise ValueError("a sign vector has no member.")
    return (sign_vectors @ np.asarray(filters, dtype=float)) / counts[:, None]


def mix_patterns(
    patterns: np.ndarray, scales: np.ndarray, sign_vectors: np.ndarray
) -> np.ndarray:
    """Forward patterns of the mixed filters, ``(M, C)``.

    A whitened decomposition (``Wᵀ R W = I``, as CorrCA's) has ``A = R W``, so the
    pattern of ``v = Σ_k c_k w_k`` is ``Σ_k c_k A_k``. Each ``c_k`` carries the
    *filter's* ``[-1, 1]`` scale, not the pattern's own.

    :param patterns: ``(K, C)`` forward patterns of the unnormalised filters.
    :param scales: ``(K,)`` from :func:`normalise_filters`.
    """
    sign_vectors = np.asarray(sign_vectors, dtype=float)
    weights = sign_vectors / np.asarray(scales, dtype=float)[None, :]
    counts = np.count_nonzero(sign_vectors, axis=1)
    return (weights @ np.asarray(patterns, dtype=float)) / counts[:, None]


def mix_label(sign_vector: Sequence[int], prefix: str = "CC") -> str:
    """``"+CC 1 −CC 3"``: the members of a mix with their signs."""
    return " ".join(
        f"{'+' if s > 0 else '−'}{prefix} {k + 1}"
        for k, s in enumerate(sign_vector)
        if s != 0
    )


def with_negations(
    sign_vectors: np.ndarray, *values: np.ndarray
) -> tuple[np.ndarray, ...]:
    """Append each mix's negation: ``-s`` beside ``s``, ``-value`` beside ``value``.

    :param sign_vectors: ``(M, K)`` canonical half from :func:`enumerate_sign_vectors`.
    :param values: ``(..., M)`` tables read through those mixes.
    :return: ``(2M, K)`` sign vectors, then each table ``(..., 2M)``.
    """
    out = [np.concatenate([sign_vectors, -sign_vectors], axis=0)]
    out += [np.concatenate([v, -v], axis=-1) for v in values]
    return tuple(out)


def _validate_pair(placebo: np.ndarray, psilocybin: np.ndarray) -> None:
    if placebo.shape != psilocybin.shape or placebo.ndim != 2:
        raise ValueError(
            f"placebo and psilocybin must both be (P, M); got {placebo.shape} and "
            f"{psilocybin.shape}."
        )
    if not (np.isfinite(placebo).all() and np.isfinite(psilocybin).all()):
        raise ValueError("the value tables hold non-finite entries.")


@dataclass(frozen=True)
class MixScores:
    """Per-mix group summaries, each ``(M,)``."""

    separation: np.ndarray
    snr_placebo: np.ndarray
    snr_psilocybin: np.ndarray
    score: np.ndarray


def mix_scores(placebo: np.ndarray, psilocybin: np.ndarray, lam: float) -> MixScores:
    """Score every mix: mean paired difference ``+ lam ·`` mean Placebo value.

    :param placebo: ``(P, M)`` per-participant values, Placebo.
    :param psilocybin: ``(P, M)``, the same participants and mixes, Psilocybin.
    """
    placebo = np.asarray(placebo, dtype=float)
    psilocybin = np.asarray(psilocybin, dtype=float)
    _validate_pair(placebo, psilocybin)
    separation = (placebo - psilocybin).mean(axis=0)
    snr_placebo = placebo.mean(axis=0)
    return MixScores(
        separation=separation,
        snr_placebo=snr_placebo,
        snr_psilocybin=psilocybin.mean(axis=0),
        score=separation + lam * snr_placebo,
    )


def best_mix(placebo: np.ndarray, psilocybin: np.ndarray, lam: float) -> int:
    """Index of the highest-scoring mix (the first, on a tie)."""
    return int(np.argmax(mix_scores(placebo, psilocybin, lam).score))


def swap_patterns(
    n_participants: int,
    n_permutations: int | None = None,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Ways to swap the conditions of some participants, ``(N, P)`` boolean.

    Row 0 swaps nobody (the observed labelling).

    :param n_permutations: ``None`` enumerates all ``2^P``; otherwise row 0 plus
        ``n_permutations − 1`` patterns drawn uniformly (Monte Carlo).
    """
    if n_permutations is None:
        codes = np.arange(2**n_participants, dtype=np.int64)
        return ((codes[:, None] >> np.arange(n_participants)) & 1).astype(bool)
    if n_permutations < 2:
        raise ValueError(f"n_permutations must be >= 2; got {n_permutations}.")
    rng = np.random.default_rng() if rng is None else rng
    drawn = rng.integers(0, 2, size=(n_permutations - 1, n_participants)).astype(bool)
    return np.concatenate([np.zeros((1, n_participants), dtype=bool), drawn])


def sign_flip_null(
    placebo: np.ndarray,
    psilocybin: np.ndarray,
    lam: float,
    *,
    n_permutations: int | None = None,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, float]:
    """Null of the *selected* mix's score, the selection redone every time.

    Under "no condition effect" a participant's two recordings are exchangeable, so
    every swap pattern is an equally likely relabelling. For each pattern the best mix
    is picked again and its score kept; the observed max score is then ranked against
    those maxima. Because the maximum over mixes is taken inside every relabelling,
    the p-value accounts for having chosen the mix.

    :param n_permutations: ``None`` (default) is exact, all ``2^P`` patterns; a number
        draws that many instead (see :func:`swap_patterns`).
    :return: ``(null, p)`` — the max score per pattern (row 0 the observed labelling)
        and the one-sided p-value ``mean(null >= observed)``, at least ``1 / N``.
    """
    placebo = np.asarray(placebo, dtype=float)
    psilocybin = np.asarray(psilocybin, dtype=float)
    _validate_pair(placebo, psilocybin)
    n_participants = placebo.shape[0]
    swaps = swap_patterns(n_participants, n_permutations, rng).astype(float)
    difference = placebo - psilocybin
    null = np.empty(swaps.shape[0])
    for start in range(0, swaps.shape[0], _NULL_BLOCK):
        block = swaps[start : start + _NULL_BLOCK]  # (B, P), 1 = swapped
        # A swapped participant contributes −δ, and its Psilocybin value as "Placebo".
        separation = (1.0 - 2.0 * block) @ difference
        snr = (1.0 - block) @ placebo + block @ psilocybin
        null[start : start + block.shape[0]] = (
            (separation + lam * snr) / n_participants
        ).max(axis=1)
    observed = null[0]
    # A relative tolerance so the observed labelling's ties with itself always count.
    tol = 1e-12 * max(1.0, abs(observed))
    return null, float(np.mean(null >= observed - tol))


def leave_one_out(
    placebo: np.ndarray, psilocybin: np.ndarray, lam: float
) -> tuple[np.ndarray, np.ndarray]:
    """Pick the mix without each participant, then read that participant through it.

    :return: ``(choices, held_out)`` — ``(P,)`` the mix picked without participant
        *p*, and ``(P,)`` participant *p*'s Placebo − Psilocybin through it. The latter
        never comes from a mix their own data helped choose.
    """
    placebo = np.asarray(placebo, dtype=float)
    psilocybin = np.asarray(psilocybin, dtype=float)
    _validate_pair(placebo, psilocybin)
    n_participants = placebo.shape[0]
    if n_participants < 2:
        raise ValueError("leave-one-out needs at least two participants.")
    choices = np.empty(n_participants, dtype=int)
    held_out = np.empty(n_participants)
    for p in range(n_participants):
        keep = np.arange(n_participants) != p
        choices[p] = best_mix(placebo[keep], psilocybin[keep], lam)
        held_out[p] = placebo[p, choices[p]] - psilocybin[p, choices[p]]
    return choices, held_out


def component_pick_counts(
    sign_vectors: np.ndarray, choices: np.ndarray
) -> pd.DataFrame:
    """How often each component entered the chosen mixes, by sign.

    :param sign_vectors: ``(M, K)``.
    :param choices: Indices into *sign_vectors*, e.g. :func:`leave_one_out`'s.
    :return: One row per component: ``component`` (1-based), ``plus``, ``minus``,
        ``share`` (of the choices that hold it at all).
    """
    picked = np.asarray(sign_vectors)[np.asarray(choices, dtype=int)]
    plus = (picked > 0).sum(axis=0)
    minus = (picked < 0).sum(axis=0)
    return pd.DataFrame(
        {
            "component": np.arange(1, picked.shape[1] + 1),
            "plus": plus,
            "minus": minus,
            "share": (plus + minus) / max(len(choices), 1),
        }
    )


def mix_table(
    sign_vectors: np.ndarray,
    placebo: np.ndarray,
    psilocybin: np.ndarray,
    lambdas: Sequence[float],
    *,
    prefix: str = "CC",
) -> pd.DataFrame:
    """Every mix at every ``λ``: members, group summaries, score and rank.

    :return: One row per (``lambda``, mix): ``mix`` (index into *sign_vectors*),
        ``members``, ``n_members``, ``separation``, ``snr_placebo``,
        ``snr_psilocybin``, ``score`` and ``rank`` (1 = best at that ``λ``).
    """
    labels = [mix_label(s, prefix) for s in sign_vectors]
    n_members = np.count_nonzero(sign_vectors, axis=1)
    frames = []
    for lam in lambdas:
        scores = mix_scores(placebo, psilocybin, lam)
        order = np.argsort(-scores.score, kind="stable")
        rank = np.empty_like(order)
        rank[order] = np.arange(1, order.size + 1)
        frames.append(
            pd.DataFrame(
                {
                    "lambda": float(lam),
                    "mix": np.arange(len(labels)),
                    "members": labels,
                    "n_members": n_members,
                    "separation": scores.separation,
                    "snr_placebo": scores.snr_placebo,
                    "snr_psilocybin": scores.snr_psilocybin,
                    "score": scores.score,
                    "rank": rank,
                }
            )
        )
    return pd.concat(frames, ignore_index=True)
