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

A second criterion (:func:`tf_energy_scores`) ranks the mixes by the energy of their
Placebo − Psilocybin moderated t over the whole TF map of the stimulus window, with no
frequency singled out; :func:`selected_mix_test` then tests the pick's 40 Hz value for
Placebo > Psilocybin with the selection redone under every relabelling.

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
    return null, float(null_p_values(null, null[:1])[0])


def null_p_values(null: np.ndarray, scores: np.ndarray) -> np.ndarray:
    """Each score's p against the null of the *best* score, ``mean(null >= score)``.

    Every relabelling's maximum is taken over all mixes, so a mix ranked below the
    best is held to the same selection-aware threshold: the p of any mix accounts for
    the whole search (a max-statistic, familywise p).

    :param null: ``(N,)`` from :func:`sign_flip_null`.
    :param scores: ``(n,)`` observed scores to rank.
    """
    null = np.asarray(null, dtype=float)
    scores = np.atleast_1d(np.asarray(scores, dtype=float))
    # A relative tolerance so the observed labelling's ties with itself always count.
    tol = 1e-12 * np.maximum(1.0, np.abs(scores))
    return np.mean(null[None, :] >= (scores - tol)[:, None], axis=1)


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


# ---------------------------------------------------------------------------
# Selection by the Placebo − Psilocybin energy of the whole TF map
# ---------------------------------------------------------------------------

#: Values (``block × M × F × W``) one relabelling block of :func:`tf_energy_scores`
#: holds at most, which bounds its memory.
_ENERGY_BLOCK_VALUES: int = 25_000_000
_MAX_ENERGY_BLOCK: int = 64


def mix_sources(component_sources: np.ndarray, sign_vectors: np.ndarray) -> np.ndarray:
    """Every mix's output from the single normalised filters' outputs.

    A filter is linear, so the output of ``v_s = Σ s_k w_k / ‖s‖₀`` is the same signed
    mean of the components' outputs — :func:`subset_mean_filters` applied to signals.
    The components are read once, however many mixes there are.

    :param component_sources: ``(K, ...)`` outputs of the max-abs-normalised filters.
    :param sign_vectors: ``(M, K)``.
    :return: ``(M, ...)``.
    """
    sign_vectors = np.asarray(sign_vectors, dtype=float)
    counts = np.count_nonzero(sign_vectors, axis=1)
    if (counts == 0).any():
        raise ValueError("a sign vector has no member.")
    sources = np.asarray(component_sources)
    weights = (sign_vectors / counts[:, None]).astype(sources.dtype, copy=False)
    return np.tensordot(weights, sources, axes=(1, 0))


def _t_from_sums(total: np.ndarray, sum_sq: np.ndarray, n: int) -> np.ndarray:
    mean = total / n
    var = np.maximum(sum_sq - n * mean**2, 0.0) / (n - 1)
    out = np.zeros_like(mean)
    np.divide(mean, np.sqrt(var / n), out=out, where=var > 0)
    return out


def _moderated_t_from_sums(total: np.ndarray, sum_sq: np.ndarray, n: int) -> np.ndarray:
    """Paired t with each pixel's variance shrunk toward the median of its map.

    The last axis holds one map's pixels. Swapping a participant's conditions negates
    their difference and leaves its square alone, so a relabelled t needs only a new
    signed *total*; *sum_sq* broadcasts against it.
    """
    mean = total / n
    var = np.maximum(sum_sq - n * mean**2, 0.0) / (n - 1)
    s0 = np.median(var, axis=-1, keepdims=True)
    scale = np.sqrt((var + s0) / n)
    out = np.zeros_like(mean)
    np.divide(mean, scale, out=out, where=scale > 0)
    return out


def moderated_t(differences: np.ndarray) -> np.ndarray:
    """Moderated paired t of every pixel of every map.

    ``t̃ = mean / sqrt((var + s0²) / P)``, with ``s0²`` the median pixel variance of
    the same map. With few participants some pixels get a tiny variance by chance and
    a plain t² explodes there; the shrinkage keeps them from dominating a sum of t².

    :param differences: ``(P, ..., F, W)`` Placebo − Psilocybin; the last two axes
        are one map.
    :return: ``(..., F, W)``.
    """
    d = np.asarray(differences, dtype=float)
    if d.ndim < 3 or d.shape[0] < 2:
        raise ValueError(f"need (P >= 2, ..., F, W) differences; got {d.shape}.")
    n = d.shape[0]
    flat = d.reshape(n, *d.shape[1:-2], -1)
    t = _moderated_t_from_sums(flat.sum(axis=0), (flat**2).sum(axis=0), n)
    return t.reshape(d.shape[1:])


@dataclass(frozen=True)
class TfEnergyScores:
    """:func:`tf_energy_scores`' result."""

    #: ``(M,)`` mean ``t̃²`` over the window's pixels: the ranking score.
    score: np.ndarray
    #: ``(M, F)`` the same mean per frequency row (over time only).
    freq_profile: np.ndarray
    #: ``(M, F, W)`` the observed moderated t, Placebo − Psilocybin.
    t_obs: np.ndarray
    #: ``(M,)`` the mixes, best first (ties: lower index).
    order: np.ndarray
    #: ``(N, R)`` each relabelling's top ``R`` mixes, best first, row 0 the observed;
    #: ``None`` without the selection null.
    null_top: np.ndarray | None
    #: ``(N, P)`` the relabellings, ``True`` where a participant's conditions are
    #: swapped; ``None`` without the selection null.
    null_flips: np.ndarray | None

    def best(self) -> int:
        """The winning mix."""
        return int(self.order[0])


def tf_energy_scores(
    placebo: np.ndarray,
    psilocybin: np.ndarray,
    *,
    n_top: int = 5,
    n_permutations: int | None = None,
    rng: np.random.Generator | None = None,
    selection_null: bool = True,
) -> TfEnergyScores:
    """Rank mixes by the energy of their Placebo − Psilocybin TF map.

    Per mix, the moderated paired t of every pixel (:func:`moderated_t`), and the
    score ``S = mean over (f, t) of t̃²``. It needs no threshold and counts strength.
    Every frequency row weighs the same, and the score is unsigned: a difference in
    either direction is separation, and ``s`` and ``−s`` tie.

    With *selection_null*, the ranking is redone under every condition relabelling
    and each relabelling's top mixes kept (:attr:`TfEnergyScores.null_top`), so a
    test of the pick (:func:`selected_mix_test`) can redo the selection too.
    Relabellings swap a subset of participants' conditions (row 0 swaps none); all
    ``2^P`` are enumerated when *n_permutations* is ``None`` or at least that many.

    :param placebo: ``(P, M, F, W)`` per-participant TF maps through every mix.
    :param psilocybin: The same participants and mixes, Psilocybin.
    :param n_top: How many top mixes each relabelling keeps.
    :raises ValueError: On a shape mismatch, non-finite maps, fewer than two
        participants or ``n_top < 1``.
    """
    placebo = np.asarray(placebo, dtype=float)
    psilocybin = np.asarray(psilocybin, dtype=float)
    if placebo.shape != psilocybin.shape or placebo.ndim != 4:
        raise ValueError(
            "placebo and psilocybin must both be (P, M, F, W); got "
            f"{placebo.shape} and {psilocybin.shape}."
        )
    if not (np.isfinite(placebo).all() and np.isfinite(psilocybin).all()):
        raise ValueError("the TF maps hold non-finite entries.")
    n_participants, n_mixes, n_freqs, n_times = placebo.shape
    if n_participants < 2:
        raise ValueError(f"need at least two participants; got {n_participants}.")
    if n_top < 1:
        raise ValueError(f"n_top must be >= 1; got {n_top}.")
    n_top = min(n_top, n_mixes)

    d = (placebo - psilocybin).reshape(n_participants, n_mixes, -1)
    sum_sq = np.einsum("pmx,pmx->mx", d, d)
    t_obs = _moderated_t_from_sums(d.sum(axis=0), sum_sq, n_participants)
    energy = t_obs**2
    score = energy.mean(axis=-1)
    order = np.argsort(-score, kind="stable")
    freq_profile = energy.reshape(n_mixes, n_freqs, n_times).mean(axis=-1)

    null_top = null_flips = None
    if selection_null:
        exact = n_permutations is None or 2**n_participants <= n_permutations
        null_flips = swap_patterns(
            n_participants, None if exact else n_permutations, rng
        )
        signs = 1.0 - 2.0 * null_flips.astype(float)
        null_top = np.empty((signs.shape[0], n_top), dtype=int)
        block = max(1, min(_MAX_ENERGY_BLOCK, _ENERGY_BLOCK_VALUES // d[0].size))
        for start in range(0, signs.shape[0], block):
            s = signs[start : start + block]
            t = _moderated_t_from_sums(
                np.tensordot(s, d, axes=(1, 0)), sum_sq, n_participants
            )
            relabelled = (t**2).mean(axis=-1)
            null_top[start : start + s.shape[0]] = np.argsort(
                -relabelled, axis=1, kind="stable"
            )[:, :n_top]
        # Row 0 is the observed labelling by definition; set it from the observed
        # ranking so a near-tie cannot differ by summation order.
        null_top[0] = order[:n_top]
    return TfEnergyScores(
        score=score,
        freq_profile=freq_profile,
        t_obs=t_obs.reshape(n_mixes, n_freqs, n_times),
        order=order,
        null_top=null_top,
        null_flips=null_flips,
    )


def tf_energy_leave_one_out(placebo: np.ndarray, psilocybin: np.ndarray) -> np.ndarray:
    """``(P,)`` the mix :func:`tf_energy_scores` picks without each participant."""
    placebo = np.asarray(placebo, dtype=float)
    psilocybin = np.asarray(psilocybin, dtype=float)
    n_participants = placebo.shape[0]
    if n_participants < 3:
        raise ValueError("leave-one-out needs at least three participants.")
    choices = np.empty(n_participants, dtype=int)
    for p in range(n_participants):
        keep = np.arange(n_participants) != p
        choices[p] = tf_energy_scores(
            placebo[keep], psilocybin[keep], n_top=1, selection_null=False
        ).best()
    return choices


def orient_by_pooled(
    placebo: np.ndarray, psilocybin: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """The sign that makes each mix's pooled response positive.

    The pooled response ``mean_p (Pl_p + Ps_p) / 2`` does not change when a
    participant's conditions are swapped, so an orientation chosen by it is blind to
    the labels and a one-sided test after it stays exact. Orienting by the sign of the
    difference would not be.

    :param placebo: ``(P, M)`` per-participant values.
    :param psilocybin: ``(P, M)``.
    :return: ``(orientation, pooled)``, each ``(M,)``: ``±1`` (``+1`` at zero), and
        the pooled response before orienting.
    """
    pooled = 0.5 * (np.asarray(placebo) + np.asarray(psilocybin)).mean(axis=0)
    return np.where(pooled < 0, -1.0, 1.0), pooled


@dataclass(frozen=True)
class SelectedMixTest:
    """:func:`selected_mix_test`' result; ``(M,)`` arrays cover every mix."""

    #: ``(M,)`` ``±1`` per mix (:func:`orient_by_pooled`).
    orientation: np.ndarray
    #: ``(M,)`` the oriented mix's pooled response (``>= 0``) and its one-sample t.
    pooled: np.ndarray
    pooled_t: np.ndarray
    #: ``(M,)`` the oriented mean Placebo − Psilocybin and its paired t, in sample.
    mean_diff: np.ndarray
    t: np.ndarray
    #: ``(N, R)`` under each relabelling, the paired t of that relabelling's rank-r
    #: pick; row 0 the observed labelling.
    t_null: np.ndarray
    #: ``(R,)`` one-sided p of the observed rank-r pick, ``mean(t_null >= t_obs)``.
    p: np.ndarray


def selected_mix_test(
    top: np.ndarray,
    flips: np.ndarray,
    placebo: np.ndarray,
    psilocybin: np.ndarray,
) -> SelectedMixTest:
    """Test the picked mixes for Placebo > Psilocybin, the pick redone every time.

    Each mix is oriented by its pooled response (:func:`orient_by_pooled`). Under
    relabelling ``i`` the rank-r pick is ``top[i, r]``, chosen on that relabelling's
    own data; its paired t is read under the same relabelling. The observed rank-r t
    is ranked against those, so its p pays for the selection, however strongly the
    selection data and the tested values are correlated.

    :param top: ``(N, R)`` mix indices, each relabelling's picks best first
        (:attr:`TfEnergyScores.null_top`).
    :param flips: ``(N, P)`` the relabellings; row 0 must swap nobody.
    :param placebo: ``(P, M)`` the tested per-participant values of the same mixes.
    :param psilocybin: ``(P, M)``.
    :raises ValueError: On inconsistent shapes, an index out of range or a row 0
        that swaps someone.
    """
    placebo = np.asarray(placebo, dtype=float)
    psilocybin = np.asarray(psilocybin, dtype=float)
    _validate_pair(placebo, psilocybin)
    n_participants, n_mixes = placebo.shape
    top = np.asarray(top)
    flips = np.asarray(flips, dtype=bool)
    if top.ndim != 2 or flips.shape != (top.shape[0], n_participants):
        raise ValueError(
            f"top must be (N, R) and flips (N, {n_participants}); got {top.shape} "
            f"and {flips.shape}."
        )
    if top.size and (top.min() < 0 or top.max() >= n_mixes):
        raise ValueError(f"top holds a mix index outside 0..{n_mixes - 1}.")
    if flips[0].any():
        raise ValueError("row 0 of flips must be the observed labelling.")

    orientation, _ = orient_by_pooled(placebo, psilocybin)
    d = (placebo - psilocybin) * orientation
    pooled = 0.5 * (placebo + psilocybin) * orientation
    sum_sq = (d**2).sum(axis=0)
    signs = 1.0 - 2.0 * flips.astype(float)
    t_null = _t_from_sums(
        np.einsum("np,pnr->nr", signs, d[:, top]), sum_sq[top], n_participants
    )
    t_obs = t_null[0]
    tol = 1e-12 * np.maximum(1.0, np.abs(t_obs))
    return SelectedMixTest(
        orientation=orientation,
        pooled=pooled.mean(axis=0),
        pooled_t=_t_from_sums(
            pooled.sum(axis=0), (pooled**2).sum(axis=0), n_participants
        ),
        mean_diff=d.mean(axis=0),
        t=_t_from_sums(d.sum(axis=0), sum_sq, n_participants),
        t_null=t_null,
        p=np.mean(t_null >= (t_obs - tol)[None, :], axis=0),
    )


def held_out_contrast(
    choices: np.ndarray, placebo: np.ndarray, psilocybin: np.ndarray
) -> np.ndarray:
    """Each participant's oriented Placebo − Psilocybin through the mix picked
    without them.

    The orientation comes from the other participants' pooled response, so nothing of
    the held-out participant enters the pick or its sign.

    :param choices: ``(P,)`` from :func:`tf_energy_leave_one_out`.
    :param placebo: ``(P, M)`` the tested values.
    :return: ``(P,)``.
    """
    placebo = np.asarray(placebo, dtype=float)
    psilocybin = np.asarray(psilocybin, dtype=float)
    _validate_pair(placebo, psilocybin)
    n_participants = placebo.shape[0]
    out = np.empty(n_participants)
    for p, m in enumerate(np.asarray(choices, dtype=int)):
        keep = np.arange(n_participants) != p
        sign = orient_by_pooled(placebo[keep, m : m + 1], psilocybin[keep, m : m + 1])[
            0
        ]
        out[p] = float(sign[0]) * (placebo[p, m] - psilocybin[p, m])
    return out


def tf_energy_table(
    result: TfEnergyScores, sign_vectors: np.ndarray, *, prefix: str = "CC"
) -> pd.DataFrame:
    """Every mix: members, TF energy score and rank (1 = best)."""
    rank = np.empty(result.order.size, dtype=int)
    rank[result.order] = np.arange(1, result.order.size + 1)
    return pd.DataFrame(
        {
            "mix": np.arange(result.order.size),
            "members": [mix_label(s, prefix) for s in sign_vectors],
            "n_members": np.count_nonzero(sign_vectors, axis=1),
            "score": result.score,
            "rank": rank,
        }
    )
