"""
Every way of picking a CorrCA mix, compared on one footing (stage 09).

A *pick* is one weighting ``c`` of the ``K`` max-abs-normalised CorrCA filters, made by
a :class:`Procedure`, which combines a selection space, a criterion and a kind:

* **space** — what the criterion reads:

  - ``40hz``: the per-participant 40 Hz value of one (selection, window) cell, the
    stage's tested value (median over trials of the stimulus-window mean);
  - ``onset``: the onset-locked, baseline-normalised TF map of one stimulus window,
    **averaged over trials** (the mean, which makes the map of any ``c`` exact from a
    few statistics, :class:`MapStatistics`);
  - ``whole``: the whole recording's time-z-scored map, binned, with no onsets.

* **criterion** — ``separation`` (Placebo − Psilocybin) or ``snr`` (Placebo alone). On
  the 40 Hz value both are signed means. On a map both are an *energy*: the mean
  moderated t² over the map's pixels, of the paired Pl − Ps t or of the one-sample
  Placebo t (against 0, no change from baseline). An energy is unsigned.
* **kind** — ``binary`` (the enumerated sign vectors), ``single`` (one component,
  ``±e_k``: the best single CC) or ``continuous`` (any direction,
  :func:`~src.analysis.component_combination.maximise_direction`).

Beside them, :meth:`Procedure.first_component` makes no selection: it always picks
CC 1, the component CorrCA ranks first, as the reference every selection must beat.

Every pick is tested twice at 40 Hz, one-sided, each test against its own *null*
(:data:`NULLS`, :func:`tested_t`):

* ``separation`` — the paired t of Placebo − Psilocybin; a relabelling swaps the two
  conditions of some participants.
* ``snr`` — the one-sample t of the Placebo value against 0; a relabelling negates
  some participants' Placebo (their stimulus-locked response, as no response leaves
  it symmetric about 0) and leaves Psilocybin as it is.

An unsigned pick is first oriented by its pooled 40 Hz response (Placebo +
Psilocybin) under the same relabelling. Each null redoes the whole procedure under
every relabelling (:func:`pick`, with *flips* and *null*), so the p of a pick pays for
its selection whatever the space, criterion and kind.

All functions are pure (no I/O, no plotting) and never mutate their inputs.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np

from src.analysis import component_combination as cc

SPACES: tuple[str, ...] = ("40hz", "onset", "whole")
CRITERIA: tuple[str, ...] = ("separation", "snr")
KINDS: tuple[str, ...] = ("binary", "single", "continuous")

#: The space and criterion of the pick no criterion makes (CC 1).
FIXED: str = "fixed"
NO_CRITERION: str = "none"

#: Short names for tables, legends and titles.
SPACE_LABELS = {
    "40hz": "40 Hz",
    "onset": "TF onset",
    "whole": "TF whole",
    FIXED: "Fixed",
}
CRITERION_LABELS = {
    "separation": "Pl−Ps",
    "snr": "Placebo SNR",
    NO_CRITERION: "no selection",
}

#: The two tests and their relabellings: ``separation`` swaps a participant's
#: conditions, ``snr`` negates their Placebo.
NULLS: tuple[str, ...] = ("separation", "snr")
NULL_LABELS = {
    "separation": "Pl > Ps at 40 Hz (condition swaps)",
    "snr": "Placebo > 0 at 40 Hz (Placebo sign flips)",
}

#: Map values (participants × mixes × pixels) one block of a map criterion holds.
_MAP_BLOCK_VALUES: int = 4_000_000


@dataclass(frozen=True)
class Procedure:
    """One way of picking a mix.

    :param cell: Where the criterion reads: ``(selection, window)`` for ``40hz``,
        ``(window,)`` for ``onset``, ``()`` for ``whole`` and the fixed CC 1.
    """

    space: str
    criterion: str
    kind: str
    cell: tuple[str, ...]

    @classmethod
    def first_component(cls) -> Procedure:
        """CC 1, picked whatever the data: no selection to pay for."""
        return cls(FIXED, NO_CRITERION, "single", ())

    @property
    def fixed(self) -> bool:
        return self.space == FIXED

    def __post_init__(self) -> None:
        if self.fixed:
            if (self.criterion, self.kind, self.cell) != (NO_CRITERION, "single", ()):
                raise ValueError("the fixed procedure is CC 1 alone.")
            return
        if self.space not in SPACES:
            raise ValueError(f"space must be one of {SPACES}; got {self.space!r}.")
        if self.criterion not in CRITERIA:
            raise ValueError(f"criterion must be one of {CRITERIA}.")
        if self.kind not in KINDS:
            raise ValueError(f"kind must be one of {KINDS}; got {self.kind!r}.")

    @property
    def signed(self) -> bool:
        """A 40 Hz criterion sets the pick's sign; an energy does not, nor does the
        fixed CC 1, whose sign CorrCA leaves arbitrary."""
        return self.space == "40hz"

    @property
    def label(self) -> str:
        if self.fixed:
            return "CC 1 (no selection)"
        return (
            f"{SPACE_LABELS[self.space]} · {CRITERION_LABELS[self.criterion]} · "
            f"{self.kind}"
        )

    @property
    def key(self) -> str:
        """``space__criterion__kind`` (``fixed__cc1`` for CC 1), for file and column
        names."""
        if self.fixed:
            return f"{FIXED}__cc1"
        return f"{self.space}__{self.criterion}__{self.kind}"


# ---------------------------------------------------------------------------
# Maps of any weighting
# ---------------------------------------------------------------------------


def onset_map_statistics(
    trials: np.ndarray, baseline_mask: np.ndarray, window_mask: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """One recording's trials of ``K`` components at every frequency, reduced to what
    the trial-mean onset map of any weighting needs (:class:`MapStatistics`).

    :param trials: ``(K, F, N, S)``.
    :param baseline_mask: ``(S,)`` the pre-stimulus samples.
    :param window_mask: ``(S,)`` the samples of the map.
    :return: ``(numerator, covariance)``: ``(K, F, W)`` the trial mean of each sample
        minus that trial's baseline mean, and ``(F, K, K)`` the baseline covariance
        (``ddof = 1``) averaged over trials.
    :raises ValueError: If *trials* is not 4-D or the baseline has < 2 samples.
    """
    trials = np.asarray(trials, dtype=float)
    base_mask = np.asarray(baseline_mask, dtype=bool)
    n_base = int(base_mask.sum())
    if trials.ndim != 4 or n_base < 2:
        raise ValueError(
            f"need (K, F, N, S) trials and >= 2 baseline samples; got {trials.shape} "
            f"and {n_base}."
        )
    base = trials[..., base_mask]
    base_mean = base.mean(axis=-1)  # (K, F, N)
    centred = base - base_mean[..., None]
    covariance = np.einsum("kfnb,lfnb->fkl", centred, centred) / (
        trials.shape[2] * (n_base - 1)
    )
    window = trials[..., np.asarray(window_mask, dtype=bool)]
    numerator = (window - base_mean[..., None]).mean(axis=2)
    return numerator, covariance


@dataclass(frozen=True)
class MapStatistics:
    """Per-participant maps of ``K`` components, from which any weighting's map
    follows exactly::

        map_p(c)[f, t] = cᵀ numerator[p, :, f, t] / sqrt(cᵀ covariance[p, f] c)

    That is the trial mean of :func:`~src.analysis.assr_trials.baseline_normalise`'s
    ``z`` (each trial's baseline mean subtracted, divided by the baseline SD pooled over
    the recording's trials). With ``covariance = None`` the map is linear in ``c``
    (the whole recording's projections); a pixel's t, hence an energy, does not change
    with ``c``'s scale either way.
    """

    #: ``(P, K, F, T)``.
    numerator: np.ndarray
    #: ``(P, F, K, K)`` or ``None``.
    covariance: np.ndarray | None = None

    @property
    def pixels(self) -> int:
        return int(np.prod(self.numerator.shape[2:]))

    def maps(self, weights: np.ndarray) -> np.ndarray:
        """``(P, M, F, T)`` every participant's map through each row of *weights*."""
        weights = np.atleast_2d(np.asarray(weights, dtype=float))
        # (P, F, T, M) → (P, M, F, T)
        out = np.moveaxis(np.tensordot(self.numerator, weights, axes=(1, 1)), -1, 1)
        if self.covariance is None:
            return out
        variance = np.einsum("mk,pfkl,ml->pmf", weights, self.covariance, weights)
        scale = np.full(variance.shape, np.nan)
        np.sqrt(variance, out=scale, where=variance > 0)
        return out / scale[..., None]

    def subset(self, keep: np.ndarray) -> MapStatistics:
        return MapStatistics(
            self.numerator[keep],
            None if self.covariance is None else self.covariance[keep],
        )


def _check_null(null: str) -> None:
    if null not in NULLS:
        raise ValueError(f"null must be one of {NULLS}; got {null!r}.")


def _relabel(
    placebo: np.ndarray,
    psilocybin: np.ndarray,
    flips: np.ndarray,
    null: str = "separation",
) -> tuple[np.ndarray, np.ndarray]:
    """The two conditions under the relabelling *flips* (``(P,)``, along axis 0):
    the marked participants' conditions swapped (``separation``) or their Placebo
    negated (``snr``)."""
    _check_null(null)
    shape = (-1,) + (1,) * (np.ndim(placebo) - 1)
    marked = np.asarray(flips, dtype=bool).reshape(shape)
    if null == "snr":
        return np.where(marked, -placebo, placebo), psilocybin
    return (
        np.where(marked, psilocybin, placebo),
        np.where(marked, placebo, psilocybin),
    )


def map_t(
    placebo: np.ndarray,
    psilocybin: np.ndarray,
    criterion: str,
    flips: np.ndarray | None = None,
    null: str = "separation",
) -> np.ndarray:
    """The moderated t of every pixel of every mix's map.

    :param placebo: ``(P, M, ...)`` maps; *psilocybin* the same.
    :param criterion: ``separation``: the paired t of Pl − Ps; ``snr``: the
        one-sample t of the Placebo map.
    :param flips: ``(P,)`` the participants the relabelling marks (:func:`_relabel`).
    :param null: How *flips* relabels.
    :return: ``(M, ...)``.
    """
    if criterion not in CRITERIA:
        raise ValueError(f"criterion must be one of {CRITERIA}; got {criterion!r}.")
    placebo = np.asarray(placebo, dtype=float)
    psilocybin = np.asarray(psilocybin, dtype=float)
    n, n_mixes = placebo.shape[:2]
    if flips is not None:
        placebo, psilocybin = _relabel(placebo, psilocybin, flips, null)
    values = placebo - psilocybin if criterion == "separation" else placebo
    flat = values.reshape(n, n_mixes, -1)
    t = cc.moderated_t_from_sums(flat.sum(axis=0), (flat**2).sum(axis=0), n)
    return t.reshape(placebo.shape[1:])


def map_energy(
    placebo: np.ndarray,
    psilocybin: np.ndarray,
    criterion: str,
    flips: np.ndarray | None = None,
    null: str = "separation",
) -> np.ndarray:
    """``(M,)`` each mix's energy: the mean moderated t² over its map (:func:`map_t`).

    Every pixel weighs the same, so every frequency row does; a difference or a
    response in either direction counts.
    """
    placebo = np.asarray(placebo)
    n, n_mixes = placebo.shape[:2]
    block = max(1, _MAP_BLOCK_VALUES // max(1, n * int(np.prod(placebo.shape[2:]))))
    return np.concatenate(
        [
            (
                map_t(
                    placebo[:, i : i + block],
                    np.asarray(psilocybin)[:, i : i + block],
                    criterion,
                    flips,
                    null,
                ).reshape(min(block, n_mixes - i), -1)
                ** 2
            ).mean(axis=-1)
            for i in range(0, n_mixes, block)
        ]
    )


def value_criterion(
    placebo: np.ndarray,
    psilocybin: np.ndarray,
    criterion: str,
    flips: np.ndarray | None = None,
    null: str = "separation",
) -> np.ndarray:
    """``(M,)`` a 40 Hz criterion, signed: mean Pl − Ps, or mean Placebo.

    :param placebo: ``(P, M)`` per-participant values; *psilocybin* the same.
    """
    if flips is not None:
        placebo, psilocybin = _relabel(placebo, psilocybin, flips, null)
    return cc.objective_values(placebo, psilocybin, criterion).mean(axis=0)


# ---------------------------------------------------------------------------
# Picking
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PickData:
    """Everything the procedures pick from, for one store.

    The binary tables are read once here, as a relabelling only regroups or negates
    them.

    :param sign_vectors: ``(M, K)`` the canonical half of the binary mixes.
    :param signed_vectors: ``(M', K)`` the binary mixes a signed (40 Hz) criterion
        picks from: both signs, unless only ``{0, +1}`` mixes are enumerated.
    :param values: ``(selection, window)`` → (Placebo, Psilocybin)
        :class:`~src.analysis.component_combination.TrialStatistics`.
    :param maps: ``("onset", window)`` or ``("whole",)`` → (Placebo, Psilocybin)
        :class:`MapStatistics`.
    :param directions: ``(R, K)`` random directions every continuous search screens:
        the same in every relabelling, so the search is one fixed procedure.
    :param n_refine: Screened directions refined by Nelder–Mead.
    """

    sign_vectors: np.ndarray
    signed_vectors: np.ndarray
    values: dict[tuple[str, ...], tuple[cc.TrialStatistics, cc.TrialStatistics]]
    maps: dict[tuple[str, ...], tuple[MapStatistics, MapStatistics]]
    directions: np.ndarray
    n_refine: int = 3
    maxiter_per_component: int = 200
    binary_values: dict = field(default_factory=dict)
    binary_maps: dict = field(default_factory=dict)

    @classmethod
    def build(cls, **kwargs) -> PickData:
        """The data with its binary tables read once (``(P, M)`` values, ``(P, M, F,
        T)`` float32 maps)."""
        data = cls(**kwargs)
        binary_values = {
            cell: tuple(s.values(data.signed_vectors) for s in pair)
            for cell, pair in data.values.items()
        }
        binary_maps = {
            cell: tuple(s.maps(data.sign_vectors).astype(np.float32) for s in pair)
            for cell, pair in data.maps.items()
        }
        return replace(data, binary_values=binary_values, binary_maps=binary_maps)

    def subset(self, keep: np.ndarray) -> PickData:
        """The same data for the participants *keep* selects."""
        return replace(
            self,
            values={
                c: tuple(s.subset(keep) for s in pair)
                for c, pair in self.values.items()
            },
            maps={
                c: tuple(s.subset(keep) for s in pair) for c, pair in self.maps.items()
            },
            binary_values={
                c: tuple(v[keep] for v in pair)
                for c, pair in self.binary_values.items()
            },
            binary_maps={
                c: tuple(v[keep] for v in pair) for c, pair in self.binary_maps.items()
            },
        )


def _map_key(procedure: Procedure) -> tuple[str, ...]:
    return (procedure.space, *procedure.cell)


def _single_rows(vectors: np.ndarray) -> np.ndarray:
    """The rows of *vectors* with one member: the single components."""
    rows = np.flatnonzero(np.count_nonzero(vectors, axis=1) == 1)
    if rows.size == 0:
        raise ValueError("the binary mixes hold no single component.")
    return rows


def pick(
    procedure: Procedure,
    data: PickData,
    flips: np.ndarray | None = None,
    null: str = "separation",
) -> tuple[np.ndarray, float]:
    """The mix *procedure* picks, under the relabelling *flips*.

    :param flips: ``(P,)`` the participants the relabelling marks; ``None`` is the
        observed data.
    :param null: How *flips* relabels (:func:`_relabel`).
    :return: ``(weights, score)`` — ``(K,)`` with the largest ``|c_k|`` 1 (a binary
        or single pick is its sign vector), and the criterion's value (NaN for the
        fixed CC 1).
    """
    if procedure.fixed:
        weights = np.zeros(data.sign_vectors.shape[1])
        weights[0] = 1.0
        return weights, float("nan")
    if procedure.kind in ("binary", "single"):
        # A signed criterion picks from both signs of every mix, an energy from the
        # canonical half; a single pick from those tables' one-member rows.
        if procedure.signed:
            vectors = data.signed_vectors
            placebo, psilocybin = data.binary_values[procedure.cell]
            criterion = value_criterion
        else:
            vectors = data.sign_vectors
            placebo, psilocybin = data.binary_maps[_map_key(procedure)]
            criterion = map_energy
        if procedure.kind == "single":
            rows = _single_rows(vectors)
            vectors, placebo, psilocybin = (
                vectors[rows],
                placebo[:, rows],
                psilocybin[:, rows],
            )
        scores = criterion(placebo, psilocybin, procedure.criterion, flips, null)
        best = int(np.argmax(scores))
        return vectors[best].astype(float), float(scores[best])
    if procedure.space == "40hz":
        stats = data.values[procedure.cell]

        def score(w: np.ndarray) -> np.ndarray:
            return value_criterion(
                stats[0].values(w), stats[1].values(w), procedure.criterion, flips, null
            )

        starts, block = data.signed_vectors, 512
    else:
        stats = data.maps[_map_key(procedure)]

        def score(w: np.ndarray) -> np.ndarray:
            return map_energy(
                stats[0].maps(w), stats[1].maps(w), procedure.criterion, flips, null
            )

        n_participants = stats[0].numerator.shape[0]
        starts = data.sign_vectors
        block = max(1, _MAP_BLOCK_VALUES // (n_participants * stats[0].pixels))
    return cc.maximise_direction(
        score,
        np.concatenate([starts, data.directions], axis=0),
        n_refine=data.n_refine,
        maxiter_per_component=data.maxiter_per_component,
        block=block,
    )


def tested_t(
    picks: np.ndarray,
    flips: np.ndarray,
    placebo: cc.TrialStatistics,
    psilocybin: cc.TrialStatistics,
    *,
    orient: bool,
    null: str = "separation",
) -> tuple[np.ndarray, np.ndarray]:
    """The 40 Hz t of each relabelling's pick, read under that relabelling.

    :param picks: ``(N, K)`` relabelling *i*'s pick in row *i*.
    :param flips: ``(N, P)`` the relabellings; row 0 the observed one.
    :param placebo: The tested cell's statistics; *psilocybin* the same.
    :param orient: Flip each pick so its pooled 40 Hz response (Placebo +
        Psilocybin, as relabelled) is positive: an unsigned criterion's pick. A
        condition swap leaves the pooled response as it is.
    :param null: ``separation``: the paired t of Pl − Ps under condition swaps;
        ``snr``: the one-sample t of Placebo under Placebo sign flips.
    :return: ``(t, orientation)``, each ``(N,)``.
    """
    _check_null(null)
    pl = placebo.values(picks)  # (P, N)
    ps = psilocybin.values(picks)
    marked = np.asarray(flips, dtype=bool).T
    if null == "snr":
        pl_r, ps_r = np.where(marked, -pl, pl), ps
    else:
        pl_r, ps_r = np.where(marked, ps, pl), np.where(marked, pl, ps)
    orientation = np.ones(pl.shape[1])
    if orient:
        orientation = np.where((pl_r + ps_r).mean(axis=0) < 0, -1.0, 1.0)
    d = (pl_r - ps_r if null == "separation" else pl_r) * orientation
    n = d.shape[0]
    return cc.t_from_sums(d.sum(axis=0), (d**2).sum(axis=0), n), orientation


def joint_p(t_null: np.ndarray) -> float:
    """One-sided p of row 0 of *t_null* against every row, ``mean(t >= t_0)``."""
    t_null = np.asarray(t_null, dtype=float)
    tol = 1e-12 * max(1.0, abs(t_null[0]))
    return float(np.mean(t_null >= t_null[0] - tol))


def held_out(
    picks: np.ndarray,
    placebo: cc.TrialStatistics,
    psilocybin: cc.TrialStatistics,
    *,
    orient: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Each participant read through the pick made without them.

    :param picks: ``(P, K)`` row *p* picked without participant *p*.
    :param orient: Orient each pick by the *other* participants' pooled 40 Hz
        response, so nothing of the held-out participant enters it.
    :return: ``(separation, placebo)`` — ``(P,)`` each participant's oriented 40 Hz
        Pl − Ps and Placebo value.
    """
    pl = placebo.values(picks)  # (P, P): participant × pick
    ps = psilocybin.values(picks)
    n = pl.shape[0]
    rows = np.arange(n)
    sign = np.ones(n)
    if orient:
        pooled = pl + ps
        others = (pooled.sum(axis=0) - pooled[rows, rows]) / (n - 1)
        sign = np.where(others < 0, -1.0, 1.0)
    return sign * (pl[rows, rows] - ps[rows, rows]), sign * pl[rows, rows]
