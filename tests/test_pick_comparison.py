"""
Tests for src/analysis/pick_comparison.py: the exact maps of any weighting, the two
criteria under a relabelling, the picks and the tested 40 Hz t.

The data are synthetic component trials and maps; a response or a Placebo −
Psilocybin shift is planted along one known direction where a test needs one.
"""

import numpy as np
import pytest

from src.analysis import assr_trials as at
from src.analysis import component_combination as cc
from src.analysis import pick_comparison as pc

P, K, F, N, S = 8, 3, 4, 20, 30
BASE = np.arange(S) < 10
WINDOW = np.arange(S) >= 15


def test_onset_map_statistics_reproduce_the_trial_mean_of_z():
    rng = np.random.default_rng(0)
    trials = rng.normal(size=(K, F, N, S)) + 3.0
    weights = rng.normal(size=(5, K))
    mixed = np.einsum("mk,kfns->mfns", weights, trials)
    z = at.baseline_normalise(mixed, BASE)[0]
    expected = z[..., WINDOW].mean(axis=-2)  # (M, F, W), mean over trials
    numerator, covariance = pc.onset_map_statistics(trials, BASE, WINDOW)
    stats = pc.MapStatistics(numerator[None], covariance[None])
    np.testing.assert_allclose(stats.maps(weights)[0], expected, rtol=1e-10)
    np.testing.assert_allclose(stats.maps(4.0 * weights), stats.maps(weights))


@pytest.mark.parametrize("criterion", pc.CRITERIA)
def test_a_relabelling_equals_swapping_the_maps(criterion):
    rng = np.random.default_rng(1)
    placebo = rng.normal(size=(P, 3, F, 6)) + 0.5
    psilocybin = rng.normal(size=(P, 3, F, 6))
    flips = np.zeros(P, dtype=bool)
    flips[[1, 4, 5]] = True
    swapped_pl, swapped_ps = placebo.copy(), psilocybin.copy()
    swapped_pl[flips], swapped_ps[flips] = psilocybin[flips], placebo[flips]
    np.testing.assert_allclose(
        pc.map_energy(placebo, psilocybin, criterion, flips),
        pc.map_energy(swapped_pl, swapped_ps, criterion),
    )


def _data(seed: int, shift: np.ndarray) -> pc.PickData:
    """Placebo trials carry *shift* (per component) in the window at every
    frequency; the 40 Hz cell reads frequency 0."""
    rng = np.random.default_rng(seed)
    num = {c: [] for c in ("pl", "ps")}
    cov = {c: [] for c in ("pl", "ps")}
    contrasts = {c: [] for c in ("pl", "ps")}
    for _ in range(P):
        for c in ("pl", "ps"):
            trials = rng.normal(size=(K, F, N, S)) + rng.normal(size=(K, F, N, 1))
            if c == "pl":
                trials[..., WINDOW] += shift[:, None, None, None]
            n_, c_ = pc.onset_map_statistics(trials, BASE, WINDOW)
            num[c].append(n_)
            cov[c].append(c_)
            by_window, _ = cc.trial_statistics(trials[:, 0], BASE, {"w": WINDOW})
            contrasts[c].append(by_window["w"])
    trial_stats = {
        c: cc.TrialStatistics(np.stack(contrasts[c]), np.stack([v[0] for v in cov[c]]))
        for c in ("pl", "ps")
    }
    maps = {
        c: pc.MapStatistics(np.stack(num[c]), np.stack(cov[c])) for c in ("pl", "ps")
    }
    signs = cc.enumerate_sign_vectors(K)
    return pc.PickData.build(
        sign_vectors=signs,
        signed_vectors=cc.with_negations(signs)[0],
        values={("40Hz", "w"): (trial_stats["pl"], trial_stats["ps"])},
        maps={("onset", "w"): (maps["pl"], maps["ps"])},
        directions=np.random.default_rng(seed + 100).normal(size=(64, K)),
    )


@pytest.mark.parametrize("space", ["40hz", "onset"])
@pytest.mark.parametrize("criterion", pc.CRITERIA)
def test_continuous_scores_no_lower_than_binary(space, criterion):
    data = _data(2, shift=np.array([0.6, -0.3, 0.0]))
    cell = ("40Hz", "w") if space == "40hz" else ("w",)
    binary = pc.pick(pc.Procedure(space, criterion, "binary", cell), data)
    continuous = pc.pick(pc.Procedure(space, criterion, "continuous", cell), data)
    assert continuous[1] >= binary[1] - 1e-12
    assert np.isclose(np.abs(continuous[0]).max(), 1.0)


def test_a_planted_placebo_response_is_found_and_tested():
    direction = np.array([1.0, -0.5, 0.0])
    data = _data(3, shift=0.8 * direction)
    procedure = pc.Procedure("onset", "snr", "continuous", ("w",))
    weights, _ = pc.pick(procedure, data)
    cosine = abs(weights @ direction) / np.linalg.norm(weights)
    assert cosine / np.linalg.norm(direction) > 0.9
    flips = cc.swap_patterns(P)
    picks = np.stack([weights] * len(flips))
    t, orientation = pc.tested_t(picks, flips, *data.values[("40Hz", "w")], orient=True)
    # The planted response is in Placebo only, so Pl − Ps is positive and the
    # observed labelling ranks at the top of a null that keeps the pick fixed.
    assert t[0] > 0 and pc.joint_p(t) < 0.05
    assert np.all(orientation == orientation[0])


def test_held_out_never_uses_the_held_out_participant():
    data = _data(4, shift=np.array([0.5, 0.0, 0.0]))
    placebo, psilocybin = data.values[("40Hz", "w")]
    picks = np.tile(np.array([1.0, 0.0, 0.0]), (P, 1))
    separation, pl = pc.held_out(picks, placebo, psilocybin, orient=False)
    values_pl = placebo.values(picks[:1])[:, 0]
    values_ps = psilocybin.values(picks[:1])[:, 0]
    np.testing.assert_allclose(separation, values_pl - values_ps)
    np.testing.assert_allclose(pl, values_pl)


def test_the_snr_relabelling_negates_placebo_only():
    rng = np.random.default_rng(5)
    placebo = rng.normal(size=(P, 3, F, 6)) + 0.5
    psilocybin = rng.normal(size=(P, 3, F, 6))
    flips = np.zeros(P, dtype=bool)
    flips[[0, 3]] = True
    negated = placebo.copy()
    negated[flips] *= -1
    for criterion in pc.CRITERIA:
        np.testing.assert_allclose(
            pc.map_energy(placebo, psilocybin, criterion, flips, "snr"),
            pc.map_energy(negated, psilocybin, criterion),
        )


def test_the_snr_test_reads_the_placebo_one_sample_t():
    data = _data(6, shift=np.array([0.7, 0.0, 0.0]))
    placebo, psilocybin = data.values[("40Hz", "w")]
    flips = cc.swap_patterns(P)
    weights = np.array([1.0, 0.0, 0.0])
    t, _ = pc.tested_t(
        np.tile(weights, (len(flips), 1)),
        flips,
        placebo,
        psilocybin,
        orient=False,
        null="snr",
    )
    pl = placebo.values(weights)[:, 0]
    assert np.isclose(t[0], cc.t_from_sums(pl.sum(), (pl**2).sum(), P))
    everyone = np.flatnonzero(flips.all(axis=1))[0]
    assert np.isclose(t[everyone], -t[0])


@pytest.mark.parametrize("kind", pc.KINDS)
def test_the_snr_null_redoes_the_selection(kind):
    """With no response anywhere, the picked mix's Placebo t is inflated in sample,
    and the null that redoes the pick does not call it significant."""
    data = _data(7, shift=np.zeros(K))
    procedure = pc.Procedure("40hz", "snr", kind, ("40Hz", "w"))
    flips = cc.swap_patterns(P)[::4]  # 64 relabellings keep the test quick
    picks = np.stack([pc.pick(procedure, data, f, "snr")[0] for f in flips])
    t, _ = pc.tested_t(
        picks, flips, *data.values[("40Hz", "w")], orient=False, null="snr"
    )
    assert t[0] > 0 and pc.joint_p(t) > 0.05


def test_a_planted_placebo_response_passes_the_snr_null():
    data = _data(8, shift=np.array([0.8, -0.4, 0.0]))
    procedure = pc.Procedure("40hz", "snr", "binary", ("40Hz", "w"))
    flips = cc.swap_patterns(P)
    picks = np.stack([pc.pick(procedure, data, f, "snr")[0] for f in flips])
    t, _ = pc.tested_t(
        picks, flips, *data.values[("40Hz", "w")], orient=False, null="snr"
    )
    assert pc.joint_p(t) < 0.05


@pytest.mark.parametrize("space", ["40hz", "onset"])
@pytest.mark.parametrize("criterion", pc.CRITERIA)
def test_the_single_pick_is_the_best_one_component(space, criterion):
    data = _data(9, shift=np.array([0.2, -0.7, 0.1]))
    cell = ("40Hz", "w") if space == "40hz" else ("w",)
    weights, score = pc.pick(pc.Procedure(space, criterion, "single", cell), data)
    assert np.count_nonzero(weights) == 1 and np.abs(weights).max() == 1.0
    singles = np.concatenate([np.eye(K), -np.eye(K)]) if space == "40hz" else np.eye(K)
    if space == "40hz":
        scores = pc.value_criterion(
            *(s.values(singles) for s in data.values[cell]), criterion
        )
    else:
        scores = pc.map_energy(
            *(s.maps(singles) for s in data.maps[("onset", *cell)]), criterion
        )
    assert np.isclose(score, scores.max())
    binary = pc.pick(pc.Procedure(space, criterion, "binary", cell), data)
    assert binary[1] >= score - 1e-12


def test_cc1_is_picked_whatever_the_relabelling():
    data = _data(10, shift=np.array([0.0, 0.9, 0.0]))
    procedure = pc.Procedure.first_component()
    assert not procedure.signed and procedure.key == "fixed__cc1"
    for flips in cc.swap_patterns(P)[::97]:
        weights, score = pc.pick(procedure, data, flips, "snr")
        np.testing.assert_array_equal(weights, np.eye(K)[0])
        assert np.isnan(score)
    with pytest.raises(ValueError):
        pc.Procedure(pc.FIXED, "snr", "single", ())
