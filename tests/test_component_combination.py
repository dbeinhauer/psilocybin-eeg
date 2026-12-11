"""
Tests for the TF-energy criterion and the 40 Hz test of the picked mix in
src/analysis/component_combination.py.

The TF maps are synthetic noise, optionally with one rectangle of Placebo − Psilocybin
difference planted in one mix; the 40 Hz values are a positive response plus noise,
optionally with a Placebo > Psilocybin shift in one mix.
"""

import numpy as np
import pytest

from src.analysis import component_combination as cc

P, M, F, W = 12, 6, 14, 24


def _maps(seed: int, mix: int | None = None, shift: float = 1.3):
    rng = np.random.default_rng(seed)
    placebo = rng.normal(size=(P, M, F, W))
    psilocybin = rng.normal(size=(P, M, F, W))
    if mix is not None:
        placebo[:, mix, 3:10, 6:18] += shift
    return placebo, psilocybin


def _values(seed: int, mix: int | None = None, shift: float = 1.0):
    rng = np.random.default_rng(seed)
    placebo = 1.0 + rng.normal(size=(P, M))
    psilocybin = 1.0 + rng.normal(size=(P, M))
    if mix is not None:
        placebo[:, mix] += shift
    return placebo, psilocybin


def test_mix_sources_equals_projecting_the_mixed_filter():
    rng = np.random.default_rng(0)
    filters = rng.normal(size=(3, 9))
    data = rng.normal(size=(9, 5, 40))
    signs = cc.enumerate_sign_vectors(3)
    components = np.einsum("kc,cft->kft", filters, data)
    mixed = cc.subset_mean_filters(filters, signs)
    expected = np.einsum("mc,cft->mft", mixed, data)
    np.testing.assert_allclose(cc.mix_sources(components, signs), expected)


def test_moderated_t_matches_its_formula():
    rng = np.random.default_rng(1)
    d = rng.normal(0.2, 1.0, size=(P, 2, F, W))
    var = d.var(axis=0, ddof=1)
    s0 = np.median(var.reshape(2, -1), axis=1)[:, None, None]
    expected = d.mean(axis=0) / np.sqrt((var + s0) / P)
    np.testing.assert_allclose(cc.moderated_t(d), expected)


def test_a_low_variance_pixel_does_not_dominate():
    placebo, psilocybin = _maps(2, mix=1, shift=0.8)
    rng = np.random.default_rng(3)
    # Mix 0: one pixel with a tiny, near-constant difference, whose plain t is huge.
    placebo[:, 0, 0, 0] = 0.01 + 1e-4 * rng.normal(size=P)
    psilocybin[:, 0, 0, 0] = 0.0
    d = placebo - psilocybin
    plain_t = d.mean(axis=0) / (d.std(axis=0, ddof=1) / np.sqrt(P))
    assert np.argmax((plain_t**2).mean(axis=(1, 2))) == 0
    result = cc.tf_energy_scores(placebo, psilocybin, selection_null=False)
    assert result.best() == 1


def test_planted_effect_wins_and_its_40hz_difference_has_a_small_p():
    placebo, psilocybin = _maps(4, mix=4)
    result = cc.tf_energy_scores(placebo, psilocybin, n_top=3)
    assert result.best() == 4
    assert result.null_top.shape == (2**P, 3)
    np.testing.assert_array_equal(result.null_top[0], result.order[:3])
    assert not result.null_flips[0].any()
    test = cc.selected_mix_test(result.null_top, result.null_flips, *_values(5, mix=4))
    assert test.p[0] < 0.05
    assert test.t[4] > 0


def test_noise_gives_no_small_p():
    result = cc.tf_energy_scores(*_maps(6))
    test = cc.selected_mix_test(result.null_top, result.null_flips, *_values(7))
    assert test.p[0] > 0.05


def test_a_constant_pick_reproduces_the_plain_sign_flip_p():
    placebo, psilocybin = _values(8, mix=2, shift=0.6)
    flips = cc.swap_patterns(P)
    top = np.full((flips.shape[0], 1), 2)
    test = cc.selected_mix_test(top, flips, placebo, psilocybin)
    sign = test.orientation[2]
    _, expected = cc.sign_flip_null(
        sign * placebo[:, [2]], sign * psilocybin[:, [2]], 0.0
    )
    assert test.p[0] == pytest.approx(expected)


def test_negating_the_mix_changes_nothing():
    placebo, psilocybin = _values(9, mix=3, shift=0.7)
    flips = cc.swap_patterns(P)
    top = np.full((flips.shape[0], 1), 3)
    test = cc.selected_mix_test(top, flips, placebo, psilocybin)
    negated_placebo, negated_psilocybin = placebo.copy(), psilocybin.copy()
    negated_placebo[:, 3] *= -1
    negated_psilocybin[:, 3] *= -1
    negated = cc.selected_mix_test(top, flips, negated_placebo, negated_psilocybin)
    assert negated.orientation[3] == -test.orientation[3]
    assert negated.p[0] == pytest.approx(test.p[0])
    assert negated.t[3] == pytest.approx(test.t[3])
    assert test.pooled[3] > 0 and negated.pooled[3] > 0


def test_psilocybin_greater_gives_a_large_p():
    placebo, psilocybin = _values(10)
    psilocybin[:, 1] += 1.0
    flips = cc.swap_patterns(P)
    top = np.full((flips.shape[0], 1), 1)
    test = cc.selected_mix_test(top, flips, placebo, psilocybin)
    assert test.p[0] > 0.95


def test_leave_one_out_picks_the_planted_mix():
    placebo, psilocybin = _maps(11, mix=1, shift=1.6)
    choices = cc.tf_energy_leave_one_out(placebo, psilocybin)
    assert (choices == 1).all()
    held_out = cc.held_out_contrast(choices, *_values(12, mix=1))
    assert np.median(held_out) > 0


def test_bad_input_is_refused():
    placebo, psilocybin = _maps(13)
    with pytest.raises(ValueError):
        cc.tf_energy_scores(placebo, psilocybin[:, :-1])
    with pytest.raises(ValueError):
        cc.tf_energy_scores(placebo, psilocybin, n_top=0)
    values = _values(14)
    flips = cc.swap_patterns(P, 8, np.random.default_rng(0))
    with pytest.raises(ValueError):
        cc.selected_mix_test(np.zeros((8, 1), int), flips[::-1], *values)
    with pytest.raises(ValueError):
        cc.selected_mix_test(np.full((8, 1), M), flips, *values)


# ---------------------------------------------------------------------------
# Continuous weights
# ---------------------------------------------------------------------------

K, N, S = 3, 30, 40
_BASE = np.arange(S) < 12
_WINDOW = np.arange(S) >= 20


def _trial_stats(seed: int, shift: np.ndarray | None = None) -> cc.TrialStatistics:
    """P recordings of K noisy component trials, *shift* added in the window."""
    rng = np.random.default_rng(seed)
    contrasts, covariances = [], []
    for _ in range(P):
        trials = rng.normal(size=(K, N, S)) + rng.normal(size=(K, N, 1))
        if shift is not None:
            trials[..., _WINDOW] += shift[:, None, None]
        by_window, cov = cc.trial_statistics(trials, _BASE, {"w": _WINDOW})
        contrasts.append(by_window["w"])
        covariances.append(cov)
    return cc.TrialStatistics(np.stack(contrasts), np.stack(covariances))


def test_trial_statistics_reproduce_the_baseline_normalised_value():
    from src.analysis import assr_trials as at

    rng = np.random.default_rng(3)
    trials = rng.normal(size=(K, N, S)) + 2.0
    weights = rng.normal(size=(4, K))
    z = at.baseline_normalise(np.einsum("mk,kns->mns", weights, trials), _BASE)[0]
    expected = np.median(z[..., _WINDOW].mean(axis=-1), axis=-1)
    contrasts, cov = cc.trial_statistics(trials, _BASE, {"w": _WINDOW})
    stats = cc.TrialStatistics(contrasts["w"][None], cov[None])
    np.testing.assert_allclose(stats.values(weights)[0], expected, rtol=1e-10)
    # Scale-free and odd in the weights.
    np.testing.assert_allclose(stats.values(3.0 * weights), stats.values(weights))
    np.testing.assert_allclose(stats.values(-weights), -stats.values(weights))


@pytest.mark.parametrize("objective", list(cc.CONTINUOUS_OBJECTIVES))
def test_continuous_optimum_is_no_worse_than_any_start(objective):
    placebo, psilocybin = _trial_stats(5), _trial_stats(6)
    signs = cc.with_negations(cc.enumerate_sign_vectors(K))[0]
    fit = cc.optimise_weights(
        placebo, psilocybin, objective, starts=signs, rng=np.random.default_rng(0)
    )
    pl, ps = placebo.values(signs), psilocybin.values(signs)
    best_start = cc.objective_values(pl, ps, objective).mean(axis=0).max()
    assert fit.score >= best_start - 1e-12
    assert np.isclose(np.abs(fit.weights).max(), 1.0)
    expected = fit.separation if objective == "separation" else fit.snr_placebo
    assert np.isclose(fit.score, expected)


def test_a_planted_direction_is_recovered():
    direction = np.array([1.0, -0.5, 0.0])
    placebo = _trial_stats(7, shift=0.8 * direction)
    psilocybin = _trial_stats(8)
    signs = cc.with_negations(cc.enumerate_sign_vectors(K))[0]
    fit = cc.optimise_weights(
        placebo, psilocybin, "separation", starts=signs, rng=np.random.default_rng(1)
    )
    cosine = fit.weights @ direction / np.linalg.norm(fit.weights)
    assert cosine / np.linalg.norm(direction) > 0.9
