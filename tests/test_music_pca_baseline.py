"""Tests for the stage-00 music PCA baseline (src/analysis/music_pca_baseline.py)."""

import numpy as np
import pytest

from src.analysis import music_pca_baseline as mp


def _covariance(rng: np.random.Generator, n_channels: int = 6) -> np.ndarray:
    x = rng.standard_normal((n_channels, 400)) * np.arange(1, n_channels + 1)[:, None]
    return x @ x.T / x.shape[1]


class TestBaselineFilters:
    def test_pc1_is_the_leading_eigenvector(self) -> None:
        cov = _covariance(np.random.default_rng(0))
        filters, explained = mp.baseline_filters(cov, 3)
        evals, evecs = np.linalg.eigh(cov)
        lead = evecs[:, -1]
        assert abs(abs(filters[0] @ lead) - 1.0) < 1e-10
        assert explained[0] == pytest.approx(evals[-1] / evals.sum())
        assert np.all(np.diff(explained) <= 1e-12)

    def test_pc1_sign_is_positive_on_the_anchor(self) -> None:
        cov = _covariance(np.random.default_rng(1))
        for mask in (None, np.array([True, False, True, False, False, False])):
            filters, _ = mp.baseline_filters(cov, 2, mask)
            anchored = filters[0] if mask is None else filters[0][mask]
            assert anchored.mean() > 0

    def test_mean_filter_reads_the_channel_mean_of_the_reduced_data(self) -> None:
        rng = np.random.default_rng(2)
        cov = _covariance(rng)
        filters, _ = mp.baseline_filters(cov, 3)
        _evals, evecs = np.linalg.eigh(cov)
        kept = evecs[:, ::-1][:, :3]
        x = rng.standard_normal((6, 50))
        reduced = kept @ kept.T @ x
        np.testing.assert_allclose(filters[1] @ x, reduced.mean(axis=0), atol=1e-12)

    def test_full_rank_mean_filter_is_the_plain_channel_mean(self) -> None:
        cov = _covariance(np.random.default_rng(3))
        filters, _ = mp.baseline_filters(cov, 6)
        np.testing.assert_allclose(filters[1], np.full(6, 1 / 6), atol=1e-12)

    def test_rejects_bad_inputs(self) -> None:
        cov = _covariance(np.random.default_rng(4))
        with pytest.raises(ValueError):
            mp.baseline_filters(cov, 0)
        with pytest.raises(ValueError):
            mp.baseline_filters(cov, 7)
        with pytest.raises(ValueError):
            mp.baseline_filters(cov, 2, np.zeros(6, dtype=bool))


class TestStoredBaseline:
    def _save(self, tmp_path, rng):
        freqs = np.linspace(1, 50, 4)
        times = np.linspace(-0.2, 0.2, 5)
        maps = {
            "Placebo": rng.standard_normal((3, 2, 4, 5)),
            "Psilocybin": rng.standard_normal((2, 2, 4, 5)),
        }
        participants = {"Placebo": ["a", "b", "c"], "Psilocybin": ["a", "c"]}
        path = mp.baseline_path(tmp_path, "CLASSIC", "view", "beat", "epoch", 3)
        mp.save_baseline(
            path,
            maps,
            participants,
            freqs=freqs,
            epoch_times=times,
            filters=np.zeros((2, 6)),
            explained=np.ones(6) / 6,
            names=mp.baseline_names(3),
            n_trials={"Placebo": 10, "Psilocybin": 9},
            channel_names=list("uvwxyz"),
        )
        return path, maps, freqs, times

    def test_rows_follow_the_requested_recordings(self, tmp_path) -> None:
        path, maps, freqs, times = self._save(tmp_path, np.random.default_rng(5))
        rows, names = mp.baseline_columns(
            path, ["c", "a", "c"], ["Placebo", "Psilocybin", "Psilocybin"], freqs, times
        )
        assert names == mp.baseline_names(3)
        expected = np.stack(
            [maps["Placebo"][2], maps["Psilocybin"][0], maps["Psilocybin"][1]]
        )
        np.testing.assert_allclose(rows, expected.astype(np.float32))

    def test_no_match_draws_without_it(self, tmp_path) -> None:
        path, _maps, freqs, times = self._save(tmp_path, np.random.default_rng(6))
        assert mp.baseline_columns(path, ["b"], ["Psilocybin"], freqs, times) is None
        assert mp.baseline_columns(path, ["a"], ["Placebo"], freqs, times[:4]) is None
        assert mp.baseline_columns(path, ["a"], ["Placebo"], freqs + 1, times) is None
        assert (
            mp.baseline_columns(tmp_path / "none.npz", ["a"], ["Placebo"], freqs, times)
            is None
        )
