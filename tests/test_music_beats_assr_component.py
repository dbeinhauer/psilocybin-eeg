"""Tests for src.analysis.music_beats_assr_component (stage 10)."""

import numpy as np
import pandas as pd
import pytest

from src.analysis import music_beats_assr_component as mb
from src.io.wavelet_store import find_wavelet_set, write_wavelet_subject

FREQS = np.array([10.0, 20.0, 40.0])
CHANNELS = ["E1", "E2", "E3", "E4"]
SFREQ = 100.0


def _write_set(directory, data_by_participant, channels=CHANNELS):
    for participant, data in data_by_participant.items():
        write_wavelet_subject(
            directory,
            participant,
            data,
            label="Placebo_TEST",
            representation="power",
            freqs=FREQS,
            n_cycles=5.0,
            sfreq=SFREQ,
            channel_names=channels,
        )
    return find_wavelet_set(directory, "power", FREQS)


def _zscore(x):
    return (x - x.mean(-1, keepdims=True)) / x.std(-1, keepdims=True)


class TestEventFrames:
    def test_sorted_unique_and_uncertain_dropped(self):
        events = pd.DataFrame(
            {"frame": [30, 10, 10, 20], "uncertain": [False, False, False, True]}
        )
        np.testing.assert_array_equal(mb.event_frames(events), [10, 30])
        np.testing.assert_array_equal(
            mb.event_frames(events, drop_uncertain=False), [10, 20, 30]
        )

    def test_min_gap_keeps_the_first_of_a_close_pair(self):
        events = pd.DataFrame({"frame": [0, 5, 20, 24, 50]})
        frames = mb.event_frames(events, min_gap_s=0.1, sfreq=SFREQ)
        np.testing.assert_array_equal(frames, [0, 20, 50])

    def test_needs_a_frame_column(self):
        with pytest.raises(ValueError, match="frame"):
            mb.event_frames(pd.DataFrame({"time_s": [1.0]}))


class TestEpochs:
    def test_epoch_samples(self):
        assert mb.epoch_samples(0.2, 0.4, 250.0) == (50, 100)
        with pytest.raises(ValueError):
            mb.epoch_samples(0.0, 0.4, 250.0)

    def test_usable_onsets_drop_overhanging_windows(self):
        onsets = np.array([2, 10, 20, 30, 40, 50, 58])
        kept = mb.usable_onsets(onsets, n_times=60, pre=5, post=5)
        np.testing.assert_array_equal(kept, [10, 20, 30, 40, 50])
        with pytest.raises(ValueError, match="at least"):
            mb.usable_onsets(onsets[:3], n_times=60, pre=5, post=5)


class TestProjection:
    def test_projection_and_covariance_match_a_direct_computation(self, tmp_path):
        rng = np.random.default_rng(0)
        data = {p: rng.gamma(2.0, size=(4, 3, 200)) for p in ("001", "002")}
        wavelet_set = _write_set(tmp_path / "set", data)
        filters = rng.normal(size=(2, 4))
        # freq_chunk=2 splits the three bins unevenly: the result must not care.
        out = mb.project_components(
            wavelet_set, ["001", "002"], filters, CHANNELS, freq_chunk=2
        )
        assert out.sources.shape == (2, 2, 3, 200)
        cov = np.zeros((3, 4, 4))
        for row, p in enumerate(("001", "002")):
            z = _zscore(data[p].astype(np.float32).astype(float))
            expected = np.einsum("kc,cft->kft", filters, z)
            np.testing.assert_allclose(out.sources[row], expected, atol=1e-4)
            cov += np.einsum("cft,dft->fcd", z, z)
        np.testing.assert_allclose(out.covariances, cov, rtol=1e-4)
        assert out.n_samples == 400

    def test_reads_a_store_channel_subset_in_store_order(self, tmp_path):
        rng = np.random.default_rng(1)
        data = {p: rng.gamma(2.0, size=(4, 3, 100)) for p in ("001", "002")}
        wavelet_set = _write_set(tmp_path / "set", data)
        store_channels = ["E3", "E1"]
        filters = np.array([[1.0, 0.0]])  # E3 only
        out = mb.project_components(
            wavelet_set, ["001", "002"], filters, store_channels
        )
        expected = _zscore(data["001"][2].astype(np.float32).astype(float))
        np.testing.assert_allclose(out.sources[0, 0], expected, atol=1e-4)

    def test_n_times_trims_before_the_zscore(self, tmp_path):
        rng = np.random.default_rng(2)
        data = {p: rng.gamma(2.0, size=(4, 3, 100)) for p in ("001", "002")}
        wavelet_set = _write_set(tmp_path / "set", data)
        out = mb.project_components(
            wavelet_set, ["001", "002"], np.eye(4)[:1], CHANNELS, n_times=40
        )
        assert out.sources.shape[-1] == 40
        np.testing.assert_allclose(out.sources[..., :].mean(-1), 0.0, atol=1e-5)

    def test_rejects_mismatched_filters(self, tmp_path):
        rng = np.random.default_rng(3)
        wavelet_set = _write_set(
            tmp_path / "set", {"001": rng.gamma(2.0, size=(4, 3, 50))}
        )
        with pytest.raises(ValueError, match="filters"):
            mb.project_components(wavelet_set, ["001"], np.ones((1, 3)), CHANNELS)


class TestPatterns:
    def test_recovers_the_mixing_vector_of_a_single_source(self):
        rng = np.random.default_rng(4)
        mixing = np.array([1.0, -2.0, 0.5, 0.0])
        source = rng.normal(size=5000)
        x = np.outer(mixing, source) + 0.05 * rng.normal(size=(4, 5000))
        cov = (x @ x.T)[None]  # one bin, summed
        w = np.linalg.pinv(mixing[None])  # (C, 1): the source's least-squares filter
        pattern = mb.music_patterns(cov, 5000, w.T)
        np.testing.assert_allclose(pattern[0], mixing, atol=0.05)

    def test_bins_are_pooled_by_index(self):
        cov = np.stack([np.eye(2), 3 * np.eye(2)])
        filters = np.array([[1.0, 0.0]])
        # A pattern is scaled to unit component variance, so only the shape shows.
        np.testing.assert_allclose(mb.music_patterns(cov, 1, filters, [1]), [[1, 0]])

    def test_pattern_correlation(self):
        a = np.array([[1.0, 2.0, 3.0], [1.0, 0.0, -1.0]])
        r = mb.pattern_correlation(a, np.array([[2.0, 4.0, 6.0], [-1.0, 0.0, 1.0]]))
        np.testing.assert_allclose(r, [1.0, -1.0])


class TestOnsetMaps:
    def test_a_post_event_rise_reads_positive(self):
        rng = np.random.default_rng(5)
        n_t, pre, post = 2000, 10, 20
        onsets = np.arange(50, 1900, 60)
        sources = rng.normal(size=(2, 1, 3, n_t))
        for onset in onsets:
            sources[:, :, 2, onset + 5 : onset + 15] += 3.0  # the 40 Hz row only
        mask = np.arange(-pre, post) < 0
        maps = mb.onset_tf_maps(sources, onsets, pre, post, mask)
        assert maps.shape == (2, 1, 3, pre + post)
        assert maps[:, 0, 2, pre + 5 : pre + 15].mean() > 2.0
        assert abs(maps[:, 0, :2, pre:].mean()) < 0.3

    def test_shape_checks(self):
        with pytest.raises(ValueError, match="P, K, F, T"):
            mb.onset_tf_maps(np.zeros((2, 3, 40)), np.array([10]), 5, 5, np.ones(10))
        with pytest.raises(ValueError, match="baseline_mask"):
            mb.onset_tf_maps(np.zeros((1, 1, 1, 40)), np.array([10]), 5, 5, np.ones(4))

    def test_window_values(self):
        maps = np.zeros((2, 1, 3, 6))
        maps[..., 3:5] = 1.0  # t = 0.0, 0.1
        times = np.arange(-3, 3) / 10.0
        table = mb.window_values(maps, ["a", "b"], "Placebo", FREQS, times, (0.0, 0.2))
        assert len(table) == 2 * 1 * 3
        assert set(table.columns) >= {"participant", "frequency", "value", "component"}
        np.testing.assert_allclose(table["value"], 1.0)
        with pytest.raises(ValueError, match="no epoch sample"):
            mb.window_values(maps, ["a", "b"], "Placebo", FREQS, times, (1.0, 2.0))


class TestFrequencyIsc:
    def test_shared_signal_at_one_frequency_only(self):
        rng = np.random.default_rng(6)
        shared = rng.normal(size=3000)
        sources = rng.normal(size=(5, 1, 3, 3000))
        sources[:, 0, 2] = shared + 0.1 * rng.normal(size=(5, 3000))
        group, subjects = mb.frequency_isc(
            {"Placebo": sources}, {"Placebo": list("abcde")}, FREQS
        )
        isc = group.set_index("frequency")["isc"]
        assert isc[40.0] > 0.9
        assert abs(isc[10.0]) < 0.1 and abs(isc[20.0]) < 0.1
        loo = subjects[subjects["frequency"] == 40.0]["loo_isc"]
        assert len(loo) == 5 and (loo > 0.9).all()

    def test_rejects_mismatched_labels(self):
        with pytest.raises(ValueError, match="participant"):
            mb.frequency_isc({"P": np.zeros((3, 1, 3, 10))}, {"P": ["a", "b"]}, FREQS)


class TestCohort:
    def test_paired_keeps_the_intersection(self):
        lists = {"Placebo": ["3", "1", "2"], "Psilocybin": ["2", "3", "4"]}
        assert mb.cohort(lists, paired=True) == {
            "Placebo": ["2", "3"],
            "Psilocybin": ["2", "3"],
        }
        unpaired = mb.cohort(lists, paired=False, n_subjects=2)
        assert unpaired == {"Placebo": ["1", "2"], "Psilocybin": ["2", "3"]}

    def test_too_few(self):
        with pytest.raises(ValueError, match="at least two"):
            mb.cohort({"A": ["1", "2"], "B": ["2", "3"]}, paired=True)

    def test_stack_conditions_unpaired(self):
        stacked, rows_p, rows_c = mb.stack_conditions(
            {"A": np.zeros((2, 1)), "B": np.ones((1, 1))},
            {"A": ["1", "2"], "B": ["3"]},
            ["A", "B"],
        )
        assert stacked.shape == (3, 1)
        assert rows_p == ["1", "2", "3"] and rows_c == ["A", "A", "B"]


class TestCircularOnsetMaps:
    def test_no_shift_matches_onset_tf_maps(self):
        rng = np.random.default_rng(7)
        sources = rng.normal(size=(2, 1, 3, 400))
        onsets = np.arange(20, 380, 40)
        mask = np.arange(-10, 15) < -3
        np.testing.assert_allclose(
            mb.circular_onset_maps(sources, onsets, 10, 15, mask),
            mb.onset_tf_maps(sources, onsets, 10, 15, mask),
            atol=1e-5,
        )

    def test_a_shift_is_the_rolled_recording(self):
        rng = np.random.default_rng(8)
        sources = rng.normal(size=(2, 1, 2, 300))
        onsets = np.arange(20, 280, 30)
        mask = np.arange(-8, 12) < 0
        shifts = np.array([37, 251])
        rolled = np.stack([np.roll(s, k, axis=-1) for s, k in zip(sources, shifts)])
        np.testing.assert_allclose(
            mb.circular_onset_maps(sources, onsets, 8, 12, mask, shifts),
            mb.circular_onset_maps(rolled, onsets, 8, 12, mask),
            atol=1e-5,
        )


class TestShiftedIsc:
    def test_matches_projected_isc_rolled_or_not(self):
        from src.analysis.corrca import projected_isc

        rng = np.random.default_rng(9)
        shared = rng.normal(size=(2, 3, 500))
        y = shared + rng.normal(size=(4, 2, 3, 500)) + rng.normal(size=(4, 2, 3, 1))
        isc = mb.ShiftedIsc(list(y))
        np.testing.assert_allclose(isc(), projected_isc(y), atol=1e-10)
        shifts = [0, 13, 250, 499]
        rolled = np.stack([np.roll(r, s, axis=-1) for r, s in zip(y, shifts)])
        np.testing.assert_allclose(isc(shifts), projected_isc(rolled), atol=1e-10)
        assert isc()[0] > 0.3 and abs(isc(shifts)[0]) < 0.1


class TestWindowedIsc:
    def test_every_window_is_the_corrca_isc_of_its_slice(self):
        from src.analysis.corrca import projected_isc

        rng = np.random.default_rng(10)
        shared = rng.normal(size=(2, 3, 300))
        sources = shared + 2 * rng.normal(size=(4, 2, 3, 300)) + 5.0  # offset cancels
        ours, starts = mb.windowed_isc(sources, width=50, step=25)
        np.testing.assert_array_equal(starts, np.arange(0, 251, 25))
        expected = np.stack(
            [projected_isc(sources[..., s : s + 50]) for s in starts], axis=-1
        )
        np.testing.assert_allclose(ours, expected, atol=1e-10)

    def test_shifts_are_rolls(self):
        from src.analysis.corrca import projected_isc

        rng = np.random.default_rng(11)
        sources = rng.normal(size=(3, 1, 2, 200)) + rng.normal(size=(1, 2, 200))
        shifts = np.array([0, 17, 120])
        ours, starts = mb.windowed_isc(sources, 40, 40, shifts)
        rolled = np.stack([np.roll(x, k, axis=-1) for x, k in zip(sources, shifts)])
        expected = np.stack(
            [projected_isc(rolled[..., s : s + 40]) for s in starts], axis=-1
        )
        np.testing.assert_allclose(ours, expected, atol=1e-10)


class TestMetricContext:
    def _context(self, sources, onsets, paired=True):
        pre, post = 5, 10
        times = np.arange(-pre, post)
        return mb.MetricContext(
            sources,
            {c: onsets for c in sources},
            list(sources),
            pre=pre,
            post=post,
            baseline_mask=times < -1,
            window_mask=times >= 0,
            bin_width=20,
            paired=paired,
            isc_window=(100, 50),
        )

    def test_locked_response_beats_its_shift_null(self):
        rng = np.random.default_rng(12)
        n_t, onsets = 3000, np.arange(50, 2950, 47)
        sources = {}
        for c, gain in (("Placebo", 3.0), ("Psilocybin", 1.0)):
            x = rng.normal(size=(6, 1, 2, n_t))
            for o in onsets:
                x[:, :, :, o + 2 : o + 8] += gain
            sources[c] = x
        ctx = self._context(sources, onsets)
        observed = ctx()
        assert {
            "onset_snr__Placebo",
            "onset_snr__joined",
            "onset_contrast",
            "whole_contrast",
            "isc__joined",
        } <= set(observed)
        shifts = mb.draw_shifts(
            20, {c: 6 for c in sources}, n_t, 100, np.random.default_rng(0)
        )
        null = [ctx({c: s[i] for c, s in shifts.items()}) for i in range(20)]
        for metric in ("onset_snr__Placebo", "onset_contrast", "isc__Placebo"):
            assert observed[metric][0] > max(n[metric][0] for n in null), metric

    def test_unpaired_has_no_contrast(self):
        rng = np.random.default_rng(13)
        sources = {
            "Placebo": rng.normal(size=(3, 1, 2, 400)),
            "Psilocybin": rng.normal(size=(2, 1, 2, 420)),
        }
        observed = self._context(sources, np.arange(20, 380, 30), paired=False)()
        assert "onset_contrast" not in observed and "whole_contrast" not in observed
        assert observed["isc__joined"].shape == (1,)
        _metrics, isc_time = self._context(
            sources, np.arange(20, 380, 30), paired=False
        ).evaluate()
        assert set(isc_time) == {"Placebo", "Psilocybin", "joined"}
        from src.analysis.corrca import projected_isc

        pooled = np.concatenate(
            [sources["Placebo"], sources["Psilocybin"][..., :400]]
        )  # both cut to the shorter timeline
        np.testing.assert_allclose(
            observed["isc__joined"], projected_isc(pooled), atol=1e-10
        )
        np.testing.assert_allclose(
            isc_time["joined"][:, 1], projected_isc(pooled[..., 50:150]), atol=1e-10
        )

    def test_draw_shifts_bounds(self):
        shifts = mb.draw_shifts(50, {"A": 3, "B": 2}, 100, 10, np.random.default_rng(1))
        assert shifts["A"].shape == (50, 3) and shifts["B"].shape == (50, 2)
        assert all((s >= 10).all() and (s <= 90).all() for s in shifts.values())
        with pytest.raises(ValueError):
            mb.draw_shifts(5, {"A": 2}, 10, 6, np.random.default_rng(1))


class TestSwapNull:
    def test_swap_isc_equals_isc_of_the_relabelled_groups(self):
        from src.analysis.corrca import projected_isc

        rng = np.random.default_rng(3)
        first, second = rng.normal(size=(2, 5, 2, 3, 40)) + 0.3
        flips, _ = mb.swap_flips(5)
        isc1, isc2 = mb.SwapIsc(first, second)(flips)
        for m in (0, 6, 19, 31):
            f = flips[m][:, None, None, None]
            a, b = np.where(f, second, first), np.where(f, first, second)
            np.testing.assert_allclose(isc1[m], projected_isc(a), atol=1e-10)
            np.testing.assert_allclose(isc2[m], projected_isc(b), atol=1e-10)

    def test_map_null_equals_map_energy_of_the_relabelled_maps(self):
        from src.analysis import pick_comparison as pc

        rng = np.random.default_rng(4)
        first, second = rng.normal(size=(2, 6, 2, 4, 7))
        first += 0.5
        flips, exact = mb.swap_flips(6)
        assert exact and flips.shape == (64, 6) and not flips[0].any()
        null = mb.swap_map_null(first, second, flips)
        for m in (0, 9, 63):
            f = flips[m][:, None, None, None]
            a, b = np.where(f, second, first), np.where(f, first, second)
            np.testing.assert_allclose(
                null["contrast"][m], pc.map_energy(a, b, "separation")
            )
            np.testing.assert_allclose(
                null["snr_difference"][m],
                pc.map_energy(a, a, "snr") - pc.map_energy(b, b, "snr"),
            )

    def test_context_swap_null_row_zero_is_the_observed(self):
        rng = np.random.default_rng(5)
        sources = {c: rng.normal(size=(4, 1, 3, 600)) for c in ("A", "B")}
        context = TestMetricContext()._context(sources, np.arange(50, 550, 25))
        observed = context()
        null = context.swap_null(mb.swap_flips(4)[0])
        for metric in ("onset_contrast", "whole_contrast"):
            np.testing.assert_allclose(null[metric][0], observed[metric])
        np.testing.assert_allclose(
            null["isc_difference"][0], observed["isc__A"] - observed["isc__B"]
        )
        table = mb.swap_null_table(null, exact=True)
        assert (table["p"] >= 1 / 16).all() and (table["p"] <= 1).all()

    def test_swap_flips_enumerates_when_cheaper_than_the_sample(self):
        flips, exact = mb.swap_flips(13, 10_000)
        assert exact and flips.shape == (2**13, 13)
        flips, exact = mb.swap_flips(14, 10_000, np.random.default_rng(0))
        assert not exact and flips.shape == (10_000, 14) and not flips[0].any()
        assert mb.swap_flips(14, None)[1]

    def test_unpaired_context_refuses(self):
        rng = np.random.default_rng(6)
        sources = {c: rng.normal(size=(4, 1, 3, 600)) for c in ("A", "B")}
        context = TestMetricContext()._context(
            sources, np.arange(50, 550, 25), paired=False
        )
        with pytest.raises(ValueError, match="paired"):
            context.swap_null(mb.swap_flips(4)[0])
