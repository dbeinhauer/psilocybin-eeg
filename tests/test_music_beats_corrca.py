"""Tests for src.analysis.music_beats_corrca (stage 11)."""

import numpy as np
import pytest

from src.analysis import music_beats_assr_component as mb
from src.analysis import music_beats_corrca as mc
from src.analysis.corrca import (
    ShiftNull,
    corrca_covariances,
    fit_corrca_from_covariances,
    jackknife_statistics,
    shift_null_fits,
)
from src.analysis.wavelet_ica import zscore_by_time

PL, PS = "Placebo", "Psilocybin"
N_CH, N_F, N_T = 4, 3, 120


def _recordings(participants, seed=0):
    """``(condition, participant)`` → ``(C, F, T)`` power with a shared component."""
    rng = np.random.default_rng(seed)
    shared = {c: rng.gamma(2.0, size=(N_F, N_T)) for c in (PL, PS)}
    mixing = rng.normal(size=N_CH)
    return {
        (c, p): np.abs(
            mixing[:, None, None] * shared[c][None] + rng.normal(size=(N_CH, N_F, N_T))
        )
        for c in (PL, PS)
        for p in participants
    }


def _z(array):
    return zscore_by_time(np.asarray(array, dtype=np.float64)[None])[0]


def _stats(data, layout, **kwargs):
    return jackknife_statistics(
        mc.fit_chunks(data.__getitem__, layout, n_freqs=N_F, n_times=N_T, **kwargs),
        layout.groups,
    )


class TestFitLayout:
    available = {PL: ["01", "02", "03", "04"], PS: ["02", "03", "04", "05"]}

    def test_separate_is_every_paired_recording(self):
        layout = mc.fit_layout(mc.FITS["separate"], self.available)
        assert layout.subjects == tuple(
            ((c, p),) for c in (PL, PS) for p in ("02", "03", "04")
        )
        assert layout.conditions == [PL] * 3 + [PS] * 3
        assert layout.groups == ((0, 3), (1, 4), (2, 5))

    def test_tracks_is_one_subject_per_participant(self):
        layout = mc.fit_layout(mc.FITS["tracks"], self.available)
        assert layout.subjects[0] == ((PL, "02"), (PS, "02"))
        assert layout.n_segments == 2 and layout.conditions is None

    def test_condition_fits_paired_or_all(self):
        paired = mc.fit_layout(mc.FITS["placebo_fit"], self.available)
        every = mc.fit_layout(mc.FITS["placebo_fit_all"], {PL: self.available[PL]})
        assert paired.participants == ["02", "03", "04"]
        assert every.participants == ["01", "02", "03", "04"]

    def test_store_holds_the_join_a_one_condition_fit_reads(self):
        every = mc.fit_layout(mc.FITS["placebo_fit_all"], self.available)
        store = mc.store_layout(mc.FITS["placebo_fit_all"], every, self.available)
        assert store.subjects == tuple(
            [((PL, p),) for p in ("01", "02", "03", "04")]
            + [((PS, p),) for p in ("02", "03", "04")]
        )
        tracks = mc.fit_layout(mc.FITS["tracks"], self.available)
        assert mc.store_layout(mc.FITS["tracks"], tracks, self.available) is tracks

    def test_too_few_participants_refused(self):
        with pytest.raises(ValueError, match="at least three"):
            mc.fit_layout(mc.FITS["separate"], self.available, n_subjects=2)

    def test_only_the_label_blind_fit_holds_its_filters_under_relabelling(self):
        assert [n for n, s in mc.FITS.items() if s.relabelling_invariant] == [
            "separate"
        ]


class TestStreamedFit:
    participants = ["01", "02", "03", "04"]

    @pytest.mark.parametrize("freq_chunk", [1, 2, 5])
    def test_separate_matches_the_in_memory_input(self, freq_chunk):
        data = _recordings(self.participants)
        layout = mc.fit_layout(
            mc.FITS["separate"], {PL: self.participants, PS: self.participants}
        )
        stats = _stats(data, layout, freq_chunk=freq_chunk)
        x = np.stack([_z(data[s[0]]).reshape(N_CH, -1) for s in layout.subjects])
        expected = corrca_covariances(x)
        np.testing.assert_allclose(
            stats.covariances.subject, expected.subject, rtol=1e-4, atol=1e-2
        )
        np.testing.assert_allclose(
            stats.covariances.total, expected.total, rtol=1e-4, atol=1e-2
        )

    def test_tracks_lays_the_conditions_end_to_end(self):
        data = _recordings(self.participants, seed=1)
        layout = mc.fit_layout(
            mc.FITS["tracks"], {PL: self.participants, PS: self.participants}
        )
        stats = _stats(data, layout)
        x = np.stack(
            [
                np.concatenate([_z(data[r]).reshape(N_CH, -1) for r in s], axis=-1)
                for s in layout.subjects
            ]
        )
        expected = corrca_covariances(x)
        np.testing.assert_allclose(
            stats.covariances.total, expected.total, rtol=1e-4, atol=1e-2
        )

    def test_channel_subset_and_log_power(self):
        data = _recordings(self.participants, seed=2)
        layout = mc.fit_layout(
            mc.FITS["placebo_fit"], {PL: self.participants, PS: self.participants}
        )
        index = np.array([2, 0])
        stats = _stats(data, layout, channel_index=index, log_power=True)
        x = np.stack(
            [_z(np.log10(data[s[0]][index])).reshape(2, -1) for s in layout.subjects]
        )
        np.testing.assert_allclose(
            stats.covariances.subject,
            corrca_covariances(x).subject,
            rtol=1e-4,
            atol=1e-2,
        )


class TestRefitNull:
    participants = ["01", "02", "03", "04"]

    @pytest.mark.parametrize("fit", ["separate", "tracks", "placebo_fit"])
    def test_unshifted_refit_reproduces_the_fit(self, fit):
        data = _recordings(self.participants, seed=3)
        loaded = {PL: self.participants, PS: self.participants}
        layout = mc.fit_layout(mc.FITS[fit], loaded)
        model = fit_corrca_from_covariances(_stats(data, layout).covariances, n_pca=3)
        sources = {
            c: np.stack(
                [np.einsum("ck,cft->kft", model.filters, _z(data[(c, p)])) for p in ps]
            ).astype(np.float32)
            for c, ps in loaded.items()
        }
        fit_src = mc.fit_sources(sources, loaded, layout)
        assert fit_src.shape == (len(layout.subjects), 3, N_F, N_T * layout.n_segments)
        zeros = {c: np.zeros((1, len(ps)), dtype=int) for c, ps in loaded.items()}
        shifts = mc.fit_shifts(zeros, loaded, layout)
        null = shift_null_fits(fit_src, shifts, segments=mc.fit_segments(layout, N_T))
        np.testing.assert_allclose(null.isc[0], model.isc, rtol=1e-4, atol=1e-5)

    def test_fit_shifts_follow_the_recordings(self):
        loaded = {PL: ["01", "02", "03"], PS: ["01", "02", "03"]}
        shifts = {PL: np.array([[10, 11, 12]]), PS: np.array([[20, 21, 22]])}
        tracks = mc.fit_layout(mc.FITS["tracks"], loaded)
        np.testing.assert_array_equal(
            mc.fit_shifts(shifts, loaded, tracks)[0], [[10, 20], [11, 21], [12, 22]]
        )
        separate = mc.fit_layout(mc.FITS["separate"], loaded)
        np.testing.assert_array_equal(
            mc.fit_shifts(shifts, loaded, separate)[0], [10, 11, 12, 20, 21, 22]
        )

    def test_identity_surrogate_is_the_observed(self):
        rng = np.random.default_rng(4)
        sources = {
            c: rng.normal(size=(4, 2, 3, 600)).astype(np.float32) for c in (PL, PS)
        }
        times = np.arange(-5, 10)

        def make(s):
            return mb.MetricContext(
                s,
                {c: np.arange(50, 550, 25) for c in s},
                [PL, PS],
                pre=5,
                post=10,
                baseline_mask=times < -1,
                window_mask=times >= 0,
                bin_width=20,
                paired=True,
                isc_window=(100, 50),
            )

        observed, observed_time = make(
            {c: mc.rotate_sources(s, np.eye(2)[:, [1]]) for c, s in sources.items()}
        ).evaluate()
        null = ShiftNull(
            shifts=np.zeros((1, 8), dtype=int),
            isc=np.zeros((1, 2)),
            rotations=np.eye(2)[None],
        )
        zeros = {c: np.zeros((1, 4), dtype=int) for c in sources}
        metrics, isc_time = mc.refit_null_metrics(sources, null, zeros, [1], make)
        for metric, values in observed.items():
            np.testing.assert_allclose(metrics[metric][0], values, rtol=1e-5)
        for group, values in observed_time.items():
            np.testing.assert_allclose(isc_time[group][0], values, rtol=1e-5)
