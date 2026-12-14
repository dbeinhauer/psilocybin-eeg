"""Tests for src/preprocessing/music_labels.py: label parsing, offset estimate, margins."""

import numpy as np
import pandas as pd
import pytest

from src.definitions.fields import (
    ConditionVariants,
    MusicEventKinds,
    MusicTypeVariants,
)
from src.preprocessing import music_labels as ml

SFREQ = 1000.0


def _events(times: np.ndarray) -> pd.DataFrame:
    return pd.DataFrame(
        {
            ml.LABEL_TIME_COLUMN: times,
            ml.KIND_COLUMN: MusicEventKinds.BEAT.value,
            ml.TEXT_COLUMN: "Samples  Location",
            ml.ACCENT_COLUMN: False,
            ml.UNCERTAIN_COLUMN: False,
        }
    )


def _irregular_beats(seed: int = 0, n_beats: int = 70) -> np.ndarray:
    """Expressively timed beats (~0.8 s apart) with three 3 s pauses."""
    rng = np.random.default_rng(seed)
    gaps = rng.uniform(0.6, 1.0, size=n_beats)
    gaps[[15, 35, 55]] = 3.0
    return 2.0 + np.cumsum(gaps)


def _tag(
    beats_s: np.ndarray, offset_s: float, duration_s: float, rate_ppm: float = 0.0
) -> np.ndarray:
    """A TAG trace: an 80 Hz, 40 ms decaying burst per beat, over weak noise."""
    rng = np.random.default_rng(1)
    tag = rng.normal(0, 0.02, int(duration_s * SFREQ))
    t = np.arange(int(0.04 * SFREQ)) / SFREQ
    burst = np.exp(-t / 0.01) * np.sin(2 * np.pi * 80 * t)
    onsets = ml.label_to_cropped(beats_s, offset_s, rate_ppm)
    for onset in np.round(onsets * SFREQ).astype(int):
        if 0 <= onset < tag.size - burst.size:
            tag[onset : onset + burst.size] += burst
    return tag


class TestLabels:
    @pytest.mark.parametrize(
        ("text", "kind"),
        [
            ("Start", MusicEventKinds.START),
            ("Samples  *** +++ Location 17", MusicEventKinds.BEAT),
            ("Ticks    Location 33", MusicEventKinds.BEAT),
            ("Kick - hajtky start", MusicEventKinds.KICK),
            ("Basa", MusicEventKinds.BASS),
            ("E02 - Breakdown", MusicEventKinds.SECTION),
        ],
    )
    def test_classify_label(self, text, kind):
        assert ml.classify_label(text) == kind

    def test_classify_label_refuses_unknown(self):
        with pytest.raises(ValueError):
            ml.classify_label("Snare")

    def test_music_span_ends_one_beat_after_the_last(self):
        events = _events(np.array([1.0, 2.0, 3.0, 4.0]))
        assert ml.music_span(events, MusicTypeVariants.CLASSICAL) == (1.0, 5.0)


class TestOffsetEstimate:
    # The zero-phase band-pass spreads a burst's envelope a few ms ahead of its onset,
    # so the steepest rise, and the estimate, lands ~7 ms early. The bias is the same
    # in every recording; absolute placement is good to ~10 ms.
    def test_recovers_a_known_offset(self):
        beats = _irregular_beats()
        tag = _tag(beats, offset_s=3.217, duration_s=beats[-1] + 10)
        estimate = ml.estimate_offset(tag, SFREQ, beats, max_offset_s=10.0)
        assert estimate.offset_s == pytest.approx(3.217, abs=0.01)

    def test_recovers_a_clock_rate(self):
        # ~400 s: -25 ppm shortens the piece by 10 ms, which one offset cannot fit.
        beats = _irregular_beats(n_beats=500)
        tag = _tag(beats, offset_s=1.3, duration_s=beats[-1] + 5, rate_ppm=-25.0)
        estimate = ml.estimate_offset(tag, SFREQ, beats, max_offset_s=5.0)
        assert estimate.rate_ppm == pytest.approx(-25.0, abs=3.0)
        assert estimate.offset_s == pytest.approx(1.3, abs=0.01)

    def test_locate_music_places_the_span(self):
        beats = _irregular_beats()
        tag = _tag(beats, offset_s=-1.5, duration_s=beats[-1] + 5)
        location = ml.locate_music(
            tag, SFREQ, MusicTypeVariants.CLASSICAL, _events(beats), max_offset_s=10.0
        )
        start, end = ml.music_span(_events(beats), MusicTypeVariants.CLASSICAL)
        assert location.start_s == pytest.approx(start - 1.5, abs=0.01)
        assert location.post_s == pytest.approx(tag.size / SFREQ - end + 1.5, abs=0.01)


class TestMusicMargins:
    @staticmethod
    def _margins(**overrides) -> pd.DataFrame:
        table = pd.DataFrame(
            {
                "filename": ["a.edf", "b.edf"],
                "own_pre_s": [5.0, 3.0],
                "own_post_s": [4.0, 6.0],
                "music_start_s": [2.000, 2.001],
                "music_end_s": [100.0, 100.001],
                "crop_pre_s": [2.000, 2.001],
                "crop_post_s": [1.5, 1.499],
            }
        )
        for column, values in overrides.items():
            table[column] = values
        return table

    def test_accepts_a_good_crop(self):
        start, end = ml.check_music_margins(self._margins(), margin_s=1.0)
        assert start == pytest.approx(2.0005)
        assert end == pytest.approx(100.0005)

    def test_names_a_recording_without_the_margin(self):
        with pytest.raises(ValueError, match="b.edf"):
            ml.check_music_margins(self._margins(own_pre_s=[5.0, 0.4]), margin_s=1.0)

    def test_refuses_misaligned_recordings(self):
        with pytest.raises(ValueError, match="apart"):
            ml.check_music_margins(
                self._margins(music_start_s=[2.0, 2.05]), margin_s=1.0
            )

    def test_refuses_a_crop_short_of_the_margin(self):
        with pytest.raises(ValueError, match="less than"):
            ml.check_music_margins(self._margins(crop_post_s=[0.5, 0.5]), margin_s=1.0)


class TestMusicEventsFile:
    def test_round_trip_places_events_on_the_cropped_clock(self, tmp_path, monkeypatch):
        monkeypatch.setattr(ml, "concatenated_dir", lambda experiment: tmp_path)
        events = _events(np.array([0.5, 2.0, 10.0, 30.0]))
        events.loc[1, ml.KIND_COLUMN] = MusicEventKinds.SECTION.value
        path = ml.music_events_path(
            ConditionVariants.PLACEBO, MusicTypeVariants.CLASSICAL
        )
        written = ml.save_music_events(
            events, offset_s=-1.0, duration_s=20.0, path=path
        )
        # 0.5 s lands before the track (-0.5 s), 30 s after its end (29 s).
        np.testing.assert_allclose(written[ml.TIME_COLUMN], [1.0, 9.0])

        loaded = ml.load_music_events(
            ConditionVariants.PLACEBO,
            MusicTypeVariants.CLASSICAL,
            sfreq=250.0,
            kinds=[MusicEventKinds.BEAT],
        )
        np.testing.assert_allclose(loaded[ml.TIME_COLUMN], [9.0])
        assert loaded[ml.FRAME_COLUMN].tolist() == [2250]

    def test_rate_stretches_the_label_clock(self, tmp_path):
        written = ml.save_music_events(
            _events(np.array([100.0, 400.0])),
            offset_s=0.5,
            duration_s=500.0,
            path=tmp_path / "events.csv",
            rate_ppm=-20.0,
        )
        np.testing.assert_allclose(written[ml.TIME_COLUMN], [100.498, 400.492])

    def test_cut_axis_drops_events_past_it(self, tmp_path, monkeypatch):
        monkeypatch.setattr(ml, "concatenated_dir", lambda experiment: tmp_path)
        path = ml.music_events_path(
            ConditionVariants.PSILOCYBIN, MusicTypeVariants.PSYTRANCE
        )
        ml.save_music_events(_events(np.array([1.0, 3.0])), 0.0, 10.0, path)
        loaded = ml.load_music_events(
            ConditionVariants.PSILOCYBIN,
            MusicTypeVariants.PSYTRANCE,
            sfreq=250.0,
            n_frames=500,
        )
        assert loaded[ml.FRAME_COLUMN].tolist() == [250]

    def test_missing_file_names_the_script(self, tmp_path, monkeypatch):
        monkeypatch.setattr(ml, "concatenated_dir", lambda experiment: tmp_path)
        with pytest.raises(FileNotFoundError, match="run_time_alignment"):
            ml.load_music_events(ConditionVariants.PLACEBO, MusicTypeVariants.CLASSICAL)


class TestLabelFile:
    def test_reads_the_csv_and_opens_a_kick_section_on_a_kick(self, tmp_path):
        path = tmp_path / "events_PSYTRANCE.csv"
        path.write_text(
            'time_ms,label\n50,Start\n20268,Kick\n59719.97,"E01 - Kick, bassline"\n',
            encoding="utf-8",
        )
        events = ml.load_music_labels(MusicTypeVariants.PSYTRANCE, path)
        assert events[ml.KIND_COLUMN].tolist() == [
            MusicEventKinds.START.value,
            MusicEventKinds.KICK.value,
            MusicEventKinds.SECTION.value,
            MusicEventKinds.KICK.value,
        ]
        np.testing.assert_allclose(events[ml.LABEL_TIME_COLUMN].iloc[-1], 59.71997)

    def test_names_the_line_without_a_time(self, tmp_path):
        path = tmp_path / "events_CLASSIC.csv"
        path.write_text("time_ms,label\n50,Start\n,Samples  Location 2\n")
        with pytest.raises(ValueError, match="line 3"):
            ml.load_music_labels(MusicTypeVariants.CLASSICAL, path)
