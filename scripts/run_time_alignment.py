"""
This script serves as a standalone utility to align time signals across participants
based on the TAG signal. It stores the cropped results of the alignment for future
analysis.

The alignment is fitted **once**, over every recording of both conditions, so Placebo
and Psilocybin come out on one time base. Condition selection and any custom
participant subsetting then happen at analysis time as pure filtering, and never change
the time axis — so results stay comparable across analyses and no wavelet ever needs
recomputing for a different selection.

Only :data:`~src.definitions.fields.ALIGNMENT_EXCLUSIONS` are excluded here: a wrong TAG
channel (``bad_music``) would corrupt the cross-correlation for the whole group, and a
recording without the pre-/post-music margin (``incomplete_music``) would remove it from
everyone. Everything else is kept, because a recording dropped at this stage can never
be selected later.

Before anything is written, the music is located in every recording's TAG
(:func:`~src.preprocessing.music_labels.music_margins`). The crop is refused if the
recordings disagree on where the music is, or if it would keep less than
``--music_margin_sec`` before or after the music. A TAG recorded with inverted
polarity is aligned on its mirrored waveform and named in the output
(:attr:`~src.preprocessing.time_alignment.TimeAligner.inverted`).

After the crop, the hand-labelled music events (beats, kicks, sections) are written on
the shared clock as ``<Condition>_<MusicType>.music_events.csv`` next to the
concatenated arrays (:func:`~src.preprocessing.music_labels.load_music_events` reads
them), the music counterpart of ASSR's ``.stimulus_onsets.npy``. Both conditions get
the same table. The events are mapped with an offset and a clock rate (the playback and
EEG clocks differ by ~22 ppm), so they stay on the TAG to ~1 ms across the whole piece.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.preprocessing.pipeline import DatasetHandler
from src.preprocessing.music_labels import (
    MUSIC_MARGIN_S,
    check_music_margins,
    consensus_offset,
    consensus_rate,
    load_music_labels,
    music_events_path,
    music_margins,
    save_music_events,
)
from src.definitions.fields import (
    ALIGNMENT_EXCLUSIONS,
    REAL_CONDITIONS,
    ExperimentNames,
    CoordinateSystems,
    PreprocessedDataVariants,
    MusicTypeVariants,
)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=(
            "Align time signals across participants based on the TAG signal. Runs over "
            "both conditions at once so they share a time base."
        )
    )
    parser.set_defaults()
    parser.add_argument(
        "--music_type",
        type=str,
        default=MusicTypeVariants.CLASSICAL.value,
        choices=[mt.value for mt in MusicTypeVariants],
        help=f"The music type to process, should be one of {[mt.value for mt in MusicTypeVariants]}.",
    )
    parser.add_argument(
        "--music_margin_sec",
        type=float,
        default=MUSIC_MARGIN_S,
        help="Minimum time the crop must keep before and after the music.",
    )

    args = parser.parse_args()
    dataset_handler = DatasetHandler(
        ExperimentNames.PSILO_MUSIC, CoordinateSystems.HYDROGEL_257_NO_FIDUCIALS
    )
    selected_music_type = MusicTypeVariants(args.music_type)
    # A wrong TAG channel or a recording without the music margin would degrade the
    # crop for every recording in the group, so they have to go. Nothing else is
    # excluded — anything dropped here becomes permanently unselectable.
    exclusion_categories = list(ALIGNMENT_EXCLUSIONS[ExperimentNames.PSILO_MUSIC])

    aligned_signals, time_aligner = dataset_handler.align_time_series(
        selected_music_type,
        exclusion_categories,
        plot_alignment_results=False,
        data_type_to_load=PreprocessedDataVariants.RAW_AFTER_ICA,
    )
    events = load_music_labels(selected_music_type)
    margins = music_margins(time_aligner, selected_music_type, events)
    music_start, music_end = check_music_margins(margins, args.music_margin_sec)
    length = (time_aligner.end - time_aligner.start) / time_aligner.sfreq
    print(
        f"{selected_music_type.value}: {len(margins)} recordings on one time base of "
        f"{length:.3f} s; music {music_start:.3f}-{music_end:.3f} s, keeping "
        f"{margins['crop_pre_s'].min():.2f} s before and "
        f"{margins['crop_post_s'].min():.2f} s after it."
    )
    inverted = [
        tag.filename
        for tag, flag in zip(time_aligner.all_tags, time_aligner.inverted)
        if flag
    ]
    print(f"TAGs aligned with inverted polarity: {inverted or 'none'}")
    dataset_handler.crop_all_raw_to_alignment(time_aligner)

    # One offset and one clock rate for the whole music type: check_music_margins has
    # already refused a spread beyond 5 ms, so the medians are the shared clock's.
    offset = consensus_offset(margins["offset_s"])
    rate = consensus_rate(margins["rate_ppm"])
    for condition in REAL_CONDITIONS:
        path = music_events_path(condition, selected_music_type)
        placed = save_music_events(events, offset, length, path, rate_ppm=rate)
        print(
            f"{len(placed)} music events (offset {offset:+.3f} s, rate "
            f"{rate:+.1f} ppm) written to {path}"
        )
