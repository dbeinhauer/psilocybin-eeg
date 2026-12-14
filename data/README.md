# Data Directory

This directory contains all data artefacts for the psilocybin-EEG project.
Most subdirectories are **gitignored** because the data files are large and/or
sensitive. The expected layout is documented below so that collaborators can
reproduce it locally.

## Expected Layout

```
data/
├── README.md                # This file
├── raw/                     # Original EDF files (untouched)
│   └── psilo_music/         # One subdirectory per experiment
│       ├── PSI018_EEGA_MUSIC_CLASSIC_EC_20171124_014218.edf
│       ├── PSI018_EEGB_MUSIC_PSYTRANCE_EC_20171124_014218.edf
│       └── ...
├── interim/                 # Intermediate products (before ICA, etc.)
│   └── psilo_music/
│       ├── before_ica/      # Raw data state before ICA
│       ├── ica_components/  # Saved ICA decomposition objects (.fif)
│       └── ic_probabilities/# ICLabel probability arrays (.npy)
├── processed/               # Final preprocessed data
│   └── psilo_music/
│       ├── after_ica/       # Main preprocessed output (.fif)
│       ├── cropped/         # Time-aligned, cropped data (.fif)
│       └── raw_excluded_ic/ # Metadata CSV of excluded ICs
├── events/                  # Stimulus event files, one subdirectory per experiment
│   ├── assr/                # Recording-native .evt exports (one per recording)
│   └── psilo_music/
│       ├── original_music_annotation/  # Labellers' spreadsheets (.xlsx), the source
│       ├── events_CLASSIC.csv          # Generated: scripts/run_music_labels_export.py
│       └── events_PSYTRANCE.csv        # Generated: scripts/run_music_labels_export.py
├── excluded_participants/   # Exclusion CSVs with explanations
│   └── psilo_music.csv
└── recording_notes/         # Notes on odd but usable (or already excluded) recordings
    └── psilo_music.csv
```

## Music labels (generated, needed to reproduce psilo_music)

The hand-labelled music events (beats, kicks, bass, sections) come as one spreadsheet
per piece in `events/psilo_music/original_music_annotation/` (column A: time in ms on
the audio file's clock, column B: label). The pipeline reads CSV exports of them, which
must be generated **before preprocessing**:

```bash
python scripts/run_music_labels_export.py            # both pieces
python scripts/run_music_labels_export.py --dry_run  # check only, write nothing
```

They are read by the preprocessing crop (to keep the music's pre/post margins) and by
the time alignment (which writes `<Condition>_<MusicType>.music_events.csv` next to the
concatenated arrays). After editing a spreadsheet, rerun the export and the time
alignment; if the first or last beat moved, rerun preprocessing as well.

## File Naming Convention

Raw EDF files follow the pattern:

```
PSI{participant_id}_EEG{condition_id}_MUSIC_{music_type}_EC_{date}_{time}.edf
```

- `participant_id`: 3-digit code (e.g. `018`)
- `condition_id`: single letter `A` or `B` (mapped to Placebo/Psilocybin via
  participant mapping CSV in `config/participant_mappings/`)
- `music_type`: `CLASSIC` or `PSYTRANCE`

Processed files keep the original base filename with a `.fif` or `.npy`
extension, stored in a subdirectory named after the processing variant
(e.g. `after_ica/`, `cropped/`).

## Participant Exclusion

The `excluded_participants/` directory contains CSV files (semicolon-delimited)
listing participants excluded from analysis, along with the reason. Exclusion
categories are defined in `src.definitions.fields.ExclusionCategories`:

| Category | Description |
|----------|-------------|
| `bad_music` | Wrong TAG channel signal |
| `bad_power_spectrum` | Abnormal power spectrum (bad data quality) |
| `missing_trials` | Some of the trials are missing for the participant |
| `incomplete_music` | Recording starts after the music starts or ends before it ends, so no pre-/post-music margin |

## Recording Notes

`recording_notes/<experiment>.csv` records what is odd about a recording, whether or not
it is excluded. No code reads it: it is the record of why a recording is in or out.
It is semicolon-delimited, with the exclusion CSV's columns plus `detail` (free text,
so no semicolons): `participant_id;condition;music_type;filename;note;detail`.

| Note | Meaning |
|------|---------|
| `inverted_tag` | The TAG carries the music with inverted polarity. The time alignment detects this and aligns the recording on the mirrored waveform, so it is **not** excluded. |
| `no_music_on_tag` | The TAG does not carry the music either way up. Excluded as `bad_music`. |

The evidence for both is in `notebooks/00-preprocessing/tag_inversion_inspection.ipynb`.
