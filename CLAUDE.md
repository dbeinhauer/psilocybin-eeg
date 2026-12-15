# CLAUDE.md

Guidance for Claude Code (claude.ai/code) when working in this repository.

## Project Overview

EEG analysis pipeline studying psilocybin effects on neural synchrony during music
listening. 257-channel EGI GSN-HydroCel EEG, two conditions (Placebo/Psilocybin), two
music types (CLASSIC/PSYTRANCE).

Two experiments, both live:

- **`psilo_music`** — the music-listening recordings. Stimulus timing comes from a TAG
  channel carrying the music signal.
- **`assr`** — auditory steady-state response recordings. Stimulus timing comes from
  `fam+` annotations, not a TAG channel, so it uses a different alignment path
  (`stimulus_alignment.py`, `marker_shift.py`).

Analysis stages 00-07 are complete. Stage 06b (`06b-corrca-condition-comparison`) is
the CorrCA counterpart of stage 06, on the same joins and figures. Its
`corrca_channel_placebo_fit_all` run (`--fit_cohort all`, `run_placebo_fit_all.pbs`)
fits on every valid Placebo recording, unpaired ones included, compares the
conditions on the pairs only, and adds a Placebo-only SNR grid on all of them. Stage 08 (`src/models/`, a contrastive synchrony
model trained on the music wavelet power) opens the ML phase; it is a baseline meant to
be iterated through its config, `config/models/contrastive_synchrony.yaml`. ASSR is its
held-out validation set and is never trained on. Stage 09
(`09-component-combination`, `scripts/run_component_combination.py`) runs after a
decomposition: it averages every signed subset of the max-abs-normalised CorrCA filters
and keeps the mix that best separates Placebo from Psilocybin at 40 Hz (optionally plus
the Placebo response), with a selection-aware swap null and leave-one-out.
`--criterion tf_energy` (`run_tf_energy.pbs`) instead picks the mix on the whole
Placebo − Psilocybin TF map (mean moderated t²) and tests its 40 Hz value one-sided,
redoing the TF pick under every relabelling. `--selection_span whole`
(`run_tf_energy_whole.pbs`) makes that pick once on the whole recording's binned map,
with no onsets or baseline, for comparison. Both criteria also search continuous
weights `c ∈ [−1, 1]^K` for the largest 40 Hz Pl − Ps and, separately, the largest
Placebo 40 Hz value (in-sample ceilings, read exactly from per-trial component
statistics) and mark them beside the binary picks (`--no_continuous` skips them).
`scripts/run_pick_comparison.py` (`run_pick_comparison.pbs`, `src/analysis/pick_comparison.py`)
compares every pick on one footing: picked on the 40 Hz value, the trial-mean onset TF
map or the whole-recording map, by Placebo SNR or Pl − Ps, single CC, binary or
continuous, each tested at 40 Hz for Placebo > 0 (Placebo sign flips) and Pl > Ps
(condition swaps), with the procedure redone under every relabelling of each null
(parallel workers). Stage 10 (`10-music-beats-assr-component`,
`scripts/run_music_beats_assr_component.py`, `src/analysis/music_beats_assr_component.py`)
applies one ASSR CorrCA filter (CC 1 by default; `tracks`, `separate`, `placebo_fit`,
`placebo_fit_all` stores) unchanged to the music recordings and reads it around the
annotated music events (PSYTRANCE kicks, CLASSIC beats; epoch and baseline defaults per
piece in `CENTRED_EPOCH_DEFAULTS` / `EPOCH_DEFAULTS`): event-locked TF maps, either
centred (`--reference centred`: the mean over beats on an epoch with the beat in the
middle, each frequency row minus its epoch mean over its whole-recording SD) or the
pre-event baseline-normalised median (`--reference baseline`). A run of stages 10, 11
(and the stage-00 baseline) makes every read-out of `DEFAULT_READOUTS` on one
projection: both references, and for PSYTRANCE also centred over ±400 ms; an explicit
`--reference`/`--pre_s`/`--post_s`/`--baseline` makes one. Onset and
whole-recording TF energies (SNR per condition and pooled, Pl − Ps) and the CorrCA ISC,
each against a fixed-filter time-shift null (every recording circularly shifted); on a
paired run, stage 09's condition-swap null (10,000 relabellings, all 2^P when fewer) for the Pl − Ps
energies and the conditions' SNR and ISC differences; the CorrCA ISC over time (sliding
windows) with the shift null's band; and the forward pattern on the music data beside the ASSR
filter and pattern. Placebo-only (`--conditions Placebo --cohort all`) and paired
Placebo-Psilocybin runs; every run of stages 10 and 11 also reads the paired
Placebo-Psilocybin view (`COMPARISON_VIEW`, `--no_comparison` skips it), sharing the
projection (and stage 11's fit and refits) between the views. Stage 10's
`--music_pca N` applies the filter to the music reduced to its N leading principal
components (the filter projected onto them; covariance pooled over every recording,
cached under `results/psilo_music/music_channel_covariance/`). Stage 11 (`11-music-beats-corrca`,
`scripts/run_music_beats_corrca.py`, `src/analysis/music_beats_corrca.py`) fits CorrCA
on the music itself (06b's joins: `separate`, `tracks`, `placebo_fit`,
`placebo_fit_all`, `psilocybin_fit`), streamed a few bins at a time through
`corrca.jackknife_statistics` (the store is too large to hold), with 06b's
leave-one-participant-out influence from the same pass. It stores the fit
(`__fit.npz`, read back unless `--force_fit`), with `--store_components` also in the
06b component store (`data/processed/psilo_music/iva_results/`, 06b's variant names),
and reads the components with stage 10's read-out. Because the fit is in-sample, its
time-shift null refits CorrCA on every surrogate (`corrca.shift_null_fits`) and reads
the surrogate fit on the shifted data.
The condition-swap null runs only for `separate`, the one fit blind to the labels.
Stage 00's music PCA baseline (`scripts/run_music_pca_baseline.py`,
`src/analysis/music_pca_baseline.py`, `run_music_pca_baseline.pbs`) applies `PC 1` and
the `PCA N` channel mean (`U_N U_Nᵀ 1/C`) of the pooled music covariance with stage 10's
read-out and stores each view's onset maps; stages 10 and 11 draw them as the two
right-most columns of `condition_mean_tf_maps_onset.png` when a matching file exists
(`--pca_baseline N`, 0 off).

## Environment

The working interpreter is the conda env **`psilo-music`**:

```bash
/storage/praha1/home/dbeinhauer/.conda/envs/psilo-music/bin/python
```

There is no usable `.venv` in the repo, and the package is **not installed** — `import src`
resolves only because the repo root is on `sys.path`. Scripts and notebooks bootstrap this
with `sys.path.insert(0, <repo root>)`. Run everything from the repo root.

## Common Commands

```bash
python -m pytest tests/ -v            # full suite (~1,340 tests, ~9 min)
python -m pytest tests/test_isc.py -v # one module
ruff check .                          # lint
ruff format .                         # format
```

Pipeline stages:

```bash
python scripts/run_music_labels_export.py   # step 0: label xlsx -> data/events/psilo_music/*.csv
python scripts/run_preprocessing.py --raw_processing --plot_results
python scripts/run_time_alignment.py --music_type CLASSIC   # both conditions at once
python scripts/run_isc.py --music_type CLASSIC PSYTRANCE
python scripts/run_mean_variance.py --music_type CLASSIC PSYTRANCE
python scripts/run_analysis.py --analysis wavelet_power   # --analysis is required
python scripts/run_contrastive_synchrony.py --run_name mlp --set model.name=mlp
```

PyTorch is in `requirements.txt` and the job container but **not** in the `psilo-music`
conda env; the torch tests in `tests/test_models.py` skip there.

`scripts/analysis_common.py` holds the shared wavelet/ISC workflow helpers;
`scripts/notebook_helpers.py` is the stable import surface used by the notebooks (and, in
practice, by three CLI scripts too).

## Architecture

### `src/`

- **`definitions/`** — single source of truth. `fields.py` (17 enums), `constants.py`
  (`ProjectPaths`), `frequency.py` (`FREQUENCY_BANDS`, wavelet grid defaults),
  `mappings.py` (channel names). Never hardcode a categorical value as a string.
- **`io/`** — `parsing.py` (filename → metadata), `loading.py` (recordings, electrode
  CSVs), `wavelet_store.py` (the per-subject wavelet store: one float32 `.npy` per
  participant under `data/processed/<experiment>/wavelets/<Condition>_<MusicType>/`,
  memory-mapped reads), `saving.py`, `iva_store.py` (IVA component
  `.npz` products).
- **`preprocessing/`** — `channel_prep` → `filtering` → `ica` → `time_alignment` for
  `psilo_music`; `stimulus_alignment` and `marker_shift` carry the ASSR path.
  `pipeline.py` orchestrates. Uses MNE `Raw`/`Epochs`.
- **`analysis/`** — 18 modules: `isc.py`, `mean_variance.py`, `wavelet_ica.py` (time-axis
  z-scoring + IVA polarity), `corrca.py` (Correlated Component Analysis, stage 06b),
  `wavelet_jica.py`, `iva_quality.py`,
  `iva_condition_comparison.py`, `condition_tracks.py`, `assr_trials.py`,
  `assr_variants.py`, `component_combination.py` and `pick_comparison.py` (stage 09),
  `music_beats_assr_component.py` (stage 10), `music_beats_corrca.py` (stage 11),
  `music_pca_baseline.py` (stage 00, the music PCA baseline),
  `pca_polarity.py`, `data_representations.py` (`AnalysisData`), `summary.py`
  (`EEGSummarizedAnalyzer`). Input shape convention:
  `(n_subjects, n_channels, n_timepoints)`; wavelet tensors are
  `(n_subjects, n_channels, n_freqs, n_times)`.
- **`models/`** — stage 08, the contrastive synchrony model. `config.py` (YAML config,
  deep-merged variants, `--set` overrides, unknown keys refused), `data.py` (read the
  wavelet store as frame-rate log power, `(subjects, features, frames)`),
  `encoders.py` (`@register_encoder` registry), `training.py` (InfoNCE, batch sampler,
  train loop, embedding), `synchrony.py` (group synchrony + time-shift null, numpy only).
- **`visualization/`** — 12 modules: `preprocessing_plots`, `isc_plots`,
  `mean_variance_plots`, `wavelet_plots`, `iva_quality_plots`, `iva_condition_plots`
  (also drawn by stage 06b, `component_prefix="CC"`), `corrca_plots`, `jica_plots`,
  `assr_filter_plots`, `assr_snr_plots`, `contrastive_plots`,
  `music_beats_assr_component_plots`. Seaborn for statistical plots, Matplotlib for
  topomaps. Most plot functions take an optional `save_path`, but this is not universal —
  `preprocessing_plots.py` uses `plot_path` / `save_fig` instead.
- **`filtering/`** — `DatasetFilter`, metadata-level DataFrame filtering.
- **`utils/`** — `LoggerMixin`, `setup_logging`, `LogLevel`.

There is no shared visualization helper module yet; `iva_quality_plots.py` is the de-facto
one (`save_fig`, `safe_vlim`, `participant_sort_key`, `grid_shape` are imported from it by
three siblings). All `__init__.py` are empty — import by full module path.

Every script exposes `_build_arg_parser()`, `run(args)` and `main(argv)`. `run` takes an
already-parsed namespace so a notebook drives the same code path as the PBS job.

### Key enums (`src/definitions/fields.py`)

`ExperimentNames`, `ConditionVariants`, `MusicTypeVariants`, `FrequencyBandNames`,
`AnalysisVariants`, `SpectrumTypeVariants`, `IvaVariants`, `JicaVariants`,
`IvaComponentArrays`, `PreprocessedDataVariants`, `CoordinateSystems`,
`ExclusionCategories`, `ICLabelComponentsClasses`.

Frequency bands (`src/definitions/frequency.py`, **not** `fields.py`): delta 1-4 Hz,
theta 4-8, alpha 8-13, beta 13-30, gamma 30-70. Wavelet grid defaults: 1-50 Hz, 50 bins.

Enum values are also a **data vocabulary** — `ExclusionCategories` values appear verbatim
in `data/excluded_participants/*.csv`. Removing a member can break loading real data, so
check the data before pruning one.

### Conventions

- Analysis functions return pandas DataFrames with metadata columns (participant,
  condition, music_type, band, channel).
- All paths via `ProjectPaths`; never hardcode.
- Default to the **Placebo** condition unless told otherwise.
- Never mutate input arrays without copying; validate dimensions early.

### Notebooks

`notebooks/NN-<kebab-case-name>/`, stages `00-preprocessing` through
`11-music-beats-corrca`. Imports go in the first cell with `# noqa: E402` after the
`sys.path.insert` block.

**A notebook is for parameter selection**, not for holding workflow logic: config, the
parameter grid being explored, a small-scale call into the same entry point the script and
PBS job use, and the resulting figures. Three rules follow:

- **The script is the ground truth.** If an analysis step is not in the script, it does not
  belong in the notebook either.
- **Plotting is never reimplemented.** A notebook draws with the same `src/visualization/`
  functions the script uses, or the figures it tests are not the figures the job produces.
- **Deep method prose lives in `docs/analyses/<stage>/`**, not in the notebook. The
  notebook explains a step briefly and links there.

Stages 01-08 (and 06b) are drivers of about eight cells each; stage 00 is not yet
converted.
The notebooks are generated from templates, so siblings cannot drift apart.

A notebook runs small through `--n_subjects`, `--n_channels` and `--n_times`, which every
script accepts. The wavelet store is memory-mapped, so a small run reads only its slice
of it, and a dataset cut on its channel or time axis is transformed in memory and never
stored — a notebook cannot overwrite a participant's full array. Strips under
`notebooks/cache/` (same layout, built by `scripts/run_build_notebook_cache.py`) are for
running the notebooks where the full store is not available.

Notebook outputs are stripped before commit (CI runs `nbstripout`).

### Plot output layout

```
plots/{stage}/{label}/{spectrum}/{analysis_type}/pca_{n}/*.png
```

Built by `ProjectPaths.analysis_plots_dir`, which every script routes through — never
assemble one by hand. Trailing levels are omitted by a stage that has no such dimension,
but the order never changes. Band files are prefixed with the band name.

## Code Conventions

- Python ≥3.12, Ruff lint + format (double quotes, trailing commas, ≤88 chars).
- Type hints on all function signatures.
- **Sphinx-style docstrings** (`:param:` / `:return:` / `:raises:`), not Google style.
- Say only what the name and signature do not. Skip the docstring on private one-liners.
  Reserve full docstrings for functions with real complexity, non-obvious contracts or
  shape conventions. Keep a short module docstring at the top of each file.
- Comment only genuinely hard-to-read code: deep nesting, inline tricks, non-obvious
  indexing or broadcasting. Do not restate the identifier.
- Tests cover **core logic only** — no tests for plotting, none for notebooks. Prefer
  runtime validation at the boundary where real data meets the definitions over tests
  that assert an enum holds its own literal.
- Test naming `tests/test_<module>.py`, fixtures from `conftest.py`.
- Ruff: `per-file-ignores = { "tests/*.py" = ["F401"] }`.

## Git Workflow

- Current working branch: **`fix/repository-cleanup`**. The repository default is `main`.
- Data files are gitignored (`data/`, `results/`, `plots/`, `logs/`, wavelet caches).

## HPC

PBS job templates live in `jobs/metacentrum/{NN}-{analysis-name}/` (73 of them), which is
the only cluster target. Each template runs its script inside a container via a heredoc'd
inner script. When adding one, copy an existing template's resource shape rather than inventing
a new one, and keep the job in the stage directory matching its script.

Submit jobs **from the repo root**, giving the template's path relative to it
(`qsub -v ... jobs/metacentrum/10-music-beats-assr-component/run_music_beats_assr_component.pbs`).
Write every `qsub` command you give the user in that form, never with a `cd` into the
job directory.

## Adding a New Analysis

1. `notebooks/NN-<name>/` — parameter exploration only
2. implement in `src/analysis/`
3. plotting in `src/visualization/`
4. thin CLI in `scripts/`
5. PBS template in `jobs/metacentrum/NN-<name>/`
6. tests in `tests/test_<module>.py` — core logic only
