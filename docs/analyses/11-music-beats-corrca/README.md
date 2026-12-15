# Stage 11 — CorrCA fitted on the music, read around the beats

Which spatial combinations of channels make the wavelet power most synchronised
across listeners of the same piece? Are they locked to the music's beats? And do they
differ under Psilocybin?

Stage 10 answers this with a filter fitted on the ASSR. Here CorrCA (the stage-06b
method, [method](../06b-corrca-condition-comparison/README.md) §1) is fitted on the
**music recordings themselves**. Its components are then read the stage-10 way
([method](../10-music-beats-assr-component/README.md)): around the annotated events
and over the whole piece.

| Step | Script | Job |
|---|---|---|
| Fit, project, read out, test, draw | `scripts/run_music_beats_corrca.py` | `run_music_beats_corrca.pbs` |

The core is `src/analysis/music_beats_corrca.py`. It reuses `corrca.py` for the fit,
the influence and the shift-null refits, and stage 10's
`music_beats_assr_component.py` for the projection, the event-locked maps, the
metrics and the swap null.

## The fits

`--fits` chooses them, one after another, with the stage-06b joins:

| `--fits` | Fit subjects | Plot label |
|---|---|---|
| `separate` (default) | every recording of the paired participants (2P) | `JoinedSeparate` |
| `tracks` | every paired participant, Placebo then Psilocybin along time | `JoinedTracks` |
| `placebo_fit` / `psilocybin_fit` | the paired recordings of one condition | `JoinedPlaceboFitted` / `JoinedPsilocybinFitted` |
| `placebo_fit_all` | every Placebo recording | `JoinedPlaceboFitted` |

`--n_pca` (default 5) is the `R_w` subspace and the number of components, as in
06b. `--gamma` shrinks `R_w`, and `--log_power` fits on `log10` power (variant
`<fit>_log`). The recordings are the music wavelet store's: the 195 channels, 1–50 Hz
in 50 bins, 250 Hz.

**One clock.** Every recording read is cut to the shortest of them, so a frame is the
same moment of the music in every recording and condition. The fit and the read-out
use the same frames.

**Sign.** As in 06b, each component's shared forward pattern is made positive on
average over the ASSR electrodes (`corrca.pattern_anchor_signs`), one sign for every
recording. There is nothing auditory-specific about that choice for music. It is a
fixed convention that makes the maps of one run comparable with another's.

## The streamed fit

A music recording's store is ~5 GB (195 × 50 × ~122k frames for PSYTRANCE). A paired
PSYTRANCE join is ~150 GB, which is too much for 06b's in-memory fit (450 GB of RAM
for the 54 GB ASSR set). CorrCA needs only sums over samples of outer products, and
those do not depend on the order of the samples. So `music_beats_corrca.fit_chunks`
reads every fitted recording `--fit_freq_chunk` bins at a time (default 2). Each block
is z-scored along time per (channel, frequency), `log10` first with `--log_power`,
exactly as 06b's input was. For the tracks join each condition is z-scored on its
own, as 06b's `per_condition` mode does. The blocks are then handed to
`corrca.jackknife_statistics` in `(S, C, n)` chunks. The tests check that this gives
the covariances of the in-memory `(S, C, G·F·T)` input.

The same pass yields every leave-one-participant-out refit in closed form. So
**06b's influence** (§3 there: ISC lost, topography |r|, in-sample against held-out
ISC, own-pair ISC, the two terms of the ratio) comes at no extra read. It goes to
`influence/corrca_influence.png`, `influence/corrca_heldout_isc.png` and
`__fit_influence.csv`. In the separate join a participant's two recordings are left
out together.

The fit is stored in `__fit.npz`: filters, shared patterns, ISC, sign anchor, the
fit's subjects, channels and frame count. A later run on the same recordings and
settings reads it back and skips the fit pass, for example to try another baseline.
`--force_fit` refits. A stored fit made on other data is refused, not reused.

### The component store

With `--store_components` (on in the job, `STORE=0` turns it off) the fit is also
written **as stage 06b writes it** (`save_iva_components`, `src/io/iva_store.py`):

    data/processed/psilo_music/iva_results/<JoinedSeparate|JoinedTracks>/
        <variant>__<Music>__broadband__pca<N>.npz

| `--fits` | Store variant | Store condition | Rows |
|---|---|---|---|
| `separate` | `corrca_channel_joined_separate` | `JoinedSeparate` | every paired recording |
| `tracks` | `corrca_channel_joined_tracks` | `JoinedTracks` | every paired participant; Placebo then Psilocybin segment |
| `placebo_fit` | `corrca_channel_placebo_fit` | `JoinedSeparate` | every paired recording of both conditions |
| `placebo_fit_all` | `corrca_channel_placebo_fit_all` | `JoinedSeparate` | the same, plus the unpaired Placebo recordings |
| `psilocybin_fit` | `corrca_channel_psilocybin_fit` | `JoinedSeparate` | every paired recording of both conditions |

`--log_power` stores the `_log` twin. As in 06b, a one-condition fit stores the join
it reads, so its store holds both conditions whatever `--conditions` says. Each
store holds:

- `tf_map`: the `(rows, K, F, T)` component maps;
- `channel_pattern`: each row's forward pattern `A_s = R_ss W (Wᵀ R_ss W)⁻¹`;
- 06b's extras: `corrca_filters`, `corrca_shared_patterns`, `corrca_fit_isc`,
  `corrca_gamma`, `corrca_n_retained`, `corrca_condition_isc` (on the paired
  participants), the sign anchor, `corrca_fit_condition` / `corrca_fit_cohort`
  and `zscore_mode` where 06b writes them;
- `stimulus_onsets_<Condition>`: the piece's alignment events (kicks or beats,
  doubtful ones dropped, `stimulus_onset_kinds`);
- `fit_script` and `fit_n_times`, which mark it as a stage-11 fit.

A store is 2–4 GB per fit and piece (float32, `--store_dtype`). A run that reads its
fit back from `__fit.npz` does not rewrite a store that exists. Every 06b reader
opens it (`load_iva_components`), so stage 10 can apply a music component with
`--store_experiment psilo_music --store_music_type PSYTRANCE`. That reading is
in-sample, though: the filter was fitted on the same recordings.

A second pass projects every recording read through the filters (stage 10's
`project_components`). It also keeps each recording's channel covariance for its
forward pattern. As a check, the run logs the ISC of the fit's subjects re-read
through the filters; it must equal the fit's.

## The read-out

This is stage 10 unchanged, on the first five components (`--components` picks
others):

- the event-locked TF maps around the kicks (PSYTRANCE) or beats (CLASSIC), with the
  same epochs, baselines and caveats (the wavelet's ~80 ms spread);
- the metrics: onset and whole-recording TF energies, as the SNR of each condition
  and of both pooled and as Placebo − Psilocybin; the CorrCA ISC over the whole map;
- the ISC per frequency and over time;
- the forward patterns `A = R W (Wᵀ R W)⁻¹`, per recording and per condition
  (`condition_mean_topomaps.png`, `participants/topomaps_*`); the fit's shared
  pattern and filter are `shared_spatial_topomap_{pattern,filter}.png`;
- new here, `condition_mean_tf_maps_whole.png`: the condition mean of the binned
  (`--whole_bin_s`) time-z-scored maps over the whole piece. A row of z-scored maps
  averages away from 0 only where the listeners share a moment. This is what the
  `whole_snr` metric scores;
- beside the components in the onset figure, the stage-00 music PCA baseline (`PC 1`
  and the `PCA 3` channel mean) when it is stored for the same read-out, as in stage 10.

`--conditions` and `--cohort` choose the recordings read, as in stage 10. The fit
always reads its own. With `placebo_fit_all` and the default paired cohort, the fit
sees every Placebo recording, but the conditions are compared on the pairs only, as
in 06b.

As in stage 10, every run also reads the paired Placebo − Psilocybin view when the
view asked for is another one (`--no_comparison` skips it). The fit, the projection
and the refit shift null's surrogate fits are made once and shared; each view reads
them out on its own (the read-out under the 200 surrogate fits is the part that
repeats). For a one-condition fit (`placebo_fit`, `placebo_fit_all`,
`psilocybin_fit`) the comparison is **descriptive**: the fit's own condition is
in-sample and favoured, the other out-of-sample, so a Placebo − Psilocybin difference
in its favour is expected even with no drug effect. There is no condition-swap null for
those fits (relabelling would change the filters), and the figures' titles say which
condition was fitted.

## In-sample, so the null refits

Everything read here is in-sample: the filters were chosen on the very recordings
they are read on, to maximise their ISC. Stage 10's fixed-filter shift null would set
that in-sample value against out-of-sample ones, and anything would beat it. Here the
**whole procedure** is redone under the null (`--shift_null N`, default 200):

1. Every recording read is circularly shifted by its own lag, at least
   `--shift_null_min_s` (2 s) from either end. In the tracks join each condition
   segment is shifted separately.
2. CorrCA is refitted on the shifted recordings. A circular shift leaves every
   recording's own covariance unchanged, so `R_w` and its retained subspace are the
   fit's. The refit is then an exact `K × K` eigenproblem on the fit's own sources
   (06b's `corrca.shift_null_fits`), and no channel is read again.
3. The surrogate fit's components (weightings of the fit's, `rotate_sources`) are
   read on the shifted data with every stage-10 metric. Components are matched by
   rank (`music_beats_corrca.refit_null_metrics`).

`fit_isc` adds the fit's own ISC against the surrogate fits' eigenvalues. The
`best` row compares the largest value over the components with each surrogate's
largest, so it pays for picking a component after the fact.

How to read it:

- **Above the null:** the fit found synchrony that needs the listeners to be
  aligned with each other and with the events. A fit on misaligned data, with its
  own in-sample advantage, does not reach it.
- **The null is not 0.** A refit on shifted data still maximises ISC, and every
  recording keeps its spectrum and its own dynamics. The null's centre is what
  CorrCA finds with no shared timing at all.
- **The beat is periodic.** A shift re-draws each recording's phase in the 411-ms
  kick cycle, as in stage 10. Each surrogate's phase coherence is stored, and the
  mean is in the figure titles.
- **Placebo − Psilocybin** beating this null means the difference is locked to the
  music, not that the conditions differ.

## The condition-swap null: only the separate fit

Whether the conditions differ is the swap null's question (stage 10, from stage 09).
It is valid with fixed filters only when the fit does not depend on the labels:

| Fit | Labels used by the fit | Swap null |
|---|---|---|
| `separate` | none: every recording is one subject | yes, filters held fixed (exact) |
| `tracks` | the listeners are summed per condition segment | no |
| `*_fit*` | the fitted condition is chosen by label | no |

For `tracks` and the one-condition fits, a relabelling would change the filters, and
holding them fixed would ignore that. These runs log why the null is skipped. Their
condition comparison is the paired Wilcoxon of the leave-one-out ISC
(`condition_isc.png`), which carries the in-sample caveats below.

## Caveats

- **In-sample bias.** The ISCs, maps and energies of the fitted recordings are
  optimistic. In `separate` and `tracks` the bias is shared by both conditions. In
  `placebo_fit` it favours Placebo, as in 06b (`psilocybin_fit` is the mirror; an
  effect present in both directions is not one condition's filters reading the
  other). The influence figure's held-out ISC is the unbiased reading per recording.
- **One filter for every frequency.** A broadband fit blends components whose
  topographies differ across frequencies, as in 06b. There is no band option yet.
- **What the fit maximises** is synchrony over the whole piece: slow, shared power
  fluctuations and the beat-locked response alike. A component that is highly
  synchronised over the piece but flat around the kicks follows the music's
  structure (sections, breakdowns), not its beat. The isc_time figure and the
  whole-recording map show which one it is.

## Outputs

    data/processed/psilo_music/iva_results/<JoinedSeparate|JoinedTracks>/
        <variant>__<Music>__broadband__pca<N>.npz          (--store_components)
    results/psilo_music/music_beats_corrca__<variant>__broadband__pca<N>__<Music>
        __fit.npz, __fit_influence.csv
        __<view>__<events>__<epoch>
            __metrics.csv, __values.csv, __shift_null.csv, __shift_null.npz,
            __swap_null.csv, __swap_null.npz (separate only),
            __isc.csv, __isc_participants.csv, __isc_tests.csv,
            __isc_frequency.csv, __isc_frequency_participants.csv,
            __isc_time.csv, __maps.npz
    plots/11-music-beats-corrca/<FitLabel>_<Music>/broadband/<variant>/pca_<N>/
        shared_spatial_topomap_pattern.png, shared_spatial_topomap_filter.png,
        influence/corrca_influence.png, influence/corrca_heldout_isc.png
        <view>/
            condition_mean_topomaps.png, participants/topomaps_*.png,
            condition_isc.png, frequency_isc.png,
            isc_time.png, condition_mean_tf_maps_whole.png
            <events>/<epoch>/
                condition_mean_tf_maps_onset.png, participants/onset_*.png,
                shift_null_isc.png, shift_null_contrast.png, shift_null_snr.png,
                swap_null.png

`<view>` is the conditions read and the cohort (`Placebo-Psilocybin_paired`,
`Placebo_all`). `<epoch>` is stage 10's token, one per read-out. As in stage 10, a
run makes every default read-out (centred and baseline, and for PSYTRANCE also the
centred map over ±400 ms) on the same fit, projection and refits. Each read-out
repeats the refit null's read-out, so a PSYTRANCE run with two views costs about
three times the read-out of one. `--reference`, `--pre_s`, `--post_s` or `--baseline`
asks for one read-out.

## Next steps

Not built yet:

- a band option (`--band_range`, as in 06b's gamma and 1–30 Hz fits);
- the onset-locked influence of 06b (the refits' filters through the event average);
  it needs a projection of every refit's filters;
- a swap null for `tracks` that refits under each relabelling. `R_w` does not depend
  on the labels, so the refit is a `K × K` problem on the recordings' pairwise
  component cross-covariances, but every relabelling's onset maps must then be
  rebuilt;
- the music components applied to the ASSR, the reverse of stage 10.
