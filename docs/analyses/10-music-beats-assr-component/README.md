# Stage 10 — the ASSR component on the music beats

Does the component that CorrCA found on the 40 Hz ASSR also respond to the beats of
the music?

One component of a stage-06b CorrCA store, fitted on the ASSR (CC 1 by default), is
applied unchanged to the music-listening recordings. Its output is then read around
the annotated music events, the way stages 06b and 09 read it around the ASSR stimulus
onsets.

| Step | Script | Job |
|---|---|---|
| Project, cut around the events, average, draw | `scripts/run_music_beats_assr_component.py` | `run_music_beats_assr_component.pbs` |

## Which filter

`--runs` names the stage-06b fit, and `--n_pca`, `--band` and `--log_power` pick the
store, as in stage 09. Only the Placebo and joined fits are offered:

| `--runs` | Store | Fitted on |
|---|---|---|
| `tracks` | `corrca_channel_joined_tracks` | both conditions, time-axis join |
| `separate` | `corrca_channel_joined_separate` | both conditions, subject-axis join |
| `placebo_fit` | `corrca_channel_placebo_fit` | paired Placebo recordings |
| `placebo_fit_all` | `corrca_channel_placebo_fit_all` | every valid Placebo recording |

A CorrCA filter is shared by every recording, so one filter reads every music
recording. Its sign is the one the ASSR fit anchored on the ASSR electrodes.
`--components 1 2` applies several components side by side.

## The projection

The fit was handed wavelet power z-scored along time per (channel, frequency), and
`log10` power first for a `*_log` store. Each music recording gets the same treatment
over its whole length, then the filter is applied at every frequency of the cache
(1–50 Hz, 50 bins). This gives a `(F, T)` component power map per recording. The
z-score is per bin, so the store is read a few bins at a time (`--freq_chunk`) and
nothing changes.

## The event-locked map

The events are the hand labels aligned to the EEG in stage 00
(`src/preprocessing/music_labels.py`). The music events and the wavelet store share
the cropped clock, so an event at `time_s` sits at frame `round(time_s · 250)`.
`--event_kinds` chooses the events: `kick` (PSYTRANCE, 146 BPM), `bass` (its off-beat
bass notes), `beat` (CLASSIC) or `section`. The default is each piece's alignment
events: kicks for PSYTRANCE, beats for CLASSIC. Doubtful labels are dropped unless
`--keep_uncertain` is given. `--min_gap_s` thins events that are too close.

Around each event a `[-pre_s, post_s)` trial is cut. There are two references. The
**centred** map (`--reference centred`, below) has the event in the middle of the epoch
and no pre-event window. With `--reference baseline` (or `--baseline` alone) each trial is
normalised the stage-06b way (`assr_trials.baseline_normalise`): the mean of its baseline window is
subtracted and it is divided by the baseline SD pooled over the recording's trials.
The median over trials is kept. The map is in units of the baseline SD.

**Every run makes several read-outs** on the one projection (`DEFAULT_READOUTS`):
the centred and the baseline map, and for PSYTRANCE also the centred map over
CLASSIC's ±400 ms (about two kick periods). Each read-out gets its own `<epoch>`
directory and result files. `--reference`, `--pre_s`, `--post_s` or `--baseline`
asks for one read-out instead.

The baseline window stops short of the onset. The defaults depend on the piece
(`EPOCH_DEFAULTS`):

| Piece | Events | Spacing | Epoch | Baseline |
|---|---|---|---|---|
| PSYTRANCE | kick (or bass) | kick and bass alternate ~205 ms apart | −50…150 ms | −50…−20 ms |
| CLASSIC | beat | ≥ ~0.8 s (median 860 ms) | −250…530 ms | −250…−50 ms |

`--pre_s`, `--post_s` and `--baseline` override them for every piece of a run. Each
epoch and baseline gets its own result files and plot directory
(`epoch_-50_150ms__baseline_-50_-20ms`), so variants never overwrite each other.

### Caveat: the wavelet blurs time by ~80 ms

The music store was built with `n_cycles = f / 2`, so every frequency row has the
same time spread: σ_t = n / (2π f) ≈ 80 ms. Power at a frame is a Gaussian-weighted
average over roughly ±160 ms around it. Three consequences:

- A baseline ending 20 or 50 ms before the onset still carries most of the event's
  own power: at −50 ms the Gaussian weight of the onset is ~0.8. The baseline
  subtracts part of the response it is meant to reference.
- The kick-and-bass spacing (~205 ms) is close to the kernel's width. Each 200-ms
  epoch blends the event, the previous one and the next one, and the map
  shows a smooth modulation over the beat cycle, not a sharp response.
- The classical beats are far enough apart for −250 ms to be ~3σ before the onset,
  but the last 50–100 ms of their baseline window is not free of the event either.

A sharper look at the beats would need a music wavelet store with fewer cycles (for
example 5 cycles at 40 Hz, σ_t ≈ 20 ms), at the cost of frequency resolution.

### How to study the baseline

- **Fix it beforehand.** Choosing the window that gives the strongest map or the
  smallest p is a selection step the shift null does not pay for. Pick a window on
  timing grounds and keep it.
- **Compare a few windows as a robustness check.** Run them side by side
  (`--baseline=-0.05:-0.03`, `-0.05:-0.02`, `-0.05:0` for PSYTRANCE; `-0.25:-0.15`,
  `-0.25:-0.05` for CLASSIC). A real event-locked response keeps its shape and its
  shift-null z across them. One that appears in only one window is a baseline artefact.
- **Read the whole-recording metrics beside the onset ones.** The `whole_*` metrics
  use no baseline at all. If they show synchrony and the onset ones do not, the
  baseline (or the blur above) is hiding it.

### The centred reference (`--reference centred`)

The music has no silent gap before an event: the window before a kick holds the
previous off-beat bass note's response (205 ms earlier) and, through the blur above,
part of the kick's own. Subtracting it keeps only part of the response. A silence
reference would need silence, but alignment crops every recording to the overlap of
the TAGs: the PSYTRANCE store starts ~7 s into the track and the CLASSIC store keeps
less than 1 s before the music and ~2 s after it.

`--reference centred` drops the pre-event window instead (`reference_map`):

1. Cut an epoch with the event in the middle (`CENTRED_EPOCH_DEFAULTS`): PSYTRANCE
   −205…205 ms, one kick period (410.9 ms, to within a sample); CLASSIC −400…400 ms,
   half the shortest gap between beats either side.
2. Take the mean over trials of the time-z-scored component power. The mean, not
   the baseline reference's median, keeps the map linear in the data: centring each
   trial first and averaging after gives the same map, and sums over trials or
   recordings can be accumulated in pieces. The price is that a burst of artefact in
   a few trials moves it more than it would move a median.
3. From each frequency row subtract its mean over the epoch, and divide it by the
   row's SD over the whole recording (`recording_scale`).

The channels' time z-score makes 0 the recording's mean. It does not make the
component's scale common: the component is a weighted sum of z-scored channels, so
its variance is `wᵀ R w`, which depends on the filter's scale and differs between
recordings. The division by the row's recording SD puts each recording's
map in its own SDs, so no participant outweighs the others in a group mean, as the
baseline reference's pooled SD does. It is one constant per recording and row, so the
map stays linear in the trials, and a circular shift leaves an SD unchanged, so the
shift null is unaffected. But the beat-locked epochs sample only the passages
with beats (PSYTRANCE: 1,013 kicks × 411 ms ≈ 416 s of 487 s, the intro and
breakdowns left out), so their average sits off zero by whatever those passages
differ from the rest of the recording. The shift null would not catch that offset:
a shifted recording loses its alignment with the passages as well as with the beats.
Step 3 removes it, row by row, and leaves the rise and fall over the cycle; over a
whole cycle the mean is only the constant part, so none of the modulation is taken.

The map is then in recording SDs, every row averages zero, and the onset metrics read
the whole epoch (`--stimulus_interval` still overrides it): their energy measures how
consistently, across participants, the map rises and falls with the beat. Both nulls
run unchanged on the centred maps. CLASSIC's epoch spans no exact cycle (its beats are
irregular), so there the epoch mean only approximates the cycle mean. The plot
directory is `epoch_-205_205ms__centred`. Stage 11 takes the same flag.

## The filter in the music's leading principal components (`--music_pca N`)

The ASSR filter `w` is applied to the music reduced to its `N` leading principal
components. That is the filter projected onto them: `wᵀ(U Uᵀ x) = (U Uᵀ w)ᵀ x`, `U` the
leading eigenvectors of the music's channel covariance (`pca_restricted_filters`). It
drops the part of the filter that points along low-variance music directions.

- **The basis** is the channel covariance of the z-scored power (the input the filter
  is applied to), pooled over every bin, frame and recording of the piece in both
  conditions (`pooled_channel_covariance`). It is label-blind, so one restricted
  filter serves both conditions and both views, and the Placebo − Psilocybin
  comparison sets the same filter against both.
- **The cost**: the covariance needs a full read of every recording before the
  projection. Each recording's covariance is cached under
  `results/psilo_music/music_channel_covariance/<Condition>_<Music>/` (keyed by
  participant, frame count, power scale and channel set), so the first run pays one
  extra read and later runs (other stores, epochs, references, `N`) none.
- **How much it changes**: the log gives, per component, the correlation of the
  restricted component with the unrestricted one on the music,
  `sqrt(Σ_{i≤N} λ_i a_i² / Σ_i λ_i a_i²)` with `a = Uᵀ w`. On a 4-recording, 12-s
  sample, the pca-3 `placebo_fit_all` CC 1 gave 0.91 at `N = 1`, 0.97 at 2–3 and
  0.9998 at 10: the component is carried almost entirely by the music's leading
  directions, so a large `N` reproduces the unrestricted run.

The variant is named `<variant>__music_pca<N>` in the result files and plot
directories, and `topomaps_CC<k>.png` shows the ASSR filter beside the restricted
one.

## Metrics

Each metric gives one value per component (`MetricContext`), and every frequency row
weighs the same.

| Metric | What it reads |
|---|---|
| `onset_snr__<c>` | onset maps of condition *c* over `--stimulus_interval` (default the whole epoch; `0:post_s` with `--reference baseline`): the energy (mean moderated t², as in stage 09) of the one-sample t against 0 |
| `onset_snr__joined` | the same, every recording of both conditions pooled |
| `onset_contrast` | the same, of the paired Placebo − Psilocybin t (paired cohort only) |
| `whole_snr__<c>`, `whole_snr__joined`, `whole_contrast` | the same three on the whole recording's binned maps (`--whole_bin_s`, default 0.2 s), with no events and no baseline |
| `isc__<c>`, `isc__joined` | the group ISC as CorrCA measures it: between- over within-recording covariance, every frequency and frame a sample |

The rows of a whole-recording map are z-scored along time. A bin's mean across
listeners therefore differs from 0 only when they share that moment of the music.
`whole_snr` is a synchrony measure, and `whole_contrast` asks whether the two
conditions differ at the same moments. Both conditions are cut to the shorter
timeline, so a frame is the same moment of the music in each.

Energies are unsigned: a response or difference in either direction counts.

## The time-shift null

The question is whether the filter's output is locked to the music, to its events
and across listeners, or whether any filter on any data would give such values.
`--shift_null N` (default 200) keeps the **same filter on the same data** and
circularly shifts each recording by its own random lag, at least `--shift_null_min_s`
(2 s) from either end. Every metric is then recomputed.

- A shift destroys the alignment with the events and across listeners, nothing else.
  Each recording keeps its spectrum and its own dynamics.
- It differs from 06b's shift null, which refits CorrCA on shifted recordings to ask
  whether the decomposition finds synchrony by chance. Here the filter comes from the
  ASSR and is never refitted, so only the data's alignment is tested.
- `p = (1 + #null ≥ observed) / (1 + N)`, one-sided; with N = 200 it cannot go below
  0.005. The `best` column of the table and figure is the largest value over the
  components; it matters only with several `--components`.
- **The beat is periodic.** A shifted recording still holds kicks, just at a random
  phase of the 411-ms cycle. A surrogate whose shifts happen to share a phase partly
  realigns the events. Each surrogate's phase coherence (1 = all recordings shifted by
  the same phase) is stored in `__shift_null.npz`, and the mean is in the figure
  title.
- **For Placebo − Psilocybin it tests locking, not the condition.** Under the shift
  null both maps lose their alignment, so `onset_contrast` beating it means the
  difference is event-locked. Whether the conditions really differ is the
  condition-swap null's question (below).

`shift_null_isc.png`, `shift_null_contrast.png` and `shift_null_snr.png` hold one
metric family each. Each row is one analysis (onset, whole recording), with the
conditions and their pooled `joined` side by side on a shared x-axis.

## The condition-swap null

The question is whether Placebo and Psilocybin differ, not whether either is locked.
On a paired cohort with both conditions (`--no_swap_null` skips it), stage 09's
relabelling applies: if the drug changes nothing, a participant's two recordings are
exchangeable, so every pattern of swapped participants is an equally likely labelling.
The condition metrics are recomputed under `--n_swaps` (default 10,000) random
patterns, or under all `2^P` when there are no more than that (CLASSIC's ≤ 13 paired
participants are exact; `--n_swaps 0` enumerates all up to 17). The observed
labelling is row 0, so `p ≥ 1 / M` with M the relabellings; 10,000 resolve p to 1e-4
at a tenth of the cost of the exact 2^17 (~1.5 vs ~20 min per component on
PSYTRANCE).

| Metric | Read |
|---|---|
| `onset_contrast`, `whole_contrast` | the TF energy of the paired Placebo − Psilocybin t, one-sided (larger than the relabellings) |
| `onset_snr_difference`, `whole_snr_difference` | Placebo's SNR energy minus Psilocybin's, two-sided |
| `isc_difference` | Placebo's CorrCA ISC minus Psilocybin's, two-sided |

- The contrast energy is unsigned, so it asks whether the conditions differ in either
  direction. Swapping everyone gives the same energy, so in the exact null every
  value appears twice and the smallest p is `2 / 2^P`.
- The differences are signed, and swapping everyone negates them, so their null is
  symmetric around 0 (exactly in the exact null, nearly in a sampled one). A signed difference with no expected direction is read
  two-sided: `p = mean(|null| ≥ |observed|)`.
- The filter is fixed and the timeline shared, so a relabelling moves each
  participant's maps and recordings between the groups and changes nothing else. The
  map nulls are one matrix product per block of relabellings
  (`swap_map_null`). The ISC null follows exactly from the `(P, P)` inner products of
  the participants' Psilocybin − Placebo recordings (`SwapIsc`).
- No selection happens in this stage (filter, epoch and window are fixed), so,
  unlike stage 09, there is no pick to redo under each relabelling.

`swap_null.png` puts the paired-t energies in the left column and the differences
in the right, one row per analysis (onset, whole recording, ISC). Each panel has its
own x-axis, because the two columns measure different things.

The two variants are separate runs:

- **Placebo-Psilocybin:** `--conditions Placebo Psilocybin --cohort paired`, the
  default. Metrics per condition, pooled, and the contrasts.
- **Placebo only:** `--conditions Placebo --cohort all`. Every valid Placebo
  recording, Placebo metrics only.

## Synchrony

Within a condition every recording shares the music's clock, so the component's
power can be correlated across listeners frame by frame.

- **Over time** (`isc_time.png`, `__isc_time.csv`): CorrCA's ratio, as in
  `isc__<c>`, in each sliding window (`--isc_window_s`, default 10 s;
  `--isc_step_s`, default 1 s), every frequency and frame of the window a sample, per
  condition and pooled. The projected rows come from z-scored channels and are not
  z-scored again, as in the fit. The band is the pointwise 2.5–97.5 % of the same
  shift-null surrogates. Dotted lines mark the PSYTRANCE section boundaries.
- **Over the whole map** (`condition_isc.png`, `__isc*.csv`): `corrca.condition_isc`
  on the `(P, K, F, T)` projection, every frequency and frame counting as samples.
  This is the stage-06b figure, with the paired Wilcoxon of the leave-one-out ISC
  when both conditions run on a paired cohort.
- **Per frequency** (`frequency_isc.png`, `__isc_frequency*.csv`): the same ratio
  at each bin, so it shows where on the frequency axis the shared response sits.

The filters were fitted on different recordings (the ASSR), so this ISC is not
inflated by the fit the way an in-sample CorrCA ISC is.

## Patterns

`topomaps_CC<k>.png` shows four panels side by side:

- the ASSR filter;
- the ASSR forward pattern stored with the fit;
- the component's forward pattern on the music data, one per condition.

The music pattern is `A = R w / (wᵀ R w)`, where `R` is the channel covariance of the
z-scored music power. It is pooled over the recordings of the condition and over
every bin, or the bins in `--pattern_freqs lo:hi`. It is where the filter's output
lives on the scalp during music. A filter is not a topography, but a pattern is
(Haufe et al., 2014). Each panel title gives its correlation with the ASSR pattern.

## Cohort

`--cohort paired` (default) keeps only the participants recorded in both conditions,
so the Psilocybin − Placebo difference map, the contrast metrics and the ISC test are
paired. `--cohort all` reads every recording of each condition; there is then no
contrast and no ISC test. `--conditions Placebo --cohort all` is the Placebo-only
variant.

Every run also reads the paired Placebo − Psilocybin view (`COMPARISON_VIEW`) when the
view asked for is another one: the ASSR filters are fitted on Placebo ASSR data (or
both conditions'), and the comparison shows how the component behaves under
Psilocybin beside it. `--no_comparison` skips it. Every recording either view needs is
projected once (the projection is most of the run time); each view then gets its own
maps, metrics, both nulls, result files (`<view>`: `Placebo_all`,
`Placebo-Psilocybin_paired`) and plot directory. The music is out-of-sample for the
filter in both conditions, so the condition-swap null holds for the comparison.

## Outputs

    results/psilo_music/music_beats_assr_component__<variant>__<spectrum>__pca<N>__<Music>__<view>__<events>__<epoch>
        __values.csv                 # each map's mean over --stimulus_interval, per frequency
        __metrics.csv                # the observed metrics
        __shift_null.csv, __shift_null.npz   # every metric against its null; shifts,
                                             # null draws, phase coherence
        __swap_null.csv, __swap_null.npz     # paired runs: relabellings, null draws
        __isc_time.csv               # ISC over time, with the null band
        __isc.csv, __isc_participants.csv, __isc_tests.csv
        __isc_frequency.csv, __isc_frequency_participants.csv
        __maps.npz                   # onset maps, participants, trial counts,
                                     # filters, ASSR and music patterns
    plots/10-music-beats-assr-component/<Placebo|JoinedSeparate>_<Music>/<spectrum>/<variant>/pca_<N>/
        condition_mean_tf_maps_whole.png   # the whole track (--whole_bin_s bins), sections marked
    plots/10-music-beats-assr-component/<Placebo|JoinedSeparate>_<Music>/<spectrum>/<variant>/pca_<N>/<events>/<epoch>/
        condition_mean_tf_maps_onset.png, participants/onset_*.png,
        shift_null_isc.png, shift_null_contrast.png, shift_null_snr.png,
        swap_null.png, isc_time.png,
        condition_isc.png, frequency_isc.png, topomaps_CC<k>.png

The onset figure's two right-most columns are the stage-00 music PCA baseline
(`PC 1` and the `PCA 3` channel mean; `docs/analyses/00-preprocessing/README.md`),
drawn when its maps for the same piece, view, events and epoch are stored
(`--pca_baseline N`, 0 off).

`<epoch>` is one directory per read-out: for PSYTRANCE `epoch_-205_205ms__centred`,
`epoch_-400_400ms__centred` and `epoch_-50_150ms__baseline_-50_-20ms`; for CLASSIC
`epoch_-400_400ms__centred` and `epoch_-250_530ms__baseline_-250_-50ms`.

## Next steps

Planned, not yet built:

- the binary ASSR-mask reference beside the component;
- the mixes of stage 09 applied to the music;
- a music wavelet store with fewer cycles, for a sharper view of the beats.
