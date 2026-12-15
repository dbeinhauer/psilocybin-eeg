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

Around each event a `[-pre_s, post_s)` trial is cut (0.2 s and 0.4 s by default). Each
trial is normalised the stage-06b way (`assr_trials.baseline_normalise`): its own
pre-event mean is subtracted and it is divided by the pre-event SD pooled over the
recording's trials. The median over trials is kept. The map is in units of the
pre-event SD.

### Caveat: a periodic event has no silent baseline

The kicks come every ~411 ms. With the default epoch, the pre-event window
(−0.2…0 s) is the second half of the previous kick's response. So the map shows how
the component's power moves *within one beat cycle*, relative to its late phase. It
is not a response measured over silence, as the ASSR's is. The same holds for any
event spacing shorter than about `pre_s + post_s`.

Overlapping trials are allowed: each kick is its own trial, even when its window
reaches into the next kick's. `--baseline=-0.2:-0.15` moves the reference to the
earliest part of the window. Classical beats are expressively timed, so their cycle
smears out across trials.

The wavelet time resolution matters too: a 5-cycle wavelet at 10 Hz spans ~0.5 s,
longer than one kick period. Low-frequency rows of the map are smoothed across
several beats. At 40 Hz the wavelet spans ~0.1 s.

## Synchrony

Within a condition every recording shares the music's clock, so the component's
power can be correlated across listeners frame by frame.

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
so the Psilocybin − Placebo difference map and the ISC test are paired. `--cohort
all` reads every recording of each condition. The difference map is then a difference
of group means, and no ISC test is run. `--conditions Placebo` runs Placebo alone.

## Outputs

    results/psilo_music/music_beats_assr_component__<variant>__<spectrum>__pca<N>__<Music>__<events>[__<baseline>]
        __values.csv                 # each map's mean over --stimulus_interval, per frequency
        __isc.csv, __isc_participants.csv, __isc_tests.csv
        __isc_frequency.csv, __isc_frequency_participants.csv
        __maps.npz                   # onset maps, participants, trial counts,
                                     # filters, ASSR and music patterns
    plots/10-music-beats-assr-component/<Placebo|JoinedSeparate>_<Music>/<spectrum>/<variant>/pca_<N>/<events>/[<baseline>/]
        condition_mean_tf_maps_onset.png, participants/onset_*.png,
        condition_isc.png, frequency_isc.png, topomaps_CC<k>.png

## Next steps

Planned, not yet built:

- tests of the event-locked response at 40 Hz (Placebo > 0, Placebo vs Psilocybin);
- the binary ASSR-mask reference beside the component;
- the mixes of stage 09 applied to the music;
- an event-shuffled null: random frames in place of the events.
