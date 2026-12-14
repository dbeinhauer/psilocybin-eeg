# Stage 09 — component combination

Which combination of the stage-06b CorrCA components best separates Placebo from
Psilocybin?

Each CorrCA filter is scaled to `[-1, 1]` (divided by its largest absolute weight).
Every signed subset of the filters is averaged into one *mixed* filter:

    v_s = Σ_k s_k w_k / ‖s‖₀,    s ∈ {−1, 0, +1}^K   (--signs plus: {0, +1}^K)

`s` and `−s` are the same filter up to sign. K = 3 gives 13 mixes; K = 5 gives 121.
A mix's forward pattern is the same signed mean of the components' patterns.

| Step | Script | Job |
|---|---|---|
| Rank, test and draw the mixes by the 40 Hz value (`snr40`) | `scripts/run_component_combination.py` | `run_component_combination.pbs` |
| Select on the whole TF map, test at 40 Hz (`tf_energy`) | `scripts/run_component_combination.py --criterion tf_energy` | `run_tf_energy.pbs` |
| The continuous-weight ceilings: max Pl − Ps, max Placebo SNR (both criteria) | the same script; `--no_continuous` skips them | either job |
| Every pick compared: 40 Hz / onset energy / whole energy × Placebo SNR / Pl − Ps × binary / single CC / continuous, plus CC 1, each with its joint null | `scripts/run_pick_comparison.py` | `run_pick_comparison.pbs` |

The script has two ranking criteria (`--criterion`).

## `snr40` (default): the 40 Hz value

For each participant, a mix gets one value: the median over trials of the
stimulus-window mean of the baseline-normalised 40 Hz response. Mixes are ranked by
`mean(Placebo − Psilocybin) + λ · mean(Placebo)`. This criterion is specific to the
ASSR.

## `tf_energy`: select on the whole TF map, test at 40 Hz

This criterion separates the selection from the test:
- **Select** the mix that best separates Placebo from Psilocybin on the whole
  stimulus-locked TF map, with no frequency singled out (40 Hz included).
- **Test** whether that mix's 40 Hz response is stronger in Placebo.

All participants are used for both. The test pays for the selection through its null.

### Maps

For each mix, participant and condition, the input is the onset-locked TF map:
- every trial is baseline-normalised to its own pre-stimulus window (z units of that
  recording's pooled baseline SD);
- the median is taken over trials, at every cache frequency;
- the map is cropped to each `--stimulus_intervals` window (default in the job:
  0–0.5 s).

These are the same maps the stage-06b and stage-09 TF figures draw. The K normalised
filters are read once and mixed after the trials are cut. Both steps are linear, so the
order changes nothing; the log reports the agreement with `baseline_tf_map` on a mixed
source.

### Selection: the energy of the Placebo − Psilocybin map

1. Per pixel, take the paired difference `d = Pl − Ps` over participants.
2. Compute a **moderated t**:
   - `t̃ = mean(d) / sqrt((var(d) + s0²) / P)`;
   - `s0²` is the median pixel variance of the same mix's map.

   With 12 participants (11 degrees of freedom), some pixels get a tiny variance by
   chance, and their plain t² explodes. The shrinkage keeps them from deciding the
   ranking.
3. Score: `S = mean over (f, t) of t̃²`.

The mixes are ranked by `S`, with ties broken by lower index.

- **No threshold, strength counts.** A cluster-area score depends on two thresholds
  (cluster-forming p and alpha). It jumps from 0 to large when a cluster just crosses
  significance, ignores strength, and ties many mixes at 0. `S` changes smoothly with
  the data, so the picks are more stable.
- **Frequency is one continuous axis.** Every frequency row weighs the same. The cache
  grid is linear (1–50 Hz in 50 bins), so 30–50 Hz holds about 40% of the rows and
  carries that share of the score. This is a deliberate choice, not a correction for
  bands.
- **Unsigned.** A difference in either direction counts as separation, so `s` and
  `−s` score the same. Only the canonical half of the mixes is ranked.
- **Broad over narrow.** The map's pixels are correlated (σ_t ≈ 80 ms, σ_f ≈ 2 Hz), so
  a broad effect covers more of them than a narrow 40 Hz line. The frequency profile
  `E(m, f) = mean over t of t̃²` shows where each mix's energy sits.

### Test: Placebo > Psilocybin at 40 Hz

The tested value is the per-participant `snr40` value of the same mix:
- the median over trials of the stimulus-window mean of the baseline-normalised
  40 Hz response;
- one test per `--halfwidths` selection (40 Hz bin, 35–45 Hz).

1. **Orientation.** The selection is unsigned, so the pick's sign is arbitrary. Each
   mix is flipped so that its pooled response, `mean_p (Pl_p + Ps_p)/2`, is positive:
   the mix shows the ASSR as an increase, and "stronger in Placebo" means something.
   - Swapping a participant's conditions leaves the pooled response unchanged, so the
     orientation is blind to the labels and the one-sided test stays exact.
   - Orienting by the sign of the difference would quietly make the test two-sided.
   - A pick whose pooled response has |t| < 2 is flagged in the log: its orientation
     rests on little.
2. **Statistic.** The one-sided paired t of the oriented Placebo − Psilocybin.
3. **Joint null.** For each of the 2^P condition relabellings (all enumerated; 4096
   at P = 12):
   - redo the whole TF selection;
   - orient that relabelling's pick;
   - read its 40 Hz t under the same relabelling.

   The p is the share of relabellings whose pick reaches the observed t. It pays for
   the selection however strongly the TF map and the 40 Hz value are correlated,
   including through the 40 Hz rows inside the map.
4. **Rank r.** Each of the top `--draw_top` mixes (default 5) gets the same p against
   the 40 Hz t of each relabelling's rank-r pick (`p_joint` in `__top.csv`).
5. **Leave one participant out.** Rank without each participant, then read the held-out
   participant's oriented 40 Hz difference through that pick. The orientation comes
   from the other participants. The Wilcoxon of the P held-out values, and how often
   each mix is picked, show how stable the pick is. They are descriptive; the joint p
   is the test.

### What it claims, and the caveats

- **A small joint p** means that the mix chosen for separating the conditions on the
  whole map also has a stronger 40 Hz response in Placebo, beyond what choosing on
  noise would give. It is a claim about the selection procedure on these
  participants, not about how far the specific mix generalises.
- **When the pick is driven by 40 Hz.** If the winner's frequency profile is
  concentrated at 40 Hz, the "whole map" selection was in effect a 40 Hz selection.
  The p stays valid, but the selection was not general. `mix_landscape` (every mix's
  `S` against its 40 Hz t) shows whether high-energy mixes are also high-40 Hz mixes.
  `mix_landscape_snr40` draws every mix on the `snr40` axes (mean Placebo 40 Hz
  value against mean Placebo − Psilocybin at 40 Hz, both signs when `--signs both`),
  with the TF pick, oriented by its pooled response, starred beside the mixes the
  40 Hz score itself would pick at each `--lambdas`. The log gives the TF pick's
  rank on that score.
- **Baseline-SD units.** Each recording is scaled by its own pre-stimulus SD. If
  psilocybin changes pre-stimulus variability, Placebo − Psilocybin can differ when
  the evoked response does not.
- **Low frequencies and window edges.** Below about 4 Hz the wavelet has fewer than two
  cycles, and a 0.5 s window cannot resolve those rows. With about ±80 ms of
  smearing, the start of the window mixes with the baseline; `--baseline=-0.3:-0.05`
  and a 0.2–0.5 s window limit that.
- **Label-dependent fits.** The null is exact for the label-blind stores (`tracks`,
  `separate`). `placebo_fit`, `placebo_fit_all` and `psilocybin_fit` saw the labels
  when they were fitted, so for them it is approximate, and the fitted condition is
  favoured by construction. `placebo_fit_all`'s filters were fitted on every valid
  Placebo recording (15, the 3 without a Psilocybin pair included); stage 09 reads
  it, like every store, on the participants with both conditions.
- **Search space.** Only directions CorrCA found reliable across participants are
  searched, and per-trial baselines remove tonic differences. Both are by design.

### Picking with no stimulus information (`--selection_span whole`)

`run_tf_energy_whole.pbs` asks how far the pick depends on knowing where the stimuli
are. The selection map is built differently, and everything after it stays the same.

- **Map.** Each mix's whole-recording TF map, z-scored along time per recording (the
  input the CorrCA fit was handed), averaged in `--whole_bin_s` bins (default 0.1 s,
  1,880 bins over 188 s). There are no onsets, no trials and no baseline.
- **Pixel-wise contrast.** Both conditions play the same stimulus sequence on one
  timeline, so Placebo − Psilocybin is taken bin by bin. The script warns if the two
  onset files differ. The common timeline is the one piece of stimulus knowledge
  left: it came from the alignment in preprocessing.
- **One pick.** S is the same mean `t̃²`, over every frequency row and every bin of the
  recording; inter-stimulus gaps weigh as much as stimuli. The ranking and its null
  are computed once and reused by every `--stimulus_intervals` test window.
- **Test.** The 40 Hz test, orientation, joint null and leave-one-out are unchanged,
  so `p_joint` is still exact and the two spans compare row for row.

How to read it next to the onset run:
- If the same mix wins, the pick does not need the stimulus timing.
- If a different mix wins, `frequency_profiles` and `t_maps` show what the
  whole-recording contrast was tracking instead (for example a broad, tonic difference
  that per-trial baselines remove).
- Time z-scoring removes each recording's mean but keeps slow drifts. A tonic
  difference that changes over the recording shows up as long horizontal bands in
  `t_maps`.

Outputs are named `component_combination_tf_energy_whole__*` and drawn under
`tf_energy_whole/`. The npz holds the ranking once, under `whole` (`score__whole`,
`t_top__whole`, ...), with `times__whole` the bin centres in seconds.

### Outputs

    results/<experiment>/component_combination_tf_energy__<variant>__<band>__pca<N>.csv
        # every mix x window: members, S, rank; per 40 Hz selection its oriented
        # members, pooled response, Pl − Ps and t
    ...__top.csv    # per selection x window, the top mixes: S, pooled response,
                    # Pl − Ps, t, in-sample Wilcoxon, rank-r joint p, LOO picks
    ...__best.csv   # the winner of each, plus the leave-one-out Wilcoxon
    ...npz          # S, frequency profiles, top t maps, the relabellings, each
                    # relabelling's top mixes, the 40 Hz null t, LOO picks
    plots/09-component-combination/<Join>_<Music>/<spectrum>/<variant>/pca_<N>/
        [<baseline>/]tf_energy/<selection>/<window>/{frequency_profiles, t_maps,
            mix_landscape, mix_landscape_snr40, paired_values, selection_null,
            leave_one_out, mix_membership, trial_course_by_{source,participant},
            mixed_{filter,pattern}_topomap, condition_mean_tf_maps{,_onset}}.png

The notebook `notebooks/09-component-combination/tf_energy_selection.ipynb` runs the
same code on a few participants, to pick the parameters.

## The continuous-weight ceiling

The binary mixes are `(3^K − 1)/2` directions in the K-dimensional space of weightings.
How much better could *any* weighting of the same components do? Both criteria search
`c ∈ [−1, 1]^K`, per 40 Hz selection and window, for two separate optima
(`--continuous_objectives`; `--no_continuous` skips both):

- **`separation`**: the largest `mean(Pl − Ps)`;
- **`snr`**: the largest `mean(Pl)`, the Placebo 40 Hz response alone.

They are the two ends of the `snr40` score `mean(Pl − Ps) + λ · mean(Pl)`, at `λ = 0`
and as `λ → ∞`. Neither depends on `--lambdas`. Each is compared with the best binary
mix of the same objective.

**Same subspace for every basis.** With K = `n_pca` components, CorrCA's filters span
exactly the leading `n_pca` PCA directions of `R_w` (`W = U Λ^(−1/2) V`, `V` a full
rotation). Any weighting of the CorrCA filters is a weighting of the PCA components and
back, so the ceiling depends on `n_pca` only, not on CorrCA. CorrCA's basis matters for
the binary mixes, and with `--max_components` below `n_pca`.

### Exact values from per-trial statistics

A weighting reads trial `n` of participant `p` as `cᵀ x_pn(t)`. The value subtracts each
trial's own baseline mean, divides by the baseline SD pooled over the recording's trials,
and takes the median over trials of the window mean:

    value_p(c) = median_n (cᵀ d_pn) / sqrt(cᵀ Σ_p c)

- `d_pn` (K values): the window mean minus the baseline mean of trial `n`, per
  component;
- `Σ_p` (K × K): the baseline covariance of the components, averaged over trials.

Both come from one extra cache pass over the K normalised filters. After that, any `c`
costs a matrix product and a median, with no further reads. The log compares these
values with the cache pass for the enumerated mixes, and for the drawn continuous mix
with its second read.

The value does not change with the scale of `c`, so the box `[−1, 1]^K` only fixes the
reported scale (the largest `|c_k|` is 1). The search runs over directions:
1. every sign vector (both signs) and 2,000 random directions are scored;
2. the best 8 are refined by Nelder–Mead.

Every sign vector is a candidate, so the optimum never scores below the best binary mix.
The problem is non-convex (a sum of ratios, a median over trials): the result is the
best found, not a proven global maximum.

### How to read it

- **An in-sample ceiling, not a test.** The weights are chosen and scored on the same
  participants, with K free parameters on 12 participants. The gap between a diamond
  and the binary pick of its objective is an upper bound on what the binary
  restriction costs, and most of it may be fitted noise.
- **Leave one out** (with the null on). The weights are optimised without each
  participant, then that participant's objective value (Pl − Ps, or Pl) is read
  through them. The binary pick goes through the same procedure. `loo_mean` against
  `binary_loo_mean` shows whether the continuous gain survives out of sample. The
  Wilcoxons test Pl − Ps in the stage's direction, and the Placebo value for > 0.
- **The two optima together.** If the `separation` and `snr` diamonds sit close, the
  direction that separates the conditions is the one carrying the ASSR. If they sit
  apart, the separating direction is not where the response is strongest.
- **`cosine_to_binary`**: the cosine between the continuous weights and the best binary
  mix's direction. Near 1, the binary mix was already close to the optimum direction.
- **Selection on 40 Hz.** The ceiling optimises the tested 40 Hz quantity directly. It
  describes what the components allow; it is not a replacement for the `tf_energy`
  pick and its joint p.

### Outputs

    results/<experiment>/component_combination_continuous__<variant>__<band>__pca<N>.csv
        # per selection x window x objective: the weights (w_CC k), members, score
        # (the objective's value), separation, Placebo / Psilocybin means, in-sample
        # Wilcoxon; the best binary mix of the objective, its score, the gain and
        # cosine; held-out means and Wilcoxons of both
    .../<selection>/<window>/
        mix_landscape.png (snr40) or mix_landscape_snr40.png (tf_energy)
            # the two continuous optima as diamonds
        continuous__{separation,snr}__{mix_membership,
            trial_course_by_{source,participant}, mixed_{filter,pattern}_topomap,
            condition_mean_tf_maps{,_onset}}.png
            # each continuous optimum beside the best binary mix of its objective

## Comparing every pick (`run_pick_comparison.py`)

The aim: find the weighting of the CorrCA components that best captures the Placebo
40 Hz response. A clear Placebo − Psilocybin difference is a welcome extra. The script
makes every kind of pick from one store and tests them all the same way, so they can
be compared directly. Job: `run_pick_comparison.pbs`; notebook:
`pick_comparison.ipynb`.

### The procedures

Each pick is one weighting `c` of the K normalised filters, made by one procedure:

| | `separation` (Placebo − Psilocybin) | `snr` (Placebo alone) |
|---|---|---|
| **`40hz`** (per 40 Hz selection and window) | max mean(Pl − Ps) of the 40 Hz value | max mean(Pl) of the 40 Hz value |
| **`onset`** (per window) | max energy of the paired t map | max energy of the one-sample Placebo t map |
| **`whole`** (once) | the same, on the whole recording's binned map | the same |

Each is made three ways: **binary** (the best sign vector), **single** (the best one
component, `±e_k` on the 40 Hz value, `e_k` on a map) and **continuous** (the best
direction in `[−1, 1]^K`). Beside them, **CC 1** (`fixed__cc1`) is read with no
selection at all: the component CorrCA ranks first, the reference every selection has
to beat. That gives 19 picks per test cell.

- **Single components.** The 40 Hz single picks are "the CC with the largest Placebo
  value" and "the CC with the largest Pl − Ps". They are redone under every
  relabelling like the others, so their p pays for choosing among K (or 2K signed)
  components, much less than a binary pick pays for its `(3^K − 1) / 2` mixes.
- **CC 1** makes no choice, so its nulls keep the pick fixed. CorrCA leaves a
  component's sign arbitrary, so CC 1 is oriented like an energy pick, by its pooled
  40 Hz response under each relabelling. Its `criterion_score` is empty.

- **The 40 Hz value** is the stage's tested quantity: the median over trials of the
  stimulus-window mean (`TrialStatistics`, exact for any `c`).
- **Onset maps are trial means.** Each trial is baseline-normalised as before (own
  baseline mean, baseline SD pooled over the recording's trials), but the map is the
  *mean* over trials, not the median of `tf_energy`. With the mean, any weighting's map
  is exact from two statistics per recording: the trial mean of each baseline-subtracted
  component sample, and the baseline covariance per frequency (`MapStatistics`). So a
  map costs about a millisecond, and the continuous search and its null become
  affordable. The binary mixes are scored on the same mean maps, so binary and
  continuous compare on one scale. They are *not* the median maps of the `tf_energy`
  criterion above, whose results stay as they are.
- **The SNR energy** is the mean, over the map's pixels, of the squared moderated
  one-sample t of the Placebo map against 0 (no change from the trial's own baseline).
  Like the separation energy it weighs every frequency row equally and is unsigned, so
  an induced decrease counts as response too.
- **On the whole recording** the maps are time-z-scored and binned (`--whole_bin_s`,
  0.2 s in the job). With no baseline, a pixel's one-sample t measures a deviation from
  the recording's mean that is consistent across participants at that moment of the
  shared timeline: stimulus-locked power changes, found without the onsets.
- **The continuous search** is one fixed procedure: the binary mixes plus
  `--search_random` random directions (the same in every relabelling) are screened,
  and the best `--search_refine` are refined by Nelder–Mead. Its result never scores
  below the binary pick.

### The tests: Placebo SNR and Placebo > Psilocybin at 40 Hz, for every pick

Every pick, whatever it was picked on, gets both tests (`--nulls`, both by default),
per 40 Hz selection and window, one-sided.

| | SNR (`snr`) | separation (`separation`) |
|---|---|---|
| question | does the pick capture a Placebo 40 Hz response? | does it separate Placebo from Psilocybin? |
| statistic | one-sample t of the Placebo value (`placebo40_t`) | paired t of Pl − Ps (`t40`) |
| relabelling | negate some participants' Placebo; Psilocybin kept | swap some participants' conditions |
| p | `p_joint_snr` | `p_joint` |
| figure | `null_distributions_snr.png` | `null_distributions.png` |

- **Why a sign flip for SNR.** With no stimulus-locked response, a participant's
  Placebo contrast (window minus baseline) is as likely negative as positive; the
  baseline SD it is divided by does not change sign. Negating a participant's Placebo
  is the one-sample analogue of swapping their conditions. Psilocybin is left as it
  is, so a procedure that also reads Psilocybin (the separation criterion) is redone
  on the real Psilocybin data.
- **Joint null.** Under each null, for every relabelling (all 4,096 at P = 12), every
  procedure is redone (continuous searches included), and the new pick's t is read
  under the same relabelling. The p is the share of relabellings that reach the
  observed t, so every pick pays for its own selection. This matters most for SNR:
  a mix picked for the largest Placebo value has an inflated in-sample
  `placebo40_t` even in noise, and `placebo40_wilcoxon_p` ignores that.
- **Orientation.** A 40 Hz criterion sets the pick's sign. An energy does not, so an
  energy pick is oriented by its pooled 40 Hz response (Placebo + Psilocybin), as
  relabelled: a swap leaves it unchanged, a sign flip may not.
- **Picking on Placebo alone favours Pl > Ps.** A mix chosen for a high Placebo value
  also tends to show Placebo > Psilocybin by chance. The separation null corrects
  this: a relabelling changes which recording counts as Placebo, and the pick is
  redone on it.
- **Leave one out:** each participant's 40 Hz Placebo value and Pl − Ps through the
  pick made without them (an energy pick oriented by the others' pooled response),
  with one-sided Wilcoxons (`loo_placebo40_wilcoxon_p`, `loo_wilcoxon_p`). This shows
  how much of each pick's advantage is fitted to the sample.

### How to read it

- **An in-sample ceiling, not a test.** The weights are chosen and scored on the same
  participants, with K free parameters on 12 participants. The gap between a diamond
  and the binary pick of its objective is an upper bound on what the binary
  restriction costs, and most of it may be fitted noise.
- **Leave one out** (with the null on). The weights are optimised without each
  participant, then that participant's objective value (Pl − Ps, or Pl) is read
  through them. The binary pick goes through the same procedure. `loo_mean` against
  `binary_loo_mean` shows whether the continuous gain survives out of sample. The
  Wilcoxons test Pl − Ps in the stage's direction, and the Placebo value for > 0.
- **The two optima together.** If the `separation` and `snr` diamonds sit close, the
  direction that separates the conditions is the one carrying the ASSR. If they sit
  apart, the separating direction is not where the response is strongest.
- **`cosine_to_binary`**: the cosine between the continuous weights and the best binary
  mix's direction. Near 1, the binary mix was already close to the optimum direction.
- **Selection on 40 Hz.** The ceiling optimises the tested 40 Hz quantity directly. It
  describes what the components allow; it is not a replacement for the `tf_energy`
  pick and its joint p.

### Outputs

    results/<experiment>/component_combination_continuous__<variant>__<band>__pca<N>.csv
        # per selection x window x objective: the weights (w_CC k), members, score
        # (the objective's value), separation, Placebo / Psilocybin means, in-sample
        # Wilcoxon; the best binary mix of the objective, its score, the gain and
        # cosine; held-out means and Wilcoxons of both
    .../<selection>/<window>/
        mix_landscape.png (snr40) or mix_landscape_snr40.png (tf_energy)
            # the two continuous optima as diamonds
        continuous__{separation,snr}__{mix_membership,
            trial_course_by_{source,participant}, mixed_{filter,pattern}_topomap,
            condition_mean_tf_maps{,_onset}}.png
            # each continuous optimum beside the best binary mix of its objective

## Comparing every pick (`run_pick_comparison.py`)

The aim: find the weighting of the CorrCA components that best captures the Placebo
40 Hz response. A clear Placebo − Psilocybin difference is a welcome extra. The script
makes every kind of pick from one store and tests them all the same way, so they can
be compared directly. Job: `run_pick_comparison.pbs`; notebook:
`pick_comparison.ipynb`.

### The procedures

Each pick is one weighting `c` of the K normalised filters, made by one procedure:

| | `separation` (Placebo − Psilocybin) | `snr` (Placebo alone) |
|---|---|---|
| **`40hz`** (per 40 Hz selection and window) | max mean(Pl − Ps) of the 40 Hz value | max mean(Pl) of the 40 Hz value |
| **`onset`** (per window) | max energy of the paired t map | max energy of the one-sample Placebo t map |
| **`whole`** (once) | the same, on the whole recording's binned map | the same |

Each is made two ways: **binary** (the best sign vector) and **continuous** (the best
direction in `[−1, 1]^K`). That gives 12 picks per test cell.

- **The 40 Hz value** is the stage's tested quantity: the median over trials of the
  stimulus-window mean (`TrialStatistics`, exact for any `c`).
- **Onset maps are trial means.** Each trial is baseline-normalised as before (own
  baseline mean, baseline SD pooled over the recording's trials), but the map is the
  *mean* over trials, not the median of `tf_energy`. With the mean, any weighting's map
  is exact from two statistics per recording: the trial mean of each baseline-subtracted
  component sample, and the baseline covariance per frequency (`MapStatistics`). So a
  map costs about a millisecond, and the continuous search and its null become
  affordable. The binary mixes are scored on the same mean maps, so binary and
  continuous compare on one scale. They are *not* the median maps of the `tf_energy`
  criterion above, whose results stay as they are.
- **The SNR energy** is the mean, over the map's pixels, of the squared moderated
  one-sample t of the Placebo map against 0 (no change from the trial's own baseline).
  Like the separation energy it weighs every frequency row equally and is unsigned, so
  an induced decrease counts as response too.
- **On the whole recording** the maps are time-z-scored and binned (`--whole_bin_s`,
  0.2 s in the job). With no baseline, a pixel's one-sample t measures a deviation from
  the recording's mean that is consistent across participants at that moment of the
  shared timeline: stimulus-locked power changes, found without the onsets.
- **The continuous search** is one fixed procedure: the binary mixes plus
  `--search_random` random directions (the same in every relabelling) are screened,
  and the best `--search_refine` are refined by Nelder–Mead. Its result never scores
  below the binary pick.

### The test: Placebo > Psilocybin at 40 Hz, for every pick

- **Statistic:** the one-sided paired t of the pick's 40 Hz Pl − Ps, per 40 Hz
  selection and window.
- **Orientation:** a 40 Hz criterion sets the pick's sign. An energy does not, so an
  energy pick is oriented by its pooled 40 Hz response, which no relabelling changes.
- **Joint null:** for every condition relabelling (all 4,096 at P = 12), the procedure
  is redone (continuous searches included), and the new pick's t is read under the
  same relabelling. `p_joint` is the share of relabellings that reach the observed t.
  Every pick pays for its own selection.
- **Picking on Placebo alone favours Pl > Ps.** A mix chosen for a high Placebo value
  also tends to show Placebo > Psilocybin by chance, so its in-sample Wilcoxon is
  optimistic. The null corrects this: a relabelling changes which recording counts as
  Placebo, and the pick is redone on it.
- **Leave one out:** each participant's 40 Hz Placebo value and Pl − Ps through the
  pick made without them (an energy pick oriented by the others' pooled response).
  This shows how much of each pick's advantage is fitted to the sample. The Placebo
  response itself has no relabelling null; `placebo40_t` and its held-out value
  describe it.

### How to read it

- **`pick_comparison.png`**, per test cell. For each pick, two pairs of panels:
  - its mean Placebo 40 Hz value, in sample (filled) and held out (open), and its
    `p_joint_snr`;
  - its Pl − Ps, the same way, and its `p_joint`.

  The goal is the pick with the highest *held-out* Placebo value and a small
  `p_joint_snr`. Among similar ones, prefer the one whose Pl − Ps holds out and has a
  small `p_joint`.
- **`landscape_40hz.png`**: every binary mix on the 40 Hz axes with every pick
  (stars: binary picks; diamonds: continuous). **`landscape_energy_{onset,whole}.png`**:
  the same on the two energies. When the SNR and separation picks sit close, the
  direction carrying the response is also the one that separates the conditions.
- **`<space>__t_maps_{separation,snr}.png`**: the space's picks on the window's onset
  map, showing where on the frequency axis each pick's response or difference sits.
- **`cosine_to_binary`**: how close each continuous pick is to the binary pick of the
  same procedure.
- **The basis.** The continuous picks depend only on `n_pca` (CorrCA spans the
  leading PCA subspace); the binary picks depend on CorrCA's basis. Comparing stores at
  several `N_PCA` shows what each added dimension buys.

### Cost

Per relabelling, one core takes about 70 s at K = 5 with one window and two 40 Hz
selections. About 60 s of that is the two continuous whole-recording searches, about
10 s the onset ones, and about 1 s the 40 Hz ones; the binary picks are nearly free.
All 4,096 relabellings take about 80 core-hours **per null**, so both nulls double
it. `--spaces 40hz onset` brings it to about 12 s per relabelling, `--nulls snr` runs
one test only, and `--n_permutations` draws a Monte Carlo subset instead. On the job's
8 cores, the per-space jobs fit 4 h with all relabellings for `40hz`, 2,000 for
`onset` and 500 for `whole`.

Each space can run as its own job (`--spaces whole`): when `--spaces` is not all
three, the outputs carry a `__<spaces>` suffix and a `<spaces>/` plot level, so the
jobs write beside each other. Every procedure is tested against its own null, and
every job builds both maps and scores each pick's energy on both, so the per-space
tables have the same columns and can simply be concatenated.

### Outputs

    results/<experiment>/pick_comparison__<variant>__<band>__pca<N>[__<spaces>].csv
        # per selection x window x procedure: the weights (w_CC k), members, the
        # criterion's value; 40 Hz Placebo (mean, t, Wilcoxon), Psilocybin, Pl − Ps,
        # t40, in-sample Wilcoxon, p_joint, p_joint_snr; both energies on the onset and the whole
        # map; the held-out Placebo and Pl − Ps with their Wilcoxons;
        # cosine_to_binary
    ...npz  # the relabellings, every procedure's pick under each null
            # (picks__<null>), the tested t nulls (t_null__*, t_null_snr__*), the
            # leave-one-out picks and held-out differences
    plots/09-component-combination/<Join>_<Music>/<spectrum>/<variant>/pca_<N>/
        [<baseline>/]pick_comparison/[<spaces>/]<selection>/<window>/
            pick_comparison, null_distributions{,_snr}, landscape_40hz,
            landscape_energy_{onset,whole}, <space>__t_maps_{separation,snr},
            <space>__{mix_membership, trial_course_by_{source,participant},
            mixed_{filter,pattern}_topomap, condition_mean_tf_maps{,_onset}}.png
