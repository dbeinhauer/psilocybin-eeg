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
  `separate`). `placebo_fit` and `psilocybin_fit` saw the labels when they were
  fitted, so for them it is approximate, and Placebo is favoured by construction.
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
