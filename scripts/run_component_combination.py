"""
Stage 09 — the best equal-weight mix of decomposition components for the 40 Hz ASSR.

A stage-06b CorrCA store holds ``K`` shared spatial filters, each read on its own by
the SNR grid. Here every filter is scaled to ``[-1, 1]`` (divided by its largest
absolute weight) and every signed subset of them is averaged into one mixed filter::

    v_s = Σ_k s_k w_k / ‖s‖₀,    s ∈ {−1, 0, +1}^K   (--signs plus: {0, +1}^K)

Every mix is read exactly like a grid row — per participant, the median over trials of
the stimulus-window mean of the baseline-normalised 40 Hz response
(``assr_variants.replicate_snr_values``, one cache pass per recording for all mixes) —
and ranked by::

    score = mean_p (Placebo_p − Psilocybin_p) + λ · mean_p Placebo_p      (--lambdas)

``λ = 0`` is the pure condition separation. ``s`` and ``−s`` give the negated filter
and the negated values, so only half of the signed mixes are read.

**The pick is made on the same participants it is tested on**, so the winner's plain
Wilcoxon is optimistic. Two checks come from the value table alone (``--no_null``
skips them):

* the exact selection-aware null: the two conditions swapped within every subset of
  participants (``2^P`` relabellings), the best mix picked again each time;
* leave-one-participant-out: the mix picked without each participant, that
  participant read through it, then the Wilcoxon of the ``P`` held-out differences.

The swap null is exact only when the filters did not see the condition labels: the
time- and subject-axis joins. ``placebo_fit`` / ``psilocybin_fit`` get a warning.

**Drawn for each grid cell and λ, its top ``--draw_top`` mixes** (default 3; the
stage-06b plotters), each titled ``Mix r: <combination>`` (``r`` its rank there): the
trial courses (time-resolved SNR) per source and per participant beside the binary
``ASSR-mask (full)`` reference (read as the 06b grid reads it), the filter and
forward-pattern topomaps, and the onset-averaged and whole-recording TF maps. A mixed
forward pattern is the same signed mean of the components' patterns: CorrCA's filters
are whitened (``Wᵀ R_w W = I``), so ``A = R_w W`` is linear in the filter.

Consistency: every single component (``s = e_k``) is compared with the store's SNR grid
(``assr_snr_grid__*__values.npz``, ``full`` rows) when that file exists, and the
drawn mixes' values from the second pass with the first. Both are logged.

Outputs::

    results/<experiment>/component_combination__<variant>__<spectrum>__pca<N>.csv
        # every mix x grid cell x λ: members, separation, snr_placebo, score, rank
    results/<experiment>/component_combination__<variant>__<spectrum>__pca<N>__best.csv
        # per grid cell x λ: the best mix, its Wilcoxon, swap-null and LOO p-values
    results/<experiment>/component_combination__<variant>__<spectrum>__pca<N>.npz
        # sign vectors, values, drawn filters / patterns, null draws, LOO picks
    plots/09-component-combination/<Join>_<Music>/<spectrum>/<variant>/pca_<N>/
        [<baseline>/]<selection>/<window>/
            mix_landscape.png, selection_null__lambda_<λ>.png,
            leave_one_out__lambda_<λ>.png,
            lambda_<λ>__mix_membership.png,
            lambda_<λ>__trial_course_by_{source,participant}.png,
            lambda_<λ>__mixed_{filter,pattern}_topomap.png,
            lambda_<λ>__condition_mean_tf_maps{,_onset}.png, participants/

Examples::

    python scripts/run_component_combination.py --runs tracks --n_pca 5

    python scripts/run_component_combination.py --runs tracks separate \\
        --lambdas 0 0.5 1 --signs plus --halfwidths 0 5 \\
        --stimulus_intervals 0:0.5 0.2:0.5
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless: no display on a compute node

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent.parent))

from scripts.analysis_common import CORRCA_LOG_OF  # noqa: E402
from scripts.run_assr_snr_grid import (  # noqa: E402
    _cache_frequency_grid,
    _load_onsets,
    _stimulus_interval,
)
from scripts.run_corrca_snr_grid import (  # noqa: E402
    _STORE_CONDITIONS,
    _baseline_interval,
    _draw_onset_tf_maps,
    _stimulus_window,
    baseline_label,
    baseline_window,
    corrca_operators,
)
from src.analysis import assr_trials as at  # noqa: E402
from src.analysis import component_combination as cc  # noqa: E402
from src.analysis import iva_quality  # noqa: E402
from src.analysis.assr_variants import (  # noqa: E402
    project_condition,
    replicate_snr_values,
)
from src.analysis.iva_condition_comparison import (  # noqa: E402
    stack_conditions_on_subject_axis,
)
from src.definitions.constants import AssrEpoch, ProjectPaths  # noqa: E402
from src.definitions.fields import (  # noqa: E402
    REAL_CONDITIONS,
    ConditionVariants,
    CoordinateSystems,
    ExperimentNames,
    IvaVariants,
    MusicTypeVariants,
    SpectrumTypeVariants,
)
from src.io.iva_store import load_iva_components  # noqa: E402
from src.io.loading import (  # noqa: E402
    assr_electrode_mask,
    load_snr_values,
)
from src.io.loading import (  # noqa: E402
    concatenated_dir as _concatenated_dir,
)
from src.io.saving import save_npz_atomic  # noqa: E402
from src.io.wavelet_store import find_wavelet_set, wavelet_label_dir  # noqa: E402
from src.visualization import component_combination_plots as ccp  # noqa: E402
from src.visualization.assr_snr_plots import (  # noqa: E402
    plot_courses,
    plot_participant_courses,
)
from src.visualization.corrca_plots import (  # noqa: E402
    COMPONENT_PREFIX,
    plot_shared_topomaps,
)
from src.visualization.iva_condition_plots import (  # noqa: E402
    plot_condition_mean_tf_maps,
)

_logger = logging.getLogger(__name__)

STAGE = "09-component-combination"
#: ``--runs`` entry -> the raw-power stage-06b store it reads (the PBS jobs' names).
RUNS = {
    "tracks": IvaVariants.CORRCA_CHANNEL_JOINED_TRACKS,
    "separate": IvaVariants.CORRCA_CHANNEL_JOINED_SEPARATE,
    "placebo_fit": IvaVariants.CORRCA_CHANNEL_PLACEBO_FIT,
    "psilocybin_fit": IvaVariants.CORRCA_CHANNEL_PSILOCYBIN_FIT,
}
#: Fits whose filters saw only one condition: the swap null is not exact for them.
_LABEL_DEPENDENT = {
    IvaVariants.CORRCA_CHANNEL_PLACEBO_FIT,
    IvaVariants.CORRCA_CHANNEL_PSILOCYBIN_FIT,
}
MIX_PREFIX = "Mix"
#: Above this many mixes the cache read gets slow; --max_components cuts it down.
MAX_MIXES = 100_000


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Stage 09: the best equal-weight mix of CorrCA components for the "
        "40 Hz Placebo/Psilocybin contrast.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    stored = parser.add_argument_group("the stored decomposition to read")
    stored.add_argument("--experiment", default=ExperimentNames.ASSR.value)
    stored.add_argument(
        "--runs",
        nargs="+",
        default=["tracks"],
        choices=list(RUNS),
        help="Stage-06b runs whose full-montage store is read, one after another.",
    )
    stored.add_argument(
        "--log_power",
        action="store_true",
        help="Read each run's log-power twin store ('*_log') instead.",
    )
    stored.add_argument("--music_type", default=MusicTypeVariants.ASSR.value)
    stored.add_argument(
        "--band", default=None, help="Band token of the store, e.g. 30-50hz."
    )
    stored.add_argument("--n_pca", type=int, default=5)
    stored.add_argument("--store_dir", type=Path, default=None)
    stored.add_argument(
        "--max_components",
        type=int,
        default=None,
        help="Mix only the leading this many components (CorrCA: by ISC).",
    )

    data = parser.add_argument_group("the wavelet cache and the cohort")
    data.add_argument("--wavelet_data_dir", type=Path, default=None)
    data.add_argument("--concat_dir", type=Path, default=None)
    data.add_argument(
        "--coordinate_system", default=CoordinateSystems.HYDROGEL_257_NO_FIDUCIALS.value
    )
    data.add_argument("--mask_sum", action="store_true")
    data.add_argument("--lenient_mask", action="store_true")
    data.add_argument(
        "--n_subjects",
        type=int,
        default=None,
        help="Keep the first this many paired participants (a quick run).",
    )
    data.add_argument(
        "--n_times",
        type=int,
        default=None,
        help="Trim the time axis (a quick shape check; not for real runs).",
    )

    analysis = parser.add_argument_group("the mixes, the readout and the tests")
    analysis.add_argument(
        "--signs",
        default="both",
        choices=list(cc.SIGN_MODES),
        help="both: each component enters with +1, 0 or -1; plus: +1 or 0.",
    )
    analysis.add_argument(
        "--lambdas",
        type=float,
        nargs="+",
        default=[0.0],
        help="Weights of the mean Placebo value in the score; 0 = separation only.",
    )
    analysis.add_argument("--center_freq", type=float, default=iva_quality.ASSR_FREQ)
    analysis.add_argument(
        "--halfwidths",
        type=float,
        nargs="+",
        default=[0.0, iva_quality.TF_ANCHOR_HALFWIDTH_HZ],
        help="One frequency selection per half-width in Hz (0 = single 40 Hz bin).",
    )
    analysis.add_argument(
        "--stimulus_intervals",
        type=_stimulus_interval,
        nargs="+",
        default=[
            (0.0, AssrEpoch.STIMULUS_DURATION_S),
            (0.2, AssrEpoch.STIMULUS_DURATION_S),
        ],
        help="One test window per 'lo:hi' seconds, e.g. 0:0.5 0.2:0.5.",
    )
    analysis.add_argument(
        "--baseline",
        type=_baseline_interval,
        default=None,
        help="Pre-stimulus window 'lo:hi' s (write --baseline=-0.3:-0.05); default "
        "the whole pre-onset span.",
    )
    analysis.add_argument(
        "--contrast_alternative",
        default="greater",
        choices=["greater", "less", "two-sided"],
        help="Wilcoxon direction of Placebo - Psilocybin.",
    )
    analysis.add_argument("--alpha", type=float, default=0.05)
    analysis.add_argument(
        "--no_null",
        action="store_true",
        help="Skip the selection-aware swap null and the leave-one-out read.",
    )
    analysis.add_argument(
        "--n_permutations",
        type=int,
        default=None,
        help="Draw this many relabellings instead of all 2^P (large cohorts).",
    )
    analysis.add_argument("--seed", type=int, default=0)

    output = parser.add_argument_group("output")
    output.add_argument("--save_dir", type=Path, default=None)
    output.add_argument("--results_dir", type=Path, default=None)
    output.add_argument(
        "--draw_top",
        type=int,
        default=3,
        help="Draw the best this many mixes of every grid cell and λ (their union).",
    )
    output.add_argument(
        "--skip_tf_maps",
        action="store_true",
        help="No TF maps of the drawn mixes (reads only the 40 Hz bins again).",
    )
    output.add_argument("--skip_plots", action="store_true")
    output.add_argument("--log_level", default="INFO")
    return parser


def run(args: argparse.Namespace) -> None:
    """Rank the mixes of every selected run's store, one store after another."""
    for name in args.runs:
        variant = RUNS[name]
        if args.log_power:
            variant = CORRCA_LOG_OF[variant]
        run_store(
            args, variant, _STORE_CONDITIONS[RUNS[name]], log_power=args.log_power
        )


def _lambda_token(lam: float) -> str:
    return f"lambda_{lam:g}"


def _grid_values_check(
    path: Path,
    values: dict[str, dict[tuple[str, str], np.ndarray]],
    participants: list[str],
    conditions: list[str],
    n_components: int,
) -> None:
    """Log how closely the single components match the store's own SNR grid."""
    if not path.is_file():
        _logger.warning(f"no SNR grid values at {path}: consistency check skipped.")
        return
    grid_participants, sources, grid = load_snr_values(path)
    rows = [grid_participants.index(p) for p in participants if p in grid_participants]
    if len(rows) != len(participants):
        _logger.warning(f"{path.name} lacks some participants: check skipped.")
        return
    columns = [
        sources.index(f"{COMPONENT_PREFIX} {k + 1}") for k in range(n_components)
    ]
    worst = 0.0
    for (selection, window), _ in values[conditions[0]].items():
        stored = grid.get(("full", selection, window))
        if stored is None:
            continue
        for condition in conditions:
            ours = values[condition][(selection, window)][:, :n_components]
            theirs = stored[condition][np.ix_(rows, columns)]
            worst = max(worst, float(np.max(np.abs(ours - theirs))))
    _logger.info(
        f"consistency: single components vs {path.name} ('full' rows), max |Δ| = "
        f"{worst:.2e} (the grid reads the fit's own z-scored sources: ~1e-3 or less "
        "is agreement)"
    )


def run_store(
    args: argparse.Namespace,
    variant: IvaVariants,
    store_condition: ConditionVariants,
    *,
    log_power: bool,
) -> None:
    """Enumerate, read, rank, test and draw the mixes of one stage-06b store."""
    experiment = ExperimentNames(args.experiment)
    music_type = MusicTypeVariants(args.music_type)
    coordinate_system = CoordinateSystems(args.coordinate_system)
    conditions = at.resolve_conditions(list(REAL_CONDITIONS))
    per_recording = store_condition == ConditionVariants.JOINED_SEPARATE

    # ---- 1. store, filters, mixes ------------------------------------------
    try:
        results = load_iva_components(
            experiment=experiment,
            condition=store_condition,
            variant=variant,
            music_type=music_type,
            band=args.band,
            n_pca=args.n_pca,
            processed_data_dir=args.store_dir,
        )
    except FileNotFoundError as exc:
        _logger.warning(f"no {variant.value} store to read ({exc}); skipped.")
        return
    _logger.info(f"loaded {results.path}")
    if "corrca_filters" not in results.extras:
        raise ValueError(f"{results.path} holds no 'corrca_filters' (not a 06b store).")
    store_channels = list(results.channel_names)
    filters = np.asarray(results.extras["corrca_filters"], dtype=float).T  # (K, C)
    patterns = np.asarray(results.extras["corrca_shared_patterns"], dtype=float)
    if args.max_components is not None:
        filters = filters[: args.max_components]
        patterns = patterns[: args.max_components]
    n_components = filters.shape[0]
    normalised, scales = cc.normalise_filters(filters)
    sign_vectors = cc.enumerate_sign_vectors(n_components, signs=args.signs)
    if len(sign_vectors) > MAX_MIXES:
        raise ValueError(
            f"{len(sign_vectors)} mixes of {n_components} components is too many to "
            "read; lower --max_components or use --signs plus."
        )
    if n_components > cc.MANY_COMPONENTS:
        _logger.warning(
            f"{n_components} components: {len(sign_vectors)} mixes to read, slow."
        )
    mixed = cc.subset_mean_filters(normalised, sign_vectors)
    comp_names = [f"{COMPONENT_PREFIX} {k + 1}" for k in range(n_components)]
    _logger.info(
        f"{variant.value}: {n_components} component(s), {len(sign_vectors)} mixes "
        f"read (--signs {args.signs})"
        + (", their negations implied" if args.signs == "both" else "")
    )
    if variant in _LABEL_DEPENDENT:
        _logger.warning(
            f"{variant.value} was fitted on one condition: its filters saw the labels, "
            "so the swap null is not exact (read it as approximate)."
        )

    def resolve(participant: str, condition: str) -> int:
        if per_recording:
            return results.row(participant, condition)
        return results.row(participant)

    def _has_row(participant: str, condition: str) -> bool:
        if per_recording:
            return bool(results.rows(participant, condition))
        return bool(results.rows(participant))

    # ---- 2. onsets, caches, the paired cohort -------------------------------
    concat_dir = _concatenated_dir(experiment, args.concat_dir)
    onsets, wavelet_sets = {}, {}
    for condition in conditions:
        label = f"{condition}_{music_type.value}"
        onsets[condition] = _load_onsets(concat_dir, label)
        wavelet_sets[condition] = find_wavelet_set(
            wavelet_label_dir(args.wavelet_data_dir, experiment, label)
        )
    participants = [
        p
        for p in dict.fromkeys(results.participants)
        if all(
            _has_row(p, c) and p in set(wavelet_sets[c].participants)
            for c in conditions
        )
    ]
    if args.n_subjects is not None:
        participants = participants[: args.n_subjects]
    if len(participants) < 2:
        raise ValueError(f"need at least two paired participants; got {participants}.")
    n_participants = len(participants)

    # ---- 3. selections and the grid's trial geometry ------------------------
    cache_freqs = _cache_frequency_grid(wavelet_sets, conditions)
    if not cache_freqs.min() <= args.center_freq <= cache_freqs.max():
        raise ValueError(
            f"--center_freq {args.center_freq:g} Hz is off the cache grid."
        )
    selections = {
        at.selection_label(args.center_freq, h): at.frequency_selection(
            cache_freqs, args.center_freq, h
        )
        for h in args.halfwidths
    }
    sfreq = float(results.sfreq)
    geometry = {}
    for condition in conditions:
        available = wavelet_sets[condition].open(participants[0]).shape[-1]
        keep = available if args.n_times is None else min(args.n_times, available)
        geometry[condition] = at.epoch_geometry(onsets[condition], keep, sfreq)
    pre, post = at.common_epoch_window(geometry)
    times = at.epoch_time_base(pre, post, sfreq)
    baseline_mask = baseline_window(times, args.baseline)
    baseline_token = baseline_label(args.baseline)
    windows = dict(
        _stimulus_window(times, lo, hi) for lo, hi in args.stimulus_intervals
    )
    intervals = {
        _stimulus_window(times, lo, hi)[0]: (lo, hi)
        for lo, hi in args.stimulus_intervals
    }

    # ---- 4. every mix's per-participant value -------------------------------
    values = {
        condition: replicate_snr_values(
            wavelet_sets[condition],
            condition,
            participants,
            store_channels,
            args.n_times,
            mixed,
            selections,
            geometry[condition][0],
            pre,
            post,
            baseline_mask,
            windows,
            log_power=log_power,
        )
        for condition in conditions
    }
    spectrum = (
        SpectrumTypeVariants.BROADBAND.value
        if args.band is None
        else SpectrumTypeVariants.BANDS.value
    )
    results_root = (
        Path(args.results_dir)
        if args.results_dir
        else ProjectPaths.PROJECT_ROOT / "results" / experiment.value
    )
    results_root.mkdir(parents=True, exist_ok=True)
    grid_stem = "assr_snr_grid" + (f"_{baseline_token}" if baseline_token else "")
    _grid_values_check(
        results_root / f"{grid_stem}__{variant.value}__{spectrum}__pca{args.n_pca}"
        "__values.npz",
        values,
        participants,
        conditions,
        n_components,
    )

    # ---- 5. rank, test, collect the mixes to draw ---------------------------
    all_signs = sign_vectors
    table_frames, best_rows = [], []
    arrays: dict[str, np.ndarray] = {}
    drawn: dict[tuple[int, ...], float] = {}
    # (selection, window, λ) -> that cell's top --draw_top mixes, best first.
    tops: dict[tuple[str, str, float], list[tuple[int, ...]]] = {}
    landscapes: list[tuple[str, str, pd.DataFrame, dict[float, int]]] = []
    checks: list[dict] = []
    rng = np.random.default_rng(args.seed)
    for (selection, window), placebo in values[conditions[0]].items():
        psilocybin = values[conditions[1]][(selection, window)]
        if args.signs == "both":
            all_signs, placebo, psilocybin = cc.with_negations(
                sign_vectors, placebo, psilocybin
            )
        # The run's variant, so the tables of several runs can be concatenated.
        cell = {"variant": variant.value, "selection": selection, "window": window}
        table = cc.mix_table(all_signs, placebo, psilocybin, args.lambdas)
        table_frames.append(table.assign(**cell))
        cell_key = f"{selection}__{window}"
        arrays[f"placebo__{cell_key}"] = placebo
        arrays[f"psilocybin__{cell_key}"] = psilocybin
        best_at: dict[float, int] = {}
        for lam in args.lambdas:
            scores = cc.mix_scores(placebo, psilocybin, lam)
            order = np.argsort(-scores.score, kind="stable")
            best = int(order[0])
            best_at[lam] = best
            tops[(selection, window, lam)] = []
            for mix in order[: args.draw_top]:
                key = tuple(int(s) for s in all_signs[mix])
                drawn.setdefault(key, float(scores.score[mix]))
                tops[(selection, window, lam)].append(key)
            difference = placebo[:, best] - psilocybin[:, best]
            test = at.paired_test(difference, args.contrast_alternative)
            row = {
                **cell,
                "lambda": lam,
                "mix": best,
                "members": cc.mix_label(all_signs[best], COMPONENT_PREFIX),
                "separation": scores.separation[best],
                "snr_placebo": scores.snr_placebo[best],
                "snr_psilocybin": scores.snr_psilocybin[best],
                "score": scores.score[best],
                "wilcoxon_p_in_sample": test["p"],
                "same_sign": test["same sign"],
                "n_participants": n_participants,
            }
            lam_key = f"{cell_key}__{_lambda_token(lam)}"
            if not args.no_null:
                null, null_p = cc.sign_flip_null(
                    placebo,
                    psilocybin,
                    lam,
                    n_permutations=args.n_permutations,
                    rng=rng,
                )
                choices, held_out = cc.leave_one_out(placebo, psilocybin, lam)
                loo_test = at.paired_test(held_out, args.contrast_alternative)
                picks = cc.component_pick_counts(all_signs, choices)
                row |= {
                    "swap_null_p": null_p,
                    "n_relabellings": null.size,
                    "loo_wilcoxon_p": loo_test["p"],
                    "loo_median": loo_test["median"],
                    "loo_same_sign": loo_test["same sign"],
                    "loo_picks_best": int((choices == best).sum()),
                }
                arrays[f"null__{lam_key}"] = null
                arrays[f"loo_choices__{lam_key}"] = choices
                arrays[f"loo_held_out__{lam_key}"] = held_out
                checks.append(
                    {
                        "selection": selection,
                        "window": window,
                        "lam": lam,
                        "null": null,
                        "null_p": null_p,
                        "picks": picks,
                        "held_out": held_out,
                        "in_sample": difference,
                        "loo_p": loo_test["p"],
                    }
                )
            best_rows.append(row)
            _logger.info(
                f"[{selection}, {window}, λ={lam:g}] best {row['members']}: "
                f"Pl−Ps {row['separation']:+.3f}, Placebo {row['snr_placebo']:+.3f}, "
                f"Wilcoxon p {test['p']:.4f} (in-sample)"
                + (
                    f", swap-null p {row['swap_null_p']:.4f}, LOO p "
                    f"{row['loo_wilcoxon_p']:.4f}"
                    if not args.no_null
                    else ""
                )
            )
        landscapes.append((selection, window, table, best_at))

    # ---- 6. tables ----------------------------------------------------------
    band_token = spectrum if args.band is None else args.band
    stem = "component_combination" + (f"_{baseline_token}" if baseline_token else "")
    csv_path = (
        results_root / f"{stem}__{variant.value}__{band_token}__pca{args.n_pca}.csv"
    )
    pd.concat(table_frames, ignore_index=True).to_csv(csv_path, index=False)
    best_path = csv_path.with_name(f"{csv_path.stem}__best.csv")
    pd.DataFrame(best_rows).to_csv(best_path, index=False)

    drawn_signs = np.asarray(list(drawn), dtype=np.int8).reshape(-1, n_components)
    drawn_filters = cc.subset_mean_filters(normalised, drawn_signs)
    drawn_patterns = cc.mix_patterns(patterns, scales, drawn_signs)
    drawn_index = {key: d for d, key in enumerate(drawn)}
    save_npz_atomic(
        csv_path.with_suffix(".npz"),
        participants=np.asarray(participants),
        conditions=np.asarray(conditions),
        channel_names=np.asarray(store_channels),
        sign_vectors=all_signs,
        filter_scales=scales,
        drawn_sign_vectors=drawn_signs,
        drawn_filters=drawn_filters,
        drawn_patterns=drawn_patterns,
        lambdas=np.asarray(args.lambdas, dtype=float),
        **arrays,
    )
    _logger.info(
        f"saved {csv_path}, {best_path.name} and {csv_path.stem}.npz; "
        f"{len(drawn_signs)} mix(es) to draw"
    )
    if args.skip_plots:
        return

    # ---- 7. the stage's own figures ----------------------------------------
    plots_dir = ProjectPaths.analysis_plots_dir(
        STAGE,
        f"{store_condition.value}_{music_type.value}",
        spectrum=spectrum,
        analysis_type=variant.value,
        n_pca=args.n_pca,
        root=args.save_dir,
    )
    if baseline_token:
        plots_dir = plots_dir / baseline_token
    prefix = "" if args.band is None else f"{args.band}_"
    tag = f"{variant.value}, n={n_participants}"
    for selection, window, table, best_at in landscapes:
        ccp.plot_mix_landscape(
            table[table["lambda"] == args.lambdas[0]],
            best_at,
            title=f"Every mix — {tag}, {selection}, {window}",
            save_path=plots_dir / selection / window / f"{prefix}mix_landscape.png",
        )
        plt.close("all")
    for check in checks:
        cell_dir = plots_dir / check["selection"] / check["window"]
        lam_file = _lambda_token(check["lam"])
        lam_tag = f"λ={check['lam']:g}, {check['selection']}, {check['window']}"
        ccp.plot_selection_null(
            check["null"],
            check["null_p"],
            title=f"Best score under every condition relabelling — {tag}, {lam_tag}",
            save_path=cell_dir / f"{prefix}selection_null__{lam_file}.png",
        )
        ccp.plot_leave_one_out(
            check["picks"],
            check["held_out"],
            check["in_sample"],
            participants,
            check["loo_p"],
            component_prefix=COMPONENT_PREFIX,
            title=f"Leave one participant out — {tag}, {lam_tag}",
            save_path=cell_dir / f"{prefix}leave_one_out__{lam_file}.png",
        )
        plt.close("all")

    # ---- 8. the drawn mixes read again: courses, topomaps, TF maps ----------
    electrode_mask = assr_electrode_mask(
        store_channels, coordinate_system, strict=not args.lenient_mask
    )
    binary = at.binary_filter_weights(electrode_mask, normalize=not args.mask_sum)
    ops = corrca_operators(filters.T, binary, electrode_mask)
    n_drawn, n_rows, n_channels = (
        len(drawn_signs),
        results.n_subjects,
        len(store_channels),
    )
    union = np.unique(np.concatenate(list(selections.values())))
    tf_bins = None if args.skip_tf_maps else np.arange(len(cache_freqs))
    # project_condition's 'masked' operator slot carries the drawn mixes: nothing is
    # masked here, the slot is just the one also read at the TF bins.
    projected = {
        condition: project_condition(
            wavelet_sets[condition],
            condition,
            participants,
            resolve,
            binary,
            np.broadcast_to(ops["pca_row"], (n_rows, n_channels)),
            union,
            store_channels,
            args.n_times,
            np.flatnonzero(electrode_mask),
            np.broadcast_to(drawn_filters, (n_rows, *drawn_filters.shape)),
            tf_freq_indices=tf_bins,
            log_power=log_power,
        )
        for condition in conditions
    }
    with_roi = bool(electrode_mask.any())
    if not with_roi:
        _logger.warning("no ASSR electrode in the store: no ASSR-mask (full) row.")

    # Per selection, every drawn mix's normalised trials, then the binary ROI row
    # read as the 06b grid reads it (channel-wise SNR, one ROI scale for both
    # conditions): (P, n_drawn [+ 1], trials, samples).
    normed_by_selection = {}
    for selection, bins in selections.items():
        take = np.searchsorted(union, bins)
        normed, roi_snr, roi_scale = {}, {}, {}
        for condition in conditions:
            proj = projected[condition]
            onsets_inside = geometry[condition][0]
            trials, _ = at.cut_trials(
                proj.masked_z[:, :, take].mean(axis=2), onsets_inside, pre, post
            )
            normed[condition] = at.baseline_normalise(trials, baseline_mask)[0]
            if with_roi:
                roi_cut, _ = at.cut_trials(
                    proj.roi_raw[:, :, take].mean(axis=2), onsets_inside, pre, post
                )
                roi_snr[condition], roi_scale[condition] = at.roi_channelwise_snr(
                    roi_cut, baseline_mask
                )
        if with_roi:
            shared_scale = float(
                np.median([d["roi_baseline_sd"] for d in roi_scale.values()])
            )
            for condition in conditions:
                roi = roi_snr[condition] * (
                    roi_scale[condition]["roi_baseline_sd"] / shared_scale
                )
                normed[condition] = np.concatenate(
                    [normed[condition], roi[:, None]], axis=1
                )
        normed_by_selection[selection] = normed

    mix_values = {
        (selection, window): {
            c: np.median(normed[c][..., mask].mean(axis=-1), axis=2) for c in conditions
        }
        for selection, normed in normed_by_selection.items()
        for window, mask in windows.items()
    }
    _log_drawn_consistency(values, mix_values, sign_vectors, drawn_signs, conditions)

    # The onset-locked TF maps of every drawn mix, once: condition -> (P, n, F, W).
    tf_whole = onset_maps = None
    if tf_bins is not None:
        tf_whole = {c: projected[c].masked_tf_z for c in conditions}
        onset_maps = {
            c: np.stack(
                [
                    at.baseline_tf_map(src, geometry[c][0], pre, post, baseline_mask)
                    for src in tf_whole[c]
                ]
            )
            for c in conditions
        }
    info = results.topo_info()
    dataset_label = f"{store_condition.value}_{music_type.value}"
    note = f"equal-weight mixes of max-abs-normalised {COMPONENT_PREFIX} filters"

    for (selection, window, lam), keys in tops.items():
        cell_dir = plots_dir / selection / window
        lam_file = _lambda_token(lam)
        lam_prefix = f"{prefix}{lam_file}__"
        idx = [drawn_index[key] for key in keys]
        names = [
            f"{MIX_PREFIX} {r + 1}: {cc.mix_label(key, COMPONENT_PREFIX)}"
            for r, key in enumerate(keys)
        ]
        cell_tag = f"{tag}, {selection}, {window}, λ={lam:g}"
        ccp.plot_mix_membership(
            np.asarray(keys),
            [f"{MIX_PREFIX} {r + 1}" for r in range(len(keys))],
            comp_names,
            np.asarray([drawn[key] for key in keys]),
            title=f"Top mixes (score) — {cell_tag}",
            save_path=cell_dir / f"{lam_prefix}mix_membership.png",
        )

        # Trial courses: the top mixes, then the binary ASSR mask.
        columns = idx + ([n_drawn] if with_roi else [])
        labels = names + ([at.FULL_MASK_LABEL] if with_roi else [])
        normed = normed_by_selection[selection]
        course = {c: np.median(normed[c][:, columns], axis=2) for c in conditions}
        value = {c: mix_values[(selection, window)][c][:, columns] for c in conditions}
        contrast = pd.DataFrame(
            [
                {
                    "source": label,
                    **at.paired_test(
                        value[conditions[0]][:, s] - value[conditions[1]][:, s],
                        args.contrast_alternative,
                    ),
                }
                for s, label in enumerate(labels)
            ]
        )
        reference = (at.FULL_MASK_LABEL,)
        plot_courses(
            course,
            times,
            intervals[window],
            contrast,
            labels,
            conditions,
            args.alpha,
            f"Trial course of the top mixes — {cell_tag}\n{note}",
            cell_dir / f"{lam_prefix}trial_course_by_source.png",
            mask_labels=reference,
        )
        plot_participant_courses(
            course,
            times,
            intervals[window],
            labels,
            participants,
            conditions,
            labels,
            f"Trial course per participant — {cell_tag}\n{note}",
            cell_dir / f"{lam_prefix}trial_course_by_participant.png",
            mask_labels=reference,
            # One scale per condition: the mixes and the reference compare directly.
            sharey="row",
        )
        plt.close("all")

        # Topomaps: the top mixes' filters and forward patterns.
        separation = (value[conditions[0]] - value[conditions[1]])[:, : len(idx)].mean(
            axis=0
        )
        panel_names = [name.replace(": ", "\n") for name in names]
        for maps, kind, title in (
            (drawn_filters[idx], "filter", "Mixed spatial filters"),
            (drawn_patterns[idx], "pattern", "Mixed forward patterns"),
        ):
            plot_shared_topomaps(
                maps,
                separation,
                info,
                n_channels,
                range(len(idx)),
                label=cell_tag,
                title=title,
                panel_names=panel_names,
                value_label="Pl−Ps",
                save_path=cell_dir / f"{lam_prefix}mixed_{kind}_topomap.png",
            )
            plt.close("all")

        if onset_maps is not None:
            _draw_mix_tf_maps(
                {c: tf_whole[c][:, idx] for c in conditions},
                {c: onset_maps[c][:, idx] for c in conditions},
                onsets,
                conditions,
                participants,
                cache_freqs,
                times,
                sfreq,
                cell_dir,
                lam_prefix,
                label=dataset_label,
                names=panel_names,
            )


def _log_drawn_consistency(
    values: dict[str, dict[tuple[str, str], np.ndarray]],
    mix_values: dict[tuple[str, str], dict[str, np.ndarray]],
    sign_vectors: np.ndarray,
    drawn_signs: np.ndarray,
    conditions: list[str],
) -> None:
    """The drawn mixes' values from the second pass against the first."""
    index = {tuple(int(x) for x in s): i for i, s in enumerate(sign_vectors)}
    worst = 0.0
    for cell, by_condition in mix_values.items():
        for d, signs in enumerate(drawn_signs):
            key = tuple(int(x) for x in signs)
            sign = 1.0
            if key not in index:
                key, sign = tuple(-x for x in key), -1.0
            for c in conditions:
                first = sign * values[c][cell][:, index[key]]
                worst = max(worst, float(np.max(np.abs(first - by_condition[c][:, d]))))
    _logger.info(
        f"consistency: drawn mixes, second read vs first, max |Δ| = {worst:.2e}"
    )


def _draw_mix_tf_maps(
    whole: dict[str, np.ndarray],
    onset: dict[str, np.ndarray],
    onsets: dict[str, np.ndarray],
    conditions: list[str],
    participants: list[str],
    freqs: np.ndarray,
    epoch_times: np.ndarray,
    sfreq: float,
    out_dir: Path,
    prefix: str,
    *,
    label: str,
    names: list[str],
) -> None:
    """The 06b TF figures of some mixes: whole recording, then onset-averaged.

    :param whole: Condition -> ``(P, n, F, T)`` projections, z-scored like the fit's
        input.
    :param onset: Condition -> ``(P, n, F, W)`` onset-locked maps in units of each
        recording's pre-stimulus SD (``at.baseline_tf_map``).
    :param names: Per mix, its column title.
    """
    shared = {
        "label": label,
        "alignment_note": "equal-weight mixes of the shared CorrCA filters",
        "component_prefix": MIX_PREFIX,
        "component_names": names,
        "freq_marks": [iva_quality.ASSR_FREQ],
    }
    components = list(range(len(names)))
    stacked, rows_participants, rows_conditions = stack_conditions_on_subject_axis(
        whole, conditions, participants
    )
    n_split = stacked.shape[-1]
    reference = onsets[conditions[0]]
    plot_condition_mean_tf_maps(
        stacked,
        rows_participants,
        rows_conditions,
        conditions,
        freqs,
        np.arange(n_split) / sfreq,
        components,
        time_marks=reference[reference < n_split] / sfreq,
        save_path=out_dir / f"{prefix}condition_mean_tf_maps.png",
        **shared,
    )
    plt.close("all")
    del stacked
    onset_stacked, onset_participants, onset_conditions = (
        stack_conditions_on_subject_axis(onset, conditions, participants)
    )
    _draw_onset_tf_maps(
        onset_stacked,
        onset_participants,
        onset_conditions,
        conditions,
        freqs,
        epoch_times,
        [0.0, min(AssrEpoch.STIMULUS_DURATION_S, float(epoch_times[-1]))],
        components,
        out_dir,
        prefix,
        shared=shared,
    )


def main(argv: list[str] | None = None) -> None:
    args = _build_arg_parser().parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, str(args.log_level).upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    run(args)


if __name__ == "__main__":
    main()
