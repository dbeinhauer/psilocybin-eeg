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
time- and subject-axis joins. ``placebo_fit`` / ``placebo_fit_all`` / ``psilocybin_fit``
get a warning. ``placebo_fit_all`` (filters fitted on every valid Placebo recording,
the unpaired ones included) is read on the pairs, as every store is.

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

**``--criterion tf_energy``** selects on the whole TF map instead, with no frequency
singled out: every mix's onset-locked TF map (all cache bins, the K normalised filters
read once and mixed after the trials are cut) is cropped to each
``--stimulus_intervals`` window, and the mixes are ranked by the energy of their
Placebo − Psilocybin moderated paired t (the mean ``t̃²`` over the window). The top
``--draw_top`` mixes are then tested on their 40 Hz value (each ``--halfwidths``
selection): oriented by their pooled response, one-sided Placebo > Psilocybin, against
a null that redoes the whole TF selection under every condition relabelling.
Leave-one-out shows how stable the pick is. With ``--selection_span whole`` the
ranking is made once, with no stimulus information, on each mix's whole-recording map
(time-z-scored, averaged in ``--whole_bin_s`` bins), and every window's 40 Hz test
reuses it; outputs are ``component_combination_tf_energy_whole__*`` under
``tf_energy_whole/``. Method and caveats:
``docs/analyses/09-component-combination/README.md``. It writes
``component_combination_tf_energy__*{.csv,__best.csv,__top.csv,.npz}`` and draws under
``.../pca_<N>/[<baseline>/]tf_energy/<selection>/<window>/`` (frequency_profiles,
t_maps, mix_landscape, mix_landscape_snr40, paired_values, selection_null,
leave_one_out, mix_membership, trial_course_by_{source,participant},
mixed_{filter,pattern}_topomap, condition_mean_tf_maps{,_onset}).

**The continuous-weight ceiling** (both criteria; ``--no_continuous`` skips it): per
selection and window, the weights ``c ∈ [−1, 1]^K`` that maximise the mean Placebo −
Psilocybin (``separation``) and, separately, the mean Placebo value (``snr``), found
over every direction rather than the binary ones (``--continuous_objectives``). A
value is exact for any ``c`` from the K components' per-trial statistics (one extra
cache pass), so the search needs no further reads. It is an in-sample ceiling; with
the null on, leave-one-out reads both it and the binary pick out of sample. Each
optimum is a diamond on the 40 Hz landscape (``mix_landscape`` for snr40,
``mix_landscape_snr40`` for tf_energy) and is drawn beside the best binary mix of the
same objective as ``continuous__<objective>__*`` (membership, trial courses, filter /
pattern topomaps, TF maps). Table:
``component_combination_continuous__<variant>__<spectrum>__pca<N>.csv``.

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

    python scripts/run_component_combination.py --runs tracks --n_pca 3 \\
        --criterion tf_energy --stimulus_intervals 0:0.5
"""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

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
    store_channel_index,
    zscore_time,
)
from src.analysis.iva_condition_comparison import (  # noqa: E402
    stack_conditions_on_subject_axis,
)
from src.analysis.wavelet_ica import log10_power  # noqa: E402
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
from src.io.wavelet_store import (  # noqa: E402
    find_wavelet_set,
    iter_wavelet_subjects,
    wavelet_label_dir,
)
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
    # Fitted on every valid Placebo recording; read here on the pairs, as any store.
    "placebo_fit_all": IvaVariants.CORRCA_CHANNEL_PLACEBO_FIT_ALL,
    "psilocybin_fit": IvaVariants.CORRCA_CHANNEL_PSILOCYBIN_FIT,
}
#: Fits whose filters saw only one condition, on raw or log power: the swap null is
#: not exact for them.
_LABEL_DEPENDENT = {
    fit
    for full in (
        IvaVariants.CORRCA_CHANNEL_PLACEBO_FIT,
        IvaVariants.CORRCA_CHANNEL_PLACEBO_FIT_ALL,
        IvaVariants.CORRCA_CHANNEL_PSILOCYBIN_FIT,
    )
    for fit in (full, CORRCA_LOG_OF[full])
}
MIX_PREFIX = "Mix"
#: Above this many mixes the cache read gets slow; --max_components cuts it down.
MAX_MIXES = 100_000
#: ``--criterion`` choices.
CRITERIA = ("snr40", "tf_energy")
#: ``--draw_top`` when not given, per criterion.
_DEFAULT_DRAW_TOP = {"snr40": 3, "tf_energy": 5}
#: Mixes turned into onset-locked TF maps at once (bounds the per-trial arrays).
_TF_MIX_BLOCK = 8
#: Above this many GB the all-mix onset maps are refused; --max_components cuts them.
_TF_MAPS_MAX_GB = 24.0
#: ``--selection_span`` choices: rank on the onset-locked window maps, or on the whole
#: recording's map with no stimulus information.
SELECTION_SPANS = ("onset", "whole")
#: ``--continuous_objectives`` entry → its label in logs, legends and titles.
_OBJECTIVE_LABELS = {"separation": "max Pl−Ps", "snr": "max Placebo SNR"}
#: The first this many mixes are re-read from the continuous step's trial statistics
#: and compared with the cache pass.
_CONTINUOUS_CHECK = 512


def _optional_float(text: str) -> float | None:
    return None if text.lower() == "none" else float(text)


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
        "--criterion",
        default="snr40",
        choices=list(CRITERIA),
        help="snr40: the --center_freq stimulus-window value; tf_energy: the energy "
        "(mean moderated t²) of the Placebo − Psilocybin TF map of each "
        "--stimulus_intervals window over every cache frequency, the pick then tested "
        "on its --center_freq value.",
    )
    analysis.add_argument(
        "--selection_span",
        default="onset",
        choices=list(SELECTION_SPANS),
        help="tf_energy only. onset: rank on each --stimulus_intervals window of the "
        "onset-locked, baseline-normalised maps; whole: rank once on the whole "
        "recording's time-z-scored map (no onsets, no baseline), binned in time by "
        "--whole_bin_s. The 40 Hz test is the same either way.",
    )
    analysis.add_argument(
        "--whole_bin_s",
        type=float,
        default=0.1,
        help="--selection_span whole: the TF map is averaged in bins of this many "
        "seconds before the ranking (its pixels set the cost of the null).",
    )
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
        default=None,
        choices=["greater", "less", "two-sided"],
        help="Direction of the Placebo - Psilocybin Wilcoxon (snr40; default "
        "greater). tf_energy always tests greater.",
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
        help="Draw this many relabellings instead of all 2^P (large cohorts); both "
        "criteria.",
    )
    analysis.add_argument(
        "--no_continuous",
        action="store_true",
        help="Skip the continuous-weight ceiling: the weights c in [-1, 1]^K that "
        "maximise each --continuous_objectives entry, marked on the 40 Hz landscape "
        "and drawn beside the best binary mix.",
    )
    analysis.add_argument(
        "--continuous_objectives",
        nargs="+",
        default=list(cc.CONTINUOUS_OBJECTIVES),
        choices=list(cc.CONTINUOUS_OBJECTIVES),
        help="separation: maximise mean(Placebo - Psilocybin) at 40 Hz; snr: "
        "maximise the mean Placebo 40 Hz value. Independent of --lambdas.",
    )
    analysis.add_argument("--seed", type=int, default=0)

    output = parser.add_argument_group("output")
    output.add_argument("--save_dir", type=Path, default=None)
    output.add_argument("--results_dir", type=Path, default=None)
    output.add_argument(
        "--draw_top",
        type=int,
        default=None,
        help="The best this many mixes of every cell are drawn (snr40: per selection, "
        "window and λ, default 3; tf_energy: per window and selection, default 5, "
        "each also tested with its rank-r selection-aware p).",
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
    args = argparse.Namespace(**vars(args))
    if args.criterion == "tf_energy" and args.contrast_alternative not in (
        None,
        "greater",
    ):
        raise ValueError(
            "tf_energy always tests Placebo > Psilocybin; drop --contrast_alternative."
        )
    if args.selection_span == "whole" and args.criterion != "tf_energy":
        raise ValueError("--selection_span whole needs --criterion tf_energy.")
    if args.whole_bin_s <= 0:
        raise ValueError(f"--whole_bin_s must be positive; got {args.whole_bin_s}.")
    if args.contrast_alternative is None:
        args.contrast_alternative = "greater"
    if args.draw_top is None:
        args.draw_top = _DEFAULT_DRAW_TOP[args.criterion]
    for name in args.runs:
        variant = RUNS[name]
        if args.log_power:
            variant = CORRCA_LOG_OF[variant]
        run_store(
            args, variant, _STORE_CONDITIONS[RUNS[name]], log_power=args.log_power
        )


def _lambda_token(lam: float) -> str:
    return f"lambda_{lam:g}"


def _spectrum(args: argparse.Namespace) -> str:
    if args.band is None:
        return SpectrumTypeVariants.BROADBAND.value
    return SpectrumTypeVariants.BANDS.value


def _results_root(args: argparse.Namespace, experiment: ExperimentNames) -> Path:
    root = (
        Path(args.results_dir)
        if args.results_dir
        else ProjectPaths.PROJECT_ROOT / "results" / experiment.value
    )
    root.mkdir(parents=True, exist_ok=True)
    return root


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


def build_store_context(
    args: argparse.Namespace,
    variant: IvaVariants,
    store_condition: ConditionVariants,
    *,
    log_power: bool,
) -> _StoreContext | None:
    """Steps 1–3 for one stage-06b store: its filters and mixes, the paired cohort,
    the frequency selections and the trial geometry; ``None`` if the store is absent.

    Shared with ``run_pick_comparison.py``, which reads the same store the same way.
    """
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
        return None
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

    ctx = _StoreContext(
        variant=variant,
        store_condition=store_condition,
        experiment=experiment,
        music_type=music_type,
        coordinate_system=coordinate_system,
        results=results,
        store_channels=store_channels,
        filters=filters,
        patterns=patterns,
        normalised=normalised,
        scales=scales,
        sign_vectors=sign_vectors,
        conditions=conditions,
        participants=participants,
        resolve=resolve,
        wavelet_sets=wavelet_sets,
        onsets=onsets,
        geometry=geometry,
        cache_freqs=cache_freqs,
        sfreq=sfreq,
        pre=pre,
        post=post,
        times=times,
        baseline_mask=baseline_mask,
        baseline_token=baseline_token,
        windows=windows,
        intervals=intervals,
        selections=selections,
        log_power=log_power,
    )
    return ctx


def run_store(
    args: argparse.Namespace,
    variant: IvaVariants,
    store_condition: ConditionVariants,
    *,
    log_power: bool,
) -> None:
    """Enumerate, read, rank, test and draw the mixes of one stage-06b store."""
    ctx = build_store_context(args, variant, store_condition, log_power=log_power)
    if ctx is None:
        return
    experiment, music_type, conditions = ctx.experiment, ctx.music_type, ctx.conditions
    participants, store_channels = ctx.participants, ctx.store_channels
    n_participants = len(participants)
    sign_vectors, normalised = ctx.sign_vectors, ctx.normalised
    patterns, scales = ctx.patterns, ctx.scales
    n_components = normalised.shape[0]
    mixed = cc.subset_mean_filters(normalised, sign_vectors)
    wavelet_sets, geometry, selections = ctx.wavelet_sets, ctx.geometry, ctx.selections
    pre, post, windows = ctx.pre, ctx.post, ctx.windows
    baseline_mask, baseline_token = ctx.baseline_mask, ctx.baseline_token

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
    spectrum = _spectrum(args)
    results_root = _results_root(args, experiment)
    grid_stem = "assr_snr_grid" + (f"_{baseline_token}" if baseline_token else "")
    _grid_values_check(
        results_root / f"{grid_stem}__{variant.value}__{spectrum}__pca{args.n_pca}"
        "__values.npz",
        values,
        participants,
        conditions,
        n_components,
    )
    continuous = None if args.no_continuous else _run_continuous(args, ctx, values)
    if args.criterion == "tf_energy":
        _run_tf_energy(args, ctx, values, continuous)
        return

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
                # Every drawn mix against the same max null: its familywise p.
                top = order[: args.draw_top]
                top_p = cc.null_p_values(null, scores.score[top])
                top_names = [
                    f"{MIX_PREFIX} {r + 1}: "
                    f"{cc.mix_label(all_signs[m], COMPONENT_PREFIX)}"
                    for r, m in enumerate(top)
                ]
                arrays[f"null__{lam_key}"] = null
                arrays[f"top_null_p__{lam_key}"] = top_p
                _logger.info(
                    f"[{selection}, {window}, λ={lam:g}] swap-null p of the top "
                    "mixes: "
                    + "; ".join(f"{n} {q:.4f}" for n, q in zip(top_names, top_p))
                )
                arrays[f"loo_choices__{lam_key}"] = choices
                arrays[f"loo_held_out__{lam_key}"] = held_out
                checks.append(
                    {
                        "selection": selection,
                        "window": window,
                        "lam": lam,
                        "null": null,
                        "top_scores": scores.score[top],
                        "top_names": top_names,
                        "top_p": top_p,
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
            {f"λ={lam:g}": mix for lam, mix in best_at.items()},
            title=f"Every mix — {tag}, {selection}, {window}",
            points=_continuous_points(continuous, selection, window),
            save_path=plots_dir / selection / window / f"{prefix}mix_landscape.png",
        )
        plt.close("all")
    for check in checks:
        cell_dir = plots_dir / check["selection"] / check["window"]
        lam_file = _lambda_token(check["lam"])
        lam_tag = f"λ={check['lam']:g}, {check['selection']}, {check['window']}"
        ccp.plot_selection_null(
            check["null"],
            check["top_scores"],
            check["top_names"],
            check["top_p"],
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
    specs = [
        _DrawSpec(
            selection=selection,
            window=window,
            keys=keys,
            scores=np.asarray([drawn[key] for key in keys]),
            out_dir=plots_dir / selection / window,
            prefix=f"{prefix}{_lambda_token(lam)}__",
            tag=f"{tag}, {selection}, {window}, λ={lam:g}",
            score_name="score",
            alternative=args.contrast_alternative,
        )
        for (selection, window, lam), keys in tops.items()
    ]
    specs += _continuous_specs(
        continuous, plots_dir, prefix, tag, args.contrast_alternative
    )
    _draw_40hz_mixes(
        args, ctx, values, specs, None if continuous is None else continuous.expected
    )


@dataclass(frozen=True)
class _StoreContext:
    """What steps 1–3 of :func:`run_store` resolved, shared by both criteria."""

    variant: IvaVariants
    store_condition: ConditionVariants
    experiment: ExperimentNames
    music_type: MusicTypeVariants
    coordinate_system: CoordinateSystems
    results: Any
    store_channels: list[str]
    filters: np.ndarray
    patterns: np.ndarray
    normalised: np.ndarray
    scales: np.ndarray
    sign_vectors: np.ndarray
    conditions: list[str]
    participants: list[str]
    resolve: Callable[[str, str], int]
    wavelet_sets: dict[str, Any]
    onsets: dict[str, np.ndarray]
    geometry: dict[str, tuple[np.ndarray, int, int]]
    cache_freqs: np.ndarray
    sfreq: float
    pre: int
    post: int
    times: np.ndarray
    baseline_mask: np.ndarray
    baseline_token: str | None
    windows: dict[str, np.ndarray]
    intervals: dict[str, tuple[float, float]]
    selections: dict[str, np.ndarray]
    log_power: bool


def _component_tf_sources(
    args: argparse.Namespace, ctx: _StoreContext
) -> dict[str, np.ndarray]:
    """Condition -> ``(P, K, F, T)``: each normalised filter at every cache bin."""
    electrode_mask = assr_electrode_mask(
        ctx.store_channels, ctx.coordinate_system, strict=not args.lenient_mask
    )
    binary = at.binary_filter_weights(electrode_mask, normalize=not args.mask_sum)
    ops = corrca_operators(ctx.filters.T, binary, electrode_mask)
    n_rows, n_channels = ctx.results.n_subjects, len(ctx.store_channels)
    tf_bins = np.arange(len(ctx.cache_freqs))
    # Only masked_tf_z is used: the grid bins are cut to one so its rows stay small.
    return {
        condition: project_condition(
            ctx.wavelet_sets[condition],
            condition,
            ctx.participants,
            ctx.resolve,
            binary,
            np.broadcast_to(ops["pca_row"], (n_rows, n_channels)),
            tf_bins[:1],
            ctx.store_channels,
            args.n_times,
            np.flatnonzero(electrode_mask),
            np.broadcast_to(ctx.normalised, (n_rows, *ctx.normalised.shape)),
            tf_freq_indices=tf_bins,
            log_power=ctx.log_power,
        ).masked_tf_z
        for condition in ctx.conditions
    }


def _all_mix_onset_maps(
    sources: np.ndarray, onsets: np.ndarray, ctx: _StoreContext
) -> np.ndarray:
    """``(P, M, F, W)`` onset-locked maps of every mix (``at.baseline_tf_map``'s).

    The trials are cut from the K component sources once and mixed afterwards: cutting
    and mixing are both linear, so the order does not change the trials.
    """
    n_mixes = len(ctx.sign_vectors)
    out = np.empty(
        (sources.shape[0], n_mixes, sources.shape[2], ctx.pre + ctx.post), np.float32
    )
    for p, recording in enumerate(sources):
        trials, _ = at.cut_trials(recording, onsets, ctx.pre, ctx.post)
        for start in range(0, n_mixes, _TF_MIX_BLOCK):
            block = ctx.sign_vectors[start : start + _TF_MIX_BLOCK]
            z = at.baseline_normalise(cc.mix_sources(trials, block), ctx.baseline_mask)[
                0
            ]
            out[p, start : start + len(block)] = np.median(z, axis=-2)
    return out


def _all_mix_whole_maps(
    sources: dict[str, np.ndarray], ctx: _StoreContext, bin_s: float
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Condition -> ``(P, M, F, B)`` every mix's whole-recording map, binned in time.

    The sources are the time-z-scored projections the fit was handed; nothing here
    knows the onsets. A pixel-wise Placebo − Psilocybin needs the two conditions on
    one timeline, so both are cut to the shorter recording, and the onset files are
    compared only to warn when the timelines differ.

    :param sources: Condition -> ``(P, K, F, T)`` (:func:`_component_tf_sources`).
    :return: The maps, and ``(B,)`` each bin's centre in seconds from the start.
    """
    conditions = ctx.conditions
    first, second = (ctx.onsets[c] for c in conditions)
    if first.shape != second.shape or not np.array_equal(first, second):
        _logger.warning(
            "the conditions' stimulus sequences differ: the whole-recording "
            "Placebo − Psilocybin compares different moments of the paradigm."
        )
    n_samples = min(sources[c].shape[-1] for c in conditions)
    width = max(1, int(round(bin_s * ctx.sfreq)))
    n_bins = n_samples // width
    if n_bins < 2:
        raise ValueError(
            f"{n_samples} samples in {width}-sample bins leave {n_bins} bin(s)."
        )
    maps = {}
    for c in conditions:
        src = sources[c][..., : n_bins * width]
        binned = src.reshape(*src.shape[:-1], n_bins, width).mean(axis=-1)
        maps[c] = np.stack(
            [cc.mix_sources(recording, ctx.sign_vectors) for recording in binned]
        ).astype(np.float32, copy=False)
    times = (np.arange(n_bins) + 0.5) * width / ctx.sfreq
    _logger.info(
        f"whole-recording maps: {n_bins} bins of {width / ctx.sfreq:g} s "
        f"({n_bins * width / ctx.sfreq:.1f} s of {n_samples / ctx.sfreq:.1f} s)"
    )
    return maps, times


@dataclass(frozen=True)
class _DrawSpec:
    """One cell's drawn mixes, for :func:`_draw_40hz_mixes`."""

    selection: str
    window: str
    #: Each mix's sign vector, best first, oriented as it is to be drawn.
    keys: list[tuple[int, ...]]
    scores: np.ndarray
    out_dir: Path
    prefix: str
    tag: str
    score_name: str
    alternative: str
    #: Each mix's title, ``"<short name>: <members>"``; default ``"Mix r: ..."``.
    names: list[str] | None = None
    #: Panels per row of the topomaps and trial courses; default each plotter's own.
    n_cols: int | None = None


def _draw_40hz_mixes(
    args: argparse.Namespace,
    ctx: _StoreContext,
    values: dict[str, dict[tuple[str, str], np.ndarray]],
    specs: list[_DrawSpec],
    expected: dict | None = None,
) -> None:
    """Read the drawn mixes again and draw them, one figure set per spec.

    Membership, the trial courses (time-resolved SNR) beside the binary ``ASSR-mask
    (full)`` reference, the filter and forward-pattern topomaps, and the 06b
    whole-recording and onset-averaged TF maps.
    """
    conditions, participants = ctx.conditions, ctx.participants
    n_components = ctx.normalised.shape[0]
    comp_names = [f"{COMPONENT_PREFIX} {k + 1}" for k in range(n_components)]
    drawn_index: dict[tuple[float, ...], int] = {}
    for spec in specs:
        for key in spec.keys:
            drawn_index.setdefault(key, len(drawn_index))
    # Float: a continuous-weight key sits beside the sign vectors.
    drawn_signs = np.asarray(list(drawn_index), dtype=float).reshape(-1, n_components)
    drawn_filters = cc.subset_mean_filters(ctx.normalised, drawn_signs)
    drawn_patterns = cc.mix_patterns(ctx.patterns, ctx.scales, drawn_signs)

    electrode_mask = assr_electrode_mask(
        ctx.store_channels, ctx.coordinate_system, strict=not args.lenient_mask
    )
    binary = at.binary_filter_weights(electrode_mask, normalize=not args.mask_sum)
    ops = corrca_operators(ctx.filters.T, binary, electrode_mask)
    n_drawn, n_rows, n_channels = (
        len(drawn_signs),
        ctx.results.n_subjects,
        len(ctx.store_channels),
    )
    union = np.unique(np.concatenate(list(ctx.selections.values())))
    tf_bins = None if args.skip_tf_maps else np.arange(len(ctx.cache_freqs))
    # project_condition's 'masked' operator slot carries the drawn mixes: nothing is
    # masked here, the slot is just the one also read at the TF bins.
    projected = {
        condition: project_condition(
            ctx.wavelet_sets[condition],
            condition,
            participants,
            ctx.resolve,
            binary,
            np.broadcast_to(ops["pca_row"], (n_rows, n_channels)),
            union,
            ctx.store_channels,
            args.n_times,
            np.flatnonzero(electrode_mask),
            np.broadcast_to(drawn_filters, (n_rows, *drawn_filters.shape)),
            tf_freq_indices=tf_bins,
            log_power=ctx.log_power,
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
    for selection, bins in ctx.selections.items():
        take = np.searchsorted(union, bins)
        normed, roi_snr, roi_scale = {}, {}, {}
        for condition in conditions:
            proj = projected[condition]
            onsets_inside = ctx.geometry[condition][0]
            trials, _ = at.cut_trials(
                proj.masked_z[:, :, take].mean(axis=2), onsets_inside, ctx.pre, ctx.post
            )
            normed[condition] = at.baseline_normalise(trials, ctx.baseline_mask)[0]
            if with_roi:
                roi_cut, _ = at.cut_trials(
                    proj.roi_raw[:, :, take].mean(axis=2),
                    onsets_inside,
                    ctx.pre,
                    ctx.post,
                )
                roi_snr[condition], roi_scale[condition] = at.roi_channelwise_snr(
                    roi_cut, ctx.baseline_mask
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
        for window, mask in ctx.windows.items()
    }
    _log_drawn_consistency(
        values, mix_values, ctx.sign_vectors, drawn_signs, conditions, expected
    )

    # The onset-locked TF maps of every drawn mix, once: condition -> (P, n, F, W).
    tf_whole = onset_maps = None
    if tf_bins is not None:
        tf_whole = {c: projected[c].masked_tf_z for c in conditions}
        onset_maps = {
            c: np.stack(
                [
                    at.baseline_tf_map(
                        src, ctx.geometry[c][0], ctx.pre, ctx.post, ctx.baseline_mask
                    )
                    for src in tf_whole[c]
                ]
            )
            for c in conditions
        }
    info = ctx.results.topo_info()
    dataset_label = f"{ctx.store_condition.value}_{ctx.music_type.value}"
    note = f"equal-weight mixes of max-abs-normalised {COMPONENT_PREFIX} filters"

    for spec in specs:
        cell_dir, file_prefix, cell_tag = spec.out_dir, spec.prefix, spec.tag
        idx = [drawn_index[key] for key in spec.keys]
        names = spec.names or [
            f"{MIX_PREFIX} {r + 1}: {cc.mix_label(key, COMPONENT_PREFIX)}"
            for r, key in enumerate(spec.keys)
        ]
        ccp.plot_mix_membership(
            np.asarray(spec.keys, dtype=float),
            [name.split(":")[0] for name in names],
            comp_names,
            spec.scores,
            title=f"Top mixes ({spec.score_name}) — {cell_tag}",
            save_path=cell_dir / f"{file_prefix}mix_membership.png",
        )

        # Trial courses: the top mixes, then the binary ASSR mask.
        columns = idx + ([n_drawn] if with_roi else [])
        labels = names + ([at.FULL_MASK_LABEL] if with_roi else [])
        normed = normed_by_selection[spec.selection]
        course = {c: np.median(normed[c][:, columns], axis=2) for c in conditions}
        value = {
            c: mix_values[(spec.selection, spec.window)][c][:, columns]
            for c in conditions
        }
        contrast = pd.DataFrame(
            [
                {
                    "source": label,
                    **at.paired_test(
                        value[conditions[0]][:, s] - value[conditions[1]][:, s],
                        spec.alternative,
                    ),
                }
                for s, label in enumerate(labels)
            ]
        )
        reference = (at.FULL_MASK_LABEL,)
        plot_courses(
            course,
            ctx.times,
            ctx.intervals[spec.window],
            contrast,
            labels,
            conditions,
            args.alpha,
            f"Trial course of the top mixes — {cell_tag}\n{note}",
            cell_dir / f"{file_prefix}trial_course_by_source.png",
            mask_labels=reference,
            ncols=spec.n_cols,
        )
        plot_participant_courses(
            course,
            ctx.times,
            ctx.intervals[spec.window],
            labels,
            participants,
            conditions,
            labels,
            f"Trial course per participant — {cell_tag}\n{note}",
            cell_dir / f"{file_prefix}trial_course_by_participant.png",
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
                n_cols=spec.n_cols,
                save_path=cell_dir / f"{file_prefix}mixed_{kind}_topomap.png",
            )
            plt.close("all")

        if onset_maps is not None:
            _draw_mix_tf_maps(
                {c: tf_whole[c][:, idx] for c in conditions},
                {c: onset_maps[c][:, idx] for c in conditions},
                ctx.onsets,
                conditions,
                participants,
                ctx.cache_freqs,
                ctx.times,
                ctx.sfreq,
                cell_dir,
                file_prefix,
                label=dataset_label,
                names=panel_names,
            )


def _run_tf_energy(
    args: argparse.Namespace,
    ctx: _StoreContext,
    values: dict[str, dict[tuple[str, str], np.ndarray]],
    continuous: _Continuous | None = None,
) -> None:
    """``--criterion tf_energy``: rank the mixes on the whole TF map, then test the
    picks' 40 Hz values for Placebo > Psilocybin with the pick redone every time.

    With ``--selection_span whole`` the ranking is made once, on the whole recording's
    map, and every stimulus window's 40 Hz test reuses it.
    """
    conditions, participants = ctx.conditions, ctx.participants
    n_participants = len(participants)
    n_mixes, n_freqs = len(ctx.sign_vectors), len(ctx.cache_freqs)
    whole = args.selection_span == "whole"
    if whole:
        span = min(
            ctx.wavelet_sets[c].open(participants[0]).shape[-1] for c in conditions
        )
        if args.n_times is not None:
            span = min(span, args.n_times)
        span //= max(1, int(round(args.whole_bin_s * ctx.sfreq)))
    else:
        span = ctx.pre + ctx.post
    size_gb = 2 * n_participants * n_mixes * n_freqs * span * 4 / 1e9
    kind = "whole-recording" if whole else "onset"
    if size_gb > _TF_MAPS_MAX_GB:
        raise ValueError(
            f"the {kind} maps of {n_mixes} mixes would take {size_gb:.1f} GB; lower "
            "--max_components or use --signs plus"
            + (" or raise --whole_bin_s." if whole else ".")
        )
    _logger.info(
        f"tf_energy: {n_mixes} mixes x {n_freqs} bins, {kind} maps {size_gb:.2f} GB"
    )
    if any(lam != 0 for lam in args.lambdas):
        _logger.warning(
            "--lambdas does not enter the tf_energy pick; it only marks the 40 Hz "
            "score's picks in mix_landscape_snr40."
        )

    # ---- 5. the components at every bin, every mix's TF map ------------------
    sources = _component_tf_sources(args, ctx)
    whole_times = None
    if whole:
        maps, whole_times = _all_mix_whole_maps(sources, ctx, args.whole_bin_s)
    else:
        maps = {
            c: _all_mix_onset_maps(sources[c], ctx.geometry[c][0], ctx)
            for c in conditions
        }
        # The mixed-after-cutting maps against the drawn path's at.baseline_tf_map.
        direct = at.baseline_tf_map(
            cc.mix_sources(sources[conditions[0]][0], ctx.sign_vectors[-1:]),
            ctx.geometry[conditions[0]][0],
            ctx.pre,
            ctx.post,
            ctx.baseline_mask,
        )
        _logger.info(
            "consistency: onset map mixed after cutting vs baseline_tf_map, max |Δ| = "
            f"{float(np.max(np.abs(direct[0] - maps[conditions[0]][0, -1]))):.2e}"
        )
        del direct
    del sources

    # ---- 6. per window: rank on the TF map; per 40 Hz selection: test --------
    rng = np.random.default_rng(args.seed)
    plots_dir = ProjectPaths.analysis_plots_dir(
        STAGE,
        f"{ctx.store_condition.value}_{ctx.music_type.value}",
        spectrum=_spectrum(args),
        analysis_type=ctx.variant.value,
        n_pca=args.n_pca,
        root=args.save_dir,
    )
    if ctx.baseline_token:
        plots_dir = plots_dir / ctx.baseline_token
    plots_dir = plots_dir / ("tf_energy_whole" if whole else "tf_energy")
    prefix = "" if args.band is None else f"{args.band}_"
    tag = f"{ctx.variant.value}, n={n_participants}" + (
        ", picked on the whole recording" if whole else ""
    )
    span_text = "whole recording" if whole else "window"
    every_frames, best_rows, top_rows = [], [], []
    arrays: dict[str, np.ndarray] = {}
    draws: list[dict] = []
    specs: list[_DrawSpec] = []
    no_flips = np.zeros((1, n_participants), dtype=bool)
    ranked: tuple | None = None
    for window, mask in ctx.windows.items():
        # One ranking on the whole recording serves every window's 40 Hz test.
        if ranked is None or not whole:
            if whole:
                placebo_maps, psilocybin_maps = (maps[c] for c in conditions)
                map_times, rank_key = whole_times, "whole"
            else:
                placebo_maps, psilocybin_maps = (maps[c][..., mask] for c in conditions)
                map_times, rank_key = ctx.times[mask], window
            result = cc.tf_energy_scores(
                placebo_maps,
                psilocybin_maps,
                n_top=args.draw_top,
                n_permutations=args.n_permutations,
                rng=rng,
                selection_null=not args.no_null,
            )
            choices = None
            if not args.no_null:
                choices = cc.tf_energy_leave_one_out(placebo_maps, psilocybin_maps)
            ranked = (result, choices, map_times, rank_key)
            del placebo_maps, psilocybin_maps
        result, choices, map_times, rank_key = ranked
        top = result.order[: args.draw_top]
        if choices is not None:
            arrays[f"loo_choices__{rank_key}"] = choices
            arrays[f"null_top__{rank_key}"] = result.null_top
            arrays[f"null_flips__{rank_key}"] = result.null_flips
        arrays[f"score__{rank_key}"] = result.score
        arrays[f"freq_profile__{rank_key}"] = result.freq_profile
        arrays[f"t_top__{rank_key}"] = result.t_obs[top].astype(np.float32)
        arrays[f"times__{rank_key}"] = map_times
        table = cc.tf_energy_table(result, ctx.sign_vectors, prefix=COMPONENT_PREFIX)
        _logger.info(
            f"[{window}{', ranked on the whole recording' if whole else ''}] "
            "TF-energy ranking: "
            + "; ".join(
                f"{cc.mix_label(ctx.sign_vectors[m], COMPONENT_PREFIX)} "
                f"S={result.score[m]:.3f}"
                for m in top
            )
            + (
                f" ({int((choices == top[0]).sum())}/{n_participants} leave-one-out "
                "folds pick the winner)"
                if choices is not None
                else ""
            )
        )

        for selection in ctx.selections:
            placebo, psilocybin = (values[c][(selection, window)] for c in conditions)
            test = cc.selected_mix_test(
                result.null_top if result.null_top is not None else top[None, :],
                result.null_flips if result.null_flips is not None else no_flips,
                placebo,
                psilocybin,
            )
            oriented = ctx.sign_vectors * test.orientation[:, None].astype(np.int8)
            labels = [cc.mix_label(s, COMPONENT_PREFIX) for s in oriented]
            table[f"members__{selection}"] = labels
            table[f"pooled40__{selection}"] = test.pooled
            table[f"pl_minus_ps40__{selection}"] = test.mean_diff
            table[f"t40__{selection}"] = test.t
            key = f"{selection}__{window}"
            arrays[f"placebo__{key}"] = placebo
            arrays[f"psilocybin__{key}"] = psilocybin
            arrays[f"orientation__{key}"] = test.orientation
            if not args.no_null:
                arrays[f"t40_null__{key}"] = test.t_null

            cell = {
                "variant": ctx.variant.value,
                "selection": selection,
                "window": window,
            }
            oriented_diff = test.orientation[None, :] * (placebo - psilocybin)
            rows = []
            for r, m in enumerate(top):
                wilcoxon = at.paired_test(oriented_diff[:, m], "greater")
                rows.append(
                    {
                        **cell,
                        "rank": r + 1,
                        "mix": int(m),
                        "members": labels[m],
                        "n_members": int(np.count_nonzero(oriented[m])),
                        "score": result.score[m],
                        "pooled40": test.pooled[m],
                        "pooled40_t": test.pooled_t[m],
                        "pl_minus_ps40": test.mean_diff[m],
                        "t40": test.t[m],
                        "wilcoxon_p_in_sample": wilcoxon["p"],
                        "same_sign": wilcoxon["same sign"],
                        "p_joint": np.nan if args.no_null else test.p[r],
                        "loo_picks": (
                            np.nan if choices is None else int((choices == m).sum())
                        ),
                    }
                )
            top_rows.extend(rows)
            best = {**rows[0], "n_participants": n_participants}
            held_out, loo_p = None, np.nan
            if choices is not None:
                held_out = cc.held_out_contrast(choices, placebo, psilocybin)
                loo = at.paired_test(held_out, "greater")
                loo_p = loo["p"]
                best |= {
                    "n_relabellings": int(result.null_flips.shape[0]),
                    "loo_wilcoxon_p": loo_p,
                    "loo_median": loo["median"],
                    "loo_same_sign": loo["same sign"],
                }
                arrays[f"loo_held_out__{key}"] = held_out
            best_rows.append(best)
            _logger.info(
                f"[{selection}, {window}] pick {best['members']}: pooled "
                f"{best['pooled40']:.3f} (t {best['pooled40_t']:.2f}), Pl−Ps "
                f"{best['pl_minus_ps40']:+.3f} (t {best['t40']:+.2f}), Wilcoxon p "
                f"{best['wilcoxon_p_in_sample']:.4f} (in-sample)"
                + (
                    f", joint p {best['p_joint']:.4f} (the TF pick redone under "
                    f"{best['n_relabellings']} relabellings), LOO p {loo_p:.4f}"
                    if choices is not None
                    else ""
                )
            )
            if abs(best["pooled40_t"]) < 2.0:
                _logger.warning(
                    f"[{selection}, {window}] the pick's pooled response is weak "
                    f"(t = {best['pooled40_t']:.2f}): its orientation, and so the "
                    "one-sided test, rest on little."
                )
            # The snr40 landscape of the same cell: the TF pick (pooled-oriented)
            # against the mixes the 40 Hz score itself would pick at each λ.
            snr40_signs, snr40_pl, snr40_ps = ctx.sign_vectors, placebo, psilocybin
            tf_pick = int(top[0])
            if args.signs == "both":
                snr40_signs, snr40_pl, snr40_ps = cc.with_negations(
                    ctx.sign_vectors, placebo, psilocybin
                )
                if test.orientation[tf_pick] < 0:
                    tf_pick += len(ctx.sign_vectors)
            snr40_table = cc.mix_table(
                snr40_signs, snr40_pl, snr40_ps, args.lambdas, prefix=COMPONENT_PREFIX
            )
            snr40_best = {"TF-energy pick": tf_pick}
            for lam in args.lambdas:
                at_lam = snr40_table[snr40_table["lambda"] == lam].set_index("mix")
                snr40_best[f"40 Hz λ={lam:g}"] = int(at_lam["rank"].idxmin())
                _logger.info(
                    f"[{selection}, {window}] the TF pick ranks "
                    f"{int(at_lam.loc[tf_pick, 'rank'])}/{len(at_lam)} on the 40 Hz "
                    f"score at λ={lam:g} (its pick: "
                    f"{at_lam.loc[snr40_best[f'40 Hz λ={lam:g}'], 'members']})"
                )
            names = [f"{MIX_PREFIX} {r + 1}: {labels[m]}" for r, m in enumerate(top)]
            cell_tag = f"{tag}, {selection}, {window}"
            draws.append(
                {
                    "selection": selection,
                    "window": window,
                    "result": result,
                    "test": test,
                    "top": top,
                    "names": names,
                    "oriented": oriented,
                    "choices": choices,
                    "held_out": held_out,
                    "loo_p": loo_p,
                    "shown_p": [
                        row["wilcoxon_p_in_sample"] if args.no_null else row["p_joint"]
                        for row in rows
                    ],
                    "placebo": placebo,
                    "psilocybin": psilocybin,
                    "times": map_times,
                    "table": table,
                    "snr40_table": snr40_table,
                    "snr40_best": snr40_best,
                    "tag": cell_tag,
                }
            )
            specs.append(
                _DrawSpec(
                    selection=selection,
                    window=window,
                    keys=[tuple(int(x) for x in oriented[m]) for m in top],
                    scores=result.score[top],
                    out_dir=plots_dir / selection / window,
                    prefix=prefix,
                    tag=cell_tag,
                    score_name="TF energy S",
                    alternative="greater",
                )
            )
        every_frames.append(table.assign(variant=ctx.variant.value, window=window))

    # ---- 7. tables -----------------------------------------------------------
    band_token = _spectrum(args) if args.band is None else args.band
    stem = (
        "component_combination_tf_energy"
        + ("_whole" if whole else "")
        + (f"_{ctx.baseline_token}" if ctx.baseline_token else "")
    )
    csv_path = (
        _results_root(args, ctx.experiment)
        / f"{stem}__{ctx.variant.value}__{band_token}__pca{args.n_pca}.csv"
    )
    pd.concat(every_frames, ignore_index=True).to_csv(csv_path, index=False)
    best_path = csv_path.with_name(f"{csv_path.stem}__best.csv")
    pd.DataFrame(best_rows).to_csv(best_path, index=False)
    top_path = csv_path.with_name(f"{csv_path.stem}__top.csv")
    pd.DataFrame(top_rows).to_csv(top_path, index=False)
    save_npz_atomic(
        csv_path.with_suffix(".npz"),
        participants=np.asarray(participants),
        conditions=np.asarray(conditions),
        channel_names=np.asarray(ctx.store_channels),
        freqs=np.asarray(ctx.cache_freqs, dtype=float),
        sign_vectors=ctx.sign_vectors,
        filter_scales=ctx.scales,
        **arrays,
    )
    _logger.info(
        f"saved {csv_path}, {best_path.name}, {top_path.name} and {csv_path.stem}.npz"
    )
    if args.skip_plots:
        return

    # ---- 8. figures ------------------------------------------------------------
    for draw in draws:
        result, test, top = draw["result"], draw["test"], draw["top"]
        selection, cell_tag = draw["selection"], draw["tag"]
        cell_dir = plots_dir / selection / draw["window"]
        names = draw["names"]
        panel_names = [name.replace(": ", "\n") for name in names]
        orientation = test.orientation[top]
        ccp.plot_frequency_profiles(
            result.freq_profile[top],
            ctx.cache_freqs,
            names,
            marks=[args.center_freq],
            ylabel=f"mean moderated t² over the {span_text}",
            title=f"Where each mix's TF energy sits — {cell_tag}",
            save_path=cell_dir / f"{prefix}frequency_profiles.png",
        )
        ccp.plot_t_maps(
            orientation[:, None, None] * result.t_obs[top],
            ctx.cache_freqs,
            draw["times"],
            panel_names,
            result.score[top],
            xlabel="time in the recording (s)" if whole else "time from onset (s)",
            title=f"Moderated paired t, Placebo − Psilocybin — {cell_tag}",
            save_path=cell_dir / f"{prefix}t_maps.png",
        )
        table = draw["table"]
        ccp.plot_mix_landscape(
            table.assign(members=table[f"members__{selection}"]),
            {"TF-energy pick": int(top[0])},
            x="score",
            y=f"t40__{selection}",
            xlabel=f"TF energy S (mean moderated t² over the {span_text})",
            ylabel=f"{selection} paired t, Placebo − Psilocybin (oriented)",
            title=f"Every mix — {cell_tag}",
            save_path=cell_dir / f"{prefix}mix_landscape.png",
        )
        snr40_table = draw["snr40_table"]
        ccp.plot_mix_landscape(
            snr40_table[snr40_table["lambda"] == args.lambdas[0]],
            draw["snr40_best"],
            xlabel=f"mean Placebo {selection} value (pre-stimulus SD)",
            ylabel=f"mean Placebo − Psilocybin, {selection} (pre-stimulus SD)",
            title=f"Every mix on the 40 Hz axes — {cell_tag}",
            points=_continuous_points(continuous, selection, draw["window"]),
            save_path=cell_dir / f"{prefix}mix_landscape_snr40.png",
        )
        ccp.plot_paired_values(
            orientation[None, :] * draw["placebo"][:, top],
            orientation[None, :] * draw["psilocybin"][:, top],
            panel_names,
            conditions,
            draw["shown_p"],
            value_label=f"{selection} value (pre-stimulus SD, oriented)",
            title=f"Per participant, {selection} — {cell_tag}; p: "
            + ("in-sample Wilcoxon" if args.no_null else "selection-aware (rank r)"),
            save_path=cell_dir / f"{prefix}paired_values.png",
        )
        if draw["choices"] is not None:
            ccp.plot_selection_null(
                test.t_null[:, 0],
                [test.t_null[0, 0]],
                [names[0]],
                [test.p[0]],
                xlabel=f"{selection} paired t, Pl − Ps; histogram: each "
                "relabelling's own TF-energy pick",
                title=f"The 40 Hz test with the TF pick redone — {cell_tag}",
                save_path=cell_dir / f"{prefix}selection_null.png",
            )
            ccp.plot_leave_one_out(
                cc.component_pick_counts(draw["oriented"], draw["choices"]),
                draw["held_out"],
                orientation[0]
                * (draw["placebo"][:, top[0]] - draw["psilocybin"][:, top[0]]),
                participants,
                draw["loo_p"],
                component_prefix=COMPONENT_PREFIX,
                value_label=f"Pl − Ps, {selection}, oriented",
                title=f"Leave one participant out — {cell_tag}",
                save_path=cell_dir / f"{prefix}leave_one_out.png",
            )
        plt.close("all")
    del maps
    specs += _continuous_specs(continuous, plots_dir, prefix, tag, "greater")
    _draw_40hz_mixes(
        args, ctx, values, specs, None if continuous is None else continuous.expected
    )


@dataclass(frozen=True)
class _ContinuousCell:
    """One (selection, window, objective): the continuous optimum and the best
    binary mix."""

    fit: cc.ContinuousOptimum
    binary_key: tuple[int, ...]
    binary_score: float


@dataclass(frozen=True)
class _Continuous:
    """:func:`_run_continuous`' result."""

    cells: dict[tuple[str, str, str], _ContinuousCell]
    #: Weights key → cell → condition → ``(P,)`` values, for the drawn-mix check.
    expected: dict[tuple[float, ...], dict[tuple[str, str], dict[str, np.ndarray]]]


def _weights_key(weights: np.ndarray) -> tuple[float, ...]:
    return tuple(float(x) for x in weights)


def _component_trial_statistics(
    args: argparse.Namespace, ctx: _StoreContext, condition: str
) -> dict[tuple[str, str], cc.TrialStatistics]:
    """``(selection, window)`` → the K normalised filters' trial statistics.

    One cache pass, read as ``replicate_snr_values`` reads it: the cache z-scored
    (after ``log10`` for a log-power store), a selection's bins averaged, each filter
    projected and its trials cut at the grid's onsets.
    """
    wavelet_set = ctx.wavelet_sets[condition]
    channel_index = store_channel_index(wavelet_set, ctx.store_channels)
    available = wavelet_set.open(ctx.participants[0]).shape[-1]
    keep = available if args.n_times is None else min(args.n_times, available)
    read = np.unique(
        np.concatenate([np.asarray(b, dtype=int) for b in ctx.selections.values()])
    )
    positions = {
        name: np.searchsorted(read, np.asarray(bins, dtype=int))
        for name, bins in ctx.selections.items()
    }
    onsets = ctx.geometry[condition][0]
    contrasts = {(s, w): [] for s in ctx.selections for w in ctx.windows}
    covariances = {s: [] for s in ctx.selections}
    _logger.info(f"[{condition}] continuous weights: reading the trial statistics")
    subjects = iter_wavelet_subjects(
        wavelet_set, ctx.participants, freq_indices=read, n_times=keep
    )
    for _name, wide in subjects:
        if channel_index is not None:
            wide = wide[channel_index]
        fit = zscore_time(log10_power(wide)) if ctx.log_power else zscore_time(wide)
        for selection, at_bins in positions.items():
            trials, _ = at.cut_trials(
                ctx.normalised @ fit[:, at_bins].mean(axis=1), onsets, ctx.pre, ctx.post
            )
            by_window, covariance = cc.trial_statistics(
                trials, ctx.baseline_mask, ctx.windows
            )
            covariances[selection].append(covariance)
            for window, contrast in by_window.items():
                contrasts[(selection, window)].append(contrast)
    return {
        (s, w): cc.TrialStatistics(np.stack(c), np.stack(covariances[s]))
        for (s, w), c in contrasts.items()
    }


def _run_continuous(
    args: argparse.Namespace,
    ctx: _StoreContext,
    values: dict[str, dict[tuple[str, str], np.ndarray]],
) -> _Continuous:
    """The continuous-weight ceiling: per cell and ``--continuous_objectives`` entry,
    the weights ``c ∈ [−1, 1]^K`` that maximise it, beside the best binary mix of it.

    Chosen and scored on the same participants, so it is an in-sample ceiling; the
    leave-one-out reads (not with ``--no_null``) show how much of it holds out of
    sample, for the continuous weights and the binary pick alike.
    """
    conditions, participants = ctx.conditions, ctx.participants
    stats = {c: _component_trial_statistics(args, ctx, c) for c in conditions}
    # The single components come first, so the check always covers them.
    checked = ctx.sign_vectors[:_CONTINUOUS_CHECK]
    worst = max(
        float(
            np.nanmax(
                np.abs(
                    stats[c][cell].values(checked) - values[c][cell][:, : len(checked)]
                )
            )
        )
        for c in conditions
        for cell in values[c]
    )
    _logger.info(
        f"consistency: {len(checked)} mixes read from the trial statistics vs the "
        f"cache pass, max |Δ| = {worst:.2e}"
    )
    starts = cc.with_negations(ctx.sign_vectors)[0]
    comp_names = [f"{COMPONENT_PREFIX} {k + 1}" for k in range(starts.shape[1])]
    rng = np.random.default_rng(args.seed)
    rows, cells = [], {}
    for selection, window in values[conditions[0]]:
        placebo_stats, psilocybin_stats = (
            stats[c][(selection, window)] for c in conditions
        )
        signs, pl, ps = (
            ctx.sign_vectors,
            values[conditions[0]][(selection, window)],
            values[conditions[1]][(selection, window)],
        )
        if args.signs == "both":
            signs, pl, ps = cc.with_negations(signs, pl, ps)
        for objective in args.continuous_objectives:
            # Pl − Ps is tested in the stage's direction; the Placebo response > 0.
            alternative = (
                args.contrast_alternative if objective == "separation" else "greater"
            )
            binary = cc.mix_scores(pl, ps, 0.0)
            binary_score = cc.objective_values(pl, ps, objective).mean(axis=0)
            b = int(np.argmax(binary_score))
            fit = cc.optimise_weights(
                placebo_stats, psilocybin_stats, objective, starts=starts, rng=rng
            )
            test = at.paired_test(
                cc.objective_values(fit.placebo, fit.psilocybin, objective),
                alternative,
            )
            direction = signs[b] / np.linalg.norm(signs[b])
            row = {
                "variant": ctx.variant.value,
                "selection": selection,
                "window": window,
                "objective": objective,
                "members": cc.mix_label(fit.weights, COMPONENT_PREFIX),
                **{f"w_{n}": w for n, w in zip(comp_names, fit.weights)},
                "score": fit.score,
                "separation": fit.separation,
                "snr_placebo": fit.snr_placebo,
                "snr_psilocybin": fit.snr_psilocybin,
                "wilcoxon_p_in_sample": test["p"],
                "same_sign": test["same sign"],
                "binary_members": cc.mix_label(signs[b], COMPONENT_PREFIX),
                "binary_score": binary_score[b],
                "binary_separation": binary.separation[b],
                "binary_snr_placebo": binary.snr_placebo[b],
                "gain": fit.score - binary_score[b],
                "cosine_to_binary": float(
                    fit.weights @ direction / np.linalg.norm(fit.weights)
                ),
                "n_participants": len(participants),
            }
            loo_text = ""
            if not args.no_null:
                _, held_out = cc.continuous_leave_one_out(
                    placebo_stats, psilocybin_stats, objective, starts=starts, rng=rng
                )
                _, binary_held_out = cc.binary_leave_one_out(pl, ps, objective)
                loo = at.paired_test(held_out, alternative)
                binary_loo = at.paired_test(binary_held_out, alternative)
                row |= {
                    "loo_mean": held_out.mean(),
                    "loo_wilcoxon_p": loo["p"],
                    "binary_loo_mean": binary_held_out.mean(),
                    "binary_loo_wilcoxon_p": binary_loo["p"],
                }
                loo_text = (
                    f"; held out {held_out.mean():+.3f} (p {loo['p']:.4f}) vs binary "
                    f"{binary_held_out.mean():+.3f} (p {binary_loo['p']:.4f})"
                )
            rows.append(row)
            cells[(selection, window, objective)] = _ContinuousCell(
                fit=fit,
                binary_key=tuple(int(x) for x in signs[b]),
                binary_score=float(binary_score[b]),
            )
            _logger.info(
                f"[{selection}, {window}] {_OBJECTIVE_LABELS[objective]}: continuous "
                f"{row['members']} {fit.score:+.3f} (Pl−Ps {fit.separation:+.3f}, "
                f"Placebo {fit.snr_placebo:+.3f}) vs binary {row['binary_members']} "
                f"{binary_score[b]:+.3f}, cosine {row['cosine_to_binary']:.2f}"
                + loo_text
            )

    expected = {
        _weights_key(cell.fit.weights): {
            key: {c: stats[c][key].values(cell.fit.weights)[:, 0] for c in conditions}
            for key in values[conditions[0]]
        }
        for cell in cells.values()
    }
    band_token = _spectrum(args) if args.band is None else args.band
    stem = "component_combination_continuous" + (
        f"_{ctx.baseline_token}" if ctx.baseline_token else ""
    )
    csv_path = (
        _results_root(args, ctx.experiment)
        / f"{stem}__{ctx.variant.value}__{band_token}__pca{args.n_pca}.csv"
    )
    pd.DataFrame(rows).to_csv(csv_path, index=False)
    _logger.info(f"saved {csv_path}")
    return _Continuous(cells=cells, expected=expected)


def _continuous_points(
    continuous: _Continuous | None, selection: str, window: str
) -> dict[str, tuple[float, float]]:
    """The cell's continuous optima on the 40 Hz axes, ``(mean Placebo, Pl − Ps)``."""
    if continuous is None:
        return {}
    return {
        f"continuous, {_OBJECTIVE_LABELS[objective]}": (
            cell.fit.snr_placebo,
            cell.fit.separation,
        )
        for (s, w, objective), cell in continuous.cells.items()
        if (s, w) == (selection, window)
    }


def _continuous_specs(
    continuous: _Continuous | None,
    plots_dir: Path,
    prefix: str,
    tag: str,
    alternative: str,
) -> list[_DrawSpec]:
    """Per cell and objective, the continuous optimum beside the best binary mix."""
    if continuous is None:
        return []
    return [
        _DrawSpec(
            selection=selection,
            window=window,
            keys=[_weights_key(cell.fit.weights), cell.binary_key],
            scores=np.asarray([cell.fit.score, cell.binary_score]),
            out_dir=plots_dir / selection / window,
            prefix=f"{prefix}continuous__{objective}__",
            tag=f"{tag}, {selection}, {window}, {_OBJECTIVE_LABELS[objective]}",
            score_name=_OBJECTIVE_LABELS[objective],
            alternative=alternative,
            names=[
                f"Continuous: {cc.mix_label(cell.fit.weights, COMPONENT_PREFIX)}",
                f"Best binary: {cc.mix_label(cell.binary_key, COMPONENT_PREFIX)}",
            ],
        )
        for (selection, window, objective), cell in continuous.cells.items()
    ]


def _log_drawn_consistency(
    values: dict[str, dict[tuple[str, str], np.ndarray]],
    mix_values: dict[tuple[str, str], dict[str, np.ndarray]],
    sign_vectors: np.ndarray,
    drawn_signs: np.ndarray,
    conditions: list[str],
    expected: dict | None = None,
) -> None:
    """The drawn mixes' values from the second pass against the first.

    A continuous-weight mix is compared with its value from the trial statistics,
    *expected*: weights key → cell → condition → ``(P,)``.
    """
    index = {tuple(float(x) for x in s): i for i, s in enumerate(sign_vectors)}
    worst = worst_continuous = 0.0
    for cell, by_condition in mix_values.items():
        for d, signs in enumerate(drawn_signs):
            key = tuple(float(x) for x in signs)
            negated = tuple(-x for x in key)
            for c in conditions:
                if key in index or negated in index:
                    sign = 1.0 if key in index else -1.0
                    first = (
                        sign * values[c][cell][:, index[key if sign > 0 else negated]]
                    )
                    gap = float(np.max(np.abs(first - by_condition[c][:, d])))
                    worst = max(worst, gap)
                elif expected is not None and key in expected:
                    first = expected[key][cell][c]
                    gap = float(np.max(np.abs(first - by_condition[c][:, d])))
                    worst_continuous = max(worst_continuous, gap)
    _logger.info(
        f"consistency: drawn mixes, second read vs first, max |Δ| = {worst:.2e}"
        + (
            ""
            if expected is None
            else f"; continuous weights vs their trial statistics {worst_continuous:.2e}"
        )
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
