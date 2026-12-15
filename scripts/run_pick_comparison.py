"""
Stage 09 — every way of picking a CorrCA mix, compared on one footing.

Which weighting of a store's K CorrCA filters best captures the Placebo 40 Hz response,
and which best separates Placebo from Psilocybin? Each pick is made by one procedure
(``src/analysis/pick_comparison.py``):

* **space** — ``40hz``: the per-participant 40 Hz value of a (selection, window) cell;
  ``onset``: the onset-locked, baseline-normalised TF map of a window, **averaged over
  trials**; ``whole``: the whole recording's time-z-scored map, binned (no onsets);
* **criterion** — ``separation`` (Placebo − Psilocybin) or ``snr`` (Placebo alone): a
  signed mean on the 40 Hz value, the energy (mean moderated t² over the map) of the
  paired or the one-sample t on a map;
* **kind** — ``single`` (the best one component, ``±e_k``), ``binary`` (the enumerated
  sign vectors) or ``continuous`` (any direction ``c ∈ [−1, 1]^K``, screened and
  refined).

The tables and figures list each space's picks goal by goal (Pl − Ps, then Placebo
SNR), single, binary, continuous within each; the drawn picks are one row per goal.

Every pick is tested twice at 40 Hz (each ``--halfwidths`` selection, the 40 Hz bin
alone by default; each window),
one-sided, an energy pick first oriented by its pooled 40 Hz response (``--nulls``):

* ``separation`` — the paired t of Placebo − Psilocybin against condition swaps
  (``p_joint``);
* ``snr`` — the one-sample t of the Placebo value against per-participant sign flips
  of Placebo, Psilocybin kept (``p_joint_snr``): does the pick capture a Placebo
  response beyond what its selection finds in noise?

Each null redoes the whole procedure under every relabelling (all ``2^P``, or
``--n_permutations`` drawn), the continuous searches included, so each p pays for its
own selection. The leave-one-out read (``--no_loo`` skips it) gives each participant's
40 Hz Placebo value and Pl − Ps through the pick made without them.

The statistics are read once: the K filters' 40 Hz trials (one cache pass) and their
projections at every cache bin (a second pass), from which any weighting's value and
maps are exact. The relabellings run in ``--n_jobs`` processes.

Outputs::

    results/<experiment>/pick_comparison__<variant>__<spectrum>__pca<N>[__<spaces>].csv
        # per test cell x procedure: the pick (weights, members), its criterion,
        # 40 Hz Placebo / Pl − Ps / t / Wilcoxons, p_joint, p_joint_snr, both energies on the
        # window's onset map and on the whole map, the held-out reads
    results/<experiment>/pick_comparison__<variant>__<spectrum>__pca<N>[__<spaces>].npz
        # the relabellings, every procedure's pick under each, the tested t nulls,
        # the leave-one-out picks
    plots/09-component-combination/<Join>_<Music>/<spectrum>/<variant>/pca_<N>/
        [<baseline>/]pick_comparison/[<spaces>/]<selection>/<window>/
            pick_comparison.png, null_distributions{,_snr}.png, landscape_40hz.png,
            landscape_energy_onset.png, landscape_energy_whole.png,
            <space>__t_maps_{separation,snr}.png, and per space the drawn picks:
            <space>__{mix_membership, trial_course_by_{source,participant},
            mixed_{filter,pattern}_topomap, condition_mean_tf_maps{,_onset}}.png

Method and caveats: ``docs/analyses/09-component-combination/README.md``.

Example::

    python scripts/run_pick_comparison.py --runs tracks --n_pca 5 --n_jobs 32

``[<spaces>]`` appears only when ``--spaces`` is a subset (e.g. ``40hz``), so one job
per space writes beside, not over, the others.
"""

from __future__ import annotations

import argparse
import logging
import multiprocessing as mp
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless: no display on a compute node

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent.parent))

from scripts.analysis_common import CORRCA_LOG_OF  # noqa: E402
from scripts.run_assr_snr_grid import _stimulus_interval  # noqa: E402
from scripts.run_component_combination import (  # noqa: E402
    _LABEL_DEPENDENT,
    COMPONENT_PREFIX,
    RUNS,
    STAGE,
    _component_tf_sources,
    _component_trial_statistics,
    _draw_40hz_mixes,
    _DrawSpec,
    _results_root,
    _spectrum,
    _StoreContext,
    _weights_key,
    build_store_context,
)
from scripts.run_corrca_snr_grid import (  # noqa: E402
    _STORE_CONDITIONS,
    _baseline_interval,
)
from src.analysis import assr_trials as at  # noqa: E402
from src.analysis import component_combination as cc  # noqa: E402
from src.analysis import iva_quality  # noqa: E402
from src.analysis import pick_comparison as pc  # noqa: E402
from src.definitions.constants import AssrEpoch, ProjectPaths  # noqa: E402
from src.definitions.fields import (  # noqa: E402
    ConditionVariants,
    CoordinateSystems,
    ExperimentNames,
    IvaVariants,
    MusicTypeVariants,
)
from src.io.saving import save_npz_atomic  # noqa: E402
from src.visualization import component_combination_plots as ccp  # noqa: E402

_logger = logging.getLogger(__name__)

SUBDIR = "pick_comparison"

#: Each null's p column, its t-null arrays in the npz, and its null figure's stem.
_P_COLUMNS = {"separation": "p_joint", "snr": "p_joint_snr"}
_NULL_ARRAY = {"separation": "t_null", "snr": "t_null_snr"}
_NULL_FIGURE = {"separation": "null_distributions", "snr": "null_distributions_snr"}
_NULL_XLABEL = {
    "separation": "paired t, Pl − Ps",
    "snr": "one-sample t, Placebo",
}

#: Set before the worker processes fork, which inherit it.
_WORK: dict = {}


def _spaces_token(args: argparse.Namespace) -> str:
    """'' for every space, else e.g. '40hz' or '40hz-onset', so per-space jobs of
    one store do not overwrite each other's outputs."""
    spaces = [s for s in pc.SPACES if s in args.spaces]
    return "" if len(spaces) == len(pc.SPACES) else "-".join(spaces)


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Stage 09: every way of picking a CorrCA mix (40 Hz value, onset "
        "TF energy, whole-recording TF energy; Pl − Ps or Placebo SNR; single "
        "component, binary or continuous), each tested at 40 Hz with its selection "
        "redone under every relabelling.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    stored = parser.add_argument_group("the stored decomposition to read")
    stored.add_argument("--experiment", default=ExperimentNames.ASSR.value)
    stored.add_argument("--runs", nargs="+", default=["tracks"], choices=list(RUNS))
    stored.add_argument("--log_power", action="store_true")
    stored.add_argument("--music_type", default=MusicTypeVariants.ASSR.value)
    stored.add_argument("--band", default=None)
    stored.add_argument("--n_pca", type=int, default=5)
    stored.add_argument("--store_dir", type=Path, default=None)
    stored.add_argument("--max_components", type=int, default=None)

    data = parser.add_argument_group("the wavelet cache and the cohort")
    data.add_argument("--wavelet_data_dir", type=Path, default=None)
    data.add_argument("--concat_dir", type=Path, default=None)
    data.add_argument(
        "--coordinate_system", default=CoordinateSystems.HYDROGEL_257_NO_FIDUCIALS.value
    )
    data.add_argument("--mask_sum", action="store_true")
    data.add_argument("--lenient_mask", action="store_true")
    data.add_argument("--n_subjects", type=int, default=None)
    data.add_argument("--n_times", type=int, default=None)

    picks = parser.add_argument_group("the procedures")
    picks.add_argument(
        "--spaces",
        nargs="+",
        default=list(pc.SPACES),
        choices=list(pc.SPACES),
        help="40hz: the 40 Hz value; onset: each window's trial-mean onset map; "
        "whole: the whole recording's binned map.",
    )
    picks.add_argument(
        "--criteria", nargs="+", default=list(pc.CRITERIA), choices=list(pc.CRITERIA)
    )
    picks.add_argument(
        "--kinds",
        nargs="+",
        default=list(pc.KINDS),
        choices=list(pc.KINDS),
        help="single: the best one component; binary: the best sign vector; "
        "continuous: the best direction.",
    )
    picks.add_argument(
        "--signs",
        default="both",
        choices=list(cc.SIGN_MODES),
        help="The binary mixes: both (+1/0/-1) or plus (+1/0). Continuous picks "
        "range over every direction either way.",
    )
    picks.add_argument("--whole_bin_s", type=float, default=0.2)
    picks.add_argument(
        "--search_random",
        type=int,
        default=512,
        help="Random directions every continuous search screens (beside the binary "
        "mixes), the same in every relabelling.",
    )
    picks.add_argument("--search_refine", type=int, default=3)
    picks.add_argument(
        "--search_maxiter",
        type=int,
        default=200,
        help="Nelder-Mead iterations per component in each refinement.",
    )

    test = parser.add_argument_group("the 40 Hz test")
    test.add_argument("--center_freq", type=float, default=iva_quality.ASSR_FREQ)
    test.add_argument(
        "--halfwidths",
        type=float,
        nargs="+",
        default=[0.0],
        help="Half-widths (Hz) of the tested selections around --center_freq: 0 is "
        "the 40 Hz bin alone.",
    )
    test.add_argument(
        "--stimulus_intervals",
        type=_stimulus_interval,
        nargs="+",
        default=[(0.0, AssrEpoch.STIMULUS_DURATION_S)],
    )
    test.add_argument("--baseline", type=_baseline_interval, default=None)
    test.add_argument("--alpha", type=float, default=0.05)
    test.add_argument(
        "--nulls",
        nargs="+",
        default=list(pc.NULLS),
        choices=list(pc.NULLS),
        help="separation: Pl > Ps against condition swaps (p_joint); snr: Placebo > 0 "
        "against Placebo sign flips (p_joint_snr). Each costs one full pass.",
    )
    test.add_argument("--no_null", action="store_true", help="Only the observed picks.")
    test.add_argument("--no_loo", action="store_true")
    test.add_argument(
        "--n_permutations",
        type=int,
        default=None,
        help="Draw this many relabellings instead of all 2^P.",
    )
    test.add_argument("--seed", type=int, default=0)
    test.add_argument(
        "--n_jobs",
        type=int,
        default=1,
        help="Processes for the relabellings and the leave-one-out folds.",
    )

    output = parser.add_argument_group("output")
    output.add_argument("--save_dir", type=Path, default=None)
    output.add_argument("--results_dir", type=Path, default=None)
    output.add_argument("--skip_tf_maps", action="store_true")
    output.add_argument("--skip_plots", action="store_true")
    output.add_argument("--log_level", default="INFO")
    return parser


def run(args: argparse.Namespace) -> None:
    """Compare the picks of every selected run's store, one store after another."""
    if args.whole_bin_s <= 0:
        raise ValueError(f"--whole_bin_s must be positive; got {args.whole_bin_s}.")
    for name in args.runs:
        variant = RUNS[name]
        if args.log_power:
            variant = CORRCA_LOG_OF[variant]
        run_store(
            args, variant, _STORE_CONDITIONS[RUNS[name]], log_power=args.log_power
        )


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------


def _onset_statistics(
    sources: dict[str, np.ndarray], ctx: _StoreContext
) -> dict[tuple[str, ...], tuple[pc.MapStatistics, pc.MapStatistics]]:
    """``("onset", window)`` → per condition, the trial-mean onset map statistics."""
    out = {}
    for window, mask in ctx.windows.items():
        pair = []
        for condition in ctx.conditions:
            numerators, covariances = [], []
            for recording in sources[condition]:
                trials, _ = at.cut_trials(
                    recording, ctx.geometry[condition][0], ctx.pre, ctx.post
                )
                numerator, covariance = pc.onset_map_statistics(
                    trials, ctx.baseline_mask, mask
                )
                numerators.append(numerator)
                covariances.append(covariance)
            pair.append(pc.MapStatistics(np.stack(numerators), np.stack(covariances)))
        out[("onset", window)] = tuple(pair)
    return out


def _whole_statistics(
    sources: dict[str, np.ndarray], ctx: _StoreContext, bin_s: float
) -> tuple[tuple[pc.MapStatistics, pc.MapStatistics], np.ndarray]:
    """The whole recording's binned component maps, both conditions on one timeline.

    :return: The pair, and ``(B,)`` each bin's centre in seconds.
    """
    first, second = (ctx.onsets[c] for c in ctx.conditions)
    if first.shape != second.shape or not np.array_equal(first, second):
        _logger.warning(
            "the conditions' stimulus sequences differ: the whole-recording "
            "Placebo − Psilocybin compares different moments of the paradigm."
        )
    n_samples = min(sources[c].shape[-1] for c in ctx.conditions)
    width = max(1, int(round(bin_s * ctx.sfreq)))
    n_bins = n_samples // width
    if n_bins < 2:
        raise ValueError(
            f"{n_samples} samples in {width}-sample bins leave {n_bins} bin(s)."
        )
    pair = []
    for condition in ctx.conditions:
        src = sources[condition][..., : n_bins * width]
        binned = src.reshape(*src.shape[:-1], n_bins, width).mean(axis=-1)
        pair.append(pc.MapStatistics(binned.astype(float)))
    _logger.info(
        f"whole-recording maps: {n_bins} bins of {width / ctx.sfreq:g} s "
        f"({n_bins * width / ctx.sfreq:.1f} s)"
    )
    return tuple(pair), (np.arange(n_bins) + 0.5) * width / ctx.sfreq


def _procedures(args: argparse.Namespace, ctx: _StoreContext) -> list[pc.Procedure]:
    cells = {
        "40hz": [(s, w) for s in ctx.selections for w in ctx.windows],
        "onset": [(w,) for w in ctx.windows],
        "whole": [()],
    }
    return [
        pc.Procedure(space, criterion, kind, cell)
        for space in args.spaces
        for cell in cells[space]
        for criterion in args.criteria
        for kind in args.kinds
    ]


# ---------------------------------------------------------------------------
# The relabellings and the leave-one-out folds, in worker processes
# ---------------------------------------------------------------------------


def _init_worker() -> None:
    from threadpoolctl import threadpool_limits

    threadpool_limits(1)


def _pick_rows(rows: list[int]) -> tuple[list[int], np.ndarray, np.ndarray]:
    """Every procedure's pick under the relabellings *rows* of the current null."""
    data, procedures, flips = _WORK["data"], _WORK["procedures"], _WORK["flips"]
    null = _WORK["null"]
    n_components = data.sign_vectors.shape[1]
    picks = np.empty((len(rows), len(procedures), n_components))
    scores = np.empty((len(rows), len(procedures)))
    for i, row in enumerate(rows):
        for j, procedure in enumerate(procedures):
            picks[i, j], scores[i, j] = pc.pick(procedure, data, flips[row], null)
    return rows, picks, scores


def _loo_rows(rows: list[int]) -> tuple[list[int], np.ndarray]:
    """Every procedure's pick without each participant of *rows*."""
    data, procedures = _WORK["data"], _WORK["procedures"]
    n_participants = data.binary_values[next(iter(data.binary_values))][0].shape[0]
    picks = np.empty((len(rows), len(procedures), data.sign_vectors.shape[1]))
    for i, p in enumerate(rows):
        subset = data.subset(np.arange(n_participants) != p)
        for j, procedure in enumerate(procedures):
            picks[i, j] = pc.pick(procedure, subset)[0]
    return rows, picks


def _map_rows(
    function, n_rows: int, n_jobs: int, what: str
) -> list[tuple[list[int], ...]]:
    """Run *function* over ``range(n_rows)`` in chunks, logging progress."""
    chunk = max(1, int(np.ceil(n_rows / max(1, 4 * n_jobs))))
    chunks = [list(range(i, min(i + chunk, n_rows))) for i in range(0, n_rows, chunk)]
    started, done, out = time.time(), 0, []
    report = max(1, len(chunks) // 10)
    if n_jobs <= 1:
        results = (function(rows) for rows in chunks)
        for k, result in enumerate(results):
            out.append(result)
            done += len(result[0])
            if (k + 1) % report == 0:
                _log_progress(what, done, n_rows, started)
        return out
    with ProcessPoolExecutor(
        max_workers=n_jobs, mp_context=mp.get_context("fork"), initializer=_init_worker
    ) as pool:
        futures = [pool.submit(function, rows) for rows in chunks]
        for k, future in enumerate(as_completed(futures)):
            result = future.result()
            out.append(result)
            done += len(result[0])
            if (k + 1) % report == 0:
                _log_progress(what, done, n_rows, started)
    return out


def _log_progress(what: str, done: int, total: int, started: float) -> None:
    elapsed = time.time() - started
    eta = elapsed / done * (total - done)
    _logger.info(f"{what}: {done}/{total} in {elapsed:.0f} s (about {eta:.0f} s left)")


# ---------------------------------------------------------------------------
# One store
# ---------------------------------------------------------------------------


def run_store(
    args: argparse.Namespace,
    variant: IvaVariants,
    store_condition: ConditionVariants,
    *,
    log_power: bool,
) -> None:
    """Build the statistics, run every procedure under every relabelling, test, draw."""
    ctx = build_store_context(args, variant, store_condition, log_power=log_power)
    if ctx is None:
        return
    conditions, participants = ctx.conditions, ctx.participants
    n_participants, n_components = len(participants), ctx.normalised.shape[0]
    if variant in _LABEL_DEPENDENT:
        _logger.warning(
            f"{variant.value} saw the labels when it was fitted: every p_joint is "
            "approximate."
        )

    # ---- statistics -----------------------------------------------------------
    stats40 = {c: _component_trial_statistics(args, ctx, c) for c in conditions}
    # Both maps whatever --spaces picks on: every pick is scored on both, so the
    # tables of per-space jobs carry the same columns.
    sources = _component_tf_sources(args, ctx)
    maps: dict[tuple[str, ...], tuple[pc.MapStatistics, pc.MapStatistics]] = (
        _onset_statistics(sources, ctx)
    )
    maps[("whole",)], whole_times = _whole_statistics(sources, ctx, args.whole_bin_s)
    del sources
    rng = np.random.default_rng(args.seed)
    data = pc.PickData.build(
        sign_vectors=ctx.sign_vectors,
        signed_vectors=(
            cc.with_negations(ctx.sign_vectors)[0]
            if args.signs == "both"
            else ctx.sign_vectors
        ),
        values={
            cell: (stats40[conditions[0]][cell], stats40[conditions[1]][cell])
            for cell in stats40[conditions[0]]
        },
        maps=maps,
        directions=rng.normal(size=(args.search_random, n_components)),
        n_refine=args.search_refine,
        maxiter_per_component=args.search_maxiter,
    )
    procedures = _procedures(args, ctx)
    _logger.info(
        f"{variant.value}: {len(procedures)} procedures, {n_components} components, "
        f"{len(ctx.sign_vectors)} binary mixes (--signs {args.signs})"
    )

    # ---- every procedure under every relabelling --------------------------------
    if args.no_null:
        flips = np.zeros((1, n_participants), dtype=bool)
    else:
        exact = args.n_permutations is None or 2**n_participants <= args.n_permutations
        flips = cc.swap_patterns(
            n_participants, None if exact else args.n_permutations, rng
        )
    # Row 0 of either null is the observed data, so its picks are the observed ones.
    nulls = ["separation"] if args.no_null else list(args.nulls)
    _WORK.update(data=data, procedures=procedures, flips=flips)
    n_relabellings = len(flips)
    null_picks: dict[str, np.ndarray] = {}
    for null in nulls:
        _WORK["null"] = null
        picks = np.empty((n_relabellings, len(procedures), n_components))
        scores = np.empty((n_relabellings, len(procedures)))
        _logger.info(
            f"{null} null: picking under {n_relabellings} relabelling(s) on "
            f"{args.n_jobs} process(es)"
        )
        for rows, block, block_scores in _map_rows(
            _pick_rows, n_relabellings, args.n_jobs, f"{null} relabellings"
        ):
            picks[rows], scores[rows] = block, block_scores
        null_picks[null] = picks
    observed = picks[0]
    loo = None
    if not args.no_loo and n_participants >= 3:
        loo = np.empty((n_participants, len(procedures), n_components))
        for rows, block in _map_rows(
            _loo_rows, n_participants, args.n_jobs, "leave-one-out folds"
        ):
            loo[rows] = block
    _WORK.clear()

    # ---- tests, per 40 Hz selection and window -----------------------------------
    comp_names = [f"{COMPONENT_PREFIX} {k + 1}" for k in range(n_components)]
    rows_out, arrays, cells_out = [], {}, []
    for selection in ctx.selections:
        for window in ctx.windows:
            placebo_stats, psilocybin_stats = data.values[(selection, window)]
            applicable = [
                j
                for j, proc in enumerate(procedures)
                if (proc.space == "40hz" and proc.cell == (selection, window))
                or (proc.space == "onset" and proc.cell == (window,))
                or proc.space == "whole"
            ]
            cell_rows = []
            for j in applicable:
                proc = procedures[j]
                t_nulls, orientation = {}, None
                for null in nulls:
                    t_nulls[null], orientation = pc.tested_t(
                        null_picks[null][:, j],
                        flips,
                        placebo_stats,
                        psilocybin_stats,
                        orient=not proc.signed,
                        null=null,
                    )
                weights = orientation[0] * observed[j]
                pl = placebo_stats.values(weights)[:, 0]
                ps = psilocybin_stats.values(weights)[:, 0]
                d = pl - ps
                separation_test = at.paired_test(pl - ps, "greater")
                placebo_test = at.paired_test(pl, "greater")
                row = {
                    "variant": variant.value,
                    "selection": selection,
                    "window": window,
                    "procedure": proc.key,
                    "label": proc.label,
                    "space": proc.space,
                    "criterion": proc.criterion,
                    "kind": proc.kind,
                    "members": cc.mix_label(weights, COMPONENT_PREFIX),
                    **{f"w_{n}": w for n, w in zip(comp_names, weights)},
                    "criterion_score": scores[0, j],
                    "placebo40": pl.mean(),
                    "placebo40_t": float(
                        cc.t_from_sums(pl.sum(), (pl**2).sum(), n_participants)
                    ),
                    "placebo40_wilcoxon_p": placebo_test["p"],
                    "psilocybin40": ps.mean(),
                    "separation40": (pl - ps).mean(),
                    "t40": float(cc.t_from_sums(d.sum(), (d**2).sum(), n_participants)),
                    "wilcoxon_p_in_sample": separation_test["p"],
                    "same_sign": separation_test["same sign"],
                    **{
                        column: (
                            pc.joint_p(t_nulls[null])
                            if null in t_nulls and n_relabellings > 1
                            else np.nan
                        )
                        for null, column in _P_COLUMNS.items()
                    },
                    "n_relabellings": n_relabellings,
                    "n_participants": n_participants,
                }
                for key, (pl_maps, ps_maps) in data.maps.items():
                    if key[0] == "onset" and key[1] != window:
                        continue
                    for criterion in pc.CRITERIA:
                        row[f"energy_{criterion}_{key[0]}"] = float(
                            pc.map_energy(
                                pl_maps.maps(weights), ps_maps.maps(weights), criterion
                            )[0]
                        )
                if loo is not None:
                    held_sep, held_pl = pc.held_out(
                        loo[:, j],
                        placebo_stats,
                        psilocybin_stats,
                        orient=not proc.signed,
                    )
                    row |= {
                        "loo_placebo40": held_pl.mean(),
                        "loo_placebo40_wilcoxon_p": at.paired_test(held_pl, "greater")[
                            "p"
                        ],
                        "loo_separation40": held_sep.mean(),
                        "loo_wilcoxon_p": at.paired_test(held_sep, "greater")["p"],
                    }
                    arrays[f"loo_held_out__{selection}__{window}__{proc.key}"] = (
                        held_sep
                    )
                for null, t_null in t_nulls.items():
                    arrays[
                        f"{_NULL_ARRAY[null]}__{selection}__{window}__{proc.key}"
                    ] = t_null
                cell_rows.append(row)
                _logger.info(
                    f"[{selection}, {window}] {proc.label}: {row['members']}; Placebo "
                    f"{row['placebo40']:+.3f} (t {row['placebo40_t']:.2f}), Pl−Ps "
                    f"{row['separation40']:+.3f} (t {row['t40']:+.2f}); p_joint "
                    f"Pl−Ps {row['p_joint']:.4f}, Placebo {row['p_joint_snr']:.4f}"
                    + (
                        f"; held out Placebo {row['loo_placebo40']:+.3f}, Pl−Ps "
                        f"{row['loo_separation40']:+.3f}"
                        if loo is not None
                        else ""
                    )
                )
            # Each continuous pick against the binary pick of its own procedure.
            for row in cell_rows:
                if row["kind"] != "continuous":
                    continue
                twin = next(
                    (
                        r
                        for r in cell_rows
                        if r["kind"] == "binary"
                        and (r["space"], r["criterion"])
                        == (row["space"], row["criterion"])
                    ),
                    None,
                )
                if twin is not None:
                    a = np.array([row[f"w_{n}"] for n in comp_names])
                    b = np.array([twin[f"w_{n}"] for n in comp_names])
                    row["cosine_to_binary"] = float(
                        a @ b / (np.linalg.norm(a) * np.linalg.norm(b))
                    )
            rows_out.extend(cell_rows)
            cells_out.append((selection, window, applicable))

    # ---- tables ------------------------------------------------------------------
    band_token = _spectrum(args) if args.band is None else args.band
    stem = "pick_comparison" + (f"_{ctx.baseline_token}" if ctx.baseline_token else "")
    spaces = _spaces_token(args)
    csv_path = (
        _results_root(args, ctx.experiment)
        / f"{stem}__{variant.value}__{band_token}__pca{args.n_pca}"
        f"{f'__{spaces}' if spaces else ''}.csv"
    )
    table = pd.DataFrame(rows_out)
    table.to_csv(csv_path, index=False)
    save_npz_atomic(
        csv_path.with_suffix(".npz"),
        participants=np.asarray(participants),
        conditions=np.asarray(conditions),
        freqs=np.asarray(ctx.cache_freqs, dtype=float),
        sign_vectors=ctx.sign_vectors,
        procedures=np.asarray([f"{p.key}__{'__'.join(p.cell)}" for p in procedures]),
        flips=flips,
        nulls=np.asarray(nulls),
        **{f"picks__{n}": v.astype(np.float32) for n, v in null_picks.items()},
        criterion_scores=scores[0],
        **({} if loo is None else {"loo_picks": loo.astype(np.float32)}),
        **({} if whole_times is None else {"whole_times": whole_times}),
        **arrays,
    )
    _logger.info(f"saved {csv_path} and {csv_path.stem}.npz")
    if args.skip_plots:
        return
    _draw(args, ctx, data, procedures, table, arrays, cells_out, whole_times)


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------


def _draw(
    args: argparse.Namespace,
    ctx: _StoreContext,
    data: pc.PickData,
    procedures: list[pc.Procedure],
    table: pd.DataFrame,
    arrays: dict[str, np.ndarray],
    cells: list[tuple[str, str, list[int]]],
    whole_times: np.ndarray | None,
) -> None:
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
    plots_dir = plots_dir / SUBDIR
    if spaces := _spaces_token(args):
        plots_dir = plots_dir / spaces
    prefix = "" if args.band is None else f"{args.band}_"
    tag = f"{ctx.variant.value}, n={len(ctx.participants)}"
    comp_names = [f"{COMPONENT_PREFIX} {k + 1}" for k in range(ctx.normalised.shape[0])]
    conditions = ctx.conditions
    specs: list[_DrawSpec] = []
    drawn: dict[tuple[float, ...], np.ndarray] = {}

    for selection, window, applicable in cells:
        cell_dir = plots_dir / selection / window
        cell_tag = f"{tag}, {selection}, {window}"
        rows = table[(table["selection"] == selection) & (table["window"] == window)]
        weights = {
            row["procedure"]: np.array([row[f"w_{n}"] for n in comp_names])
            for _, row in rows.iterrows()
        }
        ccp.plot_pick_comparison(
            rows,
            alpha=args.alpha,
            title=f"Every pick, tested at {selection} — {cell_tag}",
            save_path=cell_dir / f"{prefix}pick_comparison.png",
        )
        for null, column in _P_COLUMNS.items():
            if not rows[column].notna().any():
                continue
            ccp.plot_null_grid(
                [
                    (
                        procedures[j].label,
                        arrays[
                            f"{_NULL_ARRAY[null]}__{selection}__{window}__"
                            f"{procedures[j].key}"
                        ],
                        float(
                            rows.loc[
                                rows["procedure"] == procedures[j].key, column
                            ].iloc[0]
                        ),
                    )
                    for j in applicable
                ],
                xlabel=f"{selection} {_NULL_XLABEL[null]} (each relabelling's own "
                "pick)",
                title=f"Selection-aware nulls, {pc.NULL_LABELS[null]} — {cell_tag}",
                save_path=cell_dir / f"{prefix}{_NULL_FIGURE[null]}.png",
            )
            plt.close("all")

        # The 40 Hz landscape: every binary mix, every pick.
        placebo, psilocybin = data.binary_values[(selection, window)]
        landscape = cc.mix_table(
            data.signed_vectors, placebo, psilocybin, [0.0], prefix=COMPONENT_PREFIX
        )
        stars, points = _marks(
            rows, weights, data.signed_vectors, "placebo40", "separation40"
        )
        ccp.plot_mix_landscape(
            landscape,
            stars,
            points=points,
            title=f"Every binary mix and every pick on the 40 Hz axes — {cell_tag}",
            save_path=cell_dir / f"{prefix}landscape_40hz.png",
        )
        plt.close("all")

        # The energy landscapes: both energies of every binary mix, every pick.
        for key, (pl_maps, ps_maps) in data.maps.items():
            if key[0] == "onset" and key[1] != window:
                continue
            pl_binary, ps_binary = data.binary_maps[key]
            energy_table = pd.DataFrame(
                {
                    "mix": np.arange(len(data.sign_vectors)),
                    "members": [
                        cc.mix_label(s, COMPONENT_PREFIX) for s in data.sign_vectors
                    ],
                    "n_members": np.count_nonzero(data.sign_vectors, axis=1),
                    "energy_snr": pc.map_energy(pl_binary, ps_binary, "snr"),
                    "energy_separation": pc.map_energy(
                        pl_binary, ps_binary, "separation"
                    ),
                }
            )
            canonical = {proc: _canonical(w) for proc, w in weights.items()}
            stars, points = _marks(
                rows,
                canonical,
                data.sign_vectors,
                f"energy_snr_{key[0]}",
                f"energy_separation_{key[0]}",
            )
            span = (
                "the window's onset map" if key[0] == "onset" else "the whole recording"
            )
            ccp.plot_mix_landscape(
                energy_table,
                stars,
                points=points,
                x="energy_snr",
                y="energy_separation",
                xlabel=f"Placebo SNR energy (mean one-sample t̃² over {span})",
                ylabel=f"Pl − Ps energy (mean paired t̃² over {span})",
                title=f"Every binary mix and every pick on the energies — {cell_tag}",
                save_path=cell_dir / f"{prefix}landscape_energy_{key[0]}.png",
            )
            plt.close("all")

        # Per space: its picks' t maps on the window's onset map, and the drawn mixes.
        onset_key = ("onset", window)
        for space in args.spaces:
            space_rows = rows[rows["space"] == space]
            if space_rows.empty:
                continue
            # One row per goal when both are drawn: the table is goal by goal.
            n_cols = len(args.kinds) if space_rows["criterion"].nunique() > 1 else None
            keys = [_weights_key(weights[p]) for p in space_rows["procedure"]]
            names = [
                f"{pc.CRITERION_LABELS[c]}, {k}: {m}"
                for c, k, m in zip(
                    space_rows["criterion"], space_rows["kind"], space_rows["members"]
                )
            ]
            panel_names = [n.replace(": ", "\n") for n in names]
            if onset_key in data.maps:
                pl_maps, ps_maps = data.maps[onset_key]
                stacked = np.stack([weights[p] for p in space_rows["procedure"]])
                for criterion in pc.CRITERIA:
                    ccp.plot_t_maps(
                        pc.map_t(
                            pl_maps.maps(stacked), ps_maps.maps(stacked), criterion
                        ),
                        ctx.cache_freqs,
                        ctx.times[ctx.windows[window]],
                        panel_names,
                        space_rows[f"energy_{criterion}_onset"].to_numpy(),
                        score_label="energy",
                        colorbar_label=(
                            "moderated paired t (Pl − Ps)"
                            if criterion == "separation"
                            else "moderated one-sample t (Placebo)"
                        ),
                        n_cols=n_cols,
                        title=f"{pc.SPACE_LABELS[space]} picks, "
                        f"{'paired Pl − Ps' if criterion == 'separation' else 'one-sample Placebo'}"
                        f" moderated t on the trial-mean onset map — {cell_tag}",
                        save_path=cell_dir / f"{prefix}{space}__t_maps_{criterion}.png",
                    )
                    plt.close("all")
            for key in keys:
                drawn.setdefault(key, np.asarray(key))
            specs.append(
                _DrawSpec(
                    selection=selection,
                    window=window,
                    keys=keys,
                    scores=space_rows["t40"].to_numpy(),
                    out_dir=cell_dir,
                    prefix=f"{prefix}{space}__",
                    tag=f"{cell_tag}, {pc.SPACE_LABELS[space]} picks",
                    score_name=f"{selection} paired t, Pl − Ps",
                    alternative="greater",
                    names=names,
                    n_cols=n_cols,
                )
            )

    # The drawn picks' values from the statistics, for the second read's check.
    values = {
        c: {cell: data.values[cell][i].values(ctx.sign_vectors) for cell in data.values}
        for i, c in enumerate(conditions)
    }
    expected = {
        key: {
            cell: {
                c: data.values[cell][i].values(w)[:, 0]
                for i, c in enumerate(conditions)
            }
            for cell in data.values
        }
        for key, w in drawn.items()
    }
    _draw_40hz_mixes(args, ctx, values, specs, expected)


def _canonical(weights: np.ndarray) -> np.ndarray:
    """*weights* with its first non-zero entry positive (an energy ignores the sign)."""
    nonzero = np.flatnonzero(np.abs(weights) > 1e-12)
    return weights if not nonzero.size or weights[nonzero[0]] > 0 else -weights


def _marks(
    rows: pd.DataFrame,
    weights: dict[str, np.ndarray],
    table_vectors: np.ndarray,
    x: str,
    y: str,
) -> tuple[dict[str, int], dict[str, tuple[float, float]]]:
    """A pick that is one of the table's mixes becomes a star, any other a diamond.
    A single-component pick is left to the ring every single component has."""
    stars, points = {}, {}
    for _, row in rows.iterrows():
        if row["kind"] == "single":
            continue
        w = weights[row["procedure"]]
        match = np.flatnonzero(np.all(np.isclose(table_vectors, w[None, :]), axis=1))
        label = (
            f"{pc.SPACE_LABELS[row['space']]} {pc.CRITERION_LABELS[row['criterion']]}"
        )
        if match.size:
            stars[label] = int(match[0])
        elif x in row and y in row:
            points[f"{label} (cont.): {row['members']}"] = (
                float(row[x]),
                float(row[y]),
            )
    return stars, points


def main(argv: list[str] | None = None) -> None:
    args = _build_arg_parser().parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, str(args.log_level).upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    run(args)


if __name__ == "__main__":
    main()
