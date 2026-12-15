"""
Stage 10 — an ASSR CorrCA component read on the music, locked to the music's beats.

Takes the spatial filter of one component (``--components``, default CC 1) of a
stage-06b CorrCA store fitted on the ASSR (chosen by ``--runs``, ``--n_pca``,
``--band``, ``--log_power``) and applies it, unchanged, to every music recording:

1. Each recording's wavelet power is z-scored along time per (channel, frequency), as
   the fit's input was, and projected through the filter at every frequency.
2. Around each annotated music event (``--event_kinds``; default the kicks of
   PSYTRANCE, the beats of CLASSIC) a ``[-pre_s, post_s)`` trial is cut with the
   event in the middle (``mb.CENTRED_EPOCH_DEFAULTS``: PSYTRANCE ±205 ms, one kick
   period; CLASSIC ±400 ms) and the event-locked map referenced (``--reference``,
   ``mb.reference_map``):

   * ``centred``: the mean over trials of the component power, each
     frequency row minus its mean over the epoch and over its SD over the whole
     recording; the onset metrics read the whole epoch. A short pre-event window
     holds part of the event's own wavelet-smeared response and, with no silence
     before a beat, the previous one's; the centring keeps the whole rise and fall
     within the cycle and removes only the offset of the beat-locked passages from
     the recording's mean.
   * ``baseline`` (or ``--baseline`` alone): every trial normalised by a pre-event
     window that stops short of the onset, the median over trials kept, the onset
     metrics reading after the event: the stage-06b/09 onset-locked TF map. Defaults
     per piece (``mb.EPOCH_DEFAULTS``): PSYTRANCE −50…150 ms, baseline −50…−20 ms;
     CLASSIC −250…530 ms, baseline −250…−50 ms.

   By default a run makes every read-out of ``mb.DEFAULT_READOUTS`` on the one
   projection: both references, and for PSYTRANCE also the centred map over
   CLASSIC's ±400 ms. ``--reference``/``--pre_s``/``--post_s``/``--baseline`` ask for
   one read-out instead, for every piece of the run.
3. Metrics (``mb.MetricContext``), each per component: the TF energy (mean moderated
   t², every frequency row equal) of the onset maps over the post-event window and of
   the whole recording's binned maps (``--whole_bin_s``), read as the SNR of each
   condition and of both pooled (``joined``) and, on a paired cohort, as Placebo −
   Psilocybin; and the ISC over the whole map.
4. The fixed-filter time-shift null (``--shift_null N``, 0 skips): the same filter on
   the same data, every recording circularly shifted by its own random lag (at least
   ``--shift_null_min_s`` from either end), every metric recomputed. The shift breaks
   the alignment with the events and across listeners, nothing else. The kick is
   periodic, so a surrogate whose shifts share a beat phase partly realigns: each
   surrogate's phase coherence is stored.
5. The condition-swap null (stage 09; paired cohort with both conditions,
   ``--no_swap_null`` skips): under no condition effect a participant's Placebo and
   Psilocybin recordings are exchangeable, so the condition metrics are recomputed
   under ``--n_swaps`` (default 10,000) random patterns of swapped participants, or
   all ``2^P`` when there are no more than that (``--n_swaps 0``: all up to 17): the Placebo − Psilocybin TF energies (one-sided, as the
   shift null reads them) and the differences of the conditions' SNR energies and
   ISCs (two-sided). The observed labelling is one of the relabellings.
6. The ISC over time, as CorrCA measures it: in each sliding window (``--isc_window_s``,
   ``--isc_step_s``) the between- over within-recording covariance of the component,
   every frequency and frame of the window a sample; per condition and pooled, with
   the pointwise 2.5–97.5 % band of the same shifts.
7. Figures: the condition-mean event-locked TF maps (with the Psilocybin − Placebo
   difference when both conditions run) and every participant's; the shift null, one
   figure per family (ISC, Placebo − Psilocybin, SNR), one row per analysis with the
   conditions side by side; the swap null; the ISC over time; the component's ISC over the whole map per condition (paired
   Wilcoxon) and per frequency; the ASSR filter and pattern beside the component's
   forward pattern on the music data, ``A = R w / (wᵀ R w)`` (``--pattern_freqs``);
   and the condition-mean TF map of the whole track (``--whole_bin_s`` bins, the
   PSYTRANCE sections marked), to see any pattern the events do not lock to.

Runs (the stage-06b fits; their filters are shared by every recording):
``tracks`` (time-axis join), ``separate`` (subject-axis join), ``placebo_fit``
(fitted on the paired Placebo recordings) and ``placebo_fit_all`` (every valid Placebo
recording).

Cohort: ``--cohort paired`` (default) reads only the participants with both
conditions, so the difference map is a paired one; ``all`` reads every recording of
each condition (no contrast metrics). ``--conditions Placebo --cohort all`` is the
Placebo-only variant.

Music PCA (``--music_pca N``): the music data reduced to its N leading principal
components before the filter is applied, which is the filter projected onto them
(``mb.pca_restricted_filters``); the basis is the channel covariance pooled over every
recording of both conditions (label-blind, one filter for every view), each
recording's covariance cached under ``<results_dir>/music_channel_covariance/``. The
log gives each component's correlation with the unrestricted one on the music; the
variant is named ``<variant>__music_pca<N>`` in the files and plot directories, and the
topomaps show the ASSR filter beside the restricted one.

Views: every run also reads the paired Placebo − Psilocybin comparison
(``COMPARISON_VIEW``) when the view asked for is another one, so a Placebo-only run
always shows how the component behaves under Psilocybin too (``--no_comparison``
skips it). Every recording either view needs is projected once; each view then has
its own maps, metrics, nulls, files (``<view>``, e.g. ``Placebo_all``) and figures.

The music events and the wavelet store share the cropped clock
(:mod:`src.preprocessing.music_labels`), so an event at ``time_s`` is frame
``round(time_s * 250)`` of the store. The events come faster than the wavelet's own time
spread (σ_t ≈ 80 ms at every frequency of this store), so a baseline before the onset
is never free of the event itself. Method and caveats:
``docs/analyses/10-music-beats-assr-component/README.md``.

Outputs::

    results/psilo_music/music_beats_assr_component__<variant>__<spectrum>__pca<N>__
        <MusicType>__<view>__<events>__<epoch>
        __values.csv                     # window mean of every onset map per frequency
        __metrics.csv                    # observed metrics
        __shift_null.csv, __shift_null.npz   # with --shift_null
        __swap_null.csv, __swap_null.npz     # paired, both conditions
        __isc_time.csv                   # ISC over time (+ null band)
        __isc.csv, __isc_participants.csv, __isc_tests.csv   # ISC over the whole map
        __isc_frequency.csv, __isc_frequency_participants.csv
        __maps.npz                       # onset maps, filters, ASSR / music patterns
    plots/10-music-beats-assr-component/<Placebo|JoinedSeparate>_<MusicType>/
        <spectrum>/<variant>/pca_<N>/
            condition_mean_tf_maps_whole.png   # the whole track, 0.2 s bins
        <spectrum>/<variant>/pca_<N>/<events>/<epoch>/
            condition_mean_tf_maps_onset.png, participants/onset_*.png,
            shift_null_isc.png, shift_null_contrast.png, shift_null_snr.png,
            swap_null.png,
            isc_time.png,
            condition_isc.png, frequency_isc.png, topomaps_CC<k>.png

``<epoch>`` is one directory per read-out: for PSYTRANCE ``epoch_-205_205ms__centred``,
``epoch_-400_400ms__centred`` and ``epoch_-50_150ms__baseline_-50_-20ms``.

Examples::

    python scripts/run_music_beats_assr_component.py --runs tracks --n_pca 5

    python scripts/run_music_beats_assr_component.py --runs placebo_fit_all \\
        --music_type PSYTRANCE --event_kinds bass --conditions Placebo

    python scripts/run_music_beats_assr_component.py --runs placebo_fit_all \\
        --reference baseline

    python scripts/run_music_beats_assr_component.py --n_subjects 4 --n_times 6000
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless: no display on a compute node

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent.parent))

from scripts.analysis_common import CORRCA_LOG_OF  # noqa: E402
from scripts.run_assr_snr_grid import _stimulus_interval  # noqa: E402
from scripts.run_corrca_snr_grid import (  # noqa: E402
    _STORE_CONDITIONS,
    _baseline_interval,
    baseline_label,
    baseline_window,
)
from src.analysis import assr_trials as at  # noqa: E402
from src.analysis import music_beats_assr_component as mb  # noqa: E402
from src.analysis import music_pca_baseline as mp  # noqa: E402
from src.analysis.corrca import (  # noqa: E402
    condition_isc,
    paired_condition_test,
    phase_coherence,
    shift_null_table,
)
from src.definitions.constants import ProjectPaths  # noqa: E402
from src.definitions.fields import (  # noqa: E402
    REAL_CONDITIONS,
    ConditionVariants,
    CoordinateSystems,
    ExperimentNames,
    IvaVariants,
    MusicEventKinds,
    MusicTypeVariants,
    SpectrumTypeVariants,
)
from src.io.iva_store import load_iva_components  # noqa: E402
from src.io.saving import save_npz_atomic  # noqa: E402
from src.io.wavelet_store import find_wavelet_set, wavelet_label_dir  # noqa: E402
from src.preprocessing.music_labels import (  # noqa: E402
    ALIGNMENT_EVENT_KINDS,
    load_music_events,
)
from src.visualization.corrca_plots import (  # noqa: E402
    COMPONENT_PREFIX,
    plot_condition_isc,
    plot_shared_topomaps,
)
from src.visualization.iva_condition_plots import (  # noqa: E402
    plot_condition_mean_tf_maps,
    plot_participant_condition_tf_maps,
)
from src.visualization.music_beats_assr_component_plots import (  # noqa: E402
    plot_frequency_isc,
    plot_isc_time,
    plot_shift_null_rows,
)

_logger = logging.getLogger(__name__)

#: ``--runs`` entry -> the raw-power stage-06b store it reads (Placebo or joined fits).
RUNS = {
    "tracks": IvaVariants.CORRCA_CHANNEL_JOINED_TRACKS,
    "separate": IvaVariants.CORRCA_CHANNEL_JOINED_SEPARATE,
    "placebo_fit": IvaVariants.CORRCA_CHANNEL_PLACEBO_FIT,
    "placebo_fit_all": IvaVariants.CORRCA_CHANNEL_PLACEBO_FIT_ALL,
}
COHORTS = ("paired", "all")
#: ``(width, height)`` inches of a whole-track TF panel: ~2,400 bins of 0.2 s.
WHOLE_PANEL_SIZE = (14.0, 2.6)
#: The view every run reads besides the requested one (``--no_comparison`` skips it):
#: the paired Placebo − Psilocybin comparison, also for a filter or fit that saw only
#: Placebo, to see how the component behaves under Psilocybin.
COMPARISON_VIEW = ([c.value for c in REAL_CONDITIONS], "paired")
MUSIC_TYPES = (MusicTypeVariants.CLASSICAL, MusicTypeVariants.PSYTRANCE)


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Stage 10: an ASSR CorrCA component on the music, locked to the "
        "annotated music events.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    stored = parser.add_argument_group("the stored ASSR decomposition")
    stored.add_argument(
        "--runs",
        nargs="+",
        default=["tracks"],
        choices=list(RUNS),
        help="Stage-06b runs whose store is read, one after another.",
    )
    stored.add_argument(
        "--log_power",
        action="store_true",
        help="Read each run's log-power twin store ('*_log'); the music power is "
        "then log10-transformed before the z-score, as that fit's input was.",
    )
    stored.add_argument("--n_pca", type=int, default=5)
    stored.add_argument(
        "--band", default=None, help="Band token of the store, e.g. 30-50hz."
    )
    stored.add_argument(
        "--components",
        type=int,
        nargs="+",
        default=[1],
        help="1-based components of the store to apply.",
    )
    stored.add_argument("--store_experiment", default=ExperimentNames.ASSR.value)
    stored.add_argument("--store_music_type", default=MusicTypeVariants.ASSR.value)
    stored.add_argument("--store_dir", type=Path, default=None)
    stored.add_argument(
        "--coordinate_system", default=CoordinateSystems.HYDROGEL_257_NO_FIDUCIALS.value
    )

    music = parser.add_argument_group("the music data and its events")
    music.add_argument(
        "--music_type",
        nargs="+",
        default=[m.value for m in MUSIC_TYPES],
        choices=[m.value for m in MUSIC_TYPES],
    )
    music.add_argument(
        "--conditions",
        nargs="+",
        default=[c.value for c in REAL_CONDITIONS],
        choices=[c.value for c in REAL_CONDITIONS],
    )
    music.add_argument(
        "--cohort",
        default="paired",
        choices=list(COHORTS),
        help="paired: only participants with every --conditions entry; all: every "
        "recording of each condition.",
    )
    add_comparison_arg(music)
    music.add_argument(
        "--music_pca",
        type=int,
        default=None,
        metavar="N",
        help="Restrict the ASSR filter to the music's N leading principal components "
        "(the music data reduced to them, then filtered): the channel covariance of "
        "every recording of both conditions, cached per recording under "
        "<results_dir>/music_channel_covariance/. Off by default.",
    )
    music.add_argument(
        "--event_kinds",
        nargs="+",
        default=None,
        choices=[k.value for k in MusicEventKinds if k != MusicEventKinds.START],
        help="Events used as onsets; default kick for PSYTRANCE, beat for CLASSIC.",
    )
    music.add_argument(
        "--keep_uncertain",
        action="store_true",
        help="Keep the events the labellers marked as doubtful.",
    )
    music.add_argument(
        "--min_gap_s",
        type=float,
        default=None,
        help="Drop an event closer than this to the previous kept one.",
    )
    music.add_argument("--wavelet_data_dir", type=Path, default=None)
    music.add_argument(
        "--processed_dir",
        type=Path,
        default=None,
        help="Processed-data root holding psilo_music/concatenated/ (the music "
        "events); default the project's.",
    )
    music.add_argument("--n_subjects", type=int, default=None)
    music.add_argument(
        "--n_times",
        type=int,
        default=None,
        help="Keep only the first this many frames (a quick run).",
    )

    epoch = parser.add_argument_group("the event-locked trials")
    epoch.add_argument(
        "--pre_s",
        type=float,
        default=None,
        help="Seconds before each event; default per piece (PSYTRANCE 0.205, "
        "CLASSIC 0.4; with --reference baseline 0.05 and 0.25).",
    )
    epoch.add_argument(
        "--post_s",
        type=float,
        default=None,
        help="Seconds after each event; default per piece (PSYTRANCE 0.205, "
        "CLASSIC 0.4; with --reference baseline 0.15 and 0.53).",
    )
    epoch.add_argument(
        "--baseline",
        type=_baseline_interval,
        default=None,
        help="Pre-event window 'lo:hi' s (write --baseline=-0.25:-0.05); default per "
        "piece (PSYTRANCE -0.05:-0.02, CLASSIC -0.25:-0.05). -<pre_s>:0 is the "
        "whole pre-event span. Selects --reference baseline.",
    )
    add_reference_arg(epoch)
    epoch.add_argument(
        "--stimulus_interval",
        type=_stimulus_interval,
        default=None,
        help="Window 'lo:hi' s the onset metrics and __values.csv read; default "
        "the whole epoch (with --reference baseline 0:post_s).",
    )
    epoch.add_argument(
        "--whole_bin_s",
        type=float,
        default=0.2,
        help="Bin width of the whole-recording maps the whole_* metrics read.",
    )

    null = parser.add_argument_group("the time-shift null and the ISC over time")
    null.add_argument(
        "--shift_null",
        type=int,
        default=200,
        metavar="N",
        help="Surrogates of the fixed-filter time-shift null; 0 skips it.",
    )
    null.add_argument(
        "--shift_null_min_s",
        type=float,
        default=2.0,
        help="Smallest shift, in seconds, from either end of the recording.",
    )
    null.add_argument("--shift_null_seed", type=int, default=0)
    null.add_argument(
        "--no_swap_null",
        action="store_true",
        help="Skip the condition-swap null (paired runs with both conditions).",
    )
    null.add_argument(
        "--n_swaps",
        type=int,
        default=mb.DEFAULT_N_SWAPS,
        metavar="N",
        help="Relabellings drawn for the swap null; all 2^P when 2^P <= N. 0: all "
        f"2^P up to {mb.MAX_EXACT_SWAP_PARTICIPANTS} participants.",
    )
    null.add_argument("--swap_seed", type=int, default=0)
    null.add_argument("--isc_window_s", type=float, default=10.0)
    null.add_argument("--isc_step_s", type=float, default=1.0)
    epoch.add_argument(
        "--pattern_freqs",
        type=_stimulus_interval,
        default=None,
        help="'lo:hi' Hz of the bins the music covariance (and so the music "
        "pattern) pools; default every bin.",
    )
    epoch.add_argument("--freq_chunk", type=int, default=mb.DEFAULT_FREQ_CHUNK)

    output = parser.add_argument_group("output")
    output.add_argument("--save_dir", type=Path, default=None)
    output.add_argument("--results_dir", type=Path, default=None)
    output.add_argument("--skip_plots", action="store_true")
    output.add_argument(
        "--skip_participant_plots",
        action="store_true",
        help="No participants/ TF grids.",
    )
    add_pca_baseline_arg(output)
    output.add_argument("--log_level", default="INFO")
    return parser


def _event_kinds(
    args: argparse.Namespace, music_type: MusicTypeVariants
) -> list[MusicEventKinds]:
    if args.event_kinds is None:
        return list(ALIGNMENT_EVENT_KINDS[music_type])
    return [MusicEventKinds(k) for k in args.event_kinds]


def _spectrum(band: str | None) -> str:
    return SpectrumTypeVariants.BROADBAND.value if band is None else band


def run(args: argparse.Namespace) -> None:
    """Every requested store, applied to every requested music type."""
    if any(k < 1 for k in args.components):
        raise ValueError(f"--components are 1-based; got {args.components}.")
    for name in args.runs:
        variant = RUNS[name]
        if args.log_power:
            variant = CORRCA_LOG_OF[variant]
        store = _load_store(args, variant, _STORE_CONDITIONS[RUNS[name]])
        if store is None:
            continue
        for music in args.music_type:
            run_music(args, variant, store, MusicTypeVariants(music))


def _load_store(
    args: argparse.Namespace, variant: IvaVariants, store_condition: ConditionVariants
) -> dict | None:
    """The chosen components' filters, ASSR patterns and fit ISC; ``None`` if absent."""
    try:
        results = load_iva_components(
            experiment=ExperimentNames(args.store_experiment),
            condition=store_condition,
            variant=variant,
            music_type=MusicTypeVariants(args.store_music_type),
            band=args.band,
            n_pca=args.n_pca,
            processed_data_dir=args.store_dir,
        )
    except FileNotFoundError as exc:
        _logger.warning(f"no {variant.value} store to read ({exc}); skipped.")
        return None
    if "corrca_filters" not in results.extras:
        raise ValueError(f"{results.path} holds no 'corrca_filters' (not a 06b store).")
    filters = np.asarray(results.extras["corrca_filters"], dtype=float).T  # (K, C)
    patterns = np.asarray(results.extras["corrca_shared_patterns"], dtype=float)
    fit_isc = np.asarray(
        results.extras.get("corrca_fit_isc", np.full(filters.shape[0], np.nan)),
        dtype=float,
    )
    index = [k - 1 for k in args.components]
    if max(index) >= filters.shape[0]:
        raise ValueError(
            f"{results.path.name} holds {filters.shape[0]} components; asked for "
            f"{args.components}."
        )
    _logger.info(
        f"loaded {results.path}: components {args.components} of {filters.shape[0]}, "
        f"fit ISC {np.round(fit_isc[index], 3).tolist()}"
    )
    return {
        "variant": variant,
        "filters": filters[index],
        "patterns": patterns[index],
        "fit_isc": fit_isc[index],
        "channels": list(results.channel_names),
        "info": results.topo_info(CoordinateSystems(args.coordinate_system)),
    }


def add_comparison_arg(group: argparse._ArgumentGroup) -> None:
    group.add_argument(
        "--no_comparison",
        action="store_true",
        help="Read only --conditions / --cohort. By default a run also reads the "
        "paired Placebo-Psilocybin view when that is not the one asked for.",
    )


def add_pca_baseline_arg(group: argparse._ArgumentGroup) -> None:
    group.add_argument(
        "--pca_baseline",
        type=int,
        default=mp.DEFAULT_N_PCA,
        metavar="N",
        help="Draw the stage-00 music PCA baseline (scripts/run_music_pca_baseline.py "
        "--n_pca N: PC 1 and the PCA-N channel mean) as the right-most columns of "
        "the onset maps, when its maps for the piece, view, events and epoch exist; "
        "0: never.",
    )


def pca_baseline_path(
    args: argparse.Namespace,
    music_type: MusicTypeVariants,
    view: str,
    events_token: str,
    token: str,
) -> Path | None:
    """The stage-00 baseline maps matching one read-out; ``None`` when off."""
    if not args.pca_baseline:
        return None
    return mp.baseline_path(
        _results_dir(args),
        music_type.value,
        view,
        events_token,
        token,
        args.pca_baseline,
        n_times=args.n_times,
        log_power=args.log_power,
    )


def with_pca_baseline(
    path: Path | None,
    stacked: np.ndarray,
    rows_participants: list[str],
    rows_conditions: list[str],
    comp_index: list[int],
    comp_names: list[str],
    freqs: np.ndarray,
    epoch_times: np.ndarray,
) -> tuple[np.ndarray, list[int], list[str]]:
    """``(maps, column indices, names)`` with the baseline's columns appended after
    the components, or unchanged when *path* is ``None`` or holds no match."""
    found = (
        None
        if path is None
        else mp.baseline_columns(
            path, rows_participants, rows_conditions, freqs, epoch_times
        )
    )
    if found is None:
        return stacked, comp_index, comp_names
    extra, names = found
    n = stacked.shape[1]
    if len(comp_names) != n:
        raise ValueError(f"{len(comp_names)} component names for {n} maps.")
    _logger.info(f"onset maps drawn beside the music PCA baseline {path.name}")
    return (
        np.concatenate([stacked, extra.astype(stacked.dtype)], axis=1),
        list(comp_index) + list(range(n, n + len(names))),
        list(comp_names) + names,
    )


def add_reference_arg(group: argparse._ArgumentGroup) -> None:
    group.add_argument(
        "--reference",
        choices=mb.REFERENCES,
        default=None,
        help="centred: no pre-event window; the mean over trials, each frequency "
        "row minus its mean over an epoch with the event in the middle, over its SD "
        "over the whole recording. baseline: every trial referenced to its "
        "pre-event window (--baseline). Without this, --baseline, --pre_s and "
        "--post_s a run makes every default read-out of the piece on one "
        "projection: centred and baseline, and for PSYTRANCE also centred over "
        "±400 ms. Any of them makes one read-out (--baseline alone: baseline).",
    )


def resolve_reference(args: argparse.Namespace) -> None:
    """Fill in ``--reference``: ``baseline`` when only ``--baseline`` was given,
    else ``centred``."""
    if args.reference is None:
        args.reference = "baseline" if args.baseline is not None else "centred"


def readout_args(
    args: argparse.Namespace, music_type: MusicTypeVariants
) -> list[argparse.Namespace]:
    """One copy of *args* per read-out of a run, ``reference`` resolved: the one the
    flags ask for when ``--reference``, ``--baseline``, ``--pre_s`` or ``--post_s``
    is given, else every default of the piece (``mb.DEFAULT_READOUTS``)."""
    if any(
        getattr(args, k) is not None
        for k in ("reference", "baseline", "pre_s", "post_s")
    ):
        one = argparse.Namespace(**vars(args))
        resolve_reference(one)
        return [one]
    return [
        argparse.Namespace(
            **{**vars(args), "reference": ref, "pre_s": pre, "post_s": post}
        )
        for ref, pre, post in mb.DEFAULT_READOUTS[music_type]
    ]


def _epoch(
    args: argparse.Namespace, music_type: MusicTypeVariants
) -> tuple[float, float, tuple[float, float] | None]:
    """``(pre_s, post_s, baseline)``: the flags, else the piece's defaults;
    ``baseline`` is ``None`` for ``--reference centred``."""
    if args.reference == "centred":
        if args.baseline is not None:
            raise ValueError(
                "--baseline has no use with --reference centred; drop one of them."
            )
        pre_d, post_d = mb.CENTRED_EPOCH_DEFAULTS[music_type]
        return (
            pre_d if args.pre_s is None else args.pre_s,
            post_d if args.post_s is None else args.post_s,
            None,
        )
    default = mb.EPOCH_DEFAULTS[music_type]
    pre_s = default.pre_s if args.pre_s is None else args.pre_s
    post_s = default.post_s if args.post_s is None else args.post_s
    if args.baseline is not None:
        return pre_s, post_s, args.baseline
    lo, hi = default.baseline
    lo = max(lo, -pre_s)  # a shorter --pre_s keeps the default's end
    if not lo < hi:
        raise ValueError(
            f"--pre_s {pre_s:g} leaves no room for the default baseline end "
            f"{hi:g} s; give --baseline."
        )
    return pre_s, post_s, (lo, hi)


def _epoch_token(
    pre_s: float, post_s: float, baseline: tuple[float, float] | None
) -> str:
    return (
        f"epoch_{-round(pre_s * 1000)}_{round(post_s * 1000)}ms__"
        f"{'centred' if baseline is None else baseline_label(baseline)}"
    )


def epoch_tag(pre_s: float, post_s: float, baseline: tuple[float, float] | None) -> str:
    """The epoch and its reference, for figure titles and logs."""
    reference = (
        "centred on the epoch mean"
        if baseline is None
        else f"baseline {baseline[0] * 1000:g}…{baseline[1] * 1000:g} ms"
    )
    return f"−{pre_s * 1000:g}…{post_s * 1000:g} ms, {reference}"


def onset_window(
    args: argparse.Namespace,
    pre_s: float,
    post_s: float,
    baseline: tuple[float, float] | None,
) -> tuple[float, float]:
    """The window the onset metrics read: the flag, else after the event for a
    baseline reference and the whole epoch for a centred one (the centring makes
    every row average zero over the epoch, so the rise and fall is its content)."""
    if args.stimulus_interval is not None:
        return args.stimulus_interval
    return (-pre_s, post_s) if baseline is None else (0.0, post_s)


def map_unit(baseline: tuple[float, float] | None) -> str:
    """The unit of an event-locked map, for the figures."""
    return "recording SD, row-centred" if baseline is None else "baseline SD"


def epoch_marks(baseline: tuple[float, float] | None) -> list[float]:
    """Vertical marks on the event-locked maps: the baseline window, the event."""
    return [0.0] if baseline is None else [baseline[0], baseline[1], 0.0]


def _null_figures(
    conditions: list[str],
) -> list[tuple[str, str, list[str], list[tuple[str, list[str | None]]]]]:
    """``(file stem, title, column titles, rows)`` of the three shift-null figures:
    ISC, Placebo − Psilocybin, SNR; each row one analysis, the conditions (and
    their pooled ``joined``) side by side."""
    groups = conditions + ([mb.JOINED] if len(conditions) > 1 else [])
    return [
        ("isc", "ISC", groups, [("ISC", [f"isc__{g}" for g in groups])]),
        (
            "contrast",
            f"{' − '.join(conditions)} (TF energy of the paired t)",
            [" − ".join(conditions)],
            [
                ("onset", ["onset_contrast"]),
                ("whole recording", ["whole_contrast"]),
            ],
        ),
        (
            "snr",
            "SNR (TF energy of the one-sample t)",
            groups,
            [
                ("onset", [f"onset_snr__{g}" for g in groups]),
                ("whole recording", [f"whole_snr__{g}" for g in groups]),
            ],
        ),
    ]


def run_label(variant: IvaVariants, args: argparse.Namespace) -> str:
    """The store's variant, plus ``__music_pca<N>`` when its filter is restricted."""
    suffix = f"__music_pca{args.music_pca}" if args.music_pca else ""
    return f"{variant.value}{suffix}"


def _results_dir(args: argparse.Namespace) -> Path:
    if args.results_dir:
        return Path(args.results_dir)
    return ProjectPaths.PROJECT_ROOT / "results" / ExperimentNames.PSILO_MUSIC.value


def _restrict_to_music_pca(
    args: argparse.Namespace,
    store: dict,
    music_type: MusicTypeVariants,
    wavelet_sets: dict,
) -> dict:
    """*store* with its filters projected onto the music's leading ``--music_pca``
    principal components (``mb.pca_restricted_filters``), the basis pooled over every
    recording of both conditions; the original filters kept as ``assr_filters``."""
    participants = mb.cohort(
        {c: s.participants for c, s in wavelet_sets.items()},
        paired=False,
        n_subjects=args.n_subjects,
    )
    _logger.info(
        f"[{music_type.value}] music PCA {args.music_pca}: channel covariance of "
        + ", ".join(f"{c} {len(ps)}" for c, ps in participants.items())
        + " recording(s) (cached per recording)"
    )
    covariance, _n = mb.pooled_channel_covariance(
        wavelet_sets,
        participants,
        store["channels"],
        n_times=args.n_times,
        log_power=args.log_power,
        freq_chunk=args.freq_chunk,
        cache_dir=_results_dir(args) / "music_channel_covariance",
    )
    restricted, correlation = mb.pca_restricted_filters(
        store["filters"], covariance, args.music_pca
    )
    _logger.info(
        f"[{music_type.value}] music PCA {args.music_pca}: r(restricted, ASSR "
        f"component) on the music per component {np.round(correlation, 4).tolist()} "
        "(1 = the restriction changes nothing)"
    )
    return {
        **store,
        "filters": restricted,
        "assr_filters": store["filters"],
        "music_pca_correlation": correlation,
    }


def analysis_views(args: argparse.Namespace) -> list[tuple[list[str], str]]:
    """``(conditions, cohort)`` of every view a run reads: the requested one and,
    unless ``--no_comparison``, the paired Placebo − Psilocybin comparison."""
    views = [(at.resolve_conditions(args.conditions), args.cohort)]
    if not args.no_comparison and views[0] != COMPARISON_VIEW:
        views.append(COMPARISON_VIEW)
    return views


def view_token(conditions: list[str], cohort: str) -> str:
    return f"{'-'.join(conditions)}_{cohort}"


@dataclass(frozen=True)
class _Readout:
    """What every view of one store on one piece shares: events, epoch, components."""

    events_token: str
    baseline: tuple[float, float] | None
    token: str
    components: list[int]
    comp_index: list[int]
    comp_names: list[str]
    freqs: np.ndarray
    sfreq: float
    pre: int
    post: int
    epoch_times: np.ndarray
    baseline_mask: np.ndarray | None
    window: tuple[float, float]
    window_mask: np.ndarray
    tag: str


def _make_readout(
    args: argparse.Namespace,
    variant: IvaVariants,
    music_type: MusicTypeVariants,
    events_token: str,
    components: list[int],
    comp_names: list[str],
    freqs: np.ndarray,
    sfreq: float,
) -> _Readout:
    """One read-out's epoch, reference and window (*args* from :func:`readout_args`)."""
    pre_s, post_s, baseline = _epoch(args, music_type)
    pre, post = mb.epoch_samples(pre_s, post_s, sfreq)
    epoch_times = at.epoch_time_base(pre, post, sfreq)
    window = onset_window(args, pre_s, post_s, baseline)
    window_mask = (epoch_times >= window[0] - 1e-9) & (epoch_times < window[1] - 1e-9)
    if not window_mask.any():
        raise ValueError(f"--stimulus_interval {window} holds no epoch sample.")
    readout = _Readout(
        events_token=events_token,
        baseline=baseline,
        token=_epoch_token(pre_s, post_s, baseline),
        components=components,
        comp_index=list(range(len(components))),
        comp_names=comp_names,
        freqs=freqs,
        sfreq=sfreq,
        pre=pre,
        post=post,
        epoch_times=epoch_times,
        baseline_mask=(
            None if baseline is None else baseline_window(epoch_times, baseline)
        ),
        window=window,
        window_mask=window_mask,
        tag=(
            f"{run_label(variant, args)} pca{args.n_pca} on {music_type.value}, "
            f"{events_token} ({epoch_tag(pre_s, post_s, baseline)})"
        ),
    )
    return readout


def run_music(
    args: argparse.Namespace,
    variant: IvaVariants,
    store: dict,
    music_type: MusicTypeVariants,
) -> None:
    """One store on one music type: project every recording once, then cut,
    average, test and draw each view (:func:`analysis_views`)."""
    experiment = ExperimentNames.PSILO_MUSIC
    views = analysis_views(args)
    needed = sorted({c for conditions, _ in views for c in conditions})
    kinds = _event_kinds(args, music_type)
    events_token = "+".join(k.value for k in kinds)
    components = list(args.components)
    comp_names = [f"{COMPONENT_PREFIX} {k}" for k in components]

    pooled = [c.value for c in REAL_CONDITIONS] if args.music_pca else []
    wavelet_sets = {
        c: find_wavelet_set(
            wavelet_label_dir(
                args.wavelet_data_dir, experiment, f"{c}_{music_type.value}"
            )
        )
        for c in sorted(set(needed) | set(pooled))
    }
    freqs = wavelet_sets[needed[0]].freqs
    sfreq = wavelet_sets[needed[0]].sfreq
    for c in needed[1:]:
        if (
            not np.allclose(wavelet_sets[c].freqs, freqs)
            or wavelet_sets[c].sfreq != sfreq
        ):
            raise ValueError(f"{music_type.value}: the conditions' caches differ.")
    view_participants = [
        mb.cohort(
            {c: wavelet_sets[c].participants for c in conditions},
            paired=cohort == "paired",
            n_subjects=args.n_subjects,
        )
        for conditions, cohort in views
    ]
    loaded = {
        c: sorted({p for vp in view_participants for p in vp.get(c, [])})
        for c in needed
    }
    # ---- 0. the filter restricted to the music's leading PCs (--music_pca) ----
    if args.music_pca:
        store = _restrict_to_music_pca(
            args, store, music_type, {c: wavelet_sets[c] for c in pooled}
        )

    # ---- 1. projection of every recording any view reads, per condition -------
    projected, frames = {}, {}
    for condition in needed:
        _logger.info(
            f"[{music_type.value} {condition}] projecting "
            f"{len(loaded[condition])} recording(s) through {comp_names}"
        )
        projected[condition] = mb.project_components(
            wavelet_sets[condition],
            loaded[condition],
            store["filters"],
            store["channels"],
            n_times=args.n_times,
            log_power=args.log_power,
            freq_chunk=args.freq_chunk,
        )
        events = load_music_events(
            ConditionVariants(condition),
            music_type,
            sfreq=sfreq,
            kinds=kinds,
            experiment=experiment,
            root=args.processed_dir,
        )
        frames[condition] = mb.event_frames(
            events,
            drop_uncertain=not args.keep_uncertain,
            min_gap_s=args.min_gap_s,
            sfreq=sfreq,
        )

    # ---- 2. every read-out (epoch, reference) of every view ----------------
    for sub in readout_args(args, music_type):
        readout = _make_readout(
            sub, variant, music_type, events_token, components, comp_names, freqs, sfreq
        )
        _logger.info(
            f"[{music_type.value}] {readout.tag}; views: "
            + ", ".join(view_token(*v) for v in views)
        )
        for (conditions, cohort), participants in zip(views, view_participants):
            _read_view(
                sub,
                variant,
                store,
                music_type,
                conditions,
                cohort,
                participants,
                {c: projected[c].subset(participants[c]) for c in conditions},
                frames,
                readout,
            )


def _read_view(
    args: argparse.Namespace,
    variant: IvaVariants,
    store: dict,
    music_type: MusicTypeVariants,
    conditions: list[str],
    cohort: str,
    participants: dict[str, list[str]],
    projections: dict[str, mb.ComponentProjection],
    frames: dict[str, np.ndarray],
    readout: _Readout,
) -> None:
    """One view: the event-locked maps, the metrics, the nulls, the figures."""
    experiment = ExperimentNames.PSILO_MUSIC
    paired = cohort == "paired"
    view = view_token(conditions, cohort)
    events_token, baseline, token = (
        readout.events_token,
        readout.baseline,
        readout.token,
    )
    components, comp_index = readout.components, readout.comp_index
    comp_names, freqs, sfreq = readout.comp_names, readout.freqs, readout.sfreq
    pre, post, epoch_times = readout.pre, readout.post, readout.epoch_times
    baseline_mask, window = readout.baseline_mask, readout.window
    window_mask = readout.window_mask
    tag = f"{readout.tag}, {view}"
    sources = {c: projections[c].sources for c in conditions}
    covariances = {c: projections[c].covariances for c in conditions}
    n_samples = {c: projections[c].n_samples for c in conditions}
    del projections
    _logger.info(f"[{music_type.value}] view {view}")

    # ---- 2. the event-locked maps and the metrics, on one shared timeline ----
    n_common = min(src.shape[-1] for src in sources.values())
    onsets = {c: mb.usable_onsets(frames[c], n_common, pre, post) for c in conditions}
    for c in conditions:
        _logger.info(
            f"[{music_type.value} {c}] {onsets[c].size} {events_token} event(s) cut "
            "into trials"
        )
    context = mb.MetricContext(
        sources,
        onsets,
        conditions,
        pre=pre,
        post=post,
        baseline_mask=baseline_mask,
        window_mask=window_mask,
        bin_width=max(1, int(round(args.whole_bin_s * sfreq))),
        paired=paired,
        isc_window=(
            int(round(args.isc_window_s * sfreq)),
            max(1, int(round(args.isc_step_s * sfreq))),
        ),
        reference=args.reference,
    )
    maps = context.onset_maps()
    observed, isc_time = context.evaluate(onset_maps=maps)
    for metric, values in observed.items():
        _logger.info(f"[{music_type.value}] {metric}: {np.round(values, 4).tolist()}")
    value_frames = [
        mb.window_values(maps[c], participants[c], c, freqs, epoch_times, window)
        for c in conditions
    ]

    # ---- 3. the shift null (metrics and the ISC over time) -------------------
    window_centres = (context.isc_starts + context.isc_width / 2) / sfreq
    null, null_isc_time, shifts, coherence = None, None, None, None
    if args.shift_null > 0:
        null, null_isc_time, shifts, coherence = _shift_null(
            args, context, onsets, conditions, sfreq
        )

    # ---- 3b. the condition-swap null ------------------------------------------
    swap, swap_exact = None, False
    if context.paired and not args.no_swap_null:
        start = time.perf_counter()
        flips, swap_exact = mb.swap_flips(
            len(participants[conditions[0]]),
            args.n_swaps or None,
            np.random.default_rng(args.swap_seed),
        )
        swap = context.swap_null(flips, maps)
        _logger.info(
            f"[{music_type.value}] swap null: {flips.shape[0]} relabelling(s) "
            f"({'all' if swap_exact else 'drawn'}) in {time.perf_counter() - start:.0f} s"
        )
        for metric in ("onset_contrast", "whole_contrast"):
            if not np.allclose(swap[metric][0], observed[metric]):
                raise RuntimeError(f"swap null {metric}: identity row != observed.")

    # ---- 4. synchrony over the whole map and patterns ------------------------
    isc_group, isc_subjects = condition_isc(context.sources, participants)
    isc_tests = None
    if len(conditions) == 2 and paired:
        isc_tests = paired_condition_test(isc_subjects, conditions)
    freq_group, freq_subjects = mb.frequency_isc(context.sources, participants, freqs)
    for frame in (isc_group, isc_subjects, freq_group, freq_subjects):
        frame["component"] = frame["component"].map(dict(enumerate(components, 1)))
    if isc_tests is not None:
        isc_tests["component"] = isc_tests["component"].map(
            dict(enumerate(components, 1))
        )
    binned = context.binned
    del sources, context

    pattern_bins = None
    if args.pattern_freqs is not None:
        lo, hi = args.pattern_freqs
        pattern_bins = np.flatnonzero((freqs >= lo) & (freqs <= hi))
        if pattern_bins.size == 0:
            raise ValueError(f"--pattern_freqs {lo:g}-{hi:g} Hz holds no cache bin.")
    music_patterns = {
        c: mb.music_patterns(
            covariances[c], n_samples[c], store["filters"], pattern_bins
        )
        for c in conditions
    }

    # ---- results ------------------------------------------------------------
    results_dir = _results_dir(args)
    results_dir.mkdir(parents=True, exist_ok=True)
    prefix = (
        f"music_beats_assr_component__{run_label(variant, args)}__{_spectrum(args.band)}"
        f"__pca{args.n_pca}__{music_type.value}__{view}__{events_token}__{token}"
    )
    metrics = pd.DataFrame(
        [
            {"metric": m, "component": k, "value": float(v[i])}
            for m, v in observed.items()
            for i, k in enumerate(components)
        ]
    )
    isc_time_rows = []
    for name, values in isc_time.items():
        for i, k in enumerate(components):
            row = {
                "group": name,
                "component": k,
                "time_s": window_centres,
                "isc": values[i],
            }
            if null_isc_time is not None:
                row["null_lo"], row["null_hi"] = np.quantile(
                    null_isc_time[name][:, i], [0.025, 0.975], axis=0
                )
            isc_time_rows.append(pd.DataFrame(row))
    tables = {
        "values": pd.concat(value_frames, ignore_index=True),
        "metrics": metrics,
        "isc_time": pd.concat(isc_time_rows, ignore_index=True),
        "isc": isc_group,
        "isc_participants": isc_subjects,
        "isc_frequency": freq_group,
        "isc_frequency_participants": freq_subjects,
    }
    if isc_tests is not None:
        tables["isc_tests"] = isc_tests
    table = None
    if null is not None:
        table = shift_null_table(observed, null)
        # The table names components by position; carry the store's numbering.
        table.insert(
            2,
            "store_component",
            table["component"].map(
                {f"{COMPONENT_PREFIX} {i + 1}": k for i, k in enumerate(components)}
            ),
        )
        tables["shift_null"] = table
        for row in table[table["component"] != "best"].itertuples():
            _logger.info(
                f"[{music_type.value}] shift null {row.metric} {row.component}: "
                f"observed {row.observed:.4g}, null {row.null_mean:.4g} ± "
                f"{row.null_sd:.3g}, p = {row.p:.3g}"
            )
        save_npz_atomic(
            results_dir / f"{prefix}__shift_null.npz",
            components=np.asarray(components),
            metrics=np.asarray(list(null)),
            phase_coherence=coherence,
            **{f"null__{m}": v for m, v in null.items()},
            **{f"shifts__{c}": shifts[c] for c in conditions},
            **{f"null_isc_time__{n}": v for n, v in null_isc_time.items()},
        )
    swap_table = None
    if swap is not None:
        swap_table = mb.swap_null_table(swap, exact=swap_exact)
        swap_table.insert(
            2,
            "store_component",
            swap_table["component"].map(
                {f"{COMPONENT_PREFIX} {i + 1}": k for i, k in enumerate(components)}
            ),
        )
        tables["swap_null"] = swap_table
        for row in swap_table.itertuples():
            _logger.info(
                f"[{music_type.value}] swap null {row.metric} {row.component}: "
                f"observed {row.observed:.4g}, null {row.null_mean:.4g} ± "
                f"{row.null_sd:.3g}, p = {row.p:.3g}"
                + (" (two-sided)" if row.two_sided else "")
            )
        save_npz_atomic(
            results_dir / f"{prefix}__swap_null.npz",
            components=np.asarray(components),
            participants=np.asarray(participants[conditions[0]]),
            flips=flips,
            exact=np.asarray(swap_exact),
            **{f"null__{m}": v for m, v in swap.items()},
        )
    for name, frame in tables.items():
        frame.insert(0, "variant", run_label(variant, args))
        frame.insert(1, "music_type", music_type.value)
        frame.to_csv(results_dir / f"{prefix}__{name}.csv", index=False)
    save_npz_atomic(
        results_dir / f"{prefix}__maps.npz",
        components=np.asarray(components),
        conditions=np.asarray(conditions),
        freqs=freqs,
        epoch_times=epoch_times,
        reference=np.asarray(args.reference),
        baseline=np.asarray(baseline if baseline is not None else [], dtype=float),
        window=np.asarray(window),
        filters=store["filters"],
        assr_filters=store.get("assr_filters", store["filters"]),
        music_pca=np.asarray(args.music_pca or 0),
        music_pca_correlation=store.get(
            "music_pca_correlation", np.ones(len(components))
        ),
        assr_patterns=store["patterns"],
        channel_names=np.asarray(store["channels"]),
        **{f"maps__{c}": maps[c] for c in conditions},
        **{f"participants__{c}": np.asarray(participants[c]) for c in conditions},
        **{f"n_trials__{c}": np.asarray(onsets[c].size) for c in conditions},
        **{f"music_patterns__{c}": music_patterns[c] for c in conditions},
    )
    _logger.info(f"saved {results_dir / prefix}__*")
    for condition in conditions:
        r = mb.pattern_correlation(music_patterns[condition], store["patterns"])
        _logger.info(
            f"[{condition}] r(music pattern, ASSR pattern) per component: "
            f"{np.round(r, 3).tolist()}"
        )

    if args.skip_plots:
        return
    label = (
        conditions[0]
        if len(conditions) == 1
        else ConditionVariants.JOINED_SEPARATE.value
    )
    plots_dir = (
        ProjectPaths.analysis_plots_dir(
            mb.STAGE,
            f"{label}_{music_type.value}",
            spectrum=_spectrum(args.band),
            analysis_type=run_label(variant, args),
            n_pca=args.n_pca,
            root=args.save_dir,
        )
        / events_token
        / token
    )
    plots_dir.mkdir(parents=True, exist_ok=True)
    _draw(
        args,
        store,
        conditions,
        participants,
        maps,
        {c: onsets[c].size for c in conditions},
        (isc_group, isc_subjects, isc_tests),
        (freq_group, freq_subjects),
        music_patterns,
        freqs,
        epoch_times,
        comp_index,
        comp_names,
        tag,
        f"{label}_{music_type.value}",
        plots_dir,
        baseline=baseline,
        pca_baseline=pca_baseline_path(args, music_type, view, events_token, token),
    )
    if null is not None:
        for stem, family, columns, rows in _null_figures(conditions):
            plot_shift_null_rows(
                observed,
                null,
                table,
                rows,
                columns,
                components,
                title=f"Time-shift null: {family} — {tag}\nthe same filter on every "
                "recording circularly shifted by its own random lag; mean phase "
                f"coherence of the shifts {np.mean(coherence):.2f}",
                save_path=plots_dir / f"shift_null_{stem}.png",
            )
            plt.close("all")
    if swap is not None:
        first, second = conditions
        plot_shift_null_rows(
            {m: v[0] for m, v in swap.items()},
            swap,
            swap_table,
            [
                ("onset", ["onset_contrast", "onset_snr_difference"]),
                ("whole recording", ["whole_contrast", "whole_snr_difference"]),
                ("ISC", [None, "isc_difference"]),
            ],
            [
                f"{first} − {second}\nTF energy of the paired t",
                f"{first} − {second}\ndifference of the SNR energies / ISCs",
            ],
            components,
            title=f"Condition-swap null — {tag}\nevery participant's {first} and "
            f"{second} recordings exchanged in "
            f"{'every' if swap_exact else 'random'} pattern",
            null_label="relabellings",
            two_sided=mb.SWAP_TWO_SIDED,
            share_x=False,
            save_path=plots_dir / "swap_null.png",
        )
        plt.close("all")
    sections = []
    if music_type == MusicTypeVariants.PSYTRANCE:
        sections = load_music_events(
            ConditionVariants(conditions[0]),
            music_type,
            kinds=[MusicEventKinds.SECTION],
            experiment=experiment,
            root=args.processed_dir,
        )["time_s"].tolist()
    band = None
    if null_isc_time is not None:
        band = {
            name: tuple(np.quantile(v, [0.025, 0.975], axis=0))
            for name, v in null_isc_time.items()
        }
    plot_isc_time(
        window_centres,
        isc_time,
        components,
        label=f"{tag}, {args.isc_window_s:g} s windows",
        null_band=band,
        time_marks=[t for t in sections if t <= n_common / sfreq],
        save_path=plots_dir / "isc_time.png",
    )
    plt.close("all")
    # The whole track, binned: rows are z-scored along time, so a condition mean away
    # from 0 is a moment the listeners share (what the whole_* metrics score). It
    # depends on neither the events nor the epoch, so it goes beside their folders.
    stacked_bins, bin_participants, bin_conditions = mb.stack_conditions(
        binned, participants, conditions
    )
    width = max(1, int(round(args.whole_bin_s * sfreq)))
    whole_s = stacked_bins.shape[-1] * width / sfreq
    whole_marks = [t for t in sections if t <= whole_s]
    whole_path = plots_dir.parent.parent / "condition_mean_tf_maps_whole.png"
    plot_condition_mean_tf_maps(
        stacked_bins,
        bin_participants,
        bin_conditions,
        conditions,
        freqs,
        (np.arange(stacked_bins.shape[-1]) + 0.5) * width / sfreq,
        comp_index,
        label=(
            f"{run_label(variant, args)} pca{args.n_pca} on {music_type.value}, {view}, "
            f"{args.whole_bin_s:g} s bins of the time-z-scored maps"
        ),
        time_marks=np.asarray(whole_marks) if whole_marks else None,
        alignment_note="ASSR fit's anchor",
        component_prefix=COMPONENT_PREFIX,
        component_names=comp_names,
        panel_size=WHOLE_PANEL_SIZE,
        save_path=whole_path,
    )
    plt.close("all")
    _logger.info(f"figures in {plots_dir}; the whole track in {whole_path}")


def _shift_null(
    args: argparse.Namespace,
    context: mb.MetricContext,
    onsets: dict[str, np.ndarray],
    conditions: list[str],
    sfreq: float,
) -> tuple[dict, dict, dict, np.ndarray]:
    """Every metric, and the ISC over time, under ``--shift_null`` random shifts.

    :return: Metric → ``(N, K)``; group → ``(N, K, windows)``; condition →
        ``(N, P_c)`` shifts; ``(N,)`` phase coherence of each surrogate's shifts
        against the median event period.
    """
    n = args.shift_null
    shifts = mb.draw_shifts(
        n,
        {c: context.sources[c].shape[0] for c in conditions},
        context.n_times,
        int(round(args.shift_null_min_s * sfreq)),
        np.random.default_rng(args.shift_null_seed),
    )
    null: dict[str, list] = {}
    null_isc_time: dict[str, list] = {}
    started = time.time()
    for i in range(n):
        metrics, isc_time = context.evaluate({c: shifts[c][i] for c in conditions})
        for metric, values in metrics.items():
            null.setdefault(metric, []).append(values)
        for name, values in isc_time.items():
            null_isc_time.setdefault(name, []).append(values)
        if (i + 1) % 20 == 0 or i + 1 == n:
            _logger.info(
                f"shift null: {i + 1}/{n} surrogates ({time.time() - started:.0f}s)"
            )
    period = float(np.median(np.diff(onsets[conditions[0]])))
    coherence = phase_coherence(
        np.concatenate([shifts[c] for c in conditions], axis=1), period
    )
    _logger.info(
        f"shift null: phase coherence of the shifts against the {period / sfreq * 1000:.0f} "
        f"ms event period, mean {coherence.mean():.2f}, max {coherence.max():.2f} "
        "(1 = every recording shifted by the same beat phase)"
    )
    return (
        {m: np.stack(v) for m, v in null.items()},
        {name: np.stack(v) for name, v in null_isc_time.items()},
        shifts,
        coherence,
    )


def _draw(
    args: argparse.Namespace,
    store: dict,
    conditions: list[str],
    participants: dict[str, list[str]],
    maps: dict[str, np.ndarray],
    n_trials: dict[str, int],
    isc: tuple,
    freq_isc: tuple,
    music_patterns: dict[str, np.ndarray],
    freqs: np.ndarray,
    epoch_times: np.ndarray,
    comp_index: list[int],
    comp_names: list[str],
    tag: str,
    dataset_label: str,
    plots_dir: Path,
    *,
    baseline: tuple[float, float] | None,
    pca_baseline: Path | None = None,
) -> None:
    trials_note = ", ".join(f"{c} {n} events" for c, n in n_trials.items())
    shared = {
        "label": f"{tag}\n{trials_note}",
        "alignment_note": "ASSR fit's anchor",
        "component_prefix": COMPONENT_PREFIX,
        "component_names": comp_names,
        "unit": map_unit(baseline),
    }
    stacked, rows_participants, rows_conditions = mb.stack_conditions(
        maps, participants, conditions
    )
    marks = epoch_marks(baseline)
    onset, onset_index, onset_names = with_pca_baseline(
        pca_baseline,
        stacked,
        rows_participants,
        rows_conditions,
        comp_index,
        comp_names,
        freqs,
        epoch_times,
    )
    plot_condition_mean_tf_maps(
        onset,
        rows_participants,
        rows_conditions,
        conditions,
        freqs,
        epoch_times,
        onset_index,
        epoch_marks=marks,
        equalize=False,
        save_path=plots_dir / "condition_mean_tf_maps_onset.png",
        **{**shared, "component_names": onset_names},
    )
    plt.close("all")
    if not args.skip_participant_plots:
        # This plotter puts the label into each file name: keep it a plain token.
        plot_participant_condition_tf_maps(
            stacked,
            rows_participants,
            rows_conditions,
            conditions,
            freqs,
            epoch_times,
            comp_index,
            root_dir=plots_dir / "participants",
            prefix="onset_",
            epoch_marks=marks,
            equalize=False,
            **{**shared, "label": dataset_label},
        )
        plt.close("all")

    isc_group, isc_subjects, isc_tests = isc
    # plot_condition_isc indexes components 1..K; the table carries store numbers.
    renumber = {k: i + 1 for i, k in enumerate(args.components)}
    plot_condition_isc(
        isc_group.assign(component=isc_group["component"].map(renumber)),
        isc_subjects.assign(component=isc_subjects["component"].map(renumber)),
        None
        if isc_tests is None
        else isc_tests.assign(component=isc_tests["component"].map(renumber)),
        conditions,
        comp_index,
        label=f"{tag} (ISC over every frequency and frame)",
        fit_isc=store["fit_isc"],
        save_path=plots_dir / "condition_isc.png",
    )
    plt.close("all")
    plot_frequency_isc(
        *freq_isc,
        conditions,
        args.components,
        label=tag,
        save_path=plots_dir / "frequency_isc.png",
    )
    plt.close("all")

    n_channels = len(store["channels"])
    pattern_note = (
        "every bin"
        if args.pattern_freqs is None
        else f"{args.pattern_freqs[0]:g}-{args.pattern_freqs[1]:g} Hz"
    )
    for i, name in enumerate(comp_names):
        stack = [store["filters"][i], store["patterns"][i]] + [
            music_patterns[c][i] for c in conditions
        ]
        panels = ["ASSR filter", "ASSR pattern"] + [
            f"music pattern\n{c}" for c in conditions
        ]
        if "assr_filters" in store:
            stack.insert(0, store["assr_filters"][i])
            panels[0] = f"filter in music\nPCA {args.music_pca}"
            panels.insert(0, "ASSR filter")
        maps_k = np.vstack(stack)
        r = mb.pattern_correlation(
            maps_k, np.repeat(store["patterns"][i][None], len(stack), axis=0)
        )
        plot_shared_topomaps(
            maps_k,
            r,
            store["info"],
            n_channels,
            range(len(stack)),
            label=f"{name}, {tag}",
            title=f"Filter and forward patterns (music covariance over {pattern_note})",
            panel_names=panels,
            value_label="r(ASSR pattern)",
            save_path=plots_dir / f"topomaps_{name.replace(' ', '')}.png",
        )
        plt.close("all")
    _logger.info(f"figures in {plots_dir}")


def main(argv: list[str] | None = None) -> None:
    args = _build_arg_parser().parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, str(args.log_level).upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    run(args)


if __name__ == "__main__":
    main()
