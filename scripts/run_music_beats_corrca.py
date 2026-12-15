"""
Stage 11 — CorrCA fitted on the music, read around the music's beats.

Stage 10 applies an ASSR CorrCA filter to the music. This stage fits CorrCA on the
music recordings themselves (the stage-06b method), then reads the components the
stage-10 way. For every fit in ``--fits`` and every piece in ``--music_type``:

1. **Fit** (stage 06b, streamed). Each recording's wavelet power is z-scored along
   time per (channel, frequency), ``log10`` first with ``--log_power``, and the CorrCA
   covariances accumulated a few bins at a time (``--fit_freq_chunk``): the music
   store (~5 GB per recording) is never held whole. Fits: ``separate`` (subject-axis
   join), ``tracks`` (time-axis join), ``placebo_fit`` / ``psilocybin_fit`` (the paired
   recordings of one condition), ``placebo_fit_all`` (every Placebo recording). Every
   recording is cut to the cohort's shortest, so one frame is one moment of the music.
   The sign of each component makes its shared forward pattern positive over the ASSR
   electrodes, as in 06b. The same pass gives every leave-one-participant-out refit
   (06b's influence). The fit is kept in ``__fit.npz`` and read back by a later run
   with the same recordings (``--force_fit`` refits).
2. **Projection.** Every recording read is projected through the filters at every
   bin, and its channel covariance kept for its forward pattern.
3. **The stage-10 read-out** of the components (``--components``, default every one
   drawn): the event-locked TF maps around the music events (by default row-centred
   on an epoch with the event in the middle, or with ``--reference baseline``
   referenced to a pre-event window, as stage 10 does), their TF energies and
   the whole recording's (SNR per condition and pooled, Placebo − Psilocybin), the
   CorrCA ISC over the whole map, per frequency and in sliding windows.
4. **The refit time-shift null** (``--shift_null N``). The filters were fitted on the
   data they are read on, so the fixed-filter null of stage 10 would set an in-sample
   value against out-of-sample ones. Here every recording is circularly shifted by
   its own lag, CorrCA is **refitted** on the shifted recordings (exact in the fit's
   component space, 06b's ``shift_null_fits``) and every metric of the surrogate fit's
   components is read on the shifted data, components matched by rank.
   ``fit_isc`` is the fit's own ISC against the surrogate fits'.
5. **The condition-swap null** (stage 10), only for ``separate``: the one fit blind
   to the condition labels, so a relabelling leaves its filters as they are.
6. Figures: the shared filter and pattern; the influence (06b); per condition and
   participant the forward patterns; the condition ISC, per frequency and over time;
   the condition-mean whole-recording maps; the event-locked maps; the nulls.

Method and caveats: ``docs/analyses/11-music-beats-corrca/README.md``.

Outputs::

    data/processed/psilo_music/iva_results/<JoinedSeparate|JoinedTracks>/
        corrca_channel_<join>__<Music>__broadband__pca<N>.npz   # --store_components,
                                                                # as 06b writes it
    results/psilo_music/music_beats_corrca__<variant>__<spectrum>__pca<N>__<Music>
        __fit.npz, __fit_influence.csv                 # the fit and its influence
        __<view>__<events>__<epoch>__metrics.csv, __values.csv, __shift_null.csv/.npz,
            __swap_null.csv/.npz, __isc*.csv, __isc_time.csv, __maps.npz
    plots/11-music-beats-corrca/<FitLabel>_<Music>/broadband/<variant>/pca_<N>/
        shared_spatial_topomap_pattern.png, shared_spatial_topomap_filter.png,
        influence/corrca_influence.png, influence/corrca_heldout_isc.png
        <view>/condition_mean_topomaps.png, participants/topomaps_*.png,
            condition_isc.png, frequency_isc.png, isc_time.png,
            condition_mean_tf_maps_whole.png
        <view>/<events>/<epoch>/condition_mean_tf_maps_onset.png,
            participants/onset_*.png, shift_null_{isc,contrast,snr}.png, swap_null.png

``<view>`` is the conditions read and the cohort, e.g. ``Placebo-Psilocybin_paired``.

Examples::

    python scripts/run_music_beats_corrca.py --fits separate --music_type PSYTRANCE

    python scripts/run_music_beats_corrca.py --fits separate --reference baseline

    python scripts/run_music_beats_corrca.py --fits placebo_fit_all \\
        --conditions Placebo --cohort all

    python scripts/run_music_beats_corrca.py --n_subjects 4 --n_times 7500 \\
        --shift_null 10
"""

from __future__ import annotations

import argparse
import functools
import logging
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless: no display on a compute node

import matplotlib.pyplot as plt  # noqa: E402
import mne  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent.parent))

from scripts.analysis_common import (  # noqa: E402
    CORRCA_ALIGNMENT_NOTE,
    CORRCA_ALIGNMENT_NOTE_NONE,
    INFLUENCE_SUBDIR,
    MAX_DRAWN_COMPONENTS,
    CORRCA_LOG_OF,
    STABILITY_COMPONENTS,
    _write_influence_readouts,
    add_iva_store_args,
    corrca_anchor_mask,
    corrca_store_extras,
)
from scripts.run_assr_snr_grid import _stimulus_interval  # noqa: E402
from scripts.run_corrca_snr_grid import (  # noqa: E402
    _STORE_CONDITIONS,
    _baseline_interval,
    baseline_window,
)
from scripts.run_music_beats_assr_component import (  # noqa: E402
    COHORTS,
    MUSIC_TYPES,
    WHOLE_PANEL_SIZE,
    _epoch,
    _epoch_token,
    _event_kinds,
    _null_figures,
    add_comparison_arg,
    add_pca_baseline_arg,
    add_reference_arg,
    analysis_views,
    pca_baseline_path,
    readout_args,
    epoch_marks,
    epoch_tag,
    map_unit,
    onset_window,
    view_token,
    with_pca_baseline,
)
from src.analysis import assr_trials as at  # noqa: E402
from src.analysis import music_beats_assr_component as mb  # noqa: E402
from src.analysis import music_beats_corrca as mc  # noqa: E402
from src.analysis.corrca import (  # noqa: E402
    ANCHOR_STRENGTH_FLOOR,
    CorrcaResult,
    ShiftNull,
    annotate_influence,
    condition_isc,
    fit_corrca_from_covariances,
    forward_patterns,
    jackknife_statistics,
    leave_group_out_influence,
    paired_condition_test,
    pattern_anchor_signs,
    phase_coherence,
    projected_isc,
    shift_null_fits,
    shift_null_table,
)
from src.definitions.constants import ProjectPaths  # noqa: E402
from src.definitions.fields import (  # noqa: E402
    REAL_CONDITIONS,
    ConditionVariants,
    CoordinateSystems,
    ExperimentNames,
    IvaComponentArrays,
    MusicEventKinds,
    MusicTypeVariants,
    SpectrumTypeVariants,
)
from src.io.iva_store import iva_results_path, save_iva_components  # noqa: E402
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
    plot_condition_mean_topomaps,
    plot_participant_condition_tf_maps,
    plot_participant_condition_topomaps,
)
from src.visualization.music_beats_assr_component_plots import (  # noqa: E402
    plot_frequency_isc,
    plot_isc_time,
    plot_shift_null_rows,
)

_logger = logging.getLogger(__name__)

#: The spectrum level of every output: the fit reads every bin of the store.
SPECTRUM = SpectrumTypeVariants.BROADBAND.value


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Stage 11: CorrCA fitted on the music, read around the music "
        "events.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    fit = parser.add_argument_group("the CorrCA fit")
    fit.add_argument(
        "--fits",
        nargs="+",
        default=["separate"],
        choices=list(mc.FITS),
        help="Fits made, one after another: separate (subject-axis join), tracks "
        "(time-axis join), placebo_fit / psilocybin_fit (the paired recordings of "
        "one condition), placebo_fit_all (every Placebo recording).",
    )
    fit.add_argument("--n_pca", type=int, default=5)
    fit.add_argument("--gamma", type=float, default=0.0, help="R_w shrinkage.")
    fit.add_argument(
        "--log_power",
        action="store_true",
        help="Fit on log10 power (the '_log' variant of 06b).",
    )
    fit.add_argument(
        "--force_fit",
        action="store_true",
        help="Refit even when a matching __fit.npz exists.",
    )
    fit.add_argument(
        "--fit_freq_chunk",
        type=int,
        default=mc.DEFAULT_FIT_FREQ_CHUNK,
        help="Bins of every fitted recording held at once in the fit pass.",
    )
    fit.add_argument(
        "--skip_influence",
        action="store_true",
        help="No leave-one-participant-out influence.",
    )
    fit.add_argument(
        "--components",
        type=int,
        nargs="+",
        default=None,
        help=f"1-based components read; default the first {MAX_DRAWN_COMPONENTS}.",
    )
    fit.add_argument(
        "--coordinate_system", default=CoordinateSystems.HYDROGEL_257_NO_FIDUCIALS.value
    )
    fit.add_argument(
        "--lenient_mask",
        action="store_true",
        help="Anchor on the ASSR electrodes present, even if some are missing.",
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
        help="Conditions read (the fit reads its own, whatever this says).",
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
        "--event_kinds",
        nargs="+",
        default=None,
        choices=[k.value for k in MusicEventKinds if k != MusicEventKinds.START],
        help="Events used as onsets; default kick for PSYTRANCE, beat for CLASSIC.",
    )
    music.add_argument("--keep_uncertain", action="store_true")
    music.add_argument("--min_gap_s", type=float, default=None)
    music.add_argument("--wavelet_data_dir", type=Path, default=None)
    music.add_argument("--processed_dir", type=Path, default=None)
    music.add_argument("--n_subjects", type=int, default=None)
    music.add_argument(
        "--n_channels",
        type=int,
        default=None,
        help="Keep only the first this many channels (a quick run).",
    )
    music.add_argument(
        "--n_times",
        type=int,
        default=None,
        help="Keep only the first this many frames (a quick run).",
    )

    epoch = parser.add_argument_group("the event-locked trials")
    epoch.add_argument("--pre_s", type=float, default=None)
    epoch.add_argument("--post_s", type=float, default=None)
    epoch.add_argument(
        "--baseline",
        type=_baseline_interval,
        default=None,
        help="Pre-event window 'lo:hi' s (write --baseline=-0.25:-0.05); default per "
        "piece (PSYTRANCE -0.05:-0.02, CLASSIC -0.25:-0.05). Selects "
        "--reference baseline.",
    )
    add_reference_arg(epoch)
    epoch.add_argument(
        "--stimulus_interval",
        type=_stimulus_interval,
        default=None,
        help="Window 'lo:hi' s the onset metrics read; default the whole epoch "
        "(with --reference baseline 0:post_s).",
    )
    epoch.add_argument("--whole_bin_s", type=float, default=0.2)
    epoch.add_argument("--freq_chunk", type=int, default=mb.DEFAULT_FREQ_CHUNK)

    null = parser.add_argument_group("the nulls and the ISC over time")
    null.add_argument(
        "--shift_null",
        type=int,
        default=200,
        metavar="N",
        help="Surrogates of the refit time-shift null; 0 skips it.",
    )
    null.add_argument("--shift_null_min_s", type=float, default=2.0)
    null.add_argument("--shift_null_seed", type=int, default=0)
    null.add_argument(
        "--no_swap_null",
        action="store_true",
        help="Skip the condition-swap null (separate fit, paired, both conditions).",
    )
    null.add_argument("--n_swaps", type=int, default=mb.DEFAULT_N_SWAPS, metavar="N")
    null.add_argument("--swap_seed", type=int, default=0)
    null.add_argument("--isc_window_s", type=float, default=10.0)
    null.add_argument("--isc_step_s", type=float, default=1.0)

    output = parser.add_argument_group("output")
    output.add_argument("--save_dir", type=Path, default=None)
    output.add_argument("--results_dir", type=Path, default=None)
    output.add_argument("--skip_plots", action="store_true")
    output.add_argument("--skip_participant_plots", action="store_true")
    add_pca_baseline_arg(output)
    output.add_argument("--log_level", default="INFO")
    add_iva_store_args(parser)
    return parser


def run(args: argparse.Namespace) -> None:
    """Every requested fit on every requested music type."""
    if args.components is not None and any(k < 1 for k in args.components):
        raise ValueError(f"--components are 1-based; got {args.components}.")
    for name in args.fits:
        for music in args.music_type:
            run_music(args, name, MusicTypeVariants(music))


def _variant(args: argparse.Namespace, fit_name: str) -> str:
    return f"{fit_name}_log" if args.log_power else fit_name


def _results_dir(args: argparse.Namespace) -> Path:
    path = (
        Path(args.results_dir)
        if args.results_dir
        else ProjectPaths.PROJECT_ROOT / "results" / ExperimentNames.PSILO_MUSIC.value
    )
    path.mkdir(parents=True, exist_ok=True)
    return path


def _topo_info(channels: list[str], sfreq: float, system: CoordinateSystems):
    """An EEG ``Info`` on *channels* with the project montage, for the topomaps."""
    montage_path, _ = ProjectPaths.get_coordinates_file_path(system)
    info = mne.create_info(list(channels), sfreq=sfreq, ch_types="eeg")
    info.set_montage(mne.channels.read_custom_montage(montage_path), on_missing="warn")
    return info


def _rows(loaded: list[str], wanted: list[str]) -> list[int]:
    index = {p: i for i, p in enumerate(loaded)}
    return [index[p] for p in wanted]


def _take(array: np.ndarray, rows: list[int]) -> np.ndarray:
    """*array*'s *rows*, a view when they are every row in order."""
    return array if rows == list(range(len(array))) else array[rows]


def _subject_keys(layout: mc.FitLayout) -> np.ndarray:
    return np.asarray(["|".join(f"{c}:{p}" for c, p in s) for s in layout.subjects])


# ---------------------------------------------------------------------------
# The fit
# ---------------------------------------------------------------------------


def _stored_fit(
    path: Path,
    layout: mc.FitLayout,
    channels: list[str],
    n_times: int,
    args: argparse.Namespace,
) -> tuple[CorrcaResult, dict] | None:
    """The fit kept at *path*, when it was made on the same recordings and settings."""
    if args.force_fit or not path.exists():
        return None
    with np.load(path, allow_pickle=False) as stored:
        same = (
            np.array_equal(stored["subjects"], _subject_keys(layout))
            and stored["channel_names"].tolist() == channels
            and int(stored["n_times"]) == n_times
            and bool(stored["log_power"]) == args.log_power
            and float(stored["gamma"]) == args.gamma
            and int(stored["n_pca"]) == args.n_pca
        )
        if not same:
            _logger.info(f"{path.name} was fitted on other data; refitting.")
            return None
        model = CorrcaResult(
            filters=stored["filters"],
            patterns=stored["patterns"],
            isc=stored["isc"],
            n_retained=int(stored["n_retained"]),
            gamma=float(stored["gamma"]),
        )
        anchor = {
            "anchored": bool(stored["anchored"]),
            "flip": stored["anchor_flip"],
            "strength": stored["anchor_strength"],
        }
    _logger.info(f"read the fit from {path}")
    return model, anchor


def _fit(
    args: argparse.Namespace,
    layout: mc.FitLayout,
    wavelet_sets: dict,
    channels: list[str],
    channel_index: np.ndarray | None,
    n_times: int,
    label: str,
) -> tuple[CorrcaResult, dict, pd.DataFrame | None]:
    """Stream the fit's recordings once: CorrCA, its sign and its influence."""
    started = time.time()
    _logger.info(
        f"[{label}] fitting on {len(layout.subjects)} subject(s) of "
        f"{layout.n_segments} segment(s), {len(layout.recordings)} recording(s), "
        f"{len(channels)} channels, {n_times} frames"
    )
    stats = jackknife_statistics(
        mc.fit_chunks(
            lambda key: wavelet_sets[key[0]].open(key[1]),
            layout,
            n_freqs=wavelet_sets[layout.recordings[0][0]].n_freqs,
            n_times=n_times,
            channel_index=channel_index,
            log_power=args.log_power,
            freq_chunk=args.fit_freq_chunk,
        ),
        layout.groups,
    )
    model = fit_corrca_from_covariances(
        stats.covariances, n_pca=args.n_pca, gamma=args.gamma
    )
    _logger.info(
        f"[{label}] CorrCA: {model.n_components} component(s) in a "
        f"{model.n_retained}-dim R_w subspace; fit ISC "
        f"{np.round(model.isc, 4).tolist()} ({time.time() - started:.0f}s)"
    )
    mask = corrca_anchor_mask(
        channels,
        CoordinateSystems(args.coordinate_system),
        lenient_mask=args.lenient_mask,
    )
    if mask is None:
        _logger.warning(
            f"[{label}] no ASSR electrode in this montage; components keep the fit's "
            "orientation (largest shared-pattern weight positive)."
        )
        flip = np.ones(model.n_components)
        strength = np.full(model.n_components, np.nan)
    else:
        flip, strength = pattern_anchor_signs(model.patterns, mask)
        model = model.oriented(flip)
        _logger.info(
            f"[{label}] sign anchor (shared pattern mean over the ASSR electrodes): "
            f"{int((flip < 0).sum())}/{flip.size} flipped, "
            f"{int((strength < ANCHOR_STRENGTH_FLOOR).sum())} decided below "
            f"|mean| / RMS {ANCHOR_STRENGTH_FLOOR}"
        )
    influence = None
    if not args.skip_influence:
        start = time.time()
        influence = annotate_influence(
            leave_group_out_influence(stats, model, n_pca=args.n_pca, gamma=args.gamma),
            layout.participants,
            layout.conditions,
        )
        _logger.info(
            f"[{label}] influence: {len(layout.groups)} leave-one-out refit(s) "
            f"({time.time() - start:.0f}s)"
        )
    anchor = {"anchored": mask is not None, "flip": flip, "strength": strength}
    return model, anchor, influence


# ---------------------------------------------------------------------------
# One fit, one piece
# ---------------------------------------------------------------------------


def run_music(
    args: argparse.Namespace, fit_name: str, music_type: MusicTypeVariants
) -> None:
    """Fit on one piece, project, read around the events, test, draw."""
    experiment = ExperimentNames.PSILO_MUSIC
    spec = mc.FITS[fit_name]
    variant = _variant(args, fit_name)
    views = analysis_views(args)
    read_conditions = {c for conditions, _ in views for c in conditions}
    label = f"{variant} {music_type.value}"

    # ---- cohorts: what the fit reads, what is read out, what is loaded --------
    # A one-condition fit's store holds the join it reads: both conditions.
    needed = sorted(
        read_conditions
        | (
            {spec.condition}
            if spec.condition and not args.store_components
            else {c.value for c in REAL_CONDITIONS}
        )
    )
    wavelet_sets = {
        c: find_wavelet_set(
            wavelet_label_dir(
                args.wavelet_data_dir, experiment, f"{c}_{music_type.value}"
            )
        )
        for c in needed
    }
    first = wavelet_sets[needed[0]]
    freqs, sfreq = first.freqs, first.sfreq
    for c in needed[1:]:
        other = wavelet_sets[c]
        if (
            not np.allclose(other.freqs, freqs)
            or other.sfreq != sfreq
            or other.channel_names != first.channel_names
        ):
            raise ValueError(f"{music_type.value}: the conditions' stores differ.")
    available = {c: wavelet_sets[c].participants for c in needed}
    layout = mc.fit_layout(spec, available, args.n_subjects)
    view_participants = [
        mb.cohort(
            {c: available[c] for c in conditions},
            paired=cohort == "paired",
            n_subjects=args.n_subjects,
        )
        for conditions, cohort in views
    ]
    store = (
        mc.store_layout(spec, layout, available, args.n_subjects)
        if args.store_components
        else layout
    )
    loaded = {
        c: sorted(
            {p for vp in view_participants for p in vp.get(c, [])}
            | {p for rc, p in [*layout.recordings, *store.recordings] if rc == c}
        )
        for c in needed
    }
    loaded = {c: ps for c, ps in loaded.items() if ps}
    channels = list(first.channel_names)
    channel_index = None
    if args.n_channels is not None and args.n_channels < len(channels):
        channels = channels[: args.n_channels]
        channel_index = np.arange(args.n_channels)
    lengths = [
        wavelet_sets[c].open(p).shape[-1] for c, ps in loaded.items() for p in ps
    ]
    n_times = min(lengths) if args.n_times is None else min(*lengths, args.n_times)
    _logger.info(
        f"[{label}] fit on {len(layout.subjects)} subject(s) "
        f"({', '.join(sorted(set(layout.participants)))}); read "
        + "; ".join(
            f"{view_token(*v)}: " + ", ".join(f"{c} {len(ps)}" for c, ps in vp.items())
            for v, vp in zip(views, view_participants)
        )
        + f"; {n_times} frames ({n_times / sfreq:.0f} s; shortest "
        f"recording {min(lengths)})"
    )

    # ---- 1. the fit ----------------------------------------------------------
    results_dir = _results_dir(args)
    fit_prefix = (
        f"music_beats_corrca__{variant}__{SPECTRUM}__pca{args.n_pca}__"
        f"{music_type.value}"
    )
    fit_path = results_dir / f"{fit_prefix}__fit.npz"
    influence_path = results_dir / f"{fit_prefix}__fit_influence.csv"
    stored = _stored_fit(fit_path, layout, channels, n_times, args)
    fitted = stored is None
    if fitted:
        model, anchor, influence = _fit(
            args, layout, wavelet_sets, channels, channel_index, n_times, label
        )
        save_npz_atomic(
            fit_path,
            fit=np.asarray(fit_name),
            subjects=_subject_keys(layout),
            channel_names=np.asarray(channels),
            n_times=np.asarray(n_times),
            log_power=np.asarray(args.log_power),
            gamma=np.asarray(args.gamma),
            n_pca=np.asarray(args.n_pca),
            filters=model.filters,
            patterns=model.patterns,
            isc=model.isc,
            n_retained=np.asarray(model.n_retained),
            anchored=np.asarray(anchor["anchored"]),
            anchor_flip=anchor["flip"],
            anchor_strength=anchor["strength"],
            freqs=freqs,
            sfreq=np.asarray(sfreq),
        )
        if influence is not None:
            influence.to_csv(influence_path, index=False)
        _logger.info(f"saved {fit_path}")
    else:
        model, anchor = stored
        influence = pd.read_csv(influence_path) if influence_path.exists() else None
    alignment_note = (
        CORRCA_ALIGNMENT_NOTE if anchor["anchored"] else CORRCA_ALIGNMENT_NOTE_NONE
    )
    n_components = model.n_components
    components = (
        list(range(1, min(n_components, MAX_DRAWN_COMPONENTS) + 1))
        if args.components is None
        else list(args.components)
    )
    if max(components) > n_components:
        raise ValueError(
            f"the fit has {n_components} components; asked for {components}."
        )
    comp_ranks = [k - 1 for k in components]

    # The fit's own figures (shared filters and patterns, influence) first: they
    # need nothing below, and a run that stops in a later view keeps them.
    if not args.skip_plots:
        fit_dir = ProjectPaths.analysis_plots_dir(
            mc.STAGE,
            f"{spec.label}_{music_type.value}",
            spectrum=SPECTRUM,
            analysis_type=variant,
            n_pca=args.n_pca,
            root=args.save_dir,
        )
        fit_dir.mkdir(parents=True, exist_ok=True)
        info = _topo_info(channels, sfreq, CoordinateSystems(args.coordinate_system))
        fit_tag = f"{variant} pca{args.n_pca} on {music_type.value}"
        _draw_fit(model, influence, info, components, fit_tag, alignment_note, fit_dir)
        _logger.info(f"fit figures in {fit_dir}")

    # ---- 2. projection of every loaded recording -----------------------------
    sources, rec_cov = {}, {}
    for c, ps in loaded.items():
        _logger.info(f"[{label} {c}] projecting {len(ps)} recording(s)")
        projection = mb.project_components(
            wavelet_sets[c],
            ps,
            model.filters.T,
            channels,
            n_times=n_times,
            log_power=args.log_power,
            freq_chunk=args.freq_chunk,
        )
        sources[c] = projection.sources
        rec_cov[c] = projection.recording_covariances
    if args.store_components:
        _store_components(
            args,
            fit_name,
            music_type,
            model,
            anchor,
            store,
            sources,
            rec_cov,
            loaded,
            available,
            channels,
            freqs,
            sfreq,
            n_times,
            fitted=fitted,
        )
    fit_src = mc.fit_sources(sources, loaded, layout)
    _logger.info(
        f"[{label}] ISC of the fit's subjects re-read through the filters "
        f"{np.round(projected_isc(fit_src), 4).tolist()} (the fit's: "
        f"{np.round(model.isc, 4).tolist()})"
    )

    # ---- 3. the refit shift null's surrogate fits, shared by every view ------
    shifts, refits = None, None
    if args.shift_null > 0:
        shifts = mb.draw_shifts(
            args.shift_null,
            {c: len(ps) for c, ps in loaded.items()},
            n_times,
            int(round(args.shift_null_min_s * sfreq)),
            np.random.default_rng(args.shift_null_seed),
        )
        refits = shift_null_fits(
            fit_src,
            mc.fit_shifts(shifts, loaded, layout),
            segments=mc.fit_segments(layout, n_times),
        )
        _logger.info(
            f"[{label}] refit shift null: {refits.n_surrogates} surrogate fit(s), "
            f"mean ISC of their CC 1 {refits.isc[:, 0].mean():.4f} (the fit's "
            f"{model.isc[0]:.4f})"
        )
    del fit_src

    fitted_state = _Fitted(
        fit_name=fit_name,
        spec=spec,
        variant=variant,
        label=label,
        model=model,
        alignment_note=alignment_note,
        components=components,
        comp_ranks=comp_ranks,
        n_times=n_times,
        freqs=freqs,
        sfreq=sfreq,
        channels=channels,
        results_dir=results_dir,
        fit_prefix=fit_prefix,
        sources=sources,
        rec_cov=rec_cov,
        loaded=loaded,
        shifts=shifts,
        refits=refits,
    )
    # Every read-out (epoch, reference) of every view, on the same fit and refits.
    for sub in readout_args(args, music_type):
        for (conditions, cohort), participants in zip(views, view_participants):
            _read_view(sub, music_type, conditions, cohort, participants, fitted_state)


@dataclass(frozen=True)
class _Fitted:
    """What every view of one fit on one piece shares: the fit, the projected
    recordings and the refit shift null's surrogate fits."""

    fit_name: str
    spec: mc.FitSpec
    variant: str
    label: str
    model: CorrcaResult
    alignment_note: str
    components: list[int]
    comp_ranks: list[int]
    n_times: int
    freqs: np.ndarray
    sfreq: float
    channels: list[str]
    results_dir: Path
    fit_prefix: str
    sources: dict[str, np.ndarray]
    rec_cov: dict[str, np.ndarray]
    loaded: dict[str, list[str]]
    shifts: dict[str, np.ndarray] | None
    refits: ShiftNull | None


def _read_view(
    args: argparse.Namespace,
    music_type: MusicTypeVariants,
    conditions: list[str],
    cohort: str,
    participants: dict[str, list[str]],
    fitted: _Fitted,
) -> None:
    """One view of a fit: the read-out, the nulls, the tables and the figures."""
    experiment = ExperimentNames.PSILO_MUSIC
    paired = cohort == "paired"
    fit_name, spec, variant = fitted.fit_name, fitted.spec, fitted.variant
    model, alignment_note = fitted.model, fitted.alignment_note
    components, comp_ranks = fitted.components, fitted.comp_ranks
    n_components = model.n_components
    comp_index = list(range(len(components)))
    comp_names = [f"{COMPONENT_PREFIX} {k}" for k in components]
    n_times, freqs, sfreq = fitted.n_times, fitted.freqs, fitted.sfreq
    channels, results_dir = fitted.channels, fitted.results_dir
    fit_prefix, sources, rec_cov = fitted.fit_prefix, fitted.sources, fitted.rec_cov
    loaded, shifts, refits = fitted.loaded, fitted.shifts, fitted.refits
    view = view_token(conditions, cohort)
    label = f"{fitted.label} {view}"
    in_sample = ""
    if spec.condition and len(conditions) > 1:
        # A one-condition fit: its own condition's recordings are in-sample.
        others = ", ".join(c for c in conditions if c != spec.condition)
        in_sample = (
            f"; fitted on {spec.condition} only ({spec.condition} in-sample, "
            f"{others} out-of-sample)"
        )
        _logger.info(
            f"[{label}] the {fit_name} fit saw only {spec.condition}: the "
            f"{' − '.join(conditions)} comparison is descriptive, the fit's own "
            "condition favoured by its in-sample fit."
        )

    # ---- the read-out: events, maps, metrics -----------------------------------
    kinds = _event_kinds(args, music_type)
    events_token = "+".join(k.value for k in kinds)
    pre_s, post_s, baseline = _epoch(args, music_type)
    token = _epoch_token(pre_s, post_s, baseline)
    pre, post = mb.epoch_samples(pre_s, post_s, sfreq)
    epoch_times = at.epoch_time_base(pre, post, sfreq)
    window = onset_window(args, pre_s, post_s, baseline)
    window_mask = (epoch_times >= window[0] - 1e-9) & (epoch_times < window[1] - 1e-9)
    if not window_mask.any():
        raise ValueError(f"--stimulus_interval {window} holds no epoch sample.")
    tag = (
        f"{variant} pca{args.n_pca} on {music_type.value}, {events_token} "
        f"({epoch_tag(pre_s, post_s, baseline)}){in_sample}"
    )
    onsets = {}
    for c in conditions:
        events = load_music_events(
            ConditionVariants(c),
            music_type,
            sfreq=sfreq,
            kinds=kinds,
            experiment=experiment,
            root=args.processed_dir,
        )
        frames = mb.event_frames(
            events,
            drop_uncertain=not args.keep_uncertain,
            min_gap_s=args.min_gap_s,
            sfreq=sfreq,
        )
        onsets[c] = mb.usable_onsets(frames, n_times, pre, post)
        _logger.info(f"[{label} {c}] {onsets[c].size} {events_token} event(s)")
    read_rows = {c: _rows(loaded[c], participants[c]) for c in conditions}
    read_all = {c: _take(sources[c], read_rows[c]) for c in conditions}
    make_context = functools.partial(
        mb.MetricContext,
        onsets_by_condition=onsets,
        conditions=conditions,
        pre=pre,
        post=post,
        baseline_mask=(
            None if baseline is None else baseline_window(epoch_times, baseline)
        ),
        window_mask=window_mask,
        bin_width=max(1, int(round(args.whole_bin_s * sfreq))),
        paired=paired,
        isc_window=(
            int(round(args.isc_window_s * sfreq)),
            max(1, int(round(args.isc_step_s * sfreq))),
        ),
        reference=args.reference,
    )
    picked = np.eye(n_components)[:, comp_ranks]
    context = make_context(
        {c: mc.rotate_sources(s, picked) for c, s in read_all.items()}
    )
    maps = context.onset_maps()
    observed, isc_time = context.evaluate(onset_maps=maps)
    observed["fit_isc"] = model.isc[comp_ranks]
    for metric, values in observed.items():
        _logger.info(f"[{label}] {metric}: {np.round(values, 4).tolist()}")
    value_frames = [
        mb.window_values(maps[c], participants[c], c, freqs, epoch_times, window)
        for c in conditions
    ]

    # ---- 4. the refit shift null ---------------------------------------------
    window_centres = (context.isc_starts + context.isc_width / 2) / sfreq
    null, null_isc_time, coherence = None, None, None
    if refits is not None:
        read_shifts = {c: shifts[c][:, read_rows[c]] for c in conditions}
        null, null_isc_time = mc.refit_null_metrics(
            read_all, refits, read_shifts, comp_ranks, make_context
        )
        null["fit_isc"] = refits.isc[:, comp_ranks]
        period = float(np.median(np.diff(onsets[conditions[0]])))
        coherence = phase_coherence(
            np.concatenate([read_shifts[c] for c in conditions], axis=1), period
        )
        _logger.info(
            f"[{label}] phase coherence of the shifts against the "
            f"{period / sfreq * 1000:.0f} ms event period: mean {coherence.mean():.2f}"
        )

    # ---- 5. the condition-swap null -------------------------------------------
    swap, swap_exact, flips = None, False, None
    if context.paired and not args.no_swap_null:
        if spec.relabelling_invariant:
            start = time.perf_counter()
            flips, swap_exact = mb.swap_flips(
                len(participants[conditions[0]]),
                args.n_swaps or None,
                np.random.default_rng(args.swap_seed),
            )
            swap = context.swap_null(flips, maps)
            _logger.info(
                f"[{label}] swap null: {flips.shape[0]} relabelling(s) "
                f"({'all' if swap_exact else 'drawn'}) in "
                f"{time.perf_counter() - start:.0f} s"
            )
        else:
            _logger.info(
                f"[{label}] no condition-swap null: the {fit_name} fit depends on the "
                "condition labels, so a relabelling would change its filters (only "
                "the separate fit holds them fixed)."
            )

    # ---- 6. synchrony and patterns -------------------------------------------
    isc_group, isc_subjects = condition_isc(context.sources, participants)
    isc_tests = (
        paired_condition_test(isc_subjects, conditions)
        if len(conditions) == 2 and paired
        else None
    )
    freq_group, freq_subjects = mb.frequency_isc(context.sources, participants, freqs)
    renumber = dict(enumerate(components, 1))
    for frame in (isc_group, isc_subjects, freq_group, freq_subjects):
        frame["component"] = frame["component"].map(renumber)
    if isc_tests is not None:
        isc_tests["component"] = isc_tests["component"].map(renumber)
    # Forward patterns: per recording and per condition (pooled over its recordings),
    # every bin, A = R W (Wᵀ R W)⁻¹.
    rec_patterns = {
        c: np.stack(
            [forward_patterns(rec_cov[c][r], model.filters) for r in read_rows[c]]
        )
        for c in conditions
    }
    cond_patterns = {
        c: forward_patterns(rec_cov[c][read_rows[c]].sum(axis=0), model.filters)
        for c in conditions
    }
    binned = context.binned
    del read_all

    # ---- results --------------------------------------------------------------
    prefix = f"{fit_prefix}__{view}__{events_token}__{token}"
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
            row = {"group": name, "component": k, "time_s": window_centres}
            row["isc"] = values[i]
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
    position = {f"{COMPONENT_PREFIX} {i + 1}": k for i, k in enumerate(components)}
    table = swap_table = None
    if null is not None:
        table = shift_null_table(observed, null)
        table.insert(
            2, "fit_component", table["component"].map(position).astype("Int64")
        )
        tables["shift_null"] = table
        for row in table[table["component"] != "best"].itertuples():
            _logger.info(
                f"[{label}] refit shift null {row.metric} CC {row.fit_component}: "
                f"observed {row.observed:.4g}, null {row.null_mean:.4g} ± "
                f"{row.null_sd:.3g}, p = {row.p:.3g}"
            )
        save_npz_atomic(
            results_dir / f"{prefix}__shift_null.npz",
            components=np.asarray(components),
            metrics=np.asarray(list(null)),
            phase_coherence=coherence,
            **{f"null__{m}": v for m, v in null.items()},
            **{f"shifts__{c}": read_shifts[c] for c in conditions},
            **{f"null_isc_time__{n}": v for n, v in null_isc_time.items()},
        )
    if swap is not None:
        swap_table = mb.swap_null_table(swap, exact=swap_exact)
        swap_table.insert(
            2,
            "fit_component",
            swap_table["component"].map(position).astype("Int64"),
        )
        tables["swap_null"] = swap_table
        for row in swap_table.itertuples():
            _logger.info(
                f"[{label}] swap null {row.metric} CC {row.fit_component}: observed "
                f"{row.observed:.4g}, null {row.null_mean:.4g} ± {row.null_sd:.3g}, "
                f"p = {row.p:.3g}" + (" (two-sided)" if row.two_sided else "")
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
        frame.insert(0, "variant", variant)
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
        filters=model.filters[:, comp_ranks].T,
        fit_patterns=model.patterns[comp_ranks],
        channel_names=np.asarray(channels),
        **{f"maps__{c}": maps[c] for c in conditions},
        **{f"participants__{c}": np.asarray(participants[c]) for c in conditions},
        **{f"n_trials__{c}": np.asarray(onsets[c].size) for c in conditions},
        **{f"patterns__{c}": rec_patterns[c][:, comp_ranks] for c in conditions},
        **{
            f"condition_patterns__{c}": cond_patterns[c][comp_ranks] for c in conditions
        },
    )
    _logger.info(f"saved {results_dir / prefix}__*")

    if args.skip_plots:
        return

    # ---- figures ----------------------------------------------------------------
    fit_dir = ProjectPaths.analysis_plots_dir(
        mc.STAGE,
        f"{spec.label}_{music_type.value}",
        spectrum=SPECTRUM,
        analysis_type=variant,
        n_pca=args.n_pca,
        root=args.save_dir,
    )
    view_dir = fit_dir / view
    epoch_dir = view_dir / events_token / token
    epoch_dir.mkdir(parents=True, exist_ok=True)
    info = _topo_info(channels, sfreq, CoordinateSystems(args.coordinate_system))
    sections = []
    if music_type == MusicTypeVariants.PSYTRANCE:
        sections = load_music_events(
            ConditionVariants(conditions[0]),
            music_type,
            kinds=[MusicEventKinds.SECTION],
            experiment=experiment,
            root=args.processed_dir,
        )["time_s"].tolist()
    sections = [t for t in sections if t <= n_times / sfreq]
    fit_tag = f"{variant} pca{args.n_pca} on {music_type.value}"

    _draw_view(
        args,
        model,
        conditions,
        participants,
        rec_patterns,
        cond_patterns,
        binned,
        (isc_group, isc_subjects, isc_tests),
        (freq_group, freq_subjects),
        isc_time,
        null_isc_time,
        window_centres,
        sections,
        info,
        freqs,
        sfreq,
        components,
        f"{fit_tag}, {view}",
        alignment_note,
        view_dir,
    )
    _draw_epoch(
        args,
        conditions,
        participants,
        maps,
        {c: onsets[c].size for c in conditions},
        freqs,
        epoch_times,
        baseline,
        comp_index,
        comp_names,
        tag,
        alignment_note,
        f"{spec.label}_{music_type.value}",
        epoch_dir,
        pca_baseline_path(args, music_type, view, events_token, token),
    )
    if null is not None:
        for stem, family, columns, rows in _null_figures(conditions):
            if stem == "isc":
                rows = rows + [("fit", ["fit_isc"] + [None] * (len(columns) - 1))]
            plot_shift_null_rows(
                observed,
                null,
                table,
                rows,
                columns,
                components,
                title=f"Refit time-shift null: {family} — {tag}\nCorrCA refitted on "
                "every recording circularly shifted by its own lag, its components "
                "read on the shifted data, matched by rank; mean phase coherence "
                f"{np.mean(coherence):.2f}",
                save_path=epoch_dir / f"shift_null_{stem}.png",
            )
            plt.close("all")
    if swap is not None:
        a, b = conditions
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
                f"{a} − {b}\nTF energy of the paired t",
                f"{a} − {b}\ndifference of the SNR energies / ISCs",
            ],
            components,
            title=f"Condition-swap null — {tag}\nevery participant's {a} and {b} "
            f"recordings exchanged in {'every' if swap_exact else 'random'} pattern; "
            "the fit is blind to the labels",
            null_label="relabellings",
            two_sided=mb.SWAP_TWO_SIDED,
            share_x=False,
            save_path=epoch_dir / "swap_null.png",
        )
        plt.close("all")
    _logger.info(f"figures in {view_dir}")


# ---------------------------------------------------------------------------
# The stage-06b component store
# ---------------------------------------------------------------------------


def _store_components(
    args: argparse.Namespace,
    fit_name: str,
    music_type: MusicTypeVariants,
    model: CorrcaResult,
    anchor: dict,
    store: mc.FitLayout,
    sources: dict[str, np.ndarray],
    rec_cov: dict[str, np.ndarray],
    loaded: dict[str, list[str]],
    available: dict[str, list[str]],
    channels: list[str],
    freqs: np.ndarray,
    sfreq: float,
    n_times: int,
    *,
    fitted: bool,
) -> None:
    """Write the fit as stage 06b does (``save_iva_components``), so every 06b reader
    takes it: the store's join, every component's TF map and per-row pattern, the
    filters, shared patterns, fit ISC, per-condition ISC and sign anchor.

    Skipped when the fit was read back and its store already exists: the store is a
    function of the fit and the recordings, both unchanged.
    """
    experiment = ExperimentNames.PSILO_MUSIC
    variant = mc.STORE_VARIANTS[fit_name]
    if args.log_power:
        variant = CORRCA_LOG_OF[variant]
    condition = _STORE_CONDITIONS[mc.STORE_VARIANTS[fit_name]]
    store_dir = (
        Path(args.store_dir)
        if args.store_dir is not None
        else ProjectPaths.PROCESSED_DATA_DIR
    )
    path = iva_results_path(
        experiment, condition, variant, music_type, None, args.n_pca, store_dir
    )
    if not fitted and path.exists():
        _logger.info(f"{path.name}: the stored fit's store exists; not rewritten.")
        return
    spec = mc.FITS[fit_name]
    started = time.time()
    tf_maps = mc.fit_sources(sources, loaded, store)
    row = {c: {p: i for i, p in enumerate(ps)} for c, ps in loaded.items()}
    patterns = np.stack(
        [
            forward_patterns(
                sum(rec_cov[c][row[c][p]] for c, p in subject), model.filters
            ).astype(np.float32)
            for subject in store.subjects
        ]
    )
    # The per-condition ISC of every component, on the paired participants (as 06b's
    # comparison reads them).
    paired = sorted(
        set(available[ConditionVariants.PLACEBO.value])
        & set(available[ConditionVariants.PSILOCYBIN.value])
    )
    paired = [
        p for p in paired if all(p in row.get(c.value, {}) for c in REAL_CONDITIONS)
    ]
    conditions = [c.value for c in REAL_CONDITIONS]
    group_isc, _ = condition_isc(
        {c: sources[c][[row[c][p] for p in paired]] for c in conditions},
        {c: paired for c in conditions},
    )
    extras = {
        **corrca_store_extras(model, group_isc, conditions),
        "polarity_anchor": np.asarray(
            "assr_mask_mean_shared" if anchor["anchored"] else "none"
        ),
        "fit_script": np.asarray("run_music_beats_corrca.py (stage 11, streamed)"),
        "fit_n_times": np.asarray(n_times),
    }
    if anchor["anchored"]:
        extras["polarity_anchor_flip"] = anchor["flip"]
        extras["polarity_anchor_strength"] = anchor["strength"]
    if spec.join == mc.CONDITION:
        extras["corrca_fit_condition"] = np.asarray(spec.condition)
        extras["corrca_fit_cohort"] = np.asarray(spec.cohort)
    if spec.join == mc.TRACKS:
        extras["zscore_mode"] = np.asarray("per_condition")
    # The piece's alignment events (kicks / beats) as the stimulus onsets, local to a
    # condition's own frames, as 06b keeps the ASSR onsets.
    kinds = list(ALIGNMENT_EVENT_KINDS[music_type])
    extras["stimulus_onset_kinds"] = np.asarray([k.value for k in kinds])
    for c in conditions:
        frames = mb.event_frames(
            load_music_events(
                ConditionVariants(c),
                music_type,
                sfreq=sfreq,
                kinds=kinds,
                experiment=experiment,
                root=args.processed_dir,
            )
        )
        extras[f"stimulus_onsets_{c}"] = frames[frames < n_times].astype(np.int64)
    tracks = store.n_segments > 1
    save_iva_components(
        experiment=experiment,
        condition=condition,
        variant=variant,
        music_type=music_type,
        band=None,
        n_pca=args.n_pca,
        sfreq=sfreq,
        participants=store.participants,
        subject_conditions=None if tracks else store.conditions,
        arrays={
            IvaComponentArrays.TF_MAP: tf_maps,
            IvaComponentArrays.CHANNEL_PATTERN: patterns,
        },
        freqs=freqs,
        times=np.arange(tf_maps.shape[-1]) / sfreq,
        channel_names=channels,
        segment_conditions=conditions if tracks else None,
        segment_lengths=[n_times] * store.n_segments if tracks else None,
        extras=extras,
        dtype=args.store_dtype,
        processed_data_dir=store_dir,
        logger=_logger,
    )
    _logger.info(
        f"stored {tf_maps.shape} (rows × components × freqs × times) in "
        f"{time.time() - started:.0f}s"
    )


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------


def _draw_fit(
    model: CorrcaResult,
    influence: pd.DataFrame | None,
    info,
    components: list[int],
    tag: str,
    alignment_note: str,
    fit_dir: Path,
) -> None:
    """The fit's own figures: shared pattern and filter, influence."""
    fit_dir.mkdir(parents=True, exist_ok=True)
    ranks = [k - 1 for k in components]
    for what, maps, title in (
        ("pattern", model.patterns, "Shared CorrCA forward patterns (music fit)"),
        ("filter", model.filters.T, "Shared CorrCA filters (music fit)"),
    ):
        plot_shared_topomaps(
            maps,
            model.isc,
            info,
            maps.shape[1],
            ranks,
            label=tag,
            alignment_note=alignment_note,
            title=title,
            save_path=fit_dir / f"shared_spatial_topomap_{what}.png",
        )
        plt.close("all")
    if influence is not None:
        influence_dir = fit_dir / INFLUENCE_SUBDIR
        influence_dir.mkdir(parents=True, exist_ok=True)
        _write_influence_readouts(
            influence,
            list(range(min(STABILITY_COMPONENTS, model.n_components))),
            label=tag,
            stem="corrca",
            out_dir=influence_dir,
            prefix="",
            logger=_logger,
        )


def _draw_view(
    args: argparse.Namespace,
    model: CorrcaResult,
    conditions: list[str],
    participants: dict[str, list[str]],
    rec_patterns: dict[str, np.ndarray],
    cond_patterns: dict[str, np.ndarray],
    binned: dict[str, np.ndarray],
    isc: tuple,
    freq_isc: tuple,
    isc_time: dict[str, np.ndarray],
    null_isc_time: dict[str, np.ndarray] | None,
    window_centres: np.ndarray,
    sections: list[float],
    info,
    freqs: np.ndarray,
    sfreq: float,
    components: list[int],
    tag: str,
    alignment_note: str,
    view_dir: Path,
) -> None:
    """The figures of the recordings read: patterns, synchrony, whole-piece maps."""
    view_dir.mkdir(parents=True, exist_ok=True)
    ranks = [k - 1 for k in components]
    comp_index = list(range(len(components)))
    n_channels = model.filters.shape[0]
    stacked, rows_participants, rows_conditions = mb.stack_conditions(
        {c: rec_patterns[c][:, ranks] for c in conditions}, participants, conditions
    )
    plot_condition_mean_topomaps(
        stacked,
        rows_participants,
        rows_conditions,
        conditions,
        info,
        n_channels,
        comp_index,
        label=tag,
        alignment_note=alignment_note,
        component_prefix=COMPONENT_PREFIX,
        save_path=view_dir / "condition_mean_topomaps.png",
    )
    plt.close("all")
    if not args.skip_participant_plots:
        plot_participant_condition_topomaps(
            stacked,
            rows_participants,
            rows_conditions,
            conditions,
            info,
            n_channels,
            comp_index,
            label=tag.replace(" ", "_").replace(",", ""),
            root_dir=view_dir / "participants",
            prefix="topomaps_",
            alignment_note=alignment_note,
            component_prefix=COMPONENT_PREFIX,
        )
        plt.close("all")

    isc_group, isc_subjects, isc_tests = isc
    renumber = {k: i + 1 for i, k in enumerate(components)}
    plot_condition_isc(
        isc_group.assign(component=isc_group["component"].map(renumber)),
        isc_subjects.assign(component=isc_subjects["component"].map(renumber)),
        None
        if isc_tests is None
        else isc_tests.assign(component=isc_tests["component"].map(renumber)),
        conditions,
        comp_index,
        label=f"{tag} (ISC over every frequency and frame; in-sample)",
        fit_isc=model.isc[ranks],
        save_path=view_dir / "condition_isc.png",
    )
    plt.close("all")
    plot_frequency_isc(
        *freq_isc,
        conditions,
        components,
        label=tag,
        save_path=view_dir / "frequency_isc.png",
    )
    plt.close("all")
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
        label=f"{tag}, {args.isc_window_s:g} s windows (band: refit shift null)",
        null_band=band,
        time_marks=sections,
        save_path=view_dir / "isc_time.png",
    )
    plt.close("all")

    # The whole piece, binned: rows are z-scored along time, so a condition mean away
    # from 0 is a moment the listeners share.
    stacked_bins, bin_participants, bin_conditions = mb.stack_conditions(
        binned, participants, conditions
    )
    width = max(1, int(round(args.whole_bin_s * sfreq)))
    bin_times = (np.arange(stacked_bins.shape[-1]) + 0.5) * width / sfreq
    plot_condition_mean_tf_maps(
        stacked_bins,
        bin_participants,
        bin_conditions,
        conditions,
        freqs,
        bin_times,
        comp_index,
        label=f"{tag}, {args.whole_bin_s:g} s bins of the time-z-scored maps",
        time_marks=np.asarray(sections) if sections else None,
        alignment_note=alignment_note,
        component_prefix=COMPONENT_PREFIX,
        component_names=[f"{COMPONENT_PREFIX} {k}" for k in components],
        panel_size=WHOLE_PANEL_SIZE,
        save_path=view_dir / "condition_mean_tf_maps_whole.png",
    )
    plt.close("all")


def _draw_epoch(
    args: argparse.Namespace,
    conditions: list[str],
    participants: dict[str, list[str]],
    maps: dict[str, np.ndarray],
    n_trials: dict[str, int],
    freqs: np.ndarray,
    epoch_times: np.ndarray,
    baseline: tuple[float, float] | None,
    comp_index: list[int],
    comp_names: list[str],
    tag: str,
    alignment_note: str,
    dataset_label: str,
    epoch_dir: Path,
    pca_baseline: Path | None = None,
) -> None:
    """The event-locked maps, per condition and per participant; the condition
    means beside the stage-00 music PCA baseline when *pca_baseline* holds it."""
    trials_note = ", ".join(f"{c} {n} events" for c, n in n_trials.items())
    shared = {
        "label": f"{tag}\n{trials_note}",
        "alignment_note": alignment_note,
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
        save_path=epoch_dir / "condition_mean_tf_maps_onset.png",
        **{**shared, "component_names": onset_names},
    )
    plt.close("all")
    if not args.skip_participant_plots:
        plot_participant_condition_tf_maps(
            stacked,
            rows_participants,
            rows_conditions,
            conditions,
            freqs,
            epoch_times,
            comp_index,
            root_dir=epoch_dir / "participants",
            prefix="onset_",
            epoch_marks=marks,
            equalize=False,
            **{**shared, "label": dataset_label},
        )
        plt.close("all")


def main(argv: list[str] | None = None) -> None:
    args = _build_arg_parser().parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, str(args.log_level).upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    run(args)


if __name__ == "__main__":
    main()
