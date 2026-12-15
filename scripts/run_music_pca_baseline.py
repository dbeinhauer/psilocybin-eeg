"""
Stage 00: a plain music PCA baseline, read around the music events like stages 10/11.

No fitted filter: PCA on the music itself (``src/analysis/music_pca_baseline.py``).
For each piece:

1. the channel covariance of the z-scored music power (per channel and frequency,
   along time, as every CorrCA workflow z-scores), pooled over every recording of
   both conditions; read from the per-recording cache stage 10's ``--music_pca``
   writes (``<results_dir>/music_channel_covariance/``), computed where missing;
2. two filters from its eigenvectors: ``PC 1`` (sign: positive mean over the ASSR
   electrodes) and ``PCA <N> mean``, the music kept in its N leading PCs and
   averaged over every channel (``U_N U_Nᵀ 1 / C``);
3. every recording projected through them, cut around the events and referenced
   exactly as stage 10 does (the same epoch defaults, ``--reference`` and views);
4. per view, the maps stored for stages 10 and 11, whose onset figures draw them as
   the right-most columns, and drawn here on their own.

Views: ``--conditions`` / ``--cohort`` (default every Placebo recording) and the
paired Placebo-Psilocybin comparison (``--no_comparison`` skips it); these are the
views stages 10 and 11 read for a Placebo-fitted or a joined filter.

Outputs::

    results/psilo_music/music_pca_baseline__<raw|log>__pca<N>__<Music>__<view>__<events>__<epoch>.npz
    plots/00-preprocessing/<Placebo|JoinedSeparate>_<Music>/broadband/music_pca_baseline/pca_<N>/<events>/<epoch>/
        condition_mean_tf_maps_onset.png

Examples::

    python scripts/run_music_pca_baseline.py

    python scripts/run_music_pca_baseline.py --music_type CLASSIC --n_pca 10

    python scripts/run_music_pca_baseline.py --n_subjects 4 --n_times 6000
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

sys.path.insert(0, str(Path(__file__).parent.parent))

from scripts.analysis_common import corrca_anchor_mask  # noqa: E402
from scripts.run_corrca_snr_grid import (  # noqa: E402
    _baseline_interval,
    baseline_window,
)
from scripts.run_music_beats_assr_component import (  # noqa: E402
    COHORTS,
    MUSIC_TYPES,
    _epoch,
    _epoch_token,
    _event_kinds,
    _results_dir,
    add_comparison_arg,
    add_reference_arg,
    analysis_views,
    epoch_marks,
    epoch_tag,
    map_unit,
    readout_args,
    view_token,
)
from src.analysis import assr_trials as at  # noqa: E402
from src.analysis import music_beats_assr_component as mb  # noqa: E402
from src.analysis import music_pca_baseline as mp  # noqa: E402
from src.definitions.constants import ProjectPaths  # noqa: E402
from src.definitions.fields import (  # noqa: E402
    REAL_CONDITIONS,
    ConditionVariants,
    CoordinateSystems,
    ExperimentNames,
    MusicEventKinds,
    MusicTypeVariants,
    SpectrumTypeVariants,
)
from src.io.wavelet_store import find_wavelet_set, wavelet_label_dir  # noqa: E402
from src.preprocessing.music_labels import load_music_events  # noqa: E402
from src.visualization.iva_condition_plots import (  # noqa: E402
    plot_condition_mean_tf_maps,
)

_logger = logging.getLogger(__name__)


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Stage 00: a plain music PCA baseline, read around the music "
        "events like stages 10 and 11.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    pca = parser.add_argument_group("the music PCA")
    pca.add_argument(
        "--n_pca",
        type=int,
        default=mp.DEFAULT_N_PCA,
        help="PCs the 'PCA <N> mean' filter keeps.",
    )
    pca.add_argument(
        "--log_power",
        action="store_true",
        help="log10 the music power before the z-score (the '*_log' workflows).",
    )
    pca.add_argument(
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
        default=[ConditionVariants.PLACEBO.value],
        choices=[c.value for c in REAL_CONDITIONS],
    )
    music.add_argument("--cohort", default="all", choices=list(COHORTS))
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
        "--n_times",
        type=int,
        default=None,
        help="Keep only the first this many frames (a quick run; stages 10/11 then "
        "find it only with the same --n_times).",
    )

    epoch = parser.add_argument_group("the event-locked trials (as stage 10)")
    epoch.add_argument("--pre_s", type=float, default=None)
    epoch.add_argument("--post_s", type=float, default=None)
    epoch.add_argument("--baseline", type=_baseline_interval, default=None)
    add_reference_arg(epoch)
    epoch.add_argument("--freq_chunk", type=int, default=mb.DEFAULT_FREQ_CHUNK)

    output = parser.add_argument_group("output")
    output.add_argument("--save_dir", type=Path, default=None)
    output.add_argument("--results_dir", type=Path, default=None)
    output.add_argument("--skip_plots", action="store_true")
    output.add_argument("--log_level", default="INFO")
    return parser


def run(args: argparse.Namespace) -> None:
    for music in args.music_type:
        run_music(args, MusicTypeVariants(music))


def run_music(args: argparse.Namespace, music_type: MusicTypeVariants) -> None:
    """One piece: the PCA filters, the projection, every view's maps."""
    experiment = ExperimentNames.PSILO_MUSIC
    views = analysis_views(args)
    needed = sorted({c for conditions, _ in views for c in conditions})
    pooled = [c.value for c in REAL_CONDITIONS]
    wavelet_sets = {
        c: find_wavelet_set(
            wavelet_label_dir(
                args.wavelet_data_dir, experiment, f"{c}_{music_type.value}"
            )
        )
        for c in pooled
    }
    first = wavelet_sets[pooled[0]]
    channels = list(first.channel_names)
    freqs, sfreq = first.freqs, first.sfreq
    for ws in wavelet_sets.values():
        if list(ws.channel_names) != channels or not np.allclose(ws.freqs, freqs):
            raise ValueError(f"{music_type.value}: the conditions' caches differ.")
    results_dir = _results_dir(args)

    # ---- 1-2. the pooled covariance and its PCA filters ----------------------
    covariance, n_recordings = mb.pooled_channel_covariance(
        wavelet_sets,
        mb.cohort(
            {c: ws.participants for c, ws in wavelet_sets.items()},
            paired=False,
            n_subjects=args.n_subjects,
        ),
        channels,
        n_times=args.n_times,
        log_power=args.log_power,
        freq_chunk=args.freq_chunk,
        cache_dir=results_dir / "music_channel_covariance",
    )
    anchor = corrca_anchor_mask(
        channels, CoordinateSystems(args.coordinate_system), lenient_mask=True
    )
    filters, explained = mp.baseline_filters(covariance, args.n_pca, anchor)
    names = mp.baseline_names(args.n_pca)
    _logger.info(
        f"[{music_type.value}] music PCA of {n_recordings} recording(s): variance "
        f"share of PCs 1-{max(args.n_pca, 3)} "
        f"{np.round(explained[: max(args.n_pca, 3)], 3).tolist()}; PC 1 sign "
        f"{'on the ASSR electrodes' if anchor is not None else 'on every channel'}"
    )

    # ---- 3. projection and events ---------------------------------------------
    kinds = _event_kinds(args, music_type)
    events_token = "+".join(k.value for k in kinds)
    view_participants = [
        mb.cohort(
            {c: wavelet_sets[c].participants for c in conditions},
            paired=cohort == "paired",
            n_subjects=args.n_subjects,
        )
        for conditions, cohort in views
    ]
    projected, frames = {}, {}
    for condition in needed:
        loaded = sorted({p for vp in view_participants for p in vp.get(condition, [])})
        _logger.info(
            f"[{music_type.value} {condition}] projecting {len(loaded)} recording(s) "
            f"through {names}"
        )
        projected[condition] = mb.project_components(
            wavelet_sets[condition],
            loaded,
            filters,
            channels,
            n_times=args.n_times,
            log_power=args.log_power,
            freq_chunk=args.freq_chunk,
        )
        frames[condition] = mb.event_frames(
            load_music_events(
                ConditionVariants(condition),
                music_type,
                sfreq=sfreq,
                kinds=kinds,
                experiment=experiment,
                root=args.processed_dir,
            ),
            drop_uncertain=not args.keep_uncertain,
            min_gap_s=args.min_gap_s,
            sfreq=sfreq,
        )

    # ---- 4. per read-out and view: the maps, as stage 10 cuts them ------------
    for sub in readout_args(args, music_type):
        pre_s, post_s, baseline = _epoch(sub, music_type)
        token = _epoch_token(pre_s, post_s, baseline)
        pre, post = mb.epoch_samples(pre_s, post_s, sfreq)
        epoch_times = at.epoch_time_base(pre, post, sfreq)
        baseline_mask = (
            None if baseline is None else baseline_window(epoch_times, baseline)
        )
        for (conditions, cohort), participants in zip(views, view_participants):
            view = view_token(conditions, cohort)
            sources = {
                c: projected[c].subset(participants[c]).sources for c in conditions
            }
            # Stage 10 cuts a view's conditions to their shorter timeline.
            n_common = min(src.shape[-1] for src in sources.values())
            maps, n_trials = {}, {}
            for c in conditions:
                onsets = mb.usable_onsets(frames[c], n_common, pre, post)
                n_trials[c] = int(onsets.size)
                maps[c] = mb.onset_tf_maps(
                    sources[c][..., :n_common],
                    onsets,
                    pre,
                    post,
                    baseline_mask,
                    sub.reference,
                )
            path = mp.baseline_path(
                results_dir,
                music_type.value,
                view,
                events_token,
                token,
                args.n_pca,
                n_times=args.n_times,
                log_power=args.log_power,
            )
            mp.save_baseline(
                path,
                maps,
                participants,
                freqs=freqs,
                epoch_times=epoch_times,
                filters=filters,
                explained=explained,
                names=names,
                n_trials=n_trials,
                channel_names=channels,
            )
            _logger.info(f"[{music_type.value}] view {view}: saved {path}")
            if not args.skip_plots:
                _draw(
                    args,
                    music_type,
                    conditions,
                    participants,
                    maps,
                    n_trials,
                    names,
                    freqs,
                    epoch_times,
                    baseline,
                    f"music PCA on {music_type.value}, {events_token} "
                    f"({epoch_tag(pre_s, post_s, baseline)}), {view}",
                    events_token,
                    token,
                )


def _draw(
    args: argparse.Namespace,
    music_type: MusicTypeVariants,
    conditions: list[str],
    participants: dict[str, list[str]],
    maps: dict[str, np.ndarray],
    n_trials: dict[str, int],
    names: list[str],
    freqs: np.ndarray,
    epoch_times: np.ndarray,
    baseline: tuple[float, float] | None,
    tag: str,
    events_token: str,
    token: str,
) -> None:
    label = (
        conditions[0]
        if len(conditions) == 1
        else ConditionVariants.JOINED_SEPARATE.value
    )
    plots_dir = (
        ProjectPaths.analysis_plots_dir(
            mp.STAGE,
            f"{label}_{music_type.value}",
            spectrum=SpectrumTypeVariants.BROADBAND.value,
            analysis_type=mp.ANALYSIS_TYPE + ("_log" if args.log_power else ""),
            n_pca=args.n_pca,
            root=args.save_dir,
        )
        / events_token
        / token
    )
    plots_dir.mkdir(parents=True, exist_ok=True)
    stacked, rows_participants, rows_conditions = mb.stack_conditions(
        maps, participants, conditions
    )
    trials_note = ", ".join(f"{c} {n} events" for c, n in n_trials.items())
    plot_condition_mean_tf_maps(
        stacked,
        rows_participants,
        rows_conditions,
        conditions,
        freqs,
        epoch_times,
        list(range(len(names))),
        label=f"{tag}\n{trials_note}",
        epoch_marks=epoch_marks(baseline),
        alignment_note="PC 1: ASSR electrodes",
        component_prefix="PC",
        component_names=names,
        equalize=False,
        unit=map_unit(baseline),
        save_path=plots_dir / "condition_mean_tf_maps_onset.png",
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
