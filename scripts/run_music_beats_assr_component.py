"""
Stage 10 — an ASSR CorrCA component read on the music, locked to the music's beats.

Takes the spatial filter of one component (``--components``, default CC 1) of a
stage-06b CorrCA store fitted on the ASSR (chosen by ``--runs``, ``--n_pca``,
``--band``, ``--log_power``) and applies it, unchanged, to every music recording:

1. Each recording's wavelet power is z-scored along time per (channel, frequency), as
   the fit's input was, and projected through the filter at every frequency.
2. Around each annotated music event (``--event_kinds``; default the kicks of
   PSYTRANCE, the beats of CLASSIC) a ``[-pre_s, post_s)`` trial is cut, normalised by
   its pre-event window (``--baseline``, default all of ``t < 0``), and the median over
   trials kept: the stage-06b/09 onset-locked TF map, music events as onsets.
3. Figures: the condition-mean event-locked TF maps (with the Psilocybin − Placebo
   difference when both conditions run) and every participant's; the component's ISC
   on the music, over the whole map per condition (paired Wilcoxon) and per frequency;
   the ASSR filter and pattern beside the component's forward pattern on the music
   data, ``A = R w / (wᵀ R w)`` (``--pattern_freqs`` picks the bins of ``R``).

Runs (the stage-06b fits; their filters are shared by every recording):
``tracks`` (time-axis join), ``separate`` (subject-axis join), ``placebo_fit``
(fitted on the paired Placebo recordings) and ``placebo_fit_all`` (every valid Placebo
recording).

Cohort: ``--cohort paired`` (default) reads only the participants with both
conditions, so the difference map is a paired one; ``all`` reads every recording of
each condition. ``--conditions Placebo`` runs Placebo alone.

The music events and the wavelet store share the cropped clock
(:mod:`src.preprocessing.music_labels`), so an event at ``time_s`` is frame
``round(time_s * 250)`` of the store. A strictly periodic event (the 146 BPM kick,
~411 ms apart) puts the previous event's response into the pre-event baseline: the maps
then show the modulation within one beat cycle, not a response over silence. Method
and caveats: ``docs/analyses/10-music-beats-assr-component/README.md``.

Outputs::

    results/psilo_music/music_beats_assr_component__<variant>__<spectrum>__pca<N>__
        <MusicType>__<events>[__<baseline>]
        __values.csv                     # window mean of every onset map per frequency
        __isc.csv, __isc_participants.csv, __isc_tests.csv   # ISC over the whole map
        __isc_frequency.csv, __isc_frequency_participants.csv
        __maps.npz                       # onset maps, filters, ASSR / music patterns
    plots/10-music-beats-assr-component/<Placebo|JoinedSeparate>_<MusicType>/
        <spectrum>/<variant>/pca_<N>/<events>/[<baseline>/]
            condition_mean_tf_maps_onset.png, participants/onset_*.png,
            condition_isc.png, frequency_isc.png, topomaps_CC<k>.png

Examples::

    python scripts/run_music_beats_assr_component.py --runs tracks --n_pca 5

    python scripts/run_music_beats_assr_component.py --runs placebo_fit_all \\
        --music_type PSYTRANCE --event_kinds bass --conditions Placebo

    python scripts/run_music_beats_assr_component.py --n_subjects 4 --n_times 6000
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
from scripts.run_assr_snr_grid import _stimulus_interval  # noqa: E402
from scripts.run_corrca_snr_grid import (  # noqa: E402
    _STORE_CONDITIONS,
    _baseline_interval,
    baseline_label,
    baseline_window,
)
from src.analysis import assr_trials as at  # noqa: E402
from src.analysis import music_beats_assr_component as mb  # noqa: E402
from src.analysis.corrca import condition_isc, paired_condition_test  # noqa: E402
from src.analysis.iva_quality import ASSR_FREQ  # noqa: E402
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
MUSIC_TYPES = (MusicTypeVariants.CLASSICAL, MusicTypeVariants.PSYTRANCE)
_TF_FREQ_MARKS = [ASSR_FREQ]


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
    epoch.add_argument("--pre_s", type=float, default=0.2)
    epoch.add_argument("--post_s", type=float, default=0.4)
    epoch.add_argument(
        "--baseline",
        type=_baseline_interval,
        default=None,
        help="Pre-event window 'lo:hi' s (write --baseline=-0.2:-0.05); default "
        "the whole pre-event span.",
    )
    epoch.add_argument(
        "--stimulus_interval",
        type=_stimulus_interval,
        default=None,
        help="Post-event window 'lo:hi' s averaged into __values.csv; default "
        "0:post_s.",
    )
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


def run_music(
    args: argparse.Namespace,
    variant: IvaVariants,
    store: dict,
    music_type: MusicTypeVariants,
) -> None:
    """One store on one music type: project, cut, average, test, draw."""
    experiment = ExperimentNames.PSILO_MUSIC
    conditions = at.resolve_conditions(args.conditions)
    kinds = _event_kinds(args, music_type)
    events_token = "+".join(k.value for k in kinds)
    token = baseline_label(args.baseline)
    components = list(args.components)
    comp_index = list(range(len(components)))
    comp_names = [f"{COMPONENT_PREFIX} {k}" for k in components]

    wavelet_sets = {
        c: find_wavelet_set(
            wavelet_label_dir(
                args.wavelet_data_dir, experiment, f"{c}_{music_type.value}"
            )
        )
        for c in conditions
    }
    freqs = wavelet_sets[conditions[0]].freqs
    sfreq = wavelet_sets[conditions[0]].sfreq
    for c in conditions[1:]:
        if (
            not np.allclose(wavelet_sets[c].freqs, freqs)
            or wavelet_sets[c].sfreq != sfreq
        ):
            raise ValueError(f"{music_type.value}: the conditions' caches differ.")
    participants = mb.cohort(
        {c: wavelet_sets[c].participants for c in conditions},
        paired=args.cohort == "paired",
        n_subjects=args.n_subjects,
    )
    pre, post = mb.epoch_samples(args.pre_s, args.post_s, sfreq)
    epoch_times = at.epoch_time_base(pre, post, sfreq)
    baseline_mask = baseline_window(epoch_times, args.baseline)
    window = args.stimulus_interval or (0.0, args.post_s)
    tag = (
        f"{variant.value} pca{args.n_pca} on {music_type.value}, {events_token}"
        f" (−{args.pre_s:g}…{args.post_s:g} s)"
    )

    # ---- 1-2. projection and the event-locked maps, per condition ------------
    sources, maps, n_trials, covariances, n_samples = {}, {}, {}, {}, {}
    value_frames = []
    for condition in conditions:
        _logger.info(
            f"[{music_type.value} {condition}] projecting "
            f"{len(participants[condition])} recording(s) through {comp_names}"
        )
        projection = mb.project_components(
            wavelet_sets[condition],
            participants[condition],
            store["filters"],
            store["channels"],
            n_times=args.n_times,
            log_power=args.log_power,
            freq_chunk=args.freq_chunk,
        )
        n_frames = projection.sources.shape[-1]
        events = load_music_events(
            ConditionVariants(condition),
            music_type,
            sfreq=sfreq,
            n_frames=n_frames,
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
        onsets = mb.usable_onsets(frames, n_frames, pre, post)
        _logger.info(
            f"[{music_type.value} {condition}] {onsets.size} of {len(events)} "
            f"{events_token} event(s) cut into trials"
        )
        sources[condition] = projection.sources
        covariances[condition] = projection.covariances
        n_samples[condition] = projection.n_samples
        n_trials[condition] = onsets.size
        maps[condition] = mb.onset_tf_maps(
            projection.sources, onsets, pre, post, baseline_mask
        )
        value_frames.append(
            mb.window_values(
                maps[condition],
                participants[condition],
                condition,
                freqs,
                epoch_times,
                window,
            )
        )

    # ---- 3. synchrony and patterns -------------------------------------------
    isc_group, isc_subjects = condition_isc(sources, participants)
    isc_tests = None
    if len(conditions) == 2 and args.cohort == "paired":
        isc_tests = paired_condition_test(isc_subjects, conditions)
    freq_group, freq_subjects = mb.frequency_isc(sources, participants, freqs)
    for frame in (isc_group, isc_subjects, freq_group, freq_subjects):
        frame["component"] = frame["component"].map(dict(enumerate(components, 1)))
    if isc_tests is not None:
        isc_tests["component"] = isc_tests["component"].map(
            dict(enumerate(components, 1))
        )
    del sources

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
    results_dir = (
        Path(args.results_dir)
        if args.results_dir
        else ProjectPaths.PROJECT_ROOT / "results" / experiment.value
    )
    results_dir.mkdir(parents=True, exist_ok=True)
    prefix = (
        f"music_beats_assr_component__{variant.value}__{_spectrum(args.band)}"
        f"__pca{args.n_pca}__{music_type.value}__{events_token}"
        + (f"__{token}" if token else "")
    )
    tables = {
        "values": pd.concat(value_frames, ignore_index=True),
        "isc": isc_group,
        "isc_participants": isc_subjects,
        "isc_frequency": freq_group,
        "isc_frequency_participants": freq_subjects,
    }
    if isc_tests is not None:
        tables["isc_tests"] = isc_tests
    for name, frame in tables.items():
        frame.insert(0, "variant", variant.value)
        frame.insert(1, "music_type", music_type.value)
        frame.to_csv(results_dir / f"{prefix}__{name}.csv", index=False)
    save_npz_atomic(
        results_dir / f"{prefix}__maps.npz",
        components=np.asarray(components),
        conditions=np.asarray(conditions),
        freqs=freqs,
        epoch_times=epoch_times,
        filters=store["filters"],
        assr_patterns=store["patterns"],
        channel_names=np.asarray(store["channels"]),
        **{f"maps__{c}": maps[c] for c in conditions},
        **{f"participants__{c}": np.asarray(participants[c]) for c in conditions},
        **{f"n_trials__{c}": np.asarray(n_trials[c]) for c in conditions},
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
            analysis_type=variant.value,
            n_pca=args.n_pca,
            root=args.save_dir,
        )
        / events_token
    )
    if token:
        plots_dir = plots_dir / token
    plots_dir.mkdir(parents=True, exist_ok=True)
    _draw(
        args,
        store,
        conditions,
        participants,
        maps,
        n_trials,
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
) -> None:
    trials_note = ", ".join(f"{c} {n} events" for c, n in n_trials.items())
    shared = {
        "label": f"{tag}\n{trials_note}",
        "alignment_note": "ASSR fit's anchor",
        "component_prefix": COMPONENT_PREFIX,
        "freq_marks": _TF_FREQ_MARKS,
        "component_names": comp_names,
    }
    stacked, rows_participants, rows_conditions = mb.stack_conditions(
        maps, participants, conditions
    )
    marks = [0.0]
    plot_condition_mean_tf_maps(
        stacked,
        rows_participants,
        rows_conditions,
        conditions,
        freqs,
        epoch_times,
        comp_index,
        epoch_marks=marks,
        equalize=False,
        save_path=plots_dir / "condition_mean_tf_maps_onset.png",
        **shared,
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
        freq_marks=_TF_FREQ_MARKS,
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
