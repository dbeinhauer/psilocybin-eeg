"""
Shared helpers and workflow functions for the unified analysis script.

Centralises data-loading, argument-parsing, display-setup and the actual
analysis workflows (ISC and mean/variance) so they can be driven by a single
entry-point script or from a Jupyter notebook.
"""

from __future__ import annotations

import argparse
import logging
import multiprocessing.connection
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Callable, Mapping, NamedTuple, Sequence

sys.path.insert(0, str(Path(__file__).parent.parent))

import matplotlib

matplotlib.use("Agg")

from src.definitions.fields import (
    REAL_CONDITIONS,
    SpectrumTypeVariants,
    MusicTypeVariants,
    ConditionVariants,
    ExclusionCategories,
    ExperimentNames,
    CoordinateSystems,
    SingleDataMetadata,
    FrequencyBandNames,
    AnalysisVariants,
    IvaVariants,
)
from src.definitions.constants import ProjectPaths
from src.definitions.frequency import (
    WAVELET_FREQ_MAX,
    WAVELET_FREQ_MIN,
    WAVELET_N_FREQS,
)
import numpy as np
import pandas as pd
from scipy.stats import circmean

from src.analysis.corrca import (
    ANCHOR_STRENGTH_FLOOR,
    CorrcaDecomposition,
    CorrcaResult,
    INFLUENCE_Z_THRESHOLD,
    MIN_RELATIVE_INFLUENCE,
    JackknifeStatistics,
    anchor_component_signs,
    annotate_influence,
    channel_corrca_influence,
    channel_jackknife_statistics,
    leave_subsets_out,
    map_influence,
    subset_refit_filters,
    condition_isc,
    draw_circular_shifts,
    paired_condition_test,
    phase_coherence,
    shift_null_fits,
    shift_null_signs,
    shift_null_table,
)
from src.analysis.data_representations import (
    subset as data_subset,
    AnalysisData,
    DataRepresentation,
    to_wavelet_phase,
    to_wavelet_power,
)
from src.analysis.isc import (
    compute_loo_isc,
    compute_sliding_window_isc,
    compute_sliding_window_isc_spearman,
    FREQUENCY_BANDS,
)
from src.analysis.mean_variance import (
    compute_intersubject_stats,
    compute_windowed_stats,
)
from src.visualization.isc_plots import (
    plot_loo_isc_distribution,
    plot_sliding_window_isc,
    print_significant_intervals,
    plot_band_isc_distributions,
    plot_band_mean_isc_bar,
    plot_band_sliding_window_isc,
    print_band_significant_intervals,
    plot_band_overlap,
    print_data_overview,
    plot_multiscale_sliding_window_isc,
    plot_band_multiscale_sliding_window_isc,
)
from src.visualization.corrca_plots import (
    plot_condition_isc,
    plot_participant_heldout_isc,
    plot_participant_influence,
    plot_shared_topomaps,
    plot_shift_null,
    plot_shift_null_coherence,
)
from src.visualization.mean_variance_plots import (
    plot_timeseries,
    plot_variance_distribution,
    plot_windowed_analysis,
)
from src.visualization.wavelet_plots import (
    plot_band_power_timecourse,
    plot_cross_frequency_coupling,
    plot_intersubject_variance,
    plot_spectral_profile,
    plot_tf_isc,
    plot_tf_map,
    plot_wavelet_loo_isc_bar,
    plot_wavelet_loo_isc_distributions,
    plot_wavelet_topomap_isc,
)

from src.io.saving import save_npz_atomic
from src.io.wavelet_store import (
    REPRESENTATIONS,
    WaveletSet,
    find_wavelet_set,
    load_wavelet_subjects,
    safe_label,
    wavelet_root,
    write_wavelet_subject,
)
from src.preprocessing.stimulus_alignment import (
    ResampledPlan,
    apply_keep_segments_to_array,
)

if TYPE_CHECKING:
    from src.analysis.summary import EEGSummarizedAnalyzer

_logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────────────────
# Constants
# ──────────────────────────────────────────────────────────────────────

#: Default broadband ISC significance thresholds for each frequency band.
BAND_ISC_THRESHOLDS: dict[str, float] = {
    FrequencyBandNames.DELTA.value: 0.1,
    FrequencyBandNames.THETA.value: 0.07,
    FrequencyBandNames.ALPHA.value: 0.035,
    FrequencyBandNames.BETA.value: 0.02,
    FrequencyBandNames.GAMMA.value: 0.01,
}


# ──────────────────────────────────────────────────────────────────────
# Path resolution
# ──────────────────────────────────────────────────────────────────────


def resolve_wavelet_dir(
    base: str | Path | None,
    experiment_name: ExperimentNames,
) -> Path:
    """Resolve the wavelet store root for a given experiment.

    The ``<experiment>/wavelets`` suffix is *always* part of the returned
    path, so the wavelets of one experiment can never be written into another
    experiment's directory — even when an explicit base directory is supplied.
    Each ``<Condition>_<MusicType>`` label has its own subdirectory below it, holding
    one file per participant (:mod:`src.io.wavelet_store`).

    :param base: Optional base *data* directory. When ``None``, defaults to
        :attr:`ProjectPaths.PROCESSED_DATA_DIR`. It must point at a data root,
        not at an experiment-specific or ``wavelets`` directory; the
        ``<experiment>/wavelets`` suffix is appended automatically.
    :param experiment_name: Experiment whose wavelets are being stored/loaded.
    :returns: ``<base>/<experiment>/wavelets``.
    :raises ValueError: If ``base`` already contains an experiment-name
        segment (e.g. a stale ``.../psilo_music/wavelets`` path), which would
        nest or mis-route the cache across experiments.
    """
    root = Path(base) if base is not None else ProjectPaths.PROCESSED_DATA_DIR
    experiment_values = {e.value for e in ExperimentNames}
    offending = experiment_values.intersection(root.parts)
    if offending:
        raise ValueError(
            "--wavelet_data_dir must be a base data directory, not an "
            f"experiment-specific path (found experiment segment(s) "
            f"{sorted(offending)} in '{root}'). The '<experiment>/wavelets' "
            "suffix is added automatically — pass e.g. 'data/processed'."
        )
    return wavelet_root(root, experiment_name)


# ──────────────────────────────────────────────────────────────────────
# Argument parsing
# ──────────────────────────────────────────────────────────────────────


def add_wavelet_grid_args(parser: argparse.ArgumentParser) -> None:
    """Add the three wavelet-grid CLI arguments shared across wavelet scripts."""
    parser.add_argument(
        "--wavelet_freq_min",
        type=float,
        default=WAVELET_FREQ_MIN,
        help="Minimum Morlet frequency (Hz). Defaults to the project-wide "
        "wavelet grid minimum (src.definitions.frequency.WAVELET_FREQ_MIN).",
    )
    parser.add_argument(
        "--wavelet_freq_max",
        type=float,
        default=WAVELET_FREQ_MAX,
        help="Maximum Morlet frequency (Hz). Defaults to the project-wide "
        "wavelet grid maximum (src.definitions.frequency.WAVELET_FREQ_MAX).",
    )
    parser.add_argument(
        "--wavelet_n_freqs",
        type=int,
        default=WAVELET_N_FREQS,
        help="Number of Morlet frequency steps. Defaults to the project-wide "
        "wavelet grid size (src.definitions.frequency.WAVELET_N_FREQS), giving "
        "≈ 1 Hz resolution over the default range.",
    )


def add_iva_store_args(parser: argparse.ArgumentParser) -> None:
    """Add the CLI arguments controlling the IVA component store.

    Storing is opt-in rather than automatic because the dominant product is the
    ``(recordings, components, frequencies, times)`` time-frequency map: at the full
    time axis that is gigabytes per run, which is not something a plotting run
    should write to a shared filesystem without being asked.

    :param parser: Parser to extend.
    """
    parser.add_argument(
        "--store_components",
        action="store_true",
        default=False,
        help=(
            "Store the recovered IVA components (time-frequency maps, channel "
            "topographies and the marginals the variant produces) under "
            "data/processed/<experiment>/iva_results/<Condition>/, together with "
            "the participant label and condition of every row. Off by default: "
            "the maps are large. See src/io/iva_store.py."
        ),
    )
    parser.add_argument(
        "--store_dir",
        type=str,
        default=None,
        help=(
            "Processed-data root the component store is resolved against. The "
            "'<experiment>/iva_results/<Condition>' suffix is appended "
            "automatically, so pass a data root (e.g. data/processed), NOT an "
            "experiment-specific path. Defaults to the project's data/processed."
        ),
    )
    parser.add_argument(
        "--store_dtype",
        type=str,
        default="float32",
        choices=["float32", "float64"],
        help=(
            "Floating precision the stored component arrays are cast to. "
            "'float32' (default) halves the store and is well past what any "
            "downstream read-out of these maps resolves; 'float64' keeps the "
            "computed values bit-exact."
        ),
    )


# ──────────────────────────────────────────────────────────────────────
# CorrCA condition comparison (stage 06b)
# ──────────────────────────────────────────────────────────────────────

#: Sign note printed on every stage-06b figure when the anchor was applied.
CORRCA_ALIGNMENT_NOTE = (
    "mean(shared topography over ASSR electrodes) > 0, one sign per component"
)
#: The same when the montage carries no anchor electrode.
CORRCA_ALIGNMENT_NOTE_NONE = "fit orientation (no ASSR anchor electrode present)"

#: Stage directory of every stage-06b figure, the fits' and the SNR grid's alike.
CORRCA_STAGE_DIR = "06b-corrca-condition-comparison"
#: The fits on one real condition alone: one store per condition, and one plot
#: subdirectory per condition below the variant's directory.
_INDIVIDUAL_FITS = (
    IvaVariants.CORRCA_CHANNEL_INDIVIDUAL_CONDITIONS,
    IvaVariants.CORRCA_CHANNEL_INDIVIDUAL_CONDITIONS_ROI,
    IvaVariants.CORRCA_CHANNEL_INDIVIDUAL_CONDITIONS_NON_ROI,
)
_INDIVIDUAL_LOG_FITS = (
    IvaVariants.CORRCA_CHANNEL_INDIVIDUAL_CONDITIONS_LOG,
    IvaVariants.CORRCA_CHANNEL_INDIVIDUAL_CONDITIONS_LOG_ROI,
    IvaVariants.CORRCA_CHANNEL_INDIVIDUAL_CONDITIONS_LOG_NON_ROI,
)
CORRCA_INDIVIDUAL_VARIANTS = (*_INDIVIDUAL_FITS, *_INDIVIDUAL_LOG_FITS)
#: Every stage-06b run fits three times, in this order: the full montage, then the
#: ASSR electrodes alone, then every other electrode — each cut BEFORE the z-scoring.
#: Keyed by the full fit; the ``*_log`` keys are the same runs on ``log10`` power.
CORRCA_FITS = {
    IvaVariants.CORRCA_CHANNEL_JOINED_SEPARATE: (
        IvaVariants.CORRCA_CHANNEL_JOINED_SEPARATE,
        IvaVariants.CORRCA_CHANNEL_JOINED_SEPARATE_ROI,
        IvaVariants.CORRCA_CHANNEL_JOINED_SEPARATE_NON_ROI,
    ),
    IvaVariants.CORRCA_CHANNEL_JOINED_TRACKS: (
        IvaVariants.CORRCA_CHANNEL_JOINED_TRACKS,
        IvaVariants.CORRCA_CHANNEL_JOINED_TRACKS_ROI,
        IvaVariants.CORRCA_CHANNEL_JOINED_TRACKS_NON_ROI,
    ),
    IvaVariants.CORRCA_CHANNEL_INDIVIDUAL_CONDITIONS: _INDIVIDUAL_FITS,
    IvaVariants.CORRCA_CHANNEL_JOINED_SEPARATE_LOG: (
        IvaVariants.CORRCA_CHANNEL_JOINED_SEPARATE_LOG,
        IvaVariants.CORRCA_CHANNEL_JOINED_SEPARATE_LOG_ROI,
        IvaVariants.CORRCA_CHANNEL_JOINED_SEPARATE_LOG_NON_ROI,
    ),
    IvaVariants.CORRCA_CHANNEL_JOINED_TRACKS_LOG: (
        IvaVariants.CORRCA_CHANNEL_JOINED_TRACKS_LOG,
        IvaVariants.CORRCA_CHANNEL_JOINED_TRACKS_LOG_ROI,
        IvaVariants.CORRCA_CHANNEL_JOINED_TRACKS_LOG_NON_ROI,
    ),
    IvaVariants.CORRCA_CHANNEL_INDIVIDUAL_CONDITIONS_LOG: _INDIVIDUAL_LOG_FITS,
    IvaVariants.CORRCA_CHANNEL_PLACEBO_FIT: (
        IvaVariants.CORRCA_CHANNEL_PLACEBO_FIT,
        IvaVariants.CORRCA_CHANNEL_PLACEBO_FIT_ROI,
        IvaVariants.CORRCA_CHANNEL_PLACEBO_FIT_NON_ROI,
    ),
    IvaVariants.CORRCA_CHANNEL_PLACEBO_FIT_LOG: (
        IvaVariants.CORRCA_CHANNEL_PLACEBO_FIT_LOG,
        IvaVariants.CORRCA_CHANNEL_PLACEBO_FIT_LOG_ROI,
        IvaVariants.CORRCA_CHANNEL_PLACEBO_FIT_LOG_NON_ROI,
    ),
    IvaVariants.CORRCA_CHANNEL_PLACEBO_FIT_ALL: (
        IvaVariants.CORRCA_CHANNEL_PLACEBO_FIT_ALL,
        IvaVariants.CORRCA_CHANNEL_PLACEBO_FIT_ALL_ROI,
        IvaVariants.CORRCA_CHANNEL_PLACEBO_FIT_ALL_NON_ROI,
    ),
    IvaVariants.CORRCA_CHANNEL_PLACEBO_FIT_ALL_LOG: (
        IvaVariants.CORRCA_CHANNEL_PLACEBO_FIT_ALL_LOG,
        IvaVariants.CORRCA_CHANNEL_PLACEBO_FIT_ALL_LOG_ROI,
        IvaVariants.CORRCA_CHANNEL_PLACEBO_FIT_ALL_LOG_NON_ROI,
    ),
    IvaVariants.CORRCA_CHANNEL_PSILOCYBIN_FIT: (
        IvaVariants.CORRCA_CHANNEL_PSILOCYBIN_FIT,
        IvaVariants.CORRCA_CHANNEL_PSILOCYBIN_FIT_ROI,
        IvaVariants.CORRCA_CHANNEL_PSILOCYBIN_FIT_NON_ROI,
    ),
    IvaVariants.CORRCA_CHANNEL_PSILOCYBIN_FIT_LOG: (
        IvaVariants.CORRCA_CHANNEL_PSILOCYBIN_FIT_LOG,
        IvaVariants.CORRCA_CHANNEL_PSILOCYBIN_FIT_LOG_ROI,
        IvaVariants.CORRCA_CHANNEL_PSILOCYBIN_FIT_LOG_NON_ROI,
    ),
}
#: The log-power counterpart of each raw-power run, keyed by the full fit.
CORRCA_LOG_OF = {
    IvaVariants.CORRCA_CHANNEL_JOINED_SEPARATE: (
        IvaVariants.CORRCA_CHANNEL_JOINED_SEPARATE_LOG
    ),
    IvaVariants.CORRCA_CHANNEL_JOINED_TRACKS: IvaVariants.CORRCA_CHANNEL_JOINED_TRACKS_LOG,
    IvaVariants.CORRCA_CHANNEL_INDIVIDUAL_CONDITIONS: (
        IvaVariants.CORRCA_CHANNEL_INDIVIDUAL_CONDITIONS_LOG
    ),
    IvaVariants.CORRCA_CHANNEL_PLACEBO_FIT: IvaVariants.CORRCA_CHANNEL_PLACEBO_FIT_LOG,
    IvaVariants.CORRCA_CHANNEL_PLACEBO_FIT_ALL: (
        IvaVariants.CORRCA_CHANNEL_PLACEBO_FIT_ALL_LOG
    ),
    IvaVariants.CORRCA_CHANNEL_PSILOCYBIN_FIT: (
        IvaVariants.CORRCA_CHANNEL_PSILOCYBIN_FIT_LOG
    ),
}
#: The subject-axis join's runs by the condition their filters are fitted on: ``None``
#: fits on every recording, a condition on its recordings alone, every recording of
#: both conditions read through the filters either way.
CORRCA_SEPARATE_FIT_RUNS = {
    None: IvaVariants.CORRCA_CHANNEL_JOINED_SEPARATE,
    ConditionVariants.PLACEBO: IvaVariants.CORRCA_CHANNEL_PLACEBO_FIT,
    ConditionVariants.PSILOCYBIN: IvaVariants.CORRCA_CHANNEL_PSILOCYBIN_FIT,
}
#: The same runs fitted on every valid recording of the condition (``--fit_cohort
#: all``), its participants without a recording of the other condition included.
CORRCA_ALL_VALID_FIT_RUNS = {
    ConditionVariants.PLACEBO: IvaVariants.CORRCA_CHANNEL_PLACEBO_FIT_ALL,
}
#: Every variant fitted on ``log10`` power, whose readers must take the log too.
CORRCA_LOG_VARIANTS = frozenset(
    variant for full in CORRCA_LOG_OF.values() for variant in CORRCA_FITS[full]
)
#: Each fit's twin on the other power scale (raw <-> log), on the same electrode cut:
#: the fit whose filters the ``swapped_filter`` reading applies to this fit's input.
CORRCA_SWAPPED_OF = {
    a: b
    for raw, log in CORRCA_LOG_OF.items()
    for pair in zip(CORRCA_FITS[raw], CORRCA_FITS[log])
    for a, b in (pair, pair[::-1])
}
#: Label of the swapped-filter reading: figure prefix and SNR-grid signal variant.
CORRCA_SWAPPED_READING = "swapped_filter"


class CorrcaFit(NamedTuple):
    """One fit of a stage-06b run, as :func:`run_corrca_fits` hands it over."""

    variant: IvaVariants
    #: ``(S, C, F, T)`` the fit's input, prepared (log, standardised) and cut.
    data: np.ndarray
    #: ``Info`` of the kept channels.
    info: object
    #: ``"full"``, ``"roi"`` or ``"non_roi"``: which electrodes the fit sees.
    channels: str
    log_power: bool


def corrca_run_plan(
    full: IvaVariants, args: argparse.Namespace
) -> list[tuple[IvaVariants, str, bool]]:
    """``(variant, channels, log_power)`` of every fit of a run, in run order.

    Full montage, then the same on log power, then the ROI and non-ROI cuts, then
    their log-power twins. Only the full montage on raw power runs by default;
    ``--log_power``, ``--roi_fit`` and ``--non_roi_fit`` add the others (a log-power
    cut needs both its flags).

    :param full: The raw-power full fit, a key of :data:`CORRCA_LOG_OF`.
    """
    raw, log = CORRCA_FITS[full], CORRCA_FITS[CORRCA_LOG_OF[full]]
    plan = [
        (raw[0], "full", False),
        (log[0], "full", True),
        (raw[1], "roi", False),
        (raw[2], "non_roi", False),
        (log[1], "roi", True),
        (log[2], "non_roi", True),
    ]
    wanted = {"full": True, "roi": args.roi_fit, "non_roi": args.non_roi_fit}
    return [
        (variant, channels, log_power)
        for variant, channels, log_power in plan
        if wanted[channels] and (args.log_power or not log_power)
    ]


def add_corrca_fit_selection_args(parser: argparse.ArgumentParser) -> None:
    """The opt-in fits beside the full montage on raw power, the one run by default.

    Shared by the fit scripts (which fit them) and the readers (which read their
    stores), so one set of flags serves both steps of a job.
    """
    parser.add_argument(
        "--log_power",
        action="store_true",
        help=(
            "Add the log-power fits ('*_log' variants: log10 of the wavelet power "
            "taken BEFORE any z-scoring), for every electrode cut selected."
        ),
    )
    parser.add_argument(
        "--roi_fit",
        action="store_true",
        help=(
            "Add the fit on the binary ASSR ROI alone (the channel axis cut to the "
            "electrodes of config/assr_electrodes/ BEFORE the z-scoring), the '_roi' "
            "variant."
        ),
    )
    parser.add_argument(
        "--non_roi_fit",
        action="store_true",
        help=(
            "Add the fit on every electrode BUT the ASSR ones (cut BEFORE the "
            "z-scoring), the '_non_roi' variant."
        ),
    )


#: Most components any stage-06b figure draws, whatever ``--n_pca``: every table
#: still covers every component.
MAX_DRAWN_COMPONENTS = 5


def drawn_components(
    n_components: int,
    requested: Sequence[int] | None = None,
    *,
    logger: logging.Logger | None = None,
) -> list[int]:
    """0-based components a figure draws: *requested* (1-based) or every one, at most
    :data:`MAX_DRAWN_COMPONENTS`.

    :raises ValueError: If a requested component is outside ``1..n_components``.
    """
    if requested is None:
        indices = list(range(n_components))
    else:
        indices = [int(k) - 1 for k in requested]
        outside = [k + 1 for k in indices if not 0 <= k < n_components]
        if outside:
            raise ValueError(f"--components {outside} are outside 1..{n_components}.")
    if len(indices) > MAX_DRAWN_COMPONENTS and logger is not None and requested:
        logger.warning(
            f"{len(indices)} components requested; figures draw the first "
            f"{MAX_DRAWN_COMPONENTS}."
        )
    return indices[:MAX_DRAWN_COMPONENTS]


#: Plot label of those fits, the counterpart of a join's ``JoinedTracks``.
CORRCA_INDIVIDUAL_LABEL = "IndividualConditions"
#: Plot label of the subject-axis join fitted on one condition alone, by that
#: condition. Its store stays under ``JoinedSeparate``, the join whose rows it holds;
#: only its figures move.
CORRCA_FIT_CONDITION_LABELS = {
    ConditionVariants.PLACEBO: "JoinedPlaceboFitted",
    ConditionVariants.PSILOCYBIN: "JoinedPsilocybinFitted",
}
#: Every variant of those runs (each fit and its log twin) -> its plot label.
CORRCA_CONDITION_FIT_LABEL_OF = {
    variant: CORRCA_FIT_CONDITION_LABELS[condition]
    for runs in (CORRCA_SEPARATE_FIT_RUNS, CORRCA_ALL_VALID_FIT_RUNS)
    for condition, full in runs.items()
    if condition is not None
    for variant in (*CORRCA_FITS[full], *CORRCA_FITS[CORRCA_LOG_OF[full]])
}


def corrca_plots_dir(
    variant: IvaVariants,
    condition: ConditionVariants,
    music_type: MusicTypeVariants,
    *,
    band: str | None,
    n_pca: int,
    root: Path | None,
) -> Path:
    """Where a stage-06b fit draws, and the SNR grid read off its store draws too.

    A join draws under its own label, ``<Join>_<music>/<spectrum>/<variant>/pca_<n>/``;
    an individual-condition fit under :data:`CORRCA_INDIVIDUAL_LABEL`, with its
    condition one level below the variant,
    ``.../corrca_channel_individual_conditions/<Condition>/pca_<n>/``; a join fitted on
    one condition under its :data:`CORRCA_FIT_CONDITION_LABELS` label, though its store
    is the join's.

    :param condition: The store's condition: the join, or the one real condition.
    :param band: Band token, ``None`` for broadband.
    :param root: Plot root; ``None`` uses the project's ``plots/``.
    :return: The directory, which is not created.
    """
    spectrum = (
        SpectrumTypeVariants.BROADBAND if band is None else SpectrumTypeVariants.BANDS
    )
    if variant in CORRCA_INDIVIDUAL_VARIANTS:
        label, analysis_type = (
            CORRCA_INDIVIDUAL_LABEL,
            f"{variant.value}/{condition.value}",
        )
    elif variant in CORRCA_CONDITION_FIT_LABEL_OF:
        label, analysis_type = CORRCA_CONDITION_FIT_LABEL_OF[variant], variant.value
    else:
        label, analysis_type = condition.value, variant.value
    return ProjectPaths.analysis_plots_dir(
        CORRCA_STAGE_DIR,
        f"{label}_{music_type.value}",
        spectrum=spectrum.value,
        analysis_type=analysis_type,
        n_pca=n_pca,
        root=root,
    )


def stored_corrca_fit(
    args: argparse.Namespace,
    condition: ConditionVariants,
    variant: IvaVariants,
    music_type: MusicTypeVariants,
    band: str | None,
    *,
    participants: Sequence[str],
    subject_conditions: Sequence[str],
    channel_names: Sequence[str],
    n_times: int,
    label: str,
    logger: logging.Logger,
) -> tuple[CorrcaDecomposition, str] | None:
    """A stored stage-06b fit, read back in place of refitting it.

    Only with ``--skip_stored --store_components``, and only when the store exists.
    The returned decomposition carries what the fit would: the oriented sources and
    per-recording patterns, and the shared filters, patterns and ISC, so every figure
    is drawn exactly as after a fresh fit.

    :param participants: Participant per row of the loaded data, in row order.
    :param subject_conditions: Condition per row of the loaded data.
    :param channel_names: Channels of the loaded data the fit would see.
    :param n_times: Time length of the loaded data the fit would see.
    :return: ``(decomposition, alignment_note)``, or ``None`` when the run must fit.
    :raises ValueError: If the store was fitted on other data than the loaded one —
        another cohort, channel set or time extent. The store name does not record
        them, so a mismatch means a trimmed run wrote it: refit (``FORCE_FIT=1``) or
        point the run at another ``--store_dir``.
    """
    from src.io.iva_store import iva_results_path, load_iva_components

    if not (args.skip_stored and args.store_components):
        return None
    store_dir = None if args.store_dir is None else Path(args.store_dir)
    path = iva_results_path(
        ExperimentNames(args.experiment),
        condition,
        variant,
        music_type,
        band,
        args.n_pca,
        processed_data_dir=store_dir,
    )
    if not path.exists():
        logger.info(f"[{label}] fitting {variant.value}: no store at {path}")
        return None
    stored = load_iva_components(path)
    mismatch = {
        name: (got, want)
        for name, got, want in (
            ("participants", list(stored.participants), list(participants)),
            (
                "conditions",
                list(stored.subject_conditions),
                list(subject_conditions),
            ),
            ("channels", list(stored.channel_names), list(channel_names)),
            ("time samples", stored.tf_maps.shape[-1], n_times),
        )
        if got != want
    }
    if mismatch:
        raise ValueError(
            f"[{label}] {path} was not fitted on the loaded data (store vs loaded: "
            f"{mismatch}). Refit it (FORCE_FIT=1, i.e. drop --skip_stored) or use "
            "another --store_dir."
        )
    extras = stored.extras
    model = CorrcaResult(
        filters=np.asarray(extras["corrca_filters"], dtype=float),
        patterns=np.asarray(extras["corrca_shared_patterns"], dtype=float),
        isc=np.asarray(extras["corrca_fit_isc"], dtype=float),
        n_retained=int(extras["corrca_n_retained"]),
        gamma=float(extras["corrca_gamma"]),
    )
    anchored = str(extras.get("polarity_anchor", np.asarray("none"))) != "none"
    logger.info(f"[{label}] --skip_stored: {variant.value} read from {path}, not refit")
    return (
        CorrcaDecomposition(
            model=model,
            sources=np.asarray(stored.tf_maps, dtype=float),
            patterns=np.asarray(stored.channel_patterns, dtype=float),
        ),
        CORRCA_ALIGNMENT_NOTE if anchored else CORRCA_ALIGNMENT_NOTE_NONE,
    )


def add_corrca_condition_args(parser: argparse.ArgumentParser) -> None:
    """Add the arguments both stage-06b scripts share.

    Mirrors the stage-06 IVA scripts' interface, minus the IVA optimiser settings and
    plus ``--gamma``, so a run moves between the two stages by changing the script.

    :param parser: Parser to extend.
    """
    parser.add_argument(
        "--experiment",
        choices=[e.value for e in ExperimentNames],
        default=ExperimentNames.PSILO_MUSIC.value,
        help="Which experiment dataset to analyse.",
    )
    parser.add_argument(
        "--music_type",
        nargs="+",
        choices=[mt.value for mt in MusicTypeVariants],
        default=None,
        help=(
            "One or more music types, each analysed in its own run. When omitted, "
            "defaults to CLASSIC + PSYTRANCE for psilo_music and ASSR for assr."
        ),
    )
    parser.add_argument(
        "--conditions",
        nargs="+",
        choices=[c.value for c in REAL_CONDITIONS],
        default=[c.value for c in REAL_CONDITIONS],
        help="Conditions to join, in block order and figure-row order.",
    )
    parser.add_argument(
        "--n_pca",
        type=int,
        default=5,
        help=(
            "Dimension of the pooled within-subject covariance subspace the shared "
            "filters are sought in, i.e. the number of components. Must be ≤ the "
            "number of channels."
        ),
    )
    parser.add_argument(
        "--gamma",
        type=float,
        default=0.0,
        help=(
            "Shrinkage of the pooled within-subject covariance toward a scaled "
            "identity, in [0, 1]. 0 relies on the --n_pca truncation alone."
        ),
    )
    parser.add_argument(
        "--components",
        type=int,
        nargs="+",
        default=None,
        help=(
            "1-based component numbers to draw ('CC <k>'). Defaults to all; figures "
            "draw at most the first 5."
        ),
    )
    parser.add_argument(
        "--n_pairs",
        type=int,
        default=None,
        help="Keep only the first N matched participants, by ID. Defaults to all.",
    )
    parser.add_argument(
        "--n_channels",
        type=int,
        default=None,
        help="Keep only the first N channels. Defaults to all of them.",
    )
    parser.add_argument(
        "--n_times",
        type=int,
        default=None,
        help="Keep only the first N time samples (of each condition). Defaults to all.",
    )
    add_wavelet_grid_args(parser)
    parser.add_argument(
        "--wavelet_data_dir",
        type=Path,
        default=None,
        help=(
            "Base data directory holding the per-condition wavelet caches. The "
            "'<experiment>/wavelets' suffix is appended automatically."
        ),
    )
    parser.add_argument(
        "--reuse_wavelets",
        action="store_true",
        help="Reuse the stored per-condition transforms when available.",
    )
    band_group = parser.add_mutually_exclusive_group()
    band_group.add_argument(
        "--band",
        choices=[b.value for b in FrequencyBandNames],
        default=None,
        help=(
            "Optional standard frequency band; the tensor is sliced to it BEFORE the "
            "fit, and plots get a '<band>_' prefix under 'bands/'."
        ),
    )
    band_group.add_argument(
        "--band_range",
        nargs=2,
        type=float,
        metavar=("LOW", "HIGH"),
        default=None,
        help="An explicit frequency window in Hz, sliced exactly as --band is.",
    )
    parser.add_argument(
        "--skip_onset_average",
        action="store_true",
        help="Skip the stimulus-averaged TF comparison (skipped anyway without onsets).",
    )
    parser.add_argument(
        "--min_onsets",
        type=int,
        default=5,
        help="Minimum stimulus epochs that must fit before averaging over them.",
    )
    parser.add_argument(
        "--no_difference_row",
        action="store_true",
        help="Omit the between-condition difference row from the condition-mean grids.",
    )
    parser.add_argument(
        "--save_dir",
        type=Path,
        default=None,
        help="Base directory for output plots. Defaults to the project plots/ root.",
    )
    add_iva_store_args(parser)
    parser.add_argument(
        "--skip_stored",
        action="store_true",
        help=(
            "With --store_components, read each fit whose store already exists "
            "instead of refitting it, and draw every figure from it as usual. A "
            "store fitted on other data (cohort, channels, time extent) is refused."
        ),
    )
    parser.add_argument(
        "--n_jobs",
        type=int,
        default=1,
        help="Number of parallel jobs for data loading.",
    )
    parser.add_argument(
        "--coordinate_system",
        default=CoordinateSystems.HYDROGEL_257_NO_FIDUCIALS.value,
        help="Montage the ASSR electrode mask is read for.",
    )
    parser.add_argument(
        "--lenient_mask",
        action="store_true",
        help="Accept the intersection when anchor electrodes are missing.",
    )
    add_corrca_fit_selection_args(parser)
    parser.add_argument(
        "--parallel_fits",
        type=float,
        default=1.0,
        help=(
            "How many full-montage fits may run at once, each in its own process; a "
            "ROI or non-ROI fit counts as its share of the channels. A running fit "
            "holds about three copies of its input, so this is a memory budget. 1 "
            "runs the fits one after another."
        ),
    )
    parser.add_argument(
        "--skip_influence",
        action="store_true",
        help=(
            "Skip the leave-one-participant-out influence check (one CorrCA refit per "
            "participant from one extra pass over the data): 'corrca_influence' and "
            "'corrca_heldout_isc'."
        ),
    )
    parser.add_argument(
        "--refit_subset_sizes",
        type=int,
        nargs="*",
        default=[1, 2, 3],
        help=(
            "With --store_components and two conditions, refit CorrCA without every "
            "subset of this many participants (each size given) and store the refits' "
            "filters beside the store, for the SNR grid's contrast robustness. Given "
            "with no size, nothing is refitted. Part of the influence check, so "
            "--skip_influence skips it too."
        ),
    )
    parser.add_argument(
        "--roi_masked",
        action="store_true",
        help=(
            "Add the masked TF maps of the full fit: 'roi_masked_' (every filter "
            "weight outside the ASSR electrodes zeroed) and 'non_roi_masked_' (the "
            "ASSR electrodes zeroed instead), on the z-scored signal."
        ),
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable DEBUG logging.",
    )


def assr_roi_channels(
    info,
    coordinate_system: CoordinateSystems,
    *,
    n_pca: int | None,
    lenient_mask: bool,
    label: str,
    logger: logging.Logger,
    complement: bool = False,
) -> np.ndarray | None:
    """Indices of the channels the ROI (or non-ROI) fit keeps, in montage order.

    :param info: ``Info`` of the full montage.
    :param n_pca: The fit's subspace dimension, which the cut must be able to hold.
    :param complement: Every electrode BUT the ASSR ones, for the non-ROI fit.
    :return: The kept indices; ``None`` (with a warning) when the montage has no ASSR
        electrode or fewer than *n_pca* electrodes are kept.
    """
    from src.io.loading import assr_electrode_mask

    names = list(info.ch_names)
    try:
        present = assr_electrode_mask(names, coordinate_system, strict=False)
    except FileNotFoundError:
        present = np.zeros(len(names), dtype=bool)
    if not present.any():
        logger.warning(f"[{label}] no ASSR electrode in this montage; no ROI fit.")
        return None
    mask = assr_electrode_mask(names, coordinate_system, strict=not lenient_mask)
    keep = np.flatnonzero(~mask if complement else mask)
    fit = "non-ROI fit" if complement else "ROI fit"
    if n_pca is not None and n_pca > keep.size:
        logger.warning(
            f"[{label}] --n_pca {n_pca} exceeds the {keep.size} kept channel(s); no "
            f"{fit}."
        )
        return None
    logger.info(
        f"[{label}] {fit}: {keep.size}/{mask.size} channel(s), cut before the z-scoring"
    )
    return keep


def restrict_to_assr_roi(
    data_4d: np.ndarray,
    info,
    coordinate_system: CoordinateSystems,
    *,
    n_pca: int | None,
    lenient_mask: bool,
    label: str,
    logger: logging.Logger,
    complement: bool = False,
):
    """The input of the ROI fit: a ``(S, C, F, T)`` tensor cut to the ASSR electrodes.

    The cut comes before :func:`~src.analysis.corrca.decompose_channel_corrca`
    z-scores the tensor, so the ROI is the whole channel space of the fit.

    :param info: ``Info`` whose channels match the tensor's channel axis.
    :return: ``(data_4d, info)`` on the kept electrodes, or ``None`` where
        :func:`assr_roi_channels` keeps none.
    """
    import mne

    keep = assr_roi_channels(
        info,
        coordinate_system,
        n_pca=n_pca,
        lenient_mask=lenient_mask,
        label=label,
        logger=logger,
        complement=complement,
    )
    if keep is None:
        return None
    return data_4d[:, keep], mne.pick_info(info, keep)


def run_corrca_fits(
    raw_4d: np.ndarray,
    info,
    coordinate_system: CoordinateSystems,
    full: IvaVariants,
    args: argparse.Namespace,
    *,
    prepare: Callable[[np.ndarray, bool], np.ndarray],
    run_fit: Callable[[CorrcaFit], None],
    label: str,
    logger: logging.Logger,
) -> None:
    """Run every fit of a stage-06b run through *run_fit*, in :func:`corrca_run_plan`
    order.

    All from the SAME loaded raw-power tensor. Each fit's input is made only when the
    fit starts — cut to its electrodes first, then *prepare*-d. Cutting first is
    exact: the log and the z-scoring both act per channel. A cut the montage cannot
    hold is skipped with a warning (:func:`assr_roi_channels`).

    ``--parallel_fits 1`` runs the fits one after another in this process. Above 1,
    each fit runs in its own forked process, which reads the loaded tensor without
    copying it, and fits start in plan order while the running ones weigh at most
    ``--parallel_fits`` full montages: a cut fit weighs its share of the channels.
    A fit holds about three copies of its prepared input at its peak (the input, its
    z-scored copy and one temporary), so the budget is a memory budget. A failed fit
    lets the running ones finish and starts no other, then raises.

    :param raw_4d: ``(S, C, F, T)`` raw wavelet power on the full montage.
    :param full: The raw-power full fit, a key of :data:`CORRCA_LOG_OF`.
    :param prepare: ``(data, log_power) -> input``: ``log10`` when asked, then
        whatever standardisation the join applies before the fit.
    :param run_fit: Fits (or reads back), stores and draws one fit.
    :raises RuntimeError: If a parallel fit's process fails.
    """
    import mne

    fits = []
    for variant, channels, log_power in corrca_run_plan(full, args):
        keep = None
        if channels != "full":
            keep = assr_roi_channels(
                info,
                coordinate_system,
                n_pca=args.n_pca,
                lenient_mask=args.lenient_mask,
                label=label,
                logger=logger,
                complement=channels == "non_roi",
            )
            if keep is None:
                continue
        fits.append((variant, channels, log_power, keep))

    def _run(variant, channels, log_power, keep) -> None:
        data, kept = raw_4d, info
        if keep is not None:
            data, kept = raw_4d[:, keep], mne.pick_info(info, keep)
        run_fit(CorrcaFit(variant, prepare(data, log_power), kept, channels, log_power))

    if args.parallel_fits <= 1:
        for fit in fits:
            _run(*fit)
        return

    n_full = len(info.ch_names)
    budget = args.parallel_fits * n_full
    weights = [n_full if keep is None else keep.size for *_, keep in fits]
    # Fork: the children read raw_4d (and run_fit's closure) in place, unpickled.
    context = multiprocessing.get_context("fork")
    waiting, running, failed = list(range(len(fits))), {}, []
    while waiting or running:
        if failed:
            waiting.clear()
        # Start what the budget holds, skipping ahead past a fit too heavy for now; an
        # idle run always takes the next fit, however heavy.
        for index in list(waiting):
            load = sum(weights[i] for i in running)
            if running and load + weights[index] > budget:
                continue
            process = context.Process(target=_run, args=fits[index])
            process.start()
            running[index] = process
            waiting.remove(index)
            logger.info(
                f"[{label}] started {fits[index][0].value} (pid {process.pid}); "
                f"{len(running)} fit(s) running"
            )
        if not running:
            break
        multiprocessing.connection.wait([p.sentinel for p in running.values()])
        for index, process in list(running.items()):
            if process.is_alive():
                continue
            process.join()
            del running[index]
            if process.exitcode != 0:
                failed.append(f"{fits[index][0].value} (exit code {process.exitcode})")
    if failed:
        raise RuntimeError(f"[{label}] fit(s) failed: {', '.join(failed)}")


def standardise_joined_tracks(
    data_4d: np.ndarray, boundaries: Sequence[int], zscore_mode: str
) -> np.ndarray:
    """The standardisation of the time-axis join, on an already joined raw array.

    What :func:`~src.analysis.condition_tracks.concatenate_condition_tracks` does with
    *zscore_mode*, applied after the fact, so one raw join can be prepared both on raw
    and on log power.

    :param boundaries: Segment edges, ``PairedConditionTracks.boundaries``.
    :param zscore_mode: One of :data:`~src.analysis.condition_tracks.ZSCORE_MODES`.
    """
    from src.analysis.wavelet_ica import zscore_by_time

    if zscore_mode == "per_condition":
        return np.concatenate(
            [
                zscore_by_time(data_4d[..., start:stop])
                for start, stop in zip(boundaries[:-1], boundaries[1:])
            ],
            axis=-1,
        )
    if zscore_mode == "joint":
        return zscore_by_time(data_4d)
    return data_4d


#: Title note of each masked reading of the full fit, in drawing order.
CORRCA_MASKED_READINGS = {
    "roi_masked": "ROI-masked filter (weights outside the ASSR electrodes zeroed)",
    "non_roi_masked": "non-ROI-masked filter (weights on the ASSR electrodes zeroed)",
}


def roi_masked_corrca_sources(
    data_4d: np.ndarray,
    model: CorrcaResult,
    channel_names: Sequence[str],
    coordinate_system: CoordinateSystems,
    *,
    lenient_mask: bool,
    label: str,
    logger: logging.Logger,
    complement: bool = False,
) -> np.ndarray | None:
    """The fitted shared filter, restricted to the ASSR electrodes, on its own input.

    Every filter weight outside the ROI is zeroed (not renormalised — the TF maps are
    read for their structure, the SNR grid divides by each row's own baseline SD) and
    the result applied to the tensor z-scored along time exactly as the fit z-scored
    it. One subject at a time, so no second full z-scored copy is held.

    :param data_4d: ``(S, C, F, T)`` the tensor the model was fitted on.
    :param model: The oriented fit, so the masked sources carry its signs.
    :param complement: Zero the ASSR electrodes instead, keeping the rest of the head
        (the ``non_roi_masked`` reading); the two masked filters add up to the full one.
    :return: ``(S, K, F, T)``, or ``None`` when the montage has no ASSR electrode.
    """
    from src.analysis.assr_trials import mask_weight_share, restrict_filters_to_mask
    from src.io.loading import assr_electrode_mask

    try:
        present = assr_electrode_mask(
            list(channel_names), coordinate_system, strict=False
        )
    except FileNotFoundError:
        present = np.zeros(len(channel_names), dtype=bool)
    if not present.any():
        logger.warning(
            f"[{label}] no ASSR electrode in this montage; no ROI-masked TF maps."
        )
        return None
    mask = assr_electrode_mask(
        list(channel_names), coordinate_system, strict=not lenient_mask
    )
    if complement:
        mask = ~mask
    filters = np.asarray(model.filters).T  # (K, C)
    masked = restrict_filters_to_mask(filters, mask)
    share = mask_weight_share(filters, mask)
    logger.info(
        f"[{label}] {'non-ROI' if complement else 'ROI'}-masked filter over "
        f"{int(mask.sum())} electrode(s); |w| kept "
        + ", ".join(f"CC {k + 1} {v:.0%}" for k, v in enumerate(share))
    )
    return project_corrca_sources(data_4d, masked)


def project_corrca_sources(
    data_4d: np.ndarray, filters: np.ndarray, *, dtype: np.dtype = np.float64
) -> np.ndarray:
    """``(K, C)`` *filters* applied to *data_4d* z-scored along time as the fit did.

    One subject at a time, so no second full z-scored copy is held.

    :param data_4d: ``(S, C, F, T)`` a fit's prepared input.
    :param dtype: Of the result; ``float32`` halves it for many filters.
    :return: ``(S, K, F, T)``.
    """
    from src.analysis.assr_trials import project_channels
    from src.analysis.wavelet_ica import zscore_by_time

    n_subjects, _n_channels, n_freqs, n_times = data_4d.shape
    sources = np.empty((n_subjects, filters.shape[0], n_freqs, n_times), dtype)
    for s in range(n_subjects):
        sources[s] = project_channels(filters, zscore_by_time(data_4d[s : s + 1])[0])
    return sources


def read_corrca_filters(path: Path) -> tuple[list[str], np.ndarray, np.ndarray]:
    """``(channel_names, filters, shared_patterns)`` of a stage-06b store, both ``(K, C)``.

    Reads only these arrays, not the store's sources.
    """
    with np.load(path, allow_pickle=False) as stored:
        return (
            [str(name) for name in stored["channel_names"]],
            np.asarray(stored["extra__corrca_filters"], dtype=float).T,
            np.asarray(stored["extra__corrca_shared_patterns"], dtype=float),
        )


def anchor_corrca_signs(
    corrca: CorrcaDecomposition,
    channel_names: Sequence[str],
    coordinate_system: CoordinateSystems,
    *,
    lenient_mask: bool,
    label: str,
    logger: logging.Logger,
    expect_anchor: bool = True,
) -> tuple[CorrcaDecomposition, str, dict[str, np.ndarray]]:
    """Orient each CorrCA component to the ASSR electrodes, once per component.

    The shared pattern is made positive on average over the ASSR electrodes and the
    sign applied to every recording alike — see
    :func:`~src.analysis.corrca.anchor_component_signs` for why this differs from the
    stage-06 correlation anchor. A montage without any anchor
    electrode keeps the fit's own orientation (largest pattern weight positive), which
    is still one consistent sign per component, so no group mean cancels.

    :param expect_anchor: ``False`` for a fit cut to the non-ROI electrodes, which
        has no anchor electrode by design, so its fallback is not warned about.
    :return: ``(oriented, alignment_note, store_extras)``.
    """
    from src.io.loading import assr_electrode_mask

    try:
        present = assr_electrode_mask(channel_names, coordinate_system, strict=False)
    except FileNotFoundError:
        present = np.zeros(len(channel_names), dtype=bool)
    if not present.any():
        (logger.warning if expect_anchor else logger.info)(
            f"[{label}] no anchor electrode of {coordinate_system.value} in this "
            "montage; components keep the fit's orientation (largest shared-pattern "
            "weight positive)."
            + (" Check --coordinate_system." if expect_anchor else "")
        )
        return (
            corrca,
            CORRCA_ALIGNMENT_NOTE_NONE,
            {"polarity_anchor": np.asarray("none")},
        )

    electrode_mask = assr_electrode_mask(
        channel_names, coordinate_system, strict=not lenient_mask
    )
    oriented, flip, strength = anchor_component_signs(corrca, electrode_mask)
    n_weak = int((strength < ANCHOR_STRENGTH_FLOOR).sum())
    logger.info(
        f"[{label}] ASSR-mask sign anchor (shared pattern mean over the mask): "
        f"{int((flip < 0).sum())}/{flip.size} component(s) flipped; {n_weak}/"
        f"{flip.size} decided on |mask mean| / RMS < {ANCHOR_STRENGTH_FLOOR}"
    )
    return (
        oriented,
        CORRCA_ALIGNMENT_NOTE,
        {
            "polarity_anchor": np.asarray("assr_mask_mean_shared"),
            "polarity_anchor_flip": flip,
            "polarity_anchor_strength": strength,
        },
    )


def corrca_store_extras(
    model: CorrcaResult, group_isc: pd.DataFrame, conditions: Sequence[str]
) -> dict[str, np.ndarray]:
    """The CorrCA-specific arrays a stage-06b run keeps beside its components.

    :param model: The oriented CorrCA fit.
    :param group_isc: First frame of :func:`~src.analysis.corrca.condition_isc`.
    :param conditions: Condition order of the ``corrca_condition_isc`` rows.
    :return: Store extras: the filters, shared patterns and fit ISC, the
        regularisation, and the ``(conditions, K)`` per-condition ISC.
    """
    per_condition = np.stack(
        [
            group_isc[group_isc["condition"] == c].sort_values("component")["isc"]
            for c in conditions
        ]
    )
    return {
        "corrca_filters": model.filters,
        "corrca_shared_patterns": model.patterns,
        "corrca_fit_isc": model.isc,
        "corrca_gamma": np.asarray(model.gamma),
        "corrca_n_retained": np.asarray(model.n_retained),
        "corrca_condition_isc": per_condition,
        "corrca_condition_isc_conditions": np.asarray(list(conditions), dtype=str),
    }


def log_corrca_conditions(
    group_isc: pd.DataFrame,
    tests: pd.DataFrame | None,
    *,
    label: str,
    logger: logging.Logger,
    component_prefix: str = "CC",
) -> None:
    """Log each component's per-condition ISC and paired test, one line each."""
    for component, rows in group_isc.groupby("component"):
        values = ", ".join(f"{r.condition} {r.isc:.4f}" for r in rows.itertuples())
        line = f"[{label}] {component_prefix} {component}: ISC {values}"
        if tests is not None:
            test = tests[tests["component"] == component].iloc[0]
            line += (
                f"; paired LOO-ISC Δmedian {test.median_difference:+.4f} over "
                f"{int(test.n_pairs)} participant(s), Wilcoxon p {test.p_value:.3g} "
                "(uncorrected)"
            )
        logger.info(line)


def write_corrca_condition_report(
    model: CorrcaResult,
    group_isc: pd.DataFrame,
    participant_isc: pd.DataFrame,
    tests: pd.DataFrame | None,
    conditions: Sequence[str],
    info,
    n_channels: int,
    comp_indices: Sequence[int],
    *,
    label: str,
    alignment_note: str | None,
    out_dir: Path,
    prefix: str,
) -> None:
    """Write the CorrCA-only products of a stage-06b run: the ISC tables and figures.

    Three CSVs (group ISC per condition, per-participant leave-one-out ISC, the paired
    test) and two figures (the shared spatial filters and the per-condition
    synchrony), all in *out_dir* beside the condition grids.
    """
    import matplotlib.pyplot as plt

    group_isc.to_csv(out_dir / f"{prefix}corrca_condition_isc.csv", index=False)
    participant_isc.to_csv(out_dir / f"{prefix}corrca_participant_isc.csv", index=False)
    if tests is not None:
        tests.to_csv(out_dir / f"{prefix}corrca_condition_isc_test.csv", index=False)

    # The filter W itself: its weights on the time-z-scored power give the TF maps.
    plot_shared_topomaps(
        model.filters.T,
        model.isc,
        info,
        n_channels,
        comp_indices,
        label=label,
        alignment_note=alignment_note,
        title="Shared CorrCA spatial filters W (applied to z-scored power)",
        save_path=out_dir / f"{prefix}shared_spatial_topomap_filter.png",
    )
    plt.close("all")
    plot_condition_isc(
        group_isc,
        participant_isc,
        tests,
        conditions,
        comp_indices,
        label=label,
        fit_isc=model.isc,
        save_path=out_dir / f"{prefix}corrca_condition_isc.png",
    )
    plt.close("all")


#: Subdirectory of a stage-06b fit's plot directory holding the shift-null products.
SHIFT_NULL_SUBDIR = "shift_null"

#: Row labels of the shift-null figure, in drawing order.
SHIFT_NULL_METRICS: dict[str, str] = {
    "isc": "ISC (fit)",
    "placebo_40hz": "Placebo 40 Hz\n(baseline SD)",
    "contrast_40hz": "Placebo − Psilocybin\n40 Hz (baseline SD)",
}


def add_corrca_shift_null_args(parser: argparse.ArgumentParser) -> None:
    """The time-shift null's options (:func:`write_corrca_shift_null`)."""
    shift = parser.add_argument_group("time-shift null")
    shift.add_argument(
        "--shift_null",
        type=int,
        default=0,
        metavar="N",
        help=(
            "Refit CorrCA on N sets of circularly shifted recordings (alignment across "
            "recordings destroyed, nothing else) and test the fit's ISC, Placebo 40 Hz "
            "response and Placebo - Psilocybin difference against them, into "
            "shift_null/. 0 skips it."
        ),
    )
    shift.add_argument(
        "--shift_null_min_s",
        type=float,
        default=2.0,
        help="Smallest shift, in seconds, from either end of the recording.",
    )
    shift.add_argument("--shift_null_seed", type=int, default=0)


def corrca_anchor_mask(
    channel_names: Sequence[str],
    coordinate_system: CoordinateSystems,
    *,
    lenient_mask: bool,
) -> np.ndarray | None:
    """The ASSR electrodes :func:`anchor_corrca_signs` orients on; ``None`` without."""
    from src.io.loading import assr_electrode_mask

    try:
        present = assr_electrode_mask(channel_names, coordinate_system, strict=False)
    except FileNotFoundError:
        return None
    if not present.any():
        return None
    return assr_electrode_mask(
        channel_names, coordinate_system, strict=not lenient_mask
    )


def _one_sample_t(values: np.ndarray) -> np.ndarray:
    """t of the mean over axis 0 (participants); 0 where there is no spread."""
    n = values.shape[0]
    sd = values.std(axis=0, ddof=1)
    out = np.zeros(sd.shape)
    np.divide(values.mean(axis=0), sd / np.sqrt(n), out=out, where=sd > 0)
    return out


def _component_40hz_statistics(
    sources: np.ndarray,
    rows: Sequence[int],
    onsets: np.ndarray,
    freq_index: int,
    pre: int,
    post: int,
    baseline_mask: np.ndarray,
    window: np.ndarray,
):
    """The ``K`` components' trial statistics at one frequency, one per recording."""
    from src.analysis import assr_trials as at
    from src.analysis.component_combination import TrialStatistics, trial_statistics

    contrasts, covariances = [], []
    for r in rows:
        trials, _ = at.cut_trials(sources[r, :, freq_index, :], onsets, pre, post)
        by_window, covariance = trial_statistics(
            trials, baseline_mask, {"stimulus": window}
        )
        contrasts.append(by_window["stimulus"])
        covariances.append(covariance)
    return TrialStatistics(np.stack(contrasts), np.stack(covariances))


def write_corrca_shift_null(
    corrca: CorrcaDecomposition,
    fit_rows: Sequence[int] | None,
    participants: Sequence[str],
    conditions: Sequence[str],
    onsets: Mapping[str, np.ndarray | None],
    freqs: np.ndarray,
    sfreq: float,
    comp_indices: Sequence[int],
    *,
    n_surrogates: int,
    min_shift_s: float,
    seed: int,
    electrode_mask: np.ndarray | None,
    label: str,
    alignment_note: str | None,
    out_dir: Path,
    prefix: str,
    logger: logging.Logger,
    segments: Sequence[tuple[int, int]] | None = None,
    readout_sources: np.ndarray | None = None,
) -> pd.DataFrame:
    """Test a stage-06b fit against CorrCA refitted on circularly shifted recordings.

    Every fitted recording is shifted by its own random lag (at least *min_shift_s*
    from either end), which destroys the alignment across recordings and nothing
    else, and CorrCA is refitted (:func:`~src.analysis.corrca.shift_null_fits`, exact
    in the fit's own subspace). Each shifted fit's components are oriented by the
    fit's own sign rule and read on the **unshifted** recordings like the fit's:
    their ISC, each paired participant's Placebo 40 Hz response (the SNR grid's
    ``full`` value: per trial, the 0-0.5 s mean minus the pre-onset mean over the
    pooled pre-onset SD, median over trials) and its Placebo − Psilocybin
    difference. The fit is set against them component by component and as the best
    component (:func:`~src.analysis.corrca.shift_null_table`).

    :param corrca: The oriented fit, its sources on every recording.
    :param fit_rows: Rows of *corrca.sources* the filters were fitted on; ``None``
        = every one.
    :param participants: Participant of every read-out row (see *readout_sources*).
    :param conditions: Condition of every read-out row.
    :param onsets: Condition → onset samples on the read-out time axis, or ``None``.
    :param freqs: The sources' frequency grid.
    :param electrode_mask: The fit's sign anchor (:func:`corrca_anchor_mask`).
    :param segments: ``[start, stop)`` spans of *corrca.sources*' time axis shifted
        each on its own (the condition tracks of a time-concatenated join), each
        at least *min_shift_s* from its own ends; ``None`` shifts the whole axis.
    :param readout_sources: ``(R, K, F, T)`` the fit's sources one row per
        (participant, condition), for the 40 Hz read-out, when *corrca.sources*
        is not laid out that way (a time-concatenated join); ``None`` reads
        *corrca.sources*.
    :return: The table written to ``shift_null/<prefix>corrca_shift_null.csv``.
    """
    import matplotlib.pyplot as plt

    from src.analysis import assr_trials as at
    from src.analysis.iva_quality import ASSR_FREQ
    from src.definitions.constants import AssrEpoch

    sources, model = corrca.sources, corrca.model
    n_rows, n_components = sources.shape[:2]
    rows = list(range(n_rows)) if fit_rows is None else [int(r) for r in fit_rows]
    lengths = sources.shape[-1] if segments is None else [b - a for a, b in segments]
    min_shift = int(round(min_shift_s * sfreq))
    shifts = draw_circular_shifts(
        n_surrogates, len(rows), lengths, min_shift, np.random.default_rng(seed)
    )

    # The fit's own sources must reproduce its ISC, or they are not the basis the
    # null is exact in (e.g. a store written at low precision).
    unshifted = shift_null_fits(
        sources,
        np.zeros((1, *shifts.shape[1:]), dtype=int),
        rows=rows,
        segments=segments,
    )
    drift = float(np.max(np.abs(unshifted.isc[0] - model.isc)))
    (logger.warning if drift > 1e-3 else logger.info)(
        f"[{label}] shift null: the sources reproduce the fit's ISC to {drift:.1e}"
    )
    null = shift_null_fits(sources, shifts, rows=rows, segments=segments)
    if readout_sources is not None:
        sources = readout_sources
    n_times = sources.shape[-1]
    null = null.oriented(shift_null_signs(null, model.patterns, electrode_mask))

    observed = {"isc": np.asarray(model.isc, dtype=float)}
    distributions = {"isc": null.isc}
    extras: dict[str, np.ndarray] = {}

    placebo = ConditionVariants.PLACEBO.value
    psilocybin = ConditionVariants.PSILOCYBIN.value
    has_onsets = all(onsets.get(c) is not None for c in dict.fromkeys(conditions))
    if not freqs.min() <= ASSR_FREQ <= freqs.max() or not has_onsets:
        logger.warning(
            f"[{label}] shift null: no {ASSR_FREQ:g} Hz bin or no stimulus onsets; "
            "only the ISC is tested."
        )
    elif placebo in conditions:
        freq_index = int(at.frequency_selection(freqs, ASSR_FREQ)[0])
        geometry = {
            c: at.epoch_geometry(onsets[c], n_times, sfreq)
            for c in dict.fromkeys(conditions)
        }
        pre, post = at.common_epoch_window(geometry)
        times = at.epoch_time_base(pre, post, sfreq)
        baseline_mask, window = times < 0.0, AssrEpoch.stimulus_mask(times)

        # Placebo participants, paired with their Psilocybin row where there is one.
        row_of = {(p, c): i for i, (p, c) in enumerate(zip(participants, conditions))}
        order = [p for p, c in zip(participants, conditions) if c == placebo]
        if psilocybin in conditions:
            order = [p for p in order if (p, psilocybin) in row_of]
        weights = null.weights()
        values, null_values = {}, {}
        for condition in (placebo, psilocybin):
            if condition not in conditions:
                continue
            stats = _component_40hz_statistics(
                sources,
                [row_of[(p, condition)] for p in order],
                geometry[condition][0],
                freq_index,
                pre,
                post,
                baseline_mask,
                window,
            )
            values[condition] = stats.values(np.eye(n_components))  # (P, K)
            null_values[condition] = stats.values(weights).reshape(
                len(order), n_surrogates, n_components
            )
            extras[f"values_{condition}"] = values[condition]
            extras[f"null_values_{condition}"] = null_values[condition]
        extras["participants"] = np.asarray(order)
        observed["placebo_40hz"] = values[placebo].mean(axis=0)
        observed["placebo_40hz_t"] = _one_sample_t(values[placebo])
        distributions["placebo_40hz"] = null_values[placebo].mean(axis=0)
        distributions["placebo_40hz_t"] = _one_sample_t(null_values[placebo])
        if psilocybin in values:
            diff = values[placebo] - values[psilocybin]
            null_diff = null_values[placebo] - null_values[psilocybin]
            observed["contrast_40hz"] = diff.mean(axis=0)
            observed["contrast_40hz_t"] = _one_sample_t(diff)
            distributions["contrast_40hz"] = null_diff.mean(axis=0)
            distributions["contrast_40hz_t"] = _one_sample_t(null_diff)

    table = shift_null_table(observed, distributions)
    table.insert(0, "label", label)
    for metric in (m for m in SHIFT_NULL_METRICS if m in observed):
        for k in comp_indices:
            row = table[(table.metric == metric) & (table.component == f"CC {k + 1}")]
            logger.info(
                f"[{label}] shift null {metric} CC {k + 1}: observed "
                f"{row.observed.iloc[0]:.3g}, null {row.null_mean.iloc[0]:.3g} ± "
                f"{row.null_sd.iloc[0]:.3g}, p = {row.p.iloc[0]:.3g}"
            )

    shift_dir = out_dir / SHIFT_NULL_SUBDIR
    shift_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(shift_dir / f"{prefix}corrca_shift_null.csv", index=False)
    first_onsets = next(
        (o for o in onsets.values() if o is not None and len(o) > 1), None
    )
    coherence = None
    if first_onsets is not None:
        period = float(np.median(np.diff(first_onsets)))
        coherence = phase_coherence(shifts.reshape(len(shifts), -1), period)
        extras["phase_coherence"] = coherence
    save_npz_atomic(
        shift_dir / f"{prefix}corrca_shift_null.npz",
        shifts=shifts,
        fit_rows=np.asarray(rows),
        isc=null.isc,
        rotations=null.rotations,
        observed_isc=np.asarray(model.isc),
        **extras,
    )
    plot_shift_null(
        observed,
        distributions,
        table,
        comp_indices,
        SHIFT_NULL_METRICS,
        label=label,
        alignment_note=alignment_note,
        save_path=shift_dir / f"{prefix}corrca_shift_null.png",
    )
    plt.close("all")
    if coherence is not None:
        plot_shift_null_coherence(
            coherence,
            null.isc,
            model.isc,
            comp_indices,
            label=label,
            save_path=shift_dir / f"{prefix}corrca_shift_null_coherence.png",
        )
        plt.close("all")
    logger.info(
        f"[{label}] shift null: {n_surrogates} shifted fit(s) of {len(rows)} "
        f"recording(s)"
        + ("" if segments is None else f", {len(segments)} segment(s) each")
        + f", shifts >= {min_shift_s:g} s, written to {shift_dir}"
    )
    return table


#: Subdirectory of a stage-06b fit's plot directory holding the influence products.
INFLUENCE_SUBDIR = "influence"


def corrca_refit_path(store_path: Path) -> Path:
    """The leave-subset-out refit filters written beside a stage-06b store."""
    return store_path.with_name(f"{store_path.stem}__subset_refits.npz")


def write_subset_refits(
    stats: JackknifeStatistics,
    model: CorrcaResult,
    participants: Sequence[str],
    sizes: Sequence[int],
    *,
    n_pca: int | None,
    path: Path,
    label: str,
    logger: logging.Logger,
) -> None:
    """Refit CorrCA without every subset of participants of each size in *sizes*, and
    write the refits' filters, matched and signed to *model*'s components.

    The SNR grid reads them (``run_corrca_snr_grid.py``) to redo the condition
    contrast on filters that never saw the left-out participants. A size leaving fewer
    than two participants is dropped with a warning.

    The file holds ``participants`` (one label per group, in group order),
    ``subsets`` ``(R, max size)`` group indices padded with ``-1``, ``filters``
    ``(R, C, K)``, ``pattern_r`` and ``filter_r`` ``(R, K)``, and ``full_filters``
    ``(C, K)``, the fit they belong to.

    :param stats: :func:`~src.analysis.corrca.channel_jackknife_statistics` of the
        fit's input, with ``group_cross`` when a size exceeds one.
    :param participants: Participant per data row; rows sharing one are left out
        together, as in *stats*' groups.
    """
    n_groups = len(stats.groups)
    usable = sorted({int(s) for s in sizes if 1 <= int(s) <= n_groups - 2})
    skipped = sorted({int(s) for s in sizes} - set(usable))
    if skipped:
        logger.warning(
            f"[{label}] {n_groups} participant(s): no refit leaving out {skipped}."
        )
    if not usable:
        return
    subsets = leave_subsets_out(n_groups, usable)
    logger.info(
        f"[{label}] leave-subset-out refits: "
        + ", ".join(
            f"{sum(len(s) == k for s in subsets)} leaving {k} out" for k in usable
        )
    )
    refits = subset_refit_filters(stats, model, subsets, n_pca=n_pca, gamma=model.gamma)
    padded = np.full((len(subsets), max(usable)), -1, dtype=np.int64)
    for i, subset in enumerate(subsets):
        padded[i, : len(subset)] = subset
    path.parent.mkdir(parents=True, exist_ok=True)
    save_npz_atomic(
        path,
        participants=np.asarray([str(participants[g[0]]) for g in stats.groups]),
        subsets=padded,
        filters=refits.filters,
        pattern_r=refits.pattern_r,
        filter_r=refits.filter_r,
        full_filters=np.asarray(model.filters, dtype=float),
    )
    sizes_of = np.array([len(s) for s in subsets])
    for k in usable:
        r = refits.pattern_r[sizes_of == k]
        logger.info(
            f"[{label}] leave-{k}-out refits, topography |r| with the full fit per "
            "component (median, min): "
            + "; ".join(
                f"CC {c + 1} {np.nanmedian(r[:, c]):.2f}, {np.nanmin(r[:, c]):.2f}"
                for c in range(r.shape[1])
            )
        )
    logger.info(f"[{label}] wrote {path}")


#: Components every stability figure (influence, held-out ISC, SNR robustness) and its
#: refits' onset maps draw: the leading CorrCA components, which carry the synchrony
#: (fewer only when the fit has fewer); their tables keep all.
STABILITY_COMPONENTS = 3


def write_corrca_influence(
    data_4d: np.ndarray,
    model: CorrcaResult,
    participants: Sequence[str],
    conditions: Sequence[str] | None,
    condition_order: Sequence[str],
    *,
    n_pca: int | None,
    label: str,
    out_dir: Path,
    prefix: str,
    logger: logging.Logger,
    refit_path: Path | None = None,
    refit_subset_sizes: Sequence[int] = (),
    onset_maps: (
        Callable[
            [np.ndarray], tuple[np.ndarray, Sequence[str], Sequence[str] | None] | None
        ]
        | None
    ) = None,
) -> None:
    """Leave-one-participant-out influence of a stage-06b fit: tables, figures and log
    lines, all in ``<out_dir>/influence/``.

    One CorrCA refit per participant, read on two signals, each giving
    ``<stem>_influence.csv`` (every component), ``<stem>_influence.png`` (ISC and
    topography each component loses without the participant) and
    ``<stem>_heldout_isc.png`` (each recording's in-sample, held-out and own-pair
    ISC), the figures for the leading :data:`STABILITY_COMPONENTS`:

    - ``corrca`` — the whole recording, the samples the fit maximised;
    - ``corrca_onset`` — with *onset_maps*, each recording's onset-locked,
      trial-averaged TF map, as ``corrca_onset_condition_isc`` scores it: the full
      fit's and every refit's filters are applied, the maps made, and their ISCs
      compared.

    Skipped with a warning when fewer than three participants leave nothing to refit
    on.

    :param data_4d: ``(S, C, F, T)`` the input the fit was made on (before its own
        z-scoring), so the refits see what the fit saw.
    :param participants: Participant per row; rows sharing one are left out together.
    :param conditions: Condition per row (subject-axis join), or ``None`` when a row is
        one participant.
    :param condition_order: The conditions; the refits are written only for two.
    :param refit_path: Where to write :func:`write_subset_refits`' filters (beside the
        store, :func:`corrca_refit_path`), read by the SNR grid; ``None`` writes none.
    :param refit_subset_sizes: How many participants each refit leaves out.
    :param onset_maps: ``(M, C)`` filters → ``(maps (R, M, F, W), participant per
        map, condition per map or None)``, the fit script's own onset average of
        *data_4d* through them; ``None`` (or returning ``None``) skips the onset
        reading.
    """
    if len(set(participants)) < 3:
        logger.warning(
            f"[{label}] {len(set(participants))} participant(s): leave-one-out "
            "influence needs at least three; skipped."
        )
        return
    logger.info(
        f"[{label}] leave-one-participant-out influence: "
        f"{len(set(participants))} refit(s)"
    )
    write_refits = (
        refit_path is not None
        and bool(refit_subset_sizes)
        and len(list(condition_order)) == 2
    )
    stats = channel_jackknife_statistics(
        data_4d,
        participants,
        group_cross=write_refits and max(refit_subset_sizes) > 1,
    )
    if write_refits:
        write_subset_refits(
            stats,
            model,
            participants,
            refit_subset_sizes,
            n_pca=n_pca,
            path=refit_path,
            label=label,
            logger=logger,
        )
    influence = channel_corrca_influence(
        data_4d,
        model,
        participants,
        conditions,
        n_pca=n_pca,
        gamma=model.gamma,
        stats=stats,
    )
    influence_dir = out_dir / INFLUENCE_SUBDIR
    influence_dir.mkdir(parents=True, exist_ok=True)
    shown = list(range(min(STABILITY_COMPONENTS, model.n_components)))
    _write_influence_readouts(
        influence,
        shown,
        label=label,
        stem="corrca",
        out_dir=influence_dir,
        prefix=prefix,
        logger=logger,
    )
    if onset_maps is None:
        return

    # One projection for the full fit's and every refit's leading components; the
    # refits are matched and signed to the full fit's, so component k is k in each.
    names = [participants[g[0]] for g in stats.groups]
    refits = subset_refit_filters(
        stats,
        model,
        leave_subsets_out(len(names), [1]),
        n_pca=n_pca,
        gamma=model.gamma,
    )
    n_shown = len(shown)
    stacked = np.concatenate(
        [
            model.filters[:, shown],
            *(refits.filters[i][:, shown] for i in range(len(names))),
        ],
        axis=1,
    ).T
    logger.info(
        f"[{label}] onset-locked influence: {stacked.shape[0]} filter(s) through the "
        "onset average"
    )
    made = onset_maps(stacked)
    if made is None:
        logger.info(f"[{label}] no onset-locked maps: no onset influence.")
        return
    maps, map_participants, map_conditions = made
    map_participants = list(map_participants)
    onset = annotate_influence(
        map_influence(
            maps[:, :n_shown],
            {
                name: maps[:, n_shown * (i + 1) : n_shown * (i + 2)]
                for i, name in enumerate(names)
            },
            map_participants,
            {name: refits.pattern_r[i, shown] for i, name in enumerate(names)},
        ),
        map_participants,
        None if map_conditions is None else list(map_conditions),
    )
    _write_influence_readouts(
        onset,
        shown,
        label=f"{label}, onset-locked TF maps",
        stem="corrca_onset",
        out_dir=influence_dir,
        prefix=prefix,
        logger=logger,
    )


def _write_influence_readouts(
    influence: pd.DataFrame,
    shown: Sequence[int],
    *,
    label: str,
    stem: str,
    out_dir: Path,
    prefix: str,
    logger: logging.Logger,
) -> None:
    """The influence table, one log line per drawn component and the two figures."""
    import matplotlib.pyplot as plt

    influence.to_csv(out_dir / f"{prefix}{stem}_influence.csv", index=False)
    per_participant = influence.drop_duplicates(["participant", "component"])
    for component, rows in per_participant.groupby("component"):
        if component - 1 not in shown:
            continue
        top = rows.loc[rows["influence"].idxmax()]
        weakest = (
            rows.loc[rows["pattern_r"].idxmin()]
            if rows["pattern_r"].notna().any()
            else None
        )
        recordings = influence[influence["component"] == component]
        outliers = ", ".join(rows.loc[rows["outlier"], "participant"]) or "none"
        logger.info(
            f"[{label}] CC {component} influence: largest ISC loss "
            f"{top.influence:+.4f} ({top.participant}, "
            f"{top.relative_influence:.0%} of the ISC, robust z "
            f"{top.influence_z:.1f}), lowest topography r "
            + (
                "-"
                if weakest is None
                else f"{weakest.pattern_r:.2f} ({weakest.participant})"
            )
            + f"; median ISC in-sample {recordings.insample_isc.median():.4f} vs "
            f"held-out {recordings.heldout_isc.median():.4f}; outliers (z > "
            f"{INFLUENCE_Z_THRESHOLD}, >= {MIN_RELATIVE_INFLUENCE:.0%} of the ISC): "
            f"{outliers}"
        )
    plot_participant_influence(
        influence,
        shown,
        label=label,
        save_path=out_dir / f"{prefix}{stem}_influence.png",
    )
    plt.close("all")
    plot_participant_heldout_isc(
        influence,
        shown,
        label=label,
        save_path=out_dir / f"{prefix}{stem}_heldout_isc.png",
    )
    plt.close("all")


def write_condition_isc(
    sources_by_condition: Mapping[str, np.ndarray],
    participants_by_condition: Mapping[str, Sequence[str]],
    comp_indices: Sequence[int],
    *,
    stem: str,
    component_prefix: str,
    label: str,
    out_dir: Path,
    prefix: str,
    logger: logging.Logger,
) -> None:
    """Per-condition synchrony of component maps: group ISC, per-participant
    leave-one-out ISC and the paired Wilcoxon test
    (:func:`~src.analysis.corrca.condition_isc`), written as
    ``<prefix><stem>_condition_isc.png`` and three CSVs in *out_dir*.

    Every trailing axis of a source counts as samples, so the score is whatever map is
    passed: the whole-recording TF map, or the onset-locked trial average. For IVA,
    each recording has its own demixing matrix and its own sign, so the scores depend
    on the per-recording mask anchor: a recording flipped against the rest lands at a
    negative leave-one-out ISC.

    :param sources_by_condition: Condition → ``(P_c, K, F, T)`` oriented sources.
    :param participants_by_condition: Condition → participant label per row.
    :param comp_indices: 0-based components to draw.
    :param stem: File stem, e.g. ``"iva"`` or ``"corrca_onset"``.
    :param component_prefix: Panel label prefix, ``"IC"`` or ``"CC"``.
    """
    import matplotlib.pyplot as plt

    conditions = list(sources_by_condition)
    group_isc, participant_isc = condition_isc(
        sources_by_condition, participants_by_condition
    )
    tests = (
        paired_condition_test(participant_isc, conditions)
        if len(conditions) == 2
        else None
    )
    log_corrca_conditions(
        group_isc, tests, label=label, logger=logger, component_prefix=component_prefix
    )
    base = f"{prefix}{stem}"
    group_isc.to_csv(out_dir / f"{base}_condition_isc.csv", index=False)
    participant_isc.to_csv(out_dir / f"{base}_participant_isc.csv", index=False)
    if tests is not None:
        tests.to_csv(out_dir / f"{base}_condition_isc_test.csv", index=False)
    plot_condition_isc(
        group_isc,
        participant_isc,
        tests,
        conditions,
        comp_indices,
        label=label,
        component_prefix=component_prefix,
        save_path=out_dir / f"{base}_condition_isc.png",
    )
    plt.close("all")


def add_common_arguments(parser: argparse.ArgumentParser) -> None:
    """Add CLI arguments shared across all analysis scripts."""
    parser.add_argument(
        "--analysis",
        type=str,
        nargs="+",
        default=[AnalysisVariants.WAVELET_POWER.value],
        choices=[
            analysis.value
            for analysis in AnalysisVariants
            # ISC is handled by scripts/run_isc.py; mean_variance by run_mean_variance.py
            if analysis not in (AnalysisVariants.MEAN_VARIANCE, AnalysisVariants.ISC)
        ],
        help=(
            "Which analyses to run. Defaults to wavelet_power. "
            "Use wavelet_power or wavelet_phase to run wavelet-based analyses. "
            "For ISC analysis use scripts/run_isc.py. "
            "For mean-variance analysis use scripts/run_mean_variance.py."
        ),
    )
    parser.add_argument(
        "--experiment",
        type=str,
        default=ExperimentNames.PSILO_MUSIC.value,
        choices=[e.value for e in ExperimentNames],
        help="Which experiment dataset to analyse.",
    )
    parser.add_argument(
        "--condition",
        type=str,
        default=ConditionVariants.PLACEBO.value,
        choices=[cond.value for cond in ConditionVariants],
        help=(
            "The condition to process, should be one of "
            f"{[cond.value for cond in ConditionVariants]}."
        ),
    )
    parser.add_argument(
        "--music_type",
        type=str,
        nargs="+",
        default=None,
        choices=[mt.value for mt in MusicTypeVariants],
        help=(
            "One or more music types to analyse. When omitted, defaults to "
            "all music types for the psilo_music experiment and ASSR for the "
            "assr experiment."
        ),
    )
    parser.add_argument(
        "--process_and_save",
        action="store_true",
        default=False,
        help=(
            "Force a rebuild of the concatenated time-domain array from "
            "RAW_CROPPED (load, resample, stack, save), overwriting any cached "
            "copy. Normally unnecessary: when omitted, the saved array is "
            "loaded if present and built automatically on first use."
        ),
    )
    parser.add_argument(
        "--isc_threshold",
        type=float,
        default=0.035,
        help="Broadband ISC significance threshold (default: 0.035).",
    )
    parser.add_argument(
        "--window_sec",
        type=float,
        default=5.0,
        help="Medium sliding-window length in seconds (default: 5.0).",
    )
    parser.add_argument(
        "--window_fine_sec",
        type=float,
        default=1.0,
        help="Fine sliding-window length in seconds for multi-scale ISC (default: 1.0).",
    )
    parser.add_argument(
        "--window_large_sec",
        type=float,
        default=15.0,
        help="Large sliding-window length in seconds for multi-scale ISC (default: 15.0).",
    )
    parser.add_argument(
        "--step_sec",
        type=float,
        default=2.5,
        help="Sliding-window step size in seconds (default: 2.5).",
    )
    parser.add_argument(
        "--n_ch_subsample",
        type=int,
        default=64,
        help=(
            "Number of channels randomly subsampled for Spearman ISC computation. "
            "Set to 0 to use all channels (much slower, default: 64)."
        ),
    )
    parser.add_argument(
        "--n_jobs",
        type=int,
        default=1,
        help=(
            "Number of parallel jobs for data loading/resampling. "
            "Use -1 to use all available CPUs (default: 1)."
        ),
    )
    add_wavelet_grid_args(parser)
    parser.add_argument(
        "--wavelet_bands",
        type=str,
        nargs="+",
        default=None,
        choices=list(FREQUENCY_BANDS.keys()),
        help=(
            "Optional subset of EEG bands for wavelet per-band analysis. "
            "Defaults to all bands."
        ),
    )
    parser.add_argument(
        "--skip_wavelet_broadband",
        action="store_true",
        default=False,
        help=(
            "Skip the broadband wavelet stage and run only selected per-band "
            "wavelet analyses."
        ),
    )
    parser.add_argument(
        "--wavelet_data_dir",
        type=str,
        default=None,
        help=(
            "Base data directory under which wavelet-transformed datasets are "
            "stored. The '<experiment>/wavelets' suffix is appended "
            "automatically, so pass a data root (e.g. data/processed), NOT an "
            "experiment-specific path. When omitted, defaults to "
            "data/processed. Resolves to <base>/<experiment>/wavelets."
        ),
    )
    parser.add_argument(
        "--reuse_wavelets",
        action="store_true",
        default=False,
        help="Reuse stored wavelets from --wavelet_data_dir when available.",
    )
    parser.add_argument(
        "--wavelet_cache_dir",
        type=str,
        dest="wavelet_data_dir",
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--reuse_wavelet_cache",
        action="store_true",
        dest="reuse_wavelets",
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--wavelet_keep_frequency_dim",
        action="store_true",
        default=False,
        help=(
            "Keep frequency dimension in wavelet output "
            "(flattened as feature×frequency instead of averaging across "
            "frequencies)."
        ),
    )
    parser.add_argument(
        "--wavelet_reshape_frequency_dim",
        action="store_true",
        default=False,
        help=(
            "When --wavelet_keep_frequency_dim is enabled, reshape wavelet output "
            "to [n_individuals, n_channels, n_frequencies, n_times]."
        ),
    )


# ──────────────────────────────────────────────────────────────────────
# Data loading
# ──────────────────────────────────────────────────────────────────────


def load_analyzers(
    music_types: Sequence[MusicTypeVariants],
    condition: ConditionVariants,
    exclusion_categories: Sequence[ExclusionCategories],
    process_and_save: bool,
    n_jobs: int = -1,
    normalize_data: bool = True,
    experiment_name: ExperimentNames = ExperimentNames.PSILO_MUSIC,
) -> dict[str, EEGSummarizedAnalyzer]:
    """Load (or process & save) and normalise analysers for each music type.

    Returns a dict keyed by ``"{condition}_{music_type}"``
    (e.g. ``"Placebo_CLASSIC"``), matching the on-disk data file naming
    convention used by :meth:`~src.analysis.summary.EEGSummarizedAnalyzer.save_data`.

    :param experiment_name: Which experiment dataset to load. Defaults to the
        psilocybin music-listening experiment; pass
        :attr:`~src.definitions.fields.ExperimentNames.ASSR` for the
        auditory steady-state response experiment.
    """
    from src.analysis.summary import EEGSummarizedAnalyzer

    analyzers: dict[str, EEGSummarizedAnalyzer] = {}
    for mt in music_types:
        label = f"{condition.value}_{mt.value}"
        analyzer = EEGSummarizedAnalyzer(
            experiment_name=experiment_name,
            coordinate_system=CoordinateSystems.HYDROGEL_257_NO_FIDUCIALS,
            music_types=[mt],
            conditions=[condition],
            exclusion_categories=list(exclusion_categories),
        )

        if process_and_save:
            # Forced (re)build of the concatenated time-domain array from
            # RAW_CROPPED — use to refresh a stale cache or change resampling.
            analyzer.load_and_prepare_data(resample_freq=250.0, n_jobs=n_jobs)
            _logger.info(f"[{label}] data shape: {analyzer.data.shape}")
            analyzer.save_data()
        else:
            # Default: load the previously-saved concatenated array. If none
            # exists yet, build it from RAW_CROPPED and save it once, so no
            # explicit --process_and_save flag is ever needed on a first run.
            # This keeps invocations consistent across every experiment: the
            # time-domain scaffolding is managed automatically and the only
            # wavelet-cache control the caller needs is --reuse_wavelets.
            #
            # Caveat for stimulus-aligned experiments (e.g. ASSR): the wavelet
            # cache itself is computed from the continuous RAW_AFTER_ICA
            # recordings (see precompute_pre_alignment_wavelet_cache) and does
            # NOT conceptually depend on this concatenated time-domain array.
            # The surrounding workflow still needs it for MNE Info / array-shape
            # scaffolding, so this load — or the RAW_CROPPED-based rebuild it
            # falls back to — must succeed. In other words, storing the
            # stimulus-aligned wavelets will still fail if neither the saved
            # concatenated array nor the RAW_CROPPED data is available, even
            # though that data is not used to compute the wavelets themselves.
            try:
                analyzer.load_data(
                    info_filename=analyzer.filtered_df[
                        SingleDataMetadata.FILENAME
                    ].iloc[0],
                )
                _logger.info(f"[{label}] Loaded data shape: {analyzer.data.shape}")
            except FileNotFoundError:
                _logger.info(
                    f"[{label}] No saved concatenated array found; building it "
                    "from RAW_CROPPED and saving it for reuse."
                )
                analyzer.load_and_prepare_data(resample_freq=250.0, n_jobs=n_jobs)
                _logger.info(f"[{label}] data shape: {analyzer.data.shape}")
                analyzer.save_data()

        if normalize_data:
            analyzer.normalize()
        analyzers[label] = analyzer

    return analyzers


def participant_label(participant_id) -> str:
    """Format a metadata participant ID as its zero-padded 3-digit label.

    The sidecar CSV round-trip coerces ``PARTICIPANT_ID`` to an integer (``31``),
    losing the zero padding of the original ``"031"``, so the digits are
    re-padded here. A ``PSI`` prefix on the input is stripped; plot labels carry
    the bare number.

    :param participant_id: Participant ID from the dataset metadata.
    :return: Label of the form ``031``.
    """
    digits = "".join(ch for ch in str(participant_id) if ch.isdigit())
    return (digits[-3:] if digits else "").zfill(3)


def participant_labels(filtered_df, n_subjects: int) -> list[str]:
    """Map each concatenated subject index to its 3-digit participant label.

    The subject axis of a concatenated array is ordered by
    :attr:`~src.definitions.fields.SingleDataMetadata.CONCATENATED_PERSON_INDEX`,
    which
    :meth:`~src.analysis.summary.EEGSummarizedAnalyzer.load_and_prepare_data`
    writes into the metadata sidecar. When an analyser was constructed but its
    sidecar was never loaded, that column is absent — the rows are still in
    concatenation order, so positional order is used as the fallback.

    :param filtered_df: The analyser's ``filtered_df`` metadata table.
    :param n_subjects: Number of subjects on the data's first axis. May be
        smaller than ``len(filtered_df)`` when a subject subset is in use.
    :return: ``n_subjects`` labels, ordered by subject index.
    :raises ValueError: If the metadata is missing, empty, carries no
        participant IDs, or covers fewer than ``n_subjects`` rows.
    """
    if filtered_df is None or len(filtered_df) == 0:
        raise ValueError("No participant metadata available (filtered_df is empty).")
    if SingleDataMetadata.PARTICIPANT_ID not in filtered_df.columns:
        raise ValueError(
            "Participant metadata has no PARTICIPANT_ID column; available: "
            f"{list(filtered_df.columns)}"
        )
    if len(filtered_df) < n_subjects:
        raise ValueError(
            f"Participant metadata covers {len(filtered_df)} recording(s) but the "
            f"data has {n_subjects} subject(s)."
        )

    if SingleDataMetadata.CONCATENATED_PERSON_INDEX in filtered_df.columns:
        by_index = dict(
            zip(
                filtered_df[SingleDataMetadata.CONCATENATED_PERSON_INDEX],
                filtered_df[SingleDataMetadata.PARTICIPANT_ID],
            )
        )
        missing = [s for s in range(n_subjects) if s not in by_index]
        if missing:
            raise ValueError(
                f"CONCATENATED_PERSON_INDEX is missing subject index/indices "
                f"{missing}; cannot map them to participants."
            )
        return [participant_label(by_index[s]) for s in range(n_subjects)]

    # No sidecar mapping — rows are still in concatenation order.
    _logger.warning(
        "Participant metadata has no CONCATENATED_PERSON_INDEX column; falling "
        "back to metadata row order (the concatenation order) for subject labels."
    )
    ids = filtered_df[SingleDataMetadata.PARTICIPANT_ID].tolist()
    return [participant_label(pid) for pid in ids[:n_subjects]]


def _ordered_metadata_column(
    filtered_df,
    column: SingleDataMetadata,
    n_subjects: int,
    description: str,
) -> list:
    """Read one metadata column in concatenated-subject order.

    Shares :func:`participant_labels`' contract: the subject axis is ordered by
    :attr:`~src.definitions.fields.SingleDataMetadata.CONCATENATED_PERSON_INDEX` when
    the sidecar provides it, and by metadata row order (which *is* the concatenation
    order) otherwise.

    :param filtered_df: The analyser's ``filtered_df`` metadata table.
    :param column: Metadata column to read.
    :param n_subjects: Number of subjects on the data's first axis.
    :param description: Human-readable column name for error messages.
    :return: ``n_subjects`` values, ordered by subject index.
    :raises ValueError: If the metadata is missing, empty, lacks *column*, or covers
        fewer than *n_subjects* rows.
    """
    if filtered_df is None or len(filtered_df) == 0:
        raise ValueError("No participant metadata available (filtered_df is empty).")
    if column not in filtered_df.columns:
        raise ValueError(
            f"Participant metadata has no {description} column; available: "
            f"{list(filtered_df.columns)}"
        )
    if len(filtered_df) < n_subjects:
        raise ValueError(
            f"Participant metadata covers {len(filtered_df)} recording(s) but the "
            f"data has {n_subjects} subject(s)."
        )

    if SingleDataMetadata.CONCATENATED_PERSON_INDEX in filtered_df.columns:
        by_index = dict(
            zip(
                filtered_df[SingleDataMetadata.CONCATENATED_PERSON_INDEX],
                filtered_df[column],
            )
        )
        missing = [s for s in range(n_subjects) if s not in by_index]
        if missing:
            raise ValueError(
                f"CONCATENATED_PERSON_INDEX is missing subject index/indices "
                f"{missing}; cannot map them to {description}."
            )
        return [by_index[s] for s in range(n_subjects)]

    return filtered_df[column].tolist()[:n_subjects]


def subject_conditions(filtered_df, n_subjects: int) -> list[str]:
    """Map each concatenated subject index to its condition.

    Needed whenever the dataset pools both conditions
    (:attr:`~src.definitions.fields.ConditionVariants.JOINED_SEPARATE`), where the subject axis
    holds every participant twice and the array alone cannot say which half is which.

    :param filtered_df: The analyser's ``filtered_df`` metadata table.
    :param n_subjects: Number of subjects on the data's first axis.
    :return: ``n_subjects`` condition values (e.g. ``"Placebo"``), ordered by subject
        index.
    :raises ValueError: If the metadata cannot supply the mapping.
    """
    values = _ordered_metadata_column(
        filtered_df, SingleDataMetadata.CONDITION, n_subjects, "CONDITION"
    )
    return [v if isinstance(v, str) else v.value for v in values]


def condition_index_mask(
    filtered_df,
    n_subjects: int,
    condition: ConditionVariants,
) -> np.ndarray:
    """Boolean mask selecting the subjects recorded under *condition*.

    Prefer this over slicing by position: it keeps downstream code correct regardless
    of how the subject axis happens to be ordered.

    :param filtered_df: The analyser's ``filtered_df`` metadata table.
    :param n_subjects: Number of subjects on the data's first axis.
    :param condition: Condition to select.
    :return: Boolean array of length *n_subjects*.
    :raises ValueError: If the metadata cannot supply the mapping.
    """
    conditions = subject_conditions(filtered_df, n_subjects)
    return np.asarray([c == condition.value for c in conditions], dtype=bool)


def participant_condition_labels(filtered_df, n_subjects: int) -> list[str]:
    """Label each concatenated subject index with participant *and* condition.

    In a pooled dataset every participant appears twice, so
    :func:`participant_labels` alone produces duplicate plot labels.

    :param filtered_df: The analyser's ``filtered_df`` metadata table.
    :param n_subjects: Number of subjects on the data's first axis.
    :return: ``n_subjects`` labels of the form ``031 Placebo``.
    :raises ValueError: If the metadata cannot supply the mapping.
    """
    participants = participant_labels(filtered_df, n_subjects)
    conditions = subject_conditions(filtered_df, n_subjects)
    return [f"{p} {c}" for p, c in zip(participants, conditions)]


def paired_subject_index(filtered_df, n_subjects: int) -> np.ndarray:
    """Map each subject index to the index of the same participant's other condition.

    Lets paired (within-subject) statistics index directly into the subject axis
    without re-deriving the pairing. In a
    :attr:`~src.definitions.fields.ConditionVariants.JOINED_SEPARATE` dataset every participant
    contributes exactly two recordings, so every entry is a valid partner index.

    :param filtered_df: The analyser's ``filtered_df`` metadata table.
    :param n_subjects: Number of subjects on the data's first axis.
    :return: Integer array of length *n_subjects*; entry *k* is the partner of subject
        *k*, or ``-1`` where the participant has no second recording.
    :raises ValueError: If the metadata cannot supply the mapping, or a participant
        appears more than twice.
    """
    participants = participant_labels(filtered_df, n_subjects)
    partners = np.full(n_subjects, -1, dtype=int)

    positions: dict[str, list[int]] = {}
    for index, participant in enumerate(participants):
        positions.setdefault(participant, []).append(index)

    for participant, indices in positions.items():
        if len(indices) > 2:
            raise ValueError(
                f"Participant {participant} appears {len(indices)} times on the "
                "subject axis; a paired dataset allows at most two recordings."
            )
        if len(indices) == 2:
            first, second = indices
            partners[first], partners[second] = second, first
    return partners


def analyzers_to_datasets(analyzers: dict) -> dict[str, AnalysisData]:
    """Convert loaded analysers to AnalysisData instances.

    Each dataset's ``metadata["participants"]`` names the participant of every row,
    which is how its wavelets are found in the per-subject store
    (:mod:`src.io.wavelet_store`). An analyser without participant metadata yields a
    dataset without the list; it can still be transformed, but not stored.
    """
    datasets = {}
    for label, analyzer in analyzers.items():
        ad = analyzer.to_analysis_data(label=label)
        try:
            ad.metadata["participants"] = participant_labels(
                getattr(analyzer, "filtered_df", None), ad.data.shape[0]
            )
        except ValueError as error:
            _logger.warning(f"[{label}] rows carry no participant ids: {error}")
        datasets[label] = ad
        _logger.info(f"[{label}] {ad}")
    return datasets


# ──────────────────────────────────────────────────────────────────────
# ISC workflow
# ──────────────────────────────────────────────────────────────────────


def run_isc_workflow(
    datasets: dict[str, AnalysisData],
    *,
    save_dir: Path,
    isc_threshold: float = 0.035,
    window_sec: float = 5.0,
    step_sec: float = 2.5,
) -> None:
    """Run the full ISC analysis and save figures.

    Steps:
    1. Data overview
    2. Broadband LOO-ISC — distribution plot
    3. Broadband sliding-window ISC — time-resolved plot & significant intervals
    4. Per-band LOO-ISC — distribution & bar-chart plots
    5. Per-band sliding-window ISC — time-resolved plots & significant intervals
    6. Band-overlap analysis — raster plot
    """
    save_dir.mkdir(parents=True, exist_ok=True)
    _logger.info(f"ISC figures will be saved to: {save_dir}")

    print_data_overview(datasets)
    _first_ad = next(iter(datasets.values()))

    # ── Broadband LOO-ISC ─────────────────────────────────────────
    _logger.info("=== Broadband LOO-ISC ===")
    loo_iscs = {}
    mean_loo_iscs = {}
    for label, ad in datasets.items():
        loo_isc, mean_loo_isc = compute_loo_isc(ad.data)
        loo_iscs[label] = loo_isc
        mean_loo_iscs[label] = mean_loo_isc
        _logger.info(
            f"[{label}]  loo_isc: {loo_isc.shape}   mean_loo_isc: {mean_loo_isc.shape}"
        )

    plot_loo_isc_distribution(
        mean_loo_iscs,
        ylabel=f"Number of {_first_ad.feature_axis_label.lower()}s",
        save_path=save_dir / "loo_isc_distribution.png",
    )

    # ── Broadband sliding-window ISC ──────────────────────────────
    _logger.info("=== Broadband Sliding-Window ISC ===")
    sw_results = {}
    for label, ad in datasets.items():
        sw_isc, sw_times = compute_sliding_window_isc(
            ad.data, window_sec=window_sec, step_sec=step_sec, sfreq=ad.sfreq
        )
        sw_results[label] = (sw_isc, sw_times)
        _logger.info(f"[{label}]  sw_isc: {sw_isc.shape}   sw_times: {sw_times.shape}")

    plot_sliding_window_isc(
        sw_results,
        isc_threshold=isc_threshold,
        feature_axis_label=f"{_first_ad.feature_axis_label} index",
        save_path=save_dir / "sliding_window_isc.png",
    )
    print_significant_intervals(sw_results, isc_threshold=isc_threshold)

    # ── Per-band LOO-ISC ──────────────────────────────────────────
    _logger.info("=== Per-Band LOO-ISC ===")
    band_iscs: dict = {}
    for label, ad in datasets.items():
        _logger.info(f"Computing band ISC for {label} …")
        band_iscs[label] = {}
        for band, (l_freq, h_freq) in FREQUENCY_BANDS.items():
            filtered = ad.filter_to_band(l_freq, h_freq)
            loo, mean_isc = compute_loo_isc(filtered.data)
            band_iscs[label][band] = (loo, mean_isc)
            _logger.info(
                f"  {band:6s}  loo_isc={loo.shape}  mean={mean_isc.mean():.4f}"
            )

    plot_band_isc_distributions(
        band_iscs,
        bands=FREQUENCY_BANDS,
        feature_axis_label=(f"Number of {_first_ad.feature_axis_label.lower()}s"),
        save_path=save_dir / "band_isc_distributions.png",
    )
    plot_band_mean_isc_bar(
        band_iscs,
        bands=FREQUENCY_BANDS,
        save_path=save_dir / "band_isc_mean_bar.png",
    )

    # ── Per-band sliding-window ISC ───────────────────────────────
    _logger.info("=== Per-Band Sliding-Window ISC ===")
    band_sw: dict = {}
    for label, ad in datasets.items():
        _logger.info(f"Computing band sliding-window ISC for {label} …")
        band_sw[label] = {}
        for band, (l_freq, h_freq) in FREQUENCY_BANDS.items():
            filtered = ad.filter_to_band(l_freq, h_freq)
            tc, times = compute_sliding_window_isc(
                filtered.data,
                window_sec=window_sec,
                step_sec=step_sec,
                sfreq=ad.sfreq,
            )
            band_sw[label][band] = (tc, times)
            _logger.info(f"  {band:6s}  isc_tc={tc.shape}  times={times.shape}")

    plot_band_sliding_window_isc(
        band_sw,
        bands=FREQUENCY_BANDS,
        isc_threshold=BAND_ISC_THRESHOLDS,
        feature_axis_label=_first_ad.feature_axis_label,
        save_path=save_dir / "band_sliding_window_isc.png",
    )
    print_band_significant_intervals(
        band_sw,
        bands=FREQUENCY_BANDS,
        band_thresholds=BAND_ISC_THRESHOLDS,
        default_threshold=isc_threshold,
    )

    # ── Band overlap ──────────────────────────────────────────────
    _logger.info("=== Band Overlap ===")
    plot_band_overlap(
        band_sw,
        bands=FREQUENCY_BANDS,
        band_thresholds=BAND_ISC_THRESHOLDS,
        broadband_sw=sw_results,
        broadband_threshold=isc_threshold,
        save_path=save_dir / "band_overlap.png",
    )

    _logger.info("ISC analysis complete.")


# ──────────────────────────────────────────────────────────────────────
# Wavelet workflow helpers
# ──────────────────────────────────────────────────────────────────────


def dataset_participants(ad: AnalysisData) -> list[str]:
    """The participant of every row of *ad*, as :func:`analyzers_to_datasets` records it.

    :raises ValueError: If *ad* names no participants, or one twice. The store holds
        one file per participant, so a pooled (joined) dataset cannot be stored as
        one: store each condition on its own and pool them afterwards
        (:func:`~scripts.notebook_helpers.load_joined_condition_wavelets`).
    """
    participants = ad.metadata.get("participants")
    if participants is None or len(participants) != ad.data.shape[0]:
        raise ValueError(
            f"[{ad.label}] the dataset does not name the participant of each of its "
            f"{ad.data.shape[0]} rows, so its wavelets cannot be stored or read per "
            "subject. Build it with analyzers_to_datasets."
        )
    duplicates = sorted({p for p in participants if list(participants).count(p) > 1})
    if duplicates:
        raise ValueError(
            f"[{ad.label}] participants {duplicates} appear more than once; store each "
            "condition on its own and pool them with load_joined_condition_wavelets."
        )
    return list(participants)


def _is_fragment(ad: AnalysisData) -> bool:
    """Whether *ad* was cut on its channel or time axis.

    A subject subset is not a fragment: each of its subjects is still whole.
    """
    original = ad.metadata.get("subset_of")
    return original is not None and tuple(original[1:]) != tuple(ad.data.shape[1:])


def _wavelet_output(
    data_4d: np.ndarray,
    ad: AnalysisData,
    freqs: np.ndarray,
    n_cycles: np.ndarray,
    representation: str,
    *,
    keep_frequency_dim: bool,
    reshape_frequency_dim: bool,
    source: Path | None,
) -> AnalysisData:
    """Wrap ``(subjects, channels, freqs, times)`` wavelets in the shape asked for.

    Power is averaged over frequency, phase circularly averaged, when the frequency
    axis is not kept; a kept axis is either reshaped out (4-D) or flattened into the
    feature axis channel-major, named ``<channel>@<freq>Hz``.
    """
    n_items, n_channels, n_freqs, n_samples = data_4d.shape
    channel_names = (
        list(ad.feature_names[:n_channels]) if ad.feature_names is not None else None
    )
    feature_names = channel_names
    if not keep_frequency_dim:
        data = (
            data_4d.mean(axis=2)
            if representation == "power"
            else circmean(data_4d, high=np.pi, low=-np.pi, axis=2)
        )
    elif reshape_frequency_dim:
        data = data_4d
    else:
        data = data_4d.reshape(n_items, n_channels * n_freqs, n_samples)
        if channel_names is not None:
            feature_names = [
                f"{name}@{freq:.1f}Hz" for name in channel_names for freq in freqs
            ]
    metadata = {
        **ad.metadata,
        "freqs": freqs,
        "n_cycles": n_cycles,
        "keep_frequency_dim": keep_frequency_dim,
    }
    if source is not None:
        metadata["loaded_from_wavelet_file"] = str(source)
    return AnalysisData(
        data=data,
        sfreq=ad.sfreq,
        representation=(
            DataRepresentation.WAVELET_PHASE
            if representation == "phase"
            else DataRepresentation.WAVELET_POWER
        ),
        label=(
            f"{ad.label} (wavelet {representation} {freqs[0]:.0f}-{freqs[-1]:.0f} Hz)"
        ),
        feature_names=feature_names,
        info=ad.info,
        metadata=metadata,
    )


def _load_stored_wavelets(
    ad: AnalysisData,
    directory: Path,
    representation: str,
    freqs: np.ndarray,
) -> tuple[np.ndarray, WaveletSet] | None:
    """Read *ad*'s subjects from the store at *ad*'s own extent; ``None`` on a miss.

    The extent is the dataset's: its participants, its first channels and its first
    samples, so a subset run reads only what it keeps.

    :raises ValueError: If the stored channels are not the dataset's.
    """
    participants = dataset_participants(ad)
    try:
        wavelet_set = find_wavelet_set(directory, representation, freqs)
    except FileNotFoundError:
        return None
    missing = wavelet_set.missing(participants)
    if missing:
        _logger.info(f"[{ad.label}] {missing} not stored yet; computing.")
        return None

    n_channels, n_times = ad.data.shape[1], ad.data.shape[2]
    if ad.feature_names is not None and (
        wavelet_set.channel_names[:n_channels] != list(ad.feature_names[:n_channels])
    ):
        raise ValueError(
            f"[{ad.label}] the stored wavelets in {directory} have a different channel "
            "axis than the dataset; they were built from other data."
        )
    stored_times = wavelet_set.open(participants[0]).shape[-1]
    if stored_times != n_times and not _is_fragment(ad):
        _logger.warning(
            f"[{ad.label}] stored wavelets have {stored_times} samples, the dataset "
            f"{n_times}; reading {min(stored_times, n_times)}."
        )
    data = load_wavelet_subjects(
        wavelet_set,
        participants,
        n_channels=n_channels,
        n_times=min(stored_times, n_times),
    )
    _logger.info(f"[{ad.label}] read {data.shape} from {directory}")
    return data, wavelet_set


def _compute_wavelets(
    ad: AnalysisData,
    label: str,
    representation: str,
    freqs: np.ndarray,
    directory: Path | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Transform *ad* one subject at a time, storing each subject under *directory*.

    A dataset cut on its channel or time axis is transformed but not stored: its
    arrays are fragments, and under a participant's name they would replace the
    whole array a later full run expects to find.

    :return: ``(subjects, channels, freqs, times)`` float32 and the ``n_cycles`` used.
    """
    store = directory is not None and not _is_fragment(ad)
    if directory is not None and not store:
        _logger.warning(
            f"[{label}] the dataset is cut on its channel or time axis; its wavelets "
            "are computed in memory and not stored."
        )
    participants = dataset_participants(ad) if store else None
    if store and ad.feature_names is None:
        raise ValueError(f"[{label}] wavelets cannot be stored without channel names.")

    transform = to_wavelet_power if representation == "power" else to_wavelet_phase
    n_items, n_channels, n_samples = ad.data.shape
    out = np.empty((n_items, n_channels, len(freqs), n_samples), np.float32)
    n_cycles = np.asarray(freqs, dtype=float) / 2.0
    for row in range(n_items):
        single = AnalysisData(
            data=ad.data[row : row + 1],
            sfreq=ad.sfreq,
            representation=ad.representation,
            label=ad.label,
            feature_names=ad.feature_names,
        )
        transformed = transform(single, freqs, keep_frequency_dim=True)
        n_cycles = np.asarray(transformed.metadata["n_cycles"], dtype=float)
        out[row] = transformed.data[0].reshape(n_channels, len(freqs), n_samples)
        if store:
            write_wavelet_subject(
                directory,
                participants[row],
                out[row],
                label=label,
                representation=representation,
                freqs=freqs,
                n_cycles=n_cycles,
                sfreq=ad.sfreq,
                channel_names=ad.feature_names,
            )
        _logger.info(f"[{label}] subject {row + 1}/{n_items} transformed")
    return out, n_cycles


def wavelet_transform(
    datasets: dict[str, AnalysisData],
    freqs: np.ndarray,
    representation: str = "power",
    *,
    keep_frequency_dim: bool = False,
    reshape_frequency_dim: bool = False,
    wavelet_dir: Path | None = None,
    reuse_wavelets: bool = False,
) -> dict[str, AnalysisData]:
    """Apply a wavelet *representation* to every dataset, through the per-subject store.

    With *wavelet_dir* (the experiment's ``wavelets`` root), each dataset's subjects
    live under ``<wavelet_dir>/<label>/`` — see :mod:`src.io.wavelet_store`. With
    *reuse_wavelets*, a dataset whose subjects are all stored is read back at its own
    extent and nothing is computed; otherwise every subject is transformed and stored.

    :param datasets: Source :class:`AnalysisData` objects keyed by label. Storing or
        reading needs ``metadata["participants"]`` (:func:`analyzers_to_datasets`).
    :param freqs: Morlet frequencies (Hz).
    :param representation: ``"power"`` or ``"phase"``.
    :param keep_frequency_dim: Keep frequency dimension instead of averaging it.
    :param reshape_frequency_dim: When ``keep_frequency_dim`` is true, return
        ``(n_items, n_features, n_freqs, n_samples)`` instead of flattening.
    :param wavelet_dir: The experiment's wavelet root, or ``None`` to neither read nor
        store.
    :param reuse_wavelets: Read stored subjects instead of recomputing them.
    :returns: New dict of transformed datasets with the same keys, float32.
    """
    if representation not in REPRESENTATIONS:
        raise ValueError(
            f"Only 'power' and 'phase' wavelet representations are supported, got "
            f"{representation!r}"
        )
    if reshape_frequency_dim and not keep_frequency_dim:
        raise ValueError("reshape_frequency_dim=True requires keep_frequency_dim=True.")

    transformed: dict[str, AnalysisData] = {}
    for label, ad in datasets.items():
        directory = (
            None if wavelet_dir is None else Path(wavelet_dir) / safe_label(label)
        )
        stored = (
            _load_stored_wavelets(ad, directory, representation, freqs)
            if directory is not None and reuse_wavelets
            else None
        )
        if stored is not None:
            data_4d, wavelet_set = stored
            n_cycles, source = wavelet_set.n_cycles, directory
        else:
            data_4d, n_cycles = _compute_wavelets(
                ad, label, representation, freqs, directory
            )
            source = None
        transformed[label] = _wavelet_output(
            data_4d,
            ad,
            np.asarray(freqs, dtype=float),
            n_cycles,
            representation,
            keep_frequency_dim=keep_frequency_dim,
            reshape_frequency_dim=reshape_frequency_dim,
            source=source,
        )
    return transformed


def assemble_condition_track_wavelets(
    analyzer: "EEGSummarizedAnalyzer",
    music_type: MusicTypeVariants,
    freqs: np.ndarray,
    representation: str,
    wavelet_dir: Path,
) -> AnalysisData:
    """Assemble ``JoinedTracks`` wavelets from the per-condition stores, in memory.

    There is deliberately **no** ``JoinedTracks`` store on disk. Since the alignment is
    fitted once over every recording of both conditions, the two per-condition stores
    already share a time base and carry the same stimuli, so the joined dataset is just
    a selection plus a concatenation — cheap enough to redo per run. Only participants
    recorded under both conditions are read.

    Each track is z-scored on its own before concatenation. Both segments then have
    mean 0 and unit variance per ``(subject, channel, frequency)``, so the pooled
    series does too, which makes a downstream
    :func:`~src.analysis.wavelet_ica.zscore_by_time` an exact identity — every existing
    consumer works on this unchanged.

    :param analyzer: A ``JOINED_TRACKS`` analyser, used for the participant cohorts.
    :param music_type: Music type, needed to derive the per-condition labels.
    :param freqs: Morlet frequencies (Hz).
    :param representation: ``"power"`` or ``"phase"``.
    :param wavelet_dir: The experiment's wavelet root.
    :return: The concatenated 4-D ``(n_pairs, n_channels, n_freqs, n_times)`` dataset.
    :raises FileNotFoundError: If a per-condition store is missing. Build it first by
        running the same workflow for that single condition.
    """
    from src.analysis.condition_tracks import concatenate_condition_tracks

    joined_label = f"{ConditionVariants.JOINED_TRACKS.value}_{music_type.value}"
    cohorts = {c: _condition_participants(analyzer, c) for c in REAL_CONDITIONS}
    paired = [
        p for p in cohorts[REAL_CONDITIONS[0]] if all(p in cohorts[c] for c in cohorts)
    ]

    tracks: dict[ConditionVariants, AnalysisData] = {}
    for condition in REAL_CONDITIONS:
        label = f"{condition.value}_{music_type.value}"
        try:
            wavelet_set = find_wavelet_set(
                Path(wavelet_dir) / safe_label(label), representation, freqs
            )
        except FileNotFoundError as error:
            raise FileNotFoundError(
                f"The {label} wavelets are missing, so the {joined_label} dataset "
                f"cannot be assembled. Run the same workflow with --condition "
                f"{condition.value} first."
            ) from error
        _logger.info(f"[{joined_label}] reading {label} for {len(paired)} pair(s) …")
        tracks[condition] = AnalysisData(
            data=load_wavelet_subjects(wavelet_set, paired),
            sfreq=wavelet_set.sfreq,
            representation=(
                DataRepresentation.WAVELET_PHASE
                if representation == "phase"
                else DataRepresentation.WAVELET_POWER
            ),
            label=label,
            feature_names=wavelet_set.channel_names,
            metadata={"freqs": wavelet_set.freqs, "n_cycles": wavelet_set.n_cycles},
        )

    paired_tracks = concatenate_condition_tracks(
        tracks,
        {condition: paired for condition in REAL_CONDITIONS},
        conditions=REAL_CONDITIONS,
        zscore_mode="per_condition",
        label=joined_label,
    )
    _logger.info(
        f"[{joined_label}] assembled {paired_tracks.n_pairs} pair(s): "
        f"{paired_tracks.data.data.shape}, segments {paired_tracks.segment_lengths}."
    )
    return paired_tracks.data


def _condition_participants(
    analyzer: "EEGSummarizedAnalyzer",
    condition: ConditionVariants,
) -> list[str]:
    """Participant labels of one condition's cohort under the analyser's exclusions.

    :param analyzer: A ``JOINED_TRACKS`` analyser, used for the dataset metadata,
        music types and exclusion categories.
    :param condition: Condition whose cohort is wanted.
    :return: Participant labels, in the cohort's metadata order.
    """
    from src.filtering.dataset_filter import DatasetFilter

    frame = DatasetFilter.filter_dataset_by_all_categories(
        analyzer.dataset_handler.dataset_metadata,
        analyzer.dataset_handler.excluded_participants_metadata,
        analyzer.music_types,
        [condition],
        analyzer.exclusion_categories,
    )
    return [participant_label(pid) for pid in frame[SingleDataMetadata.PARTICIPANT_ID]]


def _check_plan_against_concatenated(
    label: str, plan: ResampledPlan, analyzer: EEGSummarizedAnalyzer
) -> None:
    """Refuse a store whose trials would not sit at the concatenated array's onsets.

    Every reader cuts the store at the concatenated array's onsets file, so the two
    must describe one time base: the same onsets, the same length.

    :raises ValueError: If the onsets or the length differ.
    """
    onsets = getattr(analyzer, "stimulus_onsets", None)
    if onsets is not None and not np.array_equal(
        np.asarray(onsets), plan.aligned_onset_samples
    ):
        raise ValueError(
            f"[{label}] the concatenated array's stimulus onsets differ from the "
            "alignment plan's; the onsets file predates the plan-derived onsets. "
            "Rebuild the concatenated arrays (--process_and_save) first."
        )
    data = getattr(analyzer, "data", None)
    if data is not None and data.shape[-1] != plan.total_length:
        raise ValueError(
            f"[{label}] the store would be {plan.total_length} samples long but the "
            f"concatenated array is {data.shape[-1]}; they are not on one time base."
        )


def _refuse_stale_subjects(
    label: str,
    wavelet_set: WaveletSet,
    stored: Sequence[str],
    expected_length: int | None,
) -> None:
    """Refuse stored subjects whose time axis is not the concatenated array's.

    Stored subjects are reused, never recomputed, so a store cut on another
    alignment would otherwise survive every re-run unnoticed.

    :raises ValueError: If any stored subject has a different length.
    """
    if expected_length is None:
        return
    lengths = {p: wavelet_set.open(p).shape[-1] for p in stored}
    stale = {p: n for p, n in lengths.items() if n != expected_length}
    if stale:
        raise ValueError(
            f"[{label}] stored subject(s) {stale} do not have the concatenated "
            f"array's {expected_length} samples: they were cut on another alignment. "
            f"Remove {wavelet_set.directory} and re-run."
        )


def precompute_pre_alignment_wavelet_cache(
    analyzers: dict[str, "EEGSummarizedAnalyzer"],
    freqs: np.ndarray,
    representations: list[str],
    wavelet_dir: Path,
    resample_freq: float = 250.0,
    n_jobs: int = -1,
) -> None:
    """Store per-subject wavelets computed from continuous ``RAW_AFTER_ICA`` data.

    For stimulus-based experiments (ASSR), computing wavelets on the
    stimulus-spliced ``RAW_CROPPED`` signal introduces edge artifacts at every
    splice point.  This function loads each subject's full, unspliced
    ``RAW_AFTER_ICA`` recording, computes the wavelet transform on the
    continuous signal, then trims the wavelet time axis to the aligned segments
    using :func:`~src.preprocessing.stimulus_alignment.apply_keep_segments_to_array`
    — reproducing the same splice that ``align_raws`` would apply, but after
    the transform instead of before.

    Each subject is written to the per-subject store
    (:func:`~src.io.wavelet_store.write_wavelet_subject`) as soon as it is
    transformed, so downstream steps reuse it via ``--reuse_wavelets``, and a run
    that stops part-way resumes at the first subject not yet stored.

    :param analyzers: Loaded :class:`~src.analysis.summary.EEGSummarizedAnalyzer`
        instances keyed by label (e.g. ``"Placebo_ASSR"``). Each must have a
        registered stimulus label (e.g. ASSR).
    :param freqs: Morlet wavelet frequencies (Hz).
    :param representations: Wavelet representations to compute and store;
        ``"power"`` and/or ``"phase"``.
    :param wavelet_dir: The experiment's wavelet root.
    :param resample_freq: Target sampling frequency in Hz (default 250).
    :param n_jobs: Parallel jobs for resampling (``-1`` = all CPUs).
    """
    n_cycles = np.asarray(freqs, dtype=float) / 2.0

    for label, analyzer in analyzers.items():
        directory = Path(wavelet_dir) / safe_label(label)
        # load_pre_alignment_data returns the recordings in the analyser's metadata
        # order, so the participants are read off that same table.
        participants = [
            participant_label(pid)
            for pid in analyzer.filtered_df[SingleDataMetadata.PARTICIPANT_ID]
        ]
        data = getattr(analyzer, "data", None)
        expected_length = None if data is None else int(data.shape[-1])

        for representation in representations:
            try:
                wavelet_set = find_wavelet_set(directory, representation, freqs)
            except FileNotFoundError:
                pending = list(participants)
            else:
                pending = wavelet_set.missing(participants)
                _refuse_stale_subjects(
                    label,
                    wavelet_set,
                    [p for p in participants if p not in pending],
                    expected_length,
                )
            if not pending:
                _logger.info(
                    f"[{label}] all {len(participants)} subject(s) already stored "
                    f"({representation}); skipping."
                )
                continue

            _logger.info(
                f"[{label}] Pre-alignment wavelet ({representation}) for {pending}: "
                "loading RAW_AFTER_ICA per subject …"
            )
            # `segments` is indexed by this analyser's selection; `plan` covers the
            # whole alignment cohort, so its own keep_segments must not be zipped
            # with `arrays`.
            arrays, segments, plan, info = analyzer.load_pre_alignment_data(
                resample_freq=resample_freq,
                n_jobs=n_jobs,
            )
            _check_plan_against_concatenated(label, plan, analyzer)
            if len(arrays) != len(participants):
                raise ValueError(
                    f"[{label}] {len(arrays)} recording(s) loaded for "
                    f"{len(participants)} participant(s) in the metadata."
                )
            ch_names = list(info["ch_names"]) if info is not None else None

            for participant, subj_arr, keep in zip(participants, arrays, segments):
                if participant not in pending:
                    continue
                _logger.info(
                    f"  [{label}] {participant} ({subj_arr.shape[-1]} samples) …"
                )
                ad_subj = AnalysisData(
                    data=subj_arr[np.newaxis].astype(float),
                    sfreq=resample_freq,
                    representation=DataRepresentation.TIME_DOMAIN,
                    label=label,
                    feature_names=ch_names,
                    info=info,
                )
                if representation == "power":
                    wd = to_wavelet_power(ad_subj, freqs, keep_frequency_dim=True)
                else:
                    wd = to_wavelet_phase(ad_subj, freqs, keep_frequency_dim=True)

                # wd.data: (1, n_ch*n_freqs, n_times_full) — trim the time axis.
                trimmed = apply_keep_segments_to_array(wd.data[0], keep)
                write_wavelet_subject(
                    directory,
                    participant,
                    trimmed.reshape(len(ch_names), len(freqs), -1),
                    label=label,
                    representation=representation,
                    freqs=freqs,
                    n_cycles=n_cycles,
                    sfreq=resample_freq,
                    channel_names=ch_names,
                )
            _logger.info(f"[{label}] stored pre-alignment wavelets ({representation}).")


# ──────────────────────────────────────────────────────────────────────
# Wavelet workflow
# ──────────────────────────────────────────────────────────────────────


def _broadband_wavelet_4d(
    ad: AnalysisData,
    label: str,
    *,
    representation: str,
    freqs: np.ndarray,
    wavelet_dir: Path | None,
    reuse_wavelets: bool,
    analyzer: "EEGSummarizedAnalyzer | None" = None,
) -> AnalysisData:
    """Return a 4D wavelet ``AnalysisData`` for ``ad``.

    Forces ``keep_frequency_dim=True`` and ``reshape_frequency_dim=True`` so
    callers can index the result as ``(n_subjects, n_channels, n_freqs, n_times)``
    for the notebook-parity broadband plots.

    :param analyzer: The analyser *ad* came from, when available. A
        :attr:`~src.definitions.fields.ConditionVariants.JOINED_TRACKS` dataset must
        have its cache assembled from the per-condition caches rather than transformed
        from its own spliced time-domain array, and this is how that is detected. Pass
        ``None`` for ordinary single-condition datasets.
    """
    if getattr(analyzer, "concatenates_condition_tracks", False):
        return assemble_condition_track_wavelets(
            analyzer, analyzer.music_types[0], freqs, representation, wavelet_dir
        )

    transformed = wavelet_transform(
        {label: ad},
        freqs,
        representation,
        keep_frequency_dim=True,
        reshape_frequency_dim=True,
        wavelet_dir=wavelet_dir,
        reuse_wavelets=reuse_wavelets,
    )
    return transformed[label]


def _wavelet_4d_to_3d(
    wd_4d: AnalysisData,
    *,
    representation: str,
    base_feature_names: list[str] | None,
) -> AnalysisData:
    """Reduce a 4D wavelet ``AnalysisData`` to 3D for ISC computation.

    Power → arithmetic mean across the frequency axis.
    Phase → circular mean across the frequency axis.
    """
    data_4d = wd_4d.data
    if data_4d.ndim != 4:
        raise ValueError(f"Expected 4D wavelet data, got shape {data_4d.shape}")
    if representation == "power":
        reduced = data_4d.mean(axis=2)
    else:
        reduced = circmean(data_4d, high=np.pi, low=-np.pi, axis=2)
    return AnalysisData(
        data=reduced,
        sfreq=wd_4d.sfreq,
        representation=wd_4d.representation,
        label=wd_4d.label,
        feature_names=base_feature_names,
        info=wd_4d.info,
        metadata={**wd_4d.metadata, "keep_frequency_dim": False},
    )


def _run_wavelet_workflow_for_label(
    ad: AnalysisData,
    label: str,
    *,
    representation: str,
    freqs: np.ndarray,
    save_dir: Path,
    selected_bands: dict[str, tuple[float, float]],
    selected_band_thresholds: dict[str, float],
    include_broadband: bool,
    wavelet_dir: Path | None,
    reuse_wavelets: bool,
    isc_threshold: float,
    window_sec: float,
    step_sec: float,
    window_fine_sec: float,
    window_large_sec: float,
    n_ch_subsample: int,
    info,
    cross_representation_wavelet_dir: Path | None,
) -> None:
    """Process a single ``(condition, music_type)`` label.

    Writes the canonical layout::

        <save_dir>/
            broadband/<analysis_type>/<filename>_<label>.png
            bands/<analysis_type>/<band>_<filename>_<label>.png
    """
    save_dir.mkdir(parents=True, exist_ok=True)
    _logger.info(f"=== Processing {label} → {save_dir} (rep={representation}) ===")

    bb_dir = save_dir / SpectrumTypeVariants.BROADBAND.value
    bands_dir = save_dir / SpectrumTypeVariants.BANDS.value

    # ── Broadband ────────────────────────────────────────────────
    bb_sw_for_overlap: tuple[np.ndarray, np.ndarray] | None = None
    band_mean_iscs_from_bb: dict[str, np.ndarray] = {}

    # Compute (or load) the broadband 4D wavelet tensor once. Both the
    # broadband stage and the per-band stage slice this same tensor along the
    # frequency axis — no separate per-band wavelet is computed or cached.
    wd_4d = _broadband_wavelet_4d(
        ad,
        label,
        representation=representation,
        freqs=freqs,
        wavelet_dir=wavelet_dir,
        reuse_wavelets=reuse_wavelets,
    )
    bb_4d_data = wd_4d.data  # (n_subj, n_ch, n_freqs, n_times)
    _logger.info(f"[{label}] broadband 4D shape: {bb_4d_data.shape}")

    if representation == "phase":
        # Phase is extracted and cached, never analysed. Everything below treats its
        # input as a linear quantity -- means, variances, Pearson and Spearman ISC --
        # and phase angles are circular, so none of it is meaningful on them. The
        # extraction is kept because a later analysis may want the cache.
        _logger.info(f"[{label}] phase extracted and cached; no analysis is run on it.")
        return

    if include_broadband:
        # Reduce to 3D for mean-variance and ISC plots.
        wd_3d = _wavelet_4d_to_3d(
            wd_4d,
            representation=representation,
            base_feature_names=ad.feature_names,
        )
        n_times_bb = wd_3d.data.shape[2]
        n_channels_bb = wd_3d.data.shape[1]
        sfreq_bb = wd_3d.sfreq

        # Channel subsampling for Spearman ISC
        if n_ch_subsample > 0 and n_ch_subsample < n_channels_bb:
            rng_bb = np.random.default_rng(42)
            ch_idx_bb = np.sort(
                rng_bb.choice(n_channels_bb, n_ch_subsample, replace=False)
            )
            data_sub_bb = wd_3d.data[:, ch_idx_bb, :]
            _logger.info(
                f"[{label}] Subsampling {n_ch_subsample}/{n_channels_bb} "
                "channels for Spearman (broadband)."
            )
        else:
            data_sub_bb = wd_3d.data
            ch_idx_bb = None

        # ── Broadband mean-variance (matching 01-raw-mean-variance-analysis) ──
        # Only meaningful for power; phase angles are circular and shouldn't be
        # passed through the linear intersubject-variance pipeline.
        if representation == "power":
            _logger.info(f"[{label}] Broadband mean-variance analysis …")
            bb_mv_dir_ts = bb_dir / "timeseries"
            bb_mv_dir_ts.mkdir(parents=True, exist_ok=True)
            bb_mv_dir_var = bb_dir / "variance"
            bb_mv_dir_var.mkdir(parents=True, exist_ok=True)
            bb_mv_dir_win = bb_dir / "windowed"
            bb_mv_dir_win.mkdir(parents=True, exist_ok=True)

            # Z-score per subject × channel along time to normalise amplitude
            # scale differences before computing intersubject variance (mirrors
            # the z-scoring in plot_intersubject_variance).
            bb_mean = wd_3d.data.mean(axis=2, keepdims=True)
            bb_std = wd_3d.data.std(axis=2, keepdims=True)
            bb_data_z = (wd_3d.data - bb_mean) / (bb_std + 1e-10)

            bb_stats = compute_intersubject_stats(bb_data_z)
            plot_timeseries(
                bb_stats,
                sfreq_bb,
                label,
                save_path=bb_mv_dir_ts / f"timeseries_{label}.png",
            )
            plot_variance_distribution(
                bb_stats["inter_var"],
                label,
                save_path=bb_mv_dir_var / f"variance_distribution_{label}.png",
            )
            df_wins_bb = compute_windowed_stats(
                bb_stats,
                n_times=n_times_bb,
                sfreq=sfreq_bb,
                window_sec=window_sec,
                step_sec=step_sec,
            )
            plot_windowed_analysis(
                bb_stats,
                df_wins_bb,
                sfreq_bb,
                label,
                window_sec,
                10.0,
                step_sec=step_sec,
                save_path_bar=bb_mv_dir_win / f"windowed_bar_{label}.png",
                save_path_overlay=bb_mv_dir_win / f"windowed_overlay_{label}.png",
            )

        # ── Broadband LOO-ISC and sliding-window ISC ──────────────
        # Pearson/Spearman ISC requires linear data; phase angles are circular
        # and are handled via the phase-specific workflow below (cos(circmean)).
        if representation == "power":
            _logger.info(f"[{label}] Broadband LOO-ISC distribution …")
            loo_3d, mean_loo_3d = compute_loo_isc(wd_3d.data)
            bb_loo_dir = bb_dir / "loo_isc"
            bb_loo_dir.mkdir(parents=True, exist_ok=True)
            plot_loo_isc_distribution(
                {label: mean_loo_3d},
                ylabel=f"Number of {wd_3d.feature_axis_label.lower()}s",
                save_path=bb_loo_dir / f"loo_isc_distribution_{label}.png",
            )

            _logger.info(f"[{label}] Broadband multi-scale sliding-window ISC …")
            step_fine = window_fine_sec / 2
            step_med = window_sec / 2
            step_large = window_large_sec / 2

            _logger.info(
                f"  Fine   ({window_fine_sec:.0f} s / {step_fine:.1f} s step) …"
            )
            sw_isc_fine, sw_times_fine = compute_sliding_window_isc(
                data_sub_bb, window_fine_sec, step_fine, sfreq_bb
            )
            _logger.info(f"  Medium ({window_sec:.0f} s / {step_med:.1f} s step) …")
            sw_isc_med, sw_times_med = compute_sliding_window_isc(
                data_sub_bb, window_sec, step_med, sfreq_bb
            )
            _logger.info(
                f"  Large  ({window_large_sec:.0f} s / {step_large:.1f} s step) …"
            )
            sw_isc_large, sw_times_large = compute_sliding_window_isc(
                data_sub_bb, window_large_sec, step_large, sfreq_bb
            )
            _logger.info(
                f"  Spearman medium ({window_sec:.0f} s / {step_med:.1f} s step) …"
            )
            sw_isc_spear, _ = compute_sliding_window_isc_spearman(
                data_sub_bb, window_sec, step_med, sfreq_bb
            )

            bb_sw_for_overlap = (sw_isc_med, sw_times_med)

            sw_dir_bb = bb_dir / "sliding_window"
            sw_dir_bb.mkdir(parents=True, exist_ok=True)
            plot_multiscale_sliding_window_isc(
                label,
                sw_isc_fine,
                sw_times_fine,
                sw_isc_med,
                sw_times_med,
                sw_isc_large,
                sw_times_large,
                sw_isc_spear,
                sfreq_bb,
                n_times_bb,
                window_fine_sec=window_fine_sec,
                window_med_sec=window_sec,
                window_large_sec=window_large_sec,
                isc_threshold=isc_threshold,
                n_ch_subsample=n_ch_subsample if ch_idx_bb is not None else None,
                save_path_bar=sw_dir_bb / f"sw_isc_bar_{label}.png",
                save_path_overlay=sw_dir_bb / f"sw_isc_overlay_{label}.png",
                save_path_comparison=sw_dir_bb
                / f"sw_isc_pearson_vs_spearman_{label}.png",
            )
            print_significant_intervals(
                {label: (sw_isc_med, sw_times_med)}, isc_threshold=isc_threshold
            )

        # ── Notebook-parity broadband plots ──
        if representation == "power":
            plot_spectral_profile(
                bb_4d_data,
                freqs,
                label=label,
                bands=selected_bands,
                save_path=bb_dir / "spectral_profile" / f"spectral_profile_{label}.png",
            )
            plot_tf_map(
                bb_4d_data,
                freqs,
                wd_4d.sfreq,
                label=label,
                save_path=bb_dir / "tf_map" / f"tf_map_{label}.png",
            )
            plot_band_power_timecourse(
                bb_4d_data,
                freqs,
                wd_4d.sfreq,
                label=label,
                bands=selected_bands,
                save_path=(bb_dir / "band_power_tc" / f"band_power_tc_{label}.png"),
            )
            plot_intersubject_variance(
                bb_4d_data,
                freqs,
                wd_4d.sfreq,
                label=label,
                bands=selected_bands,
                save_path=(
                    bb_dir
                    / "intersubject_variance"
                    / f"intersubject_variance_{label}.png"
                ),
            )

            # Per-band LOO-ISC computed from broadband 4D, used by bar /
            # distribution / topomap / power-phase-joint plots.
            for band, (lo, hi) in selected_bands.items():
                band_mask = (freqs >= lo) & (freqs <= hi)
                if not band_mask.any():
                    continue
                band_power_3d = bb_4d_data[:, :, band_mask, :].mean(axis=2)
                _, mean_loo_band = compute_loo_isc(band_power_3d)
                band_mean_iscs_from_bb[band] = mean_loo_band
                _logger.info(
                    f"[{label}] {band:6s} broadband-derived "
                    f"mean LOO-ISC = {mean_loo_band.mean():.4f}"
                )

            plot_wavelet_loo_isc_bar(
                band_mean_iscs_from_bb,
                label=label,
                save_path=(bb_dir / "wavelet_loo_isc" / f"wavelet_loo_isc_{label}.png"),
            )
            plot_wavelet_loo_isc_distributions(
                band_mean_iscs_from_bb,
                label=label,
                save_path=(
                    bb_dir
                    / "wavelet_loo_isc"
                    / f"wavelet_loo_isc_distributions_{label}.png"
                ),
            )
            plot_wavelet_topomap_isc(
                band_mean_iscs_from_bb,
                info,
                label=label,
                save_path=bb_dir / "topomap_isc" / f"topomap_isc_{label}.png",
            )
            plot_tf_isc(
                bb_4d_data,
                freqs,
                label=label,
                save_path=bb_dir / "tf_isc" / f"tf_isc_{label}.png",
            )
            plot_cross_frequency_coupling(
                bb_4d_data,
                freqs,
                label=label,
                bands=selected_bands,
                save_path=(
                    bb_dir / "cross_freq_coupling" / f"cross_freq_coupling_{label}.png"
                ),
            )

        # Keep wd_4d / bb_4d_data — the per-band stage slices them below.
        del wd_3d, data_sub_bb

    # ── Per-band wavelet mean-variance and ISC ───────────────────
    band_loo_iscs: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    band_sw_fine: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    band_sw_med: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    band_sw_large: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    band_sw_spearman_med: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    feature_axis_label: str | None = None

    band_mv_dir_ts = bands_dir / "timeseries"
    band_mv_dir_ts.mkdir(parents=True, exist_ok=True)
    band_mv_dir_var = bands_dir / "variance"
    band_mv_dir_var.mkdir(parents=True, exist_ok=True)
    band_mv_dir_win = bands_dir / "windowed"
    band_mv_dir_win.mkdir(parents=True, exist_ok=True)
    band_loo_dir = bands_dir / "loo_isc"
    band_loo_dir.mkdir(parents=True, exist_ok=True)

    for band, (l_freq, h_freq) in selected_bands.items():
        band_mask = (freqs >= l_freq) & (freqs <= h_freq)
        if not band_mask.any():
            _logger.warning(
                f"  [{label}] No broadband frequencies fall in {band} range "
                f"[{l_freq:.1f}, {h_freq:.1f}] Hz; skipping band."
            )
            continue
        _logger.info(
            f"  [{label}] band {band} ({l_freq:.1f}–{h_freq:.1f} Hz, "
            f"{int(band_mask.sum())} bins sliced from broadband)"
        )
        # Slice the broadband 4D tensor to this band, then reduce over the
        # frequency axis (mean for power, circular mean for phase). No separate
        # per-band wavelet is computed or cached.
        band_4d = AnalysisData(
            data=bb_4d_data[:, :, band_mask, :],
            sfreq=wd_4d.sfreq,
            representation=wd_4d.representation,
            label=wd_4d.label,
            feature_names=wd_4d.feature_names,
            info=wd_4d.info,
            metadata={**wd_4d.metadata, "freqs": freqs[band_mask]},
        )
        wd = _wavelet_4d_to_3d(
            band_4d,
            representation=representation,
            base_feature_names=ad.feature_names,
        )
        if feature_axis_label is None:
            feature_axis_label = wd.feature_axis_label

        # ── Per-band mean-variance (matching 01-raw-mean-variance-analysis) ──
        # Only meaningful for power; phase angles are circular and require
        # different normalisation.
        n_times_band = wd.data.shape[2]
        if representation == "power":
            _logger.info(f"  [{label}] {band} mean-variance analysis …")
            # Z-score per subject × channel along time (matches
            # plot_intersubject_variance in wavelet_plots.py).
            band_mean = wd.data.mean(axis=2, keepdims=True)
            band_std = wd.data.std(axis=2, keepdims=True)
            band_data_z = (wd.data - band_mean) / (band_std + 1e-10)
            band_stats = compute_intersubject_stats(band_data_z)
            plot_timeseries(
                band_stats,
                wd.sfreq,
                f"{label} / {band}",
                save_path=band_mv_dir_ts / f"{band}_timeseries_{label}.png",
            )
            plot_variance_distribution(
                band_stats["inter_var"],
                f"{label} / {band}",
                save_path=band_mv_dir_var / f"{band}_variance_distribution_{label}.png",
            )
            df_wins_band = compute_windowed_stats(
                band_stats,
                n_times=n_times_band,
                sfreq=wd.sfreq,
                window_sec=window_sec,
                step_sec=step_sec,
            )
            plot_windowed_analysis(
                band_stats,
                df_wins_band,
                wd.sfreq,
                f"{label} / {band}",
                window_sec,
                10.0,
                step_sec=step_sec,
                save_path_bar=band_mv_dir_win / f"{band}_windowed_bar_{label}.png",
                save_path_overlay=band_mv_dir_win
                / f"{band}_windowed_overlay_{label}.png",
            )

        # ── Per-band LOO-ISC distribution ──────────────────────────
        # For phase data use cos(circmean(phase)) to convert circular angles to
        # a linear-correlation-friendly representation (matching the pattern in
        # compute_phase_band_loo_iscs).
        _logger.info(f"  [{label}] {band} LOO-ISC …")
        if representation == "power":
            loo_data = wd.data
        else:
            loo_data = np.cos(wd.data)
        loo, mean_loo = compute_loo_isc(loo_data)
        plot_loo_isc_distribution(
            {f"{label} / {band}": mean_loo},
            ylabel=f"Number of {wd.feature_axis_label.lower()}s",
            save_path=band_loo_dir / f"{band}_loo_isc_distribution_{label}.png",
        )
        band_loo_iscs[band] = (loo, mean_loo)

        # ── Per-band multi-scale sliding-window ISC ────────────────
        # Pearson/Spearman ISC requires linear data; skip for phase.
        if representation == "power":
            n_ch_band = wd.data.shape[1]
            if n_ch_subsample > 0 and n_ch_subsample < n_ch_band:
                rng_band = np.random.default_rng(42)
                ch_idx_band = np.sort(
                    rng_band.choice(n_ch_band, n_ch_subsample, replace=False)
                )
                band_data_sub = wd.data[:, ch_idx_band, :]
            else:
                band_data_sub = wd.data
                ch_idx_band = None

            _logger.info(f"  [{label}] {band} multi-scale sliding-window ISC …")
            tc_fine, t_fine = compute_sliding_window_isc(
                band_data_sub, window_fine_sec, window_fine_sec / 2, wd.sfreq
            )
            tc_med, t_med = compute_sliding_window_isc(
                band_data_sub, window_sec, window_sec / 2, wd.sfreq
            )
            tc_large, t_large = compute_sliding_window_isc(
                band_data_sub, window_large_sec, window_large_sec / 2, wd.sfreq
            )
            tc_sp, _ = compute_sliding_window_isc_spearman(
                band_data_sub, window_sec, window_sec / 2, wd.sfreq
            )
            band_sw_fine[band] = (tc_fine, t_fine)
            band_sw_med[band] = (tc_med, t_med)
            band_sw_large[band] = (tc_large, t_large)
            band_sw_spearman_med[band] = (tc_sp, t_med)

        del band_4d, wd

    del wd_4d, bb_4d_data

    if not band_loo_iscs:
        raise ValueError(
            f"[{label}] No valid bands were processed; ensure at least one "
            "band from FREQUENCY_BANDS is selected."
        )

    # ── Per-label cross-band aggregate plots (live alongside per-band ones) ─
    feature_axis_label = feature_axis_label or "Channel"
    plot_band_isc_distributions(
        {label: band_loo_iscs},
        bands=selected_bands,
        feature_axis_label=f"Number of {feature_axis_label.lower()}s",
        save_path=(bands_dir / "loo_isc" / f"band_isc_distributions_{label}.png"),
    )
    plot_band_mean_isc_bar(
        {label: band_loo_iscs},
        bands=selected_bands,
        save_path=bands_dir / "loo_isc" / f"band_isc_mean_bar_{label}.png",
    )

    # Multi-scale sliding-window ISC per band (power only)
    if band_sw_med:
        sliding_window_dir = bands_dir / "sliding_window"
        sliding_window_dir.mkdir(parents=True, exist_ok=True)
        plot_band_multiscale_sliding_window_isc(
            label,
            band_sw_fine,
            band_sw_med,
            band_sw_large,
            band_sw_spearman_med,
            sfreq=ad.sfreq,
            n_times=ad.data.shape[2],
            window_fine_sec=window_fine_sec,
            window_med_sec=window_sec,
            window_large_sec=window_large_sec,
            band_thresholds=selected_band_thresholds,
            bands=selected_bands,
            n_ch_subsample=(
                n_ch_subsample
                if n_ch_subsample > 0 and n_ch_subsample < ad.data.shape[1]
                else None
            ),
            save_path_dir=sliding_window_dir,
        )
        print_band_significant_intervals(
            {label: band_sw_med},
            bands=selected_bands,
            band_thresholds=selected_band_thresholds,
            default_threshold=isc_threshold,
        )
        if bb_sw_for_overlap is not None:
            plot_band_overlap(
                {label: band_sw_med},
                bands=selected_bands,
                band_thresholds=selected_band_thresholds,
                broadband_sw={label: bb_sw_for_overlap},
                broadband_threshold=isc_threshold,
                save_path=(bands_dir / "band_overlap" / f"band_overlap_{label}.png"),
            )


def run_wavelet_workflow(
    datasets: dict[str, AnalysisData],
    analyzers: dict[str, "EEGSummarizedAnalyzer"],
    *,
    representation: str = "power",
    freqs: np.ndarray,
    save_dir: Path,
    bands: Sequence[str] | None = None,
    include_broadband: bool = True,
    wavelet_dir: Path | None = None,
    reuse_wavelets: bool = False,
    keep_frequency_dim: bool = False,
    reshape_frequency_dim: bool = False,
    isc_threshold: float = 0.035,
    window_sec: float = 5.0,
    step_sec: float = 2.5,
    window_fine_sec: float = 1.0,
    window_large_sec: float = 15.0,
    n_ch_subsample: int = 64,
    cross_representation_wavelet_dir: Path | None = None,
) -> None:
    """Run wavelet-domain ISC analyses and notebook-parity plots.

    Drives one workflow per ``(condition, music_type)`` label in *datasets*,
    writing all outputs under the canonical layout::

        <save_dir>/<label>/broadband/<analysis_type>/<filename>_<label>.png
        <save_dir>/<label>/bands/<analysis_type>/<band>_<filename>_<label>.png

    The broadband stage reproduces the figures from the exploratory wavelet
    notebooks (spectral profile, time–frequency map, per-band power time
    course, intersubject variance, wavelet LOO-ISC bar / distribution /
    topomap, time–frequency ISC, cross-frequency coupling, and — for the
    power workflow — an optional power vs. phase joint comparison).  It also
    runs the mean-variance analysis (matching the 01-raw-mean-variance-analysis
    conventions) and a multi-scale sliding-window ISC (fine / medium / large
    windows + per-channel heatmap).

    The per-band stage runs the same mean-variance and multi-scale ISC analyses
    for each canonical frequency band; bandpass filtering of wavelet data is
    explicitly avoided as it would be semantically incorrect on
    frequency-decomposed data.

    :param datasets: Time-domain :class:`AnalysisData` objects keyed by label
        (e.g. ``"Placebo_CLASSIC"``).
    :param analyzers: Loaded :class:`EEGSummarizedAnalyzer` instances keyed
        by the same label as *datasets*. Used only for the topomap MNE
        ``Info`` object — pass an empty dict to skip topomaps.
    :param representation: Wavelet representation; ``"power"`` or ``"phase"``.
    :param freqs: Morlet frequencies for the broadband analysis (Hz).
    :param save_dir: Root output directory. Per-label subdirectories are
        created automatically.
    :param bands: Optional subset of band names to run in per-band stage.
        Defaults to all keys from :data:`FREQUENCY_BANDS`.
    :param include_broadband: Whether to run the broadband stage.
    :param wavelet_dir: Optional directory holding persisted wavelet caches.
    :param reuse_wavelets: Reuse cached wavelets from *wavelet_dir* when
        available.
    :param keep_frequency_dim: Reserved for backwards compatibility — the
        broadband stage always uses 4D wavelet tensors internally; per-band
        ISC always reduces to 3D.
    :param reshape_frequency_dim: Must be ``False`` — the per-band ISC stage
        requires 3D arrays.
    :param isc_threshold: Broadband ISC significance threshold.
    :param window_sec: Medium sliding-window length in seconds (also used as
        the window for mean-variance windowed analysis).
    :param step_sec: Step size in seconds for the mean-variance windowed
        analysis.  The multi-scale ISC steps are automatically set to half
        of the respective window length (50 % overlap).
    :param window_fine_sec: Fine sliding-window length for multi-scale ISC.
    :param window_large_sec: Large sliding-window length for multi-scale ISC.
    :param n_ch_subsample: Number of channels randomly subsampled for Spearman
        ISC computation.  Set to ``0`` to use all channels (slower).
    :param cross_representation_wavelet_dir: For the wavelet-power workflow,
        the directory of cached *phase* wavelets used by the optional power
        vs. phase joint plot. Skipped silently when missing.
    :raises ValueError: If *representation* is not ``"power"`` or ``"phase"``,
        or *reshape_frequency_dim* is ``True``.
    """
    if representation not in ("power", "phase"):
        raise ValueError(
            f"representation must be 'power' or 'phase', got {representation!r}"
        )

    if reshape_frequency_dim:
        raise ValueError(
            "reshape_frequency_dim=True is not supported in run_wavelet_workflow. "
            "The ISC analysis functions require 3-D (n_items, n_features, n_samples) "
            "arrays and will break with 4-D wavelet tensors. "
            "Call wavelet_transform directly if you need a 4-D output."
        )

    # The keep_frequency_dim flag is preserved for CLI compatibility but is
    # not honoured here: the broadband stage internally toggles between 4D
    # (for notebook-parity plots) and 3D (for ISC) as needed, and the
    # per-band stage always operates on 3D data. Warn loudly if a caller
    # tries to override this.
    if keep_frequency_dim:
        _logger.info(
            "keep_frequency_dim=True is ignored by run_wavelet_workflow; "
            "broadband plots use 4D internally and per-band ISC uses 3D."
        )

    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    _logger.info(f"Wavelet {representation} figures root: {save_dir}")

    selected_band_names = list(FREQUENCY_BANDS.keys()) if bands is None else list(bands)
    selected_bands = {band: FREQUENCY_BANDS[band] for band in selected_band_names}
    selected_band_thresholds = {
        band: BAND_ISC_THRESHOLDS[band] for band in selected_band_names
    }

    for label, ad in datasets.items():
        analyzer = analyzers.get(label) if analyzers else None
        info = getattr(analyzer, "info", None) if analyzer is not None else None
        label_save_dir = save_dir / label

        _run_wavelet_workflow_for_label(
            ad,
            label,
            representation=representation,
            freqs=freqs,
            save_dir=label_save_dir,
            selected_bands=selected_bands,
            selected_band_thresholds=selected_band_thresholds,
            include_broadband=include_broadband,
            wavelet_dir=wavelet_dir,
            reuse_wavelets=reuse_wavelets,
            isc_threshold=isc_threshold,
            window_sec=window_sec,
            step_sec=step_sec,
            window_fine_sec=window_fine_sec,
            window_large_sec=window_large_sec,
            n_ch_subsample=n_ch_subsample,
            info=info,
            cross_representation_wavelet_dir=cross_representation_wavelet_dir,
        )

    _logger.info(f"Wavelet {representation} analysis complete.")


def add_subset_arguments(parser: argparse.ArgumentParser) -> None:
    """Add the three axis limits every stage uses to run notebook-sized.

    Named the same everywhere so one habit carries across stages, and applied through
    :func:`~src.analysis.data_representations.subset` so they mean the same thing.

    :param parser: Parser to extend.
    """
    group = parser.add_argument_group("notebook-sized runs")
    group.add_argument(
        "--n_subjects",
        type=int,
        default=None,
        help="Keep only the first N subjects. Default: all.",
    )
    group.add_argument(
        "--n_channels",
        type=int,
        default=None,
        help="Keep only the first N channels. Default: all. Note a spatial filter or "
        "electrode mask built for the full montage will not match a subset.",
    )
    group.add_argument(
        "--n_times",
        type=int,
        default=None,
        help="Keep only the first N time samples. Default: all.",
    )


def apply_subset(datasets: dict, args: argparse.Namespace) -> dict:
    """Apply ``--n_subjects/--n_channels/--n_times`` to every dataset.

    :param datasets: Mapping of dataset key to :class:`AnalysisData`.
    :param args: Parsed arguments carrying the three limits.
    :return: The same mapping with each entry subset; unchanged when no limit is set.
    """
    limits = {
        "n_items": getattr(args, "n_subjects", None),
        "n_features": getattr(args, "n_channels", None),
        "n_samples": getattr(args, "n_times", None),
    }
    if all(value is None for value in limits.values()):
        return datasets
    out = {key: data_subset(value, **limits) for key, value in datasets.items()}
    shapes = {key: value.data.shape for key, value in out.items()}
    _logger.info(f"subset to {limits} -> {shapes}")
    return out
