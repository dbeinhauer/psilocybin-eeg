from pathlib import Path

import numpy as np

from src.definitions.fields import (
    ConditionVariants,
    CoordinateSystems,
    ExperimentNames,
    MusicTypeVariants,
)


class AssrEpoch:
    """
    Stimulus-locked epoch geometry of the ASSR paradigm.

    Single source of truth for every onset-locked ASSR analysis, so the evoked
    epoch, the wavelet epoch and the onset-locked quality references all cut the
    same window. The stimulus is a 500 ms train; the epoch keeps a pre-onset
    baseline, then the stimulus and a post-stimulus interval, so a response
    outlasting the stimulus is still visible.

    The window is set HERE and nowhere else: :attr:`PRE_ONSET_S` is also the
    continuous data the stimulus alignment keeps before every onset (its
    ``keep_tail_sec``), so changing it re-cuts every product from ``RAW_CROPPED``
    onwards (re-run the stimulus alignment and the wavelet store; the coarse crop
    keeps 0.5 s before the first onset, which bounds it).

    The baseline is fixed; the post-onset span is :attr:`POST_ONSET_S` at most and
    otherwise whatever the shortest inter-onset gap leaves after the baseline
    (:meth:`post_onset_samples`), so no two epochs overlap and none crosses a splice.
    On the ASSR data (shortest aligned gap 1.247 s) that leaves ~0.947 s, so the
    0.9 s span always fits. A gap that leaves less than the stimulus itself is
    refused. The post-onset span is read at analysis time only: changing it needs no
    re-alignment, only the analyses re-run.
    """

    PRE_ONSET_S = 0.3  # Baseline kept before each onset (negative time).
    STIMULUS_DURATION_S = 0.5  # Length of the stimulus train itself.
    # Longest interval kept after stimulus offset; shortened to fit the gap.
    POST_STIMULUS_S = 0.4
    POST_ONSET_S = STIMULUS_DURATION_S + POST_STIMULUS_S  # Longest post-onset span.

    # FALLBACK offset added to a stimulus marker annotation (``fam+``) to obtain
    # the acoustic onset of the train, used only for recordings absent from the
    # per-recording calibration. Negative: the marker LAGS the sound, so every
    # window above is defined relative to ``marker_time + offset``, not to the
    # marker itself.
    #
    # The offset is NOT a property of the paradigm — it is a per-recording
    # file-format artefact. The EDF header stores the recording start only to the
    # nearest whole second, so annotations come back late by the sub-second
    # remainder, which differs per recording (measured range 372-455 ms over all
    # 38 ASSR recordings). The exact per-recording values are calibrated against
    # the ``.evt`` exports by ``scripts/run_stimulus_shift_calibration.py`` and
    # stored in ``config/participant_mappings/<experiment>_time_shift.csv``; the
    # pipeline reads them through
    # :func:`~src.preprocessing.stimulus_alignment.resolve_stimulus_marker`.
    # See ``notebooks/00-preprocessing/assr_annotation_discrepancy.ipynb``.
    #
    # This value is the median of those measurements, i.e. the best single guess
    # for a recording that has no calibration entry. It is a stopgap: a recording
    # relying on it is still mis-timed by up to ~50 ms (> 2 cycles at 40 Hz).
    #
    # Changing this value, or the calibration CSV, re-times every onset-locked
    # ASSR analysis and invalidates EVERY product on disk from the coarse crop
    # onwards. Regenerate, in this order: RAW_BEFORE_ICA / RAW_AFTER_ICA (i.e.
    # re-run preprocessing), RAW_CROPPED, the concatenated array with its
    # ``.stimulus_onsets.npy``, and the wavelet cache.
    #
    # Preprocessing is included on purpose, and this is easy to get wrong: the
    # stimulus-aware coarse crop
    # (:func:`~src.preprocessing.stimulus_alignment.coarse_crop_to_stimulus_span`)
    # trims around the *offset-adjusted* onsets, so its bounds — and hence the
    # lead-in every later stage inherits — depend on this value. Reusing
    # recordings cropped under a different offset silently shortens the
    # pre-stimulus baseline: ``StimulusAligner`` takes ``pre_target`` as the group
    # minimum, so one under-cropped recording shortens it for everyone, and the
    # result can fall below :attr:`PRE_ONSET_S` without any error being raised.
    MARKER_ONSET_OFFSET_S = -0.4245

    @staticmethod
    def pre_onset_samples(sfreq: float) -> int:
        """
        Pre-onset baseline length in samples.

        :param sfreq: Sampling frequency in Hz.
        :return: Number of samples kept before each onset.
        """
        return int(round(AssrEpoch.PRE_ONSET_S * sfreq))

    @staticmethod
    def post_onset_samples(sfreq: float, min_gap: int | None = None) -> int:
        """
        Post-onset epoch length in samples, capped so epochs never overlap.

        :param sfreq: Sampling frequency in Hz.
        :param min_gap: Shortest inter-onset gap in samples. When given, the
            post-onset span is capped at what the gap leaves after the baseline, so
            the whole epoch (pre + post) fits inside it.
        :return: Number of samples kept after each onset.
        :raises ValueError: If *min_gap* is not positive, or leaves less than the
            stimulus after the baseline.
        """
        post = int(round(AssrEpoch.POST_ONSET_S * sfreq))
        if min_gap is not None:
            if min_gap <= 0:
                raise ValueError(f"min_gap must be positive; got {min_gap}.")
            room = int(min_gap) - AssrEpoch.pre_onset_samples(sfreq)
            stimulus = int(round(AssrEpoch.STIMULUS_DURATION_S * sfreq))
            if room < stimulus:
                raise ValueError(
                    f"The shortest inter-onset gap of {min_gap} samples "
                    f"({min_gap / sfreq:.3f} s) leaves {room} samples after the "
                    f"{AssrEpoch.PRE_ONSET_S} s baseline, less than the "
                    f"{AssrEpoch.STIMULUS_DURATION_S} s stimulus: the epochs would "
                    "overlap. Shorten AssrEpoch.PRE_ONSET_S."
                )
            post = min(post, room)
        return post

    @staticmethod
    def stimulus_mask(epoch_times: np.ndarray) -> np.ndarray:
        """
        Boolean mask selecting the stimulus interval of an epoch.

        Restricting to the driven interval matters for steady-state measures: the
        post-onset window outlasts the 500 ms stimulus by silence, which dilutes any
        stimulus-locked estimate computed over the whole post-onset window.

        :param epoch_times: ``(win,)`` epoch times in seconds, ``0`` at onset.
        :return: Boolean ``(win,)`` mask, true for ``0 <= t < stimulus end``.
        """
        times = np.asarray(epoch_times, dtype=float)
        return (times >= 0.0) & (times < AssrEpoch.STIMULUS_DURATION_S)


class ProjectPaths:
    """
    Unified project paths used across all experiment (mainly for data handling).
    """

    PROJECT_ROOT = Path(__file__).parent.parent.parent.resolve()  # Root of the project.
    CONFIG_DIR = (
        PROJECT_ROOT / "config"
    )  # Directory for checked-in configuration files.
    DATA_DIR = PROJECT_ROOT / "data"  # Directory where all data is stored.
    COORDINATES_DIR = CONFIG_DIR / "coordinates"  # Directory for all coordinate files.
    RAW_DATA_DIR = DATA_DIR / "raw"  # Directory for all raw data files.
    EVENTS_DIR = (
        DATA_DIR / "events"
    )  # Root of the stimulus event files, one subdirectory per experiment (`get_events_dir`): `assr/` holds the recording-native `.evt` exports (microsecond event times in the acquisition software's own time base; one file per recording, same stem as the raw file), `psilo_music/` the hand-labelled music events (`get_music_labels_path`).
    MUSIC_ANNOTATION_SOURCE_DIR_NAME = "original_music_annotation"  # Subdirectory of the psilo_music events directory holding the labellers' original spreadsheets, which `scripts/run_music_labels_export.py` turns into the label CSVs.
    MUSIC_ANNOTATION_SOURCE_FILENAMES = {
        MusicTypeVariants.CLASSICAL: "Timing Boyce with baseline.xlsx",
        MusicTypeVariants.PSYTRANCE: "Timing Prasense with baseline.xlsx",
    }  # Music type -> its original spreadsheet (column A: time in ms, column B: label).
    MUSIC_EVENTS_SUFFIX = ".music_events.csv"  # Filename suffix for the music events placed on a label's time base, saved next to its concatenated array (same prefix as the array).
    INTERIM_DATA_DIR = (
        DATA_DIR / "interim"
    )  # Directory for intermediate products (before ICA, etc.).
    PROCESSED_DATA_DIR = (
        DATA_DIR / "processed"
    )  # Directory for all processed data files.
    PARTICIPANT_MAPPING_DIR = (
        CONFIG_DIR / "participant_mappings"
    )  # Directory for participant mapping csv files.
    EXCLUDED_ELECTRODES_DIR = (
        CONFIG_DIR / "excluded_electrodes"
    )  # Directory where excluded electrodes from processing are stored (we want to typically omit the boundary electrodes).
    ASSR_ELECTRODES_DIR = (
        CONFIG_DIR / "assr_electrodes"
    )  # Directory holding the per-coordinate-system lists of electrodes to KEEP for the ASSR baseline check (the standard fronto-central selection the 40 Hz response is read from). Same one-column `electrode_name` CSV format as EXCLUDED_ELECTRODES_DIR, but an include-list rather than an exclude-list — see `src.io.loading.assr_electrode_mask`.
    EXCLUDED_ICS_FILENAME_MAPPING = "excluded_ics_mapping.csv"  # Filename where the mapping of all ICs selected for exclusion are stored alongside with their category.
    STIMULUS_ONSETS_SUFFIX = ".stimulus_onsets.npy"  # Filename suffix for the stimulus-onset sample positions saved next to a concatenated data array (same prefix as the array).
    SEGMENT_BOUNDARIES_SUFFIX = ".segment_boundaries.npy"  # Filename suffix for the per-condition time-axis segment edges of a JOINED_TRACKS array (same prefix as the array). Lets the reverse per-condition split be reconstructed from disk alone.
    IVA_RESULTS_DIR_NAME = "iva_results"  # Subdirectory name, under an experiment's processed-data directory, holding the stored IVA component products (one sub-subdirectory per condition). See `src.io.iva_store`.
    MARKER_SHIFT_MAPPING_SUFFIX = "_time_shift.csv"  # Filename suffix, appended to the experiment name, of the per-recording stimulus-marker shift mapping in `PARTICIPANT_MAPPING_DIR`.
    PLOTS_PATH = PROJECT_ROOT / "plots"  # Path to all project plots.
    NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"  # Path to all project notebooks.
    EXCLUDED_PARTICIPANTS_DIR = (
        DATA_DIR / "excluded_participants"
    )  # Directory where excluded participants from processing are stored (typically due to bad data quality).

    @staticmethod
    def get_events_dir(experiment_name: ExperimentNames) -> Path:
        """The experiment's stimulus event files, ``data/events/<experiment>/``."""
        return ProjectPaths.EVENTS_DIR / experiment_name.value

    @staticmethod
    def get_music_labels_path(music_type: MusicTypeVariants) -> Path:
        """
        The hand-labelled events of one piece, ``events_<MusicType>.csv``.

        Two columns, as extracted from the labellers' spreadsheets
        (:meth:`get_music_annotation_source_path`) by
        ``scripts/run_music_labels_export.py``: ``time_ms`` (the event time in ms on
        the audio file's own clock) and ``label`` (the label text). Read by
        :func:`src.preprocessing.music_labels.load_music_labels`.
        """
        return (
            ProjectPaths.get_events_dir(ExperimentNames.PSILO_MUSIC)
            / f"events_{music_type.value}.csv"
        )

    @staticmethod
    def get_music_annotation_source_path(music_type: MusicTypeVariants) -> Path:
        """The labellers' original spreadsheet of one piece."""
        return (
            ProjectPaths.get_events_dir(ExperimentNames.PSILO_MUSIC)
            / ProjectPaths.MUSIC_ANNOTATION_SOURCE_DIR_NAME
            / ProjectPaths.MUSIC_ANNOTATION_SOURCE_FILENAMES[music_type]
        )

    @staticmethod
    def get_experiment_data_dir(
        experiment_name: ExperimentNames, is_processed: bool = True
    ) -> tuple[Path, Path]:
        """
        Get path to directory containing dataset and to a CSV file containing mapping of
        the participant keys.

        :param experiment_name: Value of the `ExperimentNames` field equals to experiment
        data directory name.
        :param is_processed: If `True`, get path to processed data directory, else to unprocessed data (raw dataset).
        :return: Returns tuple containing path to data directory and path to participant
        mapping CSV file.
        """

        root_data_dir = (
            ProjectPaths.PROCESSED_DATA_DIR
            if is_processed
            else ProjectPaths.RAW_DATA_DIR
        )
        experiment_name_str = experiment_name.value
        data_dir = root_data_dir / experiment_name_str
        participant_mapping_path = (
            ProjectPaths.PARTICIPANT_MAPPING_DIR / f"{experiment_name_str}.csv"
        )

        return data_dir, participant_mapping_path

    @staticmethod
    def get_marker_shift_mapping_path(experiment_name: ExperimentNames) -> Path:
        """
        Get path to the per-recording stimulus-marker shift mapping of an experiment.

        The file is written by ``scripts/run_stimulus_shift_calibration.py`` and
        read by
        :func:`~src.preprocessing.stimulus_alignment.resolve_stimulus_marker`. It
        need not exist — an experiment without one falls back to the registered
        constant offset.

        :param experiment_name: Experiment whose mapping is requested.
        :return: Path to the mapping CSV.
        """
        return ProjectPaths.PARTICIPANT_MAPPING_DIR / (
            experiment_name.value + ProjectPaths.MARKER_SHIFT_MAPPING_SUFFIX
        )

    @staticmethod
    def get_iva_results_dir(
        experiment_name: ExperimentNames,
        condition: ConditionVariants | None = None,
        processed_data_dir: Path | None = None,
    ) -> Path:
        """
        Get path to the stored IVA component products of an experiment.

        The store is split by condition one level down because a condition is the
        coarsest thing a decomposition is *of*: a run never mixes conditions except
        through the virtual :attr:`~src.definitions.fields.ConditionVariants.JOINED_SEPARATE`
        and :attr:`~src.definitions.fields.ConditionVariants.JOINED_TRACKS` labels,
        which are themselves conditions here and get their own subdirectory.

        :param experiment_name: Experiment whose store is requested.
        :param condition: Condition subdirectory to append. ``None`` returns the
            store root, which is what to glob over when the condition is unknown.
        :param processed_data_dir: Processed-data root to resolve against. ``None``
            uses :attr:`PROCESSED_DATA_DIR`; pass a different root to redirect a
            whole store (a scratch directory, another filesystem).
        :return: Path to the store directory. Not created here — the writer
            (:func:`~src.io.iva_store.save_iva_components`) creates it.
        """
        root = (
            ProjectPaths.PROCESSED_DATA_DIR
            if processed_data_dir is None
            else Path(processed_data_dir)
        )
        store_root = root / experiment_name.value / ProjectPaths.IVA_RESULTS_DIR_NAME
        return store_root if condition is None else store_root / condition.value

    @staticmethod
    def analysis_plots_dir(
        stage: str,
        label: str,
        *,
        spectrum: str | None = None,
        analysis_type: str | None = None,
        n_pca: int | None = None,
        root: Path | None = None,
    ) -> Path:
        """The canonical output directory for one analysis run's figures.

        Every stage writes here, so a reader can find a figure without knowing which
        script produced it::

            plots/{stage}/{label}/{spectrum}/{analysis_type}/pca_{n}/

        The trailing levels are optional and are simply omitted by a stage that has no
        such dimension -- a run with no PCA step has no ``pca_`` level -- but the order
        never changes, and nothing is written directly into an existing level.

        :param stage: Numbered stage directory, e.g. ``"06-iva-condition-comparison"``.
        :param label: Dataset label, e.g. ``"JoinedSeparate_ASSR"`` or ``"Placebo_CLASSIC"``.
        :param spectrum: ``"broadband"`` or ``"bands"``; omitted when not applicable.
        :param analysis_type: What was run, e.g. ``"assr_snr_grid"``.
        :param n_pca: Component count, when the run has one.
        :param root: Plot root; ``None`` uses the project's ``plots/``.
        :return: The directory, which is not created.
        """
        path = (ProjectPaths.PLOTS_PATH if root is None else Path(root)) / stage / label
        for level in (spectrum, analysis_type):
            if level:
                path = path / level
        if n_pca is not None:
            path = path / f"pca_{n_pca}"
        return path

    @staticmethod
    def get_experiment_interim_dir(experiment_name: ExperimentNames) -> Path:
        """
        Get path to the interim data directory for the given experiment.

        Interim data includes intermediate products such as data before ICA,
        ICA components, and IC probabilities.

        :param experiment_name: Value of the `ExperimentNames` field equals to experiment
        data directory name.
        :return: Path to interim data directory for the experiment.
        """
        return ProjectPaths.INTERIM_DATA_DIR / experiment_name.value

    @staticmethod
    def get_coordinates_file_path(
        coordinate_system: CoordinateSystems,
    ) -> tuple[Path, Path]:
        """
        Get path to coordinate file based on the coordinate system.

        :param coordinate_system: Value of the `CoordinateSystems` enum.
        :return: Tuple of the path to the coordinate file and path to excluded electrodes for the analysis.
        """
        coordinates_filename = f"{coordinate_system.value}.sfp"
        excluded_electrodes_filename = f"{coordinate_system.value}.csv"
        return (
            ProjectPaths.COORDINATES_DIR / coordinates_filename,
            ProjectPaths.EXCLUDED_ELECTRODES_DIR / excluded_electrodes_filename,
        )

    @staticmethod
    def get_assr_electrodes_file_path(
        coordinate_system: CoordinateSystems,
    ) -> Path:
        """
        Get path to the ASSR electrode include-list for a coordinate system.

        The counterpart of the excluded-electrode list returned by
        :meth:`get_coordinates_file_path`, in the same one-column
        ``electrode_name`` CSV format — but read as a list of electrodes to
        **keep** for the ASSR baseline check, not to drop.

        Not every coordinate system has a list: only the ones an ASSR check has
        been defined for. The file is not read here, so a missing one surfaces
        when it is loaded (see :func:`src.io.loading.load_assr_electrodes`).

        :param coordinate_system: Value of the `CoordinateSystems` enum.
        :return: Path to the ASSR electrode include-list CSV.
        """
        return ProjectPaths.ASSR_ELECTRODES_DIR / f"{coordinate_system.value}.csv"
