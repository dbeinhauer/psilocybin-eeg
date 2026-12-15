"""
This module contains the top-level orchestration for the EEG preprocessing
pipeline (current DatasetHandler preprocessing).
"""

from typing import Any, Mapping, Sequence
from pathlib import Path

import numpy as np
import pandas as pd
import mne

from src.definitions.constants import AssrEpoch, ProjectPaths
from src.definitions.fields import (
    REAL_CONDITIONS,
    ChannelTypes,
    ConditionVariants,
    ExperimentNames,
    CoordinateSystems,
    MusicTypeVariants,
    SingleDataMetadata,
    PreprocessedDataVariants,
    RAW_DATA_VARIANTS,
    ICLabelComponentsClasses,
    ExcludedICsMetadata,
    ExclusionCategories,
)
from src.definitions.mappings import RAW_CHANNEL_NAMES
from src.io.parsing import DatasetParser
from src.io.loading import (
    load_data_file,
    get_preprocessing_results_path,
    load_electrode_name_list,
)
from src.io.saving import save_data_file
from src.preprocessing.channel_prep import (
    load_coordinates_file,
    add_coordinates_montage,
    exclude_selected_channels,
    crop_start_and_end_of_dataseries,
)
from src.preprocessing.filtering import (
    apply_filters_to_data,
    apply_ransac_filter,
    interpolate_bad_channels,
    detect_bad_epochs,
)
from src.preprocessing.ica import (
    get_ic_labeling_probabilities,
    apply_ica_component_filtering,
)
from src.preprocessing.time_alignment import TimeAligner, TAGObject
from src.preprocessing.music_labels import MUSIC_MARGIN_S, locate_music
from src.preprocessing.stimulus_alignment import (
    StimulusAligner,
    StimulusMarker,
    align_raws,
    coarse_crop_to_stimulus_span,
    crop_around_span,
    DEFAULT_STIMULUS_LABEL,
    resolve_stimulus_marker,
)
from src.filtering.dataset_filter import DatasetFilter
from src.visualization.preprocessing_plots import DatasetPlotter
from src.utils.logging_config import LoggerMixin


class DatasetPreprocessor(LoggerMixin):
    """
    Handles EEG data preprocessing including channel renaming, montage application,
    filtering, bad channel interpolation, ICA decomposition, and artifact component removal.

    Delegates to focused modules in src.preprocessing (channel_prep, filtering, ica).
    """

    def __init__(
        self,
        coordinates_file_path: Path,
        excluded_coordinates_path: Path,
        stimulus_marker: StimulusMarker | None = None,
        coarse_crop_trim_sec: float = 10.0,
        coarse_crop_min_keep_sec: float = 0.5,
        music_type_of: Mapping[str, MusicTypeVariants] | None = None,
        music_margin_sec: float = MUSIC_MARGIN_S,
    ):
        """
        Initialize the preprocessor with electrode coordinate and exclusion information.

        :param coordinates_file_path: Path to the SFP montage file with electrode positions.
        :param excluded_coordinates_path: Path to CSV listing electrodes to exclude (e.g. boundary electrodes).
        :param stimulus_marker: If set, the recording is coarsely cropped around the
            span of these stimulus annotations instead of using the fixed start/end
            crop. Keeps the data continuous for filtering/ICA while never dropping a
            stimulus. Its ``onset_offset_s`` re-times the markers onto the true
            stimulus onsets (see
            :class:`~src.preprocessing.stimulus_alignment.StimulusMarker`).
        :param coarse_crop_trim_sec: Maximum amount trimmed from each end of the
            recording during the stimulus-aware or music-aware coarse crop.
        :param coarse_crop_min_keep_sec: Minimum data kept before the first and after
            the last onset during the stimulus-aware coarse crop.
        :param music_type_of: Filename -> music type of the music recordings. A
            recording listed here is cropped around its music, located from its TAG
            channel (:func:`~src.preprocessing.music_labels.locate_music`).
        :param music_margin_sec: Minimum non-music time kept before and after the music
            during the music-aware coarse crop.
        """
        self.montage = load_coordinates_file(coordinates_file_path)
        # List of all electrodes that we want to exclude. Read through the shared
        # electrode-list reader, which the ASSR include-lists also use, so the two
        # list formats cannot drift apart.
        self.electrodes_to_exclude: list[str] = load_electrode_name_list(
            excluded_coordinates_path
        )
        self.stimulus_marker = stimulus_marker
        self.coarse_crop_trim_sec = coarse_crop_trim_sec
        self.coarse_crop_min_keep_sec = coarse_crop_min_keep_sec
        self.music_type_of = dict(music_type_of or {})
        self.music_margin_sec = music_margin_sec

    def _data_preparation(
        self, data: mne.io.Raw, filename: str | None = None
    ) -> tuple[mne.io.Raw, mne.io.Raw]:
        """
        Do first preparation of the raw data.

        Namely it adds the electrode coordinates, excludes the electrodes
        that has problematic placement, crops first and last 10 seconds of
        the data series (typically noisy).

        :param data: Data to be processed.
        :param filename: Name of the file *data* came from, used to resolve this
            recording's marker→onset offset for the stimulus-aware crop.
        :return: Returns tuple of prepared data splitted on EEG and rest of channels.
        """
        prepared_data = self._coarse_crop(
            exclude_selected_channels(
                add_coordinates_montage(data, self.montage, logger=self.logger),
                self.electrodes_to_exclude,
                logger=self.logger,
            ),
            filename,
        )

        eeg_data = prepared_data.copy().pick_types(eeg=True)
        aux_data = prepared_data.copy().pick_types(eeg=False, ecg=True, stim=True)

        return eeg_data, aux_data

    def _coarse_crop(self, data: mne.io.Raw, filename: str | None = None) -> mne.io.Raw:
        """
        Coarsely trim the noisy recording lead-in/lead-out.

        For experiments with stimulus annotations (``self.stimulus_marker`` set) the
        recording is cropped to the stimulus span plus a margin, so no stimulus is
        lost to a blind fixed crop. A music recording (in ``self.music_type_of``) is
        trimmed the same way around its music, keeping ``music_margin_sec`` of
        non-music time on each side. Otherwise the fixed start/end crop is used.

        :param data: Data to trim.
        :param filename: Name of the file *data* came from. The marker→onset offset
            is per recording, and the crop is planned around the *true* onsets, so
            without it a recording is trimmed against another one's calibration.
        :return: Coarsely cropped data (still continuous, no splicing).
        """
        if self.stimulus_marker is not None:
            return coarse_crop_to_stimulus_span(
                data,
                stimulus_label=self.stimulus_marker.label,
                trim_sec=self.coarse_crop_trim_sec,
                min_keep_sec=self.coarse_crop_min_keep_sec,
                onset_offset_s=self.stimulus_marker.onset_offset_for(filename),
                logger=self.logger,
            )
        music_type = self.music_type_of.get(filename)
        if music_type is not None:
            return self._crop_around_music(data, music_type, filename)
        return crop_start_and_end_of_dataseries(data, logger=self.logger)

    def _crop_around_music(
        self, data: mne.io.Raw, music_type: MusicTypeVariants, filename: str
    ) -> mne.io.Raw:
        sfreq = data.info["sfreq"]
        tag = data.get_data(picks=[RAW_CHANNEL_NAMES[ChannelTypes.TAG]])[0]
        location = locate_music(tag, sfreq, music_type)
        if min(location.pre_s, location.post_s) < self.music_margin_sec:
            # Kept whole on that side; the time alignment refuses it until it is
            # excluded as INCOMPLETE_MUSIC.
            self.logger.warning(
                f"{filename}: only {location.pre_s:.2f} s before / "
                f"{location.post_s:.2f} s after the music, less than the "
                f"{self.music_margin_sec} s margin."
            )
        return crop_around_span(
            data,
            int(round(location.start_s * sfreq)),
            int(round(location.end_s * sfreq)),
            trim_sec=self.coarse_crop_trim_sec,
            min_keep_sec=self.music_margin_sec,
            what=f"the {music_type.value} music",
            logger=self.logger,
        )

    def _filter_data(self, eeg_data: mne.io.Raw) -> mne.io.Raw:
        """
        Applies notch and FIR filters to remove the line noise, and
        applies Ransac algorithm to detect badchannels.

        :param eeg_data: EEG data to do the preprocessing on.
        :return: Returns filtered EEG data.
        """
        return apply_ransac_filter(
            apply_filters_to_data(eeg_data, logger=self.logger),
            logger=self.logger,
        )

    def initial_preprocessing_and_bad_channel_interpolation(
        self, data: mne.io.Raw, filename: str | None = None
    ) -> tuple[mne.io.Raw, mne.io.Raw]:
        """
        Run initial preprocessing steps (electrode naming,
        time trimming, electrodes exclusion, line noise filtering, bad
        channel interpolation).

        :param data: Raw EEG data series from one measurement.
        :param filename: Name of the file *data* came from, used to resolve this
            recording's marker→onset offset for the stimulus-aware crop.
        :return: Tuple of preprocessed data with interpolated bad channels and rest of channels (other than EEG).
        """
        self.logger.info(
            "Starting initial data preprocessing and interpolation of the bad channels."
        )
        # Prepare the data for preprocessing.
        eeg_data, aux_data = self._data_preparation(data, filename)
        # Filter, interpolate the bad channels by using average reference and annotate bad epochs.
        eeg_data = detect_bad_epochs(
            interpolate_bad_channels(self._filter_data(eeg_data), logger=self.logger)
        )
        return eeg_data, aux_data

    def apply_ica_component_filtering(
        self,
        interpolated_data: mne.io.Raw,
    ) -> tuple[mne.io.Raw, mne.preprocessing.ICA, np.ndarray]:
        """
        Runs ICA and then executes ICLabel tool to predict probabilities
        of the several artifacts in each component, excludes the artifact
        components and returns the filtered signal.

        :param interpolated_data: Already preprocessed and interpolated data without artifacts.
        :return: Returns tuple of processed data series by applying ICLabeling, ICAs with
        marked artifact ICs and array of probabilities of each IC artifact class.
        """
        return apply_ica_component_filtering(interpolated_data, logger=self.logger)


class DatasetHandler(LoggerMixin):
    """
    Main orchestrator for EEG dataset operations including parsing, preprocessing,
    filtering, time alignment, and plotting.

    This class ties together all sub-components (DatasetParser, DatasetPreprocessor,
    DatasetFilter, TimeAligner, DatasetPlotter) and provides high-level methods
    for the full preprocessing workflow.
    """

    def __init__(
        self,
        experiment_name: ExperimentNames,
        coordinate_system: CoordinateSystems,
        edge_trim_sec: float = 10.0,
        music_margin_sec: float = MUSIC_MARGIN_S,
    ):
        """
        Initialize the DatasetHandler with experiment configuration.

        :param experiment_name: Which experiment dataset to use (e.g. ExperimentNames.PSILO_MUSIC).
        :param coordinate_system: Electrode coordinate system for montage loading.
        :param edge_trim_sec: Maximum time the preprocessing trims from each end of a
            recording; less where the stimulus (ASSR onsets, the music) needs it.
        :param music_margin_sec: Minimum non-music time a music recording keeps
            before and after its music through that trim.
        """
        self.experiment_name = experiment_name
        (
            self.raw_data_dir,  # Raw data directory
            self.participant_map_path,  # Path to CSV mapping for each experiment (Placebo/Psilocybin)
            self.processed_data_dir,  # Output directory for the processed data
            self.interim_data_dir,  # Output directory for intermediate products
            self.coordinates_path,  # Path to electrode coordinates file
            self.excluded_electrodes_path,  # Path to CSV list of excluded electrodes.
            self.excluded_participants_path,  # Path to CSV list of excluded participants.
        ) = self._init_dataset_paths(experiment_name, coordinate_system)

        self.dataset_parser = DatasetParser(experiment_name, self.participant_map_path)
        self.dataset_metadata = self.dataset_parser.parse_dataset_filenames(
            self.raw_data_dir
        )
        # Music recordings are trimmed around their music, located from the TAG.
        music_type_of = (
            dict(
                zip(
                    self.dataset_metadata[SingleDataMetadata.FILENAME],
                    self.dataset_metadata[SingleDataMetadata.MUSIC_TYPE],
                )
            )
            if experiment_name == ExperimentNames.PSILO_MUSIC
            else None
        )
        self.dataset_preprocessor = DatasetPreprocessor(
            self.coordinates_path,
            self.excluded_electrodes_path,
            stimulus_marker=resolve_stimulus_marker(experiment_name),
            coarse_crop_trim_sec=edge_trim_sec,
            music_type_of=music_type_of,
            music_margin_sec=music_margin_sec,
        )
        self.dataset_excluded_ics_metadata = self._init_excluded_ics_metadata()
        self.excluded_participants_metadata = pd.read_csv(
            self.excluded_participants_path,
            sep=";",
            dtype=str,
        )

    def _init_dataset_paths(
        self, experiment_name: ExperimentNames, coordinate_system: CoordinateSystems
    ) -> tuple[Path, Path, Path, Path, Path, Path, Path]:
        """
        Initializes paths to working dataset.

        :param experiment_name: Variant of the experiment to process.
        :param coordinate_system: Variant of the coordinate system file we want to load.
        :return: Returns tuple of path to raw dataset directory, path to each participant
        experiment CSV mapping, path to directory where the processed results should be stored,
        path to the interim data directory, path to the file where the coordinates of the
        electrodes are stored, and path where the electrodes selected for exclusion are stored
        (due problematic position in head).
        """
        raw_data_dir, participant_map_path = ProjectPaths.get_experiment_data_dir(
            experiment_name, is_processed=False
        )
        processed_data_dir, _ = ProjectPaths.get_experiment_data_dir(
            experiment_name, is_processed=True
        )
        interim_data_dir = ProjectPaths.get_experiment_interim_dir(experiment_name)
        coordinates_path, excluded_electrodes_path = (
            ProjectPaths.get_coordinates_file_path(coordinate_system)
        )
        excluded_participants_path = (
            ProjectPaths.EXCLUDED_PARTICIPANTS_DIR / f"{experiment_name.value}.csv"
        )

        return (
            raw_data_dir,
            participant_map_path,
            processed_data_dir,
            interim_data_dir,
            coordinates_path,
            excluded_electrodes_path,
            excluded_participants_path,
        )

    def _get_excluded_ics_mapping_path(self) -> Path:
        """
        :return: Returns path to excluded ICs mapping CSV file.
        """
        return (
            self.processed_data_dir
            / PreprocessedDataVariants.RAW_EXCLUDED_IC.value
            / ProjectPaths.EXCLUDED_ICS_FILENAME_MAPPING
        )

    def _init_excluded_ics_metadata(self) -> pd.DataFrame:
        """
        Initializes metadata dataframe where info about the excluded ICs should be stored.

        :return: Returns already extracted ICs metadata dataframe from csv file (if already processed.),
        otherwise prepared dataframe for filling in the information.
        """
        excluded_ics_path = self._get_excluded_ics_mapping_path()
        if excluded_ics_path.exists():
            return pd.read_csv(excluded_ics_path)
        return pd.DataFrame(
            columns=[column_name.value for column_name in ExcludedICsMetadata]
        )

    @staticmethod
    def get_excluded_ic_filename(
        filename: str, ic_id: int, ic_category: ICLabelComponentsClasses
    ) -> str:
        """
        Creates filename for excluded ICs. New filename is in format:
            `{old_filename_prefix}_IC-{ic_id}_{ic_category.value()}.{old_suffix}`

        NOTE: The suffix stays the same as original due to compatibility reasons.
        The suffix will be appropriately changed while storing the object.

        :param filename: Filename of original data file (original raw data filename from metadata).
        :param ic_id: ID of the IC.
        :param ic_category: Category where the IC was put after IC labelling.
        :return: Returns new prepared filename.
        """
        filename_parts = filename.split(".")
        ic_postfix = f"_IC-{ic_id}_{ic_category.value}"
        return filename_parts[0] + ic_postfix

    def load_data_file(
        self,
        data_filename: str,
        is_processed: bool = False,
        processed_data_type: PreprocessedDataVariants = PreprocessedDataVariants.RAW_AFTER_ICA,
        preload=True,
    ) -> mne.io.Raw | np.ndarray:
        """
        Loads one EEG sequence (one data example).

        :param data_filename: Name of the file containing the wanted data.
        :param is_processed: Flag whether the data to load is already processed or not
        (from where we want to load the data).
        :param processed_data_type: Type of the processed file to load
        :param preload: Whether to preload data into memory.
        :return: Returns loaded data in the Raw data type.
        """
        return load_data_file(
            self.raw_data_dir,
            self.processed_data_dir,
            data_filename,
            is_processed=is_processed,
            processed_data_type=processed_data_type,
            preload=preload,
            interim_data_dir=self.interim_data_dir,
        )

    def get_preprocessing_results_path(
        self, filename, data_type: PreprocessedDataVariants
    ) -> Path:
        """
        Gets the path to a specified processing results.

        :param filename: Name of the experiment file.
        :param data_type: Type of the processed data.
        :return: Returns path to the specified processing results.
        """
        return get_preprocessing_results_path(
            self.processed_data_dir,
            filename,
            data_type,
            interim_data_dir=self.interim_data_dir,
        )

    def save_data_file(
        self,
        data: mne.io.Raw | mne.preprocessing.ICA | np.ndarray,
        filename: str,
        data_type: PreprocessedDataVariants,
    ):
        """
        Stores the selected data after preprocessing.

        :param data: Data to be stored.
        :param filename: Name of the file where the data should be stored (the path is computed
        based on the data type and default parameters.)
        :param data_type: Type of the data to be processed.
        """
        save_data_file(
            data,
            self.processed_data_dir,
            filename,
            data_type,
            logger=self.logger,
            interim_data_dir=self.interim_data_dir,
        )

    def process_one_file(self, filename: str, save_processing_info: bool):
        """
        Processes one raw EEG data series file.

        First names channels, removes not wanted channels, trims start and end time intervals,
        filters line noise, interpolates bad channels (while using Ransac for detection), and runs
        ICA labeling and filters components marked as (eye, heart, or muscle).

        :param filename: Name of the file to process.
        :param save_processing_info: Flag whether we want to store intermediate processing results
        (for analysis of the preprocessing performance).
        """

        self.logger.info(f"Processing file: {filename}")
        # Get preprocessed data with interpolated bad channels.
        interpolated_data, aux_data = (
            self.dataset_preprocessor.initial_preprocessing_and_bad_channel_interpolation(
                self.load_data_file(filename, is_processed=False), filename
            )
        )

        # Filename base without the suffix.
        filename_base = filename.split(".")[0]
        if save_processing_info:
            # Save data before running IC labeling.
            self.save_data_file(
                interpolated_data.copy().add_channels(
                    [aux_data.copy()], force_update_info=True
                ),
                filename_base,
                data_type=PreprocessedDataVariants.RAW_BEFORE_ICA,
            )

        # ICA component labeling and filtering.
        ic_reduced_data, ica_components, ic_probabilities = (
            self.dataset_preprocessor.apply_ica_component_filtering(interpolated_data)
        )

        ic_reduced_data.add_channels([aux_data], force_update_info=True)

        # Store final processed data.
        self.save_data_file(
            ic_reduced_data, filename_base, PreprocessedDataVariants.RAW_AFTER_ICA
        )
        if save_processing_info:
            # Save found ICA components and its probabilities to belong to selected classes.
            self.save_data_file(
                ica_components,
                filename_base,
                data_type=PreprocessedDataVariants.ICA_COMPONENTS,
            )
            self.save_data_file(
                ic_probabilities,
                filename_base,
                data_type=PreprocessedDataVariants.IC_PROBABILITIES,
            )

    def preprocess_all_dataset(self, save_processing_info: bool = True):
        """
        Runs preprocessing steps for all edf files in dataset.

        :param save_processing_info: Flag whether we want to store intermediate processing results
        (for analysis of the preprocessing performance).
        """
        for i, row in self.dataset_metadata.iterrows():
            filename = row[SingleDataMetadata.FILENAME]
            self.process_one_file(filename, save_processing_info)

    def get_one_original_filename_ic_metadata(
        self, filename: str
    ) -> list[dict[str, Any]]:
        """
        From the ICAs retrieves all excluded ICs, its labels and component numbers.

        :param filename: Filename of the original raw data we are interested in excluded ICs.
        :return: Returns list of rows containing metadata regarding ICs for one original data file.
        """
        self.logger.info(
            f"Start generating time series of excluded ICs from file: {filename}"
        )

        # ICAs of the dataseries.
        data_icas = self.load_data_file(
            filename,
            is_processed=True,
            processed_data_type=PreprocessedDataVariants.ICA_COMPONENTS,
        )
        ics_probabilities = get_ic_labeling_probabilities(
            self.load_data_file(
                filename,
                is_processed=True,
                processed_data_type=PreprocessedDataVariants.IC_PROBABILITIES,
            )
        )

        # List of rows for excluded ICs metadata pd.Dataframe.
        excluded_ics_per_data = []

        # Get ID of the IC and its category, exclude all ICs from the signal and store the series.
        ic_exclusion_map = self.dataset_parser.get_ic_exclusion_map(data_icas)
        for ic_id, ic_category in ic_exclusion_map.items():
            # Exclude all ICs with exception of `ic_id`.
            excluded_ics_per_data.append(
                {
                    ExcludedICsMetadata.ORIGINAL_FILENAME.value: filename,
                    ExcludedICsMetadata.IC_ID.value: ic_id,
                    ExcludedICsMetadata.IC_CATEGORY.value: ic_category.value,
                    ExcludedICsMetadata.TOTAL_ICS.value: data_icas.n_components_,
                    ExcludedICsMetadata.MAIN_PROBABILITY.value: ics_probabilities[
                        ic_category
                    ][ic_id],
                }
            )

        return excluded_ics_per_data

    def extract_all_excluded_ic_metadata(
        self,
    ):
        """
        Extracts all metadata for extracted ICs and stores them
        to `self.dataset_excluded_ics_metadata` DataFrame.
        """
        self.logger.info("Generating excluded ICs time series.")
        excluded_ics_rows = []
        for i, row in self.dataset_metadata.iterrows():
            excluded_ics_rows += self.get_one_original_filename_ic_metadata(
                row[SingleDataMetadata.FILENAME]
            )
        self.logger.info("All excluded ICs time series generated.")

        # Create excluded ICs metadata pandas dataframe and store them into CSV file.
        self.logger.info("Storing excluded ICs metadata to CSV file")
        self.dataset_excluded_ics_metadata = pd.DataFrame(excluded_ics_rows)
        csv_path = self._get_excluded_ics_mapping_path()
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        self.dataset_excluded_ics_metadata.to_csv(csv_path)

    def plot_all_one_variant(self, plot_variant: str = "power_spectrum"):
        """
        Plot all dataset Raw dataseries object using MNE plotting functionalities from `compute_psd` base.

        :param plot_variant: Which plot we want to create. Either "power_spectrum", or "topomap".
        """
        self.logger.info(f"Plotting {plot_variant} for all dataset.")
        for i, row in self.dataset_metadata.iterrows():
            # Iterate through all data from the provided dataset.
            original_filename = row[SingleDataMetadata.FILENAME]
            self.logger.info(f"Plotting original file: {original_filename}")

            for data_variant in RAW_DATA_VARIANTS:
                if data_variant == PreprocessedDataVariants.RAW_CROPPED:
                    # Do not plot cropped raw data, because it usually does not exist
                    # and does not differ that much from after ICA variant.
                    continue
                # Plot all Raw data variants.
                self.logger.info(f"Plotting variant: {data_variant.value}")
                if data_variant != PreprocessedDataVariants.RAW_EXCLUDED_IC:
                    # Plot Raw data that are not belonging to excluded ICs.
                    raw_data = self.load_data_file(
                        original_filename,
                        is_processed=True,
                        processed_data_type=data_variant,
                    )
                    DatasetPlotter.plot_raw_dataseries(
                        raw_data,
                        save_fig=original_filename.split(".")[0],
                        plot_variant=plot_variant,
                        variant_name=data_variant,
                        experiment_name=self.experiment_name.value,
                    )
                else:
                    if plot_variant == "power_spectrum":
                        continue
                    # Plot all excluded ICs raw data.
                    excluded_metadata = self.dataset_excluded_ics_metadata[
                        self.dataset_excluded_ics_metadata[
                            ExcludedICsMetadata.ORIGINAL_FILENAME.value
                        ]
                        == original_filename
                    ]
                    for j, excluded_row in excluded_metadata.iterrows():
                        # Plot each excluded IC dataseries.
                        self.logger.info(
                            f"Plotting IC excluded component: {excluded_row[ExcludedICsMetadata.IC_ID.value]}"
                        )
                        raw_data = self.load_data_file(
                            original_filename,
                            is_processed=True,
                            processed_data_type=PreprocessedDataVariants.ICA_COMPONENTS,
                        )
                        self.logger.debug(excluded_row[ExcludedICsMetadata.IC_ID.value])
                        DatasetPlotter.plot_raw_dataseries(
                            raw_data,
                            save_fig=f"{excluded_row[ExcludedICsMetadata.ORIGINAL_FILENAME.value].split('.')[0]}-{excluded_row[ExcludedICsMetadata.IC_ID.value]}-{excluded_row[ExcludedICsMetadata.IC_CATEGORY.value]}",
                            is_excluded=True,
                            excluded_ic_id=excluded_row[
                                ExcludedICsMetadata.IC_ID.value
                            ],
                            plot_variant=plot_variant,
                            variant_name=data_variant,
                            title=f"IC - {excluded_row[ExcludedICsMetadata.IC_ID.value]}, {excluded_row[ExcludedICsMetadata.IC_CATEGORY.value]}, p: {excluded_row[ExcludedICsMetadata.MAIN_PROBABILITY.value]:.2f}",
                            experiment_name=self.experiment_name.value,
                        )

        self.logger.info("Plotting successfully finished")

    def _load_all_tags(
        self,
        filtered_df: pd.DataFrame,
        data_type_to_load: PreprocessedDataVariants,
    ) -> tuple[list[TAGObject], float]:
        """
        Loads all TAG signals from the dataset based on the provided filtered metadata DataFrame.

        :param filtered_df: The filtered metadata DataFrame containing the files to load TAG signals from.
        :param data_type_to_load: The type of the processed data to load for extracting the TAG signal.
        :return: A tuple containing a list of TAGObject instances and the sample frequency of the TAG signals.
        """
        all_tags = []
        sfreqs = []

        for i, row in filtered_df.iterrows():
            filename = row[SingleDataMetadata.FILENAME]
            raw = self.load_data_file(
                filename,
                is_processed=True,
                processed_data_type=data_type_to_load,
                preload=False,
            )
            # Pick only the TAG channel — cheap to load
            raw.pick([RAW_CHANNEL_NAMES[ChannelTypes.TAG]])
            raw.load_data()
            tag_signal = raw.get_data(picks=RAW_CHANNEL_NAMES[ChannelTypes.TAG])[0]
            all_tags.append(TAGObject(filename, tag_signal))
            sfreqs.append(raw.info["sfreq"])

        assert len(set(sfreqs)) == 1, "Sample rates differ across files!"
        sfreq = sfreqs[0]

        return all_tags, sfreq

    def plot_aligned_tags(
        self,
        aligned_tags,
        time_aligner: TimeAligner,
        t_start: float = 50.0,
        time_duration: float = 50.0,
    ):
        """
        Plots the aligned TAG signals.

        :param aligned_tags: List of aligned TAG signals to plot.
        :param time_aligner: TimeAligner object containing all alignment info.
        :param t_start: Start time in seconds for the signal overlap plot.
        :param time_duration: Duration in seconds for the signal overlap plot and cross-correlation plot.
        """
        DatasetPlotter.print_correlation_statistics(aligned_tags)
        DatasetPlotter.plot_alignment_correlation_heatmap(aligned_tags)
        DatasetPlotter.plot_signal_overlap(
            aligned_tags,
            time_aligner.sfreq,
            t_start=t_start,
            time_duration=time_duration,
        )
        ref = aligned_tags[time_aligner.reference_idx]
        for i, (sig, tag) in enumerate(zip(aligned_tags, time_aligner.all_tags)):
            if i == time_aligner.reference_idx:
                continue
            DatasetPlotter.plot_crosscorr_vs_shift(
                ref,
                sig,
                time_aligner.sfreq,
                max_lag_sec=time_duration,
                label1=time_aligner.all_tags[time_aligner.reference_idx].filename,
                label2=tag.filename,
            )

    def align_time_series(
        self,
        music_type: MusicTypeVariants,
        exclusion_categories: list[ExclusionCategories],
        conditions: Sequence[ConditionVariants] = REAL_CONDITIONS,
        plot_alignment_results: bool = False,
        data_type_to_load: PreprocessedDataVariants = PreprocessedDataVariants.RAW_AFTER_ICA,
    ) -> tuple[list[np.ndarray], TimeAligner]:
        """
        Aligns the signals of the participants based on the TAG signal in time.

        The aligner is fitted over **every** recording of *conditions* at once, so all
        conditions come out on one time base. Selecting a condition or a custom
        participant subset afterwards is then pure filtering — it never changes the
        time axis, which keeps results comparable across analyses.

        :param music_type: Music type to include.
        :param exclusion_categories: Which categories of recordings to exclude, applied
            per condition. Keep this minimal: a recording dropped here can never be
            selected later, since it will not have been aligned. For music, excluding
            :attr:`~src.definitions.fields.ExclusionCategories.BAD_MUSIC` matters —
            a wrong TAG channel would corrupt the cross-correlation for everyone.
        :param conditions: Conditions whose recordings form the alignment group.
            Defaults to both, which is what gives them a shared time base.
        :param plot_alignment_results: Whether to plot the alignment statistics.
        :param data_type_to_load: The type of the processed data to load for extracting the TAG signal.
        :return: Returns list of aligned TAG signals and the TimeAligner object
        containing all alignment info (useful for future signal alignment of the EEG data).
        """
        # One condition at a time: the filter excludes by participant ID, so asking for
        # both conditions at once would drop a participant's good recording along with
        # their excluded one (e.g. a bad TAG under Psilocybin only), and a recording
        # left out here can never be selected later.
        filtered_df = pd.concat(
            [
                DatasetFilter.filter_dataset_by_all_categories(
                    self.dataset_metadata,
                    self.excluded_participants_metadata,
                    [music_type],
                    [condition],
                    exclusion_categories,
                )
                for condition in conditions
            ]
        )
        self.logger.info(
            f"Fitting the TAG alignment over {len(filtered_df)} recording(s) "
            f"(conditions={[c.value for c in conditions]})."
        )
        all_tag_signals, sfreq = self._load_all_tags(filtered_df, data_type_to_load)
        time_aligner = TimeAligner(all_tag_signals, sfreq)
        aligned_tags = time_aligner.crop_to_overlap()
        if plot_alignment_results:
            self.plot_aligned_tags(aligned_tags, time_aligner)
        return aligned_tags, time_aligner

    def crop_all_raw_to_alignment(self, time_aligner: TimeAligner):
        """
        Crops all raw dataseries to the precomputed alignment.

        :param time_aligner: TimeAligner object containing all alignment info (shifts and common time window).
        """
        shifts = time_aligner.shifts
        for tag_object, shift in zip(time_aligner.all_tags, shifts):
            filename = tag_object.filename
            raw = self.load_data_file(
                filename,
                is_processed=True,
                processed_data_type=PreprocessedDataVariants.RAW_AFTER_ICA,
                preload=True,
            )
            crop_start, crop_end = time_aligner.get_crop_indices_for_signal(shift)
            cropped = raw.crop(
                tmin=crop_start / time_aligner.sfreq, tmax=crop_end / time_aligner.sfreq
            )
            assert cropped.n_times == time_aligner.end - time_aligner.start + 1, (
                f"Cropped signal of file {filename} has length {cropped.n_times}, expected {time_aligner.end - time_aligner.start + 1}!"
            )

            self.save_data_file(
                cropped, filename.split(".")[0], PreprocessedDataVariants.RAW_CROPPED
            )

    def align_stimuli_by_annotations(
        self,
        music_type: MusicTypeVariants,
        exclusion_categories: list[ExclusionCategories],
        conditions: Sequence[ConditionVariants] = REAL_CONDITIONS,
        stimulus_label: str = DEFAULT_STIMULUS_LABEL,
        keep_tail_sec: float = AssrEpoch.PRE_ONSET_S,
        pre_window_sec: float | None = None,
        post_window_sec: float | None = None,
        data_type_to_load: PreprocessedDataVariants = PreprocessedDataVariants.RAW_AFTER_ICA,
        onset_offset_s: float | Sequence[float] | None = None,
    ) -> tuple[pd.DataFrame, list[mne.io.Raw], StimulusAligner]:
        """
        Aligns stimulus onsets across the participants of one group by trimming the
        inter-stimulus intervals and splicing the EEG (see
        :mod:`src.preprocessing.stimulus_alignment`).

        Each over-long interval is trimmed from the front to the group-wide minimum
        for that interval, preserving ``keep_tail_sec`` of continuous data before
        every onset. The resulting recordings have equal length with stimulus onsets
        at identical sample positions. The plan is refused when the shortest interval
        cannot hold the :class:`~src.definitions.constants.AssrEpoch` baseline plus
        the stimulus.

        The aligner is fitted over **every** recording of *conditions* at once, so all
        conditions come out with the same length and the same stimuli. Selecting a
        condition or a custom participant subset afterwards is then pure filtering.

        :param music_type: Music type to include.
        :param exclusion_categories: Which categories of participants to exclude. Keep
            this minimal: a recording dropped here can never be selected later, since it
            will not have been aligned. Note the trade-off — because ``common_count`` is
            the group minimum, one recording with fewer stimuli truncates everyone, so a
            recording with a genuinely short stimulus train is worth excluding.
        :param conditions: Conditions whose recordings form the alignment group.
            Defaults to both, which is what gives them a shared time base.
        :param stimulus_label: Annotation description marking a stimulus onset.
        :param keep_tail_sec: Continuous data preserved immediately before each onset.
        :param pre_window_sec: Optional cap on the window kept before the first onset.
            Defaults to ``None`` (keep the per-subject shortest available lead-in),
            which finishes the cross-subject alignment begun by the coarse crop during
            preprocessing. Pass a value to cap it.
        :param post_window_sec: Optional cap on the window kept after the last onset.
            Defaults to ``None`` (keep the shortest available lead-out).
        :param data_type_to_load: The type of processed data to load and align.
        :param onset_offset_s: Marker→onset offset in seconds. ``None`` (default)
            resolves each recording's own calibrated offset via
            :func:`~src.preprocessing.stimulus_alignment.resolve_stimulus_marker`,
            which is what every caller should want — the marker error differs
            between recordings, so a shared constant would align the group on their
            *markers* rather than on the stimulus. Pass a value only to override it
            deliberately (e.g. ``0.0`` to splice around the raw marker positions).
        :return: Tuple of (filtered metadata DataFrame, aligned recordings in the
            same row order, fitted StimulusAligner).
        """
        conditions = list(conditions)
        filtered_df = DatasetFilter.filter_dataset_by_all_categories(
            self.dataset_metadata,
            self.excluded_participants_metadata,
            [music_type],
            conditions,
            exclusion_categories,
        )
        filenames = [
            row[SingleDataMetadata.FILENAME] for _, row in filtered_df.iterrows()
        ]
        if onset_offset_s is None:
            marker = resolve_stimulus_marker(self.experiment_name)
            onset_offset_s = (
                marker.offsets_for(filenames) if marker is not None else 0.0
            )
        raws = [
            self.load_data_file(
                filename,
                is_processed=True,
                processed_data_type=data_type_to_load,
                preload=True,
            )
            for filename in filenames
        ]
        aligned, aligner = align_raws(
            raws,
            stimulus_label=stimulus_label,
            keep_tail_sec=keep_tail_sec,
            pre_window_sec=pre_window_sec,
            post_window_sec=post_window_sec,
            onset_offset_s=onset_offset_s,
            min_post_onset_sec=AssrEpoch.STIMULUS_DURATION_S,
        )
        # Report the geometry the group agreed on. When every recording really does
        # carry the same stimuli at the same timing, common_count equals every entry of
        # original_counts and no interval is shortened — so a group that is *not*
        # homogeneous shows up here rather than silently losing trials.
        self.logger.info(
            f"Stimulus alignment over {len(raws)} recording(s) "
            f"(conditions={[c.value for c in conditions]}): "
            f"original onset counts {aligner.original_counts}, "
            f"common count {aligner.common_count}, "
            f"aligned length {aligner.total_length} samples."
        )
        return filtered_df, aligned, aligner
