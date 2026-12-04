# -*- coding: utf-8 -*-
"""
LEMI Collection
===============

Collection of LEMI files combined into runs.
Supports LEMI-424 (.txt), LEMI-423 (.B423), and LEMI-417 (.Bxx) instruments.

Created on Wed Aug 31 10:32:44 2022

@author: jpeacock
"""

import pathlib
from pathlib import Path
from typing import List

# =============================================================================
# Imports
# =============================================================================
import pandas as pd

from mt_io.collection import Collection
from mt_io.lemi import LEMI417, LEMI424
from mt_io.lemi.lemi423 import B423HeaderError, Read_Lemi_Data, Read_Lemi_Header

# =============================================================================


class LEMICollection(Collection):
    """
    Collection of LEMI files into runs based on start and end times.

    Supports LEMI-424 (.txt), LEMI-423 (.B423), and LEMI-417 (.Bxx)
    instrument files.
    Will assign run names as 'sr{sample_rate}_{index:0{zeros}}' --> 'sr1_0001'.

    :param file_path: full path to single station LEMI directory
    :type file_path: string or :class`pathlib.Path`
    :param file_ext: extension of LEMI files, default is
     ['txt', 'TXT', 'B423', 'b423', 'B*']
    :type file_ext: list of strings
    :param station_id: station id
    :type station_id: string
    :param survey_id: survey id
    :type survey_id: string

    LEMI data comes with little metadata about the station or survey,
    therefore you should assign `station_id` and `survey_id`.

    Parameters
    ----------
    file_path : str or pathlib.Path, optional
        Full path to single station LEMI424 directory, by default None
    file_ext : list of str, optional
        Extensions of LEMI files, by default ["txt", "TXT", "B423", "b423", "B*"]
    **kwargs
        Additional keyword arguments passed to parent Collection class

    Attributes
    ----------
    station_id : str
        Station identification string, defaults to "mt001"
    survey_id : str
        Survey identification string, defaults to "mt"
    .. note:: LEMI data comes with little metadata about the station or survey,
     therefore you should assign `station_id` and `survey_id`. For LEMI-423,
     station_id can be auto-detected from folder name.

    :LEMI-423 Sample Rates:
        The LEMI-423 instrument supports the following sample rates:
        - 4000 Hz
        - 2000 Hz
        - 1000 Hz
        - 500 Hz
        - 250 Hz

        Note: The rate is auto-detected from the tick index during file reading.

    :LEMI-424 Sample Rates:
        The LEMI-424 instrument operates at:
        - 1 Hz (long period only)

    :LEMI-417 Sample Rates:
        The LEMI-417 instrument sample rate is detected from file headers.

    :Example:

    .. code-block:: python

        >>> from mth5.io.lemi import LEMICollection
        >>> # LEMI-424 files
        >>> lc = LEMICollection(r"/path/to/lemi424/station", file_ext=['txt'])
        >>> lc.station_id = "mt001"
        >>> lc.survey_id = "test_survey"
        >>> run_dict = lc.get_runs([1])
        >>>
        >>> # LEMI-423 files (auto-detects sample rate)
        >>> lc = LEMICollection(r"/path/to/lemi423/station", file_ext=['B423'])
        >>> lc.station_id = "mt002"  # Or auto-detected from folder name
        >>> # Include all possible rates - actual rate detected from files
        >>> run_dict = lc.get_runs([4000, 2000, 1000, 500, 250])
        >>>
        >>> # Or if you know the rate was 1000 Hz
        >>> run_dict = lc.get_runs([1000])
        >>>
        >>> # LEMI-417 files
        >>> lc = LEMICollection(r"/path/to/lemi417/station", file_ext=['B*'])
        >>> run_dict = lc.get_runs([1])

    Examples
    --------
    >>> from mth5.io.lemi import LEMICollection
    >>> lc = LEMICollection(r"/path/to/single/lemi/station")
    >>> lc.station_id = "mt001"
    >>> lc.survey_id = "test_survey"
    >>> run_dict = lc.get_runs(1)
    """

    def __init__(
        self,
        file_path: str | pathlib.Path | None = None,
        file_ext: List[str] | None = None,
        **kwargs,
    ) -> None:
        if file_ext is None:
            file_ext = ["txt", "TXT", "B423", "b423", "B*"]
        super().__init__(file_path=file_path, file_ext=file_ext, **kwargs)

        self.station_id = "mt001"
        self.survey_id = "mt"
        self.dipole_length_ex = 0.0
        self.dipole_length_ey = 0.0
        self.calibration_dict = {}

    def get_calibrations(self, calibration_path: str | Path) -> dict:
        """
        Get calibration dictionary for LEMI424 files.  This assumes that the
        calibrations files are in JSON format and named as
        'LEMI-424-<component>.json'

        Parameters
        ----------
        calibration_path : str or pathlib.Path
            Path to calibration files

        Returns
        -------
        dict
            Calibration dictionary for LEMI424 files

        Examples
        --------
        >>> from mth5.io.lemi import LEMICollection
        >>> lc = LEMICollection("/path/to/single/lemi/station")
        >>> cal_dict = lc.get_calibrations(Path("/path/to/calibrations"))
        """
        calibration_path = Path(calibration_path)

        calibration_dict = {}
        for fn in calibration_path.rglob("*.json"):
            comp = fn.stem.split("-")[-1].split(".", 1)[0]
            calibration_dict[comp] = fn

        return calibration_dict

    def to_dataframe(
        self,
        sample_rates: int | List[int] | None = None,
        run_name_zeros: int = 4,
        calibration_path: str | Path | None = None,
    ) -> pd.DataFrame:
        """
        Create a data frame of LEMI files (.txt, .B423, and .Bxx) in a directory.

        Automatically detects file type and uses appropriate reader.
        For LEMI-423 files, sample rate is auto-detected from the tick counter
        (max_tick + 1).

        Notes
        -----
        This assumes the given directory contains a single station

        Parameters
        ----------
        sample_rates : int or list of int, optional
            Rates to keep, by default None, which keeps every file whatever
            its rate. Files at other rates are left out, with one warning
            that counts them by rate.
            - LEMI-424: [1] (always 1 Hz)
            - LEMI-423: the rate is detected from each file's tick counter.
                - If you know the rate was 1000 Hz: [1000]
                - To include all possible rates: [4000, 2000, 1000, 500, 250]
        run_name_zeros : int, optional
            Number of zeros to assign to the run name, by default 4
        calibration_path : str or pathlib.Path, optional
            Path to calibration files, by default None

        Returns
        -------
        pd.DataFrame
            DataFrame with information of each TXT file in the given directory

        :Example:

            >>> from mth5.io.lemi import LEMICollection
            >>> # LEMI-424 files
            >>> lc = LEMICollection("/path/to/lemi424/station", file_ext=['txt'])
            >>> lemi_df = lc.to_dataframe(sample_rates=[1])
            >>>
            >>> # LEMI-423 files - sample rate auto-detected
            >>> lc = LEMICollection("/path/to/lemi423/station", file_ext=['B423'])
            >>> # Include all possible rates (will auto-detect actual rate)
            >>> lemi_df = lc.to_dataframe(sample_rates=[4000, 2000, 1000, 500, 250])
            >>>
            >>> # Or if you know it was recorded at 1000 Hz
            >>> lemi_df = lc.to_dataframe(sample_rates=[1000])
            >>>
            >>> # LEMI-417 files
            >>> lc = LEMICollection("/path/to/lemi417/station", file_ext=['B*'])
            >>> lemi_df = lc.to_dataframe(sample_rates=[1])

        Examples
        --------
        >>> from mth5.io.lemi import LEMICollection
        >>> lc = LEMICollection("/path/to/single/lemi/station")
        >>> lemi_df = lc.to_dataframe()
        """
        if isinstance(sample_rates, (int, float)):
            sample_rates = [sample_rates]

        if calibration_path is None:
            calibration_path = Path(self.file_path)
        self.calibration_dict = self.get_calibrations(calibration_path)
        if not self.calibration_dict:
            self.logger.warning(
                f"No calibration files found in {calibration_path}, "
                "proceeding without calibrations."
            )

        entries = []
        skipped = {}
        for fn in self.get_files(self.file_ext):
            fn_path = pathlib.Path(fn)

            # Determine which reader to use based on file extension
            if fn_path.suffix.lower() in [".txt"]:
                # LEMI-424 reader
                lemi_obj = LEMI424(fn)
                lemi_obj.read_metadata()
                instrument_id = "LEMI-424"
                n_samples = int(lemi_obj.n_samples)
                sample_rate = lemi_obj.sample_rate
                file_size = lemi_obj.file_size
                start = lemi_obj.start.isoformat()
                end = lemi_obj.end.isoformat()
                components = ",".join(lemi_obj.run_metadata.channels_recorded_all)

            elif fn_path.suffix.lower() in [".b423"]:
                # LEMI-423: the records are fixed width, so the summary comes
                # from the header and the first and last records rather than
                # parsing the whole file. A file with a blank header (a card
                # that failed, a 0 byte file) is left out with a warning, and
                # the rest of the folder is still listed
                try:
                    hdr = Read_Lemi_Header(fn_path).read()
                except B423HeaderError as error:
                    self.logger.warning(f"{error}, skipping")
                    continue
                summary = Read_Lemi_Data(fn_path, hdr["coefficients"]).read_summary()

                # LEMI-423 supports: 4000, 2000, 1000, 500, 250 Hz
                sample_rate = summary["sample_rate"]

                # Skip file if sample rate couldn't be detected
                if sample_rate is None:
                    self.logger.warning(
                        f"Could not detect sample rate from {fn}, skipping"
                    )
                    continue

                instrument_id = f"LEMI-423 #{hdr.get('instrument_number', '')}"
                n_samples = summary["n_samples"]
                file_size = fn_path.stat().st_size
                start = summary["start"].isoformat() if n_samples else None
                end = summary["end"].isoformat() if n_samples else None
                components = "hx,hy,hz,ex,ey"  # LEMI-423 always has 5 channels

            elif fn_path.suffix.lower().startswith(".b"):
                # LEMI-417 reader
                lemi_obj = LEMI417(fn)
                lemi_obj.read()

                sample_rate = lemi_obj.sample_rate
                if sample_rate is None:
                    self.logger.warning(
                        f"Could not detect sample rate from {fn}, skipping"
                    )
                    continue

                instrument_id = "LEMI417"
                n_samples = int(lemi_obj.n_samples or 0)
                file_size = lemi_obj.file_size
                start = lemi_obj.start.isoformat() if lemi_obj.start else ""
                end = lemi_obj.end.isoformat() if lemi_obj.end else ""
                components = ",".join(lemi_obj.run_metadata.channels_recorded_all)
            else:
                self.logger.warning(f"Unknown file extension for {fn}, skipping")
                continue

            # Filter by sample rate
            if sample_rates is not None and sample_rate not in sample_rates:
                skipped[sample_rate] = skipped.get(sample_rate, 0) + 1
                continue

            entry = self.get_empty_entry_dict()
            entry["survey"] = self.survey_id
            entry["station"] = self.station_id
            entry["start"] = start
            entry["end"] = end
            entry["component"] = components
            entry["fn"] = fn
            entry["sample_rate"] = sample_rate
            entry["file_size"] = file_size
            entry["n_samples"] = n_samples
            entry["instrument_id"] = instrument_id
            entry["dipole"] = [self.dipole_length_ex, self.dipole_length_ey]

            entries.append(entry)

        if skipped:
            counts = ", ".join(f"{n} at {rate} Hz" for rate, n in skipped.items())
            self.logger.warning(
                f"Skipped {sum(skipped.values())} file(s) not in sample_rates "
                f"{list(sample_rates)}: {counts}"
            )

        # make pandas dataframe and set data types
        if len(entries) == 0:
            self.logger.warning("No entries found for LEMI collection")
            return pd.DataFrame(columns=self._columns)

        df = pd.DataFrame(entries)
        df.loc[:, "channel_id"] = 1
        df.loc[:, "sequence_number"] = 0

        df = self._sort_df(self._set_df_dtypes(df), run_name_zeros)

        return df

    def assign_run_names(self, df: pd.DataFrame, zeros: int = 4) -> pd.DataFrame:
        """
        Assign run names based on start and end times and sample rates.

        Checks if a file has the same start time as the last end time.
        Run names are assigned as sr{sample_rate}_{run_number:0{zeros}}.

        Parameters
        ----------
        df : pd.DataFrame
            DataFrame with the appropriate columns
        zeros : int, optional
            Number of zeros in run name, by default 4

        Returns
        -------
        pd.DataFrame
            DataFrame with run names assigned
        :Example:
            >>> # LEMI-424 at 1 Hz: sr1_0001, sr1_0002
            >>> # LEMI-423 at 1000 Hz: sr1000_0001, sr1000_0002
            >>> # LEMI-423 at 250 Hz: sr250_0001, sr250_0002

        """
        # Track counters and previous end times per sample rate
        run_counts = {}
        previous_ends = {}

        for row in df.itertuples():
            sr = int(row.sample_rate)

            # Initialize for this sample rate
            if sr not in run_counts:
                run_counts[sr] = 1
                previous_ends[sr] = None

            # Check if new run (time gap detected)
            if previous_ends[sr] is not None:
                gap = (row.start - previous_ends[sr]).total_seconds()
                if gap > 1.0 / sr:  # Gap > 1 sample period = new run
                    run_counts[sr] += 1

            # Assign run name
            df.loc[row.Index, "run"] = f"sr{sr}_{run_counts[sr]:0{zeros}}"
            previous_ends[sr] = row.end

        return df
