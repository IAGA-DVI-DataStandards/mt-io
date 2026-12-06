# -*- coding: utf-8 -*-
"""
LEMI-423 Reader
===============

Read LEMI-423 broadband magnetotelluric binary files (*.B423).

Stores raw counts and describes the hardware response as filters.

@author: ben kay (ben@auscope.org.au)

:license: MIT

"""

# =============================================================================
# Imports
# =============================================================================
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple, Union

import numpy as np
import pandas as pd
from loguru import logger
from mt_metadata.common import MTime
from mt_metadata.timeseries import (
    AppliedFilter,
    Auxiliary,
    Electric,
    Magnetic,
    Run,
    Station,
)
from mt_metadata.timeseries.filters import (
    ChannelResponse,
    CoefficientFilter,
    FrequencyResponseTableFilter,
)
from mt_timeseries import ChannelTS, RunTS

# File extensions (central dispatcher lower-cases extension)
B423_EXTS = {"b423"}


class B423HeaderError(ValueError):
    """
    A B423 file with no readable header.

    The first 1024 bytes hold no ``%LEMI`` header: all zero, as a card that
    fails mid-record leaves them, or too short, as in a 0 byte file.
    """


class Read_Lemi_Header:
    """
    Parse LEMI-423 ASCII header (1024 bytes).

    Header Format
    -------------
    The first 1024 bytes of each *.B423 file contain ASCII metadata:

    **Lines 0-2: Instrument Identification**
        - Line 0: ``%LEMI423 #0036`` (instrument serial number)
        - Line 1: ``%FIRMWARE Ver.2.1`` (firmware version)
        - Line 2: ``%MADE in UKRAINE`` (manufacturer)

    **Line 3: (blank)**

    **Lines 4-8: Deployment Time and Power Status**
        - Line 4: ``%Date 2021/06/24`` (deployment date, YYYY/MM/DD)
        - Line 5: ``%Time 03:53:42`` (deployment time, HH:MM:SS UTC)
        - Line 6: ``%Ubat 13.16V`` (battery voltage)
        - Line 7: ``%Current 101.7mA`` (current draw)
        - Line 8: ``%Free 30424MB`` (free storage space)

    **Lines 9-11: Geographic Location**
        - Line 9: ``%Lat 2944.90064,S`` (latitude in DDMM.MMMMM format, N/S)
        - Line 10: ``%Lon 13900.11658,E`` (longitude in DDDMM.MMMMM format, E/W)
        - Line 11: ``%Alt 119.9,m 12 2`` (altitude in meters); from 1000 m
          up there is no space after the tag, ``%Alt1060.0,m 12 1``

    **Line 12: (blank)**

    **Lines 13+: Linear Calibration Coefficients**
        Magnetic channels (Bx, By, Bz):
            - ``%Kmx = 2.909985e-06`` (gain for Bx: counts -> nT)
            - ``%Kmy = 2.909481e-06`` (gain for By: counts -> nT)
            - ``%Kmz = 2.908610e-06`` (gain for Bz: counts -> nT)
            - ``%Ax = -5.002100e+01`` (offset for Bx in nT)
            - ``%Ay = -4.990500e+01`` (offset for By in nT)
            - ``%Az = -4.994700e+01`` (offset for Bz in nT)

        Electric channels (Ex, Ey):
            - ``%Ke1 = 2.910737e-04`` (gain for Ex: counts -> V)
            - ``%Ke2 = 2.909547e-04`` (gain for Ey: counts -> V)
            - ``%Ae1 = -5.004800e+03`` (offset for Ex in V)
            - ``%Ae2 = -4.958000e+03`` (offset for Ey in V)

        Auxiliary channels (for direct-to-PC recording; not in SD card *.B423 files):
            - ``%Kte, %Ate`` (temperature calibration)
            - ``%KUin, %AUin`` (input voltage calibration)
            - ``%Kc, %Ac`` (current calibration)

    Calibration Formula
    -------------------
    All channels use linear calibration:

        **physical_value = (raw_counts x K) + A**

    Where K is the gain coefficient and A is the offset.

    Extracted Data
    --------------
    - **instrument_number** (int): Serial number from line 0
    - **firmware_version** (str): Version string from line 1
    - **deployment_time** (Timestamp): Combined date/time from lines 4-5 (UTC)
    - **latitude, longitude** (float): Decimal degrees (converted from DDMM.MMMMM)
    - **elevation** (float): Meters above sea level from line 11
    - **coefficients** (dict): All K and A coefficients (Kmx, Kmy, Kmz, Ke1, Ke2, Ax, Ay, Az, Ae1, Ae2, etc.)
    """

    def __init__(self, binary_file: Union[str, Path]):
        self.binary_file = str(binary_file)
        self.instrument_number = None
        self.firmware_version = None
        self.deployment_time = None
        self.latitude = self.longitude = self.elevation = None
        self.coefficients: Dict[str, float] = {}

    def _read_header(self) -> List[str]:
        with open(self.binary_file, "rb") as f:
            return f.read(1024).decode(errors="ignore").splitlines()

    def _extract_instrument_number(self, header):
        self.instrument_number = (
            int(header[0].split("#")[-1]) if "#" in header[0] else None
        )

    def _extract_firmware_version(self, header):
        # Line 1: "%FIRMWARE Ver.2.1" -> extract "2.1"
        if len(header) > 1 and "FIRMWARE" in header[1]:
            parts = header[1].split()
            if len(parts) >= 2:
                # Extract version after "Ver."
                self.firmware_version = parts[-1].replace("Ver.", "")

    def _extract_deployment_time(self, header):
        date, time = header[4].split()[-1], header[5].split()[-1]
        # e.g., "YYYY/MM/DD HH:MM:SS"
        self.deployment_time = pd.to_datetime(
            f"{date} {time}", format="%Y/%m/%d %H:%M:%S", utc=True
        )

    def _extract_coefficients(self, header):
        self.coefficients = {
            line.split("=")[0].strip().lstrip("%"): float(line.split("=")[1])
            for line in header[13:]
            if "=" in line
        }

    def _extract_coordinates(self, header):
        lat, lat_dir = header[9].split()[-1].split(",")
        lon, lon_dir = header[10].split()[-1].split(",")
        self.latitude = (int(lat[:2]) + float(lat[2:]) / 60) * (
            -1 if lat_dir.strip() == "S" else 1
        )
        self.longitude = (int(lon[:3]) + float(lon[3:]) / 60) * (
            -1 if lon_dir.strip() == "W" else 1
        )
        # firmware 2.1 writes the altitude in a fixed width field, so a four
        # digit value runs into the tag: "%Alt1060.0,m 12 1"
        self.elevation = float(header[11].split(",")[0].replace("%Alt", "").strip())

    def read(self) -> Dict:
        header = self._read_header()
        if len(header) < 12 or not header[0].startswith("%LEMI"):
            raise B423HeaderError(
                f"{self.binary_file}: B423 header unreadable (blank or truncated: "
                f"{len(header)} line(s) in the first 1024 bytes)"
            )
        self._extract_instrument_number(header)
        self._extract_firmware_version(header)
        self._extract_deployment_time(header)
        self._extract_coefficients(header)
        self._extract_coordinates(header)
        return {
            "instrument_number": self.instrument_number,
            "firmware_version": self.firmware_version,
            "deployment_time": self.deployment_time,  # pandas.Timestamp(tz=UTC)
            "latitude": self.latitude,
            "longitude": self.longitude,
            "elevation": self.elevation,
            "coefficients": self.coefficients,
        }


class Read_Lemi_Data:
    """
    Read LEMI-423 binary file and return RAW counts (no calibration applied).

    Binary Format
    -------------
    After the 1024-byte ASCII header, binary data is structured as:

    **30 bytes per sample** (little-endian):

    ======  =======  ======  =====================================
    Offset  Bytes    Type    Field
    ======  =======  ======  =====================================
    0       4        uint32  time (Unix timestamp, seconds)
    4       2        uint16  tick (sub-second counter, millisecond resolution)
    6       4        int32   Bx (raw counts)
    10      4        int32   By (raw counts)
    14      4        int32   Bz (raw counts)
    18      4        int32   Ex (raw counts)
    22      4        int32   Ey (raw counts)
    26      1        int8    gps (deviation from PPS)
    27      1        uint8   gps (PLL accuracy)
    28      2        int16   CRC (checksum)
    ======  =======  ======  =====================================

    Data Extraction
    ---------------
    - **Timestamp**: Constructed from time + tick (millisecond resolution)
    - **Magnetic/Electric**: RAW counts returned as-is (int32)
    - **GPS status**: sync and stage, the only in-band record of GPS lock,
      are returned with ``read_dataframe(gps=True)``
    - **Unused fields**: CRC is read but discarded
    - **Partial record**: a file that ends part way through a record gives
      its whole records, with a warning naming the bytes left over

    Returns
    -------
    pandas.DataFrame
        Time-indexed DataFrame with columns Bx, By, Bz, Ex, Ey (RAW counts, int32).
    """

    # Binary: 30 bytes/sample, little-endian, after a 1024-byte header
    binary_format = np.dtype(
        [
            ("time", "<u4"),
            ("tick", "<u2"),
            ("Bx", "<i4"),
            ("By", "<i4"),
            ("Bz", "<i4"),
            ("Ex", "<i4"),
            ("Ey", "<i4"),
            ("sync", "<i1"),
            ("stage", "<u1"),
            ("CRC", "<i2"),
        ]
    )

    def __init__(self, binary_file: Union[str, Path], coefficients: Dict[str, float]):
        self.binary_file = str(binary_file)
        self.coefficients = coefficients

    def _warn_no_rate(self, seconds: np.ndarray) -> None:
        """
        Say why a file has no sample rate.

        The rate is the tick counter's maximum plus one, so a tick that never
        leaves 0 gives none. The LEMI-423 has no 1 Hz mode, so this is a
        faulty file; the records per second are reported to show what it holds.
        """
        _, per_second = np.unique(seconds, return_counts=True)
        logger.warning(
            f"{Path(self.binary_file).name}: tick counter is 0 in all "
            f"{seconds.size} records ({np.median(per_second):g} records per "
            "second), so no sample rate can be detected; not a LEMI-423 rate, "
            "check the instrument"
        )

    def _whole_records(self) -> Tuple[int, int]:
        """
        Count the whole records after the header, and the bytes left over.

        A file that was cut short (a card that filled or failed, a copy that
        stopped) ends part way through a 30 byte record. Only the whole
        records are read; the bytes left over are reported, as the samples
        that should have followed them are not in the file.
        """
        size = max(0, Path(self.binary_file).stat().st_size - 1024)
        n_records, extra = divmod(size, self.binary_format.itemsize)
        if extra:
            logger.warning(
                f"{Path(self.binary_file).name}: ends part way through a record, "
                f"{n_records} whole records read and {extra} bytes left over"
            )
        return n_records, extra

    @staticmethod
    def _time_index(seconds: np.ndarray, ticks: np.ndarray) -> pd.DatetimeIndex:
        """
        Time plus tick as a UTC index.

        Gives the values and resolution of ``pd.to_datetime(seconds, unit="s",
        utc=True) + pd.to_timedelta(ticks, unit="ms")``, which pandas works
        out on the first record, but builds them as integer milliseconds.
        """
        probe = pd.to_datetime(seconds[:1], unit="s", utc=True) + pd.to_timedelta(
            ticks[:1], unit="ms"
        )
        ms = seconds.astype(np.int64)
        ms *= 1000
        ms += ticks
        values = ms.view("datetime64[ms]")
        if probe.unit != "ms":
            values = values.astype(f"datetime64[{probe.unit}]")
        return pd.DatetimeIndex(values, name="time").tz_localize(probe.tz)

    def read_dataframe(self, gps: bool = False) -> pd.DataFrame:
        """
        Read the records as a time indexed frame of raw counts.

        :param gps: also return the sync (int8, deviation from PPS) and
         stage (uint8, PLL accuracy) columns, defaults to False
        :type gps: bool
        """
        columns = ["Bx", "By", "Bz", "Ex", "Ey"] + (["sync", "stage"] if gps else [])
        n_records, _ = self._whole_records()
        with open(self.binary_file, "rb") as f:
            f.read(1024)  # skip header
            arr = np.fromfile(f, dtype=self.binary_format, count=n_records)
        if arr.size == 0:
            return pd.DataFrame(columns=columns).set_index(
                pd.DatetimeIndex([], tz="UTC", name="time")
            )

        # Determine sample rate from tick counter range
        # Tick resets to 0 when timestamp increments, so max(tick) + 1 = sample rate
        tick_max = arr["tick"].max()
        self.sample_rate = float(tick_max + 1) if tick_max > 0 else None
        if self.sample_rate is None:
            self._warn_no_rate(arr["time"])

        # Return RAW counts (no calibration applied), in time order
        df = pd.DataFrame(
            {name: arr[name] for name in columns},
            index=self._time_index(arr["time"], arr["tick"]),
        )
        if not df.index.is_monotonic_increasing:
            df = df.sort_index()
        return df

    def read_summary(self) -> dict:
        """
        Read sample count, start, end and sample rate without the data.

        The records are a fixed 30 bytes, so the count comes from the file
        size, and the times from the time and tick columns alone. The full
        columns are scanned because a bad GPS fix can put an out of order
        stamp anywhere in the file.
        """
        record = self.binary_format
        n_samples, _ = self._whole_records()
        if n_samples == 0:
            return {"n_samples": 0, "start": None, "end": None, "sample_rate": None}

        arr = np.memmap(
            self.binary_file, dtype=record, mode="r", offset=1024, shape=(n_samples,)
        )
        ticks = np.asarray(arr["tick"], dtype=np.int64)
        stamps = np.asarray(arr["time"], dtype=np.int64) * 1000 + ticks

        def stamp(ms):
            return pd.to_datetime(int(ms), unit="ms", utc=True)

        tick_max = int(ticks.max())
        if tick_max == 0:
            self._warn_no_rate(np.asarray(arr["time"]))
        return {
            "n_samples": n_samples,
            "start": stamp(stamps.min()),
            "end": stamp(stamps.max()),
            "sample_rate": float(tick_max + 1) if tick_max > 0 else None,
        }


def read_lemi_coil_response(calibration_fn, coil_number=None):
    """
    Read LEMI-120 coil calibration from .rsp file.

    The .rsp amplitudes are normalized, about 1 in the pass band, so the
    table is the shape of the response, nanoTesla to nanoTesla. It sits
    ahead of the linear calibration, which takes the channel from nanoTesla
    to counts. A table in mV/nT, which is not normalized, is refused.

    :param calibration_fn: Path to .rsp calibration file
    :type calibration_fn: str or Path
    :param coil_number: Optional coil serial number
    :type coil_number: str, optional
    :return: Frequency response table filter
    :rtype: FrequencyResponseTableFilter
    :raises ValueError: if the table is not normalized

    **File Format**: ASCII with 2 header lines, then columns: freq (Hz), amp, phase (deg)
    """
    calibration_fn = Path(calibration_fn)

    # Read the file (skip first 2 header lines)
    cal_data = np.loadtxt(calibration_fn, skiprows=2)

    # A normalized table is about 1 in the pass band and a table in mV/nT is
    # hundreds; tell them apart as read_uoa_coil_response does
    max_amplitude = np.max(cal_data[:, 1])
    if max_amplitude >= 10.0:
        raise ValueError(
            f"{calibration_fn} is not a normalized LEMI-120 table (largest "
            f"amplitude {max_amplitude:g}); the LEMI-423 reader takes the "
            "normalized .rsp table, nanoTesla to nanoTesla"
        )

    # Create frequency response filter
    fap = FrequencyResponseTableFilter()
    fap.frequencies = cal_data[:, 0]  # Hz
    fap.amplitudes = cal_data[:, 1]  # Normalized
    fap.phases = np.deg2rad(cal_data[:, 2])  # Convert degrees to radians
    fap.units_in = "nanoTesla"
    fap.units_out = "nanoTesla"
    fap.name = (
        f"lemi_120_{coil_number}_response" if coil_number else "lemi_120_response"
    )
    fap.type = "frequency response table"
    fap.calibration_date = "1970-01-01T00:00:00+00:00"  # Default
    fap.comments = f"LEMI-120 coil response from {calibration_fn.name}"

    return fap


def create_lemi423_linear_calibration_filter(
    component: str, k_coeff: float, a_coeff: float
) -> CoefficientFilter:
    """
    Create the linear calibration filter for a LEMI-423 channel.

    The header gives physical = counts * K + A, so the gain is 1/K. The A
    offset is not carried, as CoefficientFilter has no offset in its schema.

    :param component: component name ('hx', 'hy', 'hz', 'ex' or 'ey')
    :type component: str
    :param k_coeff: gain coefficient from the header
    :type k_coeff: float
    :param a_coeff: offset coefficient from the header, recorded in comments
    :type a_coeff: float
    :return: coefficient filter, nanoTesla or microVolt to count
    :rtype: :class:`mt_metadata.timeseries.filters.CoefficientFilter`
    """
    if k_coeff == 0:
        k_coeff = 1.0

    coeff_filter = CoefficientFilter()
    coeff_filter.name = f"lemi423_linear_{component}"
    coeff_filter.units_in = (
        "nanoTesla" if component in ("hx", "hy", "hz") else "microVolt"
    )
    coeff_filter.units_out = "count"
    coeff_filter.gain = 1.0 / k_coeff
    coeff_filter.comments = (
        f"LEMI-423 {component.upper()}: {component.upper()} = "
        f"counts x {k_coeff} + {a_coeff}; the offset is not carried"
    )
    return coeff_filter


def create_lemi423_dipole_filter(
    component: str, dipole_length: float
) -> CoefficientFilter:
    """
    Create the dipole length filter for a LEMI-423 electric channel.

    1 mV/km is 1 microVolt per metre, so a field of E across a dipole of L
    metres gives E * L microVolt. Without this the electric channels
    calibrate to dipole voltage rather than field.

    :param component: component name ('ex' or 'ey')
    :type component: str
    :param dipole_length: dipole length in metres
    :type dipole_length: float
    :return: coefficient filter, milliVolt per kilometer to microVolt
    :rtype: :class:`mt_metadata.timeseries.filters.CoefficientFilter`
    """
    dipole_filter = CoefficientFilter()
    dipole_filter.name = f"lemi423_dipole_{component}_{dipole_length:.1f}m"
    dipole_filter.units_in = "milliVolt per kilometer"
    dipole_filter.units_out = "microVolt"
    dipole_filter.gain = dipole_length
    dipole_filter.comments = f"dipole length {dipole_length} m"
    return dipole_filter


# ---------- MTH5-facing reader ----------
class LEMI423Reader:
    """
    Read LEMI-423 binary files (*.B423) following MTH5 standard.

    Stores raw counts and describes the hardware response as filters.

    :param files: Single file path or list of *.B423 files
    :type files: str, Path, or list
    :param kwargs: Additional options
    :type kwargs: dict

    :Keyword Arguments:
        * **calibration_fn** (str) - Path to LEMI-120 .rsp file (optional)
        * **dipole_length_ex** (float) - Ex dipole length in meters (default: 0)
        * **dipole_length_ey** (float) - Ey dipole length in meters (default: 0)
        * **station_id** (str) - Station identifier (optional)
        * **gps_status** (bool) - add the per-record GPS columns as
          auxiliary channels gps_sync and gps_stage (default: False)
        * **fill_gaps** (bool) - leave a gap between files as NaN at the
          sample rate instead of raising (default: False)

    **Filter Chain** (physical to recorded):
        - Magnetic (optional): LEMI-120 coil response (nT -> nT, normalized)
        - Electric (optional): dipole length (mV/km -> uV)
        - All channels: linear calibration (nT or uV -> counts)
    """

    def __init__(self, files: List[Union[str, Path]], **kwargs):
        self.logger = logger
        self.files = [Path(f) for f in (files if isinstance(files, list) else [files])]
        self.sample_rate = kwargs.get("sample_rate", None)
        self.dipole_length_ex = kwargs.get("dipole_length_ex", 0)
        self.dipole_length_ey = kwargs.get("dipole_length_ey", 0)
        self.station_id = kwargs.get("station_id", None)
        self.calibration_fn = kwargs.get("calibration_fn", None)
        self.gps_status = kwargs.get("gps_status", False)
        self.fill_gaps = kwargs.get("fill_gaps", False)
        self.data = None
        self.header = None

    def __str__(self):
        lines = ["LEMI-423 Reader", "-" * 20]
        if self.header:
            lines.append(
                f"Instrument: LEMI-423 #{self.header.get('instrument_number', 'unknown')}"
            )
            firmware = self.header.get("firmware_version", "2.1")
            lines.append(f"Firmware:   Ver.{firmware}")
        if self.data is not None:
            lines.append(f"Start:      {self.start.isoformat()}")
            lines.append(f"End:        {self.end.isoformat()}")
            lines.append(f"N samples:  {self.n_samples}")
            lines.append(f"Sample rate: {self.sample_rate} Hz")
            lines.append(f"Latitude:   {self.latitude} (degrees)")
            lines.append(f"Longitude:  {self.longitude} (degrees)")
            lines.append(f"Elevation:  {self.elevation} m")
        return "\n".join(lines)

    def __repr__(self):
        return self.__str__()

    def _has_data(self):
        """Check if data has been read"""
        return self.data is not None

    @property
    def start(self):
        """Start time of data collection"""
        if self._has_data():
            return MTime(time_stamp=self.data.index[0])
        elif self.header:
            return MTime(time_stamp=self.header.get("deployment_time"))
        return None

    @property
    def end(self):
        """End time of data collection"""
        if self._has_data():
            return MTime(time_stamp=self.data.index[-1])
        return None

    @property
    def n_samples(self):
        """Number of samples in the data"""
        if self._has_data():
            return self.data.shape[0]
        return 0

    @property
    def latitude(self):
        """Latitude from header in decimal degrees (WGS84)"""
        if self.header:
            return self.header.get("latitude")
        return None

    @property
    def longitude(self):
        """Longitude from header in decimal degrees (WGS84)"""
        if self.header:
            return self.header.get("longitude")
        return None

    @property
    def elevation(self):
        """Elevation from header in meters"""
        if self.header:
            return self.header.get("elevation")
        return None

    def _build_station_metadata(self) -> Station:
        """
        Build station metadata without mutation side effects.

        Internal helper method for constructing Station object.
        Does not call other properties to avoid circular dependencies.

        :return: Station metadata object
        :rtype: :class:`mt_metadata.timeseries.Station`
        """
        s = Station()
        if self.header:
            s.location.latitude = self.latitude
            s.location.longitude = self.longitude
            s.location.elevation = self.elevation
            # Determine station ID from multiple sources (priority order):
            if self.station_id:
                # 1. Explicitly provided via kwargs
                s.id = self.station_id
            elif self.files:
                # 2. Use parent folder name (typical data organization pattern)
                s.id = self.files[0].parent.name
            else:
                # 3. Fall back to instrument number
                instrument_num = self.header.get("instrument_number", "")
                s.id = f"LEMI{instrument_num:04d}" if instrument_num else ""
            # LEMI instruments typically use geomagnetic reference frame
            s.orientation.reference_frame = "geomagnetic"
        if self._has_data():
            s.time_period.start = self.start.isoformat()
            s.time_period.end = self.end.isoformat()
        return s

    def _build_run_metadata(self) -> Run:
        """
        Build run metadata without mutation side effects.

        Internal helper method for constructing Run object.
        Does not call other properties to avoid circular dependencies.

        :return: Run metadata object
        :rtype: :class:`mt_metadata.timeseries.Run`
        """
        r = Run()
        r.id = "a"
        r.data_logger.model = "LEMI-423"
        r.data_logger.manufacturer = "LEMI"
        r.data_logger.type = "broadband"
        r.data_type = "BBMT"  # broadband MT

        if self.header:
            instrument_num = self.header.get("instrument_number", "")
            r.data_logger.id = str(instrument_num) if instrument_num else ""

            # Use firmware version from file header, default to "2.1" if not found
            firmware_version = self.header.get("firmware_version", "2.1")
            r.data_logger.firmware.version = firmware_version

        if self._has_data():
            r.sample_rate = self.sample_rate
            r.time_period.start = self.start.isoformat()
            r.time_period.end = self.end.isoformat()

            # Add channel metadata for each component
            for ch_h in ["hx", "hy", "hz"]:
                r.add_channel(Magnetic(component=ch_h))
            for ch_e in ["ex", "ey"]:
                r.add_channel(Electric(component=ch_e))
            if self.gps_status:
                for ch_a in ["gps_sync", "gps_stage"]:
                    r.add_channel(Auxiliary(component=ch_a))

        return r

    @property
    def station_metadata(self):
        """
        Station metadata as :class:`mt_metadata.timeseries.Station`

        Returns station-level information including location and time period.
        Public API property for external access.
        """
        return self._build_station_metadata()

    @property
    def run_metadata(self):
        """
        Run metadata as :class:`mt_metadata.timeseries.Run`

        Returns run-level information including data logger details and channels.
        Public API property for external access.
        """
        return self._build_run_metadata()

    def _get_channel_metadata(self, component: str, channel_number: int):
        """
        Get metadata for a specific channel

        :param component: channel component name (hx, hy, hz, ex, ey)
        :type component: str
        :param channel_number: channel number (1-5)
        :type channel_number: int
        :return: channel metadata object
        :rtype: Magnetic or Electric
        """
        if component in ["hx", "hy", "hz"]:
            ch_metadata = Magnetic()
            ch_metadata.type = "magnetic"
            # Store RAW counts (following MTH5 standard like Phoenix, Zen, NIMS, Metronix)
            ch_metadata.units = "counts"
            # Set default azimuths (can be updated later if known)
            azimuth_map = {"hx": 0, "hy": 90, "hz": 0}
            tilt_map = {"hx": 0, "hy": 0, "hz": 90}
            ch_metadata.measurement_azimuth = azimuth_map.get(component, 0)
            ch_metadata.measurement_tilt = tilt_map.get(component, 0)
            ch_metadata.sensor.manufacturer = "LEMI"
            ch_metadata.sensor.model = "LEMI-120"
            ch_metadata.sensor.type = "induction coil"
            # Use instrument number as sensor ID if available
            if self.header:
                instrument_num = self.header.get("instrument_number", "")
                ch_metadata.sensor.id = str(instrument_num) if instrument_num else ""
        else:
            ch_metadata = Electric()
            ch_metadata.type = "electric"
            # Store RAW counts (following MTH5 standard)
            ch_metadata.units = "counts"
            # Set default azimuths (can be updated later if known)
            azimuth_map = {"ex": 0, "ey": 90}
            ch_metadata.measurement_azimuth = azimuth_map.get(component, 0)
            ch_metadata.measurement_tilt = 0
            # Use dipole length from kwargs if provided, otherwise 0
            if component == "ex":
                ch_metadata.dipole_length = self.dipole_length_ex
            elif component == "ey":
                ch_metadata.dipole_length = self.dipole_length_ey
            # Note: positive.id, negative.id should be set by user after reading

        ch_metadata.component = component
        ch_metadata.channel_number = channel_number

        if self._has_data():
            ch_metadata.sample_rate = self.sample_rate
            ch_metadata.time_period.start = self.start.isoformat()
            ch_metadata.time_period.end = self.end.isoformat()

        return ch_metadata

    def _read_one(self, path: Path) -> Tuple[pd.DataFrame, Dict]:
        """Read a single B423 file"""
        hdr = Read_Lemi_Header(path).read()
        data_reader = Read_Lemi_Data(path, hdr["coefficients"])
        df = data_reader.read_dataframe(gps=self.gps_status)
        # Add sample_rate to header if detected from tick counter
        if hasattr(data_reader, "sample_rate") and data_reader.sample_rate:
            hdr["sample_rate"] = data_reader.sample_rate
        return df, hdr

    def _gaps(
        self, parts: List[pd.DataFrame], longer_than: pd.Timedelta
    ) -> List[Tuple[Path, Path, pd.Timestamp, pd.Timedelta]]:
        """
        Find where a file starts more than `longer_than` after the end of the
        files before it.

        Each gap is given as the file it follows, the file after it, the
        last stamp before it and its length. A file whose records lie inside
        another's does not move the end. Gaps inside a file are not looked
        for.
        """
        spans = sorted(
            (part.index[0], part.index[-1], path)
            for part, path in zip(parts, self.files)
            if len(part)
        )
        gaps = []
        covered_to, before = spans[0][1], spans[0][2]
        for first, last, path in spans[1:]:
            gap = first - covered_to
            if gap > longer_than:
                gaps.append((before, path, covered_to, gap))
            if last > covered_to:
                covered_to, before = last, path
        return gaps

    def _fill_gaps(self, parts: List[pd.DataFrame], full: pd.DataFrame) -> pd.DataFrame:
        """
        Leave a gap of NaN where a file starts after the end of the one before.

        Each channel is stamped from its first sample and the sample rate, so
        without the gap the samples after it would be stamped early by its
        length. The gap is filled with NaN at the sample rate, which makes
        the channels float64, and a warning names the two files and the gap.
        """
        step = pd.Timedelta(seconds=1.0 / self.sample_rate)
        fills = []
        for before, path, covered_to, gap in self._gaps(parts, 1.5 * step):
            n_missing = int(round(gap / step)) - 1
            self.logger.warning(
                f"{before.name} to {path.name}: {gap.total_seconds():.3f} s gap "
                f"between the files, {n_missing} samples left as NaN so the "
                "later samples keep their time stamps"
            )
            index = covered_to + step * np.arange(1, n_missing + 1)
            fills.append(
                pd.DataFrame(
                    np.nan,
                    index=pd.DatetimeIndex(index, name=full.index.name),
                    columns=full.columns,
                )
            )
        if not fills:
            return full
        return pd.concat([full] + fills).sort_index()

    def read(self) -> RunTS:
        """
        Read LEMI-423 file(s) and return a RunTS with channels hx, hy, hz, ex, ey.

        Concatenates multiple files by timestamp and removes duplicates. A
        file that starts later than the next sample after the end of the
        files before it raises a ValueError naming both files, since the
        samples after the gap would be stamped early; LEMICollection starts
        a new run at such a gap. With fill_gaps=True the gap is left as NaN
        at the sample rate instead, with a warning, and the channels are
        then float64.

        :return: RunTS object containing ChannelTS for each component
        :rtype: :class:`mth5.timeseries.RunTS`

        :Example:
            >>> reader = LEMI423Reader(['file1.B423', 'file2.B423'])
            >>> run_ts = reader.read()
        """
        # Read all files, gather per-file metadata (use first header for station/run attrs)
        parts: List[pd.DataFrame] = []
        headers: List[Dict] = []
        for p in self.files:
            df, h = self._read_one(p)
            parts.append(df)
            headers.append(h)

        if not parts:
            self.logger.warning("No data found in files")
            return RunTS([])

        # Store first header as the primary metadata source
        self.header = headers[0]

        # Concatenate on time index. Files in order with no overlap need
        # neither the sort nor the duplicate search.
        full = parts[0] if len(parts) == 1 else pd.concat(parts)
        stamps = full.index.asi8
        if not (np.diff(stamps) > 0).all():
            full = full.sort_index()
            # Drop exact duplicates
            full = full[~full.index.duplicated(keep="first")]

        # Store the full dataframe
        self.data = full

        # Use sample rate calculated from tick counter (max_tick + 1) if available
        # Otherwise fall back to median dt calculation
        if self.header.get("sample_rate"):
            self.sample_rate = self.header["sample_rate"]
        elif len(full.index) > 1:
            dt = full.index.to_series().diff().dropna().dt.total_seconds().median()
            self.sample_rate = (1.0 / dt) if dt and dt > 0 else None
            self.logger.warning(
                f"{self.files[0].name}: sample rate {self.sample_rate} Hz taken "
                "from the time stamps, the tick counter gave none"
            )
        else:
            self.sample_rate = None

        if len(parts) > 1 and self.sample_rate:
            if self.fill_gaps:
                full = self._fill_gaps(parts, full)
                self.data = full
            else:
                step = pd.Timedelta(seconds=1.0 / self.sample_rate)
                gaps = self._gaps(parts, step)
                if gaps:
                    raise ValueError(
                        "B423 files do not make one contiguous run: "
                        + "; ".join(
                            f"{before.name} to {path.name}: "
                            f"{gap.total_seconds():.3f} s gap"
                            for before, path, _, gap in gaps
                        )
                        + ". LEMICollection starts a new run at such a gap, so "
                        "read its runs one at a time, or pass fill_gaps=True to "
                        "leave each gap as NaN."
                    )

        self.logger.info(
            f"Read {len(parts)} file(s), {self.n_samples} samples at {self.sample_rate} Hz"
        )

        # Build metadata objects ONCE and reuse them
        # This avoids repeated property calls and object reconstruction
        station_meta = self._build_station_metadata()
        run_meta = self._build_run_metadata()

        # Build ChannelTS objects with proper metadata
        ch_objs: List[ChannelTS] = []
        # Map file column names to MTH5 standard channel codes
        mapping = {
            "Bx": ("hx", "magnetic", 1),
            "By": ("hy", "magnetic", 2),
            "Bz": ("hz", "magnetic", 3),
            "Ex": ("ex", "electric", 4),
            "Ey": ("ey", "electric", 5),
        }

        for src, (code, ch_type, ch_num) in mapping.items():
            if src not in full.columns:
                self.logger.warning(f"Channel {src} not found in data")
                continue

            series = full[src].to_numpy()
            ch_metadata = self._get_channel_metadata(code, ch_num)

            # Filter chain, ordered physical to recorded: the LEMI-120 coil
            # response (magnetic, when calibration_fn is given) or the dipole
            # (electric), then the linear calibration to counts
            filters_list = []

            if code in ["hx", "hy", "hz"] and self.calibration_fn is not None:
                # Get instrument number for coil ID
                coil_id = None
                if self.header:
                    instrument_num = self.header.get("instrument_number", "")
                    coil_id = str(instrument_num) if instrument_num else None

                # Read LEMI-120 coil response filter from .rsp file
                coil_filter = read_lemi_coil_response(
                    self.calibration_fn, coil_number=coil_id
                )
                filters_list.append(coil_filter)

            # Get calibration coefficients from header
            if self.header:
                coeffs = self.header.get("coefficients", {})

                # Map channel code to coefficient keys
                coeff_map = {
                    "hx": ("Kmx", "Ax"),
                    "hy": ("Kmy", "Ay"),
                    "hz": ("Kmz", "Az"),
                    "ex": ("Ke1", "Ae1"),
                    "ey": ("Ke2", "Ae2"),
                }

                if code in coeff_map:
                    k_key, a_key = coeff_map[code]
                    k_val = coeffs.get(k_key, 1.0)
                    a_val = coeffs.get(a_key, 0.0)

                    # ordered physical to recorded: dipole first on electric.
                    # with no dipole length the channel stays a voltage rather
                    # than being scaled by an invented 1 m
                    if code in ("ex", "ey"):
                        length = (
                            self.dipole_length_ex
                            if code == "ex"
                            else self.dipole_length_ey
                        )
                        if length and length > 0:
                            filters_list.append(
                                create_lemi423_dipole_filter(code, length)
                            )
                        else:
                            self.logger.warning(
                                f"No dipole length for {code}, so it calibrates "
                                "to electrode voltage, not field"
                            )

                    filters_list.append(
                        create_lemi423_linear_calibration_filter(code, k_val, a_val)
                    )

            # Create ChannelResponse with all filters
            channel_response = None
            if filters_list:
                channel_response = ChannelResponse(filters_list=filters_list)

                # applied=True means the response is present in the data,
                # which is what tells aurora to divide it back out
                for stage, filter_obj in enumerate(filters_list, start=1):
                    ch_metadata.add_filter(
                        AppliedFilter(name=filter_obj.name, stage=stage, applied=True)
                    )

            # Create ChannelTS object with channel_response
            ch = ChannelTS(
                channel_type=ch_type,
                data=series,
                channel_metadata=ch_metadata,
                run_metadata=run_meta,  # Reuse cached object
                station_metadata=station_meta,  # Reuse cached object
                channel_response=channel_response,  # Pass ChannelResponse object
            )

            ch_objs.append(ch)

        # the GPS status as recorded, no response. Built without the run and
        # station metadata, as the LEMI-424 reader builds its channels: given
        # them, mt_timeseries carries its placeholder auxiliary channel into
        # the run and station channel lists
        gps_columns = {"sync": ("gps_sync", 6), "stage": ("gps_stage", 7)}
        for src, (code, ch_num) in gps_columns.items():
            if not self.gps_status or src not in full.columns:
                continue
            aux = Auxiliary(component=code)
            aux.units = "counts"
            aux.channel_number = ch_num
            aux.sample_rate = self.sample_rate
            aux.time_period.start = self.start.isoformat()
            aux.time_period.end = self.end.isoformat()
            aux.comments = (
                "LEMI-423 record field sync, deviation from PPS"
                if src == "sync"
                else "LEMI-423 record field stage, PLL accuracy"
            )
            ch_objs.append(
                ChannelTS(
                    channel_type="auxiliary",
                    data=full[src].to_numpy(),
                    channel_metadata=aux,
                )
            )

        return RunTS(
            array_list=ch_objs,
            station_metadata=station_meta,  # Reuse cached object
            run_metadata=run_meta,  # Reuse cached object
        )


class LEMI120CoilResponse:
    """Default LEMI-120 coil response using flat unity amplitude and zero phase."""

    def __init__(self):
        # 57 log-spaced frequency points covering the LEMI-120 range
        frequencies = np.logspace(-4, np.log10(1001.8), 57)
        amplitudes = np.ones_like(frequencies)
        phases = np.zeros_like(frequencies)
        self._calibration_data = np.column_stack([frequencies, amplitudes, phases])

    def get_coil_response(self, coil_number=None):
        """Return a FrequencyResponseTableFilter for the LEMI-120 response."""
        fap = FrequencyResponseTableFilter()
        fap.frequencies = self._calibration_data[:, 0]
        fap.amplitudes = self._calibration_data[:, 1]
        fap.phases = self._calibration_data[:, 2]
        fap.units_in = "nanoTesla"
        fap.units_out = "nanoTesla"
        fap.type = "frequency response table"
        fap.name = (
            f"lemi_120_{coil_number}_response" if coil_number else "lemi_120_response"
        )
        return fap


def read_lemi423(fn: Union[str, Path, List[Union[str, Path]]], **kwargs) -> RunTS:
    """
    Read LEMI-423 binary files (*.B423) and return RunTS.

    Stores raw counts and describes the hardware response as filters.

    :param fn: Single file path or list of *.B423 files
    :type fn: str, Path, or list
    :param kwargs: Additional options
    :type kwargs: dict

    :Keyword Arguments:
        * **calibration_fn** (str) - Path to LEMI-120 .rsp file (optional)
        * **dipole_length_ex** (float) - Ex dipole length in meters (default: 0)
        * **dipole_length_ey** (float) - Ey dipole length in meters (default: 0)
        * **station_id** (str) - Station identifier (optional)
        * **gps_status** (bool) - add the per-record GPS columns as
          auxiliary channels gps_sync and gps_stage (default: False)
        * **fill_gaps** (bool) - leave a gap between files as NaN at the
          sample rate instead of raising (default: False)

    :return: RunTS with channels hx, hy, hz, ex, ey (RAW counts), and
     gps_sync and gps_stage with gps_status=True
    :rtype: RunTS

    :Example:
        >>> from mth5.io.lemi import read_lemi423
        >>>
        >>> # Read without coil calibration (only linear calibration)
        >>> run_ts = read_lemi423('/path/to/MT001/data.B423')
        >>>
        >>> # Read with LEMI-120 coil calibration
        >>> run_ts = read_lemi423(
        ...     '/path/to/MT001/data.B423',
        ...     calibration_fn='/path/to/l120n.rsp'
        ... )
        >>>
        >>> # Read multiple files with dipole lengths and calibration
        >>> run_ts = read_lemi423(
        ...     ['file1.B423', 'file2.B423'],
        ...     calibration_fn='l120n.rsp',
        ...     dipole_length_ex=50.0,
        ...     dipole_length_ey=50.0
        ... )
        >>>
        >>> # Override station ID
        >>> run_ts = read_lemi423('data.B423', station_id='CustomStation')
        >>>
        >>> # Access channel data and metadata
        >>> hx_data = run_ts.hx.to_numpy()
        >>> print(run_ts.station_metadata.id)
        >>> print(run_ts.ex.channel_metadata.dipole_length)
        >>> # Check if coil calibration was included
        >>> if run_ts.hx.channel_metadata.filter.name:
        ...     print(f"Coil filter: {run_ts.hx.channel_metadata.filter.name[0]}")

    .. note::
        - LEMI-423 is a broadband MT instrument (data_type: "BBMT")
        - Files are concatenated by timestamp with duplicates removed
        - A file that starts later than the next sample after the files
          before it raises a ValueError naming both files; LEMICollection
          starts a new run there. fill_gaps=True leaves the gap as NaN at
          the sample rate instead
        - Linear calibration coefficients from file header are always applied
        - Coil response calibration requires explicit calibration_fn parameter
        - Electric field units are Volts (convert to V/m using dipole length)
        - Sample rate is auto-detected from time index (median dt)
        - Station ID priority: 1) kwargs, 2) parent folder name, 3) instrument number

    .. seealso::
        :func:`read_lemi_coil_response` - Read LEMI-120 .rsp calibration files
    """
    files = [fn] if isinstance(fn, (str, Path)) else list(fn)
    rdr = LEMI423Reader(files, **kwargs)
    return rdr.read()
