# -*- coding: utf-8 -*-
"""
Created on Thu Jun 15 15:21:35 2023

@author: jpeacock

Calibrations can come in json files.  the JSON file includes filters
for all lowpass filters, so you need to match the lowpass filter used in the
setup with the lowpass filter.  Then you need to add the dipole length and
sensor calibrations.

A coil calibration can also be read from the binary .scal file that EMpower
writes, which holds the same table as its .scal.json export, whatever the
coil model and the firmware generation of the receiver that made it.

A receiver calibration can be read from the binary .rxcal file as well.
That file holds the recorded responses of each lowpass band only; the
values EMpower exports below the lowest recorded frequency of each band
are computed here by `complete_receiver_bands`, so they are close to the
export but not the same, as its docstring explains.
"""

# =============================================================================
# Imports
# =============================================================================
from __future__ import annotations

import json
import struct
from pathlib import Path
from types import SimpleNamespace
from typing import Any, TYPE_CHECKING

import numpy as np
from loguru import logger
from mt_metadata.common.mttime import MTime
from mt_metadata.timeseries.filters import FrequencyResponseTableFilter

from .helpers import read_json_to_object

if TYPE_CHECKING:
    from numpy.typing import NDArray


# =============================================================================
# Binary calibration files of EMpower, little-endian: a 256-byte header, then
# one block per channel, holding bands of 32-byte records. Byte 0 tells a coil
# file from a receiver file, byte 1 is the firmware generation of the receiver
# that made the calibration, and bytes 2 and 3 are 00 01.
# =============================================================================
BINARY_COIL = 0x05
BINARY_RECEIVER = 0x06
BINARY_TAIL = b"\x00\x01"
# the firmware generations of the files the layout has been checked on
BINARY_GENERATIONS = [0x05, 0x06, 0x07]
BINARY_SUFFIXES = [".scal", ".rxcal"]
BINARY_HEADER_SIZE = 256
BINARY_BLOCK_SIZE = 72
BINARY_BAND_SIZE = 12
BINARY_RECORD_DTYPE = np.dtype(
    [("frequency", "<f4"), ("real", "<f4"), ("imaginary", "<f4"), ("other", "V20")]
)
# the receiver type EMpower exports for each receiver model code; its exports
# of RMT08 receivers give no type
INSTRUMENT_TYPES = {"RMT03": "MTU-5C", "RMT05": "MTU-8A", "RMT08": ""}

# The curve of a binary receiver calibration below the recorded frequencies.
# Phoenix does not publish these constants; each was found by comparing
# binary receiver files with their EMpower JSON exports.
# delay in seconds that EMpower takes out of the phase of each recorded record
RECEIVER_DELAY = 22.0 / 15000.0
# corner in Hz of the first-order lowpass that is part of every band's curve
RECEIVER_POLE = 9665.09
# the Q EMpower writes when it sets the fitted value aside, and its upper limit
RECEIVER_Q_LIMIT = 3.0
# frequencies below a band's lowest record, as fractions of it, in each decade
RECEIVER_STEPS = [
    1 / np.sqrt(2),
    1 / 2,
    1 / (2 * np.sqrt(2)),
    1 / 4,
    1 / (4 * np.sqrt(2)),
    1 / 8,
    1 / 10,
]
# lowest frequency in Hz of the values computed below each band
RECEIVER_LOWEST_FREQUENCY = 1e-5

# =============================================================================


def receiver_extra_frequencies(lowest: float) -> np.ndarray:
    """
    Get the frequencies EMpower exports below a band's lowest record.

    They are the lowest recorded frequency times each of `RECEIVER_STEPS`,
    then the same a decade lower and so on, down to
    `RECEIVER_LOWEST_FREQUENCY`.

    Parameters
    ----------
    lowest : float
        Lowest recorded frequency of the band in Hz.

    Returns
    -------
    numpy.ndarray
        The frequencies in Hz, ascending.
    """
    frequencies = []
    decade = 0
    while True:
        for step in RECEIVER_STEPS:
            frequency = lowest * step * 10.0 ** (-decade)
            if frequency < RECEIVER_LOWEST_FREQUENCY * (1 - 1e-6):
                return np.array(sorted(frequencies))
            frequencies.append(frequency)
        decade += 1


def _receiver_section(frequency: np.ndarray, corner: float, q: float) -> np.ndarray:
    """Response of the second-order lowpass of corner `corner` and `q`."""
    ratio = np.asarray(frequency) / corner
    return 1 / (1 + 1j * ratio / q - ratio**2)


def receiver_curve(frequency: np.ndarray, corner: float, q: float) -> np.ndarray:
    """
    Response of the curve computed below a band of a receiver calibration.

    The curve is the first-order lowpass at `RECEIVER_POLE` times the
    second-order lowpass of corner frequency `corner` and quality `q`.

    Parameters
    ----------
    frequency : numpy.ndarray
        Frequencies in Hz.
    corner : float
        Corner frequency of the second-order lowpass in Hz.
    q : float
        Quality factor of the second-order lowpass.

    Returns
    -------
    numpy.ndarray
        The complex response at each frequency.
    """
    frequency = np.asarray(frequency)
    pole = 1 / (1 + 1j * frequency / RECEIVER_POLE)
    return pole * _receiver_section(frequency, corner, q)


def complete_receiver_bands(
    bands: list[tuple[np.ndarray, np.ndarray]],
) -> list[SimpleNamespace]:
    """
    Complete the bands of one channel of a binary receiver calibration.

    A binary receiver calibration holds, for each lowpass band of a
    channel, the response measured at a few frequencies. Its EMpower JSON
    export holds those records and, below the lowest recorded frequency of
    each band, values of a curve that EMpower computes. This function gives
    the table of the export from the binary records alone.

    The records at and above each band's lowest recorded frequency are the
    receiver's own measurements with the fixed delay `RECEIVER_DELAY`
    removed from their phase. The values below it are computed by a rule
    inferred from EMpower's exports, not published by Phoenix: the curve of
    `receiver_curve`, whose corner frequency and Q are found per band from
    the phase of the records.

    - The pole at `RECEIVER_POLE` is divided out of the records, and in
      every band after the first so is the second-order section found for
      the first band.
    - The corner frequency is where the phase of what is left crosses
      -90 degrees, interpolated linearly in log frequency between the two
      records either side, wherever in the band that is.
    - Q is the value that gives the curve the recorded phase at the lower
      of those two records. It is set to `RECEIVER_Q_LIMIT` when that value
      is above it; in the first band when the corner frequency lies in the
      lower half, on a log scale, of the interval between the two records;
      and in the later bands when the lower record lies at or above the
      band's lowpass setting, the power of ten below its highest frequency.
    - The frequencies below the band follow `receiver_extra_frequencies`.

    Only the phase of the records enters the curve. The rule reproduces
    EMpower's exports closely but not bit for bit in the second and third
    bands. The curve is tied to the records in phase at one record only, so
    it need not be continuous with them at the join, in magnitude or in
    phase.

    Parameters
    ----------
    bands : list of tuple of numpy.ndarray
        For each band, in the order of the file (first band the one of the
        highest lowpass setting), the recorded frequencies in Hz and the
        complex responses as stored in the binary file.

    Returns
    -------
    list of SimpleNamespace
        For each band, `frequency` (Hz, ascending) and `response` (complex)
        of the whole table, and the `corner_frequency` and `q` of its curve.

    Raises
    ------
    ValueError
        If a band holds fewer than two records, a frequency that is not a
        positive number or a response that is not finite, or if its phase
        does not cross -90 degrees between two of its records, or if Q found
        from the phase is not a positive number.
    """
    completed = []
    first = None
    for index, (frequency, response) in enumerate(bands):
        frequency = np.asarray(frequency, dtype=float)
        response = np.asarray(response, dtype=complex)
        if frequency.size < 2:
            raise ValueError(
                f"band {index} holds {frequency.size} record(s), and the curve "
                "below it needs two"
            )
        if not np.all(np.isfinite(frequency) & (frequency > 0)) or not np.all(
            np.isfinite(response)
        ):
            raise ValueError(
                f"band {index} holds a frequency that is not a positive number "
                "or a response that is not finite"
            )
        order = np.argsort(frequency, kind="stable")
        frequency = frequency[order]
        response = response[order] * np.exp(-2j * np.pi * frequency * RECEIVER_DELAY)

        reduced = response * (1 + 1j * frequency / RECEIVER_POLE)
        phase = np.unwrap(np.angle(reduced))
        if first is not None:
            reduced = reduced / _receiver_section(frequency, *first)
        crossing_phase = np.degrees(np.unwrap(np.angle(reduced)))
        beyond = np.flatnonzero(crossing_phase < -90)
        if beyond.size == 0 or beyond[0] == 0:
            raise ValueError(
                f"the phase of band {index} does not cross -90 degrees between "
                "two of its records"
            )
        lower = beyond[0] - 1
        f_1, f_2 = frequency[lower], frequency[lower + 1]
        fraction = (-90 - crossing_phase[lower]) / (
            crossing_phase[lower + 1] - crossing_phase[lower]
        )
        corner = f_1 * (f_2 / f_1) ** fraction

        if first is None:
            set_aside = corner < np.sqrt(f_1 * f_2)
        else:
            set_aside = f_1 >= 10 ** np.floor(np.log10(frequency.max()))
        if set_aside:
            q = RECEIVER_Q_LIMIT
        else:
            ratio = f_1 / corner
            lag = -phase[lower]
            q = ratio * np.cos(lag) / ((1 - ratio**2) * np.sin(lag))
            if not np.isfinite(q) or q <= 0:
                raise ValueError(
                    f"the phase of band {index} at {f_1:g} Hz gives no positive Q"
                )
            q = min(q, RECEIVER_Q_LIMIT)
        if first is None:
            first = (corner, q)

        extra = receiver_extra_frequencies(frequency[0])
        completed.append(
            SimpleNamespace(
                frequency=np.concatenate([extra, frequency]),
                response=np.concatenate([receiver_curve(extra, corner, q), response]),
                corner_frequency=float(corner),
                q=float(q),
            )
        )
    return completed


class PhoenixCalibration:
    """
    Phoenix Geophysics calibration data reader and filter manager.

    This class reads Phoenix calibration files in JSON format and provides
    access to frequency response filters for different channels and lowpass
    filter settings. It supports both receiver and sensor calibration files.
    A sensor calibration can be given as the EMpower JSON export (.scal.json)
    or as the binary file (.scal); both give the same filters. A receiver
    calibration can be given as the JSON export (.rxcal.json) or as the
    binary file (.rxcal); from the binary, the values below each band's
    lowest recorded frequency are computed (see `complete_receiver_bands`).

    Parameters
    ----------
    cal_fn : str or pathlib.Path, optional
        Path to the calibration file to read. If provided, the file will be
        loaded automatically during initialization.
    **kwargs : Any
        Additional keyword arguments that will be set as instance attributes.

    Attributes
    ----------
    obj : Any or None
        The parsed calibration object containing all calibration data.
    """

    def __init__(self, cal_fn: str | Path | None = None, **kwargs: Any) -> None:
        self.obj: Any = None
        self.logger = logger

        for key, value in kwargs.items():
            setattr(self, key, value)

        self.cal_fn = cal_fn

    def __str__(self) -> str:
        """String representation of PhoenixCalibration."""
        lines = ["Phoenix Response Filters"]
        return "\n".join(lines)

    def __repr__(self) -> str:
        """Detailed string representation of PhoenixCalibration."""
        return self.__str__()

    @property
    def cal_fn(self) -> Path:
        """
        Path to the calibration file.

        Returns
        -------
        pathlib.Path
            The path to the calibration file.
        """
        return self._cal_fn

    @cal_fn.setter
    def cal_fn(self, cal_fn: str | Path | None) -> None:
        """
        Set the calibration file path and automatically read the file.

        Parameters
        ----------
        cal_fn : str, pathlib.Path, or None
            Path to the calibration file. If None, no action is taken.
            If the file exists, it will be read automatically.

        Raises
        ------
        IOError
            If the specified file does not exist.
        """
        if cal_fn is not None:
            self._cal_fn = Path(cal_fn)
            if self._cal_fn.exists():
                self.read()
            else:
                raise IOError(f"Could not find file {cal_fn}")

    @property
    def calibration_date(self) -> MTime | None:
        """
        Get the calibration date from the loaded calibration data.

        Returns
        -------
        MTime or None
            The calibration date as an MTime object, or None if no data is loaded.
        """
        if self._has_read():
            return MTime(time_stamp=self.obj.timestamp_utc)
        return None

    def _has_read(self) -> bool:
        """
        Check if calibration data has been loaded.

        Returns
        -------
        bool
            True if calibration data is loaded, False otherwise.
        """
        return self.obj is not None

    def get_max_freq(
        self, freq: NDArray[np.floating] | list[float] | np.ndarray
    ) -> int:
        """
        Calculate the maximum frequency for filter naming.

        Determines the power-of-10 frequency limit based on the maximum
        frequency in the input array. Used to name filters as
        {channel}_{max_freq}hz_lowpass.

        Parameters
        ----------
        freq : numpy.ndarray
            Array of frequency values in Hz.

        Returns
        -------
        int
            The power-of-10 frequency limit (e.g., 1000 for frequencies up to 9999 Hz).

        Examples
        --------
        >>> cal = PhoenixCalibration()
        >>> freq = np.array([1.0, 10.0, 100.0, 1500.0])
        >>> cal.get_max_freq(freq)
        1000
        """
        return int(10 ** np.floor(np.log10(np.array(freq).max())))

    @property
    def base_filter_name(self) -> str | None:
        """
        Generate the base filter name from instrument information.

        Creates a standardized filter name prefix based on the instrument
        type, model, and serial number from the calibration data.

        Returns
        -------
        str or None
            Base filter name in format "{instrument_type}_{instrument_model}_{serial}"
            converted to lowercase, or None if no data is loaded.

        Examples
        --------
        >>> cal = PhoenixCalibration("calibration.json")
        >>> cal.base_filter_name
        'mtu-5c_rmt03-j_666'
        """
        if self._has_read():
            return (
                f"{self.obj.instrument_type}_"
                f"{self.obj.instrument_model}_"
                f"{self.obj.inst_serial}"
            ).lower()
        return None

    def get_filter_lp_name(self, channel: str, max_freq: int) -> str:
        """
        Generate a lowpass filter name for a specific channel and frequency.

        Creates a standardized filter name for receiver calibration filters
        in the format: {base_filter_name}_{channel}_{max_freq}hz_lowpass

        Parameters
        ----------
        channel : str
            Channel identifier (e.g., 'e1', 'h2').
        max_freq : int
            Maximum frequency in Hz for the lowpass filter.

        Returns
        -------
        str
            Complete lowpass filter name in lowercase.

        Examples
        --------
        >>> cal = PhoenixCalibration("calibration.json")
        >>> cal.get_filter_lp_name("e1", 1000)
        'mtu-5c_rmt03-j_666_e1_1000hz_lowpass'
        """
        return f"{self.base_filter_name}_{channel}_{max_freq}hz_lowpass".lower()

    def get_filter_sensor_name(self, sensor: str) -> str:
        """
        Generate a sensor filter name for a specific sensor.

        A coil is named for its own serial, in the format
        coil_{sensor}_response. The receiver in the file is the one the
        coil was calibrated on, not the one that recorded with it, so it is
        left out of the name.

        Parameters
        ----------
        sensor : str
            Sensor identifier or serial number.

        Returns
        -------
        str
            Complete sensor filter name in lowercase.

        Examples
        --------
        >>> cal = PhoenixCalibration("calibration.json")
        >>> cal.get_filter_sensor_name("50001")
        'coil_50001_response'
        """
        return f"coil_{sensor}_response".lower()

    def read(self, cal_fn: str | Path | None = None) -> None:
        """
        Read and parse a Phoenix calibration file.

        Loads calibration data from a JSON file and creates frequency response
        filters for each channel and frequency band. The method creates channel
        attributes (e.g., self.e1, self.h2) containing either:
        - Dictionary of filters by frequency (receiver calibration)
        - Single filter object (sensor calibration)

        A binary calibration (.scal or .rxcal), known by its first four
        bytes or its suffix, is read with `read_binary` into the same object
        that the JSON export gives.

        Parameters
        ----------
        cal_fn : str, pathlib.Path, or None, optional
            Path to the calibration file to read. If None, uses the previously
            set calibration file path.

        Raises
        ------
        IOError
            If the calibration file cannot be found or read.
        ValueError
            If the file is neither JSON nor a binary calibration, or is a
            binary calibration that `read_binary` cannot read.

        Notes
        -----
        The method automatically determines calibration type based on file_type:
        - "receiver calibration": Creates multiple filters per channel by frequency
        - "sensor calibration": Creates single filter per channel
        """
        if cal_fn is not None:
            self._cal_fn = Path(cal_fn)

        if not self.cal_fn.exists():
            raise IOError(f"Could not find {self.cal_fn}")

        if self._is_binary():
            self.obj = self.read_binary()
        else:
            try:
                self.obj = read_json_to_object(self.cal_fn)
            except (UnicodeDecodeError, json.JSONDecodeError) as error:
                raise ValueError(
                    f"{self.cal_fn} is neither an EMpower JSON calibration nor "
                    "a binary calibration (.scal, .rxcal)."
                ) from error

        for channel in self.obj.cal_data:
            comp = channel.tag.lower()
            ch_cal_dict = {}
            for cal in channel.chan_data:
                ch_fap = FrequencyResponseTableFilter()  # type: ignore
                ch_fap.frequencies = cal.freq_Hz
                ch_fap.amplitudes = cal.magnitude
                ch_fap.phases = np.deg2rad(cal.phs_deg)

                max_freq = self.get_max_freq(ch_fap.frequencies)
                if self.obj.file_type in ["receiver calibration"]:
                    ch_fap.name = self.get_filter_lp_name(comp, max_freq)
                else:
                    ch_fap.name = self.get_filter_sensor_name(self.obj.sensor_serial)
                ch_fap.calibration_date = self.obj.timestamp_utc
                computed_below = getattr(cal, "computed_below_Hz", None)
                if isinstance(computed_below, float):
                    # kept with the filter, so an archive built from it says so
                    ch_fap.comments = (
                        "From a binary receiver calibration (.rxcal). The values "
                        f"below {computed_below:g} Hz were computed by mt_io "
                        "(complete_receiver_bands), not recorded by the receiver."
                    )
                ch_cal_dict[max_freq] = ch_fap
                ch_fap.units_in = "Volt"
                ch_fap.units_out = "Volt"

            if "sensor" in self.obj.file_type:
                # the coil gives millivolts for a field in nanotesla
                ch_fap.units_in = "nanoTesla"
                ch_fap.units_out = "milliVolt"
                setattr(self, comp, ch_fap)

            else:
                setattr(self, comp, ch_cal_dict)

    def _is_binary(self) -> bool:
        """
        Check if the calibration file is a binary EMpower file.

        A binary file begins with 05 (coil) or 06 (receiver), the firmware
        generation and 00 01, or is named .scal or .rxcal; the JSON exports
        are named .scal.json and .rxcal.json.

        Returns
        -------
        bool
            True if the file is to be read as a binary calibration.
        """
        with open(self.cal_fn, "rb") as fid:
            signature = fid.read(4)
        if (
            len(signature) == 4
            and signature[0] in [BINARY_COIL, BINARY_RECEIVER]
            and signature[2:] == BINARY_TAIL
        ):
            return True
        return self.cal_fn.suffix.lower() in BINARY_SUFFIXES

    @staticmethod
    def _get_binary_text(data: bytes, start: int, length: int = 10) -> str:
        """
        Get a text field of a binary calibration, padded with zero bytes.

        Parameters
        ----------
        data : bytes
            Contents of the binary calibration file.
        start : int
            Byte where the field starts.
        length : int, optional
            Length of the field in bytes, by default 10.

        Returns
        -------
        str
            The text up to the first zero byte.
        """
        field = data[start : start + length].split(b"\x00")[0]
        return field.decode("ascii", errors="replace").strip()

    def read_binary(self, cal_fn: str | Path | None = None) -> SimpleNamespace:
        """
        Read a binary calibration (.scal or .rxcal) into the form of its JSON export.

        The layout is the same in the files of every firmware generation
        seen (05, 06 and 07), for the MTC-150 and MTC-155 coils and for
        receivers of five and eight channels. The number of records in each
        band comes from that band's header; it has differed between
        firmware generations, not between coil models. A file is read when
        it begins with 05 (a coil) or 06 (a receiver), a generation and
        00 01, and the header, the channel blocks, the band headers and the
        records account for every byte of it. A file of a generation not
        seen before is read with a warning; for a receiver file the warning
        also says that the values below its recorded frequencies come from
        the rule found on the generations seen, which has not been compared
        with an EMpower export of that generation. Offsets are in bytes from
        the start of the file, of the channel block or of the band; bytes
        not listed are not read.

        - header, 256 bytes: 05 (coil) or 06 (receiver) at 0, the firmware
          generation at 1, 00 01 at 2, calibration time (uint32, Unix
          seconds) at 4, serial of the receiver (for a coil, the receiver
          it was calibrated on) at 8, its timing-board firmware at 49, coil
          serial at 59 and coil model at 69 (coil files only), latitude,
          longitude and altitude (float32) at 111, receiver model code at
          125. Text fields are 10 bytes, padded with zero bytes.
        - channel blocks, one in a coil file and one per channel in a
          receiver file, each sized by its bands: channel tag (2 bytes) at
          30, number of bands at 71, the bands from 72.
        - each band: its index at 0, number of records at 11, the records
          from 12.
        - each record, 32 bytes: frequency, real and imaginary part of the
          response (float32) at 0, 4 and 8.

        A coil file holds its whole table: the magnitude is the modulus of
        the response and the phase its argument in degrees, with the
        records in ascending frequency, as in the JSON export. A receiver
        file holds, for each lowpass band of a channel, the records at and
        above the lowest frequency of the band only; the table of each band
        is completed by `complete_receiver_bands`, so that the values below
        that frequency are computed, not read, and the phase of the records
        is given without the fixed delay the export removes. Each band
        carries that frequency as ``computed_below_Hz``, and `read` writes
        it into the comments of the band's filter, so that a filter stored
        from a binary receiver file says which of its values were computed.
        The bands keep the order of the file; `read` keys each one by the
        power of ten below its highest frequency, as for the JSON export.

        Parameters
        ----------
        cal_fn : str, pathlib.Path, or None, optional
            Path to the binary calibration file. If None, uses the
            calibration file path already set.

        Returns
        -------
        SimpleNamespace
            The calibration with the attributes of the EMpower JSON export,
            and some that the export does not hold: the firmware generation
            (`firmware_generation`), the timing-board firmware of the
            receiver (`timing_firmware`) and, for a coil, the coil model
            (`sensor_model`).

        Raises
        ------
        ValueError
            If the file does not begin with 05 or 06, a firmware generation
            and 00 01; if a band index, a record count or the file length
            does not match the layout; or if a band of a receiver file does
            not fit the rule of `complete_receiver_bands`.
        """
        if cal_fn is not None:
            self._cal_fn = Path(cal_fn)

        with open(self.cal_fn, "rb") as fid:
            data = fid.read()

        signature = data[:4]
        if (
            len(signature) < 4
            or signature[0] not in [BINARY_COIL, BINARY_RECEIVER]
            or signature[2:] != BINARY_TAIL
        ):
            raise ValueError(
                f"{self.cal_fn} is not a Phoenix binary coil or receiver "
                f"calibration: it begins with {signature.hex(' ')}, where a coil "
                f"calibration begins with {BINARY_COIL:02x} and a receiver "
                f"calibration with {BINARY_RECEIVER:02x}, then the firmware "
                f"generation and {BINARY_TAIL.hex(' ')}."
            )
        is_receiver = signature[0] == BINARY_RECEIVER
        generation = signature[1]
        if len(data) < BINARY_HEADER_SIZE + BINARY_BLOCK_SIZE:
            raise ValueError(
                f"{self.cal_fn} is cut short: {len(data)} bytes cannot hold the "
                "header and the channel block."
            )

        blocks = []
        position = BINARY_HEADER_SIZE
        while position < len(data):
            if blocks and not is_receiver:
                raise ValueError(
                    f"{self.cal_fn} has {len(data) - position} bytes after its "
                    "channel block, where a coil calibration ends: the record "
                    "count is wrong or the file holds more than one channel."
                )
            if position + BINARY_BLOCK_SIZE > len(data):
                raise ValueError(
                    f"{self.cal_fn} is cut short or padded: {len(data) - position} "
                    f"bytes after channel block {len(blocks) - 1} cannot hold "
                    "another block."
                )
            tag = self._get_binary_text(data, position + 30, 2)
            n_bands = data[position + 71]
            if n_bands == 0:
                raise ValueError(f"{self.cal_fn} holds no band of records.")

            position += BINARY_BLOCK_SIZE
            bands = []
            for index in range(n_bands):
                if position + BINARY_BAND_SIZE > len(data):
                    raise ValueError(
                        f"{self.cal_fn} is cut short: band {index} runs past the "
                        "end of the file."
                    )
                if data[position] != index:
                    raise ValueError(
                        f"{self.cal_fn} has band index {data[position]} at byte "
                        f"{position}, where band {index} should be."
                    )
                n_records = data[position + 11]
                start = position + BINARY_BAND_SIZE
                position = start + n_records * BINARY_RECORD_DTYPE.itemsize
                if n_records == 0 or position > len(data):
                    raise ValueError(
                        f"{self.cal_fn} gives {n_records} records for band "
                        f"{index}, which do not fit in its {len(data)} bytes: the "
                        "file is cut short or the record count is wrong."
                    )
                records = np.frombuffer(
                    data, dtype=BINARY_RECORD_DTYPE, count=n_records, offset=start
                )
                bands.append(
                    (
                        records["frequency"].astype(float),
                        records["real"].astype(float)
                        + 1j * records["imaginary"].astype(float),
                    )
                )
            blocks.append((tag, bands))

        cal_data = []
        for tag, bands in blocks:
            if is_receiver:
                try:
                    tables = complete_receiver_bands(bands)
                except ValueError as error:
                    raise ValueError(
                        f"{self.cal_fn} cannot be read: in channel {tag}, {error}."
                    ) from error
                tables = [(table.frequency, table.response) for table in tables]
                # the lowest frequency the receiver recorded in each band
                recorded_from = [float(np.min(frequency)) for frequency, _ in bands]
            else:
                tables = []
                for frequency, response in bands:
                    order = np.argsort(frequency, kind="stable")
                    tables.append((frequency[order], response[order]))
                recorded_from = [None] * len(tables)
            chan_data = [
                SimpleNamespace(
                    num_records=len(frequency),
                    freq_Hz=frequency.tolist(),
                    magnitude=np.abs(response).tolist(),
                    phs_deg=np.degrees(np.angle(response)).tolist(),
                    computed_below_Hz=lowest,
                )
                for (frequency, response), lowest in zip(tables, recorded_from)
            ]
            cal_data.append(
                SimpleNamespace(
                    tag=tag, num_of_responses=len(chan_data), chan_data=chan_data
                )
            )

        if generation not in BINARY_GENERATIONS:
            seen = ", ".join(f"{value:02x}" for value in BINARY_GENERATIONS)
            kind = "receiver" if is_receiver else "coil"
            message = (
                f"{self.cal_fn} is a {kind} calibration of firmware generation "
                f"{generation:02x}, which has not been seen before ({seen}); "
                "its layout accounts for every byte, so it is read."
            )
            if is_receiver:
                message += (
                    " The values below its recorded frequencies are computed by "
                    "the rule found on the generations seen, which has not been "
                    "compared with an EMpower export of this generation."
                )
            self.logger.warning(message)

        latitude, longitude, altitude = struct.unpack_from("<3f", data, 111)
        instrument_model = self._get_binary_text(data, 125)
        obj = SimpleNamespace(
            file_type="receiver calibration" if is_receiver else "sensor calibration",
            inst_serial=self._get_binary_text(data, 8),
            instrument_model=instrument_model,
            instrument_type=INSTRUMENT_TYPES.get(instrument_model.split("-")[0]),
            latitude=latitude,
            longitude=longitude,
            altitude=altitude,
            timestamp_utc=struct.unpack_from("<I", data, 4)[0],
            firmware_generation=generation,
            timing_firmware=self._get_binary_text(data, 49),
            num_channels=len(cal_data),
            cal_data=cal_data,
        )
        if not is_receiver:
            obj.sensor_serial = self._get_binary_text(data, 59)
            obj.sensor_model = self._get_binary_text(data, 69)
        return obj

    def get_filter(
        self, channel: str, filter_name: str | int
    ) -> FrequencyResponseTableFilter:
        """
        Get the frequency response filter for a specific channel and filter.

        Retrieves the lowpass filter for the given channel and filter specification.
        The method automatically handles both string and integer filter names.

        Parameters
        ----------
        channel : str
            Channel identifier (e.g., 'e1', 'h2', 'h3').
        filter_name : str or int
            Filter specification, typically the lowpass frequency in Hz
            (e.g., 1000, '100', 10000).

        Returns
        -------
        FrequencyResponseTableFilter
            The frequency response filter object containing the calibration data
            for the specified channel and filter.

        Raises
        ------
        AttributeError
            If the specified channel is not found in the calibration data.
        KeyError
            If the specified filter is not found for the given channel.

        Examples
        --------
        >>> cal = PhoenixCalibration("calibration.json")
        >>> filt = cal.get_filter("e1", 1000)
        >>> print(f"Filter name: {filt.name}")
        >>> print(f"Frequency points: {len(filt.frequencies)}")
        """
        try:
            filter_name = int(filter_name)
        except ValueError:
            pass

        try:
            return getattr(self, channel)[filter_name]
        except AttributeError:
            raise AttributeError(f"Could not find {channel}")
        except KeyError:
            raise KeyError(f"Could not find lowpass filter {filter_name}")
