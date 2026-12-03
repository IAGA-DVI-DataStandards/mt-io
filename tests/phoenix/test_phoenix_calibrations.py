# -*- coding: utf-8 -*-
"""
Pytest test suite for Phoenix Geophysics calibration functionality.

@author: jpeacock
"""

from __future__ import annotations

import json
import struct
import tempfile
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import pytest
from mt_metadata.common.mttime import MTime
from mt_metadata.timeseries.filters import FrequencyResponseTableFilter

from mt_io.phoenix.readers import PhoenixCalibration

try:
    import mth5_test_data

    phx_data_path = mth5_test_data.get_test_data_path("phoenix") / "sample_data"
    has_test_data = True
except ImportError:
    has_test_data = False


# =============================================================================
# Fixtures
# =============================================================================


@pytest.fixture
def cal_file_path():
    """Fixture providing path to the example calibration file."""
    return phx_data_path / "10128_rxcal.json"


@pytest.fixture
def phoenix_calibration(cal_file_path):
    """Fixture providing a PhoenixCalibration instance with loaded data."""
    return PhoenixCalibration(cal_file_path)


@pytest.fixture
def sample_cal_data():
    """Fixture providing sample calibration data for testing."""
    return {
        "altitude": 0.0,
        "empower_version": "2.9.0.11",
        "file_type": "receiver calibration",
        "file_version": "1.0",
        "inst_serial": "666",
        "instrument_model": "RMT03-J",
        "instrument_type": "MTU-5C",
        "latitude": 0.0,
        "longitude": 0.0,
        "manufacturer": "Phoenix Geophysics",
        "num_channels": 5,
        "timestamp_utc": 1685730408,
        "cal_data": [
            {
                "tag": "E1",
                "num_of_responses": 1,
                "chan_data": [
                    {
                        "num_records": 5,
                        "freq_Hz": [1.0, 10.0, 100.0, 1000.0, 10000.0],
                        "magnitude": [1.0, 1.0, 1.0, 1.0, 1.0],
                        "phs_deg": [0.0, -1.0, -2.0, -3.0, -4.0],
                    }
                ],
            }
        ],
    }


@pytest.fixture
def temp_cal_file(sample_cal_data):
    """Fixture creating a temporary calibration file for testing."""
    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
        json.dump(sample_cal_data, f)
        temp_path = Path(f.name)

    yield temp_path

    # Cleanup
    if temp_path.exists():
        temp_path.unlink()


@pytest.fixture
def mock_calibration_object():
    """Fixture providing a mock calibration object for testing."""
    mock_obj = Mock()
    mock_obj.timestamp_utc = 1685730408
    mock_obj.instrument_type = "MTU-5C"
    mock_obj.instrument_model = "RMT03-J"
    mock_obj.inst_serial = "666"
    mock_obj.file_type = "receiver calibration"
    mock_obj.sensor_serial = "test_sensor"

    # Mock calibration data
    mock_channel = Mock()
    mock_channel.tag = "E1"
    mock_cal_data = Mock()
    mock_cal_data.freq_Hz = np.array([1.0, 10.0, 100.0, 1000.0, 10000.0])
    mock_cal_data.magnitude = np.array([1.0, 1.0, 1.0, 1.0, 1.0])
    mock_cal_data.phs_deg = np.array([0.0, -1.0, -2.0, -3.0, -4.0])
    mock_channel.chan_data = [mock_cal_data]
    mock_obj.cal_data = [mock_channel]

    return mock_obj


# =============================================================================
# Test Classes
# =============================================================================


class TestPhoenixCalibrationInit:
    """Test PhoenixCalibration initialization and basic properties."""

    def test_init_without_file(self):
        """Test initialization without calibration file."""
        cal = PhoenixCalibration()
        assert cal.obj is None
        assert not hasattr(cal, "_cal_fn")

    def test_init_with_kwargs(self):
        """Test initialization with keyword arguments."""
        cal = PhoenixCalibration(test_attr="test_value", another_attr=42)
        assert hasattr(cal, "test_attr")
        assert hasattr(cal, "another_attr")
        assert getattr(cal, "test_attr") == "test_value"
        assert getattr(cal, "another_attr") == 42

    def test_init_with_valid_file(self, cal_file_path):
        """Test initialization with valid calibration file."""
        cal = PhoenixCalibration(cal_file_path)
        assert cal._cal_fn == cal_file_path
        assert cal.obj is not None

    def test_init_with_invalid_file(self):
        """Test initialization with non-existent file raises IOError."""
        with pytest.raises(IOError, match="Could not find file"):
            PhoenixCalibration("non_existent_file.json")

    def test_str_representation(self):
        """Test string representation of PhoenixCalibration."""
        cal = PhoenixCalibration()
        assert str(cal) == "Phoenix Response Filters"
        assert repr(cal) == "Phoenix Response Filters"


class TestPhoenixCalibrationProperties:
    """Test PhoenixCalibration properties and methods."""

    def test_cal_fn_property_setter_valid(self, cal_file_path):
        """Test cal_fn property setter with valid file."""
        cal = PhoenixCalibration()
        cal.cal_fn = cal_file_path
        assert cal._cal_fn == cal_file_path
        assert cal.obj is not None

    def test_cal_fn_property_setter_invalid(self):
        """Test cal_fn property setter with invalid file."""
        cal = PhoenixCalibration()
        with pytest.raises(IOError):
            cal.cal_fn = "non_existent_file.json"

    def test_cal_fn_property_setter_none(self):
        """Test cal_fn property setter with None value."""
        cal = PhoenixCalibration()
        cal.cal_fn = None
        assert not hasattr(cal, "_cal_fn")

    def test_calibration_date_property(self, phoenix_calibration):
        """Test calibration_date property returns MTime object."""
        cal_date = phoenix_calibration.calibration_date
        assert isinstance(cal_date, MTime)
        # Check that it represents the expected date (June 2, 2023)
        assert "2023-06-02" in str(cal_date)

    def test_calibration_date_property_no_data(self):
        """Test calibration_date property when no data is loaded."""
        cal = PhoenixCalibration()
        assert cal.calibration_date is None

    def test_has_read_method(self, phoenix_calibration):
        """Test _has_read method."""
        assert phoenix_calibration._has_read() is True

        cal_empty = PhoenixCalibration()
        assert cal_empty._has_read() is False

    def test_base_filter_name_property(self, phoenix_calibration):
        """Test base_filter_name property."""
        expected_name = "mtu-5c_rmt03_10128"
        assert phoenix_calibration.base_filter_name == expected_name

    def test_base_filter_name_no_data(self):
        """Test base_filter_name property when no data is loaded."""
        cal = PhoenixCalibration()
        assert cal.base_filter_name is None


class TestPhoenixCalibrationMethods:
    """Test PhoenixCalibration utility methods."""

    def test_get_max_freq_single_value(self, phoenix_calibration):
        """Test get_max_freq with single frequency value."""
        freq = np.array([1234.5])
        result = phoenix_calibration.get_max_freq(freq)
        assert result == 1000

    def test_get_max_freq_multiple_values(self, phoenix_calibration):
        """Test get_max_freq with multiple frequency values."""
        freq = np.array([1.0, 10.0, 100.0, 9999.0])
        result = phoenix_calibration.get_max_freq(freq)
        assert result == 1000

    def test_get_max_freq_edge_cases(self, phoenix_calibration):
        """Test get_max_freq with edge case frequency values."""
        test_cases = [
            (np.array([0.1]), 0),
            (np.array([1.0]), 1),
            (np.array([10.0]), 10),
            (np.array([99.9]), 10),
            (np.array([100.0]), 100),
            (np.array([999.9]), 100),
            (np.array([1000.0]), 1000),
            (np.array([10000.0]), 10000),
        ]

        for freq_array, expected in test_cases:
            result = phoenix_calibration.get_max_freq(freq_array)
            assert result == expected, f"Failed for frequency {freq_array[0]}"

    def test_get_filter_lp_name(self, phoenix_calibration):
        """Test get_filter_lp_name method."""
        result = phoenix_calibration.get_filter_lp_name("e1", 1000)
        expected = "mtu-5c_rmt03_10128_e1_1000hz_lowpass"
        assert result == expected

    def test_get_filter_sensor_name(self, phoenix_calibration):
        """Test get_filter_sensor_name method."""
        result = phoenix_calibration.get_filter_sensor_name("test_sensor")
        expected = "coil_test_sensor_response"
        assert result == expected

    @patch("mt_io.phoenix.readers.calibrations.read_json_to_object")
    def test_read_method_with_file_parameter(
        self, mock_read_json, mock_calibration_object, temp_cal_file
    ):
        """Test read method with file parameter."""
        mock_read_json.return_value = mock_calibration_object

        cal = PhoenixCalibration()
        cal.read(temp_cal_file)

        assert cal._cal_fn == temp_cal_file
        assert cal.obj == mock_calibration_object
        mock_read_json.assert_called_once_with(temp_cal_file)

    def test_read_method_file_not_exists(self):
        """Test read method with non-existent file."""
        cal = PhoenixCalibration()
        cal._cal_fn = Path("non_existent_file.json")

        with pytest.raises(IOError, match="Could not find"):
            cal.read()

    @patch("mt_io.phoenix.readers.calibrations.read_json_to_object")
    def test_read_method_receiver_calibration(
        self, mock_read_json, mock_calibration_object, temp_cal_file
    ):
        """Test read method processes receiver calibration correctly."""
        mock_read_json.return_value = mock_calibration_object

        cal = PhoenixCalibration()
        cal.read(temp_cal_file)

        # Check that channel attributes are set correctly
        assert hasattr(cal, "e1")
        e1_data = getattr(cal, "e1")
        assert isinstance(e1_data, dict)
        assert 10000 in e1_data

    @patch("mt_io.phoenix.readers.calibrations.read_json_to_object")
    def test_read_method_sensor_calibration(
        self, mock_read_json, mock_calibration_object, temp_cal_file
    ):
        """Test read method processes sensor calibration correctly."""
        # Modify mock for sensor calibration
        mock_calibration_object.file_type = "sensor calibration"
        mock_read_json.return_value = mock_calibration_object

        cal = PhoenixCalibration()
        cal.read(temp_cal_file)

        # Check that channel attribute is set as FrequencyResponseTableFilter
        assert hasattr(cal, "e1")
        e1_filter = getattr(cal, "e1")
        assert isinstance(e1_filter, FrequencyResponseTableFilter)
        assert e1_filter.units_in == "nanoTesla"
        assert e1_filter.units_out == "milliVolt"


class TestPhoenixCalibrationChannels:
    """Test channel-specific functionality."""

    @pytest.mark.parametrize("channel", ["e1", "e2", "h1", "h2", "h3"])
    def test_has_channel_attributes(self, phoenix_calibration, channel):
        """Test that all expected channels are present."""
        assert hasattr(phoenix_calibration, channel)

    @pytest.mark.parametrize("channel", ["e1", "e2", "h1", "h2", "h3"])
    @pytest.mark.parametrize("lp_filter", [10000, 1000, 100, 10])
    def test_has_lowpass_filters(self, phoenix_calibration, channel, lp_filter):
        """Test that all expected lowpass filters are present for each channel."""
        channel_data = getattr(phoenix_calibration, channel)
        assert lp_filter in channel_data.keys()

    def test_get_filter_valid_parameters(self, phoenix_calibration):
        """Test get_filter method with valid parameters."""
        fap = phoenix_calibration.get_filter("e1", 10000)
        assert isinstance(fap, FrequencyResponseTableFilter)
        assert fap.units_in == "Volt"
        assert fap.units_out == "Volt"

    def test_get_filter_string_parameter(self, phoenix_calibration):
        """Test get_filter method with string filter name."""
        fap = phoenix_calibration.get_filter("e1", "10000")
        assert isinstance(fap, FrequencyResponseTableFilter)

    def test_get_filter_properties(self, phoenix_calibration):
        """Test comprehensive properties of returned filter."""
        fap = phoenix_calibration.get_filter("e1", 10000)

        # Test basic properties
        assert fap.units_in == "Volt"
        assert fap.units_out == "Volt"
        assert fap.name == f"{phoenix_calibration.base_filter_name}_e1_10000hz_lowpass"
        assert fap.calibration_date == phoenix_calibration.obj.timestamp_utc

        # Test frequency domain data
        assert len(fap.frequencies) > 0
        assert (fap.frequencies != 0).all()
        assert len(fap.amplitudes) > 0
        assert (fap.amplitudes != 0).all()
        assert len(fap.phases) > 0
        assert (fap.phases != 0).all()

        # Test max frequency calculation
        max_freq_calculated = phoenix_calibration.get_max_freq(fap.frequencies)
        assert max_freq_calculated == 10000

    def test_get_filter_invalid_channel(self, phoenix_calibration):
        """Test get_filter method with invalid channel name."""
        with pytest.raises(AttributeError, match="Could not find bx"):
            phoenix_calibration.get_filter("bx", 100)

    def test_get_filter_invalid_filter(self, phoenix_calibration):
        """Test get_filter method with invalid filter name."""
        with pytest.raises(KeyError, match="Could not find lowpass filter 2"):
            phoenix_calibration.get_filter("e1", 2)


class TestPhoenixCalibrationFilterProperties:
    """Test detailed filter properties across all channels and frequencies."""

    @pytest.mark.parametrize("channel", ["e1", "e2", "h1", "h2", "h3"])
    @pytest.mark.parametrize("lp_filter", [10000, 1000, 100, 10])
    def test_filter_properties_comprehensive(
        self, phoenix_calibration, channel, lp_filter
    ):
        """Comprehensive test of filter properties for all channel/frequency combinations."""
        fap = phoenix_calibration.get_filter(channel, lp_filter)

        # Test basic properties
        assert fap.units_in == "Volt"
        assert fap.units_out == "Volt"
        assert (
            fap.name
            == f"{phoenix_calibration.base_filter_name}_{channel}_{lp_filter}hz_lowpass"
        )
        assert fap.calibration_date == phoenix_calibration.calibration_date

        # Test frequency domain arrays
        assert len(fap.frequencies) > 0
        assert (fap.frequencies != 0).all()
        assert len(fap.amplitudes) > 0
        assert (fap.amplitudes != 0).all()
        assert len(fap.phases) > 0

        # Test that arrays have same length
        assert len(fap.frequencies) == len(fap.amplitudes)
        assert len(fap.frequencies) == len(fap.phases)

        # Test max frequency matches filter specification
        max_freq = phoenix_calibration.get_max_freq(fap.frequencies)
        assert max_freq == lp_filter

    def test_frequency_ordering(self, phoenix_calibration):
        """Test that frequencies are properly ordered."""
        fap = phoenix_calibration.get_filter("e1", 10000)
        frequencies = fap.frequencies

        # Check that frequencies are in ascending order
        assert np.all(frequencies[:-1] <= frequencies[1:])

    def test_amplitude_values(self, phoenix_calibration):
        """Test amplitude values are within reasonable ranges."""
        fap = phoenix_calibration.get_filter("e1", 10000)
        amplitudes = fap.amplitudes

        # Amplitudes should be positive and reasonable for a calibration
        assert np.all(amplitudes > 0)
        assert np.all(amplitudes <= 2.0)  # Reasonable upper bound for calibration

    def test_phase_values(self, phoenix_calibration):
        """Test phase values are within reasonable ranges."""
        fap = phoenix_calibration.get_filter("e1", 10000)
        phases = fap.phases

        # Phases should be in reasonable range (converted from degrees to radians)
        assert np.all(np.abs(phases) <= 2 * np.pi)


class TestPhoenixCalibrationErrorHandling:
    """Test error handling and edge cases."""

    def test_initialization_with_directory_path(self):
        """Test initialization with directory path instead of file."""
        with pytest.raises(IOError):
            PhoenixCalibration(Path(__file__).parent)

    def test_get_filter_case_sensitivity(self, phoenix_calibration):
        """Test get_filter case sensitivity."""
        # Should work with lowercase
        fap1 = phoenix_calibration.get_filter("e1", 10000)
        assert isinstance(fap1, FrequencyResponseTableFilter)

        # Should fail with uppercase (depending on implementation)
        with pytest.raises(AttributeError):
            phoenix_calibration.get_filter("E1", 10000)

    def test_filter_name_generation_edge_cases(self, phoenix_calibration):
        """Test filter name generation with edge cases."""
        # Test with different sensor names
        name1 = phoenix_calibration.get_filter_sensor_name("test_sensor_123")
        expected1 = "coil_test_sensor_123_response"
        assert name1 == expected1

        # Test with special characters (should be handled gracefully)
        name2 = phoenix_calibration.get_filter_lp_name("e1", 1000)
        assert "hz_lowpass" in name2
        assert name2.islower()


class TestPhoenixCalibrationIntegration:
    """Integration tests using real calibration data."""

    def test_full_workflow_receiver_calibration(self, cal_file_path):
        """Test complete workflow for receiver calibration."""
        # Initialize and load
        cal = PhoenixCalibration(cal_file_path)

        # Verify initialization
        assert cal._has_read()
        assert isinstance(cal.calibration_date, MTime)
        assert cal.base_filter_name == "mtu-5c_rmt03_10128"

        # Test all channels exist
        for channel in ["e1", "e2", "h1", "h2", "h3"]:
            assert hasattr(cal, channel)
            channel_data = getattr(cal, channel)
            assert isinstance(channel_data, dict)

            # Test filters in each channel
            for lp_freq in [10000, 1000, 100, 10]:
                assert lp_freq in channel_data
                filter_obj = channel_data[lp_freq]
                assert isinstance(filter_obj, FrequencyResponseTableFilter)
                assert filter_obj.units_in == "Volt"
                assert filter_obj.units_out == "Volt"

    def test_data_consistency_across_channels(self, phoenix_calibration):
        """Test that data is consistent across different channels."""
        channels = ["e1", "e2", "h1", "h2", "h3"]
        frequency_sets = {}

        # Collect frequency data for each channel
        for channel in channels:
            channel_data = getattr(phoenix_calibration, channel)
            for lp_freq, filter_obj in channel_data.items():
                if lp_freq not in frequency_sets:
                    frequency_sets[lp_freq] = []
                frequency_sets[lp_freq].append(len(filter_obj.frequencies))

        # Verify consistency within each frequency band
        # (Note: Different channels may have different frequency points)
        for lp_freq, lengths in frequency_sets.items():
            # All lengths should be positive
            assert all(length > 0 for length in lengths)

    def test_calibration_date_consistency(self, phoenix_calibration):
        """Test that calibration date is consistent across all filters."""
        expected_date = phoenix_calibration.calibration_date

        for channel in ["e1", "e2", "h1", "h2", "h3"]:
            channel_data = getattr(phoenix_calibration, channel)
            for filter_obj in channel_data.values():
                assert filter_obj.calibration_date == expected_date


# =============================================================================
# Performance and Memory Tests
# =============================================================================


class TestPhoenixCalibrationPerformance:
    """Test performance and memory-related aspects."""

    def test_multiple_filter_access_performance(self, phoenix_calibration):
        """Test that multiple filter accesses don't cause memory issues."""
        # Access same filter multiple times
        filters = []
        for _ in range(10):
            fap = phoenix_calibration.get_filter("e1", 10000)
            filters.append(fap)

        # All should reference the same object (or equivalent objects)
        for fap in filters:
            assert isinstance(fap, FrequencyResponseTableFilter)
            assert (
                fap.name == f"{phoenix_calibration.base_filter_name}_e1_10000hz_lowpass"
            )

    def test_large_frequency_array_handling(self, phoenix_calibration):
        """Test handling of large frequency arrays."""
        fap = phoenix_calibration.get_filter("e1", 10000)

        # Verify arrays can handle operations
        freq_copy = np.copy(fap.frequencies)
        amp_copy = np.copy(fap.amplitudes)
        phase_copy = np.copy(fap.phases)

        assert np.array_equal(freq_copy, fap.frequencies)
        assert np.array_equal(amp_copy, fap.amplitudes)
        assert np.array_equal(phase_copy, fap.phases)


# =============================================================================
# Mock and Isolation Tests
# =============================================================================


class TestPhoenixCalibrationMocking:
    """Test using mocks for isolated testing."""

    @patch("mt_io.phoenix.readers.calibrations.read_json_to_object")
    def test_read_method_isolated(
        self, mock_read_json, mock_calibration_object, temp_cal_file
    ):
        """Test read method in isolation using mocks."""
        mock_read_json.return_value = mock_calibration_object

        cal = PhoenixCalibration()
        cal._cal_fn = temp_cal_file
        cal.read()

        # Verify method calls
        mock_read_json.assert_called_once_with(temp_cal_file)
        assert cal.obj == mock_calibration_object

    @patch("mt_io.phoenix.readers.calibrations.Path")
    def test_file_existence_check_mocked(self, mock_path):
        """Test file existence check using mocked Path."""
        mock_path_instance = Mock()
        mock_path_instance.exists.return_value = False
        mock_path.return_value = mock_path_instance

        cal = PhoenixCalibration()
        cal._cal_fn = mock_path_instance

        with pytest.raises(IOError, match="Could not find"):
            cal.read()


# =============================================================================
# Binary Coil Calibration Tests
# =============================================================================

# (frequency, real, imaginary) of a coil, in the descending order of the file
BINARY_RECORDS = [
    (10240.0, -6.75, -27.5),
    (100.0, 3.0, -4.0),
    (1.0, 0.25, 0.5),
    (0.0625, 0.0078125, 0.03125),
]


def binary_scal_bytes(records=BINARY_RECORDS, signature=b"\x05\x06\x00\x01"):
    """Bytes of a binary coil calibration of coil 50001 holding `records`."""
    header = bytearray(256)
    header[0:4] = signature
    struct.pack_into("<I", header, 4, 1600000000)
    header[8:13] = b"10001"
    header[59:64] = b"50001"
    header[69:76] = b"MTC-150"
    struct.pack_into("<3f", header, 111, 10.0, 20.0, 30.0)
    header[125:130] = b"RMT05"
    block = bytearray(72)
    block[30:32] = b"H1"
    block[71] = 1
    band = bytearray(12)
    band[11] = len(records)
    body = b"".join(struct.pack("<3f20x", *record) for record in records)
    return bytes(header + block + band) + body


@pytest.fixture
def binary_scal_file(tmp_path):
    """Fixture writing a binary coil calibration, 50001_5F5E1000.scal."""
    fn = tmp_path / "50001_5F5E1000.scal"
    fn.write_bytes(binary_scal_bytes())
    return fn


class TestPhoenixCalibrationBinary:
    """Test reading the binary coil calibration (.scal)."""

    def test_binary_coil_read_back(self, binary_scal_file):
        """A binary .scal reads back as the coil table written, ascending."""
        cal = PhoenixCalibration(binary_scal_file)
        records = np.array(sorted(BINARY_RECORDS))
        response = records[:, 1] + 1j * records[:, 2]

        assert cal.obj.file_type == "sensor calibration"
        assert cal.obj.sensor_serial == "50001"
        assert cal.obj.inst_serial == "10001"
        assert cal.obj.instrument_model == "RMT05"
        assert cal.obj.instrument_type == "MTU-8A"
        assert cal.obj.latitude == 10.0
        assert cal.calibration_date == MTime(time_stamp=1600000000)
        fap = cal.h1
        assert fap.name == "coil_50001_response"
        assert fap.units_in == "nanoTesla"
        assert fap.units_out == "milliVolt"
        assert np.array_equal(fap.frequencies, records[:, 0])
        assert np.allclose(fap.amplitudes, np.abs(response), rtol=1e-12)
        assert np.allclose(fap.phases, np.angle(response), rtol=1e-12)

    def test_binary_and_json_give_the_same_filter(self, binary_scal_file, tmp_path):
        """A .scal and its .scal.json export give the same coil filter."""
        records = np.array(sorted(BINARY_RECORDS))
        response = records[:, 1] + 1j * records[:, 2]
        json_fn = tmp_path / "50001_5F5E1000.scal.json"
        json_fn.write_text(
            json.dumps(
                {
                    "file_type": "sensor calibration",
                    "inst_serial": "10001",
                    "instrument_model": "RMT05",
                    "instrument_type": "MTU-8A",
                    "sensor_serial": "50001",
                    "timestamp_utc": 1600000000,
                    "num_channels": 1,
                    "cal_data": [
                        {
                            "tag": "H1",
                            "num_of_responses": 1,
                            "chan_data": [
                                {
                                    "num_records": len(records),
                                    "freq_Hz": records[:, 0].tolist(),
                                    "magnitude": np.abs(response).tolist(),
                                    "phs_deg": np.degrees(np.angle(response)).tolist(),
                                }
                            ],
                        }
                    ],
                }
            )
        )
        from_binary = PhoenixCalibration(binary_scal_file).h1
        from_json = PhoenixCalibration(json_fn).h1

        for attr in ["name", "units_in", "units_out", "calibration_date"]:
            assert getattr(from_binary, attr) == getattr(from_json, attr)
        assert np.array_equal(from_binary.frequencies, from_json.frequencies)
        assert np.allclose(from_binary.amplitudes, from_json.amplitudes, rtol=1e-12)
        assert np.allclose(from_binary.phases, from_json.phases, rtol=1e-12)

    @pytest.mark.parametrize(
        "signature", [b"\x07\x06\x00\x01", b"\x05\x06\x00\x02", b"\x00" * 4]
    )
    def test_wrong_signature_refused(self, tmp_path, signature):
        """A .scal of another signature is refused, naming the file."""
        fn = tmp_path / "50001_5F5E1000.scal"
        fn.write_bytes(binary_scal_bytes(signature=signature))
        with pytest.raises(ValueError, match="not a Phoenix binary coil") as error:
            PhoenixCalibration(fn)
        assert fn.name in str(error.value)

    @pytest.mark.parametrize(
        "change, message",
        [
            (lambda data: data[:-1], "cut short or the record count"),
            (lambda data: data[:256], "cut short"),
            (lambda data: data[:339] + bytes([5]) + data[340:], "record count"),
            (lambda data: data[:339] + bytes([3]) + data[340:], "bytes after"),
            (lambda data: data[:328] + bytes([1]) + data[329:], "band index 1"),
        ],
        ids=[
            "cut by one byte",
            "cut to the header",
            "record count up one",
            "record count down one",
            "band index",
        ],
    )
    def test_malformed_binary_refused(self, binary_scal_file, change, message):
        """A cut .scal, or one with a wrong count or band index, is refused."""
        binary_scal_file.write_bytes(change(binary_scal_file.read_bytes()))
        with pytest.raises(ValueError, match=message) as error:
            PhoenixCalibration(binary_scal_file)
        assert binary_scal_file.name in str(error.value)


# =============================================================================
# Binary Calibrations of Every Firmware Generation
# =============================================================================

# the timing-board firmware text at byte 49 of the files of each generation
GENERATION_FIRMWARE = {0x05: "00010029X", 0x06: "0001002FX", 0x07: "00010035X"}


def coil_records(n_records):
    """(frequency, real, imaginary) of a coil table of `n_records`, descending."""
    freq = np.logspace(np.log10(10240.0), -5, n_records)
    response = 28.0 * (1j * freq / 0.07) / (1 + 1j * freq / 0.07)
    response /= 1 + 1j * freq / 5000.0
    table = np.array([freq, response.real, response.imag], dtype=np.float32)
    return [tuple(float(value) for value in record) for record in table.T]


def generation_scal_bytes(generation, n_records, model="MTC-150"):
    """Bytes of a coil calibration of `generation` holding `n_records`."""
    data = bytearray(
        binary_scal_bytes(
            records=coil_records(n_records),
            signature=bytes([0x05, generation, 0x00, 0x01]),
        )
    )
    data[49:59] = (
        GENERATION_FIRMWARE.get(generation, "00099999X").encode().ljust(10, b"\x00")
    )
    data[69:79] = model.encode().ljust(10, b"\x00")
    return bytes(data)


def scal_json(fn, n_records):
    """Write the EMpower JSON export of a coil table of `n_records` to `fn`."""
    records = np.array(sorted(coil_records(n_records)))
    response = records[:, 1] + 1j * records[:, 2]
    fn.write_text(
        json.dumps(
            {
                "file_type": "sensor calibration",
                "inst_serial": "10001",
                "instrument_model": "RMT05",
                "instrument_type": "MTU-8A",
                "sensor_serial": "50001",
                "timestamp_utc": 1600000000,
                "num_channels": 1,
                "cal_data": [
                    {
                        "tag": "H1",
                        "num_of_responses": 1,
                        "chan_data": [
                            {
                                "num_records": len(records),
                                "freq_Hz": records[:, 0].tolist(),
                                "magnitude": np.abs(response).tolist(),
                                "phs_deg": np.degrees(np.angle(response)).tolist(),
                            }
                        ],
                    }
                ],
            }
        )
    )
    return fn


class TestPhoenixCalibrationGenerations:
    """Test the binary coil calibration of every firmware generation."""

    @pytest.mark.parametrize("n_records", [68, 75], ids=["68 records", "75 records"])
    @pytest.mark.parametrize("generation", [0x05, 0x06, 0x07], ids=["05", "06", "07"])
    def test_coil_of_each_generation(self, tmp_path, generation, n_records):
        """A coil file of each generation reads all its records and its header"""
        model = "MTC-155" if n_records == 75 else "MTC-150"
        fn = tmp_path / "50001_5F5E1000.scal"
        fn.write_bytes(generation_scal_bytes(generation, n_records, model))
        cal = PhoenixCalibration(fn)
        records = np.array(sorted(coil_records(n_records)))
        response = records[:, 1] + 1j * records[:, 2]

        assert cal.obj.firmware_generation == generation
        assert cal.obj.timing_firmware == GENERATION_FIRMWARE[generation]
        assert cal.obj.sensor_model == model
        assert cal.obj.inst_serial == "10001"
        assert cal.obj.sensor_serial == "50001"
        assert cal.obj.cal_data[0].chan_data[0].num_records == n_records
        fap = cal.h1
        assert fap.name == "coil_50001_response"
        assert np.array_equal(fap.frequencies, records[:, 0])
        assert np.allclose(fap.amplitudes, np.abs(response), rtol=1e-12)
        assert np.allclose(fap.phases, np.angle(response), rtol=1e-12)

    @pytest.mark.parametrize("generation", [0x05, 0x07], ids=["05", "07"])
    def test_same_filter_as_json_export(self, tmp_path, generation):
        """A coil file of another generation gives the filter of its JSON export"""
        fn = tmp_path / "50001_5F5E1000.scal"
        fn.write_bytes(generation_scal_bytes(generation, 75, "MTC-155"))
        from_binary = PhoenixCalibration(fn).h1
        json_fn = scal_json(tmp_path / "50001_5F5E1000.scal.json", 75)
        from_json = PhoenixCalibration(json_fn).h1

        for attr in ["name", "units_in", "units_out", "gain", "calibration_date"]:
            assert getattr(from_binary, attr) == getattr(from_json, attr)
        assert np.array_equal(from_binary.frequencies, from_json.frequencies)
        assert np.allclose(from_binary.amplitudes, from_json.amplitudes, rtol=1e-12)
        assert np.allclose(from_binary.phases, from_json.phases, rtol=1e-12)
        assert np.allclose(
            from_binary.complex_response(from_json.frequencies),
            from_json.complex_response(from_json.frequencies),
            rtol=1e-12,
        )

    def test_unknown_generation_read_with_warning(self, tmp_path):
        """A generation not seen before is read when its layout fits, with a warning"""
        from loguru import logger

        fn = tmp_path / "50001_5F5E1000.scal"
        fn.write_bytes(generation_scal_bytes(0x08, 75))
        messages = []
        handler = logger.add(lambda m: messages.append(str(m)), level="WARNING")
        try:
            cal = PhoenixCalibration(fn)
        finally:
            logger.remove(handler)
        assert cal.obj.firmware_generation == 0x08
        assert len(cal.h1.frequencies) == 75
        assert any("generation 08" in m and fn.name in m for m in messages)

    @pytest.mark.parametrize(
        "signature",
        [b"\x07\x07\x00\x01", b"\x05\x07\x01\x00", b"{\n  "],
        ids=["07 07 00 01", "05 07 01 00", "JSON"],
    )
    def test_neither_kind_refused(self, tmp_path, signature):
        """A file that is neither kind is refused, naming its first four bytes"""
        fn = tmp_path / "50001_5F5E1000.scal"
        fn.write_bytes(signature + generation_scal_bytes(0x07, 75)[4:])
        with pytest.raises(ValueError, match="not a Phoenix binary coil") as error:
            PhoenixCalibration(fn)
        assert signature.hex(" ") in str(error.value)
        assert "firmware generation" in str(error.value)

    @pytest.mark.parametrize("generation", [0x05, 0x07], ids=["05", "07"])
    @pytest.mark.parametrize(
        "change, message",
        [
            (lambda data: data[:-1], "cut short or the record count"),
            (lambda data: data[:-32], "cut short or the record count"),
            (lambda data: data + bytes(1), "bytes after"),
            (lambda data: data + bytes(32), "bytes after"),
        ],
        ids=[
            "cut by one byte",
            "cut by one record",
            "padded by one byte",
            "padded by one record",
        ],
    )
    def test_cut_or_padded_refused(self, tmp_path, generation, change, message):
        """A coil file of another generation that is cut or padded is refused"""
        fn = tmp_path / "50001_5F5E1000.scal"
        fn.write_bytes(change(generation_scal_bytes(generation, 75)))
        with pytest.raises(ValueError, match=message) as error:
            PhoenixCalibration(fn)
        assert fn.name in str(error.value)


# =============================================================================
# Binary Receiver Calibration Tests
# =============================================================================

# the constants of the curve below each band, as found against EMpower exports
RX_POLE = 9665.09
RX_DELAY = 22.0 / 15000.0
RX_STEPS = [
    1 / np.sqrt(2),
    1 / 2,
    1 / (2 * np.sqrt(2)),
    1 / 4,
    1 / (4 * np.sqrt(2)),
    1 / 8,
    1 / 10,
]
# recorded frequencies of each band in the order of a file: the first band
# descending, the others unordered
RX_FIRST_BAND = [
    10240.0,
    9600.0,
    9216.0,
    8192.0,
    7680.0,
    6400.0,
    5120.0,
    4096.0,
    3072.0,
    2048.0,
    1536.0,
    1280.0,
    1024.0,
]
RX_LATER_BANDS = [
    [1024.0, 768.0, 2048.0, 1440.0, 512.0, 432.0, 225.0, 144.0, 110.0],
    [90.0, 110.0, 225.0, 150.0, 60.0, 48.0, 32.0, 24.0, 15.0, 20.0],
    [10.0, 7.8, 15.0, 5.0, 2.0, 1.0, 0.5, 0.2, 3.0, 1.5],
]
# (corner frequency, Q) of the lowpass section of each band
RX_CURVES = [(10100.0, 1.0), (990.0, 0.6), (101.0, 0.58), (9.5, 0.7)]
RX_TAGS = ["E1", "E2", "H1", "H2", "H3"]


def rx_section(freq, corner, q):
    """Response of a second-order lowpass of `corner` and `q`."""
    ratio = np.asarray(freq) / corner
    return 1 / (1 + 1j * ratio / q - ratio**2)


def rx_curve(freq, corner, q):
    """Response of the curve below a band: the section and the fixed pole."""
    return rx_section(freq, corner, q) / (1 + 1j * np.asarray(freq) / RX_POLE)


def rx_extra_frequencies(lowest):
    """Frequencies of the computed values below a band starting at `lowest`."""
    freq = [
        lowest * step * 10.0 ** (-decade)
        for decade in range(12)
        for step in RX_STEPS
        if lowest * step * 10.0 ** (-decade) >= 1e-5 * (1 - 1e-6)
    ]
    return np.array(sorted(freq))


def rx_band(index, curves=RX_CURVES, first_band=RX_FIRST_BAND):
    """
    Recorded frequencies and responses of band `index`, as stored in a file.

    The response of a band is its section times the fixed pole, times the
    section of the first band in the later bands, with the delay added.
    Both are rounded to float32 as the file stores them.
    """
    if index == 0:
        freq = np.array(first_band, dtype=np.float32).astype(float)
    else:
        freq = np.array(RX_LATER_BANDS[index - 1], dtype=np.float32).astype(float)
    response = rx_curve(freq, *curves[index])
    if index > 0:
        response = response * rx_section(freq, *curves[0])
    response = response * np.exp(2j * np.pi * freq * RX_DELAY)
    response = response.real.astype(np.float32) + 1j * response.imag.astype(np.float32)
    return freq, response


def rx_bands(curves=RX_CURVES, first_band=RX_FIRST_BAND):
    """The four bands of a channel, as stored in a file."""
    return [rx_band(index, curves, first_band) for index in range(4)]


def rxcal_bytes(channels=None, signature=b"\x06\x06\x00\x01", model="RMT03-D"):
    """Bytes of a binary receiver calibration; `channels` maps tags to bands."""
    if channels is None:
        channels = {tag: rx_bands() for tag in RX_TAGS}
    header = bytearray(256)
    header[0:4] = signature
    struct.pack_into("<I", header, 4, 1600000000)
    header[8:13] = b"12345"
    header[49:58] = b"0001002FX"
    struct.pack_into("<3f", header, 111, 10.0, 20.0, 30.0)
    header[125 : 125 + len(model)] = model.encode()
    data = bytes(header)
    for tag, bands in channels.items():
        block = bytearray(72)
        block[30:32] = tag.encode()
        block[71] = len(bands)
        data += bytes(block)
        for index, (freq, response) in enumerate(bands):
            band = bytearray(12)
            band[0] = index
            band[11] = len(freq)
            data += bytes(band)
            data += b"".join(
                struct.pack("<3f20x", f, r.real, r.imag) for f, r in zip(freq, response)
            )
    return data


def rxcal_json(fn, channels=None, model="RMT03-D", instrument_type="MTU-5C"):
    """
    Write the JSON form of the receiver file of `rxcal_bytes` to `fn`.

    Each table holds the values of the curve with the corner frequency and Q
    that `complete_receiver_bands` finds below the band, then the recorded
    records without the delay, ascending, as an EMpower export lists them.
    """
    from mt_io.phoenix.readers.calibrations import complete_receiver_bands

    if channels is None:
        channels = {tag: rx_bands() for tag in RX_TAGS}
    cal_data = []
    for tag, bands in channels.items():
        found = complete_receiver_bands(bands)
        chan_data = []
        for (freq, response), band in zip(bands, found):
            order = np.argsort(freq)
            recorded = response[order] * np.exp(-2j * np.pi * freq[order] * RX_DELAY)
            extra = rx_extra_frequencies(freq[order][0])
            table_freq = np.concatenate([extra, freq[order]])
            table = np.concatenate(
                [rx_curve(extra, band.corner_frequency, band.q), recorded]
            )
            chan_data.append(
                {
                    "num_records": len(table_freq),
                    "freq_Hz": table_freq.tolist(),
                    "magnitude": np.abs(table).tolist(),
                    "phs_deg": np.degrees(np.angle(table)).tolist(),
                }
            )
        cal_data.append(
            {"tag": tag, "num_of_responses": len(chan_data), "chan_data": chan_data}
        )
    fn.write_text(
        json.dumps(
            {
                "file_type": "receiver calibration",
                "inst_serial": "12345",
                "instrument_model": model,
                "instrument_type": instrument_type,
                "latitude": float(np.float32(10.0)),
                "longitude": float(np.float32(20.0)),
                "altitude": float(np.float32(30.0)),
                "timestamp_utc": 1600000000,
                "num_channels": len(cal_data),
                "cal_data": cal_data,
            }
        )
    )
    return fn


class TestPhoenixCalibrationReceiverBinary:
    """Test reading the binary receiver calibration (.rxcal)."""

    @pytest.mark.parametrize(
        "tags",
        [RX_TAGS, ["E1", "E2", "H1", "H2", "H3", "H4", "H5", "H6"]],
        ids=["five channels", "eight channels"],
    )
    @pytest.mark.parametrize("generation", [0x05, 0x06, 0x07], ids=["05", "06", "07"])
    def test_records_walked_and_delay_removed(self, tmp_path, generation, tags):
        """Each band holds the computed values, then its records without the delay"""
        fn = tmp_path / "12345_00000000.rxcal"
        signature = bytes([0x06, generation, 0x00, 0x01])
        fn.write_bytes(rxcal_bytes({tag: rx_bands() for tag in tags}, signature))
        cal = PhoenixCalibration(fn)

        assert cal.obj.file_type == "receiver calibration"
        assert cal.obj.firmware_generation == generation
        assert cal.obj.num_channels == len(tags)
        assert [c.tag for c in cal.obj.cal_data] == tags
        for tag in tags:
            filters = getattr(cal, tag.lower())
            assert list(filters) == [10000, 1000, 100, 10]
            for index, key in enumerate(filters):
                freq, response = rx_band(index)
                order = np.argsort(freq)
                recorded = response[order] * np.exp(
                    -2j * np.pi * freq[order] * RX_DELAY
                )
                fap = filters[key]
                n_extra = len(rx_extra_frequencies(freq.min()))
                assert len(fap.frequencies) == n_extra + len(freq)
                assert np.all(np.diff(fap.frequencies) > 0)
                assert np.array_equal(fap.frequencies[n_extra:], freq[order])
                table = fap.amplitudes * np.exp(1j * fap.phases)
                assert np.allclose(table[n_extra:], recorded, rtol=1e-12, atol=0)

    @pytest.mark.parametrize(
        "first_band, n_extra, lowest_extra",
        [
            (RX_FIRST_BAND, 56, 1024.0 / 10 * 1e-7),
            (RX_FIRST_BAND + [768.0], 54, 768.0 / (4 * np.sqrt(2)) * 1e-7),
        ],
        ids=["from 1024 Hz", "from 768 Hz"],
    )
    def test_extra_frequencies_of_the_first_band(
        self, tmp_path, first_band, n_extra, lowest_extra
    ):
        """The first band gets the frequencies of the rule below its lowest record"""
        fn = tmp_path / "12345_00000000.rxcal"
        bands = rx_bands(first_band=first_band)
        fn.write_bytes(rxcal_bytes({tag: bands for tag in RX_TAGS}))
        fap = PhoenixCalibration(fn).e1[10000]
        lowest = min(first_band)
        extra = np.asarray(fap.frequencies[:n_extra])

        assert len(fap.frequencies) == n_extra + len(first_band)
        assert np.allclose(extra, rx_extra_frequencies(lowest), rtol=1e-12)
        assert np.isclose(extra[-1], lowest / np.sqrt(2), rtol=1e-12)
        assert np.isclose(extra[0], lowest_extra, rtol=1e-12)
        assert fap.frequencies[n_extra] == lowest

    def test_first_band_corner_recovered(self):
        """The corner frequency and Q of an exact first-band curve come back"""
        from mt_io.phoenix.readers.calibrations import complete_receiver_bands

        band = complete_receiver_bands(rx_bands())[0]
        assert np.isclose(band.corner_frequency, 10100.0, rtol=1e-4)
        assert np.isclose(band.q, 1.0, rtol=2e-3)

    def test_lower_half_sets_q_to_the_limit(self):
        """A first-band corner in the lower half of its interval gives Q of 3"""
        from mt_io.phoenix.readers.calibrations import complete_receiver_bands

        curves = [(9800.0, 1.0)] + RX_CURVES[1:]
        band = complete_receiver_bands(rx_bands(curves))[0]
        assert np.sqrt(9216.0 * 9600.0) < 9800.0 < np.sqrt(9600.0 * 10240.0)
        assert np.isclose(band.corner_frequency, 9800.0, rtol=1e-4)
        assert band.q == 3.0

    def test_upper_half_keeps_the_fitted_q(self):
        """A first-band corner in the upper half of its interval keeps its Q"""
        from mt_io.phoenix.readers.calibrations import complete_receiver_bands

        curves = [(9930.0, 0.8)] + RX_CURVES[1:]
        band = complete_receiver_bands(rx_bands(curves))[0]
        assert 9930.0 > np.sqrt(9600.0 * 10240.0)
        assert np.isclose(band.corner_frequency, 9930.0, rtol=1e-4)
        assert np.isclose(band.q, 0.8, rtol=2e-3)

    def test_q_above_the_limit_is_cut(self):
        """A fitted Q above 3 is given as 3"""
        from mt_io.phoenix.readers.calibrations import complete_receiver_bands

        curves = [(10100.0, 4.0)] + RX_CURVES[1:]
        band = complete_receiver_bands(rx_bands(curves))[0]
        assert np.isclose(band.corner_frequency, 10100.0, rtol=1e-3)
        assert band.q == 3.0

    @pytest.mark.parametrize(
        "corner, at_limit",
        [(10.5, True), (9.5, False)],
        ids=["above the setting", "below the setting"],
    )
    def test_later_band_crossing_above_its_setting(self, corner, at_limit):
        """A later band whose crossing lies above its setting record gets Q of 3"""
        from mt_io.phoenix.readers.calibrations import complete_receiver_bands

        curves = RX_CURVES[:3] + [(corner, 0.7)]
        band = complete_receiver_bands(rx_bands(curves))[3]
        assert np.isclose(band.corner_frequency, corner, rtol=3e-3)
        assert (band.q == 3.0) is at_limit
        if not at_limit:
            assert np.isclose(band.q, 0.7, rtol=1e-2)

    def test_later_band_has_the_first_section_divided_out(self):
        """A later band's corner is found with the first band's section divided out"""
        from mt_io.phoenix.readers.calibrations import complete_receiver_bands

        bands = complete_receiver_bands(rx_bands())
        assert np.isclose(bands[1].corner_frequency, 990.0, rtol=1e-3)
        assert np.isclose(bands[2].corner_frequency, 101.0, rtol=1e-3)

    def test_curve_takes_the_recorded_phase_at_the_lower_record(self):
        """The curve of a later band has the recorded phase at the lower record"""
        from mt_io.phoenix.readers.calibrations import complete_receiver_bands

        band = complete_receiver_bands(rx_bands())[1]
        freq, response = rx_band(1)
        lower = freq == np.float32(768.0)
        recorded = response[lower] * np.exp(-2j * np.pi * freq[lower] * RX_DELAY)
        curve = rx_curve(freq[lower], band.corner_frequency, band.q)
        assert np.isclose(np.angle(curve / recorded)[0], 0, atol=1e-9)

    def test_first_band_record_moves_the_later_bands(self):
        """A change to a first-band record moves the result of the later bands"""
        from mt_io.phoenix.readers.calibrations import complete_receiver_bands

        bands = rx_bands()
        before = complete_receiver_bands(bands)
        freq, response = bands[0]
        changed = response.copy()
        changed[0] *= np.exp(1j * np.radians(0.5))
        after = complete_receiver_bands([(freq, changed)] + bands[1:])

        assert freq[0] == 10240.0
        for index in range(4):
            assert after[index].corner_frequency != before[index].corner_frequency
        assert np.array_equal(after[1].frequency, before[1].frequency)
        assert not np.allclose(after[1].response, before[1].response, rtol=1e-9)

    def test_magnitudes_do_not_enter(self):
        """Scaling the magnitude of records leaves the computed values as they were"""
        from mt_io.phoenix.readers.calibrations import complete_receiver_bands

        bands = rx_bands()
        before = complete_receiver_bands(bands)
        freq, response = bands[1]
        scaled = response * 0.5
        scaled[3] *= 4.0
        first_freq, first_response = bands[0]
        after = complete_receiver_bands(
            [(first_freq, first_response * 2.0), (freq, scaled)] + bands[2:]
        )
        for index in range(4):
            n_extra = len(rx_extra_frequencies(bands[index][0].min()))
            assert after[index].corner_frequency == before[index].corner_frequency
            assert after[index].q == before[index].q
            assert np.array_equal(
                after[index].response[:n_extra], before[index].response[:n_extra]
            )

    def test_filter_comments_say_which_values_were_computed(self, tmp_path):
        """A filter from a .rxcal names the frequency its records start at"""
        fn = tmp_path / "12345_00000000.rxcal"
        fn.write_bytes(rxcal_bytes())
        json_fn = rxcal_json(tmp_path / "12345_00000000.rxcal.json")
        from_binary = PhoenixCalibration(fn)
        from_json = PhoenixCalibration(json_fn)

        for tag in RX_TAGS:
            filters = getattr(from_binary, tag.lower())
            for index, key in enumerate(filters):
                lowest = float(rx_band(index)[0].min())
                comment = filters[key].to_dict(single=True).get("comments") or ""
                assert ".rxcal" in comment
                assert f"below {lowest:g} Hz were computed" in comment
                assert "complete_receiver_bands" in comment
            # the export holds EMpower's own values: nothing to say
            for fap in getattr(from_json, tag.lower()).values():
                assert not fap.to_dict(single=True).get("comments")

    def test_coil_filter_has_no_such_comment(self, binary_scal_file):
        """A coil file holds its whole table, so its filter carries no comment"""
        cal = PhoenixCalibration(binary_scal_file)
        fap = next(v for v in vars(cal).values() if hasattr(v, "frequencies"))
        assert not fap.to_dict(single=True).get("comments")

    @pytest.mark.parametrize(
        "model, instrument_type",
        [("RMT03-D", "MTU-5C"), ("RMT05", "MTU-8A"), ("RMT08-A", "")],
    )
    def test_binary_and_json_give_the_same_filters(
        self, tmp_path, model, instrument_type
    ):
        """A .rxcal and a JSON of the same tables give the same filters"""
        fn = tmp_path / "12345_00000000.rxcal"
        fn.write_bytes(rxcal_bytes(model=model))
        json_fn = rxcal_json(
            tmp_path / "12345_00000000.rxcal.json",
            model=model,
            instrument_type=instrument_type,
        )
        from_binary = PhoenixCalibration(fn)
        from_json = PhoenixCalibration(json_fn)

        for attr in [
            "file_type",
            "inst_serial",
            "instrument_model",
            "instrument_type",
            "latitude",
            "longitude",
            "altitude",
            "timestamp_utc",
            "num_channels",
        ]:
            assert getattr(from_binary.obj, attr) == getattr(from_json.obj, attr)
        assert from_binary.base_filter_name == from_json.base_filter_name
        for tag in RX_TAGS:
            binary_filters = getattr(from_binary, tag.lower())
            json_filters = getattr(from_json, tag.lower())
            assert list(binary_filters) == list(json_filters)
            for key in json_filters:
                a, b = binary_filters[key], json_filters[key]
                for attr in [
                    "name",
                    "units_in",
                    "units_out",
                    "gain",
                    "calibration_date",
                ]:
                    assert getattr(a, attr) == getattr(b, attr)
                assert np.allclose(a.frequencies, b.frequencies, rtol=1e-12)
                assert np.allclose(a.amplitudes, b.amplitudes, rtol=1e-12)
                assert np.allclose(a.phases, b.phases, rtol=1e-12, atol=1e-12)

    def test_band_without_a_crossing_refused(self, tmp_path):
        """A band whose phase does not cross -90 degrees is refused"""
        fn = tmp_path / "12345_00000000.rxcal"
        bands = rx_bands(RX_CURVES[:3] + [(100.0, 0.7)])
        fn.write_bytes(rxcal_bytes({tag: bands for tag in RX_TAGS}))
        with pytest.raises(ValueError, match="does not cross -90 degrees") as error:
            PhoenixCalibration(fn)
        assert fn.name in str(error.value)
        assert "band 3" in str(error.value)

    def test_crossing_below_the_lowest_record_refused(self, tmp_path):
        """A band whose phase is past -90 degrees at its lowest record is refused"""
        fn = tmp_path / "12345_00000000.rxcal"
        bands = rx_bands(RX_CURVES[:3] + [(0.1, 0.7)])
        fn.write_bytes(rxcal_bytes({tag: bands for tag in RX_TAGS}))
        with pytest.raises(ValueError, match="does not cross -90 degrees") as error:
            PhoenixCalibration(fn)
        assert fn.name in str(error.value)

    def test_band_of_one_record_refused(self, tmp_path):
        """A band of a single record is refused"""
        fn = tmp_path / "12345_00000000.rxcal"
        bands = rx_bands()
        freq, response = bands[2]
        bands[2] = (freq[:1], response[:1])
        fn.write_bytes(rxcal_bytes({tag: bands for tag in RX_TAGS}))
        with pytest.raises(ValueError, match="needs two") as error:
            PhoenixCalibration(fn)
        assert fn.name in str(error.value)
        assert "band 2" in str(error.value)

    def test_unknown_generation_read_with_warning(self, tmp_path):
        """A receiver file of a generation not seen before reads, with a warning"""
        from loguru import logger

        known = tmp_path / "12345_00000000.rxcal"
        known.write_bytes(rxcal_bytes(signature=b"\x06\x07\x00\x01"))
        unknown = tmp_path / "12345_00000001.rxcal"
        unknown.write_bytes(rxcal_bytes(signature=b"\x06\x08\x00\x01"))
        messages = []
        handler = logger.add(lambda m: messages.append(str(m)), level="WARNING")
        try:
            from_known = PhoenixCalibration(known)
            from_unknown = PhoenixCalibration(unknown)
        finally:
            logger.remove(handler)

        assert from_unknown.obj.firmware_generation == 0x08
        for tag in RX_TAGS:
            known_filters = getattr(from_known, tag.lower())
            unknown_filters = getattr(from_unknown, tag.lower())
            assert list(unknown_filters) == list(known_filters)
            for key in known_filters:
                a, b = unknown_filters[key], known_filters[key]
                assert np.array_equal(a.frequencies, b.frequencies)
                assert np.array_equal(a.amplitudes, b.amplitudes)
                assert np.array_equal(a.phases, b.phases)
        warned = [m for m in messages if unknown.name in m]
        assert len(warned) == 1
        assert "receiver calibration of firmware generation 08" in warned[0]
        assert "not been compared with an EMpower export" in warned[0]
        assert not any(known.name in m for m in messages)

    @pytest.mark.parametrize(
        "signature",
        [b"\x07\x06\x00\x01", b"\x06\x06\x01\x00"],
        ids=["unknown kind", "unknown tail"],
    )
    def test_unknown_signature_refused(self, tmp_path, signature):
        """A file of neither kind is refused, naming the file"""
        fn = tmp_path / "12345_00000000.rxcal"
        fn.write_bytes(rxcal_bytes(signature=signature))
        with pytest.raises(
            ValueError, match="not a Phoenix binary coil or receiver"
        ) as error:
            PhoenixCalibration(fn)
        assert fn.name in str(error.value)

    @pytest.mark.parametrize(
        "change, message",
        [
            (lambda data: data[:-1], "cut short or the record count"),
            (lambda data: data[:-32], "cut short or the record count"),
            (lambda data: data + bytes(1), "cannot hold another block"),
            (lambda data: data + bytes(72), "holds no band"),
        ],
        ids=[
            "cut by one byte",
            "cut by one record",
            "padded by one byte",
            "padded by an empty block",
        ],
    )
    def test_file_not_ending_at_its_last_record_refused(
        self, tmp_path, change, message
    ):
        """A receiver file that does not walk to its last byte is refused"""
        fn = tmp_path / "12345_00000000.rxcal"
        fn.write_bytes(change(rxcal_bytes()))
        with pytest.raises(ValueError, match=message) as error:
            PhoenixCalibration(fn)
        assert fn.name in str(error.value)
