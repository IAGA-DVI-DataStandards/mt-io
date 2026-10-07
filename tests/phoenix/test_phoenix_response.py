# -*- coding: utf-8 -*-
"""
Tests for the response chain of Phoenix channels.

The chain runs from the physical quantity to the volts the receiver records,
so that removing it from a channel gives milliVolt per kilometer (electric)
or nanoTesla (magnetic). The files are written here: a station folder with a
recmeta.json, one td_150 file per channel and EMpower JSON calibrations.
"""

import json
import struct
from pathlib import Path

import numpy as np
import pytest

from mt_io.phoenix import read_phoenix
from mt_io.phoenix.readers import PhoenixCalibration, PhoenixReceiverMetadata

RECORDING_ID = 1619493876
SAMPLE_RATE = 150
DIPOLE = 100.0
COIL = 50001
COIL_GAIN = 25.0


def phoenix_header(channel: int, electric: bool) -> bytes:
    """The 128 byte header of a td_150 file."""
    header = bytearray(128)
    struct.pack_into("<BBH", header, 0, 2, 2, 128)
    header[4:12] = b"MTU-5C\x00\x00"
    header[12:20] = b"10128\x00\x00\x00"
    struct.pack_into("<IBIH", header, 20, RECORDING_ID, channel, 1, 360)
    header[52] = 0x08 if electric else 0x00
    struct.pack_into("<HbBIH", header, 59, SAMPLE_RATE, 0, 4, 64, 0)
    struct.pack_into("<fff", header, 71, 20.0, 10.0, 30.0)
    return bytes(header)


def sine(n: int = 3000, freq: float = 5.0, amplitude: float = 1e-3) -> np.ndarray:
    """A sine of `amplitude` volts at `freq` Hz."""
    t = np.arange(n) / SAMPLE_RATE
    return (amplitude * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def flat_table(max_freq: float) -> dict:
    """A calibration band of magnitude 1 and zero phase up to `max_freq` Hz."""
    freq = np.logspace(-5, np.log10(max_freq), 40).tolist()
    return {
        "num_records": len(freq),
        "freq_Hz": freq,
        "magnitude": [1.0] * len(freq),
        "phs_deg": [0.0] * len(freq),
    }


def write_rxcal(path: Path) -> Path:
    """A receiver calibration with flat bands for E1 and H1."""
    bands = [flat_table(f) for f in (10240.0, 2048.0, 225.0, 15.0)]
    rxcal = {
        "file_type": "receiver calibration",
        "instrument_type": "MTU-5C",
        "instrument_model": "RMT03",
        "inst_serial": "10128",
        "timestamp_utc": 1600000000,
        "num_channels": 2,
        "cal_data": [
            {"tag": tag, "num_of_responses": 4, "chan_data": bands}
            for tag in ("E1", "H1")
        ],
    }
    path.write_text(json.dumps(rxcal))
    return path


def write_scal(path: Path, serial: int = COIL, gain: float = COIL_GAIN) -> Path:
    """A coil calibration, `gain` mV/nT at every frequency."""
    table = flat_table(10240.0)
    table["magnitude"] = [gain] * table["num_records"]
    scal = {
        "file_type": "sensor calibration",
        "instrument_type": "MTU-5C",
        "instrument_model": "RMT03",
        "inst_serial": "10001",
        "sensor_serial": str(serial),
        "timestamp_utc": 1600000000,
        "num_channels": 1,
        "cal_data": [{"tag": "H1", "num_of_responses": 1, "chan_data": [table]}],
    }
    path.write_text(json.dumps(scal))
    return path


def write_station(folder: Path) -> dict:
    """A station with an E1 and an H1 td_150 file; returns their paths."""
    folder.mkdir(parents=True, exist_ok=True)
    common = {"ga": 1, "sampleRate": SAMPLE_RATE, "lp": 10000}
    recmeta = {
        "instid": "10128",
        "start": "2021-04-27T03:24:36+00:00",
        "stop": "2021-04-27T04:24:36+00:00",
        "receiver_commercial_name": "MTU-5C",
        "receiver_model": "RMT03",
        "motherboard": {"mb_fw_ver": "1"},
        "layout": {
            "Station_Name": "MT001",
            "Survey_Name": "TEST",
            "Company_Name": "",
            "Notes": "",
            "Operator": "",
        },
        "channel_map": {"mapping": [{"idx": 0, "tag": "E1"}, {"idx": 1, "tag": "H1"}]},
        "chconfig": {
            "chans": [
                dict(
                    common,
                    tag="E1",
                    ty="E",
                    length1=DIPOLE / 2,
                    length2=DIPOLE / 2,
                    pot_p=1,
                    pot_n=1,
                ),
                dict(common, tag="H1", ty="H", serial=COIL, type_name="MTC-150"),
            ]
        },
        "timing": {
            "gps_lat": 10.0,
            "gps_lon": 20.0,
            "gps_alt": 30.0,
            "tm_drift": 0.0,
        },
    }
    (folder / "recmeta.json").write_text(json.dumps(recmeta))
    paths = {}
    for channel, (tag, electric) in enumerate((("e1", True), ("h1", False))):
        path = (
            folder
            / str(channel)
            / f"10128_{RECORDING_ID:08X}_{channel}_00000001.td_150"
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(phoenix_header(channel, electric) + sine().tobytes())
        paths[tag] = path
    return paths


@pytest.fixture
def station(tmp_path):
    """A station folder and an rxcal.json beside it."""
    paths = write_station(tmp_path / "10128_2021-04-27-032436")
    paths["rxcal"] = write_rxcal(tmp_path / "10128_5F5E1000.rxcal.json")
    return paths


class TestElectricChain:
    def test_stages_run_from_field_to_volts(self, station):
        """The dipole comes first and the receiver lowpass last"""
        ch = read_phoenix(station["e1"], rxcal_fn=station["rxcal"])
        response = ch.channel_response
        assert response.units_in == "milliVolt per kilometer"
        assert response.units_out == "Volt"
        names = response.names
        assert names[0].startswith("dipole_")
        assert names[1] == "mv_to_v"
        assert names[2].endswith("lowpass")
        assert [f.stage for f in ch.channel_metadata.filters] == [1, 2, 3]
        assert [f.name for f in ch.channel_metadata.filters] == names

    def test_gain_is_volts_per_millivolt_per_kilometer(self, station):
        """The chain gives the dipole length in km times 1e-3 V per mV/km"""
        ch = read_phoenix(station["e1"], rxcal_fn=station["rxcal"])
        gain = np.abs(ch.channel_response.complex_response(np.array([1.0])))[0]
        assert gain == pytest.approx(DIPOLE / 1000 * 1e-3, rel=1e-6)

    def test_calibrated_channel_in_millivolts_per_kilometer(self, station):
        """Removing the response divides by it and labels the result mV/km"""
        from loguru import logger

        ch = read_phoenix(station["e1"], rxcal_fn=station["rxcal"])
        messages = []
        handler = logger.add(lambda m: messages.append(str(m)), level="WARNING")
        try:
            calibrated = ch.remove_instrument_response()
        finally:
            logger.remove(handler)
        assert calibrated.channel_metadata.units == "milliVolt per kilometer"
        ratio = calibrated.ts.std() / ch.ts.std()
        assert ratio == pytest.approx(1 / (DIPOLE / 1000 * 1e-3), rel=1e-3)
        assert not any("Inverse Filter" in m for m in messages)
        assert not any("rather that expected" in m for m in messages)


class TestMagneticChain:
    def test_without_coil_ends_in_volts(self, station):
        """With no coil file the chain runs from millivolts to volts"""
        ch = read_phoenix(station["h1"], rxcal_fn=station["rxcal"])
        assert ch.channel_response.units_in == "milliVolt"
        assert ch.channel_response.units_out == "Volt"
        assert ch.channel_response.names[0] == "mv_to_v"

    def test_coil_table_from_nanotesla_to_millivolts(self, tmp_path):
        """A scal.json table takes nanoTesla in and gives milliVolt"""
        cal = PhoenixCalibration(write_scal(tmp_path / "50001_5F5E1000.scal.json"))
        assert cal.h1.units_in == "nanoTesla"
        assert cal.h1.units_out == "milliVolt"


class TestCoilResponse:
    def test_scal_fn_adds_the_coil_first(self, station, tmp_path):
        """With scal_fn the coil table leads the chain, named for the coil"""
        scal = write_scal(tmp_path / "50001_5F5E1000.scal.json")
        ch = read_phoenix(station["h1"], rxcal_fn=station["rxcal"], scal_fn=scal)
        response = ch.channel_response
        assert response.names[0] == f"coil_{COIL}_response"
        assert response.names[1:] == ["mv_to_v", ch.channel_metadata.filters[2].name]
        assert response.units_in == "nanoTesla"
        assert response.units_out == "Volt"
        gain = np.abs(response.complex_response(np.array([1.0])))[0]
        assert gain == pytest.approx(COIL_GAIN * 1e-3, rel=1e-6)

    def test_metadata_names_every_stage_built(self, station, tmp_path):
        """Each filter the channel metadata lists is in the response"""
        scal = write_scal(tmp_path / "50001_5F5E1000.scal.json")
        ch = read_phoenix(station["h1"], rxcal_fn=station["rxcal"], scal_fn=scal)
        assert [f.name for f in ch.channel_metadata.filters] == (
            ch.channel_response.names
        )

    def test_calibrated_channel_in_nanotesla(self, station, tmp_path):
        """Removing the response gives nanoTesla, divided by the coil gain"""
        scal = write_scal(tmp_path / "50001_5F5E1000.scal.json")
        ch = read_phoenix(station["h1"], rxcal_fn=station["rxcal"], scal_fn=scal)
        calibrated = ch.remove_instrument_response()
        assert calibrated.channel_metadata.units == "nanoTesla"
        ratio = calibrated.ts.std() / ch.ts.std()
        assert ratio == pytest.approx(1 / (COIL_GAIN * 1e-3), rel=1e-3)

    def test_table_named_for_the_coil(self, tmp_path):
        """The scal table is named for the coil, not the receiver it was on"""
        cal = PhoenixCalibration(write_scal(tmp_path / "50001_5F5E1000.scal.json"))
        assert cal.h1.name == f"coil_{COIL}_response"

    def test_table_under_another_tag(self, station, tmp_path):
        """A coil calibrated on another channel's input is still found"""
        scal = write_scal(tmp_path / "50001_5F5E1000.scal.json")
        raw = json.loads(scal.read_text())
        raw["cal_data"][0]["tag"] = "H2"
        scal.write_text(json.dumps(raw))
        ch = read_phoenix(station["h1"], scal_fn=scal)
        assert ch.channel_response.names[0] == f"coil_{COIL}_response"

    def test_file_of_another_coil_warns(self, station, tmp_path):
        """A scal file of another coil is named in a warning"""
        from loguru import logger

        scal = write_scal(tmp_path / "50002_5F5E1000.scal.json", serial=50002)
        messages = []
        handler = logger.add(lambda m: messages.append(str(m)), level="WARNING")
        try:
            read_phoenix(station["h1"], scal_fn=scal)
        finally:
            logger.remove(handler)
        assert any("coil 50002" in m and f"coil {COIL}" in m for m in messages)


class TestDipoleNames:
    @staticmethod
    def _dipoles(tmp_path, lengths):
        """Receiver metadata of a station with E1 and E2 of the given lengths"""
        folder = tmp_path / "station"
        write_station(folder)
        recmeta = json.loads((folder / "recmeta.json").read_text())
        e1 = recmeta["chconfig"]["chans"][0]
        e2 = dict(e1, tag="E2")
        for chan, length in zip((e1, e2), lengths):
            chan["length1"], chan["length2"] = length / 2, length / 2
        recmeta["chconfig"]["chans"].append(e2)
        recmeta["channel_map"]["mapping"].append({"idx": 2, "tag": "E2"})
        (folder / "recmeta.json").write_text(json.dumps(recmeta))
        rx = PhoenixReceiverMetadata(folder / "recmeta.json")
        return [
            next(f.name for f in m.filters if f.name.startswith("dipole_"))
            for m in (rx.e1_metadata, rx.e2_metadata)
        ]

    def test_lengths_that_differ_by_part_of_a_metre(self, tmp_path):
        """Dipoles of 48.5 m and 48 m get filters of their own"""
        assert self._dipoles(tmp_path, (48.5, 48.0)) == ["dipole_48.5m", "dipole_48m"]

    def test_whole_lengths_keep_their_names(self, tmp_path):
        """A dipole of a whole number of metres is named as before"""
        assert self._dipoles(tmp_path, (100.0, 85.0)) == ["dipole_100m", "dipole_85m"]


class TestBinaryCalibration:
    @pytest.mark.parametrize("name", ["10128_5F5E1000.rxcal", "50001_5F5E1000.scal"])
    def test_binary_file_names_the_json_export(self, tmp_path, name):
        """A binary calibration raises a ValueError asking for the JSON export"""
        fn = tmp_path / name
        fn.write_bytes(b"\x06\x06\x00\x01_\x05\xa2_10128\x00" + bytes(range(128, 256)))
        with pytest.raises(ValueError, match="EMpower JSON") as error:
            PhoenixCalibration(fn)
        assert name in str(error.value)
        assert ".rxcal.json and .scal.json" in str(error.value)


class TestPolarityFlag:
    @staticmethod
    def _station(tmp_path, flags):
        """A station whose E1 and H1 carry the given polInv flags"""
        paths = write_station(tmp_path / "station")
        recmeta_fn = tmp_path / "station" / "recmeta.json"
        recmeta = json.loads(recmeta_fn.read_text())
        for chan, flag in zip(recmeta["chconfig"]["chans"], flags):
            chan["polInv"] = flag
        recmeta_fn.write_text(json.dumps(recmeta))
        return paths

    def test_flag_kept_in_the_comments(self, tmp_path):
        """A channel with polInv true says so in its comments"""
        paths = self._station(tmp_path, (False, True))
        h1 = read_phoenix(paths["h1"])
        e1 = read_phoenix(paths["e1"])
        assert "polInv is true" in h1.channel_metadata.comments.value
        assert not e1.channel_metadata.comments.value

    def test_samples_keep_their_sign(self, tmp_path):
        """The samples of a flagged channel are as recorded"""
        paths = self._station(tmp_path, (True, True))
        for comp in ("e1", "h1"):
            ch = read_phoenix(paths[comp])
            np.testing.assert_array_equal(ch.ts, sine())
            assert "polInv is true" in ch.channel_metadata.comments.value
