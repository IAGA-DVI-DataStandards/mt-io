# -*- coding: utf-8 -*-
"""
Tests for UoAReader on file sets that do not make one run, and on the
response chain arguments.

Fixtures are written here: one ASCII file per channel per stamp.
"""

from pathlib import Path

import numpy as np
import pytest

from mt_io.uoa import read_uoa

CHANNELS = ["BX", "BY", "BZ", "EX", "EY"]
SAMPLE_RATE = 10.0
N_SAMPLES = 60  # 6 s per file at 10 Hz
BAD = "not a number\n"  # a data file that will not parse


def write_edl(directory: Path, stamps, channels=CHANNELS, n_samples=N_SAMPLES):
    """One ASCII file per channel per stamp, values counting up from 1000."""
    directory.mkdir(parents=True, exist_ok=True)
    body = "\n".join(str(1000 + i) for i in range(n_samples)) + "\n"
    for stamp in stamps:
        for channel in channels:
            (directory / f"TEST01_{stamp}.{channel}").write_text(body)


def read(files, **kwargs):
    kwargs.setdefault("sample_rate", SAMPLE_RATE)
    return read_uoa(
        files,
        station_id="TEST01",
        dipole_length_ex=50.0,
        dipole_length_ey=50.0,
        **kwargs,
    )


class TestContiguity:
    def test_contiguous_list_reads(self, tmp_path):
        """Files that follow on read as one run dated from the first stamp"""
        write_edl(tmp_path, ["240101000000", "240101000006", "240101000012"])
        run = read(sorted(tmp_path.glob("TEST01_*")))
        assert run.dataset.sizes["time"] == 3 * N_SAMPLES
        assert str(run.run_metadata.time_period.start).startswith("2024-01-01T00:00:00")

    def test_channel_file_missing_mid_run(self, tmp_path):
        """EX has no file at the second stamp: its later samples would be early"""
        write_edl(tmp_path, ["240101000000", "240101000006", "240101000012"])
        (tmp_path / "TEST01_240101000006.EX").unlink()
        with pytest.raises(ValueError) as error:
            read(sorted(tmp_path.glob("TEST01_*")))
        message = str(error.value)
        assert "EX: 6.0 s missing" in message
        assert "BX" not in message

    def test_short_files_stamped_apart(self, tmp_path):
        """Files of 6 s stamped 60 s apart are not one run"""
        write_edl(tmp_path, ["240101000000", "240101000100"])
        with pytest.raises(ValueError, match="54.0 s missing"):
            read(sorted(tmp_path.glob("TEST01_*")))

    def test_two_files_with_one_stamp(self, tmp_path):
        """Two files of one channel with the same stamp are refused as an overlap"""
        write_edl(tmp_path, ["240101000000", "240101000006"])
        write_edl(tmp_path / "old", ["240101000006"], channels=["BY"])
        with pytest.raises(ValueError, match="BY: 6.0 s overlap"):
            read(sorted(tmp_path.rglob("TEST01_*")))

    def test_channel_starting_late(self, tmp_path):
        """A channel whose first file is missing is refused, naming where it starts"""
        write_edl(tmp_path, ["240101000000", "240101000006"])
        (tmp_path / "TEST01_240101000000.EY").unlink()
        with pytest.raises(ValueError, match="EY: starts at TEST01_240101000006.EY"):
            read(sorted(tmp_path.glob("TEST01_*")))

    def test_channel_one_second_late_at_one_hertz(self, tmp_path):
        """At 1 Hz a channel stamped one second after the others is refused"""
        write_edl(
            tmp_path, ["240101000000", "240101000006"], CHANNELS[:-1], n_samples=6
        )
        write_edl(tmp_path, ["240101000001", "240101000007"], ["EY"], n_samples=6)
        with pytest.raises(ValueError, match="EY: starts at TEST01_240101000001.EY"):
            read(sorted(tmp_path.glob("TEST01_*")), sample_rate=1.0)

    def test_directory_with_a_gap(self, tmp_path):
        """A folder with a gap is refused and the message points at UoACollection"""
        write_edl(tmp_path, ["240101000000", "240101000100"])
        with pytest.raises(ValueError, match="UoACollection"):
            read(tmp_path)

    def test_unreadable_file_mid_run(self, tmp_path):
        """An EX file that will not parse mid-run is named in the refusal"""
        write_edl(tmp_path, ["240101000000", "240101000006", "240101000012"])
        (tmp_path / "TEST01_240101000006.EX").write_text(BAD)
        with pytest.raises(ValueError) as error:
            read(sorted(tmp_path.glob("TEST01_*")))
        message = str(error.value)
        assert "EX: TEST01_240101000006.EX could not be read" in message
        assert "EX: 6.0 s missing" in message
        assert "BX" not in message

    def test_unreadable_last_file_of_a_channel(self, tmp_path):
        """A last EX file that will not parse is refused, not cut off without a word"""
        write_edl(tmp_path, ["240101000000", "240101000006", "240101000012"])
        (tmp_path / "TEST01_240101000012.EX").write_text(BAD)
        with pytest.raises(ValueError, match="EX: TEST01_240101000012.EX could not"):
            read(sorted(tmp_path.glob("TEST01_*")))

    def test_unreadable_only_file_of_a_channel(self, tmp_path):
        """A channel whose one file will not parse is refused, not left out"""
        write_edl(tmp_path, ["240101000000"])
        (tmp_path / "TEST01_240101000000.EY").write_text(BAD)
        with pytest.raises(ValueError, match="EY: TEST01_240101000000.EY could not"):
            read(sorted(tmp_path.glob("TEST01_*")))


class TestNULPadding:
    """ASCII files whose last write was padded with NUL bytes to a block"""

    def _warnings(self, action):
        from loguru import logger

        messages = []
        handler = logger.add(lambda m: messages.append(str(m)), level="WARNING")
        try:
            result = action()
        finally:
            logger.remove(handler)
        return result, messages

    def _pad(self, path: Path, body: bytes = None):
        """Rewrite `path` as `body` (its own bytes by default) and NUL padding"""
        body = path.read_bytes() if body is None else body
        path.write_bytes(body + bytes(4096 - len(body) % 4096))

    def test_padded_file_reads(self, tmp_path):
        """Complete lines then NUL padding read as without it, with a warning"""
        from mt_io.uoa.pr624 import count_samples

        write_edl(tmp_path, ["240101000000"])
        padded = tmp_path / "TEST01_240101000000.EX"
        self._pad(padded)
        assert count_samples(padded) == N_SAMPLES
        run, messages = self._warnings(lambda: read(sorted(tmp_path.glob("TEST01_*"))))
        assert run.dataset.sizes["time"] == N_SAMPLES
        np.testing.assert_array_equal(run.ex.ts, run.ey.ts)
        assert any("TEST01_240101000000.EX ends in NUL padding" in m for m in messages)

    def test_padded_file_mid_run(self, tmp_path):
        """A padded EX file in the middle of three reads as one run"""
        write_edl(tmp_path, ["240101000000", "240101000006", "240101000012"])
        self._pad(tmp_path / "TEST01_240101000006.EX")
        run = read(sorted(tmp_path.glob("TEST01_*")))
        assert run.dataset.sizes["time"] == 3 * N_SAMPLES

    def test_nul_inside_the_data_is_refused(self, tmp_path):
        """NUL bytes with data after them are not padding: the file is refused"""
        write_edl(tmp_path, ["240101000000", "240101000006", "240101000012"])
        middle = tmp_path / "TEST01_240101000006.EX"
        lines = middle.read_bytes().splitlines(keepends=True)
        half = len(lines) // 2
        self._pad(middle, b"".join(lines[:half]) + bytes(64) + b"".join(lines[half:]))
        with pytest.raises(
            ValueError, match="TEST01_240101000006.EX could not be read"
        ):
            read(sorted(tmp_path.glob("TEST01_*")))

    def test_all_nul_file_is_refused(self, tmp_path):
        """A file of NUL bytes alone holds no samples and is refused"""
        from mt_io.uoa.pr624 import count_samples

        write_edl(tmp_path, ["240101000000"])
        empty = tmp_path / "TEST01_240101000000.EY"
        empty.write_bytes(bytes(4096))
        with pytest.raises(ValueError, match="holds bytes but no samples"):
            count_samples(empty)
        with pytest.raises(
            ValueError, match="TEST01_240101000000.EY could not be read"
        ):
            read(sorted(tmp_path.glob("TEST01_*")))

    def test_line_cut_short_before_padding(self, tmp_path):
        """A part line before the padding is left out and not counted"""
        from mt_io.uoa.pr624 import count_samples

        write_edl(tmp_path, ["240101000000"])
        cut = tmp_path / "TEST01_240101000000.EX"
        lines = cut.read_bytes().splitlines(keepends=True)
        self._pad(cut, b"".join(lines[:-1]) + b"99")
        assert count_samples(cut) == N_SAMPLES - 1
        run = read(sorted(tmp_path.glob("TEST01_*")))
        assert run.dataset.sizes["time"] == N_SAMPLES - 1
        assert 99.0 not in run.ex.ts

    def test_no_final_newline_unchanged(self, tmp_path):
        """A file without NUL and without a final newline reads as it did"""
        write_edl(tmp_path, ["240101000000"])
        last = tmp_path / "TEST01_240101000000.EX"
        last.write_bytes(last.read_bytes().rstrip())
        run = read(sorted(tmp_path.glob("TEST01_*")))
        assert run.dataset.sizes["time"] == N_SAMPLES
        np.testing.assert_array_equal(run.ex.ts, run.ey.ts)


def write_rsp(path: Path) -> Path:
    """A normalized coil response table, amplitude about 1 in the pass band"""
    freqs = np.logspace(-3, 3, 25)
    amps = freqs / np.sqrt(freqs**2 + 0.01)
    phases = np.degrees(np.arctan2(0.1, freqs))
    rows = "\n".join(f"{f:.6e} {a:.6e} {p:.6e}" for f, a, p in zip(freqs, amps, phases))
    path.write_text("B\nfreq amp phas\n" + rows + "\n")
    return path


class TestLEMI120Chain:
    def test_sensitivity_note(self):
        """The filter note gives the sensitivity of the gain it applies"""
        from mt_io.uoa.pr624 import create_lemi120_dc_gain_filter

        f = create_lemi120_dc_gain_filter("hx")
        assert f.gain == 400000.0
        assert "400 mV/nT" in f.comments.value

    def _warnings(self, action):
        from loguru import logger

        messages = []
        handler = logger.add(lambda m: messages.append(str(m)), level="WARNING")
        try:
            result = action()
        finally:
            logger.remove(handler)
        return result, messages

    def test_default_chain_is_named(self, tmp_path):
        """No sensor_type at 1000 Hz: fluxgate chain, and a warning says so"""
        write_edl(tmp_path, ["240101000000"], n_samples=100)
        files = sorted(tmp_path.glob("TEST01_*"))
        run, messages = self._warnings(lambda: read(files, sample_rate=1000.0))
        names = [f.name for f in run.hx.channel_metadata.filters]
        assert names == ["uoa_bartington_hx"]
        assert any(
            "1000 Hz read with the Bartington fluxgate chain" in m for m in messages
        )

    def test_fluxgate_rate_is_quiet(self, tmp_path):
        """No sensor_type at 10 Hz, a fluxgate rate: no warning"""
        write_edl(tmp_path, ["240101000000"], n_samples=100)
        files = sorted(tmp_path.glob("TEST01_*"))
        for kwargs in ({}, {"sensor_type": "bartington"}):
            _, messages = self._warnings(
                lambda: read(files, sample_rate=10.0, **kwargs)
            )
            assert not any("fluxgate chain" in m for m in messages)

    def test_lemi120_chain(self, tmp_path):
        """lemi120 puts the coil response ahead of the gain, nanoTesla to microVolt"""
        write_edl(tmp_path, ["240101000000"], n_samples=100)
        rsp = write_rsp(tmp_path / "l120n.rsp")
        run = read(
            sorted(tmp_path.glob("TEST01_*")),
            sample_rate=1000.0,
            sensor_type="lemi120",
            **{f"calibration_fn_{c}": rsp for c in ("bx", "by", "bz")},
        )
        response = run.hx.channel_response
        assert response.names == ["lemi_120_hx_response", "lemi120_dc_gain_hx"]
        assert response.units_in == "nanoTesla"
        assert response.units_out == "microVolt"

    def test_unreadable_coil_file_raises(self, tmp_path):
        """A coil file that does not read raises, naming the channel"""
        write_edl(tmp_path, ["240101000000"], n_samples=100)
        bad = tmp_path / "broken.rsp"
        bad.write_text("B\nfreq amp phas\nnot a number\n")
        with pytest.raises(ValueError, match="hx coil response"):
            read(
                sorted(tmp_path.glob("TEST01_*")),
                sample_rate=1000.0,
                sensor_type="lemi120",
                calibration_fn_bx=bad,
                calibration_fn_by=bad,
                calibration_fn_bz=bad,
            )

    def test_missing_coil_file_raises(self, tmp_path):
        """A path to a coil file that does not exist raises, naming the channel"""
        write_edl(tmp_path, ["240101000000"], n_samples=100)
        missing = tmp_path / "missing.rsp"
        with pytest.raises(ValueError, match="hx coil response"):
            read(
                sorted(tmp_path.glob("TEST01_*")),
                sample_rate=1000.0,
                sensor_type="lemi120",
                calibration_fn_bx=missing,
                calibration_fn_by=missing,
                calibration_fn_bz=missing,
            )


class TestChannelGain:
    def _run(self, tmp_path, **kwargs):
        write_edl(tmp_path, ["240101000000"])
        return read(
            sorted(tmp_path.glob("TEST01_*")), sensor_type="bartington", **kwargs
        )

    def test_default_chain_unchanged(self, tmp_path):
        """With no channel_gain the chains are the ones the reader gave before"""
        run = self._run(tmp_path)
        assert run.ex.channel_response.names == [
            "uoa_dipole_ex_50.0m",
            "uoa_efield_terminal_box_gain",
        ]
        assert run.ex.channel_response.filters_list[-1].gain == 10.0
        assert run.hx.channel_response.names == ["uoa_bartington_hx"]

    def test_declared_gain_reads_smaller(self, tmp_path):
        """ex declared at x100 instead of the x10 box calibrates 10 times smaller"""
        default = self._run(tmp_path / "a")
        run = self._run(tmp_path / "b", channel_gain={"EX": 100.0, "hx": 10.0})
        assert run.ex.channel_response.names == [
            "uoa_dipole_ex_50.0m",
            "uoa_gain_ex_x100",
        ]
        assert run.ey.channel_response.names == default.ey.channel_response.names
        assert run.hx.channel_response.names == ["uoa_bartington_hx", "uoa_gain_hx_x10"]
        f = np.array([0.1, 1.0])
        for comp in ("ex", "hx"):
            ratio = np.abs(
                getattr(run, comp).channel_response.complex_response(f)
                / getattr(default, comp).channel_response.complex_response(f)
            )
            np.testing.assert_allclose(ratio, 10.0)
        np.testing.assert_array_equal(run.ex.ts, default.ex.ts)

    def test_efield_gain_still_sets_the_box(self, tmp_path):
        """efield_gain still sets the terminal box stage on ex"""
        run = self._run(tmp_path, efield_gain=1.0)
        assert run.ex.channel_response.names[-1] == "uoa_efield_terminal_box_gain"
        assert run.ex.channel_response.filters_list[-1].gain == 1.0

    def test_unknown_channel(self, tmp_path):
        """A channel_gain key that names no channel raises"""
        with pytest.raises(ValueError, match="channel_gain names 'tp'"):
            self._run(tmp_path, channel_gain={"tp": 10.0})

    @pytest.mark.parametrize(
        "gain", [0, "0", float("nan"), "ten"], ids=["zero", "text-zero", "nan", "word"]
    )
    def test_gain_that_is_not_a_gain(self, tmp_path, gain):
        """A gain of zero, as a number or as text, NaN or a word raises"""
        with pytest.raises(ValueError, match="channel_gain for 'ex'"):
            self._run(tmp_path, channel_gain={"ex": gain})

    def test_gain_given_as_text(self, tmp_path):
        """A gain written as text is read as the number it holds"""
        run = self._run(tmp_path, channel_gain={"ex": "100"})
        assert run.ex.channel_response.names[-1] == "uoa_gain_ex_x100"
        assert run.ex.channel_response.filters_list[-1].gain == 100.0


class TestRecorderIni:
    def test_recorder_ini_flags_kept(self, tmp_path):
        """read_recorder_ini keeps each channel's high gain flag and long id"""
        from mt_io.uoa import UoACollection

        (tmp_path / "config").mkdir()
        lines = ["[recorder]", "station_long_identifier=TEST01_"]
        for n, ident in enumerate(["BX", "BY", "BZ", "EX", "EY", "TP"]):
            lines += [
                f"channel_{n}_samplerate=10",
                f"channel_{n}_long_id={ident}",
                f"channel_{n}_high_gain={int(ident in ('EX', 'EY'))}",
            ]
        (tmp_path / "config" / "recorder.ini").write_text("\n".join(lines) + "\n")
        info = UoACollection(tmp_path).read_recorder_ini()
        assert info["channel_high_gain"] == {
            0: "0",
            1: "0",
            2: "0",
            3: "1",
            4: "1",
            5: "0",
        }
        assert info["channel_long_id"][3] == "EX"
        assert info["high_gain"] is True
        assert info["sample_rate"] == 10.0
