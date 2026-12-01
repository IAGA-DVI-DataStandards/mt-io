# -*- coding: utf-8 -*-
"""
Tests for UoAReader on miniSEED file sets that do not make one run.

The same cases as the ASCII sets in test_pr624_runs.py, written as one
miniSEED file per channel per stamp with obspy. A miniSEED file is dated
from its header, not from the stamp in its name.
"""

from pathlib import Path

import numpy as np
import pytest

from mt_io.uoa import read_uoa

pytest.importorskip("obspy")

CHANNELS = ["BX", "BY", "BZ", "EX", "EY"]
SAMPLE_RATE = 10.0
N_SAMPLES = 60  # 6 s per file at 10 Hz


def write_mseed(
    directory: Path, stamps, channels=CHANNELS, n_samples=N_SAMPLES, offset=0.0
):
    """One miniSEED file per channel per stamp, starting `offset` s after it."""
    from obspy import Trace, UTCDateTime

    directory.mkdir(parents=True, exist_ok=True)
    for stamp in stamps:
        start = UTCDateTime.strptime(stamp, "%y%m%d%H%M%S")
        for channel in channels:
            trace = Trace(np.arange(1000, 1000 + n_samples, dtype=np.int32))
            trace.stats.station = "TEST01"
            trace.stats.channel = channel
            trace.stats.sampling_rate = SAMPLE_RATE
            trace.stats.starttime = start + offset
            trace.write(
                str(directory / f"TEST01_{stamp}.{channel}"),
                format="MSEED",
                encoding="STEIM2",
                reclen=512,
            )


def read(files, **kwargs):
    return read_uoa(
        files,
        station_id="TEST01",
        dipole_length_ex=50.0,
        dipole_length_ey=50.0,
        sensor_type="bartington",
        **kwargs,
    )


class TestMiniSEEDContiguity:
    def test_contiguous_list_reads(self, tmp_path):
        """miniSEED files that follow on read as one run from the first header"""
        write_mseed(tmp_path, ["240101000000", "240101000006", "240101000012"])
        run = read(sorted(tmp_path.glob("TEST01_*")))
        assert run.dataset.sizes["time"] == 3 * N_SAMPLES
        assert str(run.run_metadata.time_period.start).startswith("2024-01-01T00:00:00")

    def test_channel_file_missing_mid_run(self, tmp_path):
        """EX has no file at the second stamp: its later samples would be early"""
        write_mseed(tmp_path, ["240101000000", "240101000006", "240101000012"])
        (tmp_path / "TEST01_240101000006.EX").unlink()
        with pytest.raises(ValueError) as error:
            read(sorted(tmp_path.glob("TEST01_*")))
        message = str(error.value)
        assert "EX: 6.0 s missing" in message
        assert "BX" not in message

    def test_short_files_stamped_apart(self, tmp_path):
        """miniSEED files of 6 s starting 60 s apart are not one run"""
        write_mseed(tmp_path, ["240101000000", "240101000100"])
        with pytest.raises(ValueError, match="54.0 s missing"):
            read(sorted(tmp_path.glob("TEST01_*")))

    def test_two_files_with_one_start(self, tmp_path):
        """Two miniSEED files of one channel with one start are refused as an overlap"""
        write_mseed(tmp_path, ["240101000000", "240101000006"])
        write_mseed(tmp_path / "old", ["240101000006"], channels=["BY"])
        with pytest.raises(ValueError, match="BY: 6.0 s overlap"):
            read(sorted(tmp_path.rglob("TEST01_*")))

    def test_channel_starting_late(self, tmp_path):
        """A channel whose first miniSEED file is missing is refused"""
        write_mseed(tmp_path, ["240101000000", "240101000006"])
        (tmp_path / "TEST01_240101000000.EY").unlink()
        with pytest.raises(ValueError, match="EY: starts at TEST01_240101000006.EY"):
            read(sorted(tmp_path.glob("TEST01_*")))

    def test_channel_starting_one_sample_late(self, tmp_path):
        """A channel whose files all start one sample after the others is refused"""
        stamps = ["240101000000", "240101000006"]
        write_mseed(tmp_path, stamps, channels=CHANNELS[:-1])
        write_mseed(tmp_path, stamps, channels=["EY"], offset=1 / SAMPLE_RATE)
        with pytest.raises(ValueError, match="EY: starts at TEST01_240101000000.EY"):
            read(sorted(tmp_path.glob("TEST01_*")))

    def test_dated_from_the_header(self, tmp_path):
        """A file whose name stamp is off is placed by its header start"""
        write_mseed(tmp_path, ["240101000000", "240101000006"])
        for channel in CHANNELS:
            (tmp_path / f"TEST01_240101000006.{channel}").rename(
                tmp_path / f"TEST01_240101000007.{channel}"
            )
        run = read(sorted(tmp_path.glob("TEST01_*")))
        assert run.dataset.sizes["time"] == 2 * N_SAMPLES
