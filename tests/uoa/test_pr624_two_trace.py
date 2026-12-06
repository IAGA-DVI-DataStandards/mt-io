# -*- coding: utf-8 -*-
"""
Tests for a PR6-24 miniSEED channel file holding the deployment test run
before the record.

At deployment the logger is sometimes run for a little while, stopped and
run again, so the first file of a deployment can hold a short trace under
the logger's previous station and location codes, then the record under
the new ones (for example '.abc01.Aa.bx' 1,800 samples from 05:00:00,
then '.abc07.Bb.bx' 34,200 from 05:03:00).
The record starts at the last trace; the earlier one is left out with a
warning, and the reader and count_samples agree on what is kept.

Fixtures are written here with obspy, one miniSEED file per case.

These tests fail if the two-trace file does not read as the record alone
(34,200 samples from 05:03:00, equal to the record's values), if
count_samples does not count those 34,200, if no warning names both traces,
if a file of one trace (or of two abutting pieces of one id) reads or counts
differently from before or warns, if a file whose traces overlap is read
instead of refused, if a test run ending 60 s before the record does not
read as the record, if read_uoa does not start a run at the record's
first sample, if UoACollection does not list the first file from the
record and the two files as one run, or if a file whose pieces of the
record's id overlap or leave a gap is read or counted instead of refused
(a test run in two pieces before the record must still read).
"""

from datetime import datetime, timezone

import numpy as np
import pytest

from mt_io.uoa.pr624 import count_samples, read_edl_miniseed

pytest.importorskip("obspy")

RATE = 10.0
TEST_ID = ".abc01.Aa.bx"
RECORD_ID = ".abc07.Bb.bx"
TEST_START = "2014-08-22T05:00:00"
RECORD_START = "2014-08-22T05:03:00"
TEST_N = 1800
RECORD_N = 34200


def utc(text):
    return datetime.fromisoformat(text).replace(tzinfo=timezone.utc)


def make_trace(trace_id, start, n, first):
    """One trace at 10 Hz whose values count up from `first`."""
    from obspy import Trace, UTCDateTime

    network, station, location, channel = trace_id.split(".")
    trace = Trace(np.arange(first, first + n, dtype=np.int32))
    trace.stats.network = network
    trace.stats.station = station
    trace.stats.location = location
    trace.stats.channel = channel
    trace.stats.starttime = UTCDateTime(start)
    trace.stats.sampling_rate = RATE
    return trace


def write_mseed(path, traces):
    from obspy import Stream

    Stream(traces).write(str(path), format="MSEED", encoding="STEIM2", reclen=512)
    return path


def two_trace_file(directory, record_start=RECORD_START, record_n=RECORD_N):
    """The shape of such a file: the test run, then the record."""
    return write_mseed(
        directory / "TST078b_140822050000.BX",
        [
            make_trace(TEST_ID, TEST_START, TEST_N, -50_000),
            make_trace(RECORD_ID, record_start, record_n, 1_000_000),
        ],
    )


def warnings_of(action):
    from loguru import logger

    messages = []
    handler = logger.add(lambda m: messages.append(str(m)), level="WARNING")
    try:
        result = action()
    finally:
        logger.remove(handler)
    return result, messages


class TestTwoTraceFile:
    def test_reads_the_record(self, tmp_path):
        fn = two_trace_file(tmp_path)
        data, start, rate = read_edl_miniseed(fn)
        assert data.size == RECORD_N
        assert start == utc(RECORD_START)
        assert rate == RATE
        assert np.array_equal(data, 1_000_000 + np.arange(RECORD_N, dtype=float))

    def test_count_samples_counts_the_record(self, tmp_path):
        fn = two_trace_file(tmp_path)
        assert count_samples(fn) == RECORD_N

    def test_count_samples_and_start(self, tmp_path):
        """The count, and the record's start where it is not the file's own"""
        from mt_io.uoa.pr624 import count_samples_and_start

        fn = two_trace_file(tmp_path)
        assert count_samples_and_start(fn) == (RECORD_N, utc(RECORD_START))
        one = write_mseed(
            tmp_path / "TST078b_140822060000.BX",
            [make_trace(RECORD_ID, "2014-08-22T06:00:00", 36000, 7)],
        )
        assert count_samples_and_start(one) == (36000, None)

    def test_a_rewritten_file_is_counted_again(self, tmp_path):
        """The last file's count is kept; a file changed since is read again"""
        from mt_io.uoa.pr624 import count_samples_and_start

        fn = two_trace_file(tmp_path)
        assert count_samples(fn) == RECORD_N
        write_mseed(fn, [make_trace(RECORD_ID, TEST_START, 36000, 0)])
        assert count_samples_and_start(fn) == (36000, None)
        assert count_samples(fn) == 36000

    def test_warning_names_both_traces(self, tmp_path):
        fn = two_trace_file(tmp_path)
        for action in (lambda: read_edl_miniseed(fn), lambda: count_samples(fn)):
            _, messages = warnings_of(action)
            assert len(messages) == 1, messages
            message = messages[0]
            assert fn.name in message
            for text in (
                TEST_ID,
                "2014-08-22T05:00:00",
                f"{TEST_N} samples to 2014-08-22T05:02:59.9",
                RECORD_ID,
                "2014-08-22T05:03:00",
                f"{RECORD_N} samples to 2014-08-22T05:59:59.9",
                "test run",
            ):
                assert text in message, (text, message)

    def test_test_run_ending_before_the_record_is_read_from_the_record(self, tmp_path):
        """A gap after the test run is the normal case: the later trace is read"""
        # the test run's last sample is 05:02:59.9, the record starts 60 s
        # after its end
        fn = two_trace_file(
            tmp_path, record_start="2014-08-22T05:04:00", record_n=33600
        )
        data, start, _ = read_edl_miniseed(fn)
        assert (data.size, start) == (33600, utc("2014-08-22T05:04:00"))
        assert data[0] == 1_000_000
        assert count_samples(fn) == 33600

    def test_three_traces_keep_the_last(self, tmp_path):
        fn = write_mseed(
            tmp_path / "T_140822050000.BX",
            [
                make_trace(".a.x.bx", "2014-08-22T05:00:00", 600, 0),
                make_trace(".b.y.bx", "2014-08-22T05:01:00", 600, 10_000),
                make_trace(RECORD_ID, "2014-08-22T05:02:00", 34800, 1_000_000),
            ],
        )
        (data, start, _), messages = warnings_of(lambda: read_edl_miniseed(fn))
        assert (data.size, start) == (34800, utc("2014-08-22T05:02:00"))
        assert count_samples(fn) == 34800
        assert (
            len(messages) == 1 and ".a.x.bx" in messages[0] and ".b.y.bx" in messages[0]
        )

    def test_overlapping_traces_are_refused(self, tmp_path):
        # the record starts 60 s before the test run's last sample
        fn = two_trace_file(
            tmp_path, record_start="2014-08-22T05:02:00", record_n=34800
        )
        for action in (read_edl_miniseed, count_samples):
            with pytest.raises(ValueError, match="overlap in time") as error:
                action(fn)
            message = str(error.value)
            assert fn.name in message and TEST_ID in message and RECORD_ID in message


class TestOneTrace:
    def test_one_trace_unchanged(self, tmp_path):
        fn = write_mseed(
            tmp_path / "TST078b_140822060000.BX",
            [make_trace(RECORD_ID, "2014-08-22T06:00:00", 36000, 7)],
        )
        (data, start, rate), messages = warnings_of(lambda: read_edl_miniseed(fn))
        assert (data.size, start, rate) == (36000, utc("2014-08-22T06:00:00"), RATE)
        assert np.array_equal(data, 7 + np.arange(36000, dtype=float))
        assert count_samples(fn) == 36000
        assert messages == []

    def test_pieces_of_one_id_still_join(self, tmp_path):
        """Two abutting pieces of one id are one trace, as before"""
        fn = write_mseed(
            tmp_path / "TST078b_140822060000.BX",
            [
                make_trace(RECORD_ID, "2014-08-22T06:00:00", 18000, 0),
                make_trace(RECORD_ID, "2014-08-22T06:30:00", 18000, 18000),
            ],
        )
        (data, start, _), messages = warnings_of(lambda: read_edl_miniseed(fn))
        assert (data.size, start) == (36000, utc("2014-08-22T06:00:00"))
        assert np.array_equal(data, np.arange(36000, dtype=float))
        assert count_samples(fn) == 36000
        assert messages == []


class TestPiecesOfOneId:
    """Pieces of the trace that is read have to join, for the read and the count"""

    def pieces(self, directory, second_start, second_n=18000):
        return write_mseed(
            directory / "TST078b_140822060000.BX",
            [
                make_trace(RECORD_ID, "2014-08-22T06:00:00", 18000, 0),
                make_trace(RECORD_ID, second_start, second_n, 18000),
            ],
        )

    def test_overlapping_pieces_are_refused(self, tmp_path):
        # the second piece starts 600 s before the end of the first
        fn = self.pieces(tmp_path, "2014-08-22T06:20:00")
        for action in (read_edl_miniseed, count_samples):
            with pytest.raises(ValueError, match="overlap in time") as error:
                action(fn)
            assert fn.name in str(error.value) and RECORD_ID in str(error.value)

    def test_a_piece_inside_another_is_refused(self, tmp_path):
        fn = self.pieces(tmp_path, "2014-08-22T06:10:00", second_n=600)
        for action in (read_edl_miniseed, count_samples):
            with pytest.raises(ValueError, match="overlap in time"):
                action(fn)

    def test_pieces_with_a_gap_are_refused(self, tmp_path):
        # the second piece starts 600 s after the end of the first
        fn = self.pieces(tmp_path, "2014-08-22T06:40:00")
        for action in (read_edl_miniseed, count_samples):
            with pytest.raises(ValueError, match="gap between them") as error:
                action(fn)
            assert fn.name in str(error.value) and RECORD_ID in str(error.value)

    def test_a_test_run_in_two_pieces_is_still_left_out(self, tmp_path):
        """Only the trace that is read is checked"""
        fn = write_mseed(
            tmp_path / "TST078b_140822050000.BX",
            [
                make_trace(TEST_ID, "2014-08-22T05:00:00", 300, -50_000),
                make_trace(TEST_ID, "2014-08-22T05:01:00", 600, -40_000),
                make_trace(RECORD_ID, RECORD_START, RECORD_N, 1_000_000),
            ],
        )
        data, start, _ = read_edl_miniseed(fn)
        assert (data.size, start) == (RECORD_N, utc(RECORD_START))
        assert np.array_equal(data, 1_000_000 + np.arange(RECORD_N, dtype=float))
        assert count_samples(fn) == RECORD_N

    def test_run_with_such_a_file_is_refused(self, tmp_path):
        """Not skipped as unreadable: the error names the pieces"""
        from mt_io.uoa import read_uoa

        for channel in TestRun.CHANNELS:
            cid = RECORD_ID[:-2] + channel.lower()
            write_mseed(
                tmp_path / f"TST078b_140822060000.{channel}",
                [
                    make_trace(cid, "2014-08-22T06:00:00", 18000, 0),
                    make_trace(cid, "2014-08-22T06:40:00", 18000, 18000),
                ],
            )
        with pytest.raises(ValueError, match="gap between them"):
            read_uoa(
                sorted(tmp_path.glob("TST078b_*")),
                station_id="TST078b",
                dipole_length_ex=50.0,
                dipole_length_ey=50.0,
                sensor_type="bartington",
            )


class TestRun:
    """read_uoa over the five channels: the run starts at the record"""

    CHANNELS = ("BX", "BY", "BZ", "EX", "EY")

    def write_site(self, directory, record_start=RECORD_START, record_n=RECORD_N):
        for k, channel in enumerate(self.CHANNELS):
            cid = lambda tid: tid[:-2] + channel.lower()  # noqa: E731
            write_mseed(
                directory / f"TST078b_140822050000.{channel}",
                [
                    make_trace(cid(TEST_ID), TEST_START, TEST_N, -50_000),
                    make_trace(cid(RECORD_ID), record_start, record_n, k * 1_000_000),
                ],
            )
            write_mseed(
                directory / f"TST078b_140822060000.{channel}",
                [
                    make_trace(
                        cid(RECORD_ID),
                        "2014-08-22T06:00:00",
                        36000,
                        k * 1_000_000 + record_n,
                    )
                ],
            )
        return sorted(directory.glob("TST078b_*"))

    def test_run_starts_at_the_record(self, tmp_path):
        from mt_io.uoa import read_uoa

        run = read_uoa(
            self.write_site(tmp_path),
            station_id="TST078b",
            dipole_length_ex=50.0,
            dipole_length_ey=50.0,
            sensor_type="bartington",
        )
        assert run.dataset.sizes["time"] == RECORD_N + 36000
        assert str(run.run_metadata.time_period.start).startswith("2014-08-22T05:03:00")
        assert str(run.dataset.time.values[0]).startswith("2014-08-22T05:03:00")
        assert np.array_equal(run.hx.ts, np.arange(RECORD_N + 36000, dtype=float))

    def test_run_with_an_overlapping_file_is_refused(self, tmp_path):
        """Not skipped: the files after it would be dated early"""
        from mt_io.uoa import read_uoa

        files = self.write_site(
            tmp_path, record_start="2014-08-22T05:02:00", record_n=34800
        )
        with pytest.raises(ValueError, match="overlap in time"):
            read_uoa(
                files,
                station_id="TST078b",
                dipole_length_ex=50.0,
                dipole_length_ey=50.0,
                sensor_type="bartington",
            )


class TestCollection:
    """UoACollection lists the first file from the record, as it is read"""

    def listing(self, directory):
        from mt_io.uoa import UoACollection

        TestRun().write_site(directory)
        collection = UoACollection(directory)
        collection.sample_rate = RATE
        return collection.to_dataframe()

    def test_first_file_is_listed_from_the_record(self, tmp_path):
        df = self.listing(tmp_path)
        first = df[df.fn.map(lambda fn: "140822050000" in fn.name)]
        assert len(first) == len(TestRun.CHANNELS)
        assert set(first.n_samples) == {RECORD_N}
        assert {str(start)[:19] for start in first.start} == {"2014-08-22 05:03:00"}
        assert {str(end)[:19] for end in first.end} == {"2014-08-22 06:00:00"}

    def test_the_record_is_one_run(self, tmp_path):
        """Dated from its name the first file ends short of the next one"""
        df = self.listing(tmp_path)
        assert df.run.nunique() == 1
        assert str(df.start.min())[:19] == "2014-08-22 05:03:00"

    def test_a_one_trace_file_is_listed_from_its_name(self, tmp_path):
        df = self.listing(tmp_path)
        second = df[df.fn.map(lambda fn: "140822060000" in fn.name)]
        assert set(second.n_samples) == {36000}
        assert {str(start)[:19] for start in second.start} == {"2014-08-22 06:00:00"}
