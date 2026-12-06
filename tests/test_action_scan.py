import numpy as np

import action_scan as ac
import shorts_pipeline as sp


def test_packet_motion_skips_keyframes_and_bins_by_second():
    lines = ["0.0,1000,K__", "0.5,10,___", "0.9,20,___", "1.2,5,___", "bad,line", "9.0,7,___"]
    m = ac.packet_motion(lines, 3)
    assert m.tolist() == [30.0, 5.0, 0.0, 0.0]


def test_rms_db():
    assert ac.rms_db([]) == 0.0
    assert ac.rms_db([0, 0]) == 0.0
    assert ac.rms_db([1000, -1000]) > ac.rms_db([10, -10])


def test_action_curve_ranks_loud_busy_seconds_high():
    motion = np.full(300, 100.0)
    loud = np.full(300, 40.0)
    motion[100:140] = 500.0
    loud[100:140] = 70.0
    motion[200:240] = 500.0          # busy but quiet
    curve = ac.action_curve(motion + np.arange(300) * 0.01, loud + np.arange(300) * 0.001)
    assert curve[120] > curve[220] > curve[20]


def test_pick_peaks_keeps_a_gap_and_skips_watched_stretches():
    curve = np.zeros(2000)
    for t, v in [(300, 9), (340, 8), (900, 7), (1500, 6), (1800, 5)]:
        curve[t] = v
    assert ac.pick_peaks(curve, 3) == [300, 900, 1500]
    assert ac.pick_peaks(curve, 3, exclude=[(850, 950)]) == [300, 1500, 1800]
    assert ac.pick_peaks(curve, 0) == []


def test_peak_stretches_and_percentile():
    assert ac.peak_stretches([30, 500], 520) == [(0.0, 90.0), (440.0, 520.0)]
    curve = np.arange(100, dtype=float)
    assert ac.percentile_of(curve, 90, 99) == 95.0
    assert ac.percentile_of(curve, 200, 210) is None


def test_stretches_wanted_env(monkeypatch):
    monkeypatch.delenv("STREAM_ACTION_STRETCHES", raising=False)
    assert ac.stretches_wanted() == 0
    monkeypatch.setenv("STREAM_ACTION_STRETCHES", "x")
    assert ac.stretches_wanted() == 0
    monkeypatch.setenv("STREAM_ACTION_STRETCHES", "15")
    assert ac.stretches_wanted() == 15


def test_runner_turns_the_scan_on():
    assert sp.child_env(90, 3, None, None, base={})["STREAM_ACTION_STRETCHES"] == "15"


def test_scan_runs_in_its_own_process_and_reads_its_result(tmp_path):
    seen = {}

    class Proc:
        def __init__(self, cmd):
            seen["cmd"] = cmd
            np.save(cmd[-1], np.array([1.0, 2.0]))

        def wait(self):
            return 0

    s = ac.start("/v.mp4", 12.5, popen=Proc)
    assert seen["cmd"][1].endswith("action_scan.py") and seen["cmd"][2:4] == ["/v.mp4", "12.5"]
    assert s.result().tolist() == [1.0, 2.0]
    import os
    assert not os.path.exists(seen["cmd"][-1])


def test_failed_scan_process_gives_none():
    class Proc:
        def __init__(self, cmd):
            pass

        def wait(self):
            return 1

    assert ac.start("/v.mp4", 1, popen=Proc).result() is None
