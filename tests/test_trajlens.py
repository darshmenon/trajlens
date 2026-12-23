import json
import math

import numpy as np
import pytest

from trajlens import __version__
from trajlens.cli import main
from trajlens.findings import Config, trajectory_findings
from trajlens.io import Trajectory, TrajError, load
from trajlens.metrics import analyze, derivatives, movements, parse_urdf_limits, rest_intervals
from trajlens.track import track

URDF = """<robot name="r">
 <joint name="a" type="revolute"><limit lower="-1" upper="1" velocity="2" effort="1"/></joint>
 <joint name="b" type="continuous"><limit velocity="3" effort="1"/></joint>
 <joint name="fix" type="fixed"/>
</robot>"""


def minjerk(n=401, T=2.0, amp=(1.0, -0.5), t0=0.0):
    t = np.linspace(0, T, n) + t0
    u = (t - t0) / T
    s = 10 * u**3 - 15 * u**4 + 6 * u**5
    return Trajectory(t, np.outer(s, amp), ["a", "b"], "synthetic", [])


def write_csv(path, tr):
    np.savetxt(path, np.column_stack([tr.t, tr.q]), delimiter=",", header="t," + ",".join(tr.names), comments="")


# ------------------------------------------------------------------ metrics

def test_parse_urdf_limits():
    lim = parse_urdf_limits(URDF)
    assert set(lim) == {"a", "b"}
    assert lim["a"]["lower"] == -1 and lim["a"]["velocity"] == 2 and not lim["a"]["continuous"]
    assert lim["b"]["continuous"] and lim["b"]["lower"] is None
    assert parse_urdf_limits("not xml") == {}


def test_derivatives_of_a_cubic():
    t = np.linspace(0, 1, 101)
    q = (t**3)[:, None]
    v, a, j = derivatives(t, q)
    assert v[50, 0] == pytest.approx(3 * 0.5**2, abs=1e-3)
    assert a[50, 0] == pytest.approx(6 * 0.5, abs=1e-3)
    assert j[50, 0] == pytest.approx(6.0, abs=1e-2)
    assert np.isnan(j[0, 0]) and np.isnan(j[-1, 0])


def test_minimum_jerk_is_near_the_analytic_cost():
    m = analyze(minjerk(1001))
    assert m["normalized_jerk"] == pytest.approx(math.sqrt(360), rel=0.03)
    assert -1.6 < m["sparc"] < -1.2
    assert m["max_speed"] == pytest.approx(1.875 * math.hypot(1.0, 0.5) / 2.0, rel=0.01)


def test_jerky_motion_scores_worse_than_smooth():
    t = np.linspace(0, 2, 201)
    lin = Trajectory(t, np.outer(np.where(t < 1, t, 1 + 0.2 * (t - 1)), [1.0, 0.5]), ["a", "b"], "x", [])
    assert analyze(lin)["normalized_jerk"] > 10 * analyze(minjerk(201))["normalized_jerk"]


def test_limit_margin_and_time_ratio():
    lim = parse_urdf_limits(URDF)
    tr = minjerk(amp=(0.9, -0.5))
    m = analyze(tr, lim)
    assert m["joints"]["a"]["pos_margin"] == pytest.approx(0.05, abs=1e-3)     # 0.1 left of a 2 rad range
    assert "pos_margin" not in m["joints"]["b"]                                # continuous
    assert m["min_time_bound_s"] == pytest.approx(max(0.9 / 2, 0.5 / 3))
    assert m["time_ratio"] == pytest.approx(2.0 / 0.45, rel=1e-6)


def test_sampling_gap_splits_segments():
    tr = minjerk(201)
    keep = np.r_[0:100, 150:201]
    cut = Trajectory(tr.t[keep], tr.q[keep], tr.names, "x", [])
    m = analyze(cut)
    assert m["segments"] == 2
    assert "SAMPLING_GAP" in [f.code for f in trajectory_findings(cut, m)]


def test_movements_split_at_rest():
    a, b = minjerk(201), minjerk(201, t0=3.0)
    t = np.r_[a.t, b.t]
    q = np.vstack([a.q, b.q + a.q[-1]])
    assert len(movements(t, q)) == 2


# ------------------------------------------------------------------ findings

def codes(tr, **kw):
    lim = parse_urdf_limits(URDF)
    m = analyze(tr, lim, **{k: v for k, v in kw.items() if k in ("acc_limit", "jerk_limit")})
    return [f.code for f in trajectory_findings(tr, m, Config(**kw), lim) if f.level != "INFO"]


def test_clean_trajectory_has_no_findings():
    assert codes(minjerk(amp=(0.5, -0.3))) == []


def test_limit_findings():
    assert "LIMIT_NEAR" in codes(minjerk(amp=(0.99, 0.1)))
    assert "LIMIT_EXCEEDED" in codes(minjerk(amp=(1.2, 0.1)))


def test_velocity_over():
    assert "VEL_OVER" in codes(minjerk(T=0.5, amp=(0.9, 0.1)))


def test_position_jump_does_not_turn_the_motion_into_a_rest():
    t = np.linspace(0.0, 16.0, 801)
    q = np.column_stack([np.sin(2 * math.pi * t / 8.0), 0.5 * np.cos(2 * math.pi * t / 8.0)])
    q[300:400, 0] += 7.0                                    # a spoofed reading: jump out and back
    m = analyze(Trajectory(t, q, ["a", "b"]))
    assert math.isfinite(m["normalized_jerk"])
    assert rest_intervals(t, q) == []


def test_jerk_spike_and_stop_start():
    t = np.linspace(0, 3, 301)
    q = np.where(t < 1.5, t, 1.5 + 4 * (t - 1.5))[:, None] * 0.1
    tr = Trajectory(t, np.column_stack([q, 0 * q]), ["a", "b"], "x", [])
    assert "JERK_SPIKE" in codes(tr)
    a = minjerk(201).q * 0.4
    q = np.vstack([a, np.repeat(a[-1:], 60, axis=0), a + a[-1]])
    stop = Trajectory(np.arange(len(q)) * 0.01, q, ["a", "b"], "x", [])
    assert "STOP_START" in codes(stop)


def test_rest_at_the_ends_is_not_a_stop():
    a = minjerk(201)
    q = np.vstack([np.zeros((100, 2)), a.q, np.repeat(a.q[-1:], 100, axis=0)])
    t = np.arange(len(q)) * 0.01
    assert "STOP_START" not in codes(Trajectory(t, q * 0.4, ["a", "b"], "x", []))


def test_noise_on_a_still_arm_is_not_motion():
    t = np.arange(1000) * 0.1
    q = np.random.default_rng(1).normal(0.0, 3e-5, (1000, 2))
    tr = Trajectory(t, q, ["a", "b"], "x", [])
    m = analyze(tr, parse_urdf_limits(URDF))
    assert m["movements"] == 0 and m["moving_time_s"] == 0 and m["time_ratio"] is None
    assert math.isnan(m["normalized_jerk"]) and math.isnan(m["sparc"])
    assert [f.code for f in trajectory_findings(tr, m)] == ["NO_MOTION"]


def test_slow_motion_above_the_floor_is_still_motion():
    tr = minjerk(2001, T=20.0, amp=(0.2, -0.1))                # peaks near 0.02 rad/s
    m = analyze(tr)
    assert m["movements"] == 1 and m["moving_time_s"] > 15
    assert "NO_MOTION" not in [f.code for f in trajectory_findings(tr, m)]


def bursty(seed=0):
    """A 0.5 rad/s motion with a 2 s stop, sampled evenly, but a few samples stamped almost on top of the previous one."""
    t = np.arange(1200) * 0.02
    s = 0.5 * np.where(t < 10, t, np.where(t < 12, 10.0, t - 2.0))
    stamp = t.copy()
    late = np.random.default_rng(seed).choice(np.arange(5, 1195, 8), 120, replace=False)
    for k in late:                                             # bursts of three nearly equal stamps
        stamp[k:k + 3] = t[k + 2] - np.array([0.0008, 0.0004, 0.0])
    return Trajectory(stamp, np.column_stack([s, 0 * s]), ["a", "b"], "x", [])


def test_timestamp_jitter_is_reported_and_does_not_turn_motion_into_rest():
    tr = bursty()
    f = trajectory_findings(tr, analyze(tr))
    assert "TIME_JITTER" in [x.code for x in f]
    rests = rest_intervals(tr.t, tr.q)
    assert len(rests) == 1
    a, b = rests[0]
    assert tr.t[a] == pytest.approx(10.0, abs=0.1) and tr.t[b] == pytest.approx(12.0, abs=0.1)


def test_regular_sampling_with_a_gap_has_no_jitter():
    tr = minjerk(201)
    keep = np.r_[0:100, 150:201]
    cut = Trajectory(tr.t[keep], tr.q[keep], tr.names, "x", [])
    assert "TIME_JITTER" not in [f.code for f in trajectory_findings(cut, analyze(cut))]


def test_rests_do_not_count_as_moving_time():
    a = minjerk(201, amp=(0.5, -0.3)).q
    q = np.vstack([a, np.repeat(a[-1:], 3000, axis=0), a + a[-1]])
    tr = Trajectory(np.arange(len(q)) * 0.01, q, ["a", "b"], "x", [])
    m = analyze(tr, parse_urdf_limits(URDF))
    assert m["duration_s"] > 33 and m["moving_time_s"] == pytest.approx(4.0, abs=0.3)
    assert m["time_ratio"] == pytest.approx(m["moving_time_s"] / 0.5, rel=0.01)      # joint a: 1 rad at 2 rad/s


# ------------------------------------------------------------------ tracking

def test_tracking_lag_is_recovered():
    plan = minjerk(401, T=2.0)
    late = minjerk(401, T=2.0, t0=0.12)
    late = Trajectory(late.t, late.q, late.names, "x", [])
    ex_t = np.linspace(0, 2.6, 521)
    u = np.clip((ex_t - 0.12) / 2.0, 0, 1)
    s = 10 * u**3 - 15 * u**4 + 6 * u**5
    ex = Trajectory(ex_t, np.outer(s, (1.0, -0.5)), ["a", "b"], "x", [])
    m, f, _ = track(plan, ex)
    assert m["lag_s"] == pytest.approx(0.12, abs=0.005)
    assert m["rms_error_after_lag"] < 0.01
    assert "TRACKING_LAG" in [x.code for x in f]
    assert "TRACKING_FINAL" not in [x.code for x in f]


def test_identical_trajectories_track_perfectly():
    m, f, _ = track(minjerk(), minjerk())
    assert m["lag_s"] == 0 and m["max_error"] < 1e-9 and f == []


def test_tracking_matches_joints_by_name_and_rejects_mismatch():
    plan = minjerk()
    ex = Trajectory(plan.t, plan.q[:, ::-1], plan.names[::-1], "x", [])
    m, f, _ = track(plan, ex)
    assert m["max_error"] < 1e-9
    with pytest.raises(TrajError):
        track(plan, Trajectory(plan.t, plan.q[:, :1] * 0, ["z"], "x", []))


def test_executed_ending_early_is_reported():
    plan = minjerk()
    k = len(plan.t) // 2
    ex = Trajectory(plan.t[:k], plan.q[:k], plan.names, "x", [])
    _, f, _ = track(plan, ex)
    assert "EXEC_ENDS_EARLY" in [x.code for x in f]


# ------------------------------------------------------------------ input formats

def test_csv_with_and_without_time_column(tmp_path):
    tr = minjerk(51)
    write_csv(tmp_path / "a.csv", tr)
    got = load(str(tmp_path / "a.csv"))
    assert got.names == ["a", "b"] and np.allclose(got.t, tr.t) and np.allclose(got.q, tr.q)
    np.savetxt(tmp_path / "n.csv", tr.q, delimiter=",", header="x,y", comments="")
    assert np.allclose(load(str(tmp_path / "n.csv"), rate=50).t, np.arange(51) / 50)


def test_json_joint_trajectory(tmp_path):
    pts = [{"positions": [0.0, 0.1 * i], "time_from_start": {"sec": i // 10, "nanosec": (i % 10) * 100_000_000}} for i in range(30)]
    (tmp_path / "t.json").write_text(json.dumps({"joint_names": ["a", "b"], "points": pts}))
    tr = load(str(tmp_path / "t.json"))
    assert tr.names == ["a", "b"] and tr.t[-1] == pytest.approx(2.9) and tr.q[-1, 1] == pytest.approx(2.9)


def test_json_lines_recording(tmp_path):
    lines = [json.dumps({"type": "joints", "t": 0.1 * i, "pos": {"a": 0.01 * i, "b": 0.0}}) for i in range(30)]
    (tmp_path / "r.jsonl").write_text("\n".join(lines))
    tr = load(str(tmp_path / "r.jsonl"))
    assert tr.q.shape == (30, 2)


def test_bad_inputs_raise_trajerror(tmp_path):
    (tmp_path / "e.csv").write_text("")
    with pytest.raises(TrajError):
        load(str(tmp_path / "e.csv"))
    with pytest.raises(TrajError):
        load(str(tmp_path / "missing.csv"))


# ------------------------------------------------------------------ cli

def test_cli_analyze_writes_png_and_json(tmp_path, capsys):
    write_csv(tmp_path / "a.csv", minjerk(amp=(0.5, -0.3)))
    (tmp_path / "r.urdf").write_text(URDF)
    rc = main(["analyze", str(tmp_path / "a.csv"), "--urdf", str(tmp_path / "r.urdf"), "--out", str(tmp_path / "r.png"),
               "--json", str(tmp_path / "m.json")])
    assert rc == 0
    assert (tmp_path / "r.png").stat().st_size > 5000
    out = json.loads((tmp_path / "m.json").read_text())
    assert out["samples"] == 401 and all(f["level"] == "INFO" for f in out["findings"]) and "_arrays" not in out


def test_cli_strict_exit_code(tmp_path):
    write_csv(tmp_path / "a.csv", minjerk(amp=(1.2, 0.0)))
    (tmp_path / "r.urdf").write_text(URDF)
    args = ["analyze", str(tmp_path / "a.csv"), "--urdf", str(tmp_path / "r.urdf")]
    assert main(args) == 0
    assert main(args + ["--strict"]) == 1


def test_cli_compare_and_track(tmp_path, capsys):
    write_csv(tmp_path / "a.csv", minjerk())
    write_csv(tmp_path / "b.csv", minjerk(amp=(0.5, 0.2)))
    assert main(["compare", str(tmp_path / "a.csv"), str(tmp_path / "b.csv"), "--out", str(tmp_path / "c.png")]) == 0
    assert (tmp_path / "c.png").exists()
    assert main(["track", str(tmp_path / "a.csv"), str(tmp_path / "a.csv"), "--out", str(tmp_path / "t.png")]) == 0
    assert (tmp_path / "t.png").exists()
    assert "no findings" in capsys.readouterr().out


def test_cli_errors_and_version(tmp_path, capsys):
    assert main(["analyze", str(tmp_path / "nope.csv")]) == 2
    with pytest.raises(SystemExit) as e:
        main(["--version"])
    assert e.value.code == 0
    assert __version__ in capsys.readouterr().out


def custom_time_csv(path):
    path.write_text("clk,a,b\n" + "".join(f"{i / 10},{i / 100},{i / 50}\n" for i in range(20)))
    return str(path)


def test_cli_cols_names_the_time_column(tmp_path):
    p = custom_time_csv(tmp_path / "a.csv")
    assert main(["analyze", p, "--cols", " t = clk ", "--json", str(tmp_path / "m.json")]) == 0
    out = json.loads((tmp_path / "m.json").read_text())
    assert list(out["joints"]) == ["a", "b"] and out["duration_s"] == pytest.approx(1.9)
    assert main(["compare", p, p, "--cols", "t=clk"]) == 0
    assert main(["track", p, p, "--cols", "t=clk"]) == 0


@pytest.mark.parametrize("spec", ["t", "t=", "=clk", "time=clk", "t=clk,t=a"])
def test_cli_cols_malformed_value_is_a_clear_error(tmp_path, capsys, spec):
    p = custom_time_csv(tmp_path / "a.csv")
    assert main(["analyze", p, "--rate", "10", "--cols", spec]) == 2
    err = capsys.readouterr().err
    assert "--cols" in err and "t=<header>" in err


def test_cli_cols_unknown_header_and_plain_names(tmp_path, capsys):
    p = custom_time_csv(tmp_path / "a.csv")
    assert main(["analyze", p, "--cols", "t=nope"]) == 2
    assert "time column 'nope' not found" in capsys.readouterr().err
    # entries without '=' are still accepted and do not select anything
    assert main(["analyze", p, "--cols", "t=clk,a", "--json", str(tmp_path / "m.json")]) == 0
    assert list(json.loads((tmp_path / "m.json").read_text())["joints"]) == ["a", "b"]


def test_missing_mujoco_error_points_to_the_github_install(monkeypatch):
    import sys
    from trajlens.fk import tip_positions
    monkeypatch.setitem(sys.modules, "mujoco", None)
    with pytest.raises(TrajError) as e:
        tip_positions(minjerk())
    assert 'pip install "trajlens[fk] @ git+https://github.com/darshmenon/trajlens"' in str(e.value)


# ------------------------------------------------------------------ optional forward kinematics

def test_tip_metrics_with_mujoco():
    pytest.importorskip("mujoco")
    from trajlens.fk import find_model
    try:
        find_model()
    except TrajError:
        pytest.skip("UR3 model not available")
    from trajlens.fk import tip_positions
    names = ["shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint", "wrist_1_joint", "wrist_2_joint", "wrist_3_joint"]
    base = np.array([-1.5708, -1.5708, 1.5708, -1.5708, -1.5708, 0.0])
    t = np.linspace(0, 1, 50)
    q = base + np.outer(np.sin(t), [0.3, 0, 0, 0, 0, 0])
    tr = Trajectory(t, q, names, "x", [])
    tip = tip_positions(tr)
    m = analyze(tr, tip=tip)
    assert m["tip_path_length_m"] > 0.01 and len(m["tip_start"]) == 3


def test_rosbag2_joint_states(tmp_path):
    pytest.importorskip("rosbag2_py")
    pytest.importorskip("sensor_msgs.msg")
    import rosbag2_py
    from rclpy.serialization import serialize_message
    from sensor_msgs.msg import JointState
    w = rosbag2_py.SequentialWriter()
    w.open(rosbag2_py.StorageOptions(uri=str(tmp_path / "bag"), storage_id="sqlite3"), rosbag2_py.ConverterOptions("", ""))
    w.create_topic(rosbag2_py.TopicMetadata(name="/joint_states", type="sensor_msgs/msg/JointState", serialization_format="cdr"))
    for i in range(60):
        m = JointState()
        m.name, m.position = ["a", "b"], [0.01 * i, 0.0]
        m.header.stamp.sec, m.header.stamp.nanosec = 5 + i // 50, (i % 50) * 20_000_000
        w.write("/joint_states", serialize_message(m), 10**18 + i * 20_000_000)
    del w                                            # close and flush the bag before reading it
    tr = load(str(tmp_path / "bag"))
    assert tr.names == ["a", "b"] and tr.q.shape == (60, 2) and tr.t[-1] - tr.t[0] == pytest.approx(1.18)


# ---- loader and JSON robustness

def _csv(tmp_path, text, name="a.csv", enc="utf-8"):
    p = tmp_path / name
    p.write_bytes(text.encode(enc))
    return str(p)


def test_csv_with_utf8_bom_and_blank_lines(tmp_path):
    from trajlens.io import load
    tr = load(_csv(tmp_path, "t,j1\n0,1\n\n  , \n1,2\n2,3\n", enc="utf-8-sig"))
    assert list(tr.t) == [0.0, 1.0, 2.0] and tr.names == ["j1"]


def test_json_with_utf8_bom(tmp_path):
    from trajlens.io import load
    tr = load(_csv(tmp_path, '{"t":[0,1,2],"q":[[0],[1],[2]]}', "a.json", "utf-8-sig"))
    assert len(tr.t) == 3


def test_json_scalar_or_non_object_lines_are_trajerrors(tmp_path):
    from trajlens.io import TrajError, load
    for name, text in (("n.json", "5"), ("l.json", "[1,2]"), ("n.jsonl", "[1,2]\n[3]\n")):
        with pytest.raises(TrajError):
            load(_csv(tmp_path, text, name))


@pytest.mark.parametrize("rate", [0.0, -5.0, float("nan"), float("inf")])
def test_bad_rate_is_a_trajerror(tmp_path, rate):
    from trajlens.io import TrajError, load
    with pytest.raises(TrajError, match="--rate"):
        load(_csv(tmp_path, "j1\n0\n1\n2\n3\n"), rate=rate)


def test_json_output_is_strict_for_a_still_trajectory(tmp_path):
    from trajlens.cli import main
    rows = "\n".join(f"{i * 0.01},0,0" for i in range(50))
    src = _csv(tmp_path, "t,j1,j2\n" + rows + "\n")
    out = tmp_path / "o.json"
    assert main(["analyze", src, "--json", str(out)]) == 0

    def no_const(c):
        raise AssertionError("non-strict JSON constant " + c)
    json.loads(out.read_text(), parse_constant=no_const)


def test_urdf_limits_ignore_non_numeric_attributes():
    urdf = ('<robot><joint name="a" type="revolute"><limit lower="${-pi}" upper="1" velocity="2" effort=""/></joint></robot>')
    lim = parse_urdf_limits(urdf)["a"]
    assert lim["lower"] is None and lim["upper"] == 1.0 and lim["velocity"] == 2.0 and lim["effort"] is None


# ------------------------------------------------------------------ periodic tracking

def _gait(n=1200, dt=0.005, period=0.4, delay=0.0, noise=0.0, grow=0.0, seed=0):
    t = np.arange(n) * dt
    rng = np.random.default_rng(seed)
    ph = 2 * math.pi * (t - delay) / period
    q = np.column_stack([0.4 * np.sin(ph), 0.3 * np.sin(ph + 1.0), 0.5 * np.sin(2 * ph)])
    q = q + rng.normal(0, noise, q.shape) + grow * (t[:, None] / t[-1]) * np.sin(7 * ph)[:, None]
    return Trajectory(t, q, ["a", "b", "c"], "synthetic", [])


def test_estimate_period():
    from trajlens.track import estimate_period
    tr = _gait()
    assert estimate_period(tr.t, tr.q) == pytest.approx(0.4, abs=0.01)


def test_track_periodic_recovers_delay_without_aliasing():
    from trajlens.track import track_periodic
    plan, ex = _gait(), _gait(delay=0.08)
    m, f, _ = track_periodic(plan, ex)
    assert m["period_s"] == pytest.approx(0.4, abs=0.01)
    assert m["lag_s"] == pytest.approx(0.08, abs=0.006)
    assert m["rms_error_after_lag"] < 0.02
    assert m["cycles"] >= 10
    assert not any(x.code == "TRACKING_FINAL" for x in f)
    assert any(x.code == "TRACKING_LAG" for x in f)
    # the plain mode would be free to pick a whole-cycle shift; the periodic search never leaves +-period/2
    assert abs(m["lag_max_s"]) < 0.2 and abs(m["lag_min_s"]) < 0.2


def test_track_periodic_flags_growing_error():
    from trajlens.track import track_periodic
    plan, ex = _gait(), _gait(grow=0.3)
    m, f, _ = track_periodic(plan, ex)
    assert m["error_drift"] > 1.5
    assert any(x.code == "GAIT_DEGRADES" for x in f)


def test_track_periodic_needs_a_period():
    from trajlens.track import track_periodic
    t = np.linspace(0, 2, 401)
    plan = Trajectory(t, np.outer(t, [1.0, 2.0]), ["a", "b"], "synthetic", [])
    with pytest.raises(TrajError):
        track_periodic(plan, plan)
    with pytest.raises(TrajError):
        track_periodic(plan, plan, period=-1.0)


def test_track_periodic_skips_lag_for_a_joint_that_barely_moves():
    from trajlens.track import track_periodic
    plan, ex = _gait(), _gait(delay=0.08)
    still = np.random.default_rng(1).normal(0, 0.001, (len(plan.t), 1))
    plan = Trajectory(plan.t, np.hstack([plan.q, still]), plan.names + ["d"], "synthetic", [])
    ex = Trajectory(ex.t, np.hstack([ex.q, still[::-1]]), ex.names + ["d"], "synthetic", [])
    m, f, _ = track_periodic(plan, ex)
    assert m["skipped_joints"] == ["d"] and not m["joints"]["d"]["lag_estimated"]
    assert m["lag_s"] == pytest.approx(0.08, abs=0.006)
    assert abs(m["lag_max_s"] - 0.08) < 0.01 and abs(m["lag_min_s"] - 0.08) < 0.01
    assert any(x.code == "LAG_SKIPPED" for x in f)
    with pytest.raises(TrajError):
        track_periodic(plan, ex, min_swing=10.0)


def test_track_periodic_reports_swing_ratio():
    from trajlens.track import track_periodic
    plan = _gait()
    ex = Trajectory(plan.t, plan.q * 0.9, plan.names, "synthetic", [])
    m, _, _ = track_periodic(plan, ex)
    assert all(j["gain"] == pytest.approx(0.9, abs=0.01) for j in m["joints"].values())


def test_coarse_sampling_and_missing_urdf_joints_are_noted():
    from trajlens.findings import trajectory_findings
    from trajlens.metrics import analyze
    t = np.arange(0, 20, 0.2)
    tr = Trajectory(t, np.column_stack([np.sin(t), np.cos(t)]), ["a", "b"], "synthetic", [])
    lim = {"a": {"lower": -4.0, "upper": 4.0, "velocity": 3.0}}
    m = analyze(tr, lim)
    codes = {x.code: str(x) for x in trajectory_findings(tr, m, limits=lim)}
    assert "COARSE_SAMPLING" in codes and "1 of 2 joints not found" in codes["JOINTS_NOT_IN_URDF"]
    fast = Trajectory(np.arange(0, 5, 0.01), np.column_stack([np.sin(np.arange(0, 5, 0.01))] * 2), ["a", "b"], "s", [])
    assert "COARSE_SAMPLING" not in {x.code for x in trajectory_findings(fast, analyze(fast))}


def test_track_periodic_flags_a_lag_at_the_search_edge():
    from trajlens.track import track_periodic
    plan, ex = _gait(), _gait(delay=0.19)      # half a 0.4 s cycle is 0.2 s: the search window ends right there
    m, f, _ = track_periodic(plan, ex)
    assert any(j["lag_at_limit"] for j in m["joints"].values())
    assert any(x.code == "LAG_AT_LIMIT" for x in f)
    m2, f2, _ = track_periodic(_gait(), _gait(delay=0.05))
    assert not any(j["lag_at_limit"] for j in m2["joints"].values())


def test_track_periodic_clean_signal_gives_no_gait_alarm():
    """A tiny error that triples over the run (all below the error limit) is not a degrading gait."""
    from trajlens.track import track_periodic
    plan, ex = _gait(), _gait(grow=0.0)
    grow = np.linspace(1.0, 3.0, len(plan.t))[:, None]
    ex = Trajectory(plan.t, plan.q + 0.0015 * grow * np.sin(40 * plan.t)[:, None], plan.names, "synthetic", [])
    m, f, _ = track_periodic(plan, ex)
    assert m["error_drift"] > 1.5
    assert m["rms_error_after_lag"] < 0.01
    assert not any(x.code == "GAIT_DEGRADES" for x in f)


def test_joints_by_column_number_csv(tmp_path):
    p = tmp_path / "a.csv"
    p.write_text("t,a,b,c\n" + "".join(f"{i * 0.1},{i},{2 * i},{3 * i}\n" for i in range(20)))
    by_name, by_index = load(str(p), joints=["c", "a"]), load(str(p), joints=["3", "1"])
    assert by_index.names == by_name.names == ["c", "a"]
    assert np.allclose(by_index.q, by_name.q)
    with pytest.raises(TrajError):
        load(str(p), joints=["0"])          # the time column is not a joint
    with pytest.raises(TrajError):
        load(str(p), joints=["9"])


def test_assumed_time_base_is_a_warning(tmp_path):
    from trajlens.findings import trajectory_findings
    from trajlens.metrics import analyze
    tr = minjerk(51)
    np.savetxt(tmp_path / "n.csv", tr.q, delimiter=",", header="x,y", comments="")
    got = load(str(tmp_path / "n.csv"), rate=50)
    codes = [f.code for f in trajectory_findings(got, analyze(got))]
    assert "ASSUMED_TIME_BASE" in codes
    ok = minjerk(51); write_csv(tmp_path / "t.csv", ok)
    got2 = load(str(tmp_path / "t.csv"))
    assert "ASSUMED_TIME_BASE" not in [f.code for f in trajectory_findings(got2, analyze(got2))]


def test_npz_needs_rate_and_flags_assumed_time(tmp_path):
    import numpy as np
    import pytest
    from trajlens.io import TrajError, load
    p = str(tmp_path / "f.npz")
    np.savez(p, arm=np.cumsum(np.ones((50, 3)) * 0.01, axis=0), other=np.zeros(5))
    with pytest.raises(TrajError):
        load(p)
    tr = load(p, rate=10.0)
    assert tr.q.shape == (50, 3) and abs(tr.t[1] - 0.1) < 1e-9
    assert any("assumed" in n for n in tr.notes)


def test_every_finding_code_is_in_readme():
    import os
    from trajlens.findings import HINTS
    readme = open(os.path.join(os.path.dirname(__file__), "..", "README.md"), encoding="utf-8").read()
    missing = [c for c in HINTS if c not in readme]
    assert not missing, missing


def test_urdf_forward_kinematics_planar_two_link(tmp_path):
    import numpy as np
    from trajlens.fk import tip_positions_urdf
    from trajlens.io import Trajectory
    urdf = tmp_path / "a.urdf"
    urdf.write_text("""<robot name="a"><link name="base"/><link name="l1"/><link name="l2"/><link name="tip"/>
<joint name="j1" type="revolute"><parent link="base"/><child link="l1"/><axis xyz="0 0 1"/></joint>
<joint name="j2" type="revolute"><parent link="l1"/><child link="l2"/><origin xyz="1 0 0"/><axis xyz="0 0 1"/></joint>
<joint name="jt" type="fixed"><parent link="l2"/><child link="tip"/><origin xyz="1 0 0"/></joint></robot>""")
    q = np.array([[0.0, 0.0], [np.pi / 2, 0.0], [0.0, np.pi / 2]])
    tr = Trajectory(np.arange(3.0), q, ["j1", "j2"])
    p = tip_positions_urdf(tr, str(urdf))
    assert np.allclose(p, [[2, 0, 0], [0, 2, 0], [1, 1, 0]], atol=1e-9)


def test_cli_analyze_json_has_shared_doctor_schema(tmp_path):
    write_csv(tmp_path / "a.csv", minjerk(amp=(1.2, 0.0)))
    (tmp_path / "r.urdf").write_text(URDF)
    args = ["analyze", str(tmp_path / "a.csv"), "--urdf", str(tmp_path / "r.urdf"), "--json", str(tmp_path / "m.json")]
    assert main(args) == 0
    out = json.loads((tmp_path / "m.json").read_text())
    assert out["schema_version"] == 1 and out["tool"] == "trajlens" and out["version"] and out["exit_code"] == 0
    assert out["status"] in ("ok", "warn", "error") and out["samples"] == 401
    assert out["findings"] and all({"code", "severity", "message", "evidence", "level"} <= set(f) for f in out["findings"])
    assert all(f["severity"] == f["level"].lower() for f in out["findings"])
    rc = main(args + ["--strict"])
    again = json.loads((tmp_path / "m.json").read_text())
    assert again["exit_code"] == rc
