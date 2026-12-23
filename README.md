# trajlens

**Use it when** you want to know whether your robot arm's motion is smooth and within limits, for a planned path or a recorded one.

**What it does:** reads a trajectory (joint angles over time: CSV, JSON, a numpy `.npz` frame dump with `--rate`, or a rosbag2) and reports sudden jerks (abrupt changes of acceleration), speed or acceleration violations and slow motion, and says where they happen. No robot needed.

**What you get back** (excerpt):

```
ur3_jerky.csv: 301 samples, 3.00s, median step 10.0 ms
  path length 2.276 rad, max joint speed 0.817 rad/s
  normalized jerk 1864.3 (min-jerk reaching = 19), SPARC -2.32
  ...
  WARN  [JERK_SPIKE] 1 jerk spike(s), worst 2435 rad/s^3 at t=1.49s (11x the rms jerk)
  WARN  [ROUGH] normalized jerk 1864 (minimum-jerk reaching is about 19)
```

Normalized jerk and SPARC are smoothness scores, explained under [What it measures](#what-it-measures).

**First command** (Python 3.10+; install from GitHub, see [Install](#install)):

```bash
git clone https://github.com/darshmenon/trajlens && cd trajlens
pip install .
trajlens analyze examples/data/ur3_jerky.csv --urdf examples/ur3_limits.urdf
```

## Install

Install from GitHub. **Do not `pip install trajlens`:** the package of that name on PyPI is an unrelated project.

```bash
pip install git+https://github.com/darshmenon/trajlens      # numpy and matplotlib
# or from a clone:
pip install .
pip install ".[fk]"      # adds mujoco for tip-space metrics
```

## Speed

`pip install .` also builds an optional C++ gradient (`trajlens._fast`) when a compiler is available. It is 2.3x faster for the derivatives and 1.5x for a whole analysis of a 500,000 sample, 6 joint recording (8.0 s to 5.3 s on one core); the zero-padded FFT in the SPARC metric dominates the rest. Results match numpy to 1e-8. `TRAJLENS_NO_CPP=1` forces numpy; `trajlens.metrics.have_cpp()` tells you which one you got.

## In the browser

`web/index.html` is a static page that runs the same Python package in the browser through Pyodide (numpy and matplotlib, no server, nothing uploaded): pick a CSV and an optional URDF, get the report and the plot. Serve the folder with any static host (`python3 -m http.server -d web`, or GitHub Pages); `web/build.sh` refreshes the copied sources. Tested in headless Chrome against the bundled examples, with a bad file giving a readable error. First load downloads about 10 MB of Python.

## Quick start

```bash
trajlens analyze traj.csv --urdf robot.urdf --out report.png --json metrics.json
trajlens compare a.csv b.csv --out compare.png
trajlens track planned.csv executed.csv --out track.png
trajlens --version
```

Inputs are picked by extension:

| Input | Notes |
|---|---|
| CSV | a time column named `t`, `time`, `stamp`, `timestamp`, `sec`, `time_s` or `time_from_start` plus one column per joint; name a differently called time column with `--cols t=<header>`, or without a time column pass `--rate` |
| JSON | `trajectory_msgs/JointTrajectory` as JSON (`joint_names`, `points`), `{"t": [...], "q": {...}}`, or a list of points |
| JSON lines | the [armdoc](https://github.com/darshmenon/armdoc) recording format (`{"type": "joints", "t": ..., "pos": {...}}`) |
| rosbag2 | `JointState` or `JointTrajectory` topics, only when `rosbag2_py` imports (source a ROS 2 install); otherwise trajlens says so and carries on with the other formats |

Every other CSV column is treated as a joint unless you name the joints with `--joints a,b,c`. `--t0`, `--t1` and `--topic` also select what to read. `trajlens analyze --strict` exits 1 on a warning or error, so it can gate a CI job.

## What it measures

- Per joint: max velocity, acceleration and jerk (finite differences on the real timestamps, per gap-free segment), range, path length, velocity use against the URDF limit, position margin as a fraction of the limit range.
- Smoothness: normalized jerk `sqrt(0.5 ∫|jerk|² dt · T⁵ / L²)` per movement (a minimum-jerk reach scores 19), and SPARC (spectral arc length of the speed profile, closer to 0 is smoother).
- Time ratio: moving time divided by the fastest the velocity limits alone would allow (a lower bound, it ignores acceleration limits).
- Joint-space path length, and with `--fk` the tip path length and tip speed from MuJoCo forward kinematics of the UR3 (`--xml`, `TRAJLENS_UR3_XML`, or `TRAJLENS_MODELS/ur3/ur3.xml`).
- Tracking: lag (shift of the executed record that minimizes the error, ±1 s at 1 ms), error with and without the lag, final pose error.
- `--smooth N` applies an N-sample moving average before differentiating, for noisy recorded data.

## Findings

| Code | Meaning |
|---|---|
| `LIMIT_EXCEEDED`, `LIMIT_NEAR` | position outside or within 2% of the URDF range of a limit |
| `VEL_OVER`, `ACC_OVER`, `JERK_OVER` | above the URDF velocity limit, or `--acc-limit` / `--jerk-limit` |
| `JERK_SPIKE` | a jerk peak more than 6x the rms jerk, typically a velocity jump at a waypoint |
| `ROUGH` | normalized jerk above 100 |
| `STOP_START` | the arm rests for 0.1 s or more between two movements (below 2% of the peak speed, at least 0.002 rad/s) |
| `NO_MOTION` | no joint travels more than 0.002 rad (info) |
| `TIME_JITTER` | more than 10% of the sampling steps are under 0.2x or over 3x the median |
| `SAMPLING_GAP` | a sampling step more than 10x the median |
| `SLOW_PROFILE` | moving time more than 3x the velocity-limit bound (info) |
| `FEW_SAMPLES` | fewer than 20 samples |
| `COARSE_SAMPLING` | median sample step over 100 ms, so jerk and `ROUGH` are not reliable (info) |
| `JOINTS_NOT_IN_URDF` | some joints in the file have no entry in the `--urdf` file, so their limits were not checked (info) |
| `TRACKING_LAG`, `TRACKING_ERROR`, `TRACKING_FINAL`, `EXEC_ENDS_EARLY` | executed against planned |
| `CLOCK_SHIFT`, `NO_JOINT_MATCH` | `track` only: planned and executed timestamps do not overlap (starts aligned), or they share no joint names (matched by column order) |
| `GAIT_DEGRADES`, `LAG_SKIPPED` | `track --periodic` only: error growing cycle by cycle, joints too still to measure a lag (info) |

Every finding carries a hint in the JSON output.

## Example: UR3 in MuJoCo

`examples/make_ur3_examples.py` plans one move through three tool poses on the UR3 (inverse kinematics from [reachlens](https://github.com/darshmenon/reachlens), used only by this script) twice: a C2 quintic through the via point, and a piecewise-linear constant-velocity move that jumps in velocity at the via point. It then runs both through the MuJoCo position actuators of the UR3 model at 100 Hz to get the executed motion. The CSVs are in `examples/data/`.

```bash
trajlens compare examples/data/ur3_smooth.csv examples/data/ur3_jerky.csv --urdf examples/ur3_limits.urdf --fk --out docs/compare.png
```

![smooth against jerky](docs/compare.png)

| | smooth | jerky |
|---|---|---|
| max jerk norm [rad/s³] | 15 | 2435 |
| normalized jerk | 53 | 1864 |
| SPARC | -1.88 | -2.32 |
| findings | none above info | `JERK_SPIKE`, `ROUGH` |

The smooth plan scores 53 and not 19 because it is one movement with a via point and no rest in between, so it is not a rest-to-rest reach. Both plans cover the same tool path (0.48 m).

![smooth trajectory report](docs/smooth.png)

![jerky trajectory report](docs/jerky.png)

### Tracking

The same plans against what the UR3 position actuators did:

```bash
trajlens track examples/data/ur3_smooth.csv examples/data/ur3_smooth_executed.csv --out docs/track_smooth.png
```

![planned against executed](docs/track_smooth.png)

The executed motion lags the plan by about 204 ms in both cases. Removing that lag drops the rms error from 0.071 to 0.012 rad, which says the error is mostly lag and not a wrong path. The jerky plan also ends 0.010 rad off, right at the final-pose limit.

### Periodic motion (gaits)

`trajlens track planned.csv executed.csv --periodic` is for walking gaits. It estimates the cycle length from the plan (or take `--period SECONDS`), searches each joint's lag only inside half a cycle so a whole-cycle shift is never reported as a lag, prints the error after that lag and a swing ratio (executed swing divided by planned swing) per joint, follows the error cycle by cycle, and skips the final-pose check. Joints that swing less than `--min-swing` (default 0.02 rad) in the plan get no lag estimate and are left out of the median and range.

Tried on a 10 s simulated OP3 walking rollout (classical controller, 12 joints, run by the op3-bipedal-rl project): it found the 0.6 s period, 16 cycles, and a median lag of 60 ms; a hip-yaw joint that moves about 0.002 rad gave a meaningless lag, which is why `--min-swing` exists.

### A real recording

`trajlens analyze ~/armdoc/docs/ur3_run.jsonl` on a recording of the UR3 in Gazebo made with armdoc (10 Hz, about 78 s, three separate moves):

![armdoc recording](docs/armdoc_run.png)

It flags the two long rests between the moves (`STOP_START`) and an 8 s hole in the recording (`SAMPLING_GAP`).

## Limits of the method

- **Tested only on simulated data and on joint CSVs, never on a real arm or a real robot's gait.** op3-bipedal-rl (simulated OP3 rollout, `track --periodic`) and pickplace-rl-mobile (joint CSVs sampled at 5 Hz from a whole-body controller, `analyze` with a URDF) tried it; on the 5 Hz data `ROUGH` is not meaningful, which `COARSE_SAMPLING` now says.

- **Periodic motion such as a walking gait is not what this is built for.** `track` can match the wrong cycle: on a simulated quadruped walk with a 400 ms gait cycle, the default `--max-lag 1` reported lags of 870 and 455 ms, and `--max-lag 0.2` gave 70 and 55 ms. Set `--max-lag` below one cycle. One lag is fitted for all joints, the final-pose check means nothing for a gait, and `ROUGH` (normalized jerk about 57000 to 59000 there) is a false alarm.
- **Normalized jerk, and so `ROUGH`, depends on length.** It grows with the length of a movement. Three whole multi-phase demonstration episodes recorded at 5 Hz scored 1361, 2508 and 233249, the last being the 202 s episode, all flagged `ROUGH`. Compare it only between movements of similar length and sampling rate.
- Jerk is a third finite difference. On sampled or noisy data it is noisy, and for a trajectory with a velocity jump it depends on the sample rate: a jump is one sample wide, so the 100 Hz jerk peak of the jerky example is a property of the sampling, not of the robot. Use `--smooth` on measured data and compare numbers only between trajectories sampled at similar rates.
- The normalized jerk of a minimum-jerk reach converges to 19 as sampling gets finer (18.3 at 201 samples, 18.8 at 1001).
- The `SLOW_PROFILE` bound uses velocity limits only. Moving time excludes rests and sampling gaps.
- With `TIME_JITTER`, rest detection uses a 0.1 s window for its peak speed, but the reported velocities, accelerations and jerk are still computed sample by sample.
- The "executed" example comes from MuJoCo's position actuators, not from a real arm.
- Tip-space metrics need MuJoCo and the UR3 model; other arms are not wired up.

## Tests

```bash
pip install ".[test]"
pytest
```

## License

Apache-2.0

## Tested on

Only what was actually run (dates are when):
- Unit tests and the example CSVs in `examples/data/`.
- 2026-12-18: the 7 arm joint columns of episode 0 in `quadruped-dog-rl/docs/overnight_logs/reach_smoke_20261211/reach_hold_seed12_frames.npz` (a MuJoCo Go2 arm rollout, simulated). The file has no time base, so a made-up 0.1 s step was used; the jerk and speed numbers from that run are not meaningful. This is why `ASSUMED_TIME_BASE` now warns.
- 2026-12-19: `trajlens analyze` with `examples/ur3_limits.urdf` on `UR3_ROS2_PICK_AND_PLACE/testing/_out/stall_trace/trace_1/mtc_robotiq_2f_140_cylinder_5cm_mesh_t11_1795985007.csv` (a saved Gazebo UR3 MTC pick, simulation, existing file, not rerun in a sim): 4772 samples over 47.74 s at a 10 ms median step, normalized jerk 195.5, wrist_1 at 80% of its velocity limit, and a `JERK_SPIKE` warning (6 spikes, worst 250 rad/s^3). The report prints the file's own time stamps (this one starts at 85.78 s), not time from zero. No error seen; the limits come from a UR3 URDF, not from this simulation's own config.

## Works well with

| Repo | How |
|---|---|
| [UR3_ROS2_PICK_AND_PLACE](https://github.com/darshmenon/UR3_ROS2_PICK_AND_PLACE) | source of planned paths |
| [reachlens](https://github.com/darshmenon/reachlens) | reach check before the path is checked |
| [ctrlbench](https://github.com/darshmenon/ctrlbench) | controller timing |

More robotics tools and stacks: [github.com/darshmenon](https://github.com/darshmenon?tab=repositories). If this helps you, a star on the repos you use is appreciated.
