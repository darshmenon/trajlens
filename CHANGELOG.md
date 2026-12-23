# Changelog

## Unreleased
- `--fk` with `--urdf` (and no `--xml`) computes tip-space metrics from the URDF joint chain for any serial arm; `--tip-link` picks the last link. Pure numpy.
- `.npz` input (needs `--rate`, `--topic` picks the array; raises `ASSUMED_TIME_BASE`). Test that every finding code is documented in the README.
- New `ASSUMED_TIME_BASE` warning: a CSV without a time column is still refused unless `--rate` is given, but the assumed rate was only a stderr note. It is now a WARN finding (report, `--json`, `--strict`), since all speed, acceleration and jerk numbers depend on it.
- New `track --periodic` (with `--period`, `--min-swing`): per-joint lag inside half a cycle, error after lag, swing ratio per joint, per-cycle error with `GAIT_DEGRADES`, no final-pose check. Joints that barely swing get no lag estimate (`LAG_SKIPPED`). Tried on one simulated OP3 rollout and synthetic gaits; not on a real robot.
- New `COARSE_SAMPLING` (median step over 100 ms: jerk-based findings unreliable) and `JOINTS_NOT_IN_URDF` (joints in the file missing from the URDF) info findings.
- Fixed: `--cols t=<header>`, which the "no time column" error suggests, had no effect, and `--cols t` crashed with a `TypeError`. It now names the time column in `analyze`, `compare` and `track` (both files); a malformed value is a one-line error with exit code 2.
- Fixed: the missing-mujoco error suggested installing `trajlens[fk]` from PyPI, where that name is an unrelated project. It now gives the GitHub install.
- Fixed: sensor noise on a still arm was reported as movements, jerk spikes and stops. Rest now has a 0.002 rad/s speed floor and a movement needs 0.002 rad of joint travel; a still record gets `NO_MOTION`.
- Fixed: samples with nearly equal timestamps inflated the peak speed so that real motion counted as rest. The peak now also uses a 0.1 s window. New `TIME_JITTER` warning.
- Fixed: `moving_time_s` and the `SLOW_PROFILE` ratio included rests.
- Fixed: a single position jump (for example a spoofed reading) set the peak speed, so all normal motion counted as rest and `normalized_jerk` was NaN. The rest threshold now uses the peak of the 5-sample running median of speed.

## 0.2.0
- Optional C++ core (`trajlens._fast`, built by `pip install .` when a compiler is present; pybind11 is a build requirement): the non-uniform finite-difference gradient behind velocity, acceleration, jerk and speed. On a 500,000 sample, 6 joint recording, `derivatives` took 0.69 s instead of 1.59 s (2.3x) and a full `analyze` 5.3 s instead of 8.0 s (1.5x). The rest is the zero-padded FFT in `sparc`, which numpy already runs in C, so it was left alone. `TRAJLENS_NO_CPP=1` forces numpy; results match to 1e-8.

## 0.1.0

- First release.
- Per-joint max velocity, acceleration and jerk, normalized jerk, SPARC, limit margins from a URDF, time ratio against the velocity-limit bound, joint-space path length.
- Optional tip-space path length and speed through MuJoCo forward kinematics (UR3).
- Tracking error and lag between a planned and an executed trajectory.
- Findings with codes and hints: LIMIT_EXCEEDED, LIMIT_NEAR, VEL_OVER, ACC_OVER, JERK_OVER, JERK_SPIKE, ROUGH, STOP_START, SAMPLING_GAP, SLOW_PROFILE, FEW_SAMPLES, TRACKING_LAG, TRACKING_ERROR, TRACKING_FINAL, EXEC_ENDS_EARLY.
- Inputs: CSV, JSON joint_trajectory, JSON lines recordings, and rosbag2 when `rosbag2_py` is importable.
- CLI: `trajlens analyze`, `trajlens compare`, `trajlens track`, with PNG and JSON output.
