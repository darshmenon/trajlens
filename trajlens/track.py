"""Tracking error and lag between a planned and an executed trajectory."""
import numpy as np

from trajlens.findings import ERROR, INFO, WARN, Finding
from trajlens.io import TrajError


def match_joints(plan, ex):
    """Column indices (in plan, in ex) of joints present in both, by name; falls back to order when no names match."""
    common = [n for n in plan.names if n in ex.names]
    if common:
        return [plan.names.index(n) for n in common], [ex.names.index(n) for n in common], common, False
    if len(plan.names) == len(ex.names):
        return list(range(len(plan.names))), list(range(len(ex.names))), list(plan.names), True
    raise TrajError(f"planned joints {plan.names} and executed joints {ex.names} do not match")


def _resample(t, q, grid):
    return np.column_stack([np.interp(grid, t, q[:, j]) for j in range(q.shape[1])])


def estimate_lag(t, p, e, max_lag=1.0, step=0.001, et=None):
    """Time shift s (seconds) that minimizes the rms of e(t + s) - p(t); positive means the executed motion is late."""
    et = t if et is None else et
    best, best_s = None, 0.0
    n = int(round(max_lag / step))
    for k in range(-n, n + 1):
        s = round(k * step, 9)
        tt = t + s
        ok = (tt >= et[0]) & (tt <= et[-1])
        if ok.sum() < max(10, 0.5 * len(t)):
            continue
        err = np.sqrt(np.mean((_resample(et, e, tt[ok]) - p[ok]) ** 2))
        if best is None or err < best:
            best, best_s = err, float(s)
    return best_s


def track(plan, ex, max_lag=1.0, lag_warn=0.05, err_warn=0.05, final_warn=0.01):
    """Compare an executed trajectory with its plan. Returns (metrics dict, findings, aligned arrays for plotting)."""
    ip, ie, names, by_order = match_joints(plan, ex)
    findings = []
    if by_order:
        findings.append(Finding(INFO, "NO_JOINT_MATCH", "planned and executed share no joint names; matched by column order"))
    t0, t1 = plan.t[0], plan.t[-1]
    # the executed clock may start at another time (a recording that begins at 0): align starts when the spans are
    # far apart, never when they already overlap
    shift = 0.0
    if ex.t[0] > t1 or ex.t[-1] < t0:
        shift = t0 - ex.t[0]
        findings.append(Finding(INFO, "CLOCK_SHIFT",
                                f"executed clock does not overlap the plan; shifted by {shift:+.2f}s so both start together"))
    et = ex.t + shift
    grid = plan.t
    P = plan.q[:, ip]
    Eq = ex.q[:, ie]
    covered = (grid >= et[0]) & (grid <= et[-1])
    if covered.sum() < 3:
        raise TrajError("executed trajectory covers (almost) none of the planned time span")
    lag = estimate_lag(grid[covered], P[covered], Eq, max_lag=max_lag, et=et)
    # error without any shift
    E = _resample(et, Eq, grid)
    err = (E - P)[covered]
    joints = {}
    for k, n in enumerate(names):
        joints[n] = dict(rms_error=float(np.sqrt(np.mean(err[:, k] ** 2))), max_error=float(np.max(np.abs(err[:, k]))))
    # error after removing the estimated lag
    tt = grid[covered] + lag
    ok = (tt >= et[0]) & (tt <= et[-1])
    after = _resample(et, Eq, tt[ok]) - P[covered][ok]
    # final error: the last executed sample against the final planned pose (only meaningful when the record reaches the end)
    final_err = float(np.max(np.abs(Eq[-1] - P[-1])))
    m = dict(
        lag_s=lag, rms_error=float(np.sqrt(np.mean(err ** 2))), max_error=float(np.max(np.abs(err))),
        rms_error_after_lag=float(np.sqrt(np.mean(after ** 2))) if len(after) else float("nan"),
        final_error=final_err, planned_duration_s=float(t1 - t0), executed_duration_s=float(et[-1] - et[0]),
        executed_coverage=float(min(1.0, (min(et[-1], t1) - max(et[0], t0)) / (t1 - t0))) if t1 > t0 else 1.0,
        joints=joints, matched_joints=names,
    )
    if lag > lag_warn:
        findings.append(Finding(WARN, "TRACKING_LAG", f"executed motion lags the plan by {lag * 1e3:.0f} ms "
                                f"(rms error {m['rms_error']:.4f} rad, {m['rms_error_after_lag']:.4f} rad without the lag)"))
    elif lag < -lag_warn:
        findings.append(Finding(WARN, "TRACKING_LAG", f"executed motion leads the plan by {-lag * 1e3:.0f} ms; "
                                "check which clock stamps the plan"))
    if m["max_error"] > err_warn:
        k = int(np.argmax(np.max(np.abs(err), axis=0)))
        tm = float(grid[covered][int(np.argmax(np.abs(err[:, k])))])
        findings.append(Finding(WARN, "TRACKING_ERROR", f"{names[k]} deviates by {m['max_error']:.3f} rad at t={tm:.2f}s "
                                f"(limit {err_warn:.3f})", (tm, tm)))
    if final_err > final_warn and et[-1] >= t1 - 1e-9:
        findings.append(Finding(ERROR, "TRACKING_FINAL", f"final pose is off by {final_err:.4f} rad (limit {final_warn:.4f})"))
    if m["executed_coverage"] < 0.95:
        findings.append(Finding(WARN, "EXEC_ENDS_EARLY", f"executed record covers {m['executed_coverage']:.0%} of the planned time"))
    return m, findings, dict(t=grid, plan=P, ex=E, names=names, covered=covered, err=E - P)


def estimate_period(t, q, min_period=0.1, max_fraction=0.5):
    """Dominant period [s] of a periodic multi-joint signal, from the autocorrelation of the joint-summed signal.

    Returns None when no clear periodicity is found (first autocorrelation peak below 0.3).
    """
    dt = float(np.median(np.diff(t)))
    if dt <= 0:
        return None
    x = q - q.mean(axis=0)
    n = len(x)
    f = np.fft.rfft(x, n=2 * n, axis=0)
    ac = np.fft.irfft(f * np.conj(f), axis=0)[:n].sum(axis=1)
    if ac[0] <= 0:
        return None
    ac = ac / ac[0]
    last = int(max_fraction * n)
    k = int(np.argmax(ac < 0))                      # first zero crossing: skip the main lobe
    if ac[0] > 0 and not (ac < 0).any():
        return None
    k0 = max(k, int(round(min_period / dt)))
    if k0 >= last:
        return None
    seg = ac[k0:last]
    j = int(np.argmax(seg))
    if seg[j] < 0.3:
        return None
    return float((k0 + j) * dt)


def track_periodic(plan, ex, period=None, lag_warn=0.05, err_warn=0.05, drift_warn=1.5, min_swing=0.02):
    """Tracking for periodic motion such as a gait, where one end-to-end lag and a final-pose error mean nothing.

    The lag is searched per joint inside +-period/2 (a larger shift is the same motion one cycle off, so it is
    not a lag), the error is reported after removing that lag, and the error is followed cycle by cycle.
    A joint whose planned swing (max minus min) is below `min_swing` rad has no lag to measure: its lag is taken as 0
    and it is left out of the median and range of the lag.
    Returns (metrics dict, findings, aligned arrays), like track().
    """
    ip, ie, names, by_order = match_joints(plan, ex)
    findings = []
    if by_order:
        findings.append(Finding(INFO, "NO_JOINT_MATCH", "planned and executed share no joint names; matched by column order"))
    grid = plan.t
    P = plan.q[:, ip]
    Eq = ex.q[:, ie]
    covered = (grid >= ex.t[0]) & (grid <= ex.t[-1])
    if covered.sum() < 3:
        raise TrajError("executed trajectory covers (almost) none of the planned time span")
    est = None
    if period is None:
        est = estimate_period(grid[covered], P[covered])
        if est is None:
            raise TrajError("no clear period found in the planned trajectory; pass --period SECONDS")
        period = est
    if period <= 0:
        raise TrajError("--period must be positive")
    dt = float(np.median(np.diff(grid)))
    half = max(period / 2.0 - dt, dt)
    step = max(dt / 2.0, 1e-4)
    E = _resample(ex.t, Eq, grid)
    err0 = (E - P)[covered]
    lags, rms_after, joints = [], [], {}
    moving = []
    for k, n in enumerate(names):
        swing = float(np.ptp(P[covered][:, k]))
        moving.append(swing >= min_swing)
        s = estimate_lag(grid[covered], P[covered][:, k:k + 1], Eq[:, k:k + 1], max_lag=half, step=step, et=ex.t) \
            if moving[-1] else 0.0
        tt = grid[covered] + s
        ok = (tt >= ex.t[0]) & (tt <= ex.t[-1])
        after = np.interp(tt[ok], ex.t, Eq[:, k]) - P[covered][ok, k]
        r = float(np.sqrt(np.mean(after ** 2))) if len(after) else float("nan")
        lags.append(s)
        rms_after.append(r)
        joints[n] = dict(lag_s=float(s), lag_estimated=moving[-1],
                         gain=(float(np.ptp(Eq[covered][:, k]) / np.ptp(P[covered][:, k])) if moving[-1] else None), rms_error=float(np.sqrt(np.mean(err0[:, k] ** 2))), rms_error_after_lag=r,
                         max_error=float(np.max(np.abs(err0[:, k]))))
    lags = np.array(lags)
    for k, n in enumerate(names):    # a lag at the edge of the search window is a limit, not a measurement
        joints[n]["lag_at_limit"] = bool(moving[k] and abs(lags[k]) >= half - 2 * step)
    if not any(moving):
        raise TrajError(f"no joint swings by at least {min_swing:g} rad in the plan; lower --min-swing")
    mv = lags[np.array(moving)]
    # cycle by cycle error, each joint shifted by its own lag
    tg = grid[covered]
    n_cyc = int((tg[-1] - tg[0]) // period)
    cyc = []
    for c in range(n_cyc):
        a, b = tg[0] + c * period, tg[0] + (c + 1) * period
        sel = (tg >= a) & (tg < b)
        e2 = []
        for k in range(len(names)):
            tt = tg[sel] + lags[k]
            ok = (tt >= ex.t[0]) & (tt <= ex.t[-1])
            if ok.any():
                e2.append((np.interp(tt[ok], ex.t, Eq[:, k]) - P[covered][sel][ok, k]) ** 2)
        if e2:
            cyc.append(float(np.sqrt(np.mean(np.concatenate(e2)))))
    drift = None
    if len(cyc) >= 6:
        third = len(cyc) // 3
        first, last = float(np.mean(cyc[:third])), float(np.mean(cyc[-third:]))
        drift = last / first if first > 1e-12 else float("nan")
    m = dict(
        periodic=True, period_s=float(period), period_estimated=est is not None,
        lag_s=float(np.median(mv)), lag_min_s=float(mv.min()), lag_max_s=float(mv.max()),
        skipped_joints=[n for n, mvg in zip(names, moving) if not mvg],
        rms_error=float(np.sqrt(np.mean(err0 ** 2))), max_error=float(np.max(np.abs(err0))),
        rms_error_after_lag=float(np.sqrt(np.mean(np.square(rms_after)))),
        cycles=len(cyc), cycle_rms=cyc, error_drift=drift,
        planned_duration_s=float(plan.t[-1] - plan.t[0]), executed_duration_s=float(ex.t[-1] - ex.t[0]),
        executed_coverage=float(min(1.0, (min(ex.t[-1], plan.t[-1]) - max(ex.t[0], plan.t[0])) / (plan.t[-1] - plan.t[0]))),
        joints=joints, matched_joints=names,
    )
    if m["skipped_joints"]:
        findings.append(Finding(INFO, "LAG_SKIPPED", f"{len(m['skipped_joints'])} joint(s) swing less than {min_swing:g} rad "
                                f"in the plan, lag not measured: {', '.join(m['skipped_joints'])}"))
    edge = [n for n in names if joints[n]["lag_at_limit"]]
    if edge:
        findings.append(Finding(WARN, "LAG_AT_LIMIT", f"lag of {len(edge)} joint(s) sits at the edge of the +-{half * 1e3:.0f} ms "
                                f"search window, so it is a lower bound, not a measurement: {', '.join(edge[:6])}"))
    findings.append(Finding(INFO, "PERIODIC", f"periodic mode: period {period:.3f}s ({'estimated' if est else 'given'}), "
                            f"{len(cyc)} full cycles; lag searched per joint inside +-{half * 1e3:.0f} ms; "
                            "no end-to-end final-pose check"))
    if m["lag_s"] > lag_warn:
        findings.append(Finding(WARN, "TRACKING_LAG", f"median joint lag {m['lag_s'] * 1e3:.0f} ms "
                                f"(range {m['lag_min_s'] * 1e3:.0f} to {m['lag_max_s'] * 1e3:.0f} ms)"))
    elif m["lag_s"] < -lag_warn:
        findings.append(Finding(WARN, "TRACKING_LAG", f"executed motion leads the plan by {-m['lag_s'] * 1e3:.0f} ms; "
                                "check which clock stamps the plan"))
    worst = max(joints, key=lambda n: joints[n]["rms_error_after_lag"])
    if joints[worst]["rms_error_after_lag"] > err_warn:
        findings.append(Finding(WARN, "TRACKING_ERROR", f"{worst} rms error after lag is {joints[worst]['rms_error_after_lag']:.3f} rad "
                                f"(limit {err_warn:.3f})"))
    if drift is not None and drift == drift and drift > drift_warn and cyc and float(np.mean(cyc[-(len(cyc) // 3):])) > 0.5 * err_warn:
        findings.append(Finding(WARN, "GAIT_DEGRADES", f"per-cycle error grows {drift:.1f}x from the first to the last third "
                                "of the run"))
    if m["executed_coverage"] < 0.95:
        findings.append(Finding(WARN, "EXEC_ENDS_EARLY", f"executed record covers {m['executed_coverage']:.0%} of the planned time"))
    return m, findings, dict(t=grid, plan=P, ex=E, names=names, covered=covered, err=E - P)
