"""Boundary extraction (persistent 50% crossing) for controlled single-factor sweeps.

The tolerance boundary e* is defined on the success label as the LAST 50%
crossing of an 11-point moving-window success curve: take the last grid index
whose windowed success is still >= 0.5, then advance one grid step.  Isolated
failure bands before the persistent transition therefore do not truncate e*.
The baseline geometry is w/h = 3.0, c/h = 1.25, yaw = 0, alpha = 45 deg,
v = 0.02 m/s, mu = 0.4, aspect = 1.0, h = 10 mm, channel L = 60 mm; each scan
varies exactly one of these factors.
"""
import sys, math, numpy as np
sys.path.insert(0, ".")
from pose2d import run
H = 0.010


def ok(e_h, w_h=3.0, c_h=1.25, yaw=0.0, ang=45.0):
    """Success label at lateral error e_h (normalized by h) for one setting."""
    w = w_h * H; c = c_h * H
    Lc = (w - c) / math.tan(math.radians(ang))
    r = run(e=e_h * H, yaw0=math.radians(yaw), w=w, c=c, Lc=Lc,
            v=0.02, mu=0.4, aspect=1.0, shape="box")
    return int((not r["jam"]) and (not r["escape"]) and abs(r["y"]) <= 0.012)


def boundary(es, win=11, **kw):
    """Last 50% crossing of the moving-window success curve, plus one grid step.

    ``es`` must be a uniformly spaced increasing grid.  Returns the first grid
    point on the failing side of the last index at which the moving average is
    still >= 0.5.  An isolated failure band (e.g. alpha = 30 deg around
    e/h = 1.3-1.4) is ignored because the curve recovers afterwards.
    """
    s = np.array([ok(float(e), **kw) for e in es])
    ms = np.convolve(s, np.ones(win) / win, mode="same")
    above = np.where(ms >= 0.5)[0]
    if not len(above):
        return float("nan")
    i = int(above[-1])
    if i + 1 >= len(es):
        return float("nan")
    return float(es[i + 1])


if __name__ == "__main__":
    # 0.02 grid (1.20-2.58) for yaw and w/h; 0.05 grid (1.00-2.75) for c/h and angle.
    es_fine = np.arange(1.2, 2.6, 0.02)
    es_coarse = np.arange(1.0, 2.8, 0.05)
    print("yaw 0/1/2:", [boundary(es_fine, win=11, yaw=y) for y in (0, 1, 2)])
    print("w/h 2.5/3.0/3.5:",
          [boundary(es_fine, win=11, w_h=w) for w in (2.5, 3.0, 3.5)])
    print("c/h 1.05..1.30:",
          {c: boundary(es_coarse, win=11, c_h=c)
           for c in (1.05, 1.10, 1.15, 1.20, 1.25, 1.30)})
    print("angle 30/45/60:",
          {a: boundary(es_coarse, win=11, ang=a) for a in (30, 45, 60)})
