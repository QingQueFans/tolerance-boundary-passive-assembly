"""Boundary extraction (robust 50% crossing) for controlled single-factor sweeps."""
import sys, math, numpy as np
sys.path.insert(0, ".")
from pose2d import run
H = 0.010

def ok(e_h, w_h=3.0, c_h=1.25, yaw=0.0, ang=45.0):
    w = w_h * H; c = c_h * H
    Lc = (w - c) / math.tan(math.radians(ang))
    r = run(e=e_h * H, yaw0=math.radians(yaw), w=w, c=c, Lc=Lc,
            v=0.02, mu=0.4, aspect=1.0, shape="box")
    return int((not r["jam"]) and (not r["escape"]) and abs(r["y"]) <= 0.012)

def boundary(es, win=11, **kw):
    s = np.array([ok(float(e), **kw) for e in es])
    ms = np.convolve(s, np.ones(win) / win, mode="same")
    idx = np.where(ms < 0.5)[0]
    return float(es[idx[0]]) if len(idx) else float("nan")

if __name__ == "__main__":
    es = np.arange(1.4, 2.6, 0.02)
    print("yaw 0/1/2:", [boundary(es, yaw=y, win=11) for y in (0, 1, 2)])
    print("w/h 2.5..3.5:", [boundary(np.arange(0.5, 2.9, 0.1), w_h=w) for w in (2.5, 3.0, 3.5)])
    es2 = np.arange(1.0, 2.8, 0.05)
    print("c/h 1.05..1.30:", {c: boundary(es2, c_h=c) for c in (1.05, 1.10, 1.15, 1.20, 1.25, 1.30)})
    print("angle 30/45/60:", {a: boundary(es2, ang=a) for a in (30, 45, 60)})
