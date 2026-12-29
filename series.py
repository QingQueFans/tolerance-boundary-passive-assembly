"""Two-stage cascade: testing an affine composition law

Prediction: y2 = kappa2 * (kappa1 * e + sigma1) + sigma2

Method (table-based composition, without assuming linearity):
  1) transfer table of stage 1, M1: e -> y1
  2) transfer table of stage 2, M2: u -> y2
  3) composed prediction y_hat(e) = M2(M1(e))  (linear interpolation)
  4) measured two-stage cascade y_actual(e), compared with y_hat
"""
import math
import numpy as np
import mujoco

HALF = 0.010
V_PUSH = 0.01
H = 0.03
T = 0.004


def _chamfer_geoms(x0, w, c, Lc, tag):
    """Return (xml fragment, channel entry x)."""
    ang = math.atan2(c - w, Lc)
    Lw = math.hypot(Lc, w - c)
    cy = (w + c) / 2.0
    g = f'''
    <geom name="ch_{tag}_up" type="box" pos="{x0 + Lc/2} {cy} {H/2}"
          size="{Lw/2} {T/2} {H/2}" euler="0 0 {ang}" rgba="0.20 0.45 0.80 1"/>
    <geom name="ch_{tag}_dn" type="box" pos="{x0 + Lc/2} {-cy} {H/2}"
          size="{Lw/2} {T/2} {H/2}" euler="0 0 {-ang}" rgba="0.20 0.45 0.80 1"/>
'''
    return g, x0 + Lc


def _rail_geoms(x0, L, c, tag):
    rail_y = c + T / 2.0
    return f'''
    <geom name="rl_{tag}_up" type="box" pos="{x0 + L/2} {rail_y} {H/2}"
          size="{L/2} {T/2} {H/2}" rgba="0.20 0.45 0.80 1"/>
    <geom name="rl_{tag}_dn" type="box" pos="{x0 + L/2} {-rail_y} {H/2}"
          size="{L/2} {T/2} {H/2}" rgba="0.20 0.45 0.80 1"/>
'''


def build(stages, gap=0.06, e=0.0, mu=0.4):
    """stages: [(w, c, Lc, L), ...] in order, separated by gap."""
    geoms, x = "", 0.0
    for i, (w, c, Lc, L) in enumerate(stages):
        g, x_ch = _chamfer_geoms(x, w, c, Lc, f"s{i}")
        geoms += g
        geoms += _rail_geoms(x_ch, L, c, f"s{i}")
        x = x_ch + L + gap
    return f"""
<mujoco model="series">
  <option timestep="0.0005" cone="elliptic" impratio="10"/>
  <default>
    <geom friction="{mu} 0.02 0.001" solref="0.01 1" solimp="0.95 0.99 0.001"/>
  </default>
  <worldbody>
    <geom name="table" type="plane" size="4 3 0.1" rgba="0.86 0.86 0.89 1"/>
    <body name="block" pos="-0.12 {e} {HALF}">
      <joint name="jx" type="slide" axis="1 0 0" damping="0.5"/>
      <joint name="jy" type="slide" axis="0 1 0" damping="0.5"/>
      <geom name="block" type="box" size="{HALF} {HALF} {HALF}" mass="0.05"
            rgba="0.90 0.35 0.20 1"/>
    </body>
    <body name="pusher" mocap="true" pos="-0.14 {e} {HALF}">
      <geom name="pusher" type="box" size="0.003 {HALF*1.2} {HALF*1.2}"
            rgba="0.25 0.25 0.25 1"/>
    </body>
    {geoms}
  </worldbody>
</mujoco>"""


def run(stages, e=0.0, gap=0.06, tmax=120.0, **kw):
    xml = build(stages, gap=gap, e=e, **kw)
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "block")
    # end point: end of the last stage's channel
    x_end = 0.0
    x = 0.0
    for (w, c, Lc, L) in stages:
        x_end = x + Lc + L
        x = x_end + gap
    x_stop = x_end + 0.02
    for i in range(int(tmax / m.opt.timestep)):
        d.mocap_pos[0] = [-0.14 + V_PUSH * i * m.opt.timestep, e, HALF]
        mujoco.mj_step(m, d)
        if d.xpos[bid][0] > x_stop:
            break
    return {"x": float(d.xpos[bid][0]), "y": float(d.xpos[bid][1]),
            "jam": float(d.xpos[bid][0]) < x_stop - 0.01}


if __name__ == "__main__":
    S1 = (0.030, 0.012, 0.018, 0.06)
    S2 = (0.026, 0.012, 0.014, 0.06)

    # 1) single-stage transfer table
    grid = np.arange(0.0, 0.0235, 0.0015)
    m1 = np.array([run([S1], e=e)["y"] for e in grid])
    m2 = np.array([run([S2], e=u)["y"] for u in grid])

    # 2) composed prediction
    pred = np.interp(m1, grid, m2, left=m2[0], right=m2[-1])

    # 3) two-stage measurement
    act = np.array([run([S1, S2], e=e)["y"] for e in grid])

    print(f"{'e(mm)':>7} {'y1(mm)':>8} {'y_hat(mm)':>10} {'y_actual(mm)':>13} {'err(mm)':>9}")
    for e, a, p, b in zip(grid, m1, pred, act):
        print(f"{e*1000:7.1f} {a*1000:8.2f} {p*1000:10.2f} {b*1000:13.2f} {(b-p)*1000:9.2f}")

    err = np.abs(act - pred)
    print(f"\ncomposed prediction mean error {err.mean()*1000:.2f} mm, max {err.max()*1000:.2f} mm")
