"""UR10e + pusher + chamfer scene: model and inverse kinematics"""
import math
import numpy as np
import mujoco
from scipy.optimize import least_squares

MODEL_DIR = "/mnt/backup/qingque_tbc/models/universal_robots_ur10e"
TOOL_LEN = 0.118
NOMINAL = np.array([0.0, -0.6, 1.6, -1.0, -1.57, 0.0])
W, C, LC, LEN = 0.030, 0.012, 0.018, 0.100
X0 = 0.52          # x offset of the assembly area relative to the robot base


def scene_xml(e_mm=0.0, pillars=()):
    parts = []
    def add(p, size, euler=(0, 0, 0)):
        parts.append(f'<geom type="box" pos="{p[0]} {p[1]} {p[2]}" '
                     f'size="{size[0]} {size[1]} {size[2]}" '
                     f'euler="{euler[0]} {euler[1]} {euler[2]}" rgba="0.2 0.45 0.8 1"/>')
    T, WH = 0.004, 0.030
    ang = math.atan2(W - C, LC)
    Lw = math.hypot(LC, W - C)
    cy = (W + C) / 2
    add((X0 + LC / 2, cy, WH / 2), (Lw / 2, T / 2, WH / 2), (0, 0, ang))
    add((X0 + LC / 2, -cy, WH / 2), (Lw / 2, T / 2, WH / 2), (0, 0, -ang))
    add((X0 + LC + LEN / 2, C + T / 2, WH / 2), (LEN / 2, T / 2, WH / 2))
    add((X0 + LC + LEN / 2, -C - T / 2, WH / 2), (LEN / 2, T / 2, WH / 2))
    for (px, py, pz, pr, ph) in pillars:
        parts.append(f'<geom type="cylinder" pos="{px} {py} {pz}" size="{pr} {ph}" '
                     f'rgba="0.35 0.35 0.4 1"/>')
    blocks = "\n".join(parts)
    return f"""
<mujoco model="ur10e_assembly">
  <include file="ur10e.xml"/>
  <option timestep="0.001" iterations="80" cone="elliptic" impratio="10"/>
  <visual><global offwidth="1280" offheight="960"/></visual>
  <worldbody>
    <light pos="0.3 0 1.2" dir="0 0 -1" directional="true"/>
    <geom name="table" type="plane" friction="1.0 0.02 0.001" size="2 2 0.1" rgba="0.86 0.86 0.89 1" contype="1" conaffinity="3"/>
    {blocks}
    <body name="block" pos="{X0-0.06} {e_mm/1000} 0.010">
      <joint name="bx" type="slide" axis="1 0 0" damping="0.5"/>
      <joint name="by" type="slide" axis="0 1 0" damping="0.5"/>
      <joint name="br" type="hinge" axis="0 0 1" damping="2.0"/>
      <geom name="block_geom" type="box" friction="1.0 0.02 0.001" size="0.010 0.010 0.010" mass="0.05" contype="2" conaffinity="2"
            rgba="0.9 0.35 0.2 1"/>
    </body>
  </worldbody>
</mujoco>"""


SCENE_PATH = MODEL_DIR + "/_assembly_scene.xml"


def load(e_mm=0.0, pillars=()):
    with open(SCENE_PATH, "w", encoding="utf-8") as f:
        f.write(scene_xml(e_mm, pillars))
    m = mujoco.MjModel.from_xml_path(SCENE_PATH)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    return m, d


def tool_state(m, d):
    bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "tool")
    R = d.xmat[bid].reshape(3, 3)
    return d.xpos[bid] + TOOL_LEN * R[:, 2], R


def ik(m, d, target, zdir=(1, 0, 0), q0=None, restarts=1):
    zdir = np.array(zdir, float); zdir /= np.linalg.norm(zdir)
    lo = m.jnt_range[:6, 0] + 1e-3
    hi = m.jnt_range[:6, 1] - 1e-3
    q0 = np.zeros(6) if q0 is None else np.array(q0, float)
    x_des = np.array([0, 1.0, 0]); x_des -= zdir * x_des.dot(zdir)
    x_des /= np.linalg.norm(x_des) + 1e-9

    def res(q):
        d.qpos[:6] = q
        mujoco.mj_forward(m, d)
        tip, R = tool_state(m, d)
        # table clearance: no arm link may go below 40 mm
        zs = []
        for b in range(m.nbody):
            nm = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) or ""
            if any(k in nm for k in ["upper_arm", "forearm", "wrist", "shoulder"]):
                zs.append(d.xpos[b][2])
        low = min(zs) if zs else 0.2
        clear = max(0.0, 0.06 - low) * 20.0
        return np.concatenate([(tip - np.array(target)) * 10.0,
                               (R[:, 2] - zdir) * 4.0,
                               (R[:, 0] - x_des) * 1.5,
                               (q - NOMINAL) * 0.05,
                               [clear]])

    best = None
    for k in range(max(1, restarts)):
        start = np.clip(q0 if k == 0 else NOMINAL + np.random.default_rng(k).normal(0, 0.4, 6),
                        lo, hi)
        sol = least_squares(res, start, bounds=(lo, hi), max_nfev=300)
        d.qpos[:6] = sol.x; mujoco.mj_forward(m, d)
        tip, _ = tool_state(m, d)
        e = float(np.linalg.norm(tip - np.array(target)))
        margin = float(np.min(np.minimum(sol.x - lo, hi - sol.x)))
        score = e * 100 + max(0.0, 0.15 - margin)
        if best is None or score < best[0]:
            best = (score, sol.x, e)
    return best[1], best[2]


if __name__ == "__main__":
    m, d = load(0.0)
    print("model: nq", m.nq, "nu", m.nu, "nbody", m.nbody)
    for tgt in [(-0.09, 0.0, 0.012), (-0.05, 0.0, 0.012), (-0.02, 0.0, 0.012)]:
        q, err = ik(m, d, tgt)
        print(f"target {tgt} error {err*1000:.2f}mm q={np.round(q,2)}")
