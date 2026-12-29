"""SE(2) pose tolerance: including the rotation degree of freedom in the model

The body has three degrees of freedom: translation in x and y plus rotation about z
(it cannot leave the plane). An anisotropic metric combines the pose error into a scalar:

    d = sqrt( dy^2 + (lambda * dtheta)^2 )

lambda is a characteristic length, taken as the block half-width.

Questions:
  1) Does the initial yaw reduce the capture width?
  2) In the exit residual, how much is position and how much is orientation?
  3) Does the affine model d_out = kappa*d_in + sigma still hold in pose space?
"""
import math
import numpy as np
import mujoco

HALF = 0.010
V_PUSH = 0.01
H = 0.03
T = 0.004
LAM = HALF            # characteristic length converting angle to position


def build(w=0.030, c=0.012, Lc=0.018, L=0.06, mu=0.4, h=HALF,
          mass=0.05, damp=0.5, damp_r=2.0, pscale=None, shape="box",
          free_rot=True, yaw_geom=0.0, aspect=1.0):
    ang = math.atan2(c - w, Lc)
    Lw = math.hypot(Lc, w - c)
    cy = (w + c) / 2.0
    rail_y = c + T / 2.0
    ps = pscale if pscale is not None else h * 1.2
    if shape == "disc":
        rot_joint = ""
        geom_line = f'<geom name="block" type="cylinder" size="{h} {h}" mass="{mass}" rgba="0.90 0.35 0.20 1"/>'
    else:
        if free_rot:
            rot_joint = f'<joint name="jr" type="hinge" axis="0 0 1" damping="{damp_r}"/>'
            eul = ""
        else:
            rot_joint = ""
            eul = f' euler="0 0 {yaw_geom}"'
        geom_line = (f'<geom name="block" type="box" size="{h*aspect} {h} {h}" mass="{mass}"'
                     f' rgba="0.90 0.35 0.20 1"{eul}/>')
    return f"""
<mujoco model="pose2d">
  <option timestep="0.0005" cone="elliptic" impratio="10"/>
  <default>
    <geom friction="{mu} 0.02 0.001" solref="0.01 1" solimp="0.95 0.99 0.001"/>
  </default>
  <worldbody>
    <geom name="table" type="plane" size="4 3 0.1" rgba="0.86 0.86 0.89 1"/>

    <body name="block" pos="0 0 {h}">
      <joint name="jx" type="slide" axis="1 0 0" damping="{damp}"/>
      <joint name="jy" type="slide" axis="0 1 0" damping="{damp}"/>
      {rot_joint}
      {geom_line}
    </body>

    <body name="pusher" mocap="true" pos="-0.14 0 {h}">
      <geom name="pusher" type="box" size="0.003 {ps} {ps}"
            rgba="0.25 0.25 0.25 1"/>
    </body>

    <geom name="cham_up" type="box" pos="{Lc/2} {cy} {H/2}"
          size="{Lw/2} {T/2} {H/2}" euler="0 0 {ang}" rgba="0.20 0.45 0.80 1"/>
    <geom name="cham_dn" type="box" pos="{Lc/2} {-cy} {H/2}"
          size="{Lw/2} {T/2} {H/2}" euler="0 0 {-ang}" rgba="0.20 0.45 0.80 1"/>
    <geom name="rail_up" type="box" pos="{Lc + L/2} {rail_y} {H/2}"
          size="{L/2} {T/2} {H/2}" rgba="0.20 0.45 0.80 1"/>
    <geom name="rail_dn" type="box" pos="{Lc + L/2} {-rail_y} {H/2}"
          size="{L/2} {T/2} {H/2}" rgba="0.20 0.45 0.80 1"/>
  </worldbody>
</mujoco>"""


def run(e=0.0, yaw0=0.0, w=0.030, c=0.012, Lc=0.018, L=0.06, tmax=120.0, v=V_PUSH,
        h=HALF, free_rot=True, yaw_geom=0.0, jig_amp=0.0, jig_freq=0.0, vib_amp=0.0, vib_freq=0.0,
        aspect=1.0, **kw):
    m = mujoco.MjModel.from_xml_string(build(w, c, Lc, L, h=h, free_rot=free_rot,
                                            yaw_geom=yaw_geom, aspect=aspect, **kw))
    d = mujoco.MjData(m)
    d.qpos[0] = -0.12
    d.qpos[1] = e
    if m.nq >= 3:
        d.qpos[2] = yaw0
    mujoco.mj_forward(m, d)
    bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "block")
    x_stop = Lc + L + 0.02
    x_max = -9.0
    y_at_channel = None      # lateral position at first crossing of the chamfer section
    for i in range(int(tmax / m.opt.timestep)):
        t = i * m.opt.timestep
        if vib_amp > 0:
            m.opt.gravity[2] = -9.81 * (1.0 + vib_amp * math.sin(2 * math.pi * vib_freq * t))
        yjit = jig_amp * math.sin(2 * math.pi * jig_freq * t) if jig_amp > 0 else 0.0
        d.mocap_pos[0] = [-0.14 + v * t, e + yjit, h]
        mujoco.mj_step(m, d)
        bx = float(d.xpos[bid][0])
        x_max = max(x_max, bx)
        if y_at_channel is None and bx > Lc:
            y_at_channel = float(d.xpos[bid][1])
        if bx > x_stop:
            break
    x, y = float(d.xpos[bid][0]), float(d.xpos[bid][1])
    yaw = float(d.qpos[2]) if m.nq >= 3 else 0.0
    yaw = (yaw + math.pi) % (2 * math.pi) - math.pi
    return {"x": x, "y": y, "yaw": yaw,
            "jam": x < x_stop - 0.01,
            "escape": abs(y) > w + 0.02,
            "x_max": x_max,
            "y_channel": y_at_channel if y_at_channel is not None else 9.0,
            "reached_mouth": x_max > 0.0,
            "reached_channel": (x_max > Lc + 0.005) and (y_at_channel is not None
                               and abs(y_at_channel) <= c)}


def pose_err(dy, dth, lam=LAM):
    return math.hypot(dy, lam * dth)


if __name__ == "__main__":
    print(f"LAM={LAM*1000:.0f}mm  w=30 c=12 Lc=18")
    print(f"{'e(mm)':>6} {'yaw0':>6} {'y(mm)':>7} {'yaw(deg)':>9} {'d(mm)':>7}  result")
    for e in [0.0, 0.006, 0.012, 0.018, 0.021]:
        for yaw0 in [0.0, math.radians(10), math.radians(20)]:
            r = run(e=e, yaw0=yaw0)
            d = pose_err(r["y"], r["yaw"])
            tag = "escape" if r["escape"] else ("jam" if r["jam"] else "pass")
            print(f"{e*1000:6.1f} {math.degrees(yaw0):6.0f} {r['y']*1000:7.2f} "
                  f"{math.degrees(r['yaw']):9.1f} {d*1000:7.2f}  {tag}")
