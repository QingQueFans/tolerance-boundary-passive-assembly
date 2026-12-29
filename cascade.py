"""Shrinking cascade: throat width c decreases stage by stage"""
import math, mujoco

HALF=0.010; V=0.01; H=0.03; T=0.004

def build(stages, c_list, w=0.030, Lc=0.018, L=0.06, mu=0.4, h=HALF, mass=0.05,
          damp=0.5, damp_r=2.0, aspect=1.0, gap=0.012):
    g=[]; off=0.0
    for s in range(stages):
        c=c_list[s]; ang=math.atan2(c-w,Lc); Lw=math.hypot(Lc,w-c); cy=(w+c)/2.0; rail=c+T/2.0
        g.append(f'<geom type="box" pos="{off+Lc/2} {cy} {H/2}" size="{Lw/2} {T/2} {H/2}" euler="0 0 {ang}" rgba="0.2 0.45 0.8 1"/>')
        g.append(f'<geom type="box" pos="{off+Lc/2} {-cy} {H/2}" size="{Lw/2} {T/2} {H/2}" euler="0 0 {-ang}" rgba="0.2 0.45 0.8 1"/>')
        g.append(f'<geom type="box" pos="{off+Lc+L/2} {rail} {H/2}" size="{L/2} {T/2} {H/2}" rgba="0.2 0.45 0.8 1"/>')
        g.append(f'<geom type="box" pos="{off+Lc+L/2} {-rail} {H/2}" size="{L/2} {T/2} {H/2}" rgba="0.2 0.45 0.8 1"/>')
        off += Lc+L+gap
    return f"""<mujoco model="pose2d">
  <option timestep="0.0005" cone="elliptic" impratio="10"/>
  <default><geom friction="{mu} 0.02 0.001" solref="0.01 1" solimp="0.95 0.99 0.001"/></default>
  <worldbody>
    <geom name="table" type="plane" size="4 3 0.1" rgba="0.86 0.86 0.89 1"/>
    <body name="block" pos="0 0 {h}">
      <joint name="jx" type="slide" axis="1 0 0" damping="{damp}"/>
      <joint name="jy" type="slide" axis="0 1 0" damping="{damp}"/>
      <joint name="jr" type="hinge" axis="0 0 1" damping="{damp_r}"/>
      <geom name="block" type="box" size="{h*aspect} {h} {h}" mass="{mass}" rgba="0.9 0.35 0.2 1"/>
    </body>
    <body name="pusher" mocap="true" pos="-0.14 0 {h}">
      <geom name="pusher" type="box" size="0.003 {h*1.2} {h*1.2}" rgba="0.25 0.25 0.25 1"/>
    </body>
    {"".join(g)}
  </worldbody></mujoco>"""

def run(e=0.0, yaw0=0.0, stages=2, c_list=None, w=0.030, Lc=0.018, L=0.06,
        tmax=300.0, v=V, mu=0.4, h=HALF, aspect=1.0, gap=0.012):
    c_list=c_list or [0.012]*stages
    m=mujoco.MjModel.from_xml_string(build(stages,c_list,w,Lc,L,mu,h,aspect=aspect,gap=gap))
    d=mujoco.MjData(m); d.qpos[0]=-0.12; d.qpos[1]=e; d.qpos[2]=yaw0
    mujoco.mj_forward(m,d)
    bid=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_BODY,"block")
    x_stop=stages*(Lc+L+gap)+0.02
    for i in range(int(tmax/m.opt.timestep)):
        t=i*m.opt.timestep
        d.mocap_pos[0]=[-0.14+v*t,e,h]
        mujoco.mj_step(m,d)
        if float(d.xpos[bid][0])>x_stop: break
    return float(d.xpos[bid][1])

if __name__=="__main__":
    H=HALF
    tests=[("single c=1.1h",1,[1.1*H]),
           ("single c=1.4h",1,[1.4*H]),
           ("two-stage 1.4->1.1",2,[1.4*H,1.1*H]),
           ("two-stage 1.4->1.25",2,[1.4*H,1.25*H])]
    for name,st,cl in tests:
        row=[]
        for e_h in [0.8,1.0,1.2,1.4,1.6]:
            y=run(e=e_h*H,stages=st,c_list=cl,w=0.030)
            row.append(abs(y)/H)
        print(f"{name:16}" + "".join(f"{v:8.3f}" for v in row),flush=True)
