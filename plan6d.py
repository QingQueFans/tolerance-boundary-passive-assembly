"""6-DoF joint-space planning: RRT-Connect / RRT* / PRM with MuJoCo whole-arm collision checking

(OMPL's Python bindings segfault on local Python 3.13, so the same algorithms are implemented locally.)
"""
import math, time, sys
import numpy as np
import mujoco
from ur10e_scene import load, ik, X0

QB = 3.0
STEP = 0.15          # joint-space step (rad)
COLL_STEP = 0.05     # interpolation step for collision checking


class Checker:
    def __init__(self, m, d):
        self.m, self.d = m, d
        self.arm, self.world, self.self_pairs = set(), set(), set()
        body_of = {}
        for g in range(m.ngeom):
            bname = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[g]) or ""
            if any(k in bname for k in ["shoulder", "upper_arm", "forearm", "wrist", "tool"]):
                self.arm.add(g); body_of[g] = m.geom_bodyid[g]
            elif bname in ("world", "block"):
                self.world.add(g)
        arm = sorted(self.arm)
        for i, g1 in enumerate(arm):
            for g2 in arm[i + 1:]:
                if abs(body_of[g1] - body_of[g2]) > 1:
                    self.self_pairs.add((min(g1, g2), max(g1, g2)))
        self.calls = 0

    def valid(self, q):
        self.d.qpos[:6] = q
        mujoco.mj_forward(self.m, self.d)
        self.calls += 1
        for c in range(self.d.ncon):
            g1, g2 = self.d.contact[c].geom1, self.d.contact[c].geom2
            a1, a2 = g1 in self.arm, g2 in self.arm
            w1, w2 = g1 in self.world, g2 in self.world
            if (a1 and w2) or (a2 and w1):
                return False
            if a1 and a2 and (min(g1, g2), max(g1, g2)) in self.self_pairs:
                return False
        return True

    def edge(self, q1, q2):
        n = max(2, int(np.linalg.norm(q2 - q1) / COLL_STEP))
        for i in range(n + 1):
            if not self.valid(q1 + (q2 - q1) * i / n):
                return False
        return True


def setup(e_mm=5.0, pillars=()):
    m, d = load(e_mm, pillars)
    chk = Checker(m, d)
    qs, e0 = ik(m, d, (X0 + 0.16, 0.06, 0.30), zdir=(0, 0, -1), restarts=6)
    qg, e1 = ik(m, d, (X0 - 0.098, e_mm / 1000, 0.012), zdir=(0, 0, -1), restarts=6)
    return m, d, chk, np.array(qs), np.array(qg), e0, e1


def steer(a, b, step=STEP):
    v = b - a; L = np.linalg.norm(v)
    return b if L <= step else a + v / L * step


def rrt_connect(chk, qs, qg, max_iter=3000, seed=0):
    rng = np.random.default_rng(seed)
    trees = [dict(nodes=[qs], parent=[-1]), dict(nodes=[qg], parent=[-1])]

    def nearest(tree, q):
        d = [np.linalg.norm(nd - q) for nd in tree["nodes"]]
        return int(np.argmin(d))

    def extend(tree, q):
        i = nearest(tree, q)
        qn = steer(tree["nodes"][i], q)
        if not chk.edge(tree["nodes"][i], qn):
            return None, i
        tree["nodes"].append(qn); tree["parent"].append(i)
        return len(tree["nodes"]) - 1, i

    for _ in range(max_iter):
        for t in range(2):
            qrand = rng.uniform(-QB, QB, 6)
            idx, _ = extend(trees[t], qrand)
            if idx is None:
                continue
            other = 1 - t
            q_target = trees[t]["nodes"][idx]
            j = nearest(trees[other], q_target)
            while True:
                qn = steer(trees[other]["nodes"][j], q_target)
                if not chk.edge(trees[other]["nodes"][j], qn):
                    break
                trees[other]["nodes"].append(qn); trees[other]["parent"].append(j)
                j = len(trees[other]["nodes"]) - 1
                if np.linalg.norm(qn - q_target) < STEP:
                    p1 = path_from(trees[t], idx)
                    p2 = path_from(trees[other], j)
                    return p1 + p2[::-1]
    return None


def path_from(tree, i):
    out = []
    while i != -1:
        out.append(tree["nodes"][i]); i = tree["parent"][i]
    return out[::-1]


def rrt_star(chk, qs, qg, max_iter=3000, seed=0, radius=0.6):
    rng = np.random.default_rng(seed)
    nodes = [qs]; parent = [-1]; cost = [0.0]
    best = None
    for it in range(max_iter):
        qrand = qg if rng.random() < 0.1 else rng.uniform(-QB, QB, 6)
        d = [np.linalg.norm(nd - qrand) for nd in nodes]
        i = int(np.argmin(d))
        qn = steer(nodes[i], qrand)
        if not chk.edge(nodes[i], qn):
            continue
        nodes.append(qn); parent.append(i); cost.append(cost[i] + np.linalg.norm(qn - nodes[i]))
        j = len(nodes) - 1
        near = [k for k in range(len(nodes) - 1) if np.linalg.norm(nodes[k] - qn) < radius]
        for k in near:
            c = cost[k] + np.linalg.norm(nodes[k] - qn)
            if c < cost[j] and chk.edge(nodes[k], qn):
                parent[j] = k; cost[j] = c
        for k in near:
            c = cost[j] + np.linalg.norm(nodes[k] - qn)
            if c < cost[k] and chk.edge(nodes[j], nodes[k]):
                parent[k] = j; cost[k] = c
        if np.linalg.norm(qn - qg) < STEP and chk.edge(qn, qg):
            if best is None or cost[j] + np.linalg.norm(qn - qg) < best[0]:
                best = (cost[j] + np.linalg.norm(qn - qg), path_from(dict(nodes=nodes, parent=parent), j) + [qg])
    return best[1] if best else None


if __name__ == "__main__":
    for planner in ["RRTConnect", "RRTstar"]:
        m, d, chk, qs, qg, e0, e1 = setup(5.0)
        print(f"{planner}: IK error start {e0*1000:.2f}mm goal {e1*1000:.2f}mm")
        t0 = time.time()
        path = rrt_connect(chk, qs, qg) if planner == "RRTConnect" else rrt_star(chk, qs, qg)
        dt = time.time() - t0
        if path is None:
            print(f"  {planner}: failed  {dt:.1f}s  checks {chk.calls}")
        else:
            L = sum(np.linalg.norm(path[i + 1] - path[i]) for i in range(len(path) - 1))
            print(f"  {planner}: success  joint path length {L:.2f} rad  points {len(path)}  "
                  f"{dt:.1f}s  collision checks {chk.calls}")
