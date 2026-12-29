"""Large background sweep: strictness -> benefit in 2D and 6D across several scenes"""
import numpy as np, csv, os, sys, time, json
import mujoco, plan6d
from ur10e_scene import ik

OUT = "experiments/data/strictness_big.csv"
FIELDS = ["dim", "scene", "thr", "mode", "seed", "success", "iters"]


def log(*a):
    print(*a, flush=True)


# ---------- 2D ----------
WALLS2 = [(0.40, 0.0, 0.50, 0.48), (0.50, 0.52, 0.60, 1.0)]


def hit2(p):
    for x0, y0, x1, y1 in WALLS2:
        if x0 - 0.008 <= p[0] <= x1 + 0.008 and y0 - 0.008 <= p[1] <= y1 + 0.008:
            return True
    return False


def free2(a, b, n=15):
    return not any(hit2(a + (b - a) * i / n) for i in range(n + 1))


def run2(seed, thr, mode, step=0.05, maxit=4000, pb=0.2, dpre=0.05):
    S = np.array([0.05, 0.5]); G = np.array([0.95, 0.5]); E = np.array([1.0, 0.0])
    PRE = G - E * dpre
    rng = np.random.default_rng(seed); nodes = [S.copy()]
    for it in range(maxit):
        u = rng.uniform()
        if u < pb:
            d = rng.uniform(0.08, 0.30); q = G - E * d + rng.normal(0, 0.03, 2)
        else:
            q = rng.uniform(0, 1, 2)
        dd = [np.linalg.norm(n - q) for n in nodes]; i = int(np.argmin(dd))
        if dd[i] < 1e-9:
            continue
        new = nodes[i] + (q - nodes[i]) / dd[i] * min(step, dd[i])
        if not free2(nodes[i], new):
            continue
        nodes.append(new)
        if mode == "rej":
            if np.linalg.norm(new - G) < step and free2(new, G):
                td = (G - new) / (np.linalg.norm(G - new) + 1e-9)
                if abs(E[0] * td[1] - E[1] * td[0]) <= thr:
                    return True, it + 1
        else:
            if np.linalg.norm(new - PRE) < 0.08 and free2(new, PRE) and free2(PRE, G):
                return True, it + 1
    return False, maxit


# ---------- 6D ----------
def make6(scene):
    rng = np.random.default_rng(100 + scene)
    pil = tuple((rng.uniform(0.45, 0.75), rng.uniform(-0.15, 0.15),
                 rng.uniform(0.08, 0.16), rng.uniform(0.02, 0.05),
                 rng.uniform(0.08, 0.16)) for _ in range(2))
    out = plan6d.setup(e_mm=5.0, pillars=pil)
    m, d, chk, qs, qg = out[0], out[1], out[2], out[3], out[4]
    site = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "tool_tip_site")

    def fk(q):
        d.qpos[:6] = q; mujoco.mj_kinematics(m, d); return np.array(d.site_xpos[site])

    pg = fk(np.array(qg))
    try:
        qpre, _ = ik(m, d, tuple(pg + np.array([0, 0, 0.03])), zdir=(0, 0, -1), restarts=4)
    except Exception:
        qpre = np.array(qg)
    return m, d, chk, np.array(qs), np.array(qg), np.array(qpre), fk


def run6(ctx, seed, thr, mode, maxit=1500, step=0.5):
    m, d, chk, qs, qg, qpre, fk = ctx
    rng = np.random.default_rng(seed); nodes = [qs.copy()]
    for it in range(maxit):
        u = rng.uniform()
        if u < 0.2:
            q = qg.copy()
        elif u < 0.45:
            q = qpre + rng.normal(0, 0.15, 6)
        else:
            q = rng.uniform(-3, 3, 6)
        dd = [np.linalg.norm(n - q) for n in nodes]; i = int(np.argmin(dd))
        if dd[i] < 1e-9:
            continue
        new = nodes[i] + (q - nodes[i]) / dd[i] * min(step, dd[i])
        if not chk.valid(new):
            continue
        nodes.append(new)
        if mode == "rej":
            if np.linalg.norm(new - qg) < 0.2 and chk.edge(new, qg):
                dv = fk(qg) - fk(new); nv = np.linalg.norm(dv) + 1e-9
                if -dv[2] / nv >= thr:
                    return True, it + 1
        else:
            if np.linalg.norm(new - qpre) < 0.3 and chk.edge(new, qpre):
                return True, it + 1
    return False, maxit


def main():
    new = not os.path.exists(OUT)
    f = open(OUT, "a", newline="", encoding="utf-8")
    w = csv.DictWriter(f, fieldnames=FIELDS)
    if new:
        w.writeheader()
    t0 = time.time()

    # 2D sweep
    for thr in [0.40, 0.20, 0.10, 0.05]:
        for mode in ["rej", "pre"]:
            for s in range(30):
                ok, it = run2(s, thr, mode)
                w.writerow(dict(dim=2, scene=0, thr=thr, mode=mode, seed=s,
                                success=int(ok), iters=it))
            f.flush()
            log(f"[2D] thr={thr} {mode} done  {time.time()-t0:.0f}s")

    # 6D sweep
    for scene in range(8):
        try:
            ctx = make6(scene)
        except Exception as e:
            log("scene", scene, "fail", e); continue
        for thr in [0.5, 0.7, 0.9]:
            for mode in ["rej", "pre"]:
                for s in range(8):
                    ok, it = run6(ctx, s, thr, mode)
                    w.writerow(dict(dim=6, scene=scene, thr=thr, mode=mode, seed=s,
                                    success=int(ok), iters=it))
                f.flush()
        log(f"[6D] scene {scene} done  {time.time()-t0:.0f}s")

    f.close()
    log("ALL DONE", time.time() - t0)


if __name__ == "__main__":
    main()
