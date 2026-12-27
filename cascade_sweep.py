"""Shrinking-aperture cascade: boundary per configuration (Section V).

Uses the same persistent 50% crossing as Section IV-A: a centered 11-point
moving window over the success labels, then the last index with windowed
success >= 0.5 advanced by one grid step.
"""
import cascade, numpy as np, math
H = cascade.HALF
def sweep(cs, es, ang=45.0):
    out = []
    for e_h in es:
        w = 0.030; c = cs[-1] * H; Lc = (w - c) / math.tan(math.radians(ang))
        try: y = cascade.run(e=e_h * H, stages=len(cs), c_list=[x * H for x in cs], w=w, Lc=Lc)
        except Exception: y = float("nan")
        out.append(int(abs(y) / H <= 1.2))
    return np.array(out)
if __name__ == "__main__":
    es = np.arange(0.4, 3.01, 0.05)
    for name, cs in [("single 1.1", [1.1]), ("two 1.4->1.1", [1.4, 1.1]),
                     ("three 1.6->1.4->1.1", [1.6, 1.4, 1.1])]:
        s = sweep(cs, es); ms = np.convolve(s, np.ones(11) / 11, mode="same")
        above = np.where(ms >= 0.5)[0]
        nxt = (round(float(es[above[-1] + 1]), 2)
               if len(above) and above[-1] + 1 < len(es) else "none")
        print(name, nxt)
