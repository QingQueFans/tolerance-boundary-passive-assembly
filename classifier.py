"""Learning vs threshold (Section VI): random split and grouped split."""
import numpy as np, csv
from sklearn.ensemble import HistGradientBoostingClassifier
rows = []
with open("data/corpus_unified.csv", newline="") as f:
    for r in csv.DictReader(f):
        try:
            v = float(r["success"]); e = float(r["e_mm"]); h = float(r["h_mm"])
            if h <= 0 or v not in (0.0, 1.0): continue
            rows.append([float(r["w_over_h"]), float(r["c_over_h"]), float(r["angle_deg"]),
                         float(r["v_mps"]), float(r["mu"]), e / h, float(r["yaw_deg"]),
                         float(r["aspect"] or 0), float(r["mass_scale"] or 0), int(v)])
        except Exception: continue
A = np.array(rows); X = A[:, :9]; y = A[:, 9].astype(int)
def thresh(Xte, yte):
    best = (0, 0)
    for t in np.linspace(0.5, 3.0, 51):
        a = ((Xte[:, 5] < t) == (yte == 1)).mean()
        if a > best[0]: best = (a, t)
    return best
# random split
rng = np.random.default_rng(0); idx = rng.permutation(len(y)); cut = int(.75 * len(y))
tr, te = idx[:cut], idx[cut:]
g = HistGradientBoostingClassifier(max_iter=150, max_depth=6).fit(X[tr], y[tr])
print("random: GBM %.3f  threshold %.3f (t=%.2f)" % (g.score(X[te], y[te]), *thresh(X[te], y[te])))
# grouped split by geometry configuration
key = (A[:, 0] * 1000 + A[:, 1] * 100 + A[:, 2]).astype(int)
uk, inv = np.unique(key, return_inverse=True)
groups = np.random.default_rng(0).permutation(len(uk)); test_g = set(groups[: len(uk) // 4])
mask = np.array([inv[i] in test_g for i in range(len(y))])
g2 = HistGradientBoostingClassifier(max_iter=150, max_depth=6).fit(X[~mask], y[~mask])
print("grouped: GBM %.3f  threshold %.3f (t=%.2f)" % (g2.score(X[mask], y[mask]), *thresh(X[mask], y[mask])))
