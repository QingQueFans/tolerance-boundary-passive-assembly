"""Learning vs threshold (Section VI): random split and grouped split.

The grouped protocol partitions the corpus into ten geometry-configuration
groups and holds out two of the ten groups (20%); no configuration appears on
both sides.  The single threshold is selected on the training rows only and
then evaluated on the held-out rows, so it is not oracle-tuned on the test set.
Missing aspect/mass values are read as 0 (the corpus leaves them empty for two
of the five generator families).
"""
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


def thresh(Xtr, ytr, Xte, yte):
    """Fit the single e/h threshold on train; return (test accuracy, t)."""
    best = (-1.0, 0.0)
    for t in np.linspace(0.5, 3.0, 51):
        a = ((Xtr[:, 5] < t) == (ytr == 1)).mean()
        if a > best[0]: best = (a, t)
    t = best[1]
    return ((Xte[:, 5] < t) == (yte == 1)).mean(), t


# random split
rng = np.random.default_rng(0); idx = rng.permutation(len(y)); cut = int(.75 * len(y))
tr, te = idx[:cut], idx[cut:]
# random_state fixes the internal early-stopping validation split, so the
# reported accuracies do not drift by ~0.1 percentage point between runs.
g = HistGradientBoostingClassifier(max_iter=150, max_depth=6,
                                   random_state=1).fit(X[tr], y[tr])
print("random: GBM %.3f  threshold %.3f (t=%.2f, selected on train)"
      % (g.score(X[te], y[te]), *thresh(X[tr], y[tr], X[te], y[te])))
# grouped split by geometry configuration
key = (A[:, 0] * 1000 + A[:, 1] * 100 + A[:, 2]).astype(int)
uk, inv = np.unique(key, return_inverse=True)
groups = np.random.default_rng(0).permutation(len(uk)); test_g = set(groups[: len(uk) // 4])
mask = np.array([inv[i] in test_g for i in range(len(y))])
print("grouped split: %d of the %d configuration groups (%.0f%%) held out"
      % (len(test_g), len(uk), 100.0 * len(test_g) / len(uk)))
g2 = HistGradientBoostingClassifier(max_iter=150, max_depth=6,
                                    random_state=1).fit(X[~mask], y[~mask])
print("grouped: GBM %.3f  threshold %.3f (t=%.2f, selected on train)"
      % (g2.score(X[mask], y[mask]), *thresh(X[~mask], y[~mask], X[mask], y[mask])))
