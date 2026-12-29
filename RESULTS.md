# Results summary

Key numbers reported in the paper, with the data or script that produces them.

## Tolerance boundary

| Setting | e*/h |
|---|---|
| Initial yaw 0° / 1° / 2° | 2.06 / 2.16 / 2.24 |
| Mouth width w/h = 2.5 / 3.0 / 3.5 | 1.88 / 2.06 / 2.16 |
| Throat width c/h = 1.05–1.30 | 2.05–2.10 |
| Chamfer angle 30° / 45° / 60° | 2.00 / 2.05 / 2.15 |

`boundary.py` reproduces the table. Baseline: w/h = 3.0, c/h = 1.25, yaw 0°, α = 45°,
v = 0.02 m/s, μ = 0.4, aspect = 1.0, h = 10 mm.

## Cascade composition

| Cascade | Boundary e*/h |
|---|---|
| Same-specification, n = 1 / 2 / 3 | unchanged |
| Shrinking, n = 1 / 2 / 3 | 2.10 / 2.25 / 2.35 |

Residual median |y|/h for same-specification stages: 0.080 → 0.067 → 0.061.
`cascade_sweep.py` reproduces the shrinking cascade; the same-specification corpus is
`data/corpus_stages.csv`.

## Learning versus threshold (grouped split)

| Method | Accuracy |
|---|---|
| Gradient-boosted trees | 89.6% |
| Single threshold (selected on training rows, e/h < 1.75) | 82.1% |

`classifier.py` reproduces both numbers; the random split gives 95.0% / 81.5% and is
reported only to quantify the leakage.

## Pre-goal decomposition (624 runs)

Success and median iterations for rejection versus pre-goal decomposition at each
strictness level are in the paper's Table III and in `data/strictness_big.csv`.
