# Claims audit

Principle: single-factor claims are based only on controlled sweeps (all other parameters
fixed). The pooled corpus is used only for descriptive maps and for training the classifier,
because its generation design is confounded (c/h is tied to w/h; yaw is mixed with aspect).

## Claims supported by controlled sweeps

| Claim | Evidence | Strength |
|---|---|---|
| Tolerance boundary e*/h ≈ 1.9–2.2 (last 50% crossing; c/h = 1.25, 45°, aspect = 1) | Controlled sweeps + 302,000-run corpus | Strong |
| Three outcomes: pass / jam / escape | Failure-mode statistics | Strong |
| Determinism (repeated runs identical) | 12 repeated runs | Strong |
| Isolated failure points | Controlled sweeps | Strong |
| Classifier outperforms a single threshold (grouped 89.6% vs 82.1%) | 302,000 clean rows, grouped by configuration | Medium (within corpus) |
| Cascade: precision set by the last stage | Two-stage simulation | Medium |
| Cascade: tolerance set by the first stage (2.0 → 2.4 failure point) | Two-stage simulation | Medium |
| Pre-goal decomposition (2D 20/20, 6D 10/10) | 624 runs | Strong |

## Claims downgraded or withdrawn

| Claim | Status | Reason |
|---|---|---|
| Yaw broadens the transition by 3× | Not reproduced | Confounded corpus (aspect and c/h are tied to yaw) |
| Yaw reduces the tolerance | Withdrawn | Controlled sweep 0° → 2° gives 2.06 → 2.24 (weak increase) |
| c/h = 1.20 geometric resonance | Artifact | Confounded with w/h |
| Angle effect | Not credible | Corpus angle is always 45° |
| Global closed-form fit | Failed | R² = 0.12 |
| Linear composition of errors | Not supported | Nonlinear response, bifurcations |
| Field / capture set valid in free space | Matched by the controller | Repeated comparisons |
| 375× universal speedup | Single scene | Multi-scene median 2.6× |
| 20× contact absorption | Artifact | Position clamping |

## Methodological notes

1. A confounded corpus cannot support single-factor causal analysis; controlled sweeps are required.
2. Repeating a deterministic simulation is not a measure of uncertainty; the non-monotonicity
   is a bifurcation, not noise.
3. Threshold fitting and boundary tilt are different things; a tilted contour is not a shifted
   50% threshold.
4. Sampling inside a field is needed to separate regional failure from isolated failure points.

## Claims supported by the released evidence

In passive assembly, the tolerance boundary is about e*/h ≈ 1.9–2.2; the response is
deterministic with isolated failure points; a single threshold (selected on the training rows)
reaches 82.1%, while a classifier reaches 89.6% under a grouped, leakage-free split; in a
cascade, precision is set by the last stage and tolerance by the first.

## Learning versus threshold: a leakage-free comparison

Random split: GBM 95.0% vs threshold 81.5% (+13.5 points). The problem: rows from the same
geometry configuration appear on both sides, which is leakage.

Grouped split (10 configuration groups, 2 of 10 held out):

| Method | Accuracy |
|---|---|
| GBM | 89.6% |
| Single threshold (selected on training rows, e/h < 1.75) | 82.1% |
| Difference | +7.5 points |

The classifier still wins, but the advantage falls from 13.5 to 7.5 points.
