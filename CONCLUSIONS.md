# Results summary

Every claim below is supported either by controlled sweeps (one factor varied, all others
fixed) or by group-based validation on the large corpus.

## A. Tolerance boundary

| Claim | Evidence | Confidence |
|---|---|---|
| Single-stage boundary e*/h ≈ 1.9–2.2 (baseline w/h = 3.0, c/h = 1.25, 45°, yaw 0°) | Controlled sweeps, last 50% crossing | High |
| Boundary approximately insensitive to mouth width w/h (2.5–3.5); weak increase 1.88 → 2.16 | Controlled | Medium |
| Boundary approximately insensitive to throat width c/h (1.05–1.30): 2.05–2.10 | Controlled | Medium |
| Weak increase with chamfer angle (30–60°): 2.00 / 2.05 / 2.15 | Controlled | Medium |
| Boundary approximately insensitive to initial yaw (≤2°): 2.06 / 2.16 / 2.24, weak increase | Controlled | High |

Summary: the boundary is about 2.0 h; the block width is the dominant length scale, and the
funnel geometry has only a weak effect (at most about 0.3).

## B. Cascade composition

| Claim | Evidence | Confidence |
|---|---|---|
| Same-specification cascade: boundary unchanged | 181,500-run corpus; n = 1/2/3 curves coincide | High |
| Same-specification cascade: residual improves 10–15% per stage (0.080 → 0.067 → 0.061 h) | Same corpus | High |
| Shrinking cascade: boundary increases 0.10–0.15 per stage (2.10 → 2.25 → 2.35) | Controlled, diminishing returns | Medium |

## C. Outcomes and determinism

| Claim | Evidence | Confidence |
|---|---|---|
| Three outcomes: pass / jam / escape | Phase maps + failure-mode statistics | High |
| Deterministic response (12 repeated runs identical) | Controlled | High |
| Isolated failure bands | Visible in the pose2d model | Medium |
| Bands are specific to the pose2d model; the cascade model shows at most one flip | Controlled comparison | Medium |

## D. Learning versus threshold

| Method | Accuracy (grouped by configuration, leakage-free) |
|---|---|
| Gradient-boosted trees | 89.6% |
| Single threshold (selected on training rows, e/h < 1.75) | 82.1% |
| Difference | +7.5 points |

The random split gives 95.0% versus 81.5%, but that split leaks; the grouped result is the
one reported.

## E. Pre-goal decomposition (direction constraint)

| Experiment | Rejection | Decomposition |
|---|---|---|
| 2D (20 runs) | 16/20 | 20/20 |
| 6D (10 runs) | 2/10 | 10/10 |
| Strictness sweep (624 runs) | Benefit grows monotonically with strictness | Cost constant |

## F. Hypotheses tested and not supported

| Hypothesis | Result |
|---|---|
| Closed-form analytic fit | R² = 0.12 |
| Constant compression ratio | Compression ratio varied from 0.008 to 0.21 |
| Mouth-grazing rule e* = w − h | Agrees only near w/h = 3 |
| Mouth/throat two-branch formula | Neither branch supported |
| Yaw broadens the transition by 3× | Confounded corpus; not reproduced in controlled sweeps |
| Optimal chamfer angle | 30/45/60 = 2.00/2.05/2.15, weak increase; no optimum established |
| Linear composition of errors | Nonlinear, with bifurcations |

## G. Limitations

- 2D single model family (pose2d / cascade), idealized contact
- No hardware validation
- Corpus design is confounded (used only for training, not for single-factor claims)
- Isolated failure bands appear only in the pose2d model
