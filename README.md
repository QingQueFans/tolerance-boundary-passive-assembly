# tolerance-boundary-passive-assembly

Simulation study of passive assembly tolerance: geometry insensitivity, cascade composition, learning vs threshold, and use in direction-constrained planning.

## How to run

```bash
pip install -r requirements.txt
export PYTHONPATH=$PWD MUJOCO_GL=egl
python boundary.py          # Table II controlled sweeps (persistent 50% crossing)
python cascade_sweep.py     # Section V shrinking cascade (2.10 -> 2.25 -> 2.35)
python classifier.py        # Section VI: random 95.0/81.5, grouped 89.6/82.1
python pose2d_2stage.py     # two-stage same-spec test
```

## Scripts and data -> claims

| Claim | Script | Data |
|---|---|---|
| 302,000 clean insertions | `unify_corpus.py` | `data/corpus_unified.csv` |
| 181,500 same-spec cascade runs | `pose2d_2stage.py`, corpus generator | `data/corpus_stages.csv` |
| 624 planning runs (2D/6D) | `big_sweep.py` | `data/strictness_big.csv` |
| Boundary / invariance to yaw | `boundary.py` | run-on-the-fly |
| Shrinking cascade | `cascade_sweep.py` | run-on-the-fly |
| Learning vs threshold | `classifier.py` | `data/corpus_unified.csv` |
| Planning decomposition | `rrt_dir_sample.py`, `plan6d.py` | `data/strictness_big.csv` |

`pose2d.py` — 2D block + funnel/channel MuJoCo model. `cascade.py` — shrinking-aperture cascade. `ur10e_scene.py` / `plan6d.py` — UR10e 6D planning (requires the UR10e MuJoCo model, not included).

## Status

- Code and data: MIT license.
- Raw family-by-family CSVs and the UR10e MuJoCo model are omitted for size.
- The classifier script reproduces the grouped-split numbers in the paper (89.6% vs 82.1%). The grouped split holds out two of the ten configuration groups (20%), and the single threshold is selected on the training rows only.

## Results

`RESULTS.md` summarizes the numbers reported in the paper and the script that produces each.

## Citation

```bibtex
@misc{Li2026ToleranceBoundary,
  author = {Minglang Li},
  title  = {Tolerance Boundary of Passive Assembly: Simulation Study of Error Absorption and Its Implications for Constrained Manipulation Planning},
  year   = {2026},
  note   = {Code and data: https://github.com/QingQueFans/tolerance-boundary-passive-assembly}
}
```

If the paper is accepted, please cite the published version.
