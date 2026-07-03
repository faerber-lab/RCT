# Example experiment scripts

These are **representative SLURM scripts**, one per type of run in the paper.
Paths, partition names, module loads, and resource directives are specific to
our cluster — adapt them to your environment. The complete set of runs is not
shipped; instead it is declared in [`../experiments.yaml`](../experiments.yaml)
and rendered by [`../gen_experiments.py`](../gen_experiments.py), so any run can
be regenerated from that single spec.

| Example | Run type |
|---|---|
| `D_tvl_baseline_eval.sh` | **Eval-only** — reproduce the TVL baseline retrieval numbers from a released checkpoint (no training). |
| `C_rct_only_union.sh` | **Single-source training** — train on RCT alone, evaluate on SSVTP/HCT/RCT. |
| `E_tvl_plus_rct_union.sh` | **Multi-source training** — SSVTP + HCT + RCT, size-weighted importance sampling. This is the main negative-transfer result. |
| `E_tvl_plus_rct_deep5.sh` | **Depth-filtered variant** — same as above but trained on the `deep5` density-filtered split (5 deepest frames per trajectory). |
| `E_tvl_plus_rct_holdpos_p5.sh` | **Holdout-split variant** — position-disjoint train/test split (generalization to unseen contact positions). |
| `E_tvl_plus_rct_random1pct.sh` | **Low-data variant** — random 1% of RCT training rows. |

The key per-run knobs (also visible in each script) are:

- `--datasets {ssvtp,hct,rct}` — training sources
- `--rct_train_csv / --rct_test_csv` — which split CSV to use (built by the
  `tools/splits/` scripts)
- `--importance_sampling` — per-dataset sampling ratios for multi-source runs

See [`../README.md`](../README.md) for the full table of all runs and their
exact configurations.
