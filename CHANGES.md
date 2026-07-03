# Code Changes Relative to TVL

Our code is built on the official **TVL** (Touch-Vision-Language) codebase:

- Upstream: <https://github.com/Max-Fu/tvl.git>
- Base commit: `f489503d829be1eec1f800070cdbec02aede4246`
  (*Merge pull request #10*, 2025-06-02)

All our modifications are made on top of this exact commit. The core
modifications to upstream files are provided as a single patch:
[`tvl_modifications.patch`](tvl_modifications.patch). To reproduce our code
from a clean checkout:

```bash
git clone https://github.com/Max-Fu/tvl.git
cd tvl && git checkout f489503
git apply /path/to/tvl_modifications.patch
# then add the new files listed under "New files" below
```

---

## 1. Modified upstream files (core method)

Captured in `tvl_modifications.patch` (+190 / −19 lines across 5 files).

| File | Change |
|---|---|
| `tvl_enc/tacvis.py` | **New `RCTDataset` class** (~85 lines). Loads our RCT dataset (per-material reference photo as vision, DIGIT tactile image, caption). CSV is the sole source of truth; supports a `csv_filename` override so any split/variant CSV can be loaded without changing directory layout. Uses the v1 center-crop vision path to match the texture-patch framing the encoder expects. |
| `tvl_enc/main_pretrain.py` | Registers `rct` as a selectable dataset (`--datasets ... rct`); adds `--rct_train_csv` / `--rct_test_csv` to point training/eval at specific split CSVs; wires `RCTDataset` into the train/val dataset construction and importance sampling. |
| `tvl_enc/loss.py` | Adds `use_vision_gt_distribution` flag to `TVLLoss`. RCT vision is shared per material (many rows share an identical vision embedding), so strict-diagonal retrieval accuracy is ill-defined. When enabled, tactile→vision retrieval uses `gt_distribution = V @ Vᵀ` as a multi-positive ground truth. Default `False` preserves the original strict-diagonal protocol for SSVTP/HCT. |
| `tvl_enc/tools/visualize_affinity.py` | Adds `--multi_positive_vision` (plumbs the multi-positive eval above into the retrieval evaluator) and `--rct_test_csv`. Rewrites inference to **chunked forward passes** (256 samples/chunk, accumulate embeddings) so large RCT test pools no longer OOM the GPU (original code did a single forward over all N samples). |
| `tvl_enc/util/misc.py` | One-line `torch.load(..., weights_only=False)` for checkpoint-loading compatibility with newer PyTorch. |

---

## 2. New files

These are new files, grouped under `tools/` in this repository. To use them,
drop them into `tvl_enc/tools/` of the patched TVL checkout (they are flat,
standalone scripts). They define how every split and table in the paper is
produced.

### 2a. Dataset / split construction — `tools/splits/`

| File | Purpose |
|---|---|
| `tools/splits/make_random_split.py` | TVL-style random row-level train/test split for RCT. |
| `tools/splits/make_trajectory_split.py` | Trajectory-disjoint vs random-frame split pair (trajectory-leakage study). |
| `tools/splits/make_material_holdout_split.py` | Material-disjoint (unseen-material) train/test split; produces the K=20 material-holdout splits used as the main RCT eval. |
| `tools/splits/make_category_holdout_split.py` | Category-disjoint train/test split. |
| `tools/splits/make_axis_holdout_split.py` | Axis-disjoint split (axis = a held-out metadata dimension, e.g. position/sensor). |
| `tools/splits/filter_csv_axis.py` | Filter an RCT CSV to rows whose axis value is in a given set. |
| `tools/splits/make_density_filter.py` | Filter a CSV by frame density (full / uniform5 / deep5). |
| `tools/splits/make_deepest_k_filter.py` | Keep only the K deepest frames per trajectory. |
| `tools/splits/make_density_test_variants.py` | Generate the 6 test CSVs for the trajectory-leakage *mechanism* experiment. |
| `tools/splits/make_caption_variant.py` | Rewrite an RCT CSV's caption column from an alternate annotation source. |

### 2b. Results aggregation — `tools/results/`

| File | Purpose |
|---|---|
| `tools/results/parse_eval_logs.py` | Parse SLURM logs into a `results.csv` of retrieval-eval numbers. |
| `tools/results/make_baseline_seed_tables.py` | Build baseline/seed tables from `results.csv`. |
| `tools/results/make_paper_tables.py` | Pivot `results.csv` into the paper-ready tables. |

### 2c. Leakage audits & analyses — `tools/leakage/`, `tools/analysis/`

These back the split-leakage and density/depth findings in the paper.

| File | Purpose |
|---|---|
| `tools/leakage/audit_tvl_trajleakage.py` | Quantify how often a test frame's trajectory also has frames in train. |
| `tools/leakage/audit_hct_raw_pixel.py` | Zero-learning raw-pixel audit of HCT train/test overlap. |
| `tools/leakage/analyze_trajleakage.py` | Build the split-comparison (leakage) tables. |
| `tools/analysis/analyze_density.py` | Analyze accuracy by leakage condition × frame density. |
| `tools/analysis/diagnose_rct_depth_signal.py` | Test whether a checkpoint's tactile features encode depth-evolution signal. |
| `tools/analysis/viz_depth_progression.py` | Visualize material photo + DIGIT frames across contact depth. |

---

## 3. Experiment scripts (reproducibility — recommended)

Under `experiments/`:

- `experiments.yaml` + `gen_experiments.py` — **declarative spec of every
  training/eval run**; the full set of SLURM scripts is rendered from this.
- `experiments/examples/` — **6 representative scripts**, one per run type
  (eval-only, single-source, multi-source, depth-filtered, holdout-split,
  low-data), with a README mapping each to its role. See
  `experiments/examples/README.md`.

We ship the generator plus a few examples rather than all rendered scripts,
since paths/partitions/modules are cluster-specific. Any run can be
regenerated from `experiments.yaml`. The full table of runs (datasets, split
CSVs, importance-sampling ratios, hyperparameters) is documented in
`experiments/README.md`.

---

## Not included in the supplement

- The unmodified upstream TVL code (linked above by commit hash).
- Raw dataset archives and images (released separately).
- Generated artifacts: `cache/`, `outputs/`, `__pycache__/`, `slurm-*.out`.
- One-off smoke tests and checkpoint-diagnostic scripts used during development.
