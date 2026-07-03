"""Pivot results.csv into paper-ready tables.

Treats `rerun_<X>_multipos` and `<X>` as the same underlying training run
(distinguished only by --multi_positive_vision at eval time).

Produces:
  paper/outputs/tables/main_per_dataset.md
  paper/outputs/tables/ablation_K.md
  paper/outputs/tables/ablation_category.md
  paper/outputs/tables/ablation_axis.md       (position + DIGIT holdout)
  paper/outputs/tables/ablation_digit_train.md (single-DIGIT training)
  paper/outputs/tables/ablation_random1pct.md
  paper/outputs/tables/wide.csv               (long->wide, one row per training)

Usage:
    cd paper/code/tvl/tvl_enc
    python -m tools.make_paper_tables \\
        --in_csv  /data/.../paper/outputs/results.csv \\
        --out_dir /data/.../paper/outputs/tables
"""
import argparse
import csv
import os
import re
from collections import defaultdict


def strip_rerun(name):
    """rerun_<X>_multipos -> <X>; combined_<X> -> <X>. Otherwise unchanged."""
    if name.startswith("rerun_") and name.endswith("_multipos"):
        name = name[len("rerun_"):-len("_multipos")]
    if name.startswith("combined_"):
        name = name[len("combined_"):]
    return name


def fmt(v):
    if v is None:
        return "  -- "
    return f"{v:5.2f}"


def load_rows(path):
    rows = []
    for r in csv.DictReader(open(path)):
        r["multipos"] = int(r["multipos"])
        try:
            r["acc1"] = float(r["acc1"]) if r["acc1"] else None
        except ValueError:
            r["acc1"] = None
        try:
            r["pool_size"] = int(r["pool_size"]) if r["pool_size"] else None
        except ValueError:
            r["pool_size"] = None
        try:
            r["similarity_threshold"] = float(r["similarity_threshold"])
        except ValueError:
            r["similarity_threshold"] = None
        r["base_exp"] = strip_rerun(r["experiment"])
        rows.append(r)
    return rows


def index_by_key(rows):
    """index[(base_exp, eval_dataset, rct_test_csv_or_none, modality_pair, threshold, multipos)] = acc1.
    For multiple jobids with same key, keeps the latest jobid's number.
    """
    idx = {}
    jobid = {}
    for r in rows:
        key = (
            r["base_exp"],
            r["eval_dataset"],
            r["rct_test_csv"] if r["eval_dataset"] == "rct" else "",
            r["modality_pair"],
            r["similarity_threshold"],
            r["multipos"],
        )
        if key not in idx or int(r["jobid"]) > int(jobid.get(key, "0")):
            idx[key] = r["acc1"]
            jobid[key] = r["jobid"]
    return idx


def lookup(idx, base_exp, eval_ds, rct_csv, modality, thresh, multipos):
    return idx.get((base_exp, eval_ds, rct_csv if eval_ds == "rct" else "", modality, thresh, multipos))


# Standard threshold for tac-text headline number
TAC_TEXT_THRESH = 0.6356450319
TAC_VIS_THRESH = 0.9  # only one threshold for tac-vis (the default)


def per_dataset_columns(idx, base_exp, rct_csv_orig, rct_csv_deep5=None):
    """Return columns dict for a single experiment row across SSVTP/HCT/RCT.
    Each cell has both multipos=0 and multipos=1 numbers."""
    out = {}
    for ds in ("ssvtp", "hct"):
        for mod, thresh, label in [("tac_vis", TAC_VIS_THRESH, "tv"), ("tac_text", TAC_TEXT_THRESH, "tt")]:
            v0 = lookup(idx, base_exp, ds, "", mod, thresh, 0)
            v1 = lookup(idx, base_exp, ds, "", mod, thresh, 1)
            out[f"{ds}_{label}_0"] = v0
            out[f"{ds}_{label}_1"] = v1
    # rct_orig
    for mod, thresh, label in [("tac_vis", TAC_VIS_THRESH, "tv"), ("tac_text", TAC_TEXT_THRESH, "tt")]:
        v0 = lookup(idx, base_exp, "rct", rct_csv_orig, mod, thresh, 0)
        v1 = lookup(idx, base_exp, "rct", rct_csv_orig, mod, thresh, 1)
        out[f"rct_orig_{label}_0"] = v0
        out[f"rct_orig_{label}_1"] = v1
    # rct_deep5 (optional)
    if rct_csv_deep5 is not None:
        for mod, thresh, label in [("tac_vis", TAC_VIS_THRESH, "tv"), ("tac_text", TAC_TEXT_THRESH, "tt")]:
            v0 = lookup(idx, base_exp, "rct", rct_csv_deep5, mod, thresh, 0)
            v1 = lookup(idx, base_exp, "rct", rct_csv_deep5, mod, thresh, 1)
            out[f"rct_deep5_{label}_0"] = v0
            out[f"rct_deep5_{label}_1"] = v1
    return out


def render_main_per_dataset(idx, experiments, header_md=None,
                            rct_csv_orig="test_matholdout_K20_union.csv",
                            rct_csv_deep5="test_matholdout_K20_union_deep5.csv"):
    """Render one big markdown table: experiments × (SSVTP, HCT, RCT_orig, RCT_deep5) × (tac-vis, tac-text) × (default, multipos)."""
    lines = []
    if header_md is not None:
        lines.append(header_md)
    else:
        lines.append("# Main results: cross-domain training × per-dataset eval\n")
        lines.append(
            "**Independent variable**: training-data composition.\n"
            "- `D_*` = TVL baseline ckpt (SSVTP+HCT, upstream protocol); `A_*` = SSVTP only; `B_*` = HCT only;\n"
            "  `C_*` = RCT only; `AC_*` = SSVTP+RCT; `BC_*` = HCT+RCT; `E_*` = SSVTP+HCT+RCT.\n"
            "- Suffix `_deep5`: RCT train+test restricted to the 5 deepest frames per (material, sensor, position).\n\n"
            "**Controlled (constant across rows)**:\n"
            "- Encoder: ViT-Base tactile + frozen OpenCLIP ViT-L/14 vision/text.\n"
            "- Hyperparams: 200 ep, blr=1.5e-4, batch 256, importance-sampling per yaml.\n"
            "- RCT eval pool: K=20 material-disjoint hold-out (union annotation) — *no RCT material in test appears in train*.\n"
            "- Eval protocol: per-dataset retrieval (each test set scored independently).\n\n"
            "**How to read**:\n"
            "- Cell = `default / multipos` acc1. `default` = strict-diagonal InfoNCE eval; `multipos` = vision-vision soft-label gt-distribution (only changes RCT tac-vis, see §4.3).\n"
            "- `RCTorig` vs `RCTdeep5`: same train, different test pool density (4947 vs 1541 items).\n"
            "- tv = Touch-Vision acc1 @ sim 0.9 (top-1 retrieval); tt = Touch-Language acc1 @ sim 0.6356.\n"
        )
    lines.append(f"RCT eval pool: `{rct_csv_orig}` / `{rct_csv_deep5}`\n")
    header = "| experiment | SSVTP tv | SSVTP tt | HCT tv | HCT tt | RCTorig tv | RCTorig tt | RCTdeep5 tv | RCTdeep5 tt |"
    sep    = "|---|---|---|---|---|---|---|---|---|"
    lines.append(header)
    lines.append(sep)
    for exp in experiments:
        cols = per_dataset_columns(idx, exp, rct_csv_orig, rct_csv_deep5)
        def cell(k0, k1):
            v0, v1 = cols.get(k0), cols.get(k1)
            s0 = fmt(v0); s1 = fmt(v1)
            return f"{s0} / {s1}"
        lines.append(f"| `{exp}` | "
                     f"{cell('ssvtp_tv_0','ssvtp_tv_1')} | "
                     f"{cell('ssvtp_tt_0','ssvtp_tt_1')} | "
                     f"{cell('hct_tv_0','hct_tv_1')} | "
                     f"{cell('hct_tt_0','hct_tt_1')} | "
                     f"{cell('rct_orig_tv_0','rct_orig_tv_1')} | "
                     f"{cell('rct_orig_tt_0','rct_orig_tt_1')} | "
                     f"{cell('rct_deep5_tv_0','rct_deep5_tv_1')} | "
                     f"{cell('rct_deep5_tt_0','rct_deep5_tt_1')} |")
    return "\n".join(lines)


def render_special_rct_csv(idx, experiments, rct_csv, title):
    """Generic table where each experiment uses its own RCT test variant."""
    lines = [f"# {title}\n",
             f"RCT test pool: `{rct_csv}`\n",
             "| experiment | SSVTP tv | SSVTP tt | HCT tv | HCT tt | RCT tv | RCT tt |",
             "|---|---|---|---|---|---|---|"]
    for exp in experiments:
        def cell(ds, mod, thresh):
            v0 = lookup(idx, exp, ds, "" if ds!="rct" else rct_csv, mod, thresh, 0)
            v1 = lookup(idx, exp, ds, "" if ds!="rct" else rct_csv, mod, thresh, 1)
            return f"{fmt(v0)} / {fmt(v1)}"
        lines.append(f"| `{exp}` | "
                     f"{cell('ssvtp','tac_vis',TAC_VIS_THRESH)} | "
                     f"{cell('ssvtp','tac_text',TAC_TEXT_THRESH)} | "
                     f"{cell('hct','tac_vis',TAC_VIS_THRESH)} | "
                     f"{cell('hct','tac_text',TAC_TEXT_THRESH)} | "
                     f"{cell('rct','tac_vis',TAC_VIS_THRESH)} | "
                     f"{cell('rct','tac_text',TAC_TEXT_THRESH)} |")
    return "\n".join(lines)


def render_combined_pool(idx, experiments):
    """combined-pool eval: --datasets ssvtp hct (pool 402)."""
    lines = ["# Combined-pool eval: SSVTP+HCT in one retrieval pool (TVL paper protocol)\n",
             "**Independent variable**: training-data composition (same row labels as main table).\n\n"
             "**Controlled**:\n"
             "- Eval protocol: SSVTP test (46) and HCT test (356) merged into one 402-item candidate pool — *this is the protocol behind TVL paper's headline 81.22% tac-vis acc1*.\n"
             "- All other knobs (encoder, hparams, RCT setup) identical to main table.\n\n"
             "**How to read**:\n"
             "- This eval is *less controlled* than per-dataset (mixes domains in retrieval), but is the only comparison directly aligned with the TVL paper number.\n"
             "- `D_tvl_baseline_eval` 0.87 is anomalously low because the Step-1 ckpt is broken (see §4.1); the working baseline ckpt scored 81.47 on the same protocol.\n"
             "- `E_tvl_plus_rct_union` 78.61 → 88.56 with multipos: the +10pp gap quantifies the gt-distribution fix on this protocol.\n",
             "| experiment | tv (default / multipos) | tt (default / multipos) |",
             "|---|---|---|"]
    for exp in experiments:
        v0_vis = lookup(idx, exp, "ssvtp hct", "", "tac_vis", TAC_VIS_THRESH, 0)
        v1_vis = lookup(idx, exp, "ssvtp hct", "", "tac_vis", TAC_VIS_THRESH, 1)
        v0_txt = lookup(idx, exp, "ssvtp hct", "", "tac_text", TAC_TEXT_THRESH, 0)
        v1_txt = lookup(idx, exp, "ssvtp hct", "", "tac_text", TAC_TEXT_THRESH, 1)
        lines.append(f"| `{exp}` | {fmt(v0_vis)} / {fmt(v1_vis)} | {fmt(v0_txt)} / {fmt(v1_txt)} |")
    return "\n".join(lines)


# Experiment groupings
MAIN_EXPS = [
    "D_repro_eval",                  # working baseline ckpt (replacement for broken Step-1)
    "D_tvl_baseline_eval",           # kept for reference; known-broken ckpt
    "A_ssvtp_only",
    "B_hct_only",
    "C_rct_only_union", "C_rct_only_deep5",
    "AC_ssvtp_plus_rct_union", "AC_ssvtp_plus_rct_deep5",
    "BC_hct_plus_rct_union", "BC_hct_plus_rct_deep5",
    "E_tvl_plus_rct_union", "E_tvl_plus_rct_deep5",
]

K_EXPS = [
    "C_rct_only_K2", "C_rct_only_K2_deep5",
    "AC_ssvtp_plus_rct_K2", "AC_ssvtp_plus_rct_K2_deep5",
    "BC_hct_plus_rct_K2", "BC_hct_plus_rct_K2_deep5",
    "E_tvl_plus_rct_K2", "E_tvl_plus_rct_K2_deep5",
    "C_rct_only_K5", "C_rct_only_K5_deep5",
    "AC_ssvtp_plus_rct_K5", "AC_ssvtp_plus_rct_K5_deep5",
    "BC_hct_plus_rct_K5", "BC_hct_plus_rct_K5_deep5",
    "E_tvl_plus_rct_K5", "E_tvl_plus_rct_K5_deep5",
]

CATEGORY_EXPS = []
for cat in ["Metal", "Plastic_Rubber", "Paper_Cardboard", "Textiles_Leather"]:
    CATEGORY_EXPS += [f"C_rct_only_holdcat_{cat}", f"C_rct_only_holdcat_{cat}_deep5",
                      f"E_tvl_plus_rct_holdcat_{cat}", f"E_tvl_plus_rct_holdcat_{cat}_deep5"]

AXIS_EXPS = [
    "C_rct_only_holdpos_p5", "C_rct_only_holdpos_p5_deep5",
    "AC_ssvtp_plus_rct_holdpos_p5", "AC_ssvtp_plus_rct_holdpos_p5_deep5",
    "BC_hct_plus_rct_holdpos_p5", "BC_hct_plus_rct_holdpos_p5_deep5",
    "E_tvl_plus_rct_holdpos_p5", "E_tvl_plus_rct_holdpos_p5_deep5",
    "C_rct_only_holddigit_d3", "C_rct_only_holddigit_d3_deep5",
    "AC_ssvtp_plus_rct_holddigit_d3", "AC_ssvtp_plus_rct_holddigit_d3_deep5",
    "BC_hct_plus_rct_holddigit_d3", "BC_hct_plus_rct_holddigit_d3_deep5",
    "E_tvl_plus_rct_holddigit_d3", "E_tvl_plus_rct_holddigit_d3_deep5",
]

DIGIT_TRAIN_EXPS = [
    "C_rct_only_d1only", "C_rct_only_d1only_deep5",
    "C_rct_only_d2only", "C_rct_only_d2only_deep5",
    "C_rct_only_d3only", "C_rct_only_d3only_deep5",
    "C_rct_only_union", "C_rct_only_deep5",   # multi-DIGIT reference
]

RANDOM_EXPS = [
    "C_rct_only_random1pct", "C_rct_only_random1pct_deep5",
    "E_tvl_plus_rct_random1pct", "E_tvl_plus_rct_random1pct_deep5",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_csv", required=True)
    ap.add_argument("--out_dir", required=True)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    rows = load_rows(args.in_csv)
    idx = index_by_key(rows)

    # main per-dataset (with both rct test variants)
    md = render_main_per_dataset(idx, MAIN_EXPS)
    with open(os.path.join(args.out_dir, "main_per_dataset.md"), "w") as f:
        f.write(md)
    print(f"  wrote {os.path.join(args.out_dir, 'main_per_dataset.md')}")

    # combined-pool eval
    md = render_combined_pool(idx, MAIN_EXPS)
    with open(os.path.join(args.out_dir, "combined_pool.md"), "w") as f:
        f.write(md)
    print(f"  wrote {os.path.join(args.out_dir, 'combined_pool.md')}")

    # K=2/K=5 ablation — each row uses its own K-specific test csv
    lines = ["# Ablation: hold-out size K (# materials disjoint between train and test)\n",
             "**Independent variable**: K ∈ {2, 5}; compare to **K=20 in main_per_dataset.md** for the same name pattern.\n\n"
             "**Controlled**:\n"
             "- Split strategy: `diverse` (top-categories balanced between train/test); seed=42.\n"
             "- Annotation: union(wang, shuo). Training hyperparams identical to main table.\n"
             "- For each row, eval pool = the *matched* K-disjoint test (e.g. K=2 row → K=2 test csv).\n\n"
             "**How to read**:\n"
             "- Each row’s `RCT` columns evaluate on the K-disjoint pool **for that same K** — so K=2 row's RCT col scores on the 2-material test, not the 20-material test.\n"
             "- Smaller K = more training material (120 vs 102) + tiny test pool → both effects inflate RCT in-domain numbers vs main table.\n"
             "- Cell format and tv/tt definitions identical to main table.\n",
             "| experiment | SSVTP tv | SSVTP tt | HCT tv | HCT tt | RCT tv | RCT tt |",
             "|---|---|---|---|---|---|---|"]
    for exp in K_EXPS:
        # parse K and density
        m = re.search(r"_K(\d+)(?:_(deep5))?$", exp)
        k = m.group(1) if m else "?"
        is_deep5 = m.group(2) == "deep5" if m else False
        rct_csv = f"test_matholdout_K{k}_union_deep5.csv" if is_deep5 else f"test_matholdout_K{k}_union.csv"
        def cell(ds, mod, thresh, _exp=exp, _rct=rct_csv):
            v0 = lookup(idx, _exp, ds, "" if ds!="rct" else _rct, mod, thresh, 0)
            v1 = lookup(idx, _exp, ds, "" if ds!="rct" else _rct, mod, thresh, 1)
            return f"{fmt(v0)} / {fmt(v1)}"
        lines.append(f"| `{exp}` | "
                     f"{cell('ssvtp','tac_vis',TAC_VIS_THRESH)} | "
                     f"{cell('ssvtp','tac_text',TAC_TEXT_THRESH)} | "
                     f"{cell('hct','tac_vis',TAC_VIS_THRESH)} | "
                     f"{cell('hct','tac_text',TAC_TEXT_THRESH)} | "
                     f"{cell('rct','tac_vis',TAC_VIS_THRESH)} | "
                     f"{cell('rct','tac_text',TAC_TEXT_THRESH)} |")
    with open(os.path.join(args.out_dir, "ablation_K.md"), "w") as f:
        f.write("\n".join(lines))
    print(f"  wrote {os.path.join(args.out_dir, 'ablation_K.md')}")

    # category holdout ablation — uses category-specific test csvs
    lines = ["# Ablation: category-disjoint hold-out (semantic generalization)\n",
             "**Independent variable**: *which top-category is held out* of training.\n"
             "- Categories: `Metal`, `Plastic_Rubber`, `Paper_Cardboard`, `Textiles_Leather` (the four largest top-cats in our 9-cat taxonomy).\n"
             "- For each held-out category, all of its materials (~10-20 mats) are removed from train; the remaining ~80-100 mats train the model; the held-out cat is the entire test pool.\n\n"
             "**Controlled**:\n"
             "- Training source: `C_*` (RCT only) and `E_*` (SSVTP+HCT+RCT). Same hparams as main table.\n"
             "- Annotation: union. Density variants (`_deep5` suffix) hold the K20 deep5 logic.\n"
             "- Split is *semantic-category-disjoint* — strictly harder than material-disjoint (the model has never seen any material of this family).\n\n"
             "**How to read**:\n"
             "- Compare to material-holdout K=20 numbers (main table): if category-holdout is much worse, generalization is family-specific, not transfer to truly novel materials.\n"
             "- Across rows of the same training source, lower RCT col = harder-to-generalize category. e.g. `Textiles_Leather` tt drops to ~12 for `E_*` vs ~28-30 for `Metal`/`Paper_Cardboard`.\n",
             "| experiment | SSVTP tv | SSVTP tt | HCT tv | HCT tt | RCT(holdout-cat) tv | tt |",
             "|---|---|---|---|---|---|---|"]
    for exp in CATEGORY_EXPS:
        # parse category name from exp
        m = re.search(r"holdcat_([A-Za-z_]+?)(?:_deep5)?$", exp)
        cat = m.group(1) if m else "?"
        is_deep5 = exp.endswith("_deep5")
        rct_csv = f"test_holdcat_{cat}_deep5.csv" if is_deep5 else f"test_holdcat_{cat}.csv"
        def cell(ds, mod, thresh):
            v0 = lookup(idx, exp, ds, "" if ds!="rct" else rct_csv, mod, thresh, 0)
            v1 = lookup(idx, exp, ds, "" if ds!="rct" else rct_csv, mod, thresh, 1)
            return f"{fmt(v0)} / {fmt(v1)}"
        lines.append(f"| `{exp}` | "
                     f"{cell('ssvtp','tac_vis',TAC_VIS_THRESH)} | "
                     f"{cell('ssvtp','tac_text',TAC_TEXT_THRESH)} | "
                     f"{cell('hct','tac_vis',TAC_VIS_THRESH)} | "
                     f"{cell('hct','tac_text',TAC_TEXT_THRESH)} | "
                     f"{cell('rct','tac_vis',TAC_VIS_THRESH)} | "
                     f"{cell('rct','tac_text',TAC_TEXT_THRESH)} |")
    with open(os.path.join(args.out_dir, "ablation_category.md"), "w") as f:
        f.write("\n".join(lines))
    print(f"  wrote {os.path.join(args.out_dir, 'ablation_category.md')}")

    # axis holdouts (position + DIGIT) — uses their own rct csv
    lines = ["# Ablation: axis-disjoint hold-out (position / sensor generalization)\n",
             "**Independent variable**: *which non-material axis is held out*.\n"
             "- `holdpos_p5`: position p5 of every material is removed from train and used as test (positions p1-p4 train, p5 test). All 122 materials are seen at train.\n"
             "- `holddigit_d3`: DIGIT sensor #3 of every material is removed from train (d1+d2 train, d3 test). All 122 materials are seen at train.\n\n"
             "**Controlled**:\n"
             "- Materials: same set in train and test — *no material-level generalization required*. This isolates pose/sensor-instance robustness.\n"
             "- Training source: `C` / `AC` / `BC` / `E`; annotation = union; hparams same as main table.\n\n"
             "**How to read**:\n"
             "- Compare RCT col to material-holdout RCT col in main table: axis-holdout RCT scores are **much higher** (e.g. holdpos_p5 → 74-83% multipos vs 3-22% in main table) because the model has seen the material — it only needs to generalize to a new sensor pose/instance.\n"
             "- Quantifies how much of the main-table difficulty is material-level vs nuisance-axis.\n",
             "| experiment | SSVTP tv | SSVTP tt | HCT tv | HCT tt | RCT(holdout) tv | tt |",
             "|---|---|---|---|---|---|---|"]
    for exp in AXIS_EXPS:
        if "holdpos_p5" in exp:
            rct_csv = "test_holdpos_p5_union_deep5.csv" if exp.endswith("_deep5") else "test_holdpos_p5_union.csv"
        elif "holddigit_d3" in exp:
            rct_csv = "test_holddigit_d3_union_deep5.csv" if exp.endswith("_deep5") else "test_holddigit_d3_union.csv"
        else:
            rct_csv = ""
        def cell(ds, mod, thresh):
            v0 = lookup(idx, exp, ds, "" if ds!="rct" else rct_csv, mod, thresh, 0)
            v1 = lookup(idx, exp, ds, "" if ds!="rct" else rct_csv, mod, thresh, 1)
            return f"{fmt(v0)} / {fmt(v1)}"
        lines.append(f"| `{exp}` | "
                     f"{cell('ssvtp','tac_vis',TAC_VIS_THRESH)} | "
                     f"{cell('ssvtp','tac_text',TAC_TEXT_THRESH)} | "
                     f"{cell('hct','tac_vis',TAC_VIS_THRESH)} | "
                     f"{cell('hct','tac_text',TAC_TEXT_THRESH)} | "
                     f"{cell('rct','tac_vis',TAC_VIS_THRESH)} | "
                     f"{cell('rct','tac_text',TAC_TEXT_THRESH)} |")
    with open(os.path.join(args.out_dir, "ablation_axis.md"), "w") as f:
        f.write("\n".join(lines))
    print(f"  wrote {os.path.join(args.out_dir, 'ablation_axis.md')}")

    # single-DIGIT train: uses K=20 union test (or its deep5 variant)
    lines = ["# Ablation: single-DIGIT vs multi-DIGIT training (sensor diversity)\n",
             "**Independent variable**: *how many DIGIT sensor instances appear at train*.\n"
             "- `d1only`, `d2only`, `d3only`: train uses only one of the three sensors (~1/3 of RCT train data).\n"
             "- `C_rct_only_union` / `_deep5`: train uses **all three** sensors (multi-DIGIT reference at bottom of table).\n\n"
             "**Controlled**:\n"
             "- Training source: RCT only (no SSVTP/HCT). Material set: same K=20 material-disjoint split.\n"
             "- Eval pool: K=20 union test (orig or deep5 matched to train density) — **all three** sensors in test for every row.\n"
             "- Annotation: union; hparams same as main table.\n\n"
             "**How to read**:\n"
             "- `dXonly` rows are trained on 1/3 the data → expect *both* less material exposure and zero exposure to the other two sensors.\n"
             "- Compare `dXonly` to `C_rct_only_union` on RCT tt: if multi-DIGIT > single-DIGIT, sensor diversity helps; if comparable, the gain is mostly from data volume not sensor diversity.\n"
             "- Use this with axis-holdout (above) to separate *sensor-instance generalization* from *data-volume effect*.\n",
             "| experiment | SSVTP tv | SSVTP tt | HCT tv | HCT tt | RCT(K20 same density) tv | tt |",
             "|---|---|---|---|---|---|---|"]
    for exp in DIGIT_TRAIN_EXPS:
        is_deep5 = exp.endswith("_deep5") or "deep5" in exp
        rct_csv = "test_matholdout_K20_union_deep5.csv" if is_deep5 else "test_matholdout_K20_union.csv"
        def cell(ds, mod, thresh):
            v0 = lookup(idx, exp, ds, "" if ds!="rct" else rct_csv, mod, thresh, 0)
            v1 = lookup(idx, exp, ds, "" if ds!="rct" else rct_csv, mod, thresh, 1)
            return f"{fmt(v0)} / {fmt(v1)}"
        lines.append(f"| `{exp}` | "
                     f"{cell('ssvtp','tac_vis',TAC_VIS_THRESH)} | "
                     f"{cell('ssvtp','tac_text',TAC_TEXT_THRESH)} | "
                     f"{cell('hct','tac_vis',TAC_VIS_THRESH)} | "
                     f"{cell('hct','tac_text',TAC_TEXT_THRESH)} | "
                     f"{cell('rct','tac_vis',TAC_VIS_THRESH)} | "
                     f"{cell('rct','tac_text',TAC_TEXT_THRESH)} |")
    with open(os.path.join(args.out_dir, "ablation_digit_train.md"), "w") as f:
        f.write("\n".join(lines))
    print(f"  wrote {os.path.join(args.out_dir, 'ablation_digit_train.md')}")

    # random-1pct (leakage demo)
    lines = ["# Random-1% test (trajectory-leakage controlled comparison)\n",
             "**Independent variable**: *split protocol only* — random 1% per-row vs K=20 material-disjoint.\n"
             "- `random1pct`: random 1% of all RCT rows held out as test; the same material/sensor/position can appear in both train and test (TVL/HCT-style leakage allowed).\n"
             "- Compare to **the same `C_*` / `E_*` rows in main_per_dataset.md** (RCT col), which use material-disjoint K=20 split on the same training pool.\n\n"
             "**Controlled (every other knob)**:\n"
             "- Same code, same vision data (paper/dataset RCT v2 high-res), same annotation (union), same encoder, same hparams.\n"
             "- **Only difference**: random-row split (leaky) vs material-disjoint split (clean generalization).\n\n"
             "**How to read**:\n"
             "- This is the *cleanest controlled measurement of trajectory-leakage inflation*. e.g. `C_rct_only_random1pct_deep5` RCT tv = 68.68 (default) / **99.45 (multipos)** vs material-holdout K=20 deep5 RCT tv = 0.16 / 24.04 — same model, same data, only the test-split protocol differs.\n"
             "- The ~5-100× gap (after normalizing by random-baseline pool size) is the upper bound on how much TVL paper's published numbers are inflated by their non-disjoint split.\n"
             "- Pool sizes differ across rows (each random-1% experiment has its own ~290-row pool), so normalize by 1/N before comparing absolute %s.\n",
             "| experiment | SSVTP tv | SSVTP tt | HCT tv | HCT tt | RCT(random-1%) tv | tt |",
             "|---|---|---|---|---|---|---|"]
    for exp in RANDOM_EXPS:
        rct_csv = "test_random1pct_union_deep5.csv" if exp.endswith("_deep5") else "test_random1pct_union.csv"
        def cell(ds, mod, thresh):
            v0 = lookup(idx, exp, ds, "" if ds!="rct" else rct_csv, mod, thresh, 0)
            v1 = lookup(idx, exp, ds, "" if ds!="rct" else rct_csv, mod, thresh, 1)
            return f"{fmt(v0)} / {fmt(v1)}"
        lines.append(f"| `{exp}` | "
                     f"{cell('ssvtp','tac_vis',TAC_VIS_THRESH)} | "
                     f"{cell('ssvtp','tac_text',TAC_TEXT_THRESH)} | "
                     f"{cell('hct','tac_vis',TAC_VIS_THRESH)} | "
                     f"{cell('hct','tac_text',TAC_TEXT_THRESH)} | "
                     f"{cell('rct','tac_vis',TAC_VIS_THRESH)} | "
                     f"{cell('rct','tac_text',TAC_TEXT_THRESH)} |")
    with open(os.path.join(args.out_dir, "ablation_random1pct.md"), "w") as f:
        f.write("\n".join(lines))
    print(f"  wrote {os.path.join(args.out_dir, 'ablation_random1pct.md')}")


if __name__ == "__main__":
    main()
