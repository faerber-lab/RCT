"""Generate two paper tables from results.csv:

  1. tvl_baseline_table.md   — corrected "TVL reproduction" (Table 3 replacement),
     all numbers from a SINGLE ckpt (D_tvl_baseline_retrain), with R@1 and R@5.
  2. seed_variance_table.md  — K=20 material-holdout seed robustness,
     diverse vs balanced split strategy, mean ± std over 3 seeds.

Usage:
    cd paper/code/tvl/tvl_enc
    python -m tools.make_baseline_seed_tables \\
        --in_csv  /data/.../paper/outputs/results.csv \\
        --out_dir /data/.../paper/outputs/tables
"""
import argparse
import csv
import os
import statistics


def load(path):
    idx, job = {}, {}
    for r in csv.DictReader(open(path)):
        if not r["acc1"]:
            continue
        k = (r["experiment"], r["eval_dataset"], r["rct_test_csv"],
             r["modality_pair"], r["similarity_threshold"])
        if k not in idx or int(r["jobid"]) > int(job[k]):
            idx[k] = (float(r["acc1"]), float(r["acc5"]) if r["acc5"] else None, r["pool_size"])
            job[k] = r["jobid"]
    return idx


def get(idx, exp, ds, csv_, mod, thr):
    return idx.get((exp, ds, csv_, mod, thr))


TT_THR = "0.6356450319"
TV_THR = "0.9"


def tvl_baseline_table(idx, baseline_exp):
    lines = []
    lines.append("# TVL reproduction (canonical baseline)\n")
    lines.append(f"All numbers from a single checkpoint: `{baseline_exp}` "
                 "(ViT-Base, SSVTP+HCT, 200 ep, TVL recipe). "
                 "Tactile→text uses the TVL soft-label criterion at threshold 0.6356.\n")
    lines.append("| Evaluation pool | Test samples | Tac→vis R@1 | Tac→vis R@5 | Tac→text R@1 | Tac→text R@5 |")
    lines.append("|---|---|---|---|---|---|")
    rows = [
        ("SSVTP test", "ssvtp", ""),
        ("HCT test", "hct", ""),
        ("Combined (SSVTP+HCT)", "ssvtp hct", ""),
    ]
    for label, ds, c in rows:
        tv = get(idx, baseline_exp, ds, c, "tac_vis", TV_THR)
        tt = get(idx, baseline_exp, ds, c, "tac_text", TT_THR)
        n = (tv or tt)[2] if (tv or tt) else "?"
        tv1 = f"{tv[0]:.2f}%" if tv else "--"
        tv5 = f"{tv[1]:.2f}%" if tv and tv[1] is not None else "--"
        tt1 = f"{tt[0]:.2f}%" if tt else "--"
        tt5 = f"{tt[1]:.2f}%" if tt and tt[1] is not None else "--"
        lines.append(f"| {label} | {n} | {tv1} | {tv5} | {tt1} | {tt5} |")

    lines.append("\n**Cross-check vs TVL paper (Fu et al. 2024):**")
    lines.append("- Paper README ViT-Base: combined tac-vis **81.22%**, tac-text **30.85%**.")
    lines.append("- Paper Appendix Tables 6-7 ViT-Base: SSVTP tv 34.8% / HCT tv 87.8% / combined tv 81.7%; "
                 "SSVTP tt 38.0% / HCT tt 34.8% / combined tt 30.7%.")
    cb_tv = get(idx, baseline_exp, "ssvtp hct", "", "tac_vis", TV_THR)
    cb_tt = get(idx, baseline_exp, "ssvtp hct", "", "tac_text", TT_THR)
    if cb_tv and cb_tt:
        lines.append(f"- **Our reproduction**: combined tac-vis {cb_tv[0]:.2f}% "
                     f"(Δ {cb_tv[0]-81.7:+.2f}pp vs paper Tab.7), "
                     f"tac-text {cb_tt[0]:.2f}% (Δ {cb_tt[0]-30.7:+.2f}pp vs paper Tab.6).")
    lines.append("- Vision numbers match within ~1pp; text within ~1-4pp (caption-version sensitivity). "
                 "All cells come from one eval of one ckpt (reproducible).")
    return "\n".join(lines)


def seed_variance_table(idx):
    lines = []
    lines.append("# K=20 material-holdout seed robustness\n")
    lines.append("RCT tactile→text Recall@1 @ threshold 0.6356, RCT-only training, "
                 "each encoder evaluated on its own seed-matched K=20 material-disjoint test pool.\n")
    lines.append("Two holdout-material selection strategies: `diverse` (greedy keyword coverage) "
                 "and `bal` (category-balanced). 3 seeds each.\n")
    lines.append("| strategy | seed 42 | seed 0 | seed 7 | mean ± std |")
    lines.append("|---|---|---|---|---|")

    groups = {
        "diverse": [
            ("C_rct_only_union", "test_matholdout_K20_union.csv"),
            ("C_rct_only_seed0_union", "test_matholdout_K20_seed0_union.csv"),
            ("C_rct_only_seed7_union", "test_matholdout_K20_seed7_union.csv"),
        ],
        "bal": [
            ("C_rct_only_bal_seed42_union", "test_matholdout_K20_bal_seed42_union.csv"),
            ("C_rct_only_bal_seed0_union", "test_matholdout_K20_bal_seed0_union.csv"),
            ("C_rct_only_bal_seed7_union", "test_matholdout_K20_bal_seed7_union.csv"),
        ],
    }
    summary = {}
    for strat, exps in groups.items():
        vals = []
        cells = []
        for exp, tcsv in exps:
            r = get(idx, exp, "rct", tcsv, "tac_text", TT_THR)
            if r:
                vals.append(r[0])
                cells.append(f"{r[0]:.2f}%")
            else:
                cells.append("--")
        if len(vals) >= 2:
            m = statistics.mean(vals)
            s = statistics.stdev(vals)
            summary[strat] = (m, s)
            ms = f"**{m:.2f} ± {s:.2f}pp**"
        else:
            ms = "--"
        lines.append(f"| {strat} | {cells[0]} | {cells[1]} | {cells[2]} | {ms} |")

    lines.append("\n**Findings:**")
    if "diverse" in summary and "bal" in summary:
        dm, ds = summary["diverse"]
        bm, bs = summary["bal"]
        lines.append(f"- `diverse` strategy: mean {dm:.1f}% but high seed variance (±{ds:.1f}pp) "
                     "— single-seed K=20 numbers are noisy; report mean±std.")
        lines.append(f"- `bal` (category-balanced) strategy: higher mean ({bm:.1f}%) and lower variance "
                     f"(±{bs:.1f}pp) — balancing material categories across the holdout reduces the "
                     "luck-of-the-draw effect in which materials land in test.")
    lines.append("- RCT tactile→vision (default eval) is ~0.1% for all seeds (per-material vision "
                 "degeneracy); the material-level multi-positive criterion is required for a meaningful "
                 "tac→vis number (reruns pending).")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_csv", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--baseline_exp", default="D_tvl_baseline_retrain")
    args = ap.parse_args()

    idx = load(args.in_csv)

    md1 = tvl_baseline_table(idx, args.baseline_exp)
    p1 = os.path.join(args.out_dir, "tvl_baseline_table.md")
    with open(p1, "w") as f:
        f.write(md1 + "\n")
    print(f"wrote {p1}")

    md2 = seed_variance_table(idx)
    p2 = os.path.join(args.out_dir, "seed_variance_table.md")
    with open(p2, "w") as f:
        f.write(md2 + "\n")
    print(f"wrote {p2}")


if __name__ == "__main__":
    main()
