"""Produce the two paper tables for the trajectory-leakage experiment.

Table 1 (SPLIT comparison, all full-frame training):
  B random-frame (leaked) | A1 trajdisjoint (mat seen) | C K=20 matholdout (mat unseen)

Table 2 (TRAINING-DENSITY comparison, all on the same trajdisjoint test):
  A1 full | A2 deep5 | A3 uniform5

For each cell we report:
  - top-1 acc (observed, from results.csv)
  - random baseline = Σ_m k_m (k_m - 1) / [N (N - 1)]
  - lift = observed - random
  - R = observed / random  (× random baseline)

Random baseline computed from the test-pool material composition: under union
annotation, same-material frames share captions → caption-similarity positive
mask reduces to same-material indicator at threshold 0.6356.

Usage:
    cd paper/code/tvl/tvl_enc
    python -m tools.analyze_trajleakage \\
        --rct_dir /data/.../rct \\
        --results_csv /data/.../paper/outputs/results.csv \\
        --out_md /data/.../paper/outputs/tables/trajleakage_analysis.md
"""
import argparse
import csv
import os
import re
from collections import defaultdict, Counter


_MAT = re.compile(r"material_(\d+)")


def pool_composition(test_csv_path):
    """Return (N, k_per_material) for a test CSV."""
    rows = list(csv.DictReader(open(test_csv_path)))
    mats = []
    for r in rows:
        m = _MAT.search(r["tactile"])
        if m:
            mats.append(m.group(1))
    counts = Counter(mats)
    return len(mats), counts


def random_baseline_acc1(N, k_per_mat):
    """E[random top-1 acc] = Σ_m k_m (k_m - 1) / [N (N - 1)]  in fraction units."""
    if N <= 1:
        return 0.0
    s = sum(k * (k - 1) for k in k_per_mat.values())
    return s / (N * (N - 1))


def load_results(path):
    """Index latest acc1 per (experiment, eval_dataset, rct_test_csv, modality, threshold)."""
    idx, job = {}, {}
    for r in csv.DictReader(open(path)):
        if not r["acc1"]:
            continue
        k = (r["experiment"], r["eval_dataset"], r["rct_test_csv"],
             r["modality_pair"], r["similarity_threshold"])
        if k not in idx or int(r["jobid"]) > int(job[k]):
            idx[k] = float(r["acc1"])
            job[k] = r["jobid"]
    return idx


TT = "tac_text"
TT_THR = "0.6356450319"


def get(idx, exp, csv_, eval_ds="rct", mod=TT, thr=TT_THR):
    """Return acc1 in % (visualize_affinity emits 0-100)."""
    return idx.get((exp, eval_ds, csv_, mod, thr))


def fmt_row(label, mat_label, traj_label, top1_pct, baseline_pct, pool):
    if top1_pct is None:
        return f"| {label} | {mat_label} | {traj_label} | -- | -- | -- | -- |"
    lift = top1_pct - baseline_pct
    R = top1_pct / baseline_pct if baseline_pct > 0 else float("inf")
    return (f"| {label} | {mat_label} | {traj_label} | {top1_pct:5.2f}% "
            f"| {baseline_pct:5.3f}% | {lift:+5.2f}pp | {R:6.1f}× | N={pool} |")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rct_dir", required=True)
    ap.add_argument("--results_csv", required=True)
    ap.add_argument("--out_md", required=True)
    args = ap.parse_args()

    idx = load_results(args.results_csv)

    # Test pools we care about
    pools = {
        "randomframe":  os.path.join(args.rct_dir, "test_randomframe_union.csv"),
        "trajdisjoint": os.path.join(args.rct_dir, "test_trajdisjoint_union.csv"),
        "matholdout_K20": os.path.join(args.rct_dir, "test_matholdout_K20_union.csv"),
    }

    pool_info = {}
    for name, path in pools.items():
        N, k_per_mat = pool_composition(path)
        bl = random_baseline_acc1(N, k_per_mat) * 100  # to %
        pool_info[name] = (N, bl, k_per_mat)
        print(f"pool {name}: N={N}  random_baseline_tt @0.6356 = {bl:.4f}%  (sum k(k-1) = {sum(k*(k-1) for k in k_per_mat.values())})")

    lines = []
    lines.append("# Trajectory-leakage controlled experiment\n")
    lines.append("Encoder: ViT-Base, RCT-only training, 200 ep, batch 256, blr 1.5e-4. "
                 "Metric: tactile→text acc1 @ caption-similarity threshold 0.6356.\n")
    lines.append("Random baseline = Σ_m k_m(k_m−1) / [N(N−1)] where k_m = # frames "
                 "of material m in the test pool (same-material captions identical → positive mask = same-material indicator).\n")

    # ============================== TABLE 1 ==============================
    lines.append("## Table 1 — Split comparison (all trained with full frame density)\n")
    lines.append("Each encoder evaluated on **its own** held-out test set.\n")
    lines.append("| split | material | trajectory | top-1 | random | lift | R | pool |")
    lines.append("|---|---|---|---|---|---|---|---|")

    # B: random-frame model on its own random-frame test
    N_b, bl_b, _ = pool_info["randomframe"]
    top_b = get(idx, "C_rct_only_randomframe", "test_randomframe_union.csv")
    lines.append(fmt_row("B random-frame (leaked)", "seen", "**seen (leaked)**", top_b, bl_b, N_b))

    # A1: trajdisjoint model on its own trajdisjoint test
    N_a, bl_a, _ = pool_info["trajdisjoint"]
    top_a1 = get(idx, "C_rct_only_trajdisjoint", "test_trajdisjoint_union.csv")
    lines.append(fmt_row("A1 trajdisjoint", "seen", "unseen", top_a1, bl_a, N_a))

    # C: K=20 matholdout
    N_c, bl_c, _ = pool_info["matholdout_K20"]
    top_c = get(idx, "C_rct_only_union", "test_matholdout_K20_union.csv")
    lines.append(fmt_row("C K=20 matholdout", "**unseen**", "unseen", top_c, bl_c, N_c))

    if top_b and top_a1 and top_c:
        lines.append("")
        lines.append(f"**Trajectory-leakage contribution**  (B − A1, fixing material seen): "
                     f"`top1: {top_b:.2f}% → {top_a1:.2f}%` "
                     f"(Δ = {top_b - top_a1:+.2f}pp; "
                     f"R: {top_b/bl_b:.0f}× → {top_a1/bl_a:.0f}×)")
        lines.append(f"**New-material contribution**  (A1 − C, fixing trajectory unseen): "
                     f"`top1: {top_a1:.2f}% → {top_c:.2f}%` "
                     f"(Δ = {top_a1 - top_c:+.2f}pp; "
                     f"R: {top_a1/bl_a:.0f}× → {top_c/bl_c:.0f}×)")
        total = top_b - top_c
        lines.append(f"**Total drop B → C**: `{top_b:.2f}% → {top_c:.2f}%` = {total:.2f}pp, of which "
                     f"trajectory-leakage = {top_b - top_a1:.2f}pp "
                     f"({(top_b - top_a1)/total*100:.0f}%) and "
                     f"new-material = {top_a1 - top_c:.2f}pp "
                     f"({(top_a1 - top_c)/total*100:.0f}%).")

    # ============================== TABLE 2 ==============================
    lines.append("\n## Table 2 — Training frame density (all on the same trajdisjoint test, full frames)\n")
    lines.append("Pool: trajdisjoint test (6352 frames, 397 trajs from 121 materials, FULL density).\n")
    lines.append("| training density | train frames | top-1 | random | lift | R |")
    lines.append("|---|---|---|---|---|---|")

    a_results = [
        ("A1 full (16/traj)",       22576, "C_rct_only_trajdisjoint"),
        ("A2 deep5 (5/traj)",        7055, "C_rct_only_trajdisjoint_deep5"),
        ("A3 uniform5 (5/traj)",     7055, "C_rct_only_trajdisjoint_uniform5"),
    ]
    for label, n_train, exp in a_results:
        top = get(idx, exp, "test_trajdisjoint_union.csv")
        if top is None:
            lines.append(f"| {label} | {n_train} | -- | {bl_a:.3f}% | -- | -- |")
            continue
        lift = top - bl_a
        R = top / bl_a if bl_a > 0 else float("inf")
        lines.append(f"| {label} | {n_train} | {top:5.2f}% | {bl_a:.3f}% | {lift:+5.2f}pp | {R:5.1f}× |")

    # ============================== APPENDIX: cross-domain ==============================
    lines.append("\n## Table 3 (auxiliary) — cross-domain eval on SSVTP / HCT (sanity)\n")
    lines.append("These encoders were trained on RCT only, so SSVTP/HCT are cross-domain. "
                 "We report tt @ 0.6356 to confirm cross-domain numbers stay comparable across splits.\n")
    lines.append("| model | SSVTP tt | HCT tt |")
    lines.append("|---|---|---|")
    for label, exp in [
        ("B random-frame", "C_rct_only_randomframe"),
        ("A1 trajdisjoint full", "C_rct_only_trajdisjoint"),
        ("A2 trajdisjoint deep5", "C_rct_only_trajdisjoint_deep5"),
        ("A3 trajdisjoint uniform5", "C_rct_only_trajdisjoint_uniform5"),
        ("C K=20 matholdout", "C_rct_only_union"),
    ]:
        s = get(idx, exp, "", eval_ds="ssvtp")
        h = get(idx, exp, "", eval_ds="hct")
        s_s = f"{s:5.2f}%" if s is not None else "  --  "
        h_s = f"{h:5.2f}%" if h is not None else "  --  "
        lines.append(f"| {label} | {s_s} | {h_s} |")

    out = "\n".join(lines) + "\n"
    with open(args.out_md, "w") as f:
        f.write(out)
    print(f"\nwrote {args.out_md}")


if __name__ == "__main__":
    main()
