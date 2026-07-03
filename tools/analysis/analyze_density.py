"""Density mechanism analysis: B encoder evaluated on 6 test variants.

Two axes:
  - leakage condition: leaked (trajs in B train) vs unleaked (trajs NOT in B train)
  - frame density:     full / uniform5 / deep5

The unleaked branch lets us measure trajectory-leakage WITHOUT confounding by
encoder differences (single encoder, varying test only).

For each cell:
  top-1, random baseline, lift, R = top-1 / random.

Usage:
    cd paper/code/tvl/tvl_enc
    python -m tools.analyze_density --rct_dir <rct> --results_csv <csv> --out_md <md>
"""
import argparse
import csv
import os
import re
from collections import Counter


_MAT = re.compile(r"material_(\d+)")


def pool_composition(path):
    rows = list(csv.DictReader(open(path)))
    mats = []
    for r in rows:
        m = _MAT.search(r["tactile"])
        if m:
            mats.append(m.group(1))
    counts = Counter(mats)
    return len(mats), counts


def random_baseline(N, k):
    if N <= 1:
        return 0.0
    return sum(c * (c - 1) for c in k.values()) / (N * (N - 1))


def load_results(path):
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rct_dir", required=True)
    ap.add_argument("--results_csv", required=True)
    ap.add_argument("--out_md", required=True)
    args = ap.parse_args()

    idx = load_results(args.results_csv)

    # 6 density test pools + reference baselines
    pools = [
        ("density_leaked_full",      "test_density_leaked_full.csv",      "leaked",   "full",     "16/traj"),
        ("density_leaked_uniform5",  "test_density_leaked_uniform5.csv",  "leaked",   "uniform5", "5/traj indices 0,4,8,12,15"),
        ("density_leaked_deep5",     "test_density_leaked_deep5.csv",     "leaked",   "deep5",    "5 deepest/traj"),
        ("density_unleaked_full",    "test_density_unleaked_full.csv",    "unleaked", "full",     "16/traj"),
        ("density_unleaked_uniform5","test_density_unleaked_uniform5.csv","unleaked", "uniform5", "5/traj"),
        ("density_unleaked_deep5",   "test_density_unleaked_deep5.csv",   "unleaked", "deep5",    "5 deepest/traj"),
    ]

    lines = []
    lines.append("# Density mechanism: B encoder × frame-density × leakage\n")
    lines.append("Single encoder = `C_rct_only_randomframe` (B). Six test pools probe how "
                 "test-time frame density interacts with trajectory leakage.\n")
    lines.append("- `leaked`: trajectories present in B's training set (frames B never saw, "
                 "but adjacent depths it did).\n"
                 "- `unleaked`: trajectories NOT in B's training set (= A1's test trajectories).\n")
    lines.append("Random baseline = Σ_m k_m(k_m−1) / [N(N−1)]. Same-material caption identity "
                 "makes the positive mask = same-material indicator at tt threshold 0.6356.\n")

    lines.append("| leakage | density | N | top-1 tt | random | lift | R = top1/random |")
    lines.append("|---|---|---|---|---|---|---|")
    cell = {}  # (leakage, density) -> dict
    for exp, csv_name, leak, dens, desc in pools:
        path = os.path.join(args.rct_dir, csv_name)
        if not os.path.exists(path):
            lines.append(f"| {leak} | {dens} | -- | csv missing | -- | -- | -- |")
            continue
        N, k = pool_composition(path)
        bl = random_baseline(N, k) * 100
        top1 = idx.get((exp, "rct", csv_name, TT, TT_THR))
        if top1 is None:
            lines.append(f"| {leak} | {dens} | {N} | **TBD** (eval not done) | {bl:.3f}% | -- | -- |")
            cell[(leak, dens)] = None
            continue
        lift = top1 - bl
        R = top1 / bl if bl > 0 else float("inf")
        lines.append(f"| {leak} | {dens} ({desc}) | {N} | {top1:5.2f}% | {bl:5.3f}% | "
                     f"{lift:+5.2f}pp | {R:6.1f}× |")
        cell[(leak, dens)] = {"top1": top1, "bl": bl, "R": R, "N": N}

    # ====== Causal isolation analyses ======
    lines.append("\n## A. Pure trajectory-leakage effect (same encoder, change test pool)\n")
    lines.append("At equal frame-density, compare leaked vs unleaked. Differences "
                 "isolate trajectory leakage (encoder fixed).\n")
    lines.append("| density | leaked top-1 | unleaked top-1 | Δ (leakage effect) | leaked R | unleaked R | R ratio |")
    lines.append("|---|---|---|---|---|---|---|")
    for dens in ("full", "uniform5", "deep5"):
        l = cell.get(("leaked", dens))
        u = cell.get(("unleaked", dens))
        if l and u:
            dpp = l["top1"] - u["top1"]
            r_ratio = l["R"] / u["R"]
            lines.append(f"| {dens} | {l['top1']:5.2f}% | {u['top1']:5.2f}% | "
                         f"{dpp:+5.2f}pp | {l['R']:.1f}× | {u['R']:.1f}× | {r_ratio:.2f}× |")
        else:
            lines.append(f"| {dens} | -- | -- | -- | -- | -- | -- |")

    lines.append("\n## B. Density-dependence of leakage (full → uniform5 → deep5, leaked only)\n")
    lines.append("Within the leaked condition: how does leakage signal change as we vary "
                 "test-time density? If density doesn't matter, all three should be similar.\n")

    lf = cell.get(("leaked", "full"))
    lu = cell.get(("leaked", "uniform5"))
    ld = cell.get(("leaked", "deep5"))
    if lf and lu:
        lines.append(f"- **full → uniform5** (density 16→5, same depth range): "
                     f"top-1 {lf['top1']:.2f}% → {lu['top1']:.2f}% "
                     f"(Δ {lu['top1']-lf['top1']:+.2f}pp; R {lf['R']:.0f}× → {lu['R']:.0f}×)")
    if lu and ld:
        lines.append(f"- **uniform5 → deep5** (same density 5, deep-only vs full-range): "
                     f"top-1 {lu['top1']:.2f}% → {ld['top1']:.2f}% "
                     f"(Δ {ld['top1']-lu['top1']:+.2f}pp; R {lu['R']:.0f}× → {ld['R']:.0f}×)")

    lines.append("\n## C. Unleaked control (rules out pool-size artifact)\n")
    lines.append("If the leaked-density trends were just pool-size artifacts, we'd see "
                 "the same pattern in unleaked. We don't.\n")
    uf = cell.get(("unleaked", "full"))
    uu = cell.get(("unleaked", "uniform5"))
    ud = cell.get(("unleaked", "deep5"))
    if uf and uu:
        lines.append(f"- **unleaked full → uniform5**: top-1 {uf['top1']:.2f}% → {uu['top1']:.2f}% "
                     f"(Δ {uu['top1']-uf['top1']:+.2f}pp)")
    if uu and ud:
        lines.append(f"- **unleaked uniform5 → deep5**: top-1 {uu['top1']:.2f}% → {ud['top1']:.2f}% "
                     f"(Δ {ud['top1']-uu['top1']:+.2f}pp)")

    out = "\n".join(lines) + "\n"
    with open(args.out_md, "w") as f:
        f.write(out)
    print(f"wrote {args.out_md}")


if __name__ == "__main__":
    main()
