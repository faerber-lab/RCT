"""Generate 6 test CSVs for the trajectory-leakage MECHANISM experiment.

The previous experiment (make_trajectory_split.py) showed: random-frame split
gives much higher RCT retrieval scores than trajectory-disjoint split.

Hypothesis: the high scores come from ADJACENT-FRAME NEAR-DUPLICATION (depth
spacing ~0.1mm) — test frames are nearly identical to neighboring train frames
from the same trajectory.

This tool produces test CSVs that probe the SAME B-encoder with 3 frame-density
variants × 2 trajectory-leakage conditions:

  LEAKED test pool (trajectories are in B's TRAIN set):
    test_density_leaked_full.csv      ~22500 frames (all 16/traj)
    test_density_leaked_uniform5.csv  ~7000  frames (indices 0,4,8,12,15)
    test_density_leaked_deep5.csv     ~7000  frames (5 smallest depths per traj)

  UNLEAKED test pool (control: trajectories NOT in B's train; same as A test):
    test_density_unleaked_full.csv      6352  frames (= test_trajdisjoint_union)
    test_density_unleaked_uniform5.csv  ~1985 frames
    test_density_unleaked_deep5.csv     ~1985 frames

Comparisons enabled:
  (a) leaked_full vs leaked_uniform5  : same depth range, density 16→5.
      If score drops -> near-duplicate adjacency was driving the leakage signal.
  (b) leaked_uniform5 vs leaked_deep5 : both 5 frames/traj, different depth profile.
      If deep5 > uniform5 -> deep frames carry more material signal, not adjacency.
      If deep5 ~ uniform5 -> depth choice doesn't matter, only density does.
  (c) unleaked_* variants serve as a control: if leakage doesn't exist, the 3
      density variants should all give ~similar scores. Density-dependent
      changes in unleaked confirm the effect is pool-size artifact, not leakage.

Sources:
  - LEAKED universe   = train_trajdisjoint_union.csv (22576 frames / 1411 trajs)
    [this is A's training set = B's training trajectories]
  - UNLEAKED universe = test_trajdisjoint_union.csv  (6352 frames / 397 trajs)
    [these trajectories are NOT in B's train]

Usage:
    cd paper/code/tvl/tvl_enc
    python -m tools.make_density_test_variants --rct_dir /data/.../rct
"""
import argparse
import csv
import json
import os
import re
from collections import defaultdict

_MAT  = re.compile(r"material_(\d+)")
_POS  = re.compile(r"position_(\d+)")
_SENS = re.compile(r"sensor_(\d+)")
_DEP  = re.compile(r"depth_(\d+\.\d+)")


def parse_traj_depth(t):
    m = _MAT.search(t); p = _POS.search(t); s = _SENS.search(t); d = _DEP.search(t)
    if not (m and p and s and d):
        return None
    return (m.group(1), int(p.group(1)), int(s.group(1))), float(d.group(1))


def group_by_trajectory(rows):
    """Returns {(mat, pos, sens): [row, ...]} sorted by depth (deep first; smaller
    depth value = deeper press).
    Drops rows where tactile path doesn't parse (defensive)."""
    g = defaultdict(list)
    for r in rows:
        td = parse_traj_depth(r["tactile"])
        if td is None:
            continue
        traj, dep = td
        g[traj].append((dep, r))
    for traj in g:
        g[traj].sort(key=lambda x: x[0])  # ascending depth = deep -> shallow
    return g


def select_full(rows_sorted):
    return [r for _, r in rows_sorted]


def select_uniform5(rows_sorted):
    """5 frames evenly spaced over [0, n-1]: indices 0,4,8,12,15 for n=16."""
    n = len(rows_sorted)
    if n < 5:
        return [r for _, r in rows_sorted]
    # np.linspace(0, n-1, 5) rounded
    idxs = [round(i * (n - 1) / 4) for i in range(5)]
    # dedupe just in case (n very small)
    idxs = sorted(set(idxs))
    return [rows_sorted[i][1] for i in idxs]


def select_deep5(rows_sorted):
    """5 deepest = first 5 (rows_sorted is ascending depth = deep -> shallow)."""
    return [r for _, r in rows_sorted[:5]]


def write_csv(path, rows, fieldnames):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    print(f"  wrote {path}  ({len(rows)} rows)")


def build_variants(source_csv, prefix, rct_dir):
    """Given a source CSV, build _full / _uniform5 / _deep5 variants in rct_dir."""
    with open(source_csv) as f:
        rows = list(csv.DictReader(f))
    fieldnames = list(rows[0].keys())
    grouped = group_by_trajectory(rows)
    print(f"\n=== source: {os.path.basename(source_csv)}  ({len(rows)} rows, {len(grouped)} trajectories) ===")

    full = []
    uni  = []
    deep = []
    for traj in sorted(grouped):
        rs = grouped[traj]
        full.extend(select_full(rs))
        uni.extend(select_uniform5(rs))
        deep.extend(select_deep5(rs))

    write_csv(os.path.join(rct_dir, f"{prefix}_full.csv"),     full,     fieldnames)
    write_csv(os.path.join(rct_dir, f"{prefix}_uniform5.csv"), uni,      fieldnames)
    write_csv(os.path.join(rct_dir, f"{prefix}_deep5.csv"),    deep,     fieldnames)
    return {
        "source": os.path.basename(source_csv),
        "trajectories": len(grouped),
        "full_frames": len(full),
        "uniform5_frames": len(uni),
        "deep5_frames": len(deep),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rct_dir", required=True)
    args = ap.parse_args()

    meta = {}
    # LEAKED: trajectories in B's TRAIN set
    leaked_source = os.path.join(args.rct_dir, "train_trajdisjoint_union.csv")
    meta["leaked"] = build_variants(leaked_source, "test_density_leaked", args.rct_dir)

    # UNLEAKED: trajectories NOT in B's train (= A's test set)
    unleaked_source = os.path.join(args.rct_dir, "test_trajdisjoint_union.csv")
    meta["unleaked"] = build_variants(unleaked_source, "test_density_unleaked", args.rct_dir)

    meta_path = os.path.join(args.rct_dir, "meta_density_variants.json")
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2, sort_keys=True)
    print(f"\nwrote {meta_path}")
    print("\nSummary:")
    for k, v in meta.items():
        print(f"  {k:10s}: source={v['source']:40s} {v['trajectories']} trajs, "
              f"full={v['full_frames']} uniform5={v['uniform5_frames']} deep5={v['deep5_frames']}")


if __name__ == "__main__":
    main()
