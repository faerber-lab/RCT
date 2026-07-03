"""Generate the trajectory-disjoint vs random-frame split pair for the
trajectory-leakage controlled experiment (paper §X).

Source: rct/{train,test}_matholdout_K20_union.csv merged (29039 rows,
121 materials, union annotation).

Three splits produced:
  A. trajectory-disjoint, material-seen
     - per-material: 80/20 split over TRAJECTORIES (ceil(0.2*n), min 2 test traj)
     - all frames of a test trajectory go to A_test; no leakage at trajectory level
  B. random-frame
     - same TRAIN trajectories as A (per material, exactly the same set)
     - test = uniformly random sampled FRAMES from those train trajectories,
       matching A's per-material test-frame count
     - so A and B have identical train SOURCES, only test sampling differs

Trajectories with < 16 frames (8 cases of data-collection glitch) are dropped
entirely. ~83 unparseable rows are also dropped.

Outputs in rct/:
  train_trajdisjoint_union.csv     (A train)
  test_trajdisjoint_union.csv      (A test)
  train_randomframe_union.csv      (B train)
  test_randomframe_union.csv       (B test)
  meta_trajleakage.json            (per-material accounting + verification numbers)

Usage:
    cd paper/code/tvl/tvl_enc
    python -m tools.make_trajectory_split \\
        --rct_dir /data/.../paper/dataset/TVL-revise/tvl_dataset/rct \\
        --seed 42
"""
import argparse
import csv
import json
import math
import os
import random
import re
from collections import defaultdict

_MAT  = re.compile(r"material_(\d+)")
_POS  = re.compile(r"position_(\d+)")
_SENS = re.compile(r"sensor_(\d+)")
_DEP  = re.compile(r"depth_(\d+\.\d+)")


def parse(t):
    m = _MAT.search(t); p = _POS.search(t); s = _SENS.search(t); d = _DEP.search(t)
    if not (m and p and s and d):
        return None
    return m.group(1), int(p.group(1)), int(s.group(1)), float(d.group(1))


def load_merged(rct_dir):
    rows = []
    for fn in ("train_matholdout_K20_union.csv", "test_matholdout_K20_union.csv"):
        with open(os.path.join(rct_dir, fn)) as f:
            rows.extend(csv.DictReader(f))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rct_dir", required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--min_frames_per_traj", type=int, default=16,
                    help="drop trajectories with fewer frames (data-quality filter)")
    ap.add_argument("--test_frac", type=float, default=0.20)
    ap.add_argument("--min_test_traj_per_mat", type=int, default=2)
    args = ap.parse_args()

    rows = load_merged(args.rct_dir)
    print(f"loaded {len(rows)} rows from K20-union merge")

    # Annotate each row with its (mat, pos, sensor, depth); drop unparseable
    typed = []
    unparseable = 0
    for r in rows:
        p = parse(r["tactile"])
        if p is None:
            unparseable += 1
            continue
        mat, pos, sens, dep = p
        typed.append((mat, pos, sens, dep, r))
    print(f"  unparseable dropped: {unparseable}")

    # Group by trajectory
    traj_rows = defaultdict(list)
    for mat, pos, sens, dep, r in typed:
        traj_rows[(mat, pos, sens)].append(r)
    print(f"  total trajectories before filter: {len(traj_rows)}")

    # Drop short trajectories
    dropped_traj_count = 0
    dropped_row_count = 0
    keep = {}
    for k, rows_in_traj in traj_rows.items():
        if len(rows_in_traj) < args.min_frames_per_traj:
            dropped_traj_count += 1
            dropped_row_count += len(rows_in_traj)
            continue
        keep[k] = rows_in_traj
    traj_rows = keep
    print(f"  dropped {dropped_traj_count} short trajectories ({dropped_row_count} rows)")
    print(f"  trajectories after filter: {len(traj_rows)}")

    # Group trajectories by material
    mat_to_trajs = defaultdict(list)  # mat -> [(pos, sens), ...]
    for (mat, pos, sens) in traj_rows:
        mat_to_trajs[mat].append((pos, sens))
    print(f"  materials: {len(mat_to_trajs)}")

    # Per material: split trajectories
    rng = random.Random(args.seed)
    A_train_traj, A_test_traj = set(), set()
    per_mat_accounting = {}
    for mat in sorted(mat_to_trajs):
        traj_list = sorted(mat_to_trajs[mat])  # deterministic
        n = len(traj_list)
        n_test = max(args.min_test_traj_per_mat, math.ceil(args.test_frac * n))
        n_test = min(n_test, n - 1)  # leave at least 1 traj for training
        # Shuffle deterministically per material
        order = list(traj_list)
        rng.shuffle(order)
        test_t = sorted(order[:n_test])
        train_t = sorted(order[n_test:])
        for t in train_t:
            A_train_traj.add((mat,) + t)
        for t in test_t:
            A_test_traj.add((mat,) + t)
        per_mat_accounting[mat] = {
            "n_traj_total": n,
            "n_traj_train": len(train_t),
            "n_traj_test": len(test_t),
        }

    print(f"\n=== A (trajectory-disjoint) ===")
    print(f"  train trajectories: {len(A_train_traj)}")
    print(f"  test  trajectories: {len(A_test_traj)}")
    overlap = A_train_traj & A_test_traj
    print(f"  VERIFY trajectory overlap = {len(overlap)}  (must be 0)")
    assert len(overlap) == 0

    # Build A row sets
    A_train_rows, A_test_rows = [], []
    A_test_frames_per_mat = defaultdict(int)
    for k, rs in traj_rows.items():
        mat = k[0]
        if k in A_train_traj:
            A_train_rows.extend(rs)
        elif k in A_test_traj:
            A_test_rows.extend(rs)
            A_test_frames_per_mat[mat] += len(rs)
        else:
            assert False, f"trajectory {k} neither train nor test"
    print(f"  train rows (frames): {len(A_train_rows)}")
    print(f"  test  rows (frames): {len(A_test_rows)}")

    # B: same train trajectories (per material), but test = random frames from THOSE train trajs
    # Per material, B_test_frame_count = A_test_frame_count for that material
    rng_b = random.Random(args.seed + 1)
    train_rows_by_mat_for_B = defaultdict(list)
    for k in A_train_traj:
        mat = k[0]
        train_rows_by_mat_for_B[mat].extend(traj_rows[k])

    B_train_rows, B_test_rows = [], []
    B_test_traj_set = set()  # which trajectories did B's test frames come from?
    for mat in sorted(per_mat_accounting):
        pool = train_rows_by_mat_for_B[mat][:]
        n_test = A_test_frames_per_mat[mat]
        if n_test > len(pool):
            # Defensive: shouldn't happen for A-included materials but guard anyway.
            print(f"  WARN material {mat}: want {n_test} test frames but pool has {len(pool)}; capping")
            n_test = len(pool)
        rng_b.shuffle(pool)
        b_test = pool[:n_test]
        b_train = pool[n_test:]
        B_test_rows.extend(b_test)
        B_train_rows.extend(b_train)
        # Track which trajectories b_test came from
        for r in b_test:
            p = parse(r["tactile"])
            if p:
                B_test_traj_set.add((p[0], p[1], p[2]))

    print(f"\n=== B (random-frame) ===")
    print(f"  train rows (frames): {len(B_train_rows)}")
    print(f"  test  rows (frames): {len(B_test_rows)}")

    # VERIFY: B's test frames must come from A's train trajectories (the leakage)
    leak_count = sum(1 for tr in B_test_traj_set if any((m,)+(p,)+(s,) == (m,p,s) for m,p,s in [tr]) and (tr[0], tr[1], tr[2]) in A_train_traj)
    leak_frac = len(B_test_traj_set & A_train_traj) / len(B_test_traj_set) if B_test_traj_set else 0
    print(f"  VERIFY: B's test trajectories that ARE in A's train: {len(B_test_traj_set & A_train_traj)} / {len(B_test_traj_set)}  ({leak_frac*100:.1f}%)  (should be ~100%)")
    print(f"  VERIFY: B's test trajectories NOT in A's train (leakage failed): {len(B_test_traj_set - A_train_traj)}  (should be 0)")
    assert len(B_test_traj_set - A_train_traj) == 0

    # VERIFY: B's test trajectories should NOT overlap with A's test trajectories (different test sources)
    cross = B_test_traj_set & A_test_traj
    print(f"  VERIFY: B test ∩ A test trajectories = {len(cross)}  (should be 0; B tests on train trajs, A on held-out trajs)")
    assert len(cross) == 0

    # Write CSVs
    def write(path, rows_, fieldnames):
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader()
            for r in rows_:
                w.writerow(r)
        print(f"  wrote {path}  ({len(rows_)} rows)")

    fieldnames = list(rows[0].keys())
    print("\n=== writing CSVs ===")
    write(os.path.join(args.rct_dir, "train_trajdisjoint_union.csv"), A_train_rows, fieldnames)
    write(os.path.join(args.rct_dir, "test_trajdisjoint_union.csv"),  A_test_rows,  fieldnames)
    write(os.path.join(args.rct_dir, "train_randomframe_union.csv"),  B_train_rows, fieldnames)
    write(os.path.join(args.rct_dir, "test_randomframe_union.csv"),   B_test_rows,  fieldnames)

    # Meta JSON
    meta = {
        "seed": args.seed,
        "min_frames_per_traj": args.min_frames_per_traj,
        "test_frac": args.test_frac,
        "min_test_traj_per_mat": args.min_test_traj_per_mat,
        "source_csvs": ["train_matholdout_K20_union.csv", "test_matholdout_K20_union.csv"],
        "dropped_trajectories": dropped_traj_count,
        "dropped_rows_short_traj": dropped_row_count,
        "unparseable_rows": unparseable,
        "n_materials": len(mat_to_trajs),
        "A": {
            "train_trajectories": len(A_train_traj),
            "test_trajectories":  len(A_test_traj),
            "train_rows":  len(A_train_rows),
            "test_rows":   len(A_test_rows),
        },
        "B": {
            "train_rows":  len(B_train_rows),
            "test_rows":   len(B_test_rows),
            "test_trajs_leaked_into_train_trajs": len(B_test_traj_set & A_train_traj),
            "test_trajs_unique":  len(B_test_traj_set),
        },
        "per_material": per_mat_accounting,
    }
    meta_path = os.path.join(args.rct_dir, "meta_trajleakage.json")
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2, sort_keys=True)
    print(f"  wrote {meta_path}")


if __name__ == "__main__":
    main()
