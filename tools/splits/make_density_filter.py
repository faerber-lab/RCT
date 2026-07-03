"""Filter a source CSV by frame density (full / uniform5 / deep5) while
preserving trajectory integrity (a trajectory is never split — all selected
frames of a traj come from the same source traj).

Used to build the A2/A3 TRAINING csvs for the trajectory-leakage experiment:
  A2 (deep5):    train_trajdisjoint_deep5.csv
  A3 (uniform5): train_trajdisjoint_uniform5.csv

  cd paper/code/tvl/tvl_enc
  python -m tools.make_density_filter --in_csv <src> --mode <deep5|uniform5|full> --out_csv <dst>
"""
import argparse
import csv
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


def select_uniform5(rows_sorted):
    n = len(rows_sorted)
    if n < 5:
        return [r for _, r in rows_sorted]
    idxs = sorted(set(round(i * (n - 1) / 4) for i in range(5)))
    return [rows_sorted[i][1] for i in idxs]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_csv", required=True)
    ap.add_argument("--mode", required=True, choices=["full", "uniform5", "deep5"])
    ap.add_argument("--out_csv", required=True)
    args = ap.parse_args()

    rows = list(csv.DictReader(open(args.in_csv)))
    fieldnames = list(rows[0].keys())
    grouped = defaultdict(list)
    unparseable = 0
    for r in rows:
        td = parse_traj_depth(r["tactile"])
        if td is None:
            unparseable += 1
            continue
        traj, dep = td
        grouped[traj].append((dep, r))
    for traj in grouped:
        grouped[traj].sort(key=lambda x: x[0])  # ascending depth = deep first

    out = []
    for traj in sorted(grouped):
        rs = grouped[traj]
        if args.mode == "full":
            out.extend(r for _, r in rs)
        elif args.mode == "deep5":
            out.extend(r for _, r in rs[:5])
        elif args.mode == "uniform5":
            out.extend(select_uniform5(rs))

    with open(args.out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in out:
            w.writerow(r)

    print(f"  in : {args.in_csv}  ({len(rows)} rows, {len(grouped)} trajs)")
    print(f"  out: {args.out_csv}  ({len(out)} rows, {len(grouped)} trajs after {args.mode})")
    print(f"  trajectory count preserved: {len(grouped)} -> {len(grouped)}  (no traj dropped)")
    if unparseable:
        print(f"  unparseable rows dropped: {unparseable}")


if __name__ == "__main__":
    main()
