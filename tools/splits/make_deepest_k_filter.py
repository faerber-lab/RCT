"""Keep only the K deepest frames per (material, sensor, position) trajectory.

For each RCT sample, the tactile path contains depth_<X>.png where smaller X
means deeper press (DIGIT pushed further into the material). Shallow frames
(large X, near-background) are redundant noise — they're nearly identical
across materials but have conflicting captions, hurting InfoNCE contrastive
training (see Step 5 in the plan).

This filter keeps the K smallest depth values per trajectory bag, dropping
the shallow-touch frames.

Usage:
    cd paper/code/tvl/tvl_enc
    python -m tools.make_deepest_k_filter \\
        --in_csv  /data/.../rct/train_matholdout_K20_union.csv \\
        --k 5 \\
        --out_csv /data/.../rct/train_matholdout_K20_union_deep5.csv
"""
import argparse
import csv
import re
import sys
from collections import defaultdict


_TAC_RE = re.compile(
    r"material_(\d+)/tactile_data/position_(\d+)/sensor_(\d+)/contact_frames/depth_(\d+\.\d+)\.png"
)


def parse_tactile(path):
    """Return (material_id, position, sensor, depth) or None if path doesn't match."""
    m = _TAC_RE.search(path)
    if not m:
        return None
    return m.group(1), m.group(2), m.group(3), float(m.group(4))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--in_csv", required=True)
    p.add_argument("--k", type=int, default=5, help="keep K deepest frames per (mat, pos, sensor)")
    p.add_argument("--out_csv", required=True)
    args = p.parse_args()

    rows = list(csv.DictReader(open(args.in_csv)))
    if not rows:
        print(f"[error] empty input csv: {args.in_csv}", file=sys.stderr)
        sys.exit(1)
    fieldnames = list(rows[0].keys())

    # Group by (mat, pos, sensor) trajectory, tag each row with its depth.
    bags = defaultdict(list)
    skipped = 0
    for r in rows:
        parsed = parse_tactile(r["tactile"])
        if parsed is None:
            skipped += 1
            continue
        mat, pos, sensor, depth = parsed
        bags[(mat, pos, sensor)].append((depth, r))

    # Keep K smallest-depth rows per bag.
    out_rows = []
    bag_sizes_before = []
    bag_sizes_after = []
    for key, items in bags.items():
        bag_sizes_before.append(len(items))
        items.sort(key=lambda x: x[0])  # ascending depth = deepest first
        kept = items[:args.k]
        bag_sizes_after.append(len(kept))
        out_rows.extend(r for _, r in kept)

    with open(args.out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(out_rows)

    print(f"  in : {args.in_csv}  ({len(rows)} rows, {len(bags)} bags)")
    print(f"  out: {args.out_csv}  ({len(out_rows)} rows)")
    print(f"  per-bag samples: in min/med/max = {min(bag_sizes_before)}/"
          f"{sorted(bag_sizes_before)[len(bag_sizes_before)//2]}/{max(bag_sizes_before)}, "
          f"out min/med/max = {min(bag_sizes_after)}/"
          f"{sorted(bag_sizes_after)[len(bag_sizes_after)//2]}/{max(bag_sizes_after)}")
    if skipped:
        print(f"  WARNING: {skipped} rows skipped (tactile path didn't match expected pattern)")


if __name__ == "__main__":
    main()
