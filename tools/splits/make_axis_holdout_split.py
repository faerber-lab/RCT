"""Axis-disjoint train/test split for RCT, where 'axis' is one of
{position, sensor} (sensor == DIGIT in the data-collection lingo).

Materials still overlap between train and test (every material has data at
every position with every sensor); only the specified axis values are
held out from train.

  - Position-holdout: train on positions {1..N} minus {held}, test on {held}
      -> answers "novel touch location on known material"
  - Sensor-holdout (= DIGIT-holdout): train on 2 sensors, test on 1
      -> answers "novel DIGIT sensor on known material+position"

This complements material-holdout (novel material) and category-holdout
(novel material type) to form a clean 4-axis generalization ablation.

Usage:
    cd paper/code/tvl/tvl_enc
    RCT=/data/.../paper/dataset/TVL-revise/tvl_dataset/rct
    # Position-holdout: hold out position 18
    python -m tools.make_axis_holdout_split \\
        --axis position --holdout_values 18 \\
        --in_csvs $RCT/train_matholdout_K20_union.csv $RCT/test_matholdout_K20_union.csv \\
        --out_train $RCT/train_holdpos_p18_union.csv \\
        --out_test  $RCT/test_holdpos_p18_union.csv

    # DIGIT-holdout: hold out sensor (DIGIT) 3
    python -m tools.make_axis_holdout_split \\
        --axis sensor --holdout_values 3 \\
        --in_csvs $RCT/train_matholdout_K20_union.csv $RCT/test_matholdout_K20_union.csv \\
        --out_train $RCT/train_holddigit_d3_union.csv \\
        --out_test  $RCT/test_holddigit_d3_union.csv
"""
import argparse
import csv
import re
import sys
from collections import Counter


_AXIS_PATTERNS = {
    "position": re.compile(r"position_(\d+)"),
    "sensor": re.compile(r"sensor_(\d+)"),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--axis", choices=["position", "sensor"], required=True)
    ap.add_argument("--holdout_values", nargs="+", type=int, required=True,
                    help="e.g. --holdout_values 18 for position 18 only")
    ap.add_argument("--in_csvs", nargs="+", required=True)
    ap.add_argument("--out_train", required=True)
    ap.add_argument("--out_test", required=True)
    args = ap.parse_args()

    pat = _AXIS_PATTERNS[args.axis]
    holdout = set(args.holdout_values)

    fieldnames = None
    seen = set()
    all_rows = []
    for p in args.in_csvs:
        rows = list(csv.DictReader(open(p)))
        if not rows:
            print(f"[warn] empty csv: {p}", file=sys.stderr)
            continue
        if fieldnames is None:
            fieldnames = list(rows[0].keys())
        for r in rows:
            key = (r.get("url", ""), r.get("tactile", ""), r.get("caption", ""))
            if key in seen:
                continue
            seen.add(key)
            all_rows.append(r)
    print(f"  combined + deduped: {len(all_rows)} rows from {len(args.in_csvs)} csvs")

    train_rows = []
    test_rows = []
    unmatched = 0
    train_axis_counter = Counter()
    test_axis_counter = Counter()
    for r in all_rows:
        m = pat.search(r.get("tactile", ""))
        if m is None:
            unmatched += 1
            continue
        v = int(m.group(1))
        if v in holdout:
            test_rows.append(r)
            test_axis_counter[v] += 1
        else:
            train_rows.append(r)
            train_axis_counter[v] += 1

    print(f"\n  axis: {args.axis}, holdout values: {sorted(holdout)}")
    print(f"  test  rows: {len(test_rows)}")
    print(f"    test  {args.axis} distribution: {dict(test_axis_counter)}")
    print(f"  train rows: {len(train_rows)}")
    print(f"    train {args.axis} distribution: {dict(sorted(train_axis_counter.items()))}")
    if unmatched:
        print(f"  unmatched rows (no {args.axis}_N in tactile path): {unmatched}")

    if not test_rows:
        print(f"\n[error] no rows assigned to test — are values {holdout} actually present in the data?",
              file=sys.stderr)
        sys.exit(1)

    def write(p, rows):
        with open(p, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader()
            w.writerows(rows)
        print(f"  wrote {p}")
    write(args.out_train, train_rows)
    write(args.out_test, test_rows)


if __name__ == "__main__":
    main()
