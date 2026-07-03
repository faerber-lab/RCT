"""TVL-style random row-level split for RCT.

Combines one or more input csvs, dedupes by (url, tactile, caption), then
takes a random fraction (default 1%) as test, rest as train. This DOES NOT
respect material or trajectory boundaries — train and test can share both.
The split mimics TVL's own SSVTP/HCT test-csv style (which has the same
near-duplicate leakage we documented in project_dataset_split_leakage memory).

Use this only as a TVL-protocol reference point. For real generalization
measurement use the material-holdout splits.

Usage:
    cd paper/code/tvl/tvl_enc
    python -m tools.make_random_split \\
        --in_csvs $RCT/train_matholdout_K20_union.csv $RCT/test_matholdout_K20_union.csv \\
        --out_train $RCT/train_random1pct_union.csv \\
        --out_test  $RCT/test_random1pct_union.csv \\
        --test_fraction 0.01 \\
        --seed 42
"""
import argparse
import csv
import random
import re
import sys
from collections import defaultdict


_MATERIAL_RE = re.compile(r"material_(\d+)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_csvs", nargs="+", required=True,
                    help="one or more rct csvs to concatenate and dedupe")
    ap.add_argument("--out_train", required=True)
    ap.add_argument("--out_test", required=True)
    ap.add_argument("--test_fraction", type=float, default=0.01)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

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
    print(f"  combined + deduped: {len(all_rows)} unique rows from {len(args.in_csvs)} csvs")

    rng = random.Random(args.seed)
    rng.shuffle(all_rows)
    n_test = max(1, int(round(args.test_fraction * len(all_rows))))
    test_rows = all_rows[:n_test]
    train_rows = all_rows[n_test:]

    # diagnostic: material overlap between train and test (we expect lots)
    def mats(rows):
        out = set()
        for r in rows:
            m = _MATERIAL_RE.search(r.get("tactile", ""))
            if m:
                out.add(m.group(1))
        return out
    tr_mats = mats(train_rows)
    te_mats = mats(test_rows)
    print(f"  test rows: {len(test_rows)} ({args.test_fraction:.1%}), unique mats: {len(te_mats)}")
    print(f"  train rows: {len(train_rows)}, unique mats: {len(tr_mats)}")
    print(f"  material overlap (test mats ⊆ train mats): {len(te_mats & tr_mats)}/{len(te_mats)}")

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
