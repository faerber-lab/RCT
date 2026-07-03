"""Category-disjoint train/test split for RCT.

Hold out all materials of one top_category (from material_categories.json) as
the test set; train on the rest. This tests cross-category generalization:
"can a model trained on Plastic/Paper/Textiles materials identify Metal
materials it has never seen?"

Material IDs in catalog use mixed 6/7-digit formats; we normalize by trying
both forms when looking up the category for an RCT material directory id.

Usage:
    cd paper/code/tvl/tvl_enc
    RCT=/data/.../paper/dataset/TVL-revise/tvl_dataset/rct
    python -m tools.make_category_holdout_split \\
        --in_csvs $RCT/train_matholdout_K20_union.csv $RCT/test_matholdout_K20_union.csv \\
        --categories_json $RCT/material_categories.json \\
        --holdout_category Metal \\
        --out_train $RCT/train_holdcat_Metal.csv \\
        --out_test  $RCT/test_holdcat_Metal.csv
"""
import argparse
import csv
import json
import re
import sys
from collections import Counter


_MATERIAL_RE = re.compile(r"material_(\d+)")


def load_mat_to_cat(json_path):
    """Build a lookup: material_id (any of 6/7-digit forms) -> top_category."""
    entries = json.load(open(json_path))
    lookup = {}
    for e in entries:
        cat = e["top_category"]
        for k in (e["id"], e["id_short"]):
            lookup[k] = cat
    return lookup


def mat_id_from_row(row):
    m = _MATERIAL_RE.search(row.get("tactile", ""))
    return m.group(1) if m else None


def lookup_cat(mat_id, lookup):
    """Try as-is, zero-padded to 7, and stripped of leading zeros."""
    if mat_id in lookup:
        return lookup[mat_id]
    z7 = mat_id.zfill(7)
    if z7 in lookup:
        return lookup[z7]
    stripped = mat_id.lstrip("0") or "0"
    if stripped in lookup:
        return lookup[stripped]
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_csvs", nargs="+", required=True)
    ap.add_argument("--categories_json", required=True)
    ap.add_argument("--holdout_category", required=True,
                    help="exact top_category name to hold out (e.g. Metal, Plastic_Rubber)")
    ap.add_argument("--out_train", required=True)
    ap.add_argument("--out_test", required=True)
    args = ap.parse_args()

    mat2cat = load_mat_to_cat(args.categories_json)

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
    unmatched = []
    cat_counter_test = Counter()
    cat_counter_train = Counter()
    for r in all_rows:
        mid = mat_id_from_row(r)
        if mid is None:
            unmatched.append(("no_mat_id", r["tactile"][:60]))
            continue
        cat = lookup_cat(mid, mat2cat)
        if cat is None:
            unmatched.append((mid, "no category match"))
            continue
        if cat == args.holdout_category:
            test_rows.append(r)
            cat_counter_test[cat] += 1
        else:
            train_rows.append(r)
            cat_counter_train[cat] += 1

    train_mats = {mat_id_from_row(r) for r in train_rows}
    test_mats = {mat_id_from_row(r) for r in test_rows}

    print(f"\n  holdout category: {args.holdout_category}")
    print(f"  test  rows: {len(test_rows)}  from {len(test_mats)} unique materials")
    print(f"  train rows: {len(train_rows)} from {len(train_mats)} unique materials")
    print(f"  material overlap: {len(train_mats & test_mats)} (should be 0)")
    print(f"  unmatched: {len(unmatched)} rows {'(' + ', '.join(set(u[0] for u in unmatched[:5])) + ' ...)' if unmatched else ''}")

    if not test_rows:
        print(f"\n[error] no rows assigned to test — is '{args.holdout_category}' a real category in {args.categories_json}?",
              file=sys.stderr)
        sys.exit(1)

    print(f"\n  train per-category sample counts:")
    for cat, n in cat_counter_train.most_common():
        print(f"    {cat:24s} {n:>5}")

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
