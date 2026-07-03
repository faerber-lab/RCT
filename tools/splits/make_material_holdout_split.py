"""
Build a material-disjoint train/test split for RCT.

The shipped rct/{train,test}.csv has every test material also appearing in
train (material-level leakage). This script builds a clean split:
  - Pool ALL rows from both train.csv and test.csv (after exact-tuple dedup)
  - Pick K materials for the holdout test set
  - new train = rows whose material is NOT in the holdout
  - new test  = rows whose material IS  in the holdout
  - No leakage at material level, no row-level duplicates

Output is written flat into the same rct/ directory using a suffix so multiple
split variants can coexist:
    rct/train_<suffix>.csv
    rct/test_<suffix>.csv
    rct/meta_<suffix>.json
The csv_filename arg of RCTDataset can then load each variant directly.

Two selection strategies:
  --strategy random      uniform random over materials
  --strategy diverse     greedy by caption-keyword diversity (encourages
                         the holdout to span TEXTURED / SMOOTH / SOFT / etc.)

Usage:
    cd paper/code/tvl/tvl_enc
    python -m tools.make_material_holdout_split \
        --rct_dir /data/.../paper/dataset/TVL-revise/tvl_dataset/rct \
        --num_holdout 20 \
        --strategy diverse \
        --suffix matholdout_K20 \
        --seed 42
"""
import argparse
import csv
import json
import os
import random
import re
import sys
from collections import defaultdict


_MATERIAL_RE = re.compile(r"material_(\d+)")


def material_id_from_url(url):
    m = _MATERIAL_RE.search(url)
    return m.group(1) if m else None


def load_csv_rows(path):
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return list(csv.DictReader(f))


def parse_keywords(caption):
    return frozenset(
        k.strip().lower() for k in (caption or "").replace(".", "").split(",") if k.strip()
    )


def caption_keywords_per_material(rows):
    kws = defaultdict(set)
    for r in rows:
        mid = material_id_from_url(r["url"])
        if mid:
            kws[mid] |= parse_keywords(r.get("caption", ""))
    return kws


def select_holdout_random(materials, k, seed):
    rng = random.Random(seed)
    pool = sorted(materials)
    rng.shuffle(pool)
    return pool[:k]


def select_holdout_diverse(materials, kws_by_mat, k, seed):
    """Greedy: repeatedly pick the material whose keyword set adds the most
    new keywords to the running 'covered' set. Ties broken by material_id."""
    rng = random.Random(seed)
    pool = sorted(materials)
    rng.shuffle(pool)

    chosen = []
    covered = set()
    remaining = set(pool)

    first = max(remaining, key=lambda m: (len(kws_by_mat.get(m, set())),
                                          -int(m) if m.isdigit() else 0))
    chosen.append(first)
    covered |= kws_by_mat.get(first, set())
    remaining.discard(first)

    while len(chosen) < k and remaining:
        def gain(m):
            return len(kws_by_mat.get(m, set()) - covered)
        best = max(remaining, key=lambda m: (gain(m),
                                             -int(m) if m.isdigit() else 0))
        if gain(best) == 0:
            best = max(remaining, key=lambda m: (len(kws_by_mat.get(m, set())),
                                                 -int(m) if m.isdigit() else 0))
        chosen.append(best)
        covered |= kws_by_mat.get(best, set())
        remaining.discard(best)

    return chosen


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--rct_dir", required=True,
                   help="dir containing train.csv and test.csv (same dir gets output csvs)")
    p.add_argument("--num_holdout", type=int, default=20,
                   help="how many materials to hold out for the new test set")
    p.add_argument("--strategy", choices=["random", "diverse"], default="diverse")
    p.add_argument("--suffix", required=True,
                   help="written to train_<suffix>.csv / test_<suffix>.csv / meta_<suffix>.json")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    train_csv = os.path.join(args.rct_dir, "train.csv")
    test_csv = os.path.join(args.rct_dir, "test.csv")
    if not os.path.exists(train_csv):
        print(f"[error] missing {train_csv}", file=sys.stderr)
        sys.exit(1)

    train_rows = load_csv_rows(train_csv)
    test_rows = load_csv_rows(test_csv)
    print(f"  loaded train.csv: {len(train_rows)} rows")
    print(f"  loaded test.csv:  {len(test_rows)} rows")

    seen = set()
    all_rows = []
    for r in train_rows + test_rows:
        key = (r.get("url", ""), r.get("tactile", ""), r.get("caption", ""))
        if key in seen:
            continue
        seen.add(key)
        all_rows.append(r)
    n_dropped = (len(train_rows) + len(test_rows)) - len(all_rows)
    print(f"  combined + deduped: {len(all_rows)} unique samples "
          f"({n_dropped} exact-tuple duplicates dropped)")

    mat_to_rows = defaultdict(list)
    for r in all_rows:
        mid = material_id_from_url(r["url"])
        if mid is None:
            continue
        mat_to_rows[mid].append(r)
    materials = sorted(mat_to_rows.keys())
    print(f"  unique materials: {len(materials)}")

    kws_by_mat = caption_keywords_per_material(all_rows)

    if args.strategy == "random":
        holdout = select_holdout_random(materials, args.num_holdout, args.seed)
    else:
        holdout = select_holdout_diverse(materials, kws_by_mat,
                                         args.num_holdout, args.seed)
    holdout_set = set(holdout)
    train_mats = [m for m in materials if m not in holdout_set]

    new_train_rows = [r for m in train_mats for r in mat_to_rows[m]]
    new_test_rows = [r for m in holdout for r in mat_to_rows[m]]

    print(f"\n  strategy:    {args.strategy}")
    print(f"  holdout K:   {len(holdout)} materials")
    print(f"  → train: {len(new_train_rows)} rows / {len(train_mats)} materials")
    print(f"  → test:  {len(new_test_rows)} rows / {len(holdout)} materials")

    holdout_kws = set()
    for m in holdout:
        holdout_kws |= kws_by_mat.get(m, set())
    all_kws = set()
    for kws in kws_by_mat.values():
        all_kws |= kws
    print(f"  holdout keyword coverage: {len(holdout_kws)}/{len(all_kws)} "
          f"({100 * len(holdout_kws) / max(len(all_kws), 1):.1f}%)")

    fieldnames = list(all_rows[0].keys())
    train_out = os.path.join(args.rct_dir, f"train_{args.suffix}.csv")
    test_out = os.path.join(args.rct_dir, f"test_{args.suffix}.csv")
    meta_out = os.path.join(args.rct_dir, f"meta_{args.suffix}.json")

    def _write(path, rows):
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader()
            for r in rows:
                w.writerow(r)
        print(f"  wrote {path}")

    _write(train_out, new_train_rows)
    _write(test_out, new_test_rows)

    info = {
        "rct_dir": os.path.abspath(args.rct_dir),
        "strategy": args.strategy,
        "seed": args.seed,
        "num_holdout": args.num_holdout,
        "suffix": args.suffix,
        "holdout_materials": sorted(holdout),
        "n_train_materials": len(train_mats),
        "n_train_rows": len(new_train_rows),
        "n_test_rows": len(new_test_rows),
        "holdout_kws": sorted(holdout_kws),
        "n_total_kws": len(all_kws),
        "n_duplicate_rows_dropped": n_dropped,
        "per_holdout_material": {
            m: {
                "n_rows": len(mat_to_rows[m]),
                "keywords": sorted(kws_by_mat.get(m, set())),
            }
            for m in sorted(holdout)
        },
    }
    with open(meta_out, "w") as f:
        json.dump(info, f, indent=2)
    print(f"  wrote {meta_out}\n")


if __name__ == "__main__":
    main()
