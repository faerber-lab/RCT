"""Rewrite an RCT csv's caption column using a different annotation source.

Input:  any rct/<*>.csv with columns url, tactile, tactile_background, caption.
        Plus paper/annotation/material_description_{wang,shuo}.jsonl

Output: a new csv at the same location, identical except caption column is
        replaced by the chosen annotator's keywords (comma-joined).

Sources:
    --source wang    use wang's keyword list per material
    --source shuo    use shuo's keyword list per material
    --source union   use sorted dedup of wang + shuo per material

Material IDs in the jsonl files are sometimes 6-digit ("701880") and sometimes
7-digit with leading zero ("0710330"). We normalize to 7-digit (zfill).

Usage:
    cd paper/code/tvl/tvl_enc
    python -m tools.make_caption_variant \\
        --in_csv  /data/.../rct/train_matholdout_K20.csv \\
        --annotation_dir /data/.../paper/annotation \\
        --source wang \\
        --out_csv /data/.../rct/train_matholdout_K20_wang.csv
"""
import argparse
import csv
import json
import os
import re
import sys

_MATERIAL_RE = re.compile(r"material_(\d+)")


def canon(mid):
    return str(mid).strip().zfill(7)


def material_id_from_row(row):
    for col in ("tactile", "url", "tactile_background"):
        v = row.get(col, "")
        m = _MATERIAL_RE.search(v)
        if m:
            return canon(m.group(1))
    return None


def load_annotator(path):
    """jsonl -> {material_id_canon: [keyword, ...]}"""
    d = {}
    if not os.path.exists(path):
        return d
    for line in open(path):
        if not line.strip():
            continue
        r = json.loads(line)
        d[canon(r["material"])] = [w.strip().lower() for w in r["description"]]
    return d


def make_caption(source, wang, shuo, mid):
    if source == "wang":
        return wang.get(mid)
    if source == "shuo":
        return shuo.get(mid)
    if source == "union":
        w = wang.get(mid, [])
        s = shuo.get(mid, [])
        if not w and not s:
            return None
        # dedup keeping first-seen order; both annotators already lowercased
        seen = set()
        merged = []
        for kw in list(w) + list(s):
            if kw not in seen:
                merged.append(kw)
                seen.add(kw)
        return merged
    raise ValueError(f"unknown source: {source}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--in_csv", required=True)
    p.add_argument("--annotation_dir", required=True,
                   help="dir containing material_description_{wang,shuo}.jsonl")
    p.add_argument("--source", required=True, choices=["wang", "shuo", "union"])
    p.add_argument("--out_csv", required=True)
    args = p.parse_args()

    wang = load_annotator(os.path.join(args.annotation_dir, "material_description_wang.jsonl"))
    shuo = load_annotator(os.path.join(args.annotation_dir, "material_description_shuo.jsonl"))
    print(f"wang covers {len(wang)} mats, shuo covers {len(shuo)} mats")

    rows = list(csv.DictReader(open(args.in_csv)))
    fieldnames = list(rows[0].keys()) if rows else ["url", "tactile", "tactile_background", "caption"]

    missing_mats = set()
    n_rows_dropped = 0
    out_rows = []
    for r in rows:
        mid = material_id_from_row(r)
        if mid is None:
            n_rows_dropped += 1
            continue
        kws = make_caption(args.source, wang, shuo, mid)
        if not kws:
            missing_mats.add(mid)
            n_rows_dropped += 1
            continue
        new_row = dict(r)
        new_row["caption"] = ", ".join(kws)
        out_rows.append(new_row)

    with open(args.out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(out_rows)

    print(f"  in : {args.in_csv}  ({len(rows)} rows)")
    print(f"  out: {args.out_csv}  ({len(out_rows)} rows, dropped {n_rows_dropped})")
    if missing_mats:
        print(f"  WARNING: {len(missing_mats)} materials had no {args.source} annotation; "
              f"first few: {sorted(missing_mats)[:5]}")


if __name__ == "__main__":
    main()
