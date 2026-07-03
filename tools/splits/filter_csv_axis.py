"""Filter an RCT csv to keep only rows whose axis value is in --keep_values.

Used for "single-axis" training sets, e.g. keep only sensor=1 rows to make a
DIGIT-1-only train set. Complements make_axis_holdout_split.py (which is the
inverse: hold OUT some axis values).

Usage:
    cd paper/code/tvl/tvl_enc
    python -m tools.filter_csv_axis \\
        --in_csv  $RCT/train_matholdout_K20_union.csv \\
        --axis sensor --keep_values 1 \\
        --out_csv $RCT/train_matholdout_K20_union_d1only.csv
"""
import argparse
import csv
import re


_AXIS_RE = {
    "position": re.compile(r"position_(\d+)"),
    "sensor":   re.compile(r"sensor_(\d+)"),
    "material": re.compile(r"material_(\d+)"),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_csv", required=True)
    ap.add_argument("--axis", choices=list(_AXIS_RE), required=True)
    ap.add_argument("--keep_values", nargs="+", required=True,
                    help="axis values (as strings) to keep — e.g. 1 for sensor=1")
    ap.add_argument("--out_csv", required=True)
    args = ap.parse_args()

    pat = _AXIS_RE[args.axis]
    keep = set(str(v) for v in args.keep_values)

    rows = list(csv.DictReader(open(args.in_csv)))
    if not rows:
        print(f"[error] empty csv: {args.in_csv}")
        return
    fieldnames = list(rows[0].keys())

    out_rows = []
    for r in rows:
        m = pat.search(r.get("tactile", ""))
        if m and m.group(1) in keep:
            out_rows.append(r)

    with open(args.out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(out_rows)
    print(f"  in : {args.in_csv}  ({len(rows)} rows)")
    print(f"  out: {args.out_csv}  ({len(out_rows)} rows, kept {args.axis} in {sorted(keep)})")


if __name__ == "__main__":
    main()
