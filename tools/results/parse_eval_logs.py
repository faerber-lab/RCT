"""Parse slurm logs to extract retrieval-eval numbers into a CSV.

Each slurm log contains 0..many evaluation blocks (visualize_affinity
invocations). visualize_affinity writes a single json output that gets
overwritten by subsequent calls in the same script, so the slurm log is
the only complete record.

This tool walks `paper/outputs/slurm-*.out`, extracts every eval block,
and emits a CSV with one row per (experiment, eval_dataset, modality_pair,
similarity_threshold).

Columns:
  jobid                  slurm job id (string)
  experiment             OUTPUT_DIR base name, e.g. E_tvl_plus_rct_union
  multipos               1 if --multi_positive_vision was used (inferred
                         from experiment name 'rerun_*_multipos')
  eval_dataset           args.datasets joined with space (e.g. 'ssvtp',
                         'hct', 'rct', or 'ssvtp hct' for combined-pool)
  modality_pair          'tac_vis' or 'tac_text'
  rct_test_csv           which RCT test csv was used (parsed from
                         --rct_test_csv flag in the same block); empty for
                         non-rct evals
  pool_size              N from "using all of test set, which contains N images"
  similarity_threshold   float; the threshold reported for this acc1
  acc1                   tactile_X_acc1 percentage as float (no % sign)
  acc5                   tactile_X_acc5 percentage as float (no % sign)
  log_path               source slurm-*.out path

Usage:
    cd paper/code/tvl/tvl_enc
    python -m tools.parse_eval_logs \\
        --outputs_dir /data/.../paper/outputs \\
        --out_csv     /data/.../paper/outputs/results.csv
"""
import argparse
import csv
import os
import re
import sys
from glob import glob


_OUTPUT_DIR_RE = re.compile(r"^OUTPUT_DIR: .*?/([^/\s]+?)-(\d+)", re.M)
_DATASET_HEADER_RE = re.compile(r"^--- eval dataset: (.+?) ---", re.M)
_MODALITY_ANCHOR_RE = re.compile(r"^\s*(Touch-Vision Acc|Touch-Language Acc)\s*$", re.M)
_POOL_RE = re.compile(r"using all of test set, which contains (\d+) images")
_SIMTHRESH_RE = re.compile(r"Evaluating at Similarity Threshold:\s+([0-9.]+)")
# RCTDataset prints "split:  test csv: <filename>" when loaded; this is the
# only reliable in-log indicator of which RCT test csv was used.
_RCT_CSV_RE = re.compile(r"split:\s+test\s+csv:\s+(\S+\.csv)")


def split_into_eval_blocks(txt):
    """Top-level: split by '--- eval dataset: X ---' markers.
    Within each dataset block, find every 'Touch-Vision Acc' / 'Touch-Language Acc'
    anchor (one of each per call to visualize_affinity).

    Yields (eval_dataset, modality_kind, body_text), where modality_kind in {'vis','text'}.
    """
    headers = list(_DATASET_HEADER_RE.finditer(txt))
    for i, m in enumerate(headers):
        ds = m.group(1).strip()
        ds_start = m.end()
        ds_end = headers[i + 1].start() if i + 1 < len(headers) else len(txt)
        ds_body = txt[ds_start:ds_end]

        # within ds_body, split by modality anchors
        anchors = list(_MODALITY_ANCHOR_RE.finditer(ds_body))
        for j, a in enumerate(anchors):
            modality_kind = "vis" if "Vision" in a.group(1) else "text"
            sub_start = a.end()
            sub_end = anchors[j + 1].start() if j + 1 < len(anchors) else len(ds_body)
            yield ds, modality_kind, ds_body[sub_start:sub_end]


def parse_log(path):
    """Yield dicts, one per (block, similarity_threshold)."""
    with open(path, errors="ignore") as f:
        txt = f.read()
    m = _OUTPUT_DIR_RE.search(txt)
    if not m:
        return
    experiment = m.group(1)
    jobid = m.group(2)
    multipos = 1 if experiment.startswith("rerun_") and experiment.endswith("_multipos") else 0

    for ds, modality_kind, body in split_into_eval_blocks(txt):
        # Pool size: first occurrence inside the block
        pool_m = _POOL_RE.search(body)
        pool_size = int(pool_m.group(1)) if pool_m else None
        # RCT test csv: most recent --rct_test_csv arg in this block
        rct_csv_m = _RCT_CSV_RE.search(body)
        rct_test_csv = rct_csv_m.group(1) if rct_csv_m else ""

        # For tac-text there are 4 thresholds; for tac-vis there is one default 0.9.
        # We pair each "Evaluating at Similarity Threshold: X" with the next
        # tactile_<modality>_acc1/acc5 occurrence.
        thresh_iter = list(_SIMTHRESH_RE.finditer(body))
        for j, tm in enumerate(thresh_iter):
            thresh = float(tm.group(1))
            seg_start = tm.end()
            seg_end = thresh_iter[j + 1].start() if j + 1 < len(thresh_iter) else len(body)
            seg = body[seg_start:seg_end]
            modality_name = "vision" if modality_kind == "vis" else "text"
            acc1_m = re.search(rf"tactile_{modality_name}_acc1:\s+([\d.]+)%", seg)
            acc5_m = re.search(rf"tactile_{modality_name}_acc5:\s+([\d.]+)%", seg)
            if not (acc1_m or acc5_m):
                continue
            yield {
                "jobid": jobid,
                "experiment": experiment,
                "multipos": multipos,
                "eval_dataset": ds,
                "modality_pair": f"tac_{modality_kind}",
                "rct_test_csv": rct_test_csv,
                "pool_size": pool_size if pool_size is not None else "",
                "similarity_threshold": thresh,
                "acc1": float(acc1_m.group(1)) if acc1_m else "",
                "acc5": float(acc5_m.group(1)) if acc5_m else "",
                "log_path": os.path.basename(path),
            }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outputs_dir", required=True,
                    help="dir containing slurm-*.out files (paper/outputs/)")
    ap.add_argument("--out_csv", required=True)
    args = ap.parse_args()

    logs = sorted(glob(os.path.join(args.outputs_dir, "slurm-*.out")))
    print(f"Parsing {len(logs)} slurm logs ...")

    fieldnames = [
        "jobid", "experiment", "multipos",
        "eval_dataset", "modality_pair",
        "rct_test_csv", "pool_size",
        "similarity_threshold", "acc1", "acc5",
        "log_path",
    ]
    n_rows = 0
    with open(args.out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for log in logs:
            for row in parse_log(log):
                w.writerow(row)
                n_rows += 1

    print(f"  wrote {n_rows} eval rows -> {args.out_csv}")


if __name__ == "__main__":
    main()
