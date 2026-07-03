"""Audit trajectory-level leakage in published TVL/HCT/SSVTP train/test splits.

Goal: quantify how often a TEST frame's trajectory has frames in TRAIN —
i.e. the test "trajectory" was split across train and test.

HCT trajectory id = first path segment, e.g. '0-1702507215.615537' (idx-timestamp).
HCT frame metadata = `<step>-<delta_time>.jpg` within the trajectory folder.
SSVTP = one independent frame per row, no trajectory concept (caveat noted).

Source splits (in-contact frames only, verified):
  ssvtp/{train,test}.csv     :  4599 / 46
  hct/data{1,2,3}/{train,test}.csv  : 38605 / 356 (total)

Outputs:
  paper/outputs/tables/tvl_leakage_audit.md
"""
import argparse
import csv
import os
import re
from collections import defaultdict


_HCT_TRAJ = re.compile(r"^([^/]+)/")
_HCT_FRAME = re.compile(r"/(\d+)-([\d.]+)\.jpg$")


def load_csv(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def parse_hct_row(r):
    t = r["tactile"]
    m_traj = _HCT_TRAJ.search(t)
    m_frame = _HCT_FRAME.search(t)
    if not (m_traj and m_frame):
        return None
    return m_traj.group(1), int(m_frame.group(1)), float(m_frame.group(2))


def audit_hct(train_rows, test_rows, label):
    """Returns dict with leakage metrics for a single HCT subdir or aggregated set."""
    # Build train index: traj -> [(step, delta_t), ...]
    train_by_traj = defaultdict(list)
    train_trajs = set()
    n_train_unparse = 0
    for r in train_rows:
        p = parse_hct_row(r)
        if p is None:
            n_train_unparse += 1
            continue
        traj, step, dt = p
        train_by_traj[traj].append((step, dt))
        train_trajs.add(traj)
    for traj in train_by_traj:
        train_by_traj[traj].sort()  # by step

    # Process test rows
    test_trajs = set()
    n_test = 0
    n_test_unparse = 0
    n_leaked = 0
    step_gaps = []
    time_gaps = []
    for r in test_rows:
        p = parse_hct_row(r)
        if p is None:
            n_test_unparse += 1
            continue
        traj, step, dt = p
        test_trajs.add(traj)
        n_test += 1
        if traj in train_by_traj:
            n_leaked += 1
            # Nearest train-frame in same traj
            train_steps = [s for s, _ in train_by_traj[traj]]
            train_times = [t for _, t in train_by_traj[traj]]
            step_gaps.append(min(abs(s - step) for s in train_steps))
            time_gaps.append(min(abs(t - dt) for t in train_times))

    return {
        "label": label,
        "train_unparseable": n_train_unparse,
        "test_unparseable": n_test_unparse,
        "n_train": len(train_rows),
        "n_test": n_test,
        "n_test_trajs": len(test_trajs),
        "n_train_trajs": len(train_trajs),
        "n_traj_overlap": len(train_trajs & test_trajs),
        "test_trajs_split": len(test_trajs & train_trajs),  # trajs that appear in BOTH train and test
        "test_trajs_clean": len(test_trajs - train_trajs),  # trajs only in test
        "n_leaked_frames": n_leaked,
        "frac_leaked": n_leaked / n_test if n_test else 0,
        "step_gap_median": sorted(step_gaps)[len(step_gaps)//2] if step_gaps else None,
        "step_gap_min": min(step_gaps) if step_gaps else None,
        "step_gap_max": max(step_gaps) if step_gaps else None,
        "time_gap_median_s": sorted(time_gaps)[len(time_gaps)//2] if time_gaps else None,
        "time_gap_min_s": min(time_gaps) if time_gaps else None,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset_dir", default="/path/to/workspace/paper/dataset/TVL-revise/tvl_dataset")
    ap.add_argument("--out_md", required=True)
    args = ap.parse_args()

    # SSVTP
    ssvtp_train = load_csv(os.path.join(args.dataset_dir, "ssvtp/train.csv"))
    ssvtp_test  = load_csv(os.path.join(args.dataset_dir, "ssvtp/test.csv"))
    ssvtp_info = {
        "n_train": len(ssvtp_train),
        "n_test":  len(ssvtp_test),
    }

    # HCT per-subdir
    hct_per = {}
    hct_all_train = []
    hct_all_test = []
    for sub in ["data1", "data2", "data3"]:
        d = os.path.join(args.dataset_dir, "hct", sub)
        tr = load_csv(os.path.join(d, "train.csv"))
        te = load_csv(os.path.join(d, "test.csv"))
        # Prefix tactile with subdir so trajectory ids don't collide across subdirs
        for r in tr:
            r["tactile"] = f"{sub}/{r['tactile']}"
        for r in te:
            r["tactile"] = f"{sub}/{r['tactile']}"
        # _HCT_TRAJ pattern grabs first segment; with prefix it'll be `data1` not the real traj
        # → adjust: use 2nd segment for prefixed paths
        hct_per[sub] = audit_hct_prefixed(tr, te, sub)
        hct_all_train.extend(tr)
        hct_all_test.extend(te)
    hct_total = audit_hct_prefixed(hct_all_train, hct_all_test, "HCT (data1+2+3)")

    lines = []
    lines.append("# Trajectory-leakage audit of published TVL / HCT / SSVTP splits\n")
    lines.append("**Question**: in the train/test splits that ship with TVL/HCT, "
                 "what fraction of TEST frames belong to a trajectory whose OTHER frames are in TRAIN?\n")
    lines.append("**Trajectory definition (HCT)**: first path segment `<idx>-<timestamp>` "
                 "(folder name = one contact/slide session). Frame metadata = `<step>-<delta_t>.jpg`.\n")
    lines.append("**Frame filter**: HCT csvs contain only in-contact frames (verified: 38961/38961 == contact.json subset). "
                 "Numbers below are NOT inflated by approach/leave empty frames.\n")
    lines.append("**SSVTP**: each row = independent (vision, tactile) frame; no trajectory structure in the csv. "
                 "Marked 'N/A — no trajectory concept' below.\n")

    lines.append("## Main table — TVL benchmark trajectory leakage\n")
    lines.append("| dataset | #train frames | #test frames | #test trajs | trajs split (train ∩ test) | % test frames in a split traj | nearest train-step gap (median / min) | nearest train-time gap (median, sec) |")
    lines.append("|---|---|---|---|---|---|---|---|")

    # SSVTP row
    lines.append(f"| SSVTP | {ssvtp_info['n_train']} | {ssvtp_info['n_test']} | "
                 f"N/A | N/A | **N/A — no trajectory concept** | — | — |")

    # HCT aggregate row
    h = hct_total
    time_med_s = f"{h['time_gap_median_s']:.4f}s" if h['time_gap_median_s'] is not None else "—"
    lines.append(
        f"| **HCT (data1+2+3)** | {h['n_train']} | {h['n_test']} | {h['n_test_trajs']} | "
        f"**{h['test_trajs_split']}** ({h['test_trajs_split']/h['n_test_trajs']*100:.1f}% of test trajs) | "
        f"**{h['frac_leaked']*100:.1f}%** ({h['n_leaked_frames']}/{h['n_test']}) | "
        f"{h['step_gap_median']} / {h['step_gap_min']} | {time_med_s} |"
    )

    # TVL = SSVTP + HCT
    n_tvl_train = ssvtp_info['n_train'] + h['n_train']
    n_tvl_test = ssvtp_info['n_test'] + h['n_test']
    tvl_leaked = h['n_leaked_frames']
    lines.append(
        f"| **TVL (SSVTP+HCT)** | {n_tvl_train} | {n_tvl_test} | {h['n_test_trajs']} (HCT only) | "
        f"{h['test_trajs_split']} | "
        f"**{tvl_leaked/n_tvl_test*100:.1f}%** ({tvl_leaked}/{n_tvl_test}) | "
        f"{h['step_gap_median']} / {h['step_gap_min']} | {time_med_s} |"
    )

    lines.append("\n*Interpretation of \"nearest gap\"*: for each leaked test frame, "
                 "the smallest `|step_train − step_test|` (frame-index distance) and "
                 "`|delta_t_train − delta_t_test|` (seconds, time since trajectory start) "
                 "among same-trajectory train frames. Median over all leaked test frames.\n")

    # ====== Appendix: per-subdir breakdown ======
    lines.append("\n## Appendix — per-subdir breakdown (data1 / data2 / data3)\n")
    lines.append("| subdir | #train | #test | #test trajs | trajs split | % test frames split | step gap (med/min/max) | time gap median (s) |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for sub in ["data1", "data2", "data3"]:
        h = hct_per[sub]
        time_med = f"{h['time_gap_median_s']:.4f}" if h['time_gap_median_s'] is not None else "—"
        lines.append(f"| {sub} | {h['n_train']} | {h['n_test']} | {h['n_test_trajs']} | "
                     f"{h['test_trajs_split']} | **{h['frac_leaked']*100:.1f}%** | "
                     f"{h['step_gap_median']} / {h['step_gap_min']} / {h['step_gap_max']} | "
                     f"{time_med} |")

    # ====== Conclusion ======
    lines.append("\n## One-sentence conclusion\n")
    leak_pct = hct_total['frac_leaked'] * 100
    if leak_pct > 80:
        verdict = (f"**{leak_pct:.1f}% of HCT test frames come from trajectories that are also in train** — "
                   "the published HCT split is essentially a random-frame split disguised as a "
                   "train/test split, with median nearest-train-frame distance of "
                   f"{hct_total['step_gap_median']} steps "
                   f"(≈{hct_total['time_gap_median_s']*1000:.0f} ms) within the same contact session. "
                   "Retrieval scores on HCT/TVL therefore mostly measure trajectory memorization, "
                   "not material- or scene-level generalization.")
    else:
        verdict = f"HCT shows {leak_pct:.1f}% trajectory leakage. SSVTP has no trajectory structure."
    lines.append(verdict)

    out = "\n".join(lines) + "\n"
    with open(args.out_md, "w") as f:
        f.write(out)
    print(f"wrote {args.out_md}")


def audit_hct_prefixed(train_rows, test_rows, label):
    """Same as audit_hct but expects tactile prefixed with subdir like 'data1/0-XXXX/tactile/...'."""
    _TRAJ_PFX = re.compile(r"^[^/]+/([^/]+)/")  # data1/0-XXX/... -> 0-XXX
    _FRAME = re.compile(r"/(\d+)-([\d.]+)\.jpg$")

    def parse(r):
        t = r["tactile"]
        m_traj = _TRAJ_PFX.search(t)
        m_frame = _FRAME.search(t)
        if not (m_traj and m_frame):
            return None
        # Make trajectory id globally unique by prefixing with subdir
        subdir = t.split("/", 1)[0]
        return f"{subdir}/{m_traj.group(1)}", int(m_frame.group(1)), float(m_frame.group(2))

    train_by_traj = defaultdict(list)
    train_trajs = set()
    n_train_unparse = 0
    for r in train_rows:
        p = parse(r)
        if p is None:
            n_train_unparse += 1
            continue
        traj, step, dt = p
        train_by_traj[traj].append((step, dt))
        train_trajs.add(traj)
    for traj in train_by_traj:
        train_by_traj[traj].sort()

    test_trajs = set()
    n_test = 0
    n_test_unparse = 0
    n_leaked = 0
    step_gaps = []
    time_gaps = []
    for r in test_rows:
        p = parse(r)
        if p is None:
            n_test_unparse += 1
            continue
        traj, step, dt = p
        test_trajs.add(traj)
        n_test += 1
        if traj in train_by_traj:
            n_leaked += 1
            train_steps = [s for s, _ in train_by_traj[traj]]
            train_times = [t for _, t in train_by_traj[traj]]
            step_gaps.append(min(abs(s - step) for s in train_steps))
            time_gaps.append(min(abs(t - dt) for t in train_times))

    return {
        "label": label,
        "train_unparseable": n_train_unparse,
        "test_unparseable": n_test_unparse,
        "n_train": len(train_rows),
        "n_test": n_test,
        "n_test_trajs": len(test_trajs),
        "n_train_trajs": len(train_trajs),
        "n_traj_overlap": len(train_trajs & test_trajs),
        "test_trajs_split": len(test_trajs & train_trajs),
        "test_trajs_clean": len(test_trajs - train_trajs),
        "n_leaked_frames": n_leaked,
        "frac_leaked": n_leaked / n_test if n_test else 0,
        "step_gap_median": sorted(step_gaps)[len(step_gaps)//2] if step_gaps else None,
        "step_gap_min": min(step_gaps) if step_gaps else None,
        "step_gap_max": max(step_gaps) if step_gaps else None,
        "time_gap_median_s": sorted(time_gaps)[len(time_gaps)//2] if time_gaps else None,
        "time_gap_min_s": min(time_gaps) if time_gaps else None,
    }


if __name__ == "__main__":
    main()
