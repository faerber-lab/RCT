"""Two diagnostic checks for the "depth-resolved tactile signature" hypothesis.

Given any trained ckpt + RCT test csv, measure whether the model's tactile
features actually encode useful depth-evolution information per trajectory,
and whether trajectory-level mean-pooled retrieval outperforms frame-level.

OUTPUT: a single JSON with two sections.

  check1_depth_signal — per-(material, position, sensor) trajectory, compute
    the feature-vector spread along the depth axis. Aggregate by top_category
    (from material_categories.json). High spread for textured materials and
    low spread for smooth ones would support the hypothesis.

  check2_retrieval_comparison — frame-level vs trajectory-level retrieval
    accuracy. Trajectory-level uses mean-pooled tactile features; ground
    truth is "same material" (multi-positive). If trajectory-level is much
    better than frame-level, that's evidence the model averages out useful
    structure when forced into per-frame contrastive learning.

USAGE:
    cd paper/code/tvl/tvl_enc
    python -m tools.diagnose_rct_depth_signal \\
        --checkpoint_path /paper/outputs/<run>/<log_name>/checkpoint-acc1.pth \\
        --datasets_dir /paper/dataset/TVL-revise/tvl_dataset \\
        --rct_test_csv test_random1pct_union_deep5.csv \\
        --material_categories_json /paper/dataset/.../rct/material_categories.json \\
        --tactile_model vit_base_patch16_224 \\
        --output_json /paper/outputs/diagnostics/<run>_<csv>.json
"""
import argparse
import json
import os
import re
import sys
from collections import defaultdict

import numpy as np
import torch
from torch.utils.data import DataLoader

import tacvis
from tvl_enc.tvl import TVL, ModalityType


TAC_PATH_RE = re.compile(
    r"material_(\d+)/tactile_data/position_(\d+)/sensor_(\d+)/contact_frames/depth_(\d+\.\d+)\.png"
)


def parse_meta(tactile_path):
    m = TAC_PATH_RE.search(tactile_path)
    if not m:
        return None
    return {
        "mat":    m.group(1),
        "pos":    m.group(2),
        "sensor": m.group(3),
        "depth":  float(m.group(4)),
    }


def load_categories(json_path):
    """material_id (6 or 7 digit) -> top_category."""
    with open(json_path) as f:
        catalog = json.load(f)
    mp = {}
    for entry in catalog:
        for k in ("id", "id_short"):
            if entry.get(k):
                mp[entry[k]] = entry.get("top_category", "Unknown")
    return mp


def material_to_category(mat_id, mp):
    for cand in (mat_id, mat_id.zfill(7), mat_id.lstrip("0"), mat_id.lstrip("0").zfill(6)):
        if cand in mp:
            return mp[cand]
    return "Unknown"


@torch.no_grad()
def extract_features(model, dataset, batch_size, device):
    """Iterate dataset, return (tactile, vision, text) feature stacks + metadata."""
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=4)
    tac_chunks, vis_chunks, txt_chunks = [], [], []

    for batch in loader:
        samples = {}
        for k, v in batch.items():
            if isinstance(v, list):
                v = v[0]
            samples[k] = v.to(device, non_blocking=True).squeeze()
            # if batch has dim collapsed to 0d for batch_size=1 edge case, restore
            if samples[k].dim() == 3 and k in ("vision", "tactile"):
                samples[k] = samples[k].unsqueeze(0)
            if samples[k].dim() == 1 and k == "text":
                samples[k] = samples[k].unsqueeze(0)

        with torch.cuda.amp.autocast():
            out = model(samples)

        tac_chunks.append(out[ModalityType.TACTILE].float().cpu())
        if ModalityType.VISION in out:
            vis_chunks.append(out[ModalityType.VISION].float().cpu())
        if ModalityType.TEXT in out:
            txt_chunks.append(out[ModalityType.TEXT].float().cpu())

    tac = torch.cat(tac_chunks, 0)
    vis = torch.cat(vis_chunks, 0) if vis_chunks else None
    txt = torch.cat(txt_chunks, 0) if txt_chunks else None

    # Parse metadata from paths in dataset.paths['tactile'] (order matches loader, shuffle=False)
    metas = [parse_meta(p) for p in dataset.paths["tactile"]]
    assert len(metas) == tac.shape[0], f"path len {len(metas)} != feat len {tac.shape[0]}"
    return tac, vis, txt, metas


def check1_depth_spread(tac_feats, metas, mat_to_cat):
    """Per (mat, pos, sensor) trajectory, compute tactile-feature spread along depth."""
    traj_idx = defaultdict(list)
    for i, meta in enumerate(metas):
        if meta is None:
            continue
        traj_idx[(meta["mat"], meta["pos"], meta["sensor"])].append(i)

    per_traj = []
    for key, idxs in traj_idx.items():
        if len(idxs) < 2:
            continue
        idxs_sorted = sorted(idxs, key=lambda i: metas[i]["depth"])
        feats = tac_feats[idxs_sorted]               # (n_depth, D)
        feat_mean = feats.mean(dim=0)
        spread = torch.norm(feats - feat_mean, dim=1).mean().item()
        diffs = torch.norm(feats[1:] - feats[:-1], dim=1).mean().item()
        per_traj.append({
            "mat": key[0], "pos": key[1], "sensor": key[2],
            "n_depths": len(idxs),
            "depth_range": [metas[idxs_sorted[0]]["depth"], metas[idxs_sorted[-1]]["depth"]],
            "spread_from_mean": spread,
            "mean_consec_diff": diffs,
            "category": material_to_category(key[0], mat_to_cat),
        })

    # Aggregate by top_category
    by_cat = defaultdict(list)
    for r in per_traj:
        by_cat[r["category"]].append(r["spread_from_mean"])

    cat_summary = {
        cat: {
            "n_trajectories":  len(vals),
            "mean_spread":     float(np.mean(vals)),
            "median_spread":   float(np.median(vals)),
            "std_spread":      float(np.std(vals)),
        }
        for cat, vals in by_cat.items()
    }

    # Per-material top/bottom by spread (for hero-example selection)
    by_mat = defaultdict(list)
    for r in per_traj:
        by_mat[r["mat"]].append(r["spread_from_mean"])
    mat_avg = sorted(
        [{"mat": m, "mean_spread": float(np.mean(v)), "n_traj": len(v),
          "category": material_to_category(m, mat_to_cat)}
         for m, v in by_mat.items()],
        key=lambda x: x["mean_spread"], reverse=True,
    )

    return {
        "by_category":          cat_summary,
        "n_trajectories":       len(per_traj),
        "overall_mean_spread":  float(np.mean([r["spread_from_mean"] for r in per_traj])),
        "overall_median_spread": float(np.median([r["spread_from_mean"] for r in per_traj])),
        "top10_materials_by_spread":    mat_avg[:10],
        "bottom10_materials_by_spread": mat_avg[-10:],
    }


def topk_acc(affinity, row_labels, col_labels, k):
    """Top-k accuracy with multi-positive: row i correct if any of its top-k cols has same label."""
    topk = affinity.topk(min(k, affinity.shape[1]), dim=1).indices  # (N, k)
    correct = 0
    for i in range(affinity.shape[0]):
        if any(col_labels[topk[i, j].item()] == row_labels[i] for j in range(topk.shape[1])):
            correct += 1
    return correct / affinity.shape[0] * 100


def check2_retrieval_comparison(tac_feats, vis_feats, txt_feats, metas, max_frames=6000):
    """Frame-level vs trajectory-level (mean-pool) retrieval, both with multi-positive."""
    N = tac_feats.shape[0]

    # ---- frame-level ----
    if N > max_frames:
        rng = np.random.RandomState(42)
        sub = rng.choice(N, max_frames, replace=False)
        f_tac, f_vis = tac_feats[sub], vis_feats[sub]
        f_metas = [metas[i] for i in sub]
    else:
        f_tac, f_vis = tac_feats, vis_feats
        f_metas = metas
    frame_mats = [(m["mat"] if m else None) for m in f_metas]

    aff_f = f_tac @ f_vis.T

    # Strict diagonal (current TVL eval semantics)
    strict_correct = int((aff_f.argmax(dim=1) == torch.arange(len(f_tac))).sum().item())
    acc1_strict = strict_correct / len(f_tac) * 100

    # Multi-positive (same material counts)
    acc1_multi_frame = topk_acc(aff_f, frame_mats, frame_mats, k=1)
    acc5_multi_frame = topk_acc(aff_f, frame_mats, frame_mats, k=5)

    # ---- trajectory-level ----
    traj_idx = defaultdict(list)
    for i, meta in enumerate(metas):
        if meta is None:
            continue
        traj_idx[(meta["mat"], meta["pos"], meta["sensor"])].append(i)
    traj_keys = list(traj_idx.keys())
    traj_mats = [k[0] for k in traj_keys]

    T_tac = torch.stack([tac_feats[traj_idx[k]].mean(dim=0) for k in traj_keys])
    T_tac = T_tac / (T_tac.norm(dim=1, keepdim=True) + 1e-9)
    T_vis = torch.stack([vis_feats[traj_idx[k][0]] for k in traj_keys])
    T_txt = torch.stack([txt_feats[traj_idx[k][0]] for k in traj_keys]) if txt_feats is not None else None

    aff_tv = T_tac @ T_vis.T
    acc1_traj_tv = topk_acc(aff_tv, traj_mats, traj_mats, k=1)
    acc5_traj_tv = topk_acc(aff_tv, traj_mats, traj_mats, k=5)

    out = {
        "frame_level_tac_to_vis": {
            "acc1_strict_diagonal":           acc1_strict,
            "acc1_multi_positive_material":   acc1_multi_frame,
            "acc5_multi_positive_material":   acc5_multi_frame,
            "n_samples_evaluated":            len(f_tac),
            "note": "strict diagonal is TVL's default semantic; multi-positive treats same-material as positive",
        },
        "trajectory_level_tac_to_vis": {
            "acc1_multi_positive_material": acc1_traj_tv,
            "acc5_multi_positive_material": acc5_traj_tv,
            "n_trajectories":               len(traj_keys),
            "note": "trajectory = mean-pool of all frames in (mat, pos, sensor)",
        },
    }

    if T_txt is not None:
        aff_tt = T_tac @ T_txt.T
        out["trajectory_level_tac_to_text"] = {
            "acc1_multi_positive_material": topk_acc(aff_tt, traj_mats, traj_mats, k=1),
            "acc5_multi_positive_material": topk_acc(aff_tt, traj_mats, traj_mats, k=5),
            "n_trajectories":               len(traj_keys),
        }

    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint_path", required=True)
    ap.add_argument("--datasets_dir", required=True)
    ap.add_argument("--rct_test_csv", required=True)
    ap.add_argument("--material_categories_json", required=True)
    ap.add_argument("--tactile_model", default="vit_base_patch16_224")
    ap.add_argument("--common_latent_dim", type=int, default=None)
    ap.add_argument("--batch_size", type=int, default=128)
    ap.add_argument("--output_json", required=True)
    args = ap.parse_args()

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    print(f"device: {device}")

    print(f"loading model + ckpt: {args.checkpoint_path}")
    modality_types = [ModalityType.VISION, ModalityType.TACTILE, ModalityType.TEXT]
    model = TVL(active_modalities=modality_types, tactile_model=args.tactile_model,
                common_latent_dim=args.common_latent_dim).to(device).eval()
    ckpt = torch.load(args.checkpoint_path, map_location="cpu", weights_only=False)
    missing, unexpected = model.load_state_dict(ckpt["model"], strict=False)
    print(f"  loaded; missing={len(missing)}, unexpected={len(unexpected)}")

    rct_root = os.path.join(args.datasets_dir, "rct")
    print(f"loading RCTDataset from {rct_root} / {args.rct_test_csv}")
    ds = tacvis.RCTDataset(
        root_dir=[rct_root],
        split="test",
        transform_rgb=tacvis.RGB_PREPROCESS,
        transform_tac=tacvis.TAC_PREPROCESS,
        modality_types=modality_types,
        shuffle_text=False,
        replace_synonyms=False,
        csv_filename=args.rct_test_csv,
    )
    print(f"  {len(ds)} samples")

    print("extracting features...")
    tac, vis, txt, metas = extract_features(model, ds, args.batch_size, device)
    print(f"  tactile {tuple(tac.shape)}, vision {tuple(vis.shape) if vis is not None else None}, "
          f"text {tuple(txt.shape) if txt is not None else None}")

    print("loading material categories...")
    mat_to_cat = load_categories(args.material_categories_json)
    print(f"  {len(set(mat_to_cat.values()))} top categories covering {len(mat_to_cat)} id forms")

    print("\n=== Check 1: depth-axis feature spread per trajectory ===")
    check1 = check1_depth_spread(tac, metas, mat_to_cat)
    print(f"  trajectories analyzed:    {check1['n_trajectories']}")
    print(f"  overall mean spread:      {check1['overall_mean_spread']:.4f}")
    print(f"  by category:")
    for cat, s in sorted(check1["by_category"].items(), key=lambda x: -x[1]["mean_spread"]):
        print(f"    {cat:24s}  n={s['n_trajectories']:>4}  mean={s['mean_spread']:.4f}  median={s['median_spread']:.4f}")

    print("\n=== Check 2: frame vs trajectory retrieval ===")
    check2 = check2_retrieval_comparison(tac, vis, txt, metas)
    f = check2["frame_level_tac_to_vis"]
    t = check2["trajectory_level_tac_to_vis"]
    print(f"  frame-level tac->vis  (n={f['n_samples_evaluated']}):")
    print(f"    strict diagonal acc1:        {f['acc1_strict_diagonal']:.2f}%")
    print(f"    multi-positive acc1:         {f['acc1_multi_positive_material']:.2f}%")
    print(f"  trajectory-level tac->vis  (n={t['n_trajectories']}):")
    print(f"    multi-positive acc1:         {t['acc1_multi_positive_material']:.2f}%")
    print(f"    multi-positive acc5:         {t['acc5_multi_positive_material']:.2f}%")
    if "trajectory_level_tac_to_text" in check2:
        tt = check2["trajectory_level_tac_to_text"]
        print(f"  trajectory-level tac->text  (n={tt['n_trajectories']}):")
        print(f"    multi-positive acc1:         {tt['acc1_multi_positive_material']:.2f}%")

    result = {
        "ckpt":                         args.checkpoint_path,
        "rct_test_csv":                 args.rct_test_csv,
        "n_samples":                    int(tac.shape[0]),
        "n_unique_materials":           len({m["mat"] for m in metas if m}),
        "check1_depth_signal":          check1,
        "check2_retrieval_comparison":  check2,
    }
    os.makedirs(os.path.dirname(args.output_json), exist_ok=True)
    with open(args.output_json, "w") as f:
        json.dump(result, f, indent=2)
    print(f"\nwrote {args.output_json}")


if __name__ == "__main__":
    main()
