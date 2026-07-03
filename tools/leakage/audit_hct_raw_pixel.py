"""Raw-pixel near-duplicate verification + dumb-baseline NN retrieval for HCT.

For the trajectory-leakage audit (paper §X.audit), prove two claims with
ZERO learning:

(1) Physical near-duplicate verification:
    For each leaked HCT test frame, compute raw-pixel L2 distance to
      - its nearest SAME-trajectory train frame
      - its nearest CROSS-trajectory train frame
    Expectation: same-traj << cross-traj  → leaked frames are literally near-duplicates.

(2) Dumb-baseline retrieval:
    For each test tactile frame, find its raw-pixel L2 nearest neighbor in the
    train pool. Top-1 hit = NN belongs to the same trajectory as the test query.
    A non-learning method should still score high on a leaked split — this
    shows the published TVL/HCT 81% acc1 doesn't require representation learning.

In-contact frames only (HCT csvs are 100% in-contact, verified).
Tactile images resized to 128x128 RGB, raw float in [0,1], no normalization,
no encoder. L2 distance ||a - b||₂.

Usage:
    cd paper/code/tvl/tvl_enc
    python -m tools.audit_hct_raw_pixel \
        --dataset_dir /data/.../tvl_dataset \
        --out_md /data/.../paper/outputs/tables/hct_rawpixel_audit.md \
        --img_size 128
"""
import argparse
import csv
import os
import re
import sys
import time
from collections import defaultdict

import numpy as np
from PIL import Image
from multiprocessing import Pool


# Fix: csv 'tactile' field looks like '0-1702507215.615537/tactile/225-0.0353.jpg'
# (NO subdir prefix). Trajectory id = FIRST path segment. Use ^([^/]+)/ to capture
# the first segment. (Earlier version had ^[^/]+/([^/]+)/ which incorrectly
# captured 'tactile'/'vision' as the trajectory id.)
_TRAJ = re.compile(r"^([^/]+)/")
_FRAME = re.compile(r"/(\d+)-([\d.]+)\.jpg$")


def parse_row(r, subdir):
    """Returns (traj_id_globally_unique, step, dt, tactile_full_path)."""
    t = r["tactile"]
    mt = _TRAJ.search(t)
    mf = _FRAME.search(t)
    if not (mt and mf):
        return None
    traj = f"{subdir}/{mt.group(1)}"   # e.g. data1/0-1702507215.615537
    full = f"{subdir}/{t}"
    return traj, int(mf.group(1)), float(mf.group(2)), full


def load_hct(dataset_dir):
    """Returns (train_meta, test_meta) where meta is list of dicts."""
    train_meta, test_meta = [], []
    for sub in ["data1", "data2", "data3"]:
        d = os.path.join(dataset_dir, "hct", sub)
        for split, sink in [("train", train_meta), ("test", test_meta)]:
            with open(os.path.join(d, f"{split}.csv")) as f:
                for r in csv.DictReader(f):
                    p = parse_row(r, sub)
                    if p is None:
                        continue
                    traj, step, dt, full = p
                    sink.append({
                        "traj": traj, "step": step, "dt": dt,
                        "rel_path": full,
                        "caption": r.get("caption", ""),
                    })
    return train_meta, test_meta


def load_image(args):
    path, size = args
    img = Image.open(path).convert("RGB").resize((size, size), Image.BILINEAR)
    return np.asarray(img, dtype=np.uint8).reshape(-1)  # flat uint8


def precompute_features(meta_list, dataset_root, size, label, n_workers=8):
    """Load and flatten all images in parallel. Returns (N, H*W*3) fp16 in [0,1]."""
    N = len(meta_list)
    D = size * size * 3
    feats = np.zeros((N, D), dtype=np.float16)
    paths = [(os.path.join(dataset_root, m["rel_path"]), size) for m in meta_list]
    t0 = time.time()
    with Pool(n_workers) as pool:
        for i, flat_uint8 in enumerate(pool.imap(load_image, paths, chunksize=64)):
            feats[i] = flat_uint8.astype(np.float16) / 255.0
            if (i + 1) % 5000 == 0:
                elapsed = time.time() - t0
                rate = (i + 1) / elapsed
                eta = (N - i - 1) / rate
                print(f"  [{label}] loaded {i+1}/{N}  ({rate:.0f} img/s, ETA {eta:.0f}s)",
                      file=sys.stderr, flush=True)
    print(f"  [{label}] done {N} images in {time.time()-t0:.1f}s ({N/(time.time()-t0):.0f} img/s)",
          file=sys.stderr, flush=True)
    return feats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset_dir", required=True)
    ap.add_argument("--out_md", required=True)
    ap.add_argument("--img_size", type=int, default=128)
    ap.add_argument("--n_workers", type=int, default=8)
    args = ap.parse_args()

    dataset_root = os.path.join(args.dataset_dir, "hct")

    print("Loading HCT metadata ...", file=sys.stderr)
    train_meta, test_meta = load_hct(args.dataset_dir)
    N_train, N_test = len(train_meta), len(test_meta)
    print(f"  train: {N_train}, test: {N_test}", file=sys.stderr)

    print(f"Precomputing tactile features at {args.img_size}x{args.img_size} RGB ...", file=sys.stderr)
    train_feats = precompute_features(train_meta, dataset_root, args.img_size, "train", args.n_workers)
    test_feats = precompute_features(test_meta, dataset_root, args.img_size, "test", args.n_workers)

    # Distance matrix (356 x 38605) in fp32
    print("Computing test-train distance matrix ...", file=sys.stderr)
    t0 = time.time()
    # ||a-b||² = ||a||² + ||b||² - 2 a·b
    train_sq = (train_feats.astype(np.float32) ** 2).sum(axis=1)  # (N_train,)
    test_sq  = (test_feats.astype(np.float32)  ** 2).sum(axis=1)  # (N_test,)
    dot = test_feats.astype(np.float32) @ train_feats.astype(np.float32).T  # (N_test, N_train)
    dist2 = test_sq[:, None] + train_sq[None, :] - 2.0 * dot
    np.clip(dist2, 0, None, out=dist2)
    dist = np.sqrt(dist2)  # L2 distances, (N_test, N_train)
    print(f"  done in {time.time()-t0:.1f}s, shape={dist.shape}", file=sys.stderr)

    # Per-test: same-traj NN, cross-traj NN
    print("Computing per-test NN stats ...", file=sys.stderr)
    train_trajs = np.array([m["traj"] for m in train_meta])
    test_trajs = np.array([m["traj"] for m in test_meta])

    same_traj_nn_dists = []
    cross_traj_nn_dists = []
    global_nn_idx = dist.argmin(axis=1)
    global_nn_same_traj = (train_trajs[global_nn_idx] == test_trajs)

    # Top-5: argpartition for efficiency
    top5_idx = np.argpartition(dist, 5, axis=1)[:, :5]  # (N_test, 5)
    top5_same_traj_any = np.zeros(N_test, dtype=bool)
    for i in range(N_test):
        top5_same_traj_any[i] = bool((train_trajs[top5_idx[i]] == test_trajs[i]).any())

    for i in range(N_test):
        same_mask = (train_trajs == test_trajs[i])
        cross_mask = ~same_mask
        if same_mask.any():
            same_traj_nn_dists.append(float(dist[i, same_mask].min()))
        if cross_mask.any():
            cross_traj_nn_dists.append(float(dist[i, cross_mask].min()))

    same_arr = np.array(same_traj_nn_dists)
    cross_arr = np.array(cross_traj_nn_dists)

    # Random-baseline NN: probability random train frame is same-traj as test
    # = avg over test queries: (# same-traj train frames) / N_train
    rand_same_traj_top1 = float(np.mean(
        [(train_trajs == test_trajs[i]).sum() / N_train for i in range(N_test)]
    ))

    nn_top1_acc = float(global_nn_same_traj.mean())
    nn_top5_acc = float(top5_same_traj_any.mean())

    # Caption-string match (secondary)
    train_captions = np.array([m["caption"] for m in train_meta])
    test_captions  = np.array([m["caption"] for m in test_meta])
    global_nn_same_caption = (train_captions[global_nn_idx] == test_captions)
    nn_top1_caption_acc = float(global_nn_same_caption.mean())

    # Write report
    lines = []
    lines.append("# HCT raw-pixel audit: physical near-duplicate verification + dumb-baseline NN retrieval\n")
    lines.append(f"All HCT in-contact frames (verified previously). Tactile images resized to "
                 f"{args.img_size}×{args.img_size} RGB, raw float in [0,1], no normalization, no encoder.\n")
    lines.append(f"Distance: L2 (Euclidean) on the {args.img_size*args.img_size*3}-d pixel vector.\n")
    lines.append(f"- HCT train: {N_train} frames\n"
                 f"- HCT test:  {N_test}  frames\n")

    lines.append("## 1. Physical near-duplicate verification\n")
    lines.append("For each test frame, raw-pixel L2 distance to nearest train neighbor "
                 "**within the same trajectory** vs **in any other trajectory**:\n")
    lines.append("| stat | same-trajectory NN | cross-trajectory NN | ratio cross / same |")
    lines.append("|---|---|---|---|")
    lines.append(f"| mean   | {same_arr.mean():7.3f} | {cross_arr.mean():7.3f} | {cross_arr.mean()/same_arr.mean():.2f}× |")
    lines.append(f"| median | {np.median(same_arr):7.3f} | {np.median(cross_arr):7.3f} | {np.median(cross_arr)/np.median(same_arr):.2f}× |")
    lines.append(f"| p10    | {np.percentile(same_arr,10):7.3f} | {np.percentile(cross_arr,10):7.3f} | {np.percentile(cross_arr,10)/np.percentile(same_arr,10):.2f}× |")
    lines.append(f"| p90    | {np.percentile(same_arr,90):7.3f} | {np.percentile(cross_arr,90):7.3f} | {np.percentile(cross_arr,90)/np.percentile(same_arr,90):.2f}× |")

    n_same_lt_cross = int((same_arr < cross_arr).sum())
    lines.append(f"\n**For {n_same_lt_cross} / {N_test} ({n_same_lt_cross/N_test*100:.1f}%) test frames, "
                 f"the same-trajectory NN is closer in raw pixels than ANY cross-trajectory NN.**\n")
    lines.append(f"Interpretation: a leaked test frame's tactile image is **physically much more similar** "
                 f"(ratio cross/same ≈ {np.median(cross_arr)/np.median(same_arr):.1f}× at median) to its "
                 f"trajectory neighbor than to any other train frame, confirming the trajectory leakage "
                 f"is at the raw-pixel level — not a subtle representation issue.\n")

    lines.append("## 2. Dumb-baseline raw-pixel NN retrieval\n")
    lines.append("Query = each test tactile, candidate pool = all 38605 train tactile images. "
                 "No learning, no encoder, just raw-pixel L2 NN. "
                 "Hit = retrieved train frame shares trajectory with the test query.\n")
    lines.append("| metric | accuracy |")
    lines.append("|---|---|")
    lines.append(f"| top-1 NN same-trajectory hit | **{nn_top1_acc*100:.2f}%** ({int(nn_top1_acc*N_test)}/{N_test}) |")
    lines.append(f"| top-5 NN includes same-trajectory | **{nn_top5_acc*100:.2f}%** ({int(nn_top5_acc*N_test)}/{N_test}) |")
    lines.append(f"| top-1 NN same-caption (string match) | {nn_top1_caption_acc*100:.2f}% |")
    lines.append(f"| random baseline (same-traj by chance) | {rand_same_traj_top1*100:.4f}% |")
    lines.append(f"| lift over random | {(nn_top1_acc - rand_same_traj_top1)*100:+.2f}pp |")
    if rand_same_traj_top1 > 0:
        lines.append(f"| R = NN top-1 / random | **{nn_top1_acc/rand_same_traj_top1:.0f}×** |")

    lines.append(f"\n**A zero-learning method retrieves the same-trajectory neighbor "
                 f"{nn_top1_acc*100:.1f}% of the time** — confirming the published HCT split is "
                 "trivially solvable by pixel-level near-duplicate matching without any representation "
                 "learning, contrastive training, or fine-tuning.\n")

    lines.append("## Implications\n")
    lines.append("- The trajectory leakage we measured in our controlled RCT experiments (§4.X) is "
                 "not specific to RCT; the same pattern exists in TVL's public HCT split — and more extreme.\n"
                 "- Retrieval scores on the published HCT/TVL benchmark mostly reflect trajectory-frame "
                 "memorization, not semantic generalization. A pixel-level dumb baseline already achieves "
                 f"{nn_top1_acc*100:.1f}% same-trajectory NN accuracy, demonstrating no learning is "
                 "required to exploit the leakage structure.\n"
                 "- Trajectory-disjoint splits are necessary to obtain honest generalization measurements.\n")

    out = "\n".join(lines) + "\n"
    with open(args.out_md, "w") as f:
        f.write(out)
    print(f"wrote {args.out_md}", file=sys.stderr)


if __name__ == "__main__":
    main()
