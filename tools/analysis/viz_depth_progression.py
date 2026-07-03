"""Depth-progression visualization: hero figure for the RCT paper.

For each given material, lay out:
   [material_photo (square center-crop)] | [DIGIT@depth_shallow ... DIGIT@depth_deep]

This is the "shallow touch shows isolated points → deep touch shows full pattern"
story figure. No model, no training — just a clear visualization of the raw
data structure.

Smaller depth value = DIGIT pressed deeper. We sort ASCENDING so columns go
from shallow (right) to deep (left)... actually we order LEFT-TO-RIGHT as
shallow → deep so the eye scans the natural progression. Depth labels are
shown above each frame.

USAGE:
    python -m tools.viz_depth_progression \\
        --rct_root /paper/dataset/.../rct \\
        --materials 0701720 0700000 0710020 \\
        --position 1 --sensor 1 --n_depths 7 \\
        --categories_json /paper/dataset/.../rct/material_categories.json \\
        --output /paper/outputs/figures/depth_progression_hero.png
"""
import argparse
import json
import os
import re
import sys
from glob import glob

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import patches
from PIL import Image


DEPTH_RE = re.compile(r"depth_(\d+\.\d+)\.png")


def subtract_background(contact_img, bg_img, amplify=3.0):
    """Per-pixel difference of contact frame from sensor background, amplified.

    Reveals gel deformation (texture imprint) by removing the static LED
    illumination pattern. Returns a uint8 RGB image suitable for imshow.
    """
    a = np.asarray(contact_img.convert("RGB"), dtype=np.float32)
    b = np.asarray(bg_img.convert("RGB").resize(contact_img.size), dtype=np.float32)
    diff = (a - b) * amplify
    # Map to [0, 255] with zero-diff -> 128 (neutral gray)
    out = np.clip(diff + 128.0, 0, 255).astype(np.uint8)
    return out


def list_depths(traj_dir):
    """Return sorted list of (depth_float, filepath) in trajectory dir, shallow first."""
    out = []
    for f in os.listdir(traj_dir):
        m = DEPTH_RE.fullmatch(f)
        if m:
            out.append((float(m.group(1)), os.path.join(traj_dir, f)))
    # Shallow = larger depth value (DIGIT not pressed in); deep = smaller.
    # Sort descending = shallow-first → left-to-right "shallow → deep" progression.
    return sorted(out, key=lambda x: -x[0])


def pick_evenly(items, n):
    """Pick n items spaced evenly across the list (inclusive of first and last)."""
    if len(items) <= n:
        return items
    idx = [round(i * (len(items) - 1) / (n - 1)) for i in range(n)]
    return [items[i] for i in idx]


def center_square_crop(img):
    """Match TVL's load_vision_data v1 spirit: center-crop a square region."""
    w, h = img.size
    side = min(w, h)
    left = (w - side) // 2
    top = (h - side) // 2
    return img.crop((left, top, left + side, top + side))


def load_categories(json_path):
    if not json_path or not os.path.exists(json_path):
        return {}
    with open(json_path) as f:
        catalog = json.load(f)
    mp = {}
    for entry in catalog:
        for k in ("id", "id_short"):
            if entry.get(k):
                mp[entry[k]] = {
                    "name_en": entry.get("name_en") or "",
                    "name_de": entry.get("name_de") or "",
                    "top": entry.get("top_category") or "",
                }
    return mp


def lookup_category(mat, cats):
    for cand in (mat, mat.zfill(7), mat.lstrip("0"), mat.lstrip("0").zfill(6)):
        if cand in cats:
            return cats[cand]
    return {"name_en": "", "name_de": "", "top": "?"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rct_root", required=True, help="dir containing materials/material_*/")
    ap.add_argument("--materials", required=True, nargs="+", help="material IDs (any zero-padding)")
    ap.add_argument("--position", default="1")
    ap.add_argument("--sensor", default="1")
    ap.add_argument("--n_depths", type=int, default=7)
    ap.add_argument("--categories_json", default=None)
    ap.add_argument("--output", required=True)
    ap.add_argument("--figsize_per_cell", type=float, default=2.0,
                    help="inches per cell in the figure grid")
    ap.add_argument("--bg_subtract", action="store_true",
                    help="subtract per-sensor background to reveal gel deformation")
    ap.add_argument("--bg_amplify", type=float, default=3.0,
                    help="multiplier on (contact - background) when --bg_subtract")
    args = ap.parse_args()

    cats = load_categories(args.categories_json)

    n_rows = len(args.materials)
    n_cols = 1 + args.n_depths  # material photo + N depth frames

    fig, axes = plt.subplots(
        n_rows, n_cols,
        figsize=(n_cols * args.figsize_per_cell, n_rows * args.figsize_per_cell * 1.05),
        squeeze=False,
    )

    for row, mat in enumerate(args.materials):
        # Resolve actual material directory (try both 6/7 digit padding)
        for cand in (mat, mat.zfill(7), mat.lstrip("0")):
            mat_dir = os.path.join(args.rct_root, "materials", f"material_{cand}")
            if os.path.isdir(mat_dir):
                resolved_mat = cand
                break
        else:
            print(f"[warn] material {mat} not found under {args.rct_root}/materials/", file=sys.stderr)
            for ax in axes[row]:
                ax.axis("off")
            continue

        # Column 0: material photo
        photo_candidates = [
            os.path.join(mat_dir, "vision", "material_image.JPG"),
            os.path.join(mat_dir, "vision", "material_image.png"),
        ]
        photo_path = next((p for p in photo_candidates if os.path.exists(p)), None)
        if photo_path:
            img = center_square_crop(Image.open(photo_path).convert("RGB"))
            axes[row][0].imshow(img)
            axes[row][0].set_title("material photo", fontsize=9)

        info = lookup_category(resolved_mat, cats)
        label = f"mat_{resolved_mat}\n{info['top']}"
        if info["name_en"]:
            label += f"\n{info['name_en'][:35]}"
        axes[row][0].set_ylabel(label, fontsize=9, rotation=0, labelpad=60,
                                ha="right", va="center")
        axes[row][0].set_xticks([])
        axes[row][0].set_yticks([])

        # Columns 1..N: depth-progression DIGIT frames
        traj_dir = os.path.join(mat_dir, "tactile_data",
                                f"position_{args.position}",
                                f"sensor_{args.sensor}",
                                "contact_frames")
        if not os.path.isdir(traj_dir):
            print(f"[warn] no trajectory dir: {traj_dir}", file=sys.stderr)
            for c in range(1, n_cols):
                axes[row][c].axis("off")
            continue

        depths = list_depths(traj_dir)
        if not depths:
            print(f"[warn] no depth frames in {traj_dir}", file=sys.stderr)
            for c in range(1, n_cols):
                axes[row][c].axis("off")
            continue

        # Load per-sensor background once (if --bg_subtract)
        bg_img = None
        if args.bg_subtract:
            bg_path = os.path.join(mat_dir, "frame", f"sensor_{args.sensor}.png")
            if os.path.exists(bg_path):
                bg_img = Image.open(bg_path)
            else:
                print(f"[warn] no bg image at {bg_path}; falling back to first frame", file=sys.stderr)
                bg_img = Image.open(depths[0][1])

        picked = pick_evenly(depths, args.n_depths)
        for c, (depth_val, fp) in enumerate(picked, start=1):
            img = Image.open(fp).convert("RGB")
            if args.bg_subtract and bg_img is not None:
                disp = subtract_background(img, bg_img, amplify=args.bg_amplify)
            else:
                disp = img
            axes[row][c].imshow(disp)
            axes[row][c].set_title(f"d={depth_val:.1f} mm", fontsize=9)
            axes[row][c].set_xticks([])
            axes[row][c].set_yticks([])
            # mark first column (shallowest) and last (deepest) with annotations
            if c == 1:
                axes[row][c].set_xlabel("shallow", fontsize=8, color="dimgray")
            elif c == n_cols - 1:
                axes[row][c].set_xlabel("deep", fontsize=8, color="dimgray")

        # Fill any unused columns (when material has fewer depths than n_depths)
        for c in range(1 + len(picked), n_cols):
            axes[row][c].axis("off")

    plt.suptitle(
        f"Depth-progression of DIGIT contact frames  "
        f"(position={args.position}, sensor={args.sensor})",
        fontsize=11, y=0.995,
    )
    plt.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    plt.savefig(args.output, dpi=150, bbox_inches="tight")
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
