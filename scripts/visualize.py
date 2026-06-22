#!/usr/bin/env python3
"""CLI tool for generating before/after comparison visualizations.

Usage:
    python scripts/visualize.py --original road.jpg --enhanced road_enhanced.jpg --output comp.png
    python scripts/visualize.py --original data/test/ --enhanced results/enhanced/ --output grid.png
"""

import argparse
import sys
import os
import logging

import numpy as np
from PIL import Image

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("snowvision.visualize")


def parse_args():
    parser = argparse.ArgumentParser(
        description="SnowVision: Generate before/after comparison visuals"
    )
    parser.add_argument(
        "--original", type=str, required=True,
        help="Original image path or directory"
    )
    parser.add_argument(
        "--enhanced", type=str, required=True,
        help="Enhanced image path or directory"
    )
    parser.add_argument(
        "--output", type=str, default="./comparison.png",
        help="Output image path (default: ./comparison.png)"
    )
    parser.add_argument(
        "--rows", type=int, default=2,
        help="Number of rows in grid (default: 2)"
    )
    parser.add_argument(
        "--cols", type=int, default=None,
        help="Number of columns (default: auto)"
    )
    parser.add_argument(
        "--max-images", type=int, default=12,
        help="Maximum number of image pairs (default: 12)"
    )
    parser.add_argument(
        "--dpi", type=int, default=150,
        help="Output image DPI (default: 150)"
    )
    return parser.parse_args()


def load_image(path: str) -> np.ndarray:
    img = Image.open(path).convert("RGB")
    return np.array(img)


def collect_images(path: str) -> list:
    if os.path.isfile(path):
        return [path]
    exts = {".jpg", ".jpeg", ".png", ".bmp"}
    images = []
    for f in sorted(os.listdir(path)):
        if os.path.splitext(f)[1].lower() in exts:
            images.append(os.path.join(path, f))
    return images


def find_pairs(orig_dir: str, enh_dir: str, max_pairs: int) -> list:
    """Build (orig_path, enh_path) pairs by filename matching."""
    orig_map = {os.path.basename(p): p for p in collect_images(orig_dir)}
    enh_map = {os.path.basename(p): p for p in collect_images(enh_dir)}
    pairs = []
    for fname, orig_path in orig_map.items():
        if fname in enh_map:
            pairs.append((orig_path, enh_map[fname]))
        else:
            stem = os.path.splitext(fname)[0]
            for enh_name, enh_path in enh_map.items():
                if os.path.splitext(enh_name)[0] == stem:
                    pairs.append((orig_path, enh_path))
                    break
        if len(pairs) >= max_pairs:
            break
    return pairs


def make_side_by_side(orig: np.ndarray, enh: np.ndarray) -> np.ndarray:
    """Create horizontal side-by-side comparison."""
    h = max(orig.shape[0], enh.shape[0])
    orig_r = np.array(Image.fromarray(orig).resize(
        (int(orig.shape[1] * h / orig.shape[0]), h), Image.LANCZOS))
    enh_r = np.array(Image.fromarray(enh).resize(
        (int(enh.shape[1] * h / enh.shape[0]), h), Image.LANCZOS))
    sep = 4
    canvas = np.zeros((h, orig_r.shape[1] + sep + enh_r.shape[1], 3), dtype=np.uint8)
    canvas[:, :orig_r.shape[1]] = orig_r
    canvas[:, orig_r.shape[1]:orig_r.shape[1] + sep] = [255, 255, 255]
    canvas[:, orig_r.shape[1] + sep:] = enh_r
    return canvas


def save_grid(pairs: list, output_path: str, rows: int, cols: int, dpi: int):
    """Save a grid of comparison images using matplotlib."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = len(pairs)
    cols = cols or min(3, n)
    rows = min(rows, int(np.ceil(n / cols)))
    fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 3 * rows))
    axes = axes.flatten() if rows > 1 or cols > 1 else [axes]

    for i in range(rows * cols):
        ax = axes[i]
        if i < n:
            orig_p, enh_p = pairs[i]
            comp = make_side_by_side(load_image(orig_p), load_image(enh_p))
            ax.imshow(comp)
            ax.set_title(os.path.basename(orig_p), fontsize=9, fontweight="bold")
            cw = comp.shape[1]
            ax.text(cw * 0.15, 20, "Original", color="white", fontsize=8,
                    fontweight="bold", bbox=dict(facecolor="black", alpha=0.5, pad=2))
            ax.text(cw * 0.65, 20, "Enhanced", color="white", fontsize=8,
                    fontweight="bold", bbox=dict(facecolor="black", alpha=0.5, pad=2))
            ax.axis("off")
        else:
            ax.axis("off")

    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    plt.savefig(output_path, dpi=dpi, bbox_inches="tight")
    plt.close()
    logger.info("Grid saved to %s (%d pairs)", output_path, n)


def main():
    args = parse_args()

    if os.path.isfile(args.original) and os.path.isfile(args.enhanced):
        logger.info("Single comparison pair")
        orig = load_image(args.original)
        enh = load_image(args.enhanced)
        canvas = make_side_by_side(orig, enh)
        os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
        Image.fromarray(canvas).save(args.output)
        logger.info("Saved to %s", args.output)

    elif os.path.isdir(args.original) and os.path.isdir(args.enhanced):
        pairs = find_pairs(args.original, args.enhanced, args.max_images)
        if not pairs:
            logger.error("No matching image pairs found")
            sys.exit(1)
        logger.info("Found %d matching pairs", len(pairs))
        save_grid(pairs, args.output, args.rows, args.cols, args.dpi)

    else:
        logger.error("Both --original and --enhanced must be files or directories")
        sys.exit(1)


if __name__ == "__main__":
    main()
