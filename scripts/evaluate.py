#!/usr/bin/env python3
"""CLI tool for evaluating enhanced images using no-reference IQA metrics.

Usage:
    python scripts/evaluate.py --input results/enhanced/ --output report.csv
    python scripts/evaluate.py --input results/ --reference data/test/ --output report.csv
"""

import argparse
import sys
import os
import time
import logging
import csv

import numpy as np
from PIL import Image

from snowvision.metrics.iqa import IQAMetrics

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("snowvision.evaluate")


def parse_args():
    parser = argparse.ArgumentParser(
        description="SnowVision: Evaluate enhanced image quality"
    )
    parser.add_argument(
        "--input", "-i", type=str, required=True,
        help="Path to enhanced images (file or directory)"
    )
    parser.add_argument(
        "--output", "-o", type=str, default="./evaluation_report.csv",
        help="Output CSV path (default: ./evaluation_report.csv)"
    )
    parser.add_argument(
        "--reference", "-r", type=str, default=None,
        help="Path to original images for comparison (optional)"
    )
    return parser.parse_args()


def load_image(path: str) -> np.ndarray:
    img = Image.open(path).convert("RGB")
    return np.array(img)


def collect_images(path: str) -> list:
    """Collect all image files from path (file or directory)."""
    if os.path.isfile(path):
        return [path]
    extensions = {".jpg", ".jpeg", ".png", ".bmp"}
    images = []
    for f in sorted(os.listdir(path)):
        if os.path.splitext(f)[1].lower() in extensions:
            images.append(os.path.join(path, f))
    return images


def find_reference(enh_path: str, ref_dir: str) -> str:
    """Find the corresponding reference image for an enhanced image."""
    basename = os.path.basename(enh_path)
    ref_path = os.path.join(ref_dir, basename)
    if os.path.exists(ref_path):
        return ref_path
    stem = os.path.splitext(basename)[0]
    for f in os.listdir(ref_dir):
        if os.path.splitext(f)[0] == stem:
            return os.path.join(ref_dir, f)
    return None


def main():
    args = parse_args()

    enhanced_paths = collect_images(args.input)
    if not enhanced_paths:
        logger.error("No images found at %s", args.input)
        sys.exit(1)
    logger.info("Found %d enhanced image(s)", len(enhanced_paths))

    has_reference = args.reference is not None and os.path.isdir(args.reference)
    results = []
    start_time = time.time()

    for enh_path in enhanced_paths:
        try:
            enh_img = load_image(enh_path)
            fname = os.path.basename(enh_path)

            if has_reference:
                ref_path = find_reference(enh_path, args.reference)
                if ref_path and os.path.exists(ref_path):
                    orig_img = load_image(ref_path)
                    scores = IQAMetrics.evaluate_comparison(orig_img, enh_img)
                    row = {"filename": fname}
                    for k, v in scores["original"].items():
                        if k != "Condition":
                            row[k + "_orig"] = v
                    for k, v in scores["enhanced"].items():
                        if k != "Condition":
                            row[k + "_enh"] = v
                    for k, v in scores["comparison"].items():
                        row[k] = v
                    logger.info("  %s: NIQE %.2f -> %.2f, KL=%.4f",
                                fname, row.get("niqe_orig", -1), row.get("niqe_enh", -1),
                                row.get("kl_divergence", -1))
                else:
                    logger.warning("  No reference found for %s", fname)
                    continue
            else:
                scores = IQAMetrics.evaluate_all(enh_img, condition="enhanced")
                row = {"filename": fname}
                for k, v in scores.items():
                    if k != "Condition":
                        row[k] = v
                logger.info("  %s: sharpness=%.1f, entropy=%.3f, NIQE=%.2f",
                            fname, scores.get("sharpness", -1),
                            scores.get("entropy", -1), scores.get("niqe", -1))

            results.append(row)

        except Exception as e:
            logger.error("Failed to evaluate %s: %s", enh_path, e)

    if results:
        os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
        fieldnames = list(results[0].keys())
        with open(args.output, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(results)
        logger.info("Report saved to %s (%d images)", args.output, len(results))
    else:
        logger.warning("No results to save")

    elapsed = time.time() - start_time
    logger.info("Evaluation complete in %.2fs", elapsed)


if __name__ == "__main__":
    main()
