#!/usr/bin/env python3
"""CLI tool for batch image enhancement using SnowVision pipeline.

Usage:
    python scripts/enhance.py --input image.jpg --output results/
    python scripts/enhance.py --input data/test/ --output results/ --recursive
    python scripts/enhance.py --input data/ --output results/ --device cuda
"""

import argparse
import sys
import os
import time
import logging

import numpy as np
from PIL import Image

from snowvision.models.fusion import AdaptiveFusionEnhancer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("snowvision.enhance")


def parse_args():
    parser = argparse.ArgumentParser(
        description="SnowVision: Image enhancement for snowy conditions"
    )
    parser.add_argument(
        "--input", "-i", type=str, required=True,
        help="Path to input image or directory"
    )
    parser.add_argument(
        "--output", "-o", type=str, default="./results",
        help="Output directory for enhanced images (default: ./results)"
    )
    parser.add_argument(
        "--recursive", "-r", action="store_true",
        help="Process directories recursively"
    )
    parser.add_argument(
        "--device", type=str, default="cpu",
        choices=["cpu", "cuda"],
        help="Device for classifier inference (default: cpu)"
    )
    parser.add_argument(
        "--classifier", type=str, default=None,
        help="Path to pretrained classifier weights"
    )
    parser.add_argument(
        "--extensions", type=str, nargs="+",
        default=[".jpg", ".jpeg", ".png", ".bmp"],
        help="Image file extensions to process (default: .jpg .jpeg .png .bmp)"
    )
    return parser.parse_args()


def load_image(path: str) -> np.ndarray:
    """Load an image from disk as RGB uint8 array."""
    img = Image.open(path).convert("RGB")
    return np.array(img)


def save_image(path: str, img: np.ndarray):
    """Save an RGB uint8 array to disk."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    Image.fromarray(img).save(path)


def find_images(root: str, extensions: list, recursive: bool) -> list:
    """Collect image file paths matching given extensions."""
    paths = []
    if os.path.isfile(root):
        return [root]
    for entry in os.scandir(root):
        if entry.is_file():
            ext = os.path.splitext(entry.name)[1].lower()
            if ext in extensions:
                paths.append(entry.path)
        elif entry.is_dir() and recursive:
            paths.extend(find_images(entry.path, extensions, recursive))
    return sorted(paths)


def main():
    args = parse_args()

    image_paths = find_images(args.input, args.extensions, args.recursive)
    if not image_paths:
        logger.error("No images found at %s", args.input)
        sys.exit(1)
    logger.info("Found %d image(s) to process", len(image_paths))

    logger.info("Initializing AdaptiveFusionEnhancer (device=%s)", args.device)
    enhancer = AdaptiveFusionEnhancer(
        classifier_model_path=args.classifier,
        device=args.device,
    )

    total_start = time.time()
    success = 0
    for img_path in image_paths:
        try:
            start = time.time()
            img = load_image(img_path)
            enhanced, meta = enhancer.enhance_single(img)

            rel_path = os.path.relpath(img_path, args.input)
            out_path = os.path.join(args.output, "enhanced", rel_path)
            save_image(out_path, enhanced)

            elapsed = time.time() - start
            logger.info(
                "  %s -> %s (snow_level=%.2f, weights=[%.2f,%.2f,%.2f], %.2fs)",
                os.path.basename(img_path),
                out_path,
                meta["snow_level"],
                meta["weights"]["retinex"],
                meta["weights"]["dcp"],
                meta["weights"]["dce"],
                elapsed,
            )
            success += 1
        except Exception as e:
            logger.error("Failed to process %s: %s", img_path, e)

    total = time.time() - total_start
    logger.info(
        "Done: %d/%d images processed in %.2fs (avg %.2fs/img)",
        success, len(image_paths), total, total / max(len(image_paths), 1),
    )


if __name__ == "__main__":
    main()
