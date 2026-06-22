"""Image I/O utilities for loading and saving images."""

import os
import numpy as np
from PIL import Image


class ImageIO:
    """Standardized image input/output operations."""

    IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff"}

    @staticmethod
    def load(path: str) -> np.ndarray:
        """Load an image from disk as RGB uint8 array."""
        img = Image.open(path).convert("RGB")
        return np.array(img)

    @staticmethod
    def save(path: str, img: np.ndarray):
        """Save an RGB uint8 array to disk."""
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        Image.fromarray(img).save(path)

    @staticmethod
    def collect(path: str, recursive: bool = False) -> list[str]:
        """Collect image file paths from a file or directory."""
        if os.path.isfile(path):
            return [path]
        paths = []
        for entry in os.scandir(path):
            if entry.is_file():
                ext = os.path.splitext(entry.name)[1].lower()
                if ext in ImageIO.IMAGE_EXTENSIONS:
                    paths.append(entry.path)
            elif entry.is_dir() and recursive:
                paths.extend(ImageIO.collect(entry.path, recursive))
        return sorted(paths)

    @staticmethod
    def find_matching_pairs(dir_a: str, dir_b: str, max_pairs: int = 0) -> list[tuple[str, str]]:
        """Build (path_a, path_b) pairs by filename matching across two directories."""
        map_a = {os.path.basename(p): p for p in ImageIO.collect(dir_a)}
        map_b = {os.path.basename(p): p for p in ImageIO.collect(dir_b)}
        pairs = []
        for fname, pa in map_a.items():
            pb = map_b.get(fname)
            if pb is None:
                stem = os.path.splitext(fname)[0]
                for bn, p in map_b.items():
                    if os.path.splitext(bn)[0] == stem:
                        pb = p
                        break
            if pb:
                pairs.append((pa, pb))
                if max_pairs and len(pairs) >= max_pairs:
                    break
        return pairs
