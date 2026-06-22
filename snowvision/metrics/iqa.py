"""Unified no-reference image quality assessment (IQA) interface.

Provides a consistent API for computing perceptual quality metrics
without requiring a reference (ground-truth) image.

Supported metrics:
  - Sharpness (Laplacian variance)
  - Information entropy
  - Edge density (Canny)
  - RMS contrast
  - NIQE, BRISQUE, PIQE (via piq library)
  - KL divergence (distribution comparison between two images)
"""

import numpy as np
import cv2
from scipy.ndimage import laplace
from scipy.stats import entropy as sp_entropy


class IQAMetrics:
    """Unified no-reference image quality assessment.

    All metric methods share a common signature:
        metric(image: np.ndarray, **kwargs) -> float

    The `evaluate_all()` method returns a dict of all scores.
    The `METRICS` registry enables programmatic iteration.
    """

    METRICS = {}

    @classmethod
    def _register(cls, name):
        def wrapper(method):
            cls.METRICS[name] = staticmethod(method)
            return method
        return wrapper

    # ------------------------------------------------------------------
    # Perceptual quality metrics (no-reference)
    # ------------------------------------------------------------------

    @staticmethod
    @_register.__func__("sharpness")
    def sharpness(img: np.ndarray) -> float:
        """Laplacian variance sharpness. Higher = sharper."""
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        return float(np.var(laplace(gray.astype(np.float32))))

    @staticmethod
    @_register.__func__("entropy")
    def entropy(img: np.ndarray) -> float:
        """Information entropy of grayscale histogram. Higher = more diverse."""
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        hist = cv2.calcHist([gray], [0], None, [256], [0, 256]).flatten()
        hist = hist / (hist.sum() + 1e-8)
        return float(sp_entropy(hist, base=2))

    @staticmethod
    @_register.__func__("edge_density")
    def edge_density(img: np.ndarray, low_thresh: int = 50, high_thresh: int = 150) -> float:
        """Edge ratio via Canny. Higher = more structure preserved."""
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        edges = cv2.Canny(gray, low_thresh, high_thresh)
        return float(np.sum(edges > 0) / edges.size)

    @staticmethod
    @_register.__func__("contrast")
    def contrast(img: np.ndarray) -> float:
        """RMS contrast (coefficient of variation). Higher = more contrast."""
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32)
        return float(np.std(gray) / (np.mean(gray) + 1e-6))

    @staticmethod
    @_register.__func__("niqe")
    def niqe(img: np.ndarray) -> float:
        """Natural Image Quality Evaluator. Lower = better. Requires `piq`."""
        try:
            import torch, piq
            tensor = _to_tensor(img)
            with torch.no_grad():
                return float(piq.niqe(tensor, data_range=1.0).item())
        except Exception:
            return -1.0

    @staticmethod
    @_register.__func__("brisque")
    def brisque(img: np.ndarray) -> float:
        """BRISQUE. Lower = better. Requires `piq`."""
        try:
            import torch, piq
            tensor = _to_tensor(img)
            with torch.no_grad():
                return float(piq.brisque(tensor, data_range=1.0).item())
        except Exception:
            return -1.0

    @staticmethod
    @_register.__func__("piqe")
    def piqe(img: np.ndarray) -> float:
        """PIQE. Lower = better. Requires `piq`."""
        try:
            import torch, piq
            tensor = _to_tensor(img)
            with torch.no_grad():
                return float(piq.piqe(tensor, data_range=1.0).item())
        except Exception:
            return -1.0

    # ------------------------------------------------------------------
    # Comparative metrics
    # ------------------------------------------------------------------

    @staticmethod
    @_register.__func__("kl_divergence")
    def kl_divergence(img_a: np.ndarray, img_b: np.ndarray, bins: int = 256) -> float:
        """KL divergence between grayscale histograms of two images."""
        gray_a = cv2.cvtColor(img_a, cv2.COLOR_RGB2GRAY).flatten()
        gray_b = cv2.cvtColor(img_b, cv2.COLOR_RGB2GRAY).flatten()
        hist_a, _ = np.histogram(gray_a, bins=bins, range=(0, 256), density=True)
        hist_b, _ = np.histogram(gray_b, bins=bins, range=(0, 256), density=True)
        hist_a = hist_a / (hist_a.sum() + 1e-10)
        hist_b = hist_b / (hist_b.sum() + 1e-10)
        return float(sp_entropy(hist_a, hist_b))

    @staticmethod
    def wasserstein(img_a: np.ndarray, img_b: np.ndarray) -> float:
        """Wasserstein distance between grayscale distributions."""
        try:
            from scipy.stats import wasserstein_distance
            gray_a = cv2.cvtColor(img_a, cv2.COLOR_RGB2GRAY).flatten()
            gray_b = cv2.cvtColor(img_b, cv2.COLOR_RGB2GRAY).flatten()
            return float(wasserstein_distance(gray_a, gray_b))
        except Exception:
            return -1.0

    # ------------------------------------------------------------------
    # Composite evaluation
    # ------------------------------------------------------------------

    @classmethod
    def evaluate_all(cls, img: np.ndarray, condition: str = "") -> dict:
        """Compute all registered no-reference metrics for an image.

        Parameters
        ----------
        img : np.ndarray
            Input image [H, W, 3], uint8, RGB.
        condition : str
            Optional label (e.g. "clear", "light", "heavy").

        Returns
        -------
        dict
            Metric name -> score mapping, plus "Condition" key.
        """
        results = {}
        for name in ["sharpness", "entropy", "edge_density", "contrast",
                      "niqe", "brisque", "piqe"]:
            try:
                results[name] = cls.METRICS[name](img)
            except Exception:
                results[name] = -1.0
        results["Condition"] = condition
        return results

    @classmethod
    def evaluate_comparison(cls, img_orig: np.ndarray, img_enh: np.ndarray) -> dict:
        """Compare original vs enhanced image.

        Returns dict with keys: original, enhanced, comparison.
        """
        orig = cls.evaluate_all(img_orig, condition="original")
        enh = cls.evaluate_all(img_enh, condition="enhanced")
        comp = {
            "kl_divergence": cls.kl_divergence(img_orig, img_enh),
            "wasserstein": cls.wasserstein(img_orig, img_enh),
        }
        return {"original": orig, "enhanced": enh, "comparison": comp}


def _to_tensor(img):
    """Convert OpenCV image (HWC, uint8) to torch tensor (1,3,H,W) in [0,1]."""
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    elif img.shape[2] == 4:
        img = cv2.cvtColor(img, cv2.COLOR_RGBA2RGB)
    elif img.shape[2] == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img_f = img.astype(np.float32) / 255.0
    import torch
    return torch.from_numpy(img_f).permute(2, 0, 1).unsqueeze(0)
