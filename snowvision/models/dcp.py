"""Dark Channel Prior (DCP) and Retinex-based enhancement pipeline.

Provides physics-driven image enhancement for adverse weather conditions.
Combines atmospheric light estimation (DCP), reflectance recovery (Retinex),
adaptive contrast adjustment (CLAHE), and tone mapping (gamma correction).
"""

import numpy as np
import cv2
from scipy.ndimage import gaussian_filter


class DCPEnhancer:
    """Dark Channel Prior and Retinex-based image enhancer.

    Applies condition-adaptive processing using a combination of:
    - Retinex decomposition for illumination-reflectance separation
    - Dark Channel Prior for atmospheric light estimation and dehazing
    - CLAHE for local contrast enhancement
    - Adaptive gamma correction for global tone mapping

    Parameters
    ----------
    omega : float
        DCP haze removal strength (default: 0.95).
    t0 : float
        Minimum transmission value to prevent over-dehazing (default: 0.1).
    patch_size : int
        Window size for dark channel estimation (default: 15).
    """

    def __init__(self, omega: float = 0.95, t0: float = 0.1, patch_size: int = 15):
        self.omega = omega
        self.t0 = t0
        self.patch_size = patch_size

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def enhance(self, img_rgb: np.ndarray, condition: str = "clear") -> np.ndarray:
        """Enhance a single RGB image based on weather severity.

        Parameters
        ----------
        img_rgb : np.ndarray
            Input image of shape (H, W, 3), dtype uint8, RGB order.
        condition : str
            Weather condition: "clear", "light", or "heavy".

        Returns
        -------
        np.ndarray
            Enhanced image, same shape and dtype as input.
        """
        pipeline = {
            "clear": self._enhance_clear,
            "light": self._enhance_light_snow,
            "heavy": self._enhance_heavy_snow,
        }
        handler = pipeline.get(condition)
        if handler is None:
            raise ValueError(f"Unknown condition '{condition}'. Use: clear, light, heavy")
        return handler(img_rgb)

    def batch_enhance(
        self, img_list: list[np.ndarray], condition: str
    ) -> list[np.ndarray]:
        """Apply enhancement to a batch of images."""
        return [self.enhance(img, condition) for img in img_list]

    # ------------------------------------------------------------------
    # Condition-specific pipelines
    # ------------------------------------------------------------------

    def _enhance_clear(self, img_rgb: np.ndarray) -> np.ndarray:
        """Pipeline for clear scenes: dehaze, CLAHE, gamma, denoise."""
        img_a = self._dark_channel_dehaze(img_rgb)
        lab = cv2.cvtColor(img_a, cv2.COLOR_RGB2LAB)
        l, a, b = cv2.split(lab)
        l2 = self._clahe_enhancement(l, clip_limit=2.5)
        img_b = cv2.cvtColor(cv2.merge([l2, a, b]), cv2.COLOR_LAB2RGB)
        img_c = self._adaptive_gamma_correction(img_b)
        return cv2.bilateralFilter(img_c, 7, 50, 50)

    def _enhance_light_snow(self, img_rgb: np.ndarray) -> np.ndarray:
        """Pipeline for light snow: multi-scale Retinex, CLAHE, sharpening."""
        h, w = img_rgb.shape[:2]
        scale = 0.5
        small = cv2.resize(img_rgb, (int(w * scale), int(h * scale)))

        result = np.zeros_like(small, dtype=np.float32)
        for sigma in [15, 80, 250]:
            _, reflectance = self._retinex_decompose(small, sigma=sigma)
            result += reflectance / 3.0
        msr = np.clip(result * 255, 0, 255).astype(np.uint8)
        msr = cv2.resize(msr, (w, h))

        hsv = cv2.cvtColor(msr, cv2.COLOR_RGB2HSV)
        h_ch, s_ch, v_ch = cv2.split(hsv)
        v2 = self._clahe_enhancement(v_ch, clip_limit=3.0)
        img_a = cv2.cvtColor(cv2.merge([h_ch, s_ch, v2]), cv2.COLOR_HSV2RGB)
        img_b = self._adaptive_gamma_correction(img_a)

        gray = cv2.cvtColor(img_b, cv2.COLOR_RGB2GRAY)
        blur = cv2.GaussianBlur(gray, (5, 5), 1.0)
        detail = cv2.subtract(gray, blur)
        sharp = cv2.addWeighted(gray, 1.0, detail, 0.3, 0)

        img_c = img_b.astype(np.float32) * 0.7
        img_c += np.stack([sharp] * 3, axis=2).astype(np.float32) * 0.3
        return np.clip(img_c, 0, 255).astype(np.uint8)

    def _enhance_heavy_snow(self, img_rgb: np.ndarray) -> np.ndarray:
        """Pipeline for heavy snow: Retinex, CLAHE, contrast stretch, texture boost."""
        _, reflectance = self._retinex_decompose(img_rgb, sigma=120)
        r8 = (np.clip(reflectance, 0, 1) * 255).astype(np.uint8)

        lab = cv2.cvtColor(r8, cv2.COLOR_RGB2LAB)
        l, a, b = cv2.split(lab)
        l2 = self._clahe_enhancement(l, clip_limit=4.0, grid_size=(4, 4))
        img_a = cv2.cvtColor(cv2.merge([l2, a, b]), cv2.COLOR_LAB2RGB)

        gray = cv2.cvtColor(img_a, cv2.COLOR_RGB2GRAY)
        p2, p98 = np.percentile(gray, (2, 98))
        alpha = 255.0 / (p98 - p2 + 1)
        beta = -p2 * alpha
        str_img = cv2.convertScaleAbs(img_a, alpha=alpha, beta=beta)

        gs = cv2.cvtColor(str_img, cv2.COLOR_RGB2GRAY)
        lap = cv2.Laplacian(gs, cv2.CV_32F)
        tex = np.clip(gs.astype(np.float32) + 0.5 * lap, 0, 255).astype(np.uint8)

        result = str_img.astype(np.float32) * 0.6
        result += np.stack([tex] * 3, axis=2).astype(np.float32) * 0.4
        return np.clip(result, 0, 255).astype(np.uint8)

    # ------------------------------------------------------------------
    # Core operators
    # ------------------------------------------------------------------

    def _retinex_decompose(
        self, img: np.ndarray, sigma: float = 80
    ) -> tuple[np.ndarray, np.ndarray]:
        """Retinex decomposition: illumination-reflectance separation.

        Returns (illumination, reflectance).
        Reflectance is normalized to [0, 1].
        """
        img_float = img.astype(np.float32) / 255.0 + 1e-6
        log_img = np.log(img_float)

        illumination = np.zeros_like(img_float)
        for c in range(3):
            illumination[:, :, c] = gaussian_filter(log_img[:, :, c], sigma=sigma)

        reflectance = log_img - illumination
        reflectance = np.clip(reflectance, -2.0, 2.0)

        rmin, rmax = reflectance.min(), reflectance.max()
        reflectance = (reflectance - rmin) / (rmax - rmin + 1e-6)

        illumination_linear = np.exp(illumination)
        illumination_linear = np.clip(illumination_linear, 0.0, 1.0)
        return illumination_linear, reflectance

    def _clahe_enhancement(
        self, gray_img: np.ndarray, clip_limit: float = 3.0, grid_size: tuple = (8, 8)
    ) -> np.ndarray:
        """Contrast Limited Adaptive Histogram Equalization."""
        clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=grid_size)
        return clahe.apply(gray_img)

    def _adaptive_gamma_correction(
        self, img: np.ndarray, gamma: float | None = None, target_mean: float = 128.0
    ) -> np.ndarray:
        """Gamma correction with auto-estimated exponent."""
        if gamma is None:
            if len(img.shape) == 3:
                gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
                mean_val = np.mean(gray)
            else:
                mean_val = np.mean(img)
            gamma = np.log(target_mean / 255.0 + 1e-6) / np.log(mean_val / 255.0 + 1e-6)
            gamma = np.clip(gamma, 0.3, 3.0)

        img_float = img.astype(np.float32) / 255.0
        corrected = np.power(img_float, gamma)
        return np.clip(corrected * 255, 0, 255).astype(np.uint8)

    def _dark_channel_dehaze(self, img: np.ndarray) -> np.ndarray:
        """Single-image dehazing via Dark Channel Prior (He et al., 2010)."""
        img_f = img.astype(np.float32) / 255.0
        h, w = img.shape[:2]

        dark_channel = np.min(img_f, axis=2)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (self.patch_size, self.patch_size))
        dark_channel = cv2.erode(dark_channel, kernel)

        flat_idx = dark_channel.flatten().argsort()[::-1]
        top_count = max(int(h * w * 0.001), 1)
        top_idx = flat_idx[:top_count]
        atmos = np.zeros(3)
        for c in range(3):
            atmos[c] = np.mean(img_f[:, :, c].flatten()[top_idx])

        norm_img = img_f / (atmos + 1e-6)
        dark_norm = np.min(norm_img, axis=2)
        transmission = 1.0 - self.omega * cv2.erode(dark_norm, kernel)
        transmission = np.clip(transmission, self.t0, 1.0)

        result = np.zeros_like(img_f)
        for c in range(3):
            result[:, :, c] = (img_f[:, :, c] - atmos[c]) / (transmission + 1e-6) + atmos[c]

        return np.clip(result * 255, 0, 255).astype(np.uint8)
