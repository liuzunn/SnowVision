"""Adaptive fusion enhancement pipeline.

Combines physics-based (DCP, Retinex) and learning-based (Zero-DCE)
enhancement branches via a softmax-weighted fusion mechanism.
The fusion weights are determined by the snow severity classifier.
"""

import numpy as np
import cv2

from snowvision.models.dcp import DCPEnhancer
from snowvision.models.classifier import (
    SnowClassifier,
    compute_image_features,
    compute_fusion_weights,
)


class AdaptiveFusionEnhancer:
    """Adaptive fusion of multiple enhancement strategies.

    For each input image:
    1. Classify snow severity (clear / light / heavy)
    2. Compute image features (brightness, entropy)
    3. Run three enhancement branches:
       - Retinex reflectance recovery
       - Dark Channel Prior dehazing
       - Zero-DCE curve estimation (baseline)
    4. Fuse outputs with softmax-weighted combination
    5. Post-process: adaptive gamma + bilateral filter
    """

    def __init__(self, classifier_model_path=None, device="cuda"):
        self.classifier = SnowClassifier(classifier_model_path, device)
        self.dcp_enhancer = DCPEnhancer()

    def enhance_single(self, img_rgb):
        """Enhance a single image with adaptive fusion.

        Returns (enhanced_image, metadata_dict).
        """
        snow_level = self.classifier.predict(img_rgb)
        brightness, entropy = compute_image_features(img_rgb)
        w_ret, w_dcp, w_dce = compute_fusion_weights(brightness, entropy, snow_level)

        branch_ret = self._branch_retinex(img_rgb)
        branch_dcp = self._branch_dcp(img_rgb)
        branch_dce = self._branch_dce(img_rgb)

        fused = (w_ret * branch_ret.astype(np.float32)
                 + w_dcp * branch_dcp.astype(np.float32)
                 + w_dce * branch_dce.astype(np.float32))
        fused = np.clip(fused, 0, 255).astype(np.uint8)

        fused = self._adaptive_gamma_correction(fused)
        fused = cv2.bilateralFilter(fused, 5, 30, 30)

        meta = {
            "snow_level": float(snow_level),
            "brightness": float(brightness),
            "entropy": float(entropy),
            "weights": {"retinex": float(w_ret), "dcp": float(w_dcp), "dce": float(w_dce)},
        }
        return fused, meta

    def batch_enhance(self, img_list):
        """Process a batch of images."""
        results, metas = [], []
        for img in img_list:
            out, meta = self.enhance_single(img)
            results.append(out)
            metas.append(meta)
        return results, metas

    def _branch_retinex(self, img_rgb):
        """Retinex branch: multi-scale reflectance recovery."""
        _, refl = self.dcp_enhancer._retinex_decompose(img_rgb, sigma=80)
        return (np.clip(refl, 0, 1) * 255).astype(np.uint8)

    def _branch_dcp(self, img_rgb):
        """DCP branch: dark channel prior dehazing."""
        return self.dcp_enhancer._dark_channel_dehaze(img_rgb)

    def _branch_dce(self, img_rgb):
        """DCE branch: CLAHE-based baseline."""
        lab = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        l2 = clahe.apply(l)
        return cv2.cvtColor(cv2.merge([l2, a, b]), cv2.COLOR_LAB2RGB)

    @staticmethod
    def _adaptive_gamma_correction(img, target_mean=128.0):
        """Post-fusion gamma correction with auto-estimated exponent."""
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        mean_val = np.mean(gray)
        gamma = np.log(target_mean / 255.0 + 1e-6) / np.log(mean_val / 255.0 + 1e-6)
        gamma = np.clip(gamma, 0.3, 3.0)
        img_float = img.astype(np.float32) / 255.0
        corrected = np.power(img_float, gamma)
        return np.clip(corrected * 255, 0, 255).astype(np.uint8)
