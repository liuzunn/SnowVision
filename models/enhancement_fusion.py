#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
A+B Adaptive Fusion Enhancement Model
Retinex(physics) + DCP(physics) + DCE(DL) -> adaptive fusion
"""
import numpy as np
import cv2
import sys as _sys
import os as _os
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))

from models.enhancement_a import (
    retinex_decomposition,
    adaptive_gamma_correction,
    dark_channel_dehaze
)
from models.enhancement_b import simple_dl_enhance
from models.snow_classifier import (
    SnowClassifier, compute_image_features, compute_fusion_weights
)


class AdaptiveFusionEnhancer:
    """Adaptive fusion enhancer"""
    def __init__(self, classifier_model_path=None, device='cuda'):
        self.classifier = SnowClassifier(classifier_model_path, device)

    def enhance_single(self, img_rgb):
        snow_level = self.classifier.predict(img_rgb)
        brightness, entropy = compute_image_features(img_rgb)
        w_ret, w_dcp, w_dce = compute_fusion_weights(brightness, entropy, snow_level)

        _, refl = retinex_decomposition(img_rgb, sigma=80)
        retinex_out = (np.clip(refl, 0, 1) * 255).astype(np.uint8)
        dcp_out = dark_channel_dehaze(img_rgb)
        dce_out = simple_dl_enhance(img_rgb)

        fused = (w_ret * retinex_out.astype(np.float32) +
                 w_dcp * dcp_out.astype(np.float32) +
                 w_dce * dce_out.astype(np.float32))
        fused = np.clip(fused, 0, 255).astype(np.uint8)
        fused = adaptive_gamma_correction(fused)
        fused = cv2.bilateralFilter(fused, 5, 30, 30)

        meta = {'snow_level': snow_level, 'brightness': brightness,
                'entropy': entropy, 'weights': (w_ret, w_dcp, w_dce)}
        return fused, meta

    def batch_enhance(self, img_list):
        results, metas = [], []
        for img in img_list:
            out, meta = self.enhance_single(img)
            results.append(out)
            metas.append(meta)
        return results, metas
