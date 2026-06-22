"""Lightweight curve estimation network for pixel-wise tone mapping.

Inspired by Zero-DCE (Li et al., 2020). Estimates per-pixel enhancement
curves without requiring paired training data. ~80K parameters, CPU-friendly.
"""

import os
import numpy as np
import torch
import torch.nn as nn


class DCEBlock(nn.Module):
    """Basic DCE building block: two Conv2D layers with ReLU activation."""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, in_channels, 3, 1, 1)
        self.relu1 = nn.ReLU()
        self.conv2 = nn.Conv2d(in_channels, out_channels, 3, 1, 1)
        self.relu2 = nn.ReLU()

    def forward(self, x):
        return self.relu2(self.conv2(self.relu1(self.conv1(x))))


class LightCurveNet(nn.Module):
    """Lightweight CNN for pixel-wise curve parameter estimation.

    Estimates 8 iterative curve parameters per RGB channel.
    Architecture: 3 encoding conv layers + 2 refinement conv layers
    + upsampling + per-pixel parameter output.
    """

    def __init__(self, n_curves=8):
        super().__init__()
        self.n_curves = n_curves
        self.conv1 = nn.Conv2d(3, 32, 3, 1, 1)
        self.conv2 = nn.Conv2d(32, 32, 3, 1, 1)
        self.conv3 = nn.Conv2d(32, 32, 3, 1, 1)
        self.pool = nn.MaxPool2d(2)
        self.relu = nn.ReLU()
        self.conv4 = nn.Conv2d(32, 24, 3, 1, 1)
        self.conv5 = nn.Conv2d(24, 24, 3, 1, 1)
        self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.conv_out = nn.Conv2d(24, 3 * n_curves, 3, 1, 1)

    def forward(self, x):
        f1 = self.relu(self.conv1(x))
        f2 = self.pool(self.relu(self.conv2(f1)))
        f3 = self.pool(self.relu(self.conv3(f2)))
        f4 = self.relu(self.conv4(f3))
        f5 = self.relu(self.conv5(f4))
        f6 = self.up(f5)
        if f6.shape[-1] != x.shape[-1]:
            f6 = nn.functional.interpolate(f6, size=x.shape[2:], mode="bilinear", align_corners=False)
        params = torch.tanh(self.conv_out(f6))
        return params


def apply_curve(img_tensor, params, n_curves=8):
    """Apply iterative curve adjustment using Zero-DCE formulation.

    Curve: I_out = I_in + a * (I_in - I_in^2) + b * (I_in - I_in^2) * (I_in - 0.5)
    """
    result = img_tensor.clone()
    for i in range(n_curves):
        a = params[:, 0:3, :, :]
        b = params[:, 3:6, :, :]
        if i < params.shape[1] // 3 - 2:
            a = params[:, (i * 3):(i * 3 + 3), :, :]
            b = params[:, ((i + 1) * 3):((i + 1) * 3 + 3), :, :]
        result = result + a * (result - result ** 2) + b * (result - result ** 2) * (result - 0.5)
        result = torch.clamp(result, 0, 1)
    return result


class ZeroDCEEnhancer:
    """High-level wrapper for Zero-DCE inference.

    Handles CPU/GPU device management, preprocessing/postprocessing,
    and batched inference.
    """

    def __init__(self, model_path=None, device="cpu", n_curves=8):
        self.device = torch.device(device)
        self.n_curves = n_curves
        self.model = LightCurveNet(n_curves=n_curves).to(self.device)
        self.model.eval()
        if model_path and os.path.exists(model_path):
            self.model.load_state_dict(torch.load(model_path, map_location=self.device))

    def enhance(self, img_rgb):
        """Enhance a single RGB image."""
        h, w = img_rgb.shape[:2]
        img_t = torch.from_numpy(img_rgb.transpose(2, 0, 1).astype(np.float32) / 255.0)
        img_t = img_t.unsqueeze(0).to(self.device)
        with torch.no_grad():
            params = self.model(img_t)
            enhanced = apply_curve(img_t, params, n_curves=self.n_curves)
        result = enhanced.squeeze(0).cpu().numpy().transpose(1, 2, 0)
        return np.clip(result * 255, 0, 255).astype(np.uint8)

    def batch_enhance(self, img_list):
        """Enhance a batch of images."""
        return [self.enhance(img) for img in img_list]


def baseline_enhance(img_rgb):
    """Learning-free CLAHE baseline when model weights are unavailable."""
    import cv2
    lab = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l2 = clahe.apply(l)
    return cv2.cvtColor(cv2.merge([l2, a, b]), cv2.COLOR_LAB2RGB)
