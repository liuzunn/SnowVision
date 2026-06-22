#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
方案B：轻量级深度学习图像增强（零参考曲线估计网络）
Inspired by Zero-DCE (Li et al., 2020) — lightweight CNN for curve estimation.
"""
import numpy as np
import cv2
import torch
import torch.nn as nn


class DCEBlock(nn.Module):
    """Basic DCE block: Conv2D + ReLU + Conv2D + ReLU"""
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, in_channels, 3, 1, 1)
        self.relu1 = nn.ReLU()
        self.conv2 = nn.Conv2d(in_channels, out_channels, 3, 1, 1)
        self.relu2 = nn.ReLU()

    def forward(self, x):
        return self.relu2(self.conv2(self.relu1(self.conv1(x))))


class LightCurveNet(nn.Module):
    """
    Lightweight curve estimation network.
    Estimates pixel-wise enhancement curves for RGB channels.
    ~80K parameters, can run on CPU.
    """
    def __init__(self, n_curves=8):
        super().__init__()
        self.n_curves = n_curves
        # Feature extraction
        self.conv1 = nn.Conv2d(3, 32, 3, 1, 1)
        self.conv2 = nn.Conv2d(32, 32, 3, 1, 1)
        self.conv3 = nn.Conv2d(32, 32, 3, 1, 1)
        self.pool = nn.MaxPool2d(2)
        self.relu = nn.ReLU()
        # Curve parameter prediction
        self.conv4 = nn.Conv2d(32, 24, 3, 1, 1)
        self.conv5 = nn.Conv2d(24, 24, 3, 1, 1)
        self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)
        # Per-pixel curve parameters
        self.conv_out = nn.Conv2d(24, 3 * n_curves, 3, 1, 1)

    def forward(self, x):
        # Input: [B, 3, H, W]
        f1 = self.relu(self.conv1(x))
        f2 = self.pool(self.relu(self.conv2(f1)))
        f3 = self.pool(self.relu(self.conv3(f2)))
        f4 = self.relu(self.conv4(f3))
        f5 = self.relu(self.conv5(f4))
        f6 = self.up(f5)
        # Match spatial size
        if f6.shape[-1] != x.shape[-1]:
            f6 = nn.functional.interpolate(f6, size=x.shape[2:], mode='bilinear', align_corners=False)
        params = torch.tanh(self.conv_out(f6))  # [-1, 1]
        return params


def apply_curve(img_tensor, params, n_curves=8):
    """
    Apply iterative curve adjustment.
    Ref: Zero-DCE curve formulation.
    img_tensor: [B, 3, H, W] normalized to [0, 1]
    params: [B, 3*n_curves, H, W] curve parameters
    """
    B, C, H, W = img_tensor.shape
    result = img_tensor.clone()
    for i in range(n_curves):
        a = params[:, 0:3, :, :]  # alpha (exposure)
        b = params[:, 3:6, :, :]  # beta (contrast)
        if i < params.shape[1] // 3 - 2:
            a = params[:, (i*3):(i*3+3), :, :]
            b = params[:, ((i+1)*3):((i+1)*3+3), :, :]
        # Curve: I' = I + a * (I - I^2) + b * (I - I^2) * (I - 0.5)
        result = result + a * (result - result ** 2) + b * (result - result ** 2) * (result - 0.5)
        result = torch.clamp(result, 0, 1)
    return result


class ImageEnhancer:
    """
    Wrapper class for the enhancement model.
    Handles inference on CPU/GPU with proper preprocessing.
    """
    def __init__(self, model_path=None, device='cpu'):
        self.device = torch.device(device)
        self.model = LightCurveNet(n_curves=8).to(self.device)
        self.model.eval()
        if model_path and os.path.exists(model_path):
            self.model.load_state_dict(torch.load(model_path, map_location=self.device))

    def enhance(self, img_rgb, preserve_details=True):
        """
        Enhance a single RGB image.
        img_rgb: numpy array [H, W, 3] uint8
        Returns: numpy array [H, W, 3] uint8
        """
        h, w = img_rgb.shape[:2]
        # Preprocess
        img_t = torch.from_numpy(img_rgb.transpose(2, 0, 1).astype(np.float32) / 255.0)
        img_t = img_t.unsqueeze(0).to(self.device)
        with torch.no_grad():
            params = self.model(img_t)
            enhanced = apply_curve(img_t, params, n_curves=8)
        result = enhanced.squeeze(0).cpu().numpy().transpose(1, 2, 0)
        result = np.clip(result * 255, 0, 255).astype(np.uint8)
        return result

    def batch_enhance(self, img_list):
        return [self.enhance(img) for img in img_list]


# Simple enhancement fallback when model weights are not available
def simple_dl_enhance(img_rgb):
    """
    Simple learning-free enhancement for demo/comparison.
    Uses adaptive histogram and gamma correction as baseline.
    """
    lab = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l2 = clahe.apply(l)
    result = cv2.cvtColor(cv2.merge([l2, a, b]), cv2.COLOR_LAB2RGB)
    return result


import os


def train_model(train_loader, val_loader, epochs=10, lr=1e-4, device='cpu'):
    """
    Train the curve estimation network.
    Uses Zero-DCE-like loss: exposure + color + spatial consistency + illumination smoothness.
    """
    device = torch.device(device)
    model = LightCurveNet(n_curves=8).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    history = {'train': [], 'val': []}

    for epoch in range(epochs):
        model.train()
        train_loss = 0
        for batch in train_loader:
            imgs = batch.to(device)
            params = model(imgs)
            enhanced = apply_curve(imgs, params)
            # Loss: L1 + color consistency + spatial smoothness
            l1 = nn.functional.l1_loss(enhanced, imgs)
            # Color: mean per channel should be similar
            mean_rgb = enhanced.mean(dim=[2, 3])
            color_loss = (mean_rgb[:, 0] - mean_rgb[:, 1]).abs().mean() + \
                         (mean_rgb[:, 1] - mean_rgb[:, 2]).abs().mean()
            # Spatial smoothness of params
            dx = params[:, :, :, 1:] - params[:, :, :, :-1]
            dy = params[:, :, 1:, :] - params[:, :, :-1, :]
            smooth_loss = dx.abs().mean() + dy.abs().mean()
            loss = l1 + 0.1 * color_loss + 0.5 * smooth_loss

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            train_loss += loss.item()

        history['train'].append(train_loss / len(train_loader))
        if val_loader:
            model.eval()
            val_loss = 0
            with torch.no_grad():
                for batch in val_loader:
                    imgs = batch.to(device)
                    params = model(imgs)
                    enhanced = apply_curve(imgs, params)
                    val_loss += nn.functional.l1_loss(enhanced, imgs).item()
            history['val'].append(val_loss / len(val_loader))

    return model, history
