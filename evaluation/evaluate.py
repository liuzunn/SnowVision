#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
评价模块：冰雪道路图像增强的定量评价（无参考场景）

包含指标：
  无参考指标：NIQE, BRISQUE, PIQE
  辅助指标：Entropy, Sharpness, Edge Density
"""
import numpy as np
import cv2
import torch
import piq
from scipy.stats import entropy
from scipy.ndimage import laplace


def _to_tensor(img):
    """Convert OpenCV image (HWC, uint8) to torch tensor (1,3,H,W) in [0,1]"""
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    elif img.shape[2] == 4:
        img = cv2.cvtColor(img, cv2.COLOR_RGBA2RGB)
    elif img.shape[2] == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img_f = img.astype(np.float32) / 255.0
    tensor = torch.from_numpy(img_f).permute(2, 0, 1).unsqueeze(0)
    return tensor


def compute_niqe(img):
    """NIQE no-reference quality score (lower is better)"""
    try:
        tensor = _to_tensor(img)
        with torch.no_grad():
            score = piq.niqe(tensor, data_range=1.0).item()
        return float(score)
    except Exception:
        return -1.0


def compute_brisque(img):
    """BRISQUE no-reference quality score (lower is better)"""
    try:
        tensor = _to_tensor(img)
        with torch.no_grad():
            score = piq.brisque(tensor, data_range=1.0).item()
        return float(score)
    except Exception:
        return -1.0


def compute_piqe(img):
    """PIQE no-reference quality score (lower is better)"""
    try:
        tensor = _to_tensor(img)
        with torch.no_grad():
            score = piq.piqe(tensor, data_range=1.0).item()
        return float(score)
    except Exception:
        return -1.0


def compute_entropy_score(img):
    """信息熵"""
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    hist = cv2.calcHist([gray], [0], None, [256], [0, 256]).flatten()
    hist = hist / hist.sum()
    return float(entropy(hist, base=2))


def compute_sharpness(img):
    """锐度 (Laplacian variance)"""
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    return float(np.var(laplace(gray.astype(np.float32))))


def compute_edge_density(img, low=50, high=150):
    """边缘密度 (Canny edge ratio)"""
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(gray, low, high)
    return float(np.sum(edges > 0) / edges.size)


def compute_contrast(img):
    """RMS contrast"""
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32)
    return float(np.std(gray) / (np.mean(gray) + 1e-6))


def evaluate_single(img_enh, condition=''):
    """
    Full no-reference evaluation of an enhanced image.
    Returns dict of all metrics.
    """
    results = {}
    results['NIQE'] = compute_niqe(img_enh)
    results['BRISQUE'] = compute_brisque(img_enh)
    results['PIQE'] = compute_piqe(img_enh)
    results['Entropy'] = compute_entropy_score(img_enh)
    results['Sharpness'] = compute_sharpness(img_enh)
    results['EdgeDensity'] = compute_edge_density(img_enh)
    results['Contrast'] = compute_contrast(img_enh)
    results['Condition'] = condition
    return results


def batch_evaluate(ref_dict, enh_dict):
    """
    Batch evaluation across multiple images.
    [Kept for API compatibility - ref_dict is ignored for NR metrics]
    """
    import pandas as pd
    rows = []
    for key in enh_dict:
        enh_img = enh_dict[key]
        row = evaluate_single(enh_img, condition=key)
        rows.append(row)
    return pd.DataFrame(rows)
