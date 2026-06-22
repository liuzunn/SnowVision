#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
方案A：物理模型驱动的递进式冰雪道路图像增强
"""
import numpy as np
import cv2
import cv2
from scipy.ndimage import gaussian_filter
def retinex_decomposition(img, sigma=80):
    img_float = img.astype(np.float32) / 255.0 + 1e-6
    log_img = np.log(img_float)
    illumination = np.zeros_like(img_float)
    for c in range(3):
        illumination[:,:,c] = gaussian_filter(log_img[:,:,c], sigma=sigma)
    reflectance = log_img - illumination
    reflectance = np.clip(reflectance, -2.0, 2.0)
    rmin, rmax = reflectance.min(), reflectance.max()
    reflectance = (reflectance - rmin) / (rmax - rmin + 1e-6)
    illumination_linear = np.exp(illumination)
    illumination_linear = np.clip(illumination_linear, 0.0, 1.0)
    return illumination_linear, reflectance
def clahe_enhancement(gray_img, clip_limit=3.0, grid_size=(8, 8)):
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=grid_size)
    return clahe.apply(gray_img)
def adaptive_gamma_correction(img, gamma=None, target_mean=128):
    if gamma is None:
        if len(img.shape) == 3:
            gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
            mean_val = np.mean(gray)
        else:
            mean_val = np.mean(img)
        gamma = np.log(target_mean/255.0+1e-6) / np.log(mean_val/255.0+1e-6)
        gamma = np.clip(gamma, 0.3, 3.0)
    img_float = img.astype(np.float32) / 255.0
    corrected = np.power(img_float, gamma)
    return np.clip(corrected * 255, 0, 255).astype(np.uint8)
def dark_channel_dehaze(img, omega=0.95, t0=0.1, patch_size=15):
    img_f = img.astype(np.float32) / 255.0
    h, w = img.shape[:2]
    dark_channel = np.min(img_f, axis=2)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (patch_size, patch_size))
    dark_channel = cv2.erode(dark_channel, kernel)
    flat_idx = dark_channel.flatten().argsort()[::-1]
    top_count = max(int(h * w * 0.001), 1)
    top_idx = flat_idx[:top_count]
    atmos = np.zeros(3)
    for c in range(3):
        atmos[c] = np.mean(img_f[:,:,c].flatten()[top_idx])
    norm_img = img_f / (atmos + 1e-6)
    dark_norm = np.min(norm_img, axis=2)
    transmission = 1 - omega * cv2.erode(dark_norm, kernel)
    transmission = np.clip(transmission, t0, 1.0)
    result = np.zeros_like(img_f)
    for c in range(3):
        result[:,:,c] = (img_f[:,:,c] - atmos[c]) / (transmission + 1e-6) + atmos[c]
    return np.clip(result * 255, 0, 255).astype(np.uint8)
def enhance_problem1(img_rgb):
    """Problem 1: clear scene enhancement"""
    img_a = dark_channel_dehaze(img_rgb)
    lab = cv2.cvtColor(img_a, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)
    l2 = clahe_enhancement(l, clip_limit=2.5)
    img_b = cv2.cvtColor(cv2.merge([l2, a, b]), cv2.COLOR_LAB2RGB)
    img_c = adaptive_gamma_correction(img_b)
    return cv2.bilateralFilter(img_c, 7, 50, 50)
def enhance_problem2_light(img_rgb):
    """Problem 2: light snow enhancement"""
    h, w = img_rgb.shape[:2]
    scale = 0.5
    small = cv2.resize(img_rgb, (int(w*scale), int(h*scale)))
    result = np.zeros_like(small, dtype=np.float32)
    for s in [15, 80, 250]:
        _, refl = retinex_decomposition(small, sigma=s)
        result += refl / 3.0
    msr = np.clip(result * 255, 0, 255).astype(np.uint8)
    msr = cv2.resize(msr, (w, h))
    hsv = cv2.cvtColor(msr, cv2.COLOR_RGB2HSV)
    h, s, v = cv2.split(hsv)
    v2 = clahe_enhancement(v, clip_limit=3.0)
    img_a = cv2.cvtColor(cv2.merge([h, s, v2]), cv2.COLOR_HSV2RGB)
    img_b = adaptive_gamma_correction(img_a)
    gray = cv2.cvtColor(img_b, cv2.COLOR_RGB2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 1.0)
    detail = cv2.subtract(gray, blur)
    sharp = cv2.addWeighted(gray, 1.0, detail, 0.3, 0)
    img_c = img_b.astype(np.float32) * 0.7 + np.stack([sharp]*3, axis=2).astype(np.float32) * 0.3
    return np.clip(img_c, 0, 255).astype(np.uint8)
def enhance_problem2_heavy(img_rgb):
    """Problem 2: heavy snow enhancement"""
    _, refl = retinex_decomposition(img_rgb, sigma=120)
    r8 = (np.clip(refl, 0, 1) * 255).astype(np.uint8)
    lab = cv2.cvtColor(r8, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)
    l2 = clahe_enhancement(l, clip_limit=4.0, grid_size=(4, 4))
    img_a = cv2.cvtColor(cv2.merge([l2, a, b]), cv2.COLOR_LAB2RGB)
    gray = cv2.cvtColor(img_a, cv2.COLOR_RGB2GRAY)
    p2, p98 = np.percentile(gray, (2, 98))
    str_img = cv2.convertScaleAbs(img_a, alpha=(255.0/(p98-p2+1)), beta=-p2*255.0/(p98-p2+1))
    gs = cv2.cvtColor(str_img, cv2.COLOR_RGB2GRAY)
    lap = cv2.Laplacian(gs, cv2.CV_32F)
    tex = np.clip(gs.astype(np.float32) + 0.5*lap, 0, 255).astype(np.uint8)
    result = str_img.astype(np.float32) * 0.6 + np.stack([tex]*3, axis=2).astype(np.float32) * 0.4
    return np.clip(result, 0, 255).astype(np.uint8)
def progressive_enhance(img_rgb, condition='clear'):
    if condition == 'clear':
        return enhance_problem1(img_rgb)
    elif condition == 'light':
        return enhance_problem2_light(img_rgb)
    elif condition == 'heavy':
        return enhance_problem2_heavy(img_rgb)
    raise ValueError("Unknown condition: " + condition)
def batch_enhance(img_list, condition):
    return [progressive_enhance(img, condition) for img in img_list]
