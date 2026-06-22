#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
冰雪程度分类器 — 轻量CNN (MobileNetV3-small)
输入：RGB图像 → 输出：snow_level ∈ [0,1]
0 = clear, 0.5 = light, 1.0 = heavy
"""
import os
import numpy as np
import torch
import torch.nn as nn
from torchvision import transforms, models
from PIL import Image


class SnowClassifier:
    """冰雪程度分类器"""
    def __init__(self, model_path=None, device='cuda'):
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        self.model = models.mobilenet_v3_small(weights=None)
        in_features = self.model.classifier[3].in_features
        self.model.classifier[3] = nn.Sequential(
            nn.Dropout(p=0.2),
            nn.Linear(in_features, 1),
            nn.Sigmoid()
        )
        self.model.to(self.device)
        self.model.eval()
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225])
        ])
        if model_path and os.path.exists(model_path):
            self.model.load_state_dict(torch.load(model_path, map_location=self.device))

    @torch.no_grad()
    def predict(self, img_rgb):
        """预测单张图像的雪况等级 [0,1]"""
        pil_img = Image.fromarray(img_rgb)
        img_t = self.transform(pil_img).unsqueeze(0).to(self.device)
        snow_level = self.model(img_t).item()
        return float(np.clip(snow_level, 0.0, 1.0))

    @torch.no_grad()
    def batch_predict(self, img_list):
        return [self.predict(img) for img in img_list]


def compute_image_features(img_rgb):
    """计算图像亮度(归一化)和信息熵(归一化)"""
    import cv2
    from scipy.stats import entropy
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    brightness = float(np.mean(gray)) / 255.0
    hist = cv2.calcHist([gray], [0], None, [256], [0, 256]).flatten()
    hist = hist / (hist.sum() + 1e-8)
    ent = float(entropy(hist, base=2)) / 8.0
    return brightness, ent


def compute_fusion_weights(brightness, entropy, snow_level, temperature=2.0, alpha=1.0, beta=1.0, gamma=1.0):
    """Softmax-based adaptive fusion weights.
    theta_r = (1-mu)^alpha, theta_d = s^beta, theta_z = (1-H)^gamma
    w_k = exp(lambda*theta_k) / sum(exp(lambda*theta_j))
    """
    theta_r = (1.0 - brightness) ** alpha
    theta_d = snow_level ** beta
    theta_z = (1.0 - entropy) ** gamma
    exp_r = __import__("numpy").exp(temperature * theta_r)
    exp_d = __import__("numpy").exp(temperature * theta_d)
    exp_z = __import__("numpy").exp(temperature * theta_z)
    total = exp_r + exp_d + exp_z
    return (exp_r / total, exp_d / total, exp_z / total)
