"""Snow severity classifier based on MobileNetV3-small.

Classifies road scene images into snow severity levels [0, 1]:
- 0.0 = clear
- 0.5 = light snow
- 1.0 = heavy snow

Also provides feature computation and fusion weight helpers.
"""

import os
import numpy as np
import torch
import torch.nn as nn
from torchvision import transforms, models
from PIL import Image


class SnowClassifier:
    """Snow severity classifier using MobileNetV3-small backbone.

    Replaces the default classifier head with a single-neuron Sigmoid
    output for binary-like severity regression in [0, 1].
    """

    def __init__(self, model_path=None, device="cuda"):
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.model = models.mobilenet_v3_small(weights=None)
        in_features = self.model.classifier[3].in_features
        self.model.classifier[3] = nn.Sequential(
            nn.Dropout(p=0.2),
            nn.Linear(in_features, 1),
            nn.Sigmoid(),
        )
        self.model.to(self.device)
        self.model.eval()
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225]),
        ])
        if model_path and os.path.exists(model_path):
            self.model.load_state_dict(torch.load(model_path, map_location=self.device))

    @torch.no_grad()
    def predict(self, img_rgb):
        """Predict snow severity score for a single image.

        Returns float in [0, 1]: 0 = clear, 1 = heavy snow.
        """
        pil_img = Image.fromarray(img_rgb)
        img_t = self.transform(pil_img).unsqueeze(0).to(self.device)
        snow_level = self.model(img_t).item()
        return float(np.clip(snow_level, 0.0, 1.0))

    @torch.no_grad()
    def batch_predict(self, img_list):
        """Predict snow severity for a list of images."""
        return [self.predict(img) for img in img_list]


def compute_image_features(img_rgb):
    """Extract brightness and entropy features from an RGB image.

    Returns
    -------
    tuple[float, float]
        (normalized_brightness [0,1], normalized_entropy [0,1]).
    """
    import cv2
    from scipy.stats import entropy as sp_entropy
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    brightness = float(np.mean(gray)) / 255.0
    hist = cv2.calcHist([gray], [0], None, [256], [0, 256]).flatten()
    hist = hist / (hist.sum() + 1e-8)
    ent = float(sp_entropy(hist, base=2)) / 8.0
    return brightness, ent


def compute_fusion_weights(brightness, entropy, snow_level,
                           temperature=2.0, alpha=1.0, beta=1.0, gamma=1.0):
    """Compute softmax-based adaptive fusion weights.

    Weight factors:
    - Retinex weight: favors low-brightness scenes (reflectance recovery)
    - DCP weight:    favors high snow severity (dehazing priority)
    - DCE weight:    favors low-entropy scenes (learned tone mapping)

    Returns (w_retinex, w_dcp, w_dce) summing to 1.0.
    """
    import numpy as np
    theta_ret = (1.0 - brightness) ** alpha
    theta_dcp = snow_level ** beta
    theta_dce = (1.0 - entropy) ** gamma
    exp_ret = np.exp(temperature * theta_ret)
    exp_dcp = np.exp(temperature * theta_dcp)
    exp_dce = np.exp(temperature * theta_dce)
    total = exp_ret + exp_dcp + exp_dce
    return (float(exp_ret / total), float(exp_dcp / total), float(exp_dce / total))
