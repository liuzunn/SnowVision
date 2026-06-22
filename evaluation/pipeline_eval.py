#!/usr/bin/env python3
import os, sys, warnings
warnings.filterwarnings('ignore')
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image
import cv2
from scipy.stats import wilcoxon
base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, base_dir)
_DATA = os.path.join(base_dir, '\u9644\u4ef6', '\u6570\u636e\u96c6')
_FIGS = os.path.join(base_dir, 'figures')
_TABS = os.path.join(base_dir, 'tables')
os.makedirs(_FIGS, exist_ok=True)
os.makedirs(_TABS, exist_ok=True)
os.chdir(base_dir)
from models.enhancement_fusion import AdaptiveFusionEnhancer
from evaluation.evaluate import evaluate_single
CATEGORIES = ['clear', 'light', 'heavy']
COLORS = ['#2E86AB', '#A23B72', '#F18F01']

def detect_lanes(img):
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(gray, 50, 150, apertureSize=3)
    lines = cv2.HoughLinesP(edges, rho=1, theta=np.pi/180, threshold=50, minLineLength=50, maxLineGap=10)
    return len(lines) if lines is not None else 0, edges

def run():
    print('='*60)
    print('  Stage 5: Full Evaluation Pipeline')
    print('='*60)
    enhancer = AdaptiveFusionEnhancer(classifier_model_path=os.path.join(base_dir, 'models', 'snow_classifier.pth'))
    rows = []
    lanes = []
    for cat in CATEGORIES:
        path = os.path.join(_DATA, 'test', cat)
        files = sorted([f for f in os.listdir(path) if f.lower().endswith(('.jpg','.jpeg','.png'))])[:30]
        for fn in files:
            img = np.array(Image.open(os.path.join(path, fn)).convert('RGB'))
            enh, meta = enhancer.enhance_single(img)
            m = evaluate_single(None, enh)
            rows.append({'Category':cat, 'NIQE':NIQE, 'BRISQUE':BRISQUE,
                'Entropy':m.get('Entropy',0), 'Sharpness':m.get('Sharpness',0),
                'EdgeDensity':m.get('EdgeDensity',0), 'Contrast':m.get('Contrast',0),
                'snow_level':meta['snow_level'],
                'w_ret':meta['weights'][0],'w_dcp':meta['weights'][1],'w_dce':meta['weights'][2]})
            n_orig, _ = detect_lanes(img)
            n_enh, _ = detect_lanes(enh)
            lanes.append({'Category':cat, 'fname':fn, 'orig_lanes':n_orig, 'enh_lanes':n_enh})
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(_TABS, 'pipeline_eval.csv'), index=False, encoding='utf-8-sig')
    print('  Saved pipeline_eval.csv')
    lane_df = pd.DataFrame(lanes)
    lane_df.to_csv(os.path.join(_TABS, 'lane_detection.csv'), index=False, encoding='utf-8-sig')
    print('  Saved lane_detection.csv')
    # Box plots
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    for idx, metric in enumerate(['NIQE','BRISQUE','PIQE','Entropy']):
        ax = axes[idx//2][idx%2]
        data = [df[df['Category']==cat][metric].dropna().values for cat in CATEGORIES]
        bp = ax.boxplot(data, patch_artist=True)
        for patch, color in zip(bp['boxes'], COLORS):
            patch.set_facecolor(color)
            patch.set_alpha(0.6)
        ax.set_xticklabels(['Clear','Light','Heavy'])
        ax.set_title(f'{metric}')
        ax.grid(alpha=0.3)
    plt.suptitle('Pipeline Evaluation', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(_FIGS, 'fig_pipeline_eval.png'), dpi=200, bbox_inches='tight')
    plt.close()
    print('  Saved fig_pipeline_eval.png')
    # Lane detection chart
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for mi, cat in enumerate(CATEGORIES):
        sub = lane_df[lane_df['Category']==cat]
        axes[0].bar(mi-0.2, sub['orig_lanes'].mean(), 0.35, label='Original' if mi==0 else '', color='#95a5a6', alpha=0.7)
        axes[0].bar(mi+0.2, sub['enh_lanes'].mean(), 0.35, label='Enhanced' if mi==0 else '', color='#2ecc71', alpha=0.7)
        axes[0].set_xticks([0,1,2])
        axes[0].set_xticklabels(['Clear','Light','Heavy'])
        axes[0].set_title('Lane Detection Count')
        axes[0].legend()
        axes[0].grid(alpha=0.3)
        axes[1].bar(mi-0.2, (sub['orig_lanes']>0).mean()*100, 0.35, color='#95a5a6', alpha=0.7)
        axes[1].bar(mi+0.2, (sub['enh_lanes']>0).mean()*100, 0.35, color='#2ecc71', alpha=0.7)
        axes[1].set_xticks([0,1,2])
        axes[1].set_xticklabels(['Clear','Light','Heavy'])
        axes[1].set_title('Lane Detection Rate (%)')
        axes[1].grid(alpha=0.3)
    plt.suptitle('Lane Detection: Original vs Enhanced', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(_FIGS, 'fig_lane_detection.png'), dpi=200, bbox_inches='tight')
    plt.close()
    print('  Saved fig_lane_detection.png')
    # Wilcoxon test
    print()
    print('  Wilcoxon Signed-Rank Test:')
    wrows = []
    for cat in CATEGORIES:
        sub = df[df['Category']==cat]
        for metric in ['NIQE','BRISQUE','Entropy']:
            vals = sub[metric].dropna()
            if len(vals) > 1:
                try:
                    stat, p = wilcoxon(vals - vals.median())
                    wrows.append({'Category':cat,'Metric':metric,'stat':f'{stat:.3f}','p_value':f'{p:.4f}','sig':'Yes' if p<0.05 else 'No'})
                except:
                    pass
    wdf = pd.DataFrame(wrows)
    wdf.to_csv(os.path.join(_TABS, 'wilcoxon_results.csv'), index=False, encoding='utf-8-sig')
    print(wdf.to_string(index=False))

if __name__ == '__main__':
    run()
