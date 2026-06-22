"""Main enhancement pipeline orchestrator."""

import os
import time
import logging
import csv
import numpy as np
from snowvision.models.fusion import AdaptiveFusionEnhancer
from snowvision.metrics.iqa import IQAMetrics
from snowvision.utils.io_utils import ImageIO
from snowvision.utils.visualizer import Visualizer
from snowvision.utils.logger import get_logger

logger = get_logger("snowvision.pipeline")

class EnhancementPipeline:
    """End-to-end enhancement pipeline.

    Orchestrates load, classify, enhance, evaluate, visualize, save.
    """

    def __init__(self, classifier_model_path=None, device="cpu", output_root="./results"):
        self.enhancer = AdaptiveFusionEnhancer(classifier_model_path, device)
        self.output_root = output_root

    def process_single(self, img_path):
        """Process a single image through the full pipeline."""
        logger.info("Processing: %s", img_path)
        start = time.time()
        img = ImageIO.load(img_path)
        enhanced, meta = self.enhancer.enhance_single(img)
        scores_orig = IQAMetrics.evaluate_all(img, condition="original")
        scores_enh = IQAMetrics.evaluate_all(enhanced, condition="enhanced")
        rel_path = os.path.basename(img_path)
        enh_path = os.path.join(self.output_root, "enhanced", rel_path)
        ImageIO.save(enh_path, enhanced)
        report = Visualizer.save_full_report(img_path, enh_path, meta, scores_orig, scores_enh, self.output_root)
        elapsed = time.time() - start
        logger.info("  Done: %.2fs | snow=%.2f | NIQE %.2f->%.2f",
                     elapsed, meta["snow_level"],
                     scores_orig.get("niqe", -1), scores_enh.get("niqe", -1))
        return {"input_path": img_path, "enhanced_path": enh_path,
                "metadata": meta, "scores_original": scores_orig,
                "scores_enhanced": scores_enh, "visual_report": report,
                "elapsed_seconds": elapsed}

    def process_batch(self, input_path, recursive=False):
        """Process all images in a directory."""
        image_paths = ImageIO.collect(input_path, recursive)
        if not image_paths:
            logger.warning("No images found at %s", input_path)
            return []
        logger.info("Batch processing %d images from %s", len(image_paths), input_path)
        results = []
        total_start = time.time()
        for img_path in image_paths:
            try:
                results.append(self.process_single(img_path))
            except Exception as e:
                logger.error("Failed: %s - %s", img_path, e)
        total = time.time() - total_start
        logger.info("Batch complete: %d/%d in %.2fs", len(results), len(image_paths), total)
        return results

    def process_and_evaluate(self, input_path, recursive=False):
        """Process images and generate CSV evaluation report."""
        results = self.process_batch(input_path, recursive)
        report_path = os.path.join(self.output_root, "pipeline_report.csv")
        os.makedirs(self.output_root, exist_ok=True)
        rows = []
        for r in results:
            row = {"filename": os.path.basename(r["input_path"])}
            row["snow_level"] = r["metadata"]["snow_level"]
            for k, v in r["scores_original"].items():
                if k != "Condition": row[k + "_orig"] = v
            for k, v in r["scores_enhanced"].items():
                if k != "Condition": row[k + "_enh"] = v
            row["elapsed_s"] = round(r["elapsed_seconds"], 2)
            rows.append(row)
        if rows:
            with open(report_path, "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                w.writeheader()
                w.writerows(rows)
            logger.info("Report saved: %s (%d images)", report_path, len(rows))
        return report_path