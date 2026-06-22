"""Visualization utilities for generating comparison figures and reports.

Provides reusable functions for:
- Side-by-side before/after image comparisons
- Multi-pair comparison grids (README-ready)
- Metric comparison bar charts
- Fusion weight pie charts
- Full per-image visual reports
"""

import os
import logging

import numpy as np
from PIL import Image

from snowvision.utils.io_utils import ImageIO

logger = logging.getLogger("snowvision.visualizer")


class Visualizer:
    """Utilities for generating project visualizations and reports."""

    # ------------------------------------------------------------------
    # Image-level comparisons
    # ------------------------------------------------------------------

    @staticmethod
    def make_side_by_side(orig: np.ndarray, enh: np.ndarray) -> np.ndarray:
        """Create a side-by-side comparison image (original | enhanced).

        Automatically resizes both images to the same height.
        """
        h = max(orig.shape[0], enh.shape[0])
        orig_r = np.array(
            Image.fromarray(orig).resize(
                (int(orig.shape[1] * h / orig.shape[0]), h), Image.LANCZOS
            )
        )
        enh_r = np.array(
            Image.fromarray(enh).resize(
                (int(enh.shape[1] * h / enh.shape[0]), h), Image.LANCZOS
            )
        )
        sep = 4
        canvas = np.zeros(
            (h, orig_r.shape[1] + sep + enh_r.shape[1], 3), dtype=np.uint8
        )
        canvas[:, : orig_r.shape[1]] = orig_r
        canvas[:, orig_r.shape[1] : orig_r.shape[1] + sep] = [255, 255, 255]
        canvas[:, orig_r.shape[1] + sep :] = enh_r
        return canvas

    @staticmethod
    def save_comparison_grid(
        orig_dir: str,
        enh_dir: str,
        output_path: str,
        max_pairs: int = 12,
        rows: int = 2,
        cols: int = 3,
        dpi: int = 150,
    ) -> str:
        """Create a grid of before/after comparisons and save to file.

        Parameters
        ----------
        orig_dir : str
            Directory containing original images.
        enh_dir : str
            Directory containing enhanced images.
        output_path : str
            Where to save the output PNG.
        max_pairs : int
            Maximum number of comparison pairs to include.
        rows, cols : int
            Grid dimensions.
        dpi : int
            Output image resolution.

        Returns
        -------
        str
            Path to the saved grid image.
        """
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        pairs = ImageIO.find_matching_pairs(orig_dir, enh_dir, max_pairs)
        if not pairs:
            logger.error("No matching pairs found between %s and %s", orig_dir, enh_dir)
            return ""

        n = len(pairs)
        cols = cols or min(3, n)
        rows = min(rows, int(np.ceil(n / cols)))
        fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 3 * rows))
        axes = axes.flatten() if rows > 1 or cols > 1 else [axes]

        for i in range(rows * cols):
            ax = axes[i]
            if i < n:
                orig_p, enh_p = pairs[i]
                comp = Visualizer.make_side_by_side(
                    ImageIO.load(orig_p), ImageIO.load(enh_p)
                )
                ax.imshow(comp)
                ax.set_title(os.path.basename(orig_p), fontsize=9, fontweight="bold")
                cw = comp.shape[1]
                ax.text(
                    cw * 0.15, 20, "Original", color="white", fontsize=8,
                    fontweight="bold", bbox=dict(facecolor="black", alpha=0.5, pad=2),
                )
                ax.text(
                    cw * 0.65, 20, "Enhanced", color="white", fontsize=8,
                    fontweight="bold", bbox=dict(facecolor="black", alpha=0.5, pad=2),
                )
                ax.axis("off")
            else:
                ax.axis("off")

        plt.tight_layout()
        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
        plt.savefig(output_path, dpi=dpi, bbox_inches="tight")
        plt.close()
        logger.info("Comparison grid saved: %s (%d pairs)", output_path, n)
        return output_path

    # ------------------------------------------------------------------
    # Metric charts
    # ------------------------------------------------------------------

    @staticmethod
    def save_metrics_chart(
        scores_orig: dict,
        scores_enh: dict,
        output_path: str,
        title: str = "Image Quality Metrics Comparison",
    ) -> str:
        """Create a grouped bar chart comparing before/after metrics.

        Parameters
        ----------
        scores_orig : dict
            Metric name → value for original image.
        scores_enh : dict
            Metric name → value for enhanced image.
        output_path : str
            Path to save the chart PNG.
        title : str
            Chart title.

        Returns
        -------
        str
            Path to the saved chart, or "" on failure.
        """
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        # Filter metrics present in both
        common = {k for k in scores_orig if k in scores_enh}
        # Exclude non-numeric keys
        exclude = {"Condition", "filename"}
        metrics = sorted(
            [k for k in common if k not in exclude and isinstance(scores_orig[k], (int, float))]
        )
        if not metrics:
            logger.warning("No common numeric metrics to plot")
            return ""

        x = np.arange(len(metrics))
        width = 0.35

        fig, ax = plt.subplots(figsize=(10, 5))
        bars_orig = ax.bar(
            x - width / 2,
            [scores_orig[m] for m in metrics],
            width,
            label="Original",
            color="#95a5a6",
            alpha=0.8,
        )
        bars_enh = ax.bar(
            x + width / 2,
            [scores_enh[m] for m in metrics],
            width,
            label="Enhanced",
            color="#2ecc71",
            alpha=0.8,
        )

        ax.set_xticks(x)
        ax.set_xticklabels(metrics, rotation=30, ha="right", fontsize=10)
        ax.set_ylabel("Score")
        ax.set_title(title, fontsize=13, fontweight="bold")
        ax.legend(fontsize=10)
        ax.grid(axis="y", alpha=0.3)

        # Annotate values on bars
        for bar in bars_orig:
            height = bar.get_height()
            if height > 0:
                ax.annotate(
                    f"{height:.2f}",
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha="center", va="bottom", fontsize=7,
                )
        for bar in bars_enh:
            height = bar.get_height()
            if height > 0:
                ax.annotate(
                    f"{height:.2f}",
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha="center", va="bottom", fontsize=7,
                )

        plt.tight_layout()
        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
        plt.savefig(output_path, dpi=150, bbox_inches="tight")
        plt.close()
        logger.info("Metrics chart saved: %s", output_path)
        return output_path

    # ------------------------------------------------------------------
    # Fusion weight visualization
    # ------------------------------------------------------------------

    @staticmethod
    def save_weight_pie(
        weights: dict,
        output_path: str,
        title: str = "Fusion Weight Distribution",
    ) -> str:
        """Create a pie chart showing fusion weight distribution.

        Parameters
        ----------
        weights : dict
            Branch name → weight value (e.g. {"retinex": 0.4, "dcp": 0.3, "dce": 0.3}).
        output_path : str
            Path to save the chart PNG.

        Returns
        -------
        str
            Path to the saved chart, or "" on failure.
        """
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        labels = list(weights.keys())
        values = [weights[k] for k in labels]
        colors = ["#3498db", "#e74c3c", "#2ecc71"]

        fig, ax = plt.subplots(figsize=(6, 6))
        wedges, texts, autotexts = ax.pie(
            values,
            labels=labels,
            autopct="%1.1f%%",
            colors=colors[: len(labels)],
            startangle=90,
            explode=[0.05] * len(labels),
            textprops={"fontsize": 11, "fontweight": "bold"},
        )
        for t in autotexts:
            t.set_color("white")
            t.set_fontweight("bold")
        ax.set_title(title, fontsize=13, fontweight="bold")

        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
        plt.savefig(output_path, dpi=150, bbox_inches="tight")
        plt.close()
        logger.info("Weight pie chart saved: %s", output_path)
        return output_path

    # ------------------------------------------------------------------
    # Full report
    # ------------------------------------------------------------------

    @staticmethod
    def save_full_report(
        orig_path: str,
        enh_path: str,
        meta: dict,
        scores_orig: dict,
        scores_enh: dict,
        output_dir: str,
    ) -> dict:
        """Generate a complete visual report for an enhanced image.

        Creates:
        - side_by_side.png : Before/after comparison
        - metrics.png : Bar chart of metric improvements
        - weights.png : Pie chart of fusion weights

        Parameters
        ----------
        orig_path : str
            Path to original image.
        enh_path : str
            Path to enhanced image.
        meta : dict
            Metadata from enhancer (snow_level, weights).
        scores_orig : dict
            IQA scores for original image.
        scores_enh : dict
            IQA scores for enhanced image.
        output_dir : str
            Directory to save report figures.

        Returns
        -------
        dict
            {"side_by_side": ..., "metrics_chart": ..., "weight_pie": ...}
            with paths to each generated file.
        """
        base_name = os.path.splitext(os.path.basename(orig_path))[0]
        out_dir = os.path.join(output_dir, base_name)
        os.makedirs(out_dir, exist_ok=True)

        orig_img = ImageIO.load(orig_path)
        enh_img = ImageIO.load(enh_path)

        # 1. Side-by-side comparison
        comp = Visualizer.make_side_by_side(orig_img, enh_img)
        sbs_path = os.path.join(out_dir, "side_by_side.png")
        ImageIO.save(sbs_path, comp)

        # 2. Metrics chart
        mc_path = os.path.join(out_dir, "metrics.png")
        Visualizer.save_metrics_chart(scores_orig, scores_enh, mc_path)

        # 3. Fusion weight pie
        wp_path = os.path.join(out_dir, "weights.png")
        Visualizer.save_weight_pie(meta.get("weights", {}), wp_path)

        logger.info("Full report saved to %s", out_dir)
        return {
            "side_by_side": sbs_path,
            "metrics_chart": mc_path,
            "weight_pie": wp_path,
        }
