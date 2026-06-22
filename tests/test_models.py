"""Unit tests for SnowVision."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np

def _img(h=224, w=224):
    return np.random.randint(0, 256, (h, w, 3), dtype=np.uint8)

class TestDCP:
    def test_enhance(self):
        from snowvision.models.dcp import DCPEnhancer
        e = DCPEnhancer()
        for c in ["clear", "light", "heavy"]:
            out = e.enhance(_img(160, 120), c)
            assert out.shape == (160, 120, 3)
            assert out.dtype == np.uint8
    def test_invalid(self):
        from snowvision.models.dcp import DCPEnhancer
        try:
            DCPEnhancer().enhance(_img(), "unknown")
            assert False
        except ValueError: pass

class TestClassifier:
    def test_features(self):
        from snowvision.models.classifier import compute_image_features, compute_fusion_weights
        b, e = compute_image_features(_img(64, 64))
        assert 0 <= b <= 1
        assert 0 <= e <= 1
        wr, wd, wz = compute_fusion_weights(0.5, 0.5, 0.5)
        assert abs(wr + wd + wz - 1.0) < 1e-6

class TestFusion:
    def test_enhance(self):
        from snowvision.models.fusion import AdaptiveFusionEnhancer
        e = AdaptiveFusionEnhancer(device="cpu")
        out, m = e.enhance_single(_img(100, 80))
        assert out.shape == (100, 80, 3)
        assert "snow_level" in m

class TestMetrics:
    def test_basic(self):
        from snowvision.metrics.iqa import IQAMetrics
        s = IQAMetrics.sharpness(_img())
        assert s >= 0
        e = IQAMetrics.entropy(_img())
        assert 0 < e <= 8
        r = IQAMetrics.evaluate_all(_img(64, 64))
        for k in ["sharpness", "entropy", "edge_density", "contrast"]:
            assert k in r

class TestPipeline:
    def test_process_single(self, tmp_path):
        from snowvision.pipeline.enhancer import EnhancementPipeline
        from PIL import Image
        tmp_img = str(tmp_path / "test.jpg")
        Image.fromarray(_img(80, 60)).save(tmp_img)
        p = EnhancementPipeline(device="cpu", output_root=str(tmp_path))
        r = p.process_single(tmp_img)
        assert "enhanced_path" in r
        assert "scores_original" in r
        assert r["metadata"]["snow_level"] >= 0

if __name__ == "__main__":
    import pytest
    pytest.main([__file__, "-v"])