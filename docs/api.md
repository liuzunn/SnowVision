# SnowVision API Reference

## Models

### DCPEnhancer
```python
from snowvision.models.dcp import DCPEnhancer
e = DCPEnhancer(omega=0.95, t0=0.1, patch_size=15)
e.enhance(img, condition="clear")
```

### AdaptiveFusionEnhancer
```python
from snowvision.models.fusion import AdaptiveFusionEnhancer
e = AdaptiveFusionEnhancer(device="cpu")
img, meta = e.enhance_single(img_rgb)
# meta: {snow_level, brightness, entropy, weights: {retinex, dcp, dce}}
```

### IQAMetrics
```python
from snowvision.metrics.iqa import IQAMetrics
IQAMetrics.evaluate_all(img)
IQAMetrics.evaluate_comparison(orig, enhanced)
```

### EnhancementPipeline
```python
from snowvision.pipeline.enhancer import EnhancementPipeline
p = EnhancementPipeline(device="cpu", output_root="./results")
p.process_single("image.jpg")
p.process_batch("data/test/")
```

### Visualizer
```python
from snowvision.utils.visualizer import Visualizer
Visualizer.make_side_by_side(orig, enhanced)
Visualizer.save_comparison_grid("data/test/", "results/enhanced/", "grid.png")
```
