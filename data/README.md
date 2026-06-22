# Dataset

Organize images by snow severity:

```
data/
  train/{clear, light, heavy}/
  test/{clear, light, heavy}/
  val/{clear, light, heavy}/
  results/
```

| Split | Clear | Light | Heavy | Total |
|-------|-------|-------|-------|-------|
| Train | 2,346 | 1,654 | 1,830 | 5,830 |
| Test  | ~50   | ~50   | ~50   | ~150  |
| Val   | ~50   | ~50   | ~50   | ~150  |

Images are JPEG/PNG, RGB, from traffic cameras.
