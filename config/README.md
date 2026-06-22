# Configuration Guide

All pipeline parameters are externalized in `default.yaml` to allow
easy tuning across different deployment scenarios without modifying code.

## Structure

```
config/
├── default.yaml      # Default configuration (all parameters documented)
└── README.md         # This file
```

## How to Use

### Override at runtime via CLI

```bash
python scripts/enhance.py --input data/ --config config/default.yaml
```

### Custom config for different scenarios

Create a copy of `default.yaml` and override specific values:

```bash
cp config/default.yaml config/deploy.yaml
# Edit config/deploy.yaml...
python scripts/enhance.py --input data/ --config config/deploy.yaml
```

## Key Parameter Groups

| Section | Purpose | Typical Tuning |
|---------|---------|----------------|
| `pipeline.fusion` | Fusion weight computation | Adjust `temperature` for sharper/softer blending |
| `pipeline.postprocess` | Gamma correction + denoising | Tune `target_mean` for output brightness |
| `enhancement.dcp` | Dark Channel Prior dehazing | `omega` controls dehaze strength |
| `enhancement.retinex` | Illumination-reflectance separation | `msr_sigmas` for scale sensitivity |
| `enhancement.clahe` | Local contrast enhancement | Per-condition clip limits |
| `enhancement.zero_dce` | Learning-based curve estimation | `n_curves` for correction granularity |

## Parameter Inheritance

Current implementation does not auto-load YAML (pending config loader utility).
Parameters are passed through class constructors. The YAML serves as:
1. Documentation of all tunable knobs
2. Reference for default values
3. Template for custom configurations
