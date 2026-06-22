#!/usr/bin/env python3
"""Quick demo: python examples/demo.py --input image.jpg"""

import argparse, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from snowvision.pipeline.enhancer import EnhancementPipeline

parser = argparse.ArgumentParser()
parser.add_argument("--input", "-i", required=True)
parser.add_argument("--output", "-o", default="./results")
parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
args = parser.parse_args()

pipeline = EnhancementPipeline(device=args.device, output_root=args.output)
if os.path.isfile(args.input):
    result = pipeline.process_single(args.input)
    print("Enhanced:", result["enhanced_path"])
    print("Snow level: {:.2f}".format(result["metadata"]["snow_level"]))
else:
    pipeline.process_and_evaluate(args.input)
