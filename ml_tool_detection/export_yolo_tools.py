#!/usr/bin/env python3
import argparse
from pathlib import Path

from ultralytics import YOLO


def parse_args():
    parser = argparse.ArgumentParser(description="Export a trained YOLO model.")
    parser.add_argument("--weights", required=True, help="Path to best.pt or another YOLO checkpoint.")
    parser.add_argument("--format", default="onnx", help="Export format, e.g. onnx, torchscript.")
    parser.add_argument("--imgsz", type=int, default=640, help="Export image size.")
    parser.add_argument("--device", default="cpu", help="Export device, e.g. cpu or 0.")
    parser.add_argument("--half", action="store_true", help="Enable FP16 export when supported.")
    parser.add_argument("--dynamic", action="store_true", help="Enable dynamic axes when supported.")
    return parser.parse_args()


def main():
    args = parse_args()
    weights_path = Path(args.weights).expanduser().resolve()
    model = YOLO(str(weights_path))
    exported = model.export(
        format=args.format,
        imgsz=args.imgsz,
        device=args.device,
        half=args.half,
        dynamic=args.dynamic,
    )
    print(f"Export complete: {exported}")


if __name__ == "__main__":
    main()
