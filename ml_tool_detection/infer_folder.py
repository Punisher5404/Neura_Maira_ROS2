#!/usr/bin/env python3
import argparse
from pathlib import Path

from ultralytics import YOLO


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def parse_args():
    parser = argparse.ArgumentParser(description="Run YOLO inference over a folder of images.")
    parser.add_argument("--weights", required=True, help="Path to the trained YOLO weights.")
    parser.add_argument("--source", required=True, help="Folder containing input images.")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold.")
    parser.add_argument("--iou", type=float, default=0.45, help="IoU threshold.")
    parser.add_argument("--device", default="cpu", help="Inference device, e.g. cpu or 0.")
    parser.add_argument("--imgsz", type=int, default=640, help="Inference image size.")
    parser.add_argument("--project", default="runs/predict", help="Ultralytics output directory.")
    parser.add_argument("--name", default="maira_tools_demo", help="Ultralytics output run name.")
    parser.add_argument("--save", action="store_true", help="Save rendered predictions.")
    return parser.parse_args()


def list_images(source_dir: Path):
    return sorted(path for path in source_dir.iterdir() if path.suffix.lower() in IMAGE_EXTENSIONS)


def main():
    args = parse_args()
    source_dir = Path(args.source).expanduser().resolve()
    image_paths = list_images(source_dir)
    if not image_paths:
        raise FileNotFoundError(f"No images found in {source_dir}")

    model = YOLO(str(Path(args.weights).expanduser().resolve()))
    results = model.predict(
        source=[str(path) for path in image_paths],
        conf=args.conf,
        iou=args.iou,
        device=args.device,
        imgsz=args.imgsz,
        project=args.project,
        name=args.name,
        save=args.save,
    )

    for result in results:
        boxes = result.boxes
        count = 0 if boxes is None else len(boxes)
        print(f"{Path(result.path).name}: {count} detections")

    if args.save:
        print(f"Saved demo predictions under {Path(args.project) / args.name}")


if __name__ == "__main__":
    main()
