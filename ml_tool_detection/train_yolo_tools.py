#!/usr/bin/env python3
import argparse
import tempfile
from pathlib import Path

import yaml
from ultralytics import YOLO


CLASS_NAMES = ["screwdriver", "spanner", "saw", "hammer"]


def parse_args():
    parser = argparse.ArgumentParser(description="Train a YOLO model for MAiRA tool detection.")
    parser.add_argument("--data", required=True, help="Path to the dataset YAML file.")
    parser.add_argument("--model", default="yolov8n.pt", help="Base Ultralytics model checkpoint.")
    parser.add_argument("--epochs", type=int, default=50, help="Training epochs.")
    parser.add_argument("--imgsz", type=int, default=640, help="Training image size.")
    parser.add_argument("--batch", type=int, default=16, help="Batch size.")
    parser.add_argument("--device", default="cpu", help="Training device, e.g. cpu or 0.")
    parser.add_argument("--project", default="runs/train", help="Ultralytics project directory.")
    parser.add_argument("--name", default="maira_tools", help="Ultralytics run name.")
    parser.add_argument("--workers", type=int, default=8, help="Data loader workers.")
    parser.add_argument("--patience", type=int, default=20, help="Early stopping patience.")
    return parser.parse_args()


def build_training_yaml(dataset_yaml: Path) -> Path:
    with dataset_yaml.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)

    if not isinstance(data, dict):
        raise ValueError(f"Dataset YAML did not parse as a mapping: {dataset_yaml}")

    data["names"] = CLASS_NAMES
    data["nc"] = len(CLASS_NAMES)

    temp_dir = Path(tempfile.mkdtemp(prefix="maira_tools_data_"))
    temp_yaml = temp_dir / "data.yaml"
    with temp_yaml.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(data, handle, sort_keys=False)
    return temp_yaml


def main():
    args = parse_args()
    dataset_yaml = Path(args.data).expanduser().resolve()
    training_yaml = build_training_yaml(dataset_yaml)

    model = YOLO(args.model)
    results = model.train(
        data=str(training_yaml),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        project=args.project,
        name=args.name,
        workers=args.workers,
        patience=args.patience,
    )

    print(f"Training complete. Best weights: {results.save_dir / 'weights' / 'best.pt'}")
    print(f"Class mapping: {CLASS_NAMES}")


if __name__ == "__main__":
    main()
