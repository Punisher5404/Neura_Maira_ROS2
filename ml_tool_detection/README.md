# MAiRA Tool Detection ML Pipeline

This folder contains a minimal Ultralytics YOLO workflow for tool detection with the fixed class mapping:

- `0 -> screwdriver`
- `1 -> spanner`
- `2 -> saw`
- `3 -> hammer`

## Setup

```bash
cd /home/zaryab_khan/maira_ws/ml_tool_detection
python3 -m pip install -r requirements.txt
```

## Train

```bash
python3 train_yolo_tools.py --data <data.yaml> --epochs 50 --imgsz 640 --model yolov8n.pt
```

Notes:

- The dataset YAML is copied to a temporary file and rewritten so the class names always match `screwdriver, spanner, saw, hammer`.
- `best.pt` will be saved by Ultralytics under `runs/train/<name>/weights/best.pt`.

## Inference On A Folder

```bash
python3 infer_folder.py --weights runs/train/maira_tools/weights/best.pt --source <folder> --save
```

## Export

```bash
python3 export_yolo_tools.py --weights <best.pt> --format onnx
```
