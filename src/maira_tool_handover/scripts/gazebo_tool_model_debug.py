#!/usr/bin/env python3
from __future__ import annotations

import csv
import json
import math
import os
import ast
import re
import shutil
import signal
import subprocess
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import onnxruntime as ort
import yaml


WORKSPACE = Path("/home/zaryab_khan/maira_ws")
TOOLS_DIR = WORKSPACE / "src" / "maira_tool_handover" / "models"
OUTPUT_ROOT = WORKSPACE / "generated" / "tool_model_debug"
IMAGES_DIR = OUTPUT_ROOT / "images"
CROPS_DIR = OUTPUT_ROOT / "crops"
PREDICTIONS_DIR = OUTPUT_ROOT / "predictions"
WORLDS_DIR = OUTPUT_ROOT / "worlds"
RESULTS_CSV = OUTPUT_ROOT / "model_debug_results.csv"
SUMMARY_JSON = OUTPUT_ROOT / "model_debug_summary.json"
MODEL_PATH = Path("/home/zaryab_khan/models/tools/best.onnx")
DATA_YAML = Path("/home/zaryab_khan/models/tools/data.yaml")
WORLD_NAME = "tool_debug"
IMAGE_TOPIC = "/tool_debug_camera/image"
TOOL_CENTER = np.array([0.0, 0.0, 0.14], dtype=np.float64)
PLATFORM_CENTER = np.array([0.0, 0.0, 0.05], dtype=np.float64)
PLATFORM_SIZE = np.array([0.40, 0.40, 0.10], dtype=np.float64)
CAMERA_HFOV = 1.047
IMAGE_WIDTH = 640
IMAGE_HEIGHT = 480
THRESHOLDS = [0.10, 0.25, 0.40, 0.60]
CLASS_MAP = ["wrench", "screw", "screwdriver", "hammer", "plier"]
VARIANTS = {
    "original": {
        "wrench": TOOLS_DIR / "wrench" / "wrench.sdf",
        "screw": TOOLS_DIR / "screw" / "screw.sdf",
        "screwdriver": TOOLS_DIR / "screwdriver" / "screwdriver.sdf",
        "hammer": TOOLS_DIR / "hammer" / "hammer.sdf",
        "plier": TOOLS_DIR / "plier" / "plier.sdf",
    },
    "dark": {
        "wrench": TOOLS_DIR / "validation_dark" / "wrench_dark.sdf",
        "screw": TOOLS_DIR / "validation_dark" / "screw_dark.sdf",
        "screwdriver": TOOLS_DIR / "validation_dark" / "screwdriver_dark.sdf",
        "hammer": TOOLS_DIR / "validation_dark" / "hammer_dark.sdf",
        "plier": TOOLS_DIR / "validation_dark" / "plier_dark.sdf",
    },
}

VIEW_SPECS = [
    {"name": "top", "camera": np.array([0.0, 0.0, 0.88], dtype=np.float64), "yaw_deg": 0.0, "tool_yaw_deg": 0.0},
    {"name": "top", "camera": np.array([0.0, 0.0, 0.88], dtype=np.float64), "yaw_deg": 0.0, "tool_yaw_deg": 45.0},
    {"name": "top", "camera": np.array([0.0, 0.0, 0.88], dtype=np.float64), "yaw_deg": 0.0, "tool_yaw_deg": 90.0},
    {"name": "top", "camera": np.array([0.0, 0.0, 0.88], dtype=np.float64), "yaw_deg": 0.0, "tool_yaw_deg": 135.0},
    {"name": "oblique", "camera": np.array([0.55, -0.42, 0.58], dtype=np.float64), "yaw_deg": 0.0, "tool_yaw_deg": 0.0},
    {"name": "oblique", "camera": np.array([0.55, -0.42, 0.58], dtype=np.float64), "yaw_deg": 0.0, "tool_yaw_deg": 90.0},
    {"name": "side", "camera": np.array([0.78, 0.0, 0.28], dtype=np.float64), "yaw_deg": 0.0, "tool_yaw_deg": 0.0},
    {"name": "side", "camera": np.array([0.78, 0.0, 0.28], dtype=np.float64), "yaw_deg": 0.0, "tool_yaw_deg": 90.0},
]


@dataclass
class RenderItem:
    image_path: Path
    crop_path: Path
    expected_class: str
    variant: str
    view_angle: str
    yaw_deg: float
    tool_yaw_deg: float


def ensure_clean_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def look_at_rpy(camera_xyz: np.ndarray, target_xyz: np.ndarray) -> tuple[float, float, float]:
    forward = target_xyz - camera_xyz
    forward = forward / np.linalg.norm(forward)
    world_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    if abs(np.dot(forward, world_up)) > 0.98:
        world_up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    y_axis = np.cross(world_up, forward)
    y_axis = y_axis / np.linalg.norm(y_axis)
    z_axis = np.cross(forward, y_axis)
    rotation = np.column_stack((forward, y_axis, z_axis))
    yaw = math.atan2(rotation[1, 0], rotation[0, 0])
    pitch = math.atan2(-rotation[2, 0], math.sqrt(rotation[2, 1] ** 2 + rotation[2, 2] ** 2))
    roll = math.atan2(rotation[2, 1], rotation[2, 2])
    return roll, pitch, yaw


def platform_model_sdf() -> str:
    sx, sy, sz = PLATFORM_SIZE.tolist()
    return f"""
<model name="debug_platform">
  <static>true</static>
  <self_collide>false</self_collide>
  <link name="link">
    <visual name="visual">
      <geometry>
        <box><size>{sx:.6f} {sy:.6f} {sz:.6f}</size></box>
      </geometry>
      <material>
        <ambient>0.55 0.55 0.58 1</ambient>
        <diffuse>0.65 0.65 0.68 1</diffuse>
        <specular>0.10 0.10 0.10 1</specular>
      </material>
    </visual>
  </link>
</model>
""".strip()


def camera_model_sdf(camera_xyz: np.ndarray, target_xyz: np.ndarray, yaw_deg: float) -> str:
    roll, pitch, yaw = look_at_rpy(camera_xyz, target_xyz)
    yaw += math.radians(yaw_deg)
    x, y, z = camera_xyz.tolist()
    return f"""
<model name="debug_camera">
  <static>true</static>
  <pose>{x:.6f} {y:.6f} {z:.6f} {roll:.6f} {pitch:.6f} {yaw:.6f}</pose>
  <link name="link">
    <sensor name="camera" type="camera">
      <always_on>true</always_on>
      <update_rate>15</update_rate>
      <visualize>false</visualize>
      <topic>{IMAGE_TOPIC}</topic>
      <camera>
        <horizontal_fov>{CAMERA_HFOV:.6f}</horizontal_fov>
        <image>
          <width>{IMAGE_WIDTH}</width>
          <height>{IMAGE_HEIGHT}</height>
          <format>R8G8B8</format>
        </image>
        <clip>
          <near>0.02</near>
          <far>5.0</far>
        </clip>
      </camera>
    </sensor>
  </link>
</model>
""".strip()


def tool_model_instance(source_path: Path, *, model_name: str, tool_yaw_deg: float) -> str:
    root = ET.parse(source_path).getroot()
    model = root.find("model")
    if model is None:
        raise RuntimeError(f"Missing <model> in {source_path}")
    model.attrib["name"] = model_name

    for child in list(model):
        if child.tag == "pose":
            model.remove(child)
    pose = ET.Element("pose")
    pose.text = f"{TOOL_CENTER[0]:.6f} {TOOL_CENTER[1]:.6f} {TOOL_CENTER[2]:.6f} 0 0 {math.radians(tool_yaw_deg):.6f}"
    model.insert(0, pose)

    def remove_children(parent: ET.Element, tag: str) -> None:
        for child in list(parent):
            if child.tag == tag:
                parent.remove(child)

    static = model.find("static")
    if static is None:
        static = ET.SubElement(model, "static")
    static.text = "true"

    for tag, value in (("self_collide", "false"), ("allow_auto_disable", "true")):
        node = model.find(tag)
        if node is None:
            node = ET.SubElement(model, tag)
        node.text = value

    for link in model.findall("link"):
        gravity = link.find("gravity")
        if gravity is None:
            gravity = ET.SubElement(link, "gravity")
        gravity.text = "false"
        kinematic = link.find("kinematic")
        if kinematic is None:
            kinematic = ET.SubElement(link, "kinematic")
        kinematic.text = "true"
        remove_children(link, "collision")
        for sensor in list(link.findall("sensor")):
            if sensor.attrib.get("type") == "contact":
                link.remove(sensor)

    return ET.tostring(model, encoding="unicode")


def world_sdf(tool_model_xml: str, camera_model_xml: str) -> str:
    platform = platform_model_sdf()
    return f"""<?xml version="1.0" ?>
<sdf version="1.9">
  <world name="{WORLD_NAME}">
    <physics name="default_physics" type="ode">
      <max_step_size>0.01</max_step_size>
      <real_time_factor>1.0</real_time_factor>
      <real_time_update_rate>100</real_time_update_rate>
    </physics>
    <plugin filename="gz-sim-physics-system" name="gz::sim::systems::Physics"/>
    <plugin filename="gz-sim-user-commands-system" name="gz::sim::systems::UserCommands"/>
    <plugin filename="gz-sim-scene-broadcaster-system" name="gz::sim::systems::SceneBroadcaster"/>
    <plugin filename="gz-sim-sensors-system" name="gz::sim::systems::Sensors">
      <render_engine>ogre2</render_engine>
    </plugin>
    <light type="directional" name="sun">
      <cast_shadows>true</cast_shadows>
      <pose>0 0 10 0 0 0</pose>
      <diffuse>1 1 1 1</diffuse>
      <specular>0.5 0.5 0.5 1</specular>
      <direction>-0.4 0.2 -1.0</direction>
    </light>
    <model name="background_plane">
      <static>true</static>
      <link name="link">
        <visual name="visual">
          <geometry>
            <plane><normal>0 0 1</normal><size>4 4</size></plane>
          </geometry>
          <material>
            <ambient>0.90 0.90 0.90 1</ambient>
            <diffuse>0.90 0.90 0.90 1</diffuse>
            <specular>0.10 0.10 0.10 1</specular>
          </material>
        </visual>
      </link>
    </model>
    {platform}
    {tool_model_xml}
    {camera_model_xml}
  </world>
</sdf>
"""


def start_process(command: str) -> subprocess.Popen[str]:
    return subprocess.Popen(
        ["bash", "-lc", command],
        cwd=str(WORKSPACE),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        text=True,
        preexec_fn=os.setsid,
    )


def stop_process(process: subprocess.Popen[str] | None) -> None:
    if process is None or process.poll() is not None:
        return
    try:
        os.killpg(os.getpgid(process.pid), signal.SIGINT)
        process.wait(timeout=5.0)
    except Exception:
        try:
            os.killpg(os.getpgid(process.pid), signal.SIGKILL)
        except Exception:
            pass


def capture_image(world_file: Path, output_path: Path) -> bool:
    sim = start_process(f"source /opt/ros/jazzy/setup.bash && gz sim -s -r {world_file}")
    success = False
    try:
        time.sleep(2.5)
        result = subprocess.run(
            ["bash", "-lc", f"source /opt/ros/jazzy/setup.bash && timeout 12 gz topic -e -n 1 -t {IMAGE_TOPIC}"],
            cwd=str(WORKSPACE),
            capture_output=True,
            text=True,
            timeout=16.0,
        )
        if result.returncode == 0:
            success = save_gz_image_message(result.stdout, output_path)
    finally:
        stop_process(sim)
    return success


def save_gz_image_message(message_text: str, output_path: Path) -> bool:
    width_match = re.search(r"width:\s+(\d+)", message_text)
    height_match = re.search(r"height:\s+(\d+)", message_text)
    step_match = re.search(r"step:\s+(\d+)", message_text)
    data_match = re.search(r'data:\s+"(.*)"\s+pixel_format_type:', message_text, re.DOTALL)
    if not (width_match and height_match and step_match and data_match):
        return False

    width = int(width_match.group(1))
    height = int(height_match.group(1))
    step = int(step_match.group(1))
    payload = ast.literal_eval('"' + data_match.group(1) + '"').encode("latin1")
    expected_size = height * step
    channels = step // width
    if len(payload) < expected_size or channels not in (3, 4):
        return False

    array = np.frombuffer(payload[:expected_size], dtype=np.uint8).reshape((height, width, channels))
    rgb = array[:, :, :3]
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    return bool(cv2.imwrite(str(output_path), bgr))


def center_crop(image_path: Path, crop_path: Path) -> None:
    image = cv2.imread(str(image_path))
    if image is None:
        raise RuntimeError(f"Failed to read image: {image_path}")
    h, w = image.shape[:2]
    side = min(h, w, 384)
    x0 = (w - side) // 2
    y0 = (h - side) // 2
    crop = image[y0:y0 + side, x0:x0 + side]
    cv2.imwrite(str(crop_path), crop)


class OnnxToolDetector:
    def __init__(self, model_path: Path, data_yaml: Path, input_size: int = 640, iou_threshold: float = 0.45) -> None:
        self.model_path = model_path
        self.data_yaml = data_yaml
        self.input_size = input_size
        self.iou_threshold = iou_threshold
        with data_yaml.open("r", encoding="utf-8") as handle:
            data = yaml.safe_load(handle) or {}
        names = data.get("names", CLASS_MAP)
        if isinstance(names, dict):
            self.class_names = [str(names[idx]) for idx in sorted(names.keys(), key=int)]
        else:
            self.class_names = [str(name) for name in names]
        self.session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name

    def preprocess(self, image_bgr: np.ndarray) -> tuple[np.ndarray, float, float, float]:
        height, width = image_bgr.shape[:2]
        ratio = min(self.input_size / width, self.input_size / height)
        resized_width = int(round(width * ratio))
        resized_height = int(round(height * ratio))
        resized = cv2.resize(image_bgr, (resized_width, resized_height), interpolation=cv2.INTER_LINEAR)
        canvas = np.full((self.input_size, self.input_size, 3), 114, dtype=np.uint8)
        pad_x = (self.input_size - resized_width) / 2.0
        pad_y = (self.input_size - resized_height) / 2.0
        x0 = int(round(pad_x))
        y0 = int(round(pad_y))
        canvas[y0:y0 + resized_height, x0:x0 + resized_width] = resized
        rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        chw = np.transpose(rgb, (2, 0, 1))
        return np.expand_dims(chw, axis=0), ratio, pad_x, pad_y

    def predict(self, image_path: Path, confidence_threshold: float) -> list[dict[str, Any]]:
        image = cv2.imread(str(image_path))
        if image is None:
            raise RuntimeError(f"Failed to read image: {image_path}")
        input_tensor, ratio, pad_x, pad_y = self.preprocess(image)
        output = self.session.run([self.output_name], {self.input_name: input_tensor})[0]
        predictions = np.squeeze(output, axis=0).T
        boxes_xyxy: list[list[int]] = []
        confidences: list[float] = []
        class_ids: list[int] = []
        for row in predictions:
            class_scores = row[4:]
            class_id = int(np.argmax(class_scores))
            confidence = float(class_scores[class_id])
            if confidence < confidence_threshold:
                continue
            cx, cy, w, h = row[:4]
            x1 = (cx - 0.5 * w - pad_x) / ratio
            y1 = (cy - 0.5 * h - pad_y) / ratio
            x2 = (cx + 0.5 * w - pad_x) / ratio
            y2 = (cy + 0.5 * h - pad_y) / ratio
            x1 = int(np.clip(round(x1), 0, image.shape[1] - 1))
            y1 = int(np.clip(round(y1), 0, image.shape[0] - 1))
            x2 = int(np.clip(round(x2), 0, image.shape[1] - 1))
            y2 = int(np.clip(round(y2), 0, image.shape[0] - 1))
            if x2 <= x1 or y2 <= y1:
                continue
            boxes_xyxy.append([x1, y1, x2, y2])
            confidences.append(confidence)
            class_ids.append(class_id)

        if not boxes_xyxy:
            return []

        nms_boxes = [[x1, y1, x2 - x1, y2 - y1] for x1, y1, x2, y2 in boxes_xyxy]
        kept = cv2.dnn.NMSBoxes(nms_boxes, confidences, confidence_threshold, self.iou_threshold)
        if len(kept) == 0:
            return []

        detections = []
        for index in np.array(kept).reshape(-1):
            class_id = class_ids[int(index)]
            detections.append(
                {
                    "class_id": class_id,
                    "class_name": self.class_names[class_id] if 0 <= class_id < len(self.class_names) else str(class_id),
                    "confidence": float(confidences[int(index)]),
                    "bbox_xyxy": boxes_xyxy[int(index)],
                }
            )
        detections.sort(key=lambda item: item["confidence"], reverse=True)
        return detections


def annotate_image(image_path: Path, detections: list[dict[str, Any]], output_path: Path) -> None:
    image = cv2.imread(str(image_path))
    if image is None:
        raise RuntimeError(f"Failed to read image: {image_path}")
    for det in detections:
        x1, y1, x2, y2 = det["bbox_xyxy"]
        label = f"{det['class_name']} {det['confidence']:.2f}"
        cv2.rectangle(image, (x1, y1), (x2, y2), (0, 220, 0), 2)
        cv2.putText(image, label, (x1, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 220, 0), 2)
    cv2.imwrite(str(output_path), image)


def all_detections_text(detections: list[dict[str, Any]]) -> str:
    if not detections:
        return ""
    return ";".join(f"{det['class_name']}:{det['confidence']:.3f}" for det in detections)


def generate_dataset() -> list[RenderItem]:
    if OUTPUT_ROOT.exists():
        shutil.rmtree(OUTPUT_ROOT)
    ensure_clean_dir(OUTPUT_ROOT)
    IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    CROPS_DIR.mkdir(parents=True, exist_ok=True)
    PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)
    WORLDS_DIR.mkdir(parents=True, exist_ok=True)

    items: list[RenderItem] = []
    shot_index = 0
    for variant_name, variant_models in VARIANTS.items():
        for tool_name in CLASS_MAP:
            for view_index, view in enumerate(VIEW_SPECS):
                tool_model_xml = tool_model_instance(
                    variant_models[tool_name],
                    model_name=f"{tool_name}_{variant_name}_{view_index}",
                    tool_yaw_deg=view["tool_yaw_deg"],
                )
                camera_model_xml = camera_model_sdf(view["camera"], TOOL_CENTER, view["yaw_deg"])
                world_file = WORLDS_DIR / f"{tool_name}_{variant_name}_{view_index:03d}.sdf"
                world_file.write_text(world_sdf(tool_model_xml, camera_model_xml), encoding="utf-8")

                image_path = IMAGES_DIR / f"{tool_name}_{variant_name}_view_{view_index:03d}.png"
                crop_path = CROPS_DIR / f"{tool_name}_{variant_name}_view_{view_index:03d}_crop.png"
                success = capture_image(world_file, image_path)
                if not success:
                    raise RuntimeError(f"Failed to capture image for {tool_name} {variant_name} view {view_index}")
                center_crop(image_path, crop_path)
                items.append(
                    RenderItem(
                        image_path=image_path,
                        crop_path=crop_path,
                        expected_class=tool_name,
                        variant=variant_name,
                        view_angle=view["name"],
                        yaw_deg=float(view["yaw_deg"]),
                        tool_yaw_deg=float(view["tool_yaw_deg"]),
                    )
                )
                shot_index += 1
                print(f"CAPTURED {shot_index}: {image_path.name}")
    return items


def run_predictions(items: list[RenderItem]) -> dict[str, Any]:
    detector = OnnxToolDetector(MODEL_PATH, DATA_YAML)
    rows: list[dict[str, Any]] = []

    for threshold in THRESHOLDS:
        for image_kind in ("full", "crop"):
            for item in items:
                image_path = item.image_path if image_kind == "full" else item.crop_path
                detections = detector.predict(image_path, threshold)
                top = detections[0] if detections else None
                expected = item.expected_class
                detected = top is not None
                top_class = top["class_name"] if top else ""
                top_conf = float(top["confidence"]) if top else math.nan
                correct = detected and top_class == expected
                wrong = detected and top_class != expected

                pred_dir = PREDICTIONS_DIR / f"thr_{threshold:.2f}" / image_kind / item.variant / expected
                pred_dir.mkdir(parents=True, exist_ok=True)
                annotated_path = pred_dir / image_path.name
                annotate_image(image_path, detections, annotated_path)

                rows.append(
                    {
                        "image_path": str(image_path),
                        "variant": item.variant,
                        "image_kind": image_kind,
                        "expected_class": expected,
                        "view_angle": item.view_angle,
                        "camera_yaw_deg": item.yaw_deg,
                        "tool_yaw_deg": item.tool_yaw_deg,
                        "confidence_threshold": threshold,
                        "detected": detected,
                        "top_detected_class": top_class,
                        "top_confidence": top_conf,
                        "all_detections": all_detections_text(detections),
                        "correct_detection": bool(correct),
                        "wrong_detection": bool(wrong),
                        "no_detection": bool(not detected),
                        "bbox": top["bbox_xyxy"] if top else [],
                        "annotated_path": str(annotated_path),
                    }
                )

    with RESULTS_CSV.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    return summarize_results(rows)


def summarize_results(rows: list[dict[str, Any]]) -> dict[str, Any]:
    summary: dict[str, Any] = {"thresholds": {}, "variant_comparison": {}}
    for threshold in THRESHOLDS:
        threshold_rows = [row for row in rows if float(row["confidence_threshold"]) == threshold and row["image_kind"] == "full"]
        class_summary: dict[str, Any] = {}
        for class_name in CLASS_MAP:
            class_rows = [row for row in threshold_rows if row["expected_class"] == class_name and row["variant"] == "dark"]
            if not class_rows:
                continue
            correct_rows = [row for row in class_rows if row["correct_detection"]]
            wrong_rows = [row for row in class_rows if row["wrong_detection"]]
            no_rows = [row for row in class_rows if row["no_detection"]]
            avg_conf = float(np.mean([row["top_confidence"] for row in correct_rows])) if correct_rows else math.nan
            wrong_classes = [row["top_detected_class"] for row in wrong_rows if row["top_detected_class"]]
            most_common_wrong = max(set(wrong_classes), key=wrong_classes.count) if wrong_classes else ""
            class_summary[class_name] = {
                "num_images": len(class_rows),
                "correct": len(correct_rows),
                "wrong": len(wrong_rows),
                "no_detection": len(no_rows),
                "average_confidence": avg_conf,
                "most_common_wrong_class": most_common_wrong,
            }
        summary["thresholds"][f"{threshold:.2f}"] = class_summary

    for class_name in CLASS_MAP:
        compare = {}
        for variant in VARIANTS.keys():
            variant_rows = [
                row for row in rows
                if row["expected_class"] == class_name
                and row["variant"] == variant
                and row["image_kind"] == "full"
                and float(row["confidence_threshold"]) == 0.25
            ]
            correct_rate = (sum(1 for row in variant_rows if row["correct_detection"]) / len(variant_rows)) if variant_rows else math.nan
            compare[variant] = correct_rate
        summary["variant_comparison"][class_name] = compare

    best_worst: dict[str, Any] = {}
    rows_thr = [row for row in rows if float(row["confidence_threshold"]) == 0.25 and row["image_kind"] == "full"]
    for class_name in CLASS_MAP:
        class_rows = [row for row in rows_thr if row["expected_class"] == class_name]
        correct_rows = [row for row in class_rows if row["correct_detection"]]
        wrong_or_none = [row for row in class_rows if not row["correct_detection"]]
        best = max(correct_rows, key=lambda row: row["top_confidence"], default=None)
        worst = None
        if wrong_or_none:
            def failure_score(row: dict[str, Any]) -> tuple[int, float]:
                return (0 if row["no_detection"] else 1, float(row["top_confidence"]) if row["top_confidence"] == row["top_confidence"] else -1.0)
            worst = max(wrong_or_none, key=failure_score)
        best_worst[class_name] = {"best": best, "worst": worst}
    summary["best_worst_examples"] = best_worst

    SUMMARY_JSON.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> int:
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"Missing model: {MODEL_PATH}")
    if not DATA_YAML.is_file():
        raise FileNotFoundError(f"Missing data yaml: {DATA_YAML}")

    items = generate_dataset()
    summary = run_predictions(items)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
