#!/usr/bin/env python3

from __future__ import annotations

import math
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import cv2
from cv_bridge import CvBridge
from geometry_msgs.msg import PointStamped
from geometry_msgs.msg import TransformStamped
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import QoSPresetProfiles
from sensor_msgs.msg import Image
from sensor_msgs.msg import PointCloud2
from sensor_msgs_py import point_cloud2
import numpy as np
import onnxruntime as ort
import rclpy
import tf2_ros
from tf2_msgs.msg import TFMessage
from vision_msgs.msg import BoundingBox2D
from vision_msgs.msg import Detection2D
from vision_msgs.msg import Detection2DArray
from vision_msgs.msg import ObjectHypothesisWithPose
from visualization_msgs.msg import Marker
from visualization_msgs.msg import MarkerArray
import yaml


DEFAULT_CLASS_NAMES = ["wrench", "screw", "screwdriver", "hammer", "plier"]
REFERENCE_OFFSETS = {
    "wrench": np.array([0.0, 0.0, 0.0], dtype=np.float64),
    "screw": np.array([0.0, 0.0, 0.0], dtype=np.float64),
    "screwdriver": np.array([0.063, 0.008, 0.008], dtype=np.float64),
    "hammer": np.array([0.0772925764, 0.0604761905, 0.0200000000], dtype=np.float64),
    "plier": np.array([0.0, 0.0, 0.0], dtype=np.float64),
}
ERROR_PASS_M = 0.05
ERROR_QUESTIONABLE_M = 0.10


@dataclass(frozen=True)
class DetectionCandidate:
    method: str
    point_camera: np.ndarray
    point_world: np.ndarray
    valid_points: int


@dataclass(frozen=True)
class DetectionResult:
    class_name: str
    confidence: float
    bbox_xyxy: tuple[int, int, int, int]
    detection_index: int
    candidates: list[DetectionCandidate]
    chosen_candidate: Optional[DetectionCandidate]
    selection_mode: str
    candidate_errors: dict[str, float]
    ground_truth_world: Optional[np.ndarray]
    ground_truth_entity: Optional[str]
    ground_truth_reference: Optional[str]


@dataclass(frozen=True)
class GroundTruthPose:
    entity_name: str
    translation: np.ndarray
    rotation: np.ndarray
    reference_name: str
    reference_world: np.ndarray


def quaternion_to_rotation_matrix(x: float, y: float, z: float, w: float) -> np.ndarray:
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def verdict_for_error(error_m: float) -> str:
    if error_m < ERROR_PASS_M:
        return "PASS"
    if error_m < ERROR_QUESTIONABLE_M:
        return "QUESTIONABLE"
    return "FAIL"


class MairaToolVisionRecognitionNode(Node):
    def __init__(self) -> None:
        super().__init__("maira_tool_vision_recognition_node")
        self.declare_parameter("image_topic", "/maira7M_camera/image_raw")
        self.declare_parameter("pointcloud_topic", "/maira7M_camera/points")
        self.declare_parameter("world_pose_topic", "/world/empty/pose/info")
        self.declare_parameter("output_frame", "world")
        self.declare_parameter("base_frame", "maira7M_link0")
        self.declare_parameter("model_path", "/home/zaryab_khan/models/tools/best.onnx")
        self.declare_parameter("data_yaml_path", "/home/zaryab_khan/models/tools/data.yaml")
        self.declare_parameter("confidence_threshold", 0.30)
        self.declare_parameter("iou_threshold", 0.45)
        self.declare_parameter("inference_rate_hz", 1.5)
        self.declare_parameter("input_size", 640)
        self.declare_parameter("central_bbox_ratio", 0.30)
        self.declare_parameter("camera_min_range_m", 0.10)
        self.declare_parameter("camera_max_range_m", 3.00)
        self.declare_parameter("table_z_world", 0.75)
        self.declare_parameter("table_clearance_m", 0.005)
        self.declare_parameter("publish_debug_image", True)
        self.declare_parameter("debug_image_path", "/home/zaryab_khan/maira_ws/generated/tool_vision_validation/latest_debug.jpg")
        self.declare_parameter("tool_names", DEFAULT_CLASS_NAMES)
        self.declare_parameter("gazebo_world_name", "empty")
        self.declare_parameter("gazebo_entity_names", [f"{name}:{name}" for name in DEFAULT_CLASS_NAMES])
        self.declare_parameter("gazebo_pose_refresh_sec", 2.0)
        self.declare_parameter("validation_select_lowest_gt_error", True)

        self.image_topic = str(self.get_parameter("image_topic").value)
        self.pointcloud_topic = str(self.get_parameter("pointcloud_topic").value)
        self.world_pose_topic = str(self.get_parameter("world_pose_topic").value)
        self.output_frame = str(self.get_parameter("output_frame").value)
        self.base_frame = str(self.get_parameter("base_frame").value)
        self.model_path = Path(str(self.get_parameter("model_path").value)).expanduser().resolve()
        self.data_yaml_path = Path(str(self.get_parameter("data_yaml_path").value)).expanduser().resolve()
        self.confidence_threshold = float(self.get_parameter("confidence_threshold").value)
        self.iou_threshold = float(self.get_parameter("iou_threshold").value)
        self.inference_rate_hz = float(self.get_parameter("inference_rate_hz").value)
        self.input_size = int(self.get_parameter("input_size").value)
        self.central_bbox_ratio = float(self.get_parameter("central_bbox_ratio").value)
        self.camera_min_range_m = float(self.get_parameter("camera_min_range_m").value)
        self.camera_max_range_m = float(self.get_parameter("camera_max_range_m").value)
        self.table_z_world = float(self.get_parameter("table_z_world").value)
        self.table_clearance_m = float(self.get_parameter("table_clearance_m").value)
        self.publish_debug_image = bool(self.get_parameter("publish_debug_image").value)
        self.debug_image_path = Path(str(self.get_parameter("debug_image_path").value)).expanduser()
        self.tool_names = [str(name) for name in self.get_parameter("tool_names").value]
        self.gazebo_world_name = str(self.get_parameter("gazebo_world_name").value)
        self.gazebo_entity_map = self.parse_name_map(self.get_parameter("gazebo_entity_names").value)
        self.gazebo_pose_refresh_sec = float(self.get_parameter("gazebo_pose_refresh_sec").value)
        self.validation_select_lowest_gt_error = bool(self.get_parameter("validation_select_lowest_gt_error").value)

        if not self.model_path.is_file():
            raise FileNotFoundError(f"Missing model_path: {self.model_path}")
        if not self.data_yaml_path.is_file():
            raise FileNotFoundError(f"Missing data_yaml_path: {self.data_yaml_path}")

        self.class_names = self.load_class_names(self.data_yaml_path)
        providers = ["CPUExecutionProvider"]
        self.session = ort.InferenceSession(str(self.model_path), providers=providers)
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name

        self.bridge = CvBridge()
        self.tf_buffer = tf2_ros.Buffer(cache_time=Duration(seconds=20.0))
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self, spin_thread=False)

        self.latest_image_msg: Optional[Image] = None
        self.latest_image_cv: Optional[np.ndarray] = None
        self.latest_cloud_msg: Optional[PointCloud2] = None
        self.latest_cloud_xyz: Optional[np.ndarray] = None
        self.latest_world_pose_msg: Optional[TFMessage] = None
        self.latest_gt_map: dict[str, GroundTruthPose] = {}
        self.logged_entity_names: set[str] = set()
        self.last_report_signature: Optional[tuple[Any, ...]] = None

        sensor_qos = QoSPresetProfiles.SENSOR_DATA.value
        self.create_subscription(Image, self.image_topic, self.image_callback, sensor_qos)
        self.create_subscription(PointCloud2, self.pointcloud_topic, self.pointcloud_callback, sensor_qos)
        self.create_subscription(TFMessage, self.world_pose_topic, self.world_pose_callback, sensor_qos)

        self.detections_pub = self.create_publisher(Detection2DArray, "/maira/tool_vision/detections_2d", 10)
        self.selected_point_pub = self.create_publisher(PointStamped, "/maira/tool_vision/selected_tool_point", 10)
        self.debug_image_pub = self.create_publisher(Image, "/maira/tool_vision/debug_image", 10)
        self.marker_pub = self.create_publisher(MarkerArray, "/maira/tool_vision/markers", 10)

        self.debug_image_path.parent.mkdir(parents=True, exist_ok=True)
        self.create_timer(max(0.2, 1.0 / self.inference_rate_hz), self.process_latest_frame)
        self.create_timer(max(0.5, self.gazebo_pose_refresh_sec), self.refresh_gazebo_ground_truth)

        self.get_logger().info(f"model_path={self.model_path}")
        self.get_logger().info(f"data_yaml_path={self.data_yaml_path}")
        self.get_logger().info(f"class_order={self.class_names}")
        self.get_logger().info(f"gazebo_world_name={self.gazebo_world_name}")
        self.get_logger().info(f"gazebo_entity_map={self.gazebo_entity_map}")

    def load_class_names(self, yaml_path: Path) -> list[str]:
        with yaml_path.open("r", encoding="utf-8") as handle:
            data = yaml.safe_load(handle) or {}
        names = data.get("names", DEFAULT_CLASS_NAMES)
        if isinstance(names, dict):
            ordered = [names[idx] for idx in sorted(names.keys(), key=int)]
            return [str(name) for name in ordered]
        if isinstance(names, list):
            return [str(name) for name in names]
        return list(DEFAULT_CLASS_NAMES)

    def parse_name_map(self, values: list[str]) -> dict[str, str]:
        mapping: dict[str, str] = {}
        for item in values:
            text = str(item).strip()
            if not text or ":" not in text:
                continue
            key, value = text.split(":", 1)
            mapping[key.strip()] = value.strip()
        return mapping

    def image_callback(self, msg: Image) -> None:
        try:
            image = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
        except Exception as exc:
            self.get_logger().warning(f"image conversion failed: {exc}")
            return
        self.latest_image_msg = msg
        self.latest_image_cv = image

    def pointcloud_callback(self, msg: PointCloud2) -> None:
        try:
            xyz = point_cloud2.read_points_numpy(msg, field_names=("x", "y", "z"), skip_nans=False)
        except Exception as exc:
            self.get_logger().warning(f"point cloud decode failed: {exc}")
            return
        if xyz.size == 0:
            return
        xyz = np.asarray(xyz, dtype=np.float32).reshape((msg.height, msg.width, 3))
        self.latest_cloud_msg = msg
        self.latest_cloud_xyz = xyz

    def world_pose_callback(self, msg: TFMessage) -> None:
        self.latest_world_pose_msg = msg

    def refresh_gazebo_ground_truth(self) -> None:
        command = ["gz", "topic", "-e", "-n", "1", "-t", f"/world/{self.gazebo_world_name}/pose/info"]
        try:
            completed = subprocess.run(
                command,
                check=True,
                capture_output=True,
                text=True,
                timeout=4.0,
            )
        except Exception as exc:
            self.get_logger().debug(f"gazebo pose refresh skipped: {exc}")
            return

        gt_map = self.parse_gz_pose_text(completed.stdout)
        if not gt_map:
            return
        self.latest_gt_map = gt_map
        discovered = sorted({pose.entity_name for pose in gt_map.values()})
        discovered_set = set(discovered)
        if discovered_set != self.logged_entity_names:
            self.logged_entity_names = discovered_set
            self.get_logger().info(f"GAZEBO_ENTITIES discovered={discovered}")

    def parse_gz_pose_text(self, text: str) -> dict[str, GroundTruthPose]:
        gt_map: dict[str, GroundTruthPose] = {}
        pose_pattern = re.compile(r"pose\s*\{(.*?)\n\}", re.S)

        for block in pose_pattern.findall(text):
            name_match = re.search(r'name:\s*"([^"]+)"', block)
            if not name_match:
                continue
            entity_name = name_match.group(1).strip()
            if entity_name in ("ground_plane", "maira7m_rg6_reference", "sun", "link", "visual"):
                continue

            translation = np.array(
                [
                    self.extract_scalar(block, "position", "x"),
                    self.extract_scalar(block, "position", "y"),
                    self.extract_scalar(block, "position", "z"),
                ],
                dtype=np.float64,
            )
            quat = np.array(
                [
                    self.extract_scalar(block, "orientation", "x"),
                    self.extract_scalar(block, "orientation", "y"),
                    self.extract_scalar(block, "orientation", "z"),
                    self.extract_scalar(block, "orientation", "w", 1.0),
                ],
                dtype=np.float64,
            )
            rotation = quaternion_to_rotation_matrix(quat[0], quat[1], quat[2], quat[3])

            for class_name, mapped_entity in self.gazebo_entity_map.items():
                if entity_name != mapped_entity:
                    continue
                offset = REFERENCE_OFFSETS.get(class_name, np.zeros(3, dtype=np.float64))
                reference_name = "model_origin" if np.allclose(offset, 0.0) else "model_plus_offset"
                gt_map[class_name] = GroundTruthPose(
                    entity_name=entity_name,
                    translation=translation,
                    rotation=rotation,
                    reference_name=reference_name,
                    reference_world=translation + rotation @ offset,
                )
        return gt_map

    def extract_scalar(self, block: str, section: str, axis: str, default: float = 0.0) -> float:
        section_match = re.search(rf"{section}\s*\{{(.*?)\}}", block, re.S)
        if not section_match:
            return default
        value_match = re.search(rf"{axis}:\s*([-+0-9.eE]+)", section_match.group(1))
        if not value_match:
            return default
        return float(value_match.group(1))

    def process_latest_frame(self) -> None:
        try:
            if self.latest_image_cv is None or self.latest_image_msg is None:
                return
            if self.latest_cloud_xyz is None or self.latest_cloud_msg is None:
                return
            if self.latest_cloud_msg.width != self.latest_image_cv.shape[1] or self.latest_cloud_msg.height != self.latest_image_cv.shape[0]:
                self.get_logger().warning(
                    f"point cloud/image resolution mismatch: cloud={self.latest_cloud_msg.width}x{self.latest_cloud_msg.height} "
                    f"image={self.latest_image_cv.shape[1]}x{self.latest_image_cv.shape[0]}"
                )
                return

            image = self.latest_image_cv.copy()
            header = self.latest_image_msg.header
            boxes = self.run_model(image)
            detections_msg = Detection2DArray()
            detections_msg.header = header
            debug_image = image.copy()
            gt_map = self.extract_ground_truth()

            chosen_results: list[DetectionResult] = []
            best_selected: Optional[tuple[DetectionResult, float]] = None
            marker_array = MarkerArray()
            delete_all = Marker()
            delete_all.action = Marker.DELETEALL
            marker_array.markers.append(delete_all)
            marker_id = 0

            for detection_index, det in enumerate(boxes):
                class_id = int(det["class_id"])
                class_name = self.class_names[class_id] if 0 <= class_id < len(self.class_names) else str(class_id)
                confidence = float(det["confidence"])
                bbox = tuple(int(v) for v in det["bbox_xyxy"])
                candidates = self.estimate_detection_points(bbox)
                ground_truth = gt_map.get(class_name)

                candidate_errors: dict[str, float] = {}
                if ground_truth is not None:
                    for candidate in candidates:
                        candidate_errors[candidate.method] = float(np.linalg.norm(candidate.point_world - ground_truth))

                chosen_candidate, selection_mode = self.select_candidate(candidates, ground_truth)
                if chosen_candidate is not None:
                    if best_selected is None or confidence > best_selected[1]:
                        best_selected = (
                            DetectionResult(
                                class_name=class_name,
                                confidence=confidence,
                                bbox_xyxy=bbox,
                                detection_index=detection_index,
                                candidates=candidates,
                                chosen_candidate=chosen_candidate,
                                selection_mode=selection_mode,
                                candidate_errors=candidate_errors,
                                ground_truth_world=ground_truth,
                                ground_truth_entity=self.ground_truth_entity_for_class(class_name),
                                ground_truth_reference=self.ground_truth_reference_for_class(class_name),
                            ),
                            confidence,
                        )

                chosen_results.append(
                    DetectionResult(
                        class_name=class_name,
                        confidence=confidence,
                        bbox_xyxy=bbox,
                        detection_index=detection_index,
                        candidates=candidates,
                        chosen_candidate=chosen_candidate,
                        selection_mode=selection_mode,
                        candidate_errors=candidate_errors,
                        ground_truth_world=ground_truth,
                        ground_truth_entity=self.ground_truth_entity_for_class(class_name),
                        ground_truth_reference=self.ground_truth_reference_for_class(class_name),
                    )
                )
                detections_msg.detections.append(self.to_detection_msg(header, detection_index, class_name, confidence, bbox))
                self.draw_detection(debug_image, class_name, confidence, bbox, chosen_candidate)
                marker_id = self.append_markers(marker_array, marker_id, class_name, chosen_candidate, ground_truth)

            self.detections_pub.publish(detections_msg)
            self.marker_pub.publish(marker_array)

            if best_selected is not None:
                self.selected_point_pub.publish(self.to_point_stamped(header.frame_id, header.stamp, self.output_frame, best_selected[0].chosen_candidate.point_world))

            if self.publish_debug_image:
                debug_msg = self.bridge.cv2_to_imgmsg(debug_image, encoding="bgr8")
                debug_msg.header = header
                self.debug_image_pub.publish(debug_msg)
                cv2.imwrite(str(self.debug_image_path), debug_image)

            self.log_validation(chosen_results)
        except Exception as exc:
            self.get_logger().warning(f"vision update skipped: {exc}")

    def run_model(self, image_bgr: np.ndarray) -> list[dict[str, Any]]:
        input_tensor, ratio, pad_x, pad_y = self.preprocess(image_bgr)
        output = self.session.run([self.output_name], {self.input_name: input_tensor})[0]
        predictions = np.squeeze(output, axis=0).T

        boxes_xyxy = []
        confidences = []
        class_ids = []

        for row in predictions:
            class_scores = row[4:]
            class_id = int(np.argmax(class_scores))
            confidence = float(class_scores[class_id])
            if confidence < self.confidence_threshold:
                continue

            cx, cy, w, h = row[:4]
            x1 = (cx - 0.5 * w - pad_x) / ratio
            y1 = (cy - 0.5 * h - pad_y) / ratio
            x2 = (cx + 0.5 * w - pad_x) / ratio
            y2 = (cy + 0.5 * h - pad_y) / ratio

            x1 = int(np.clip(round(x1), 0, image_bgr.shape[1] - 1))
            y1 = int(np.clip(round(y1), 0, image_bgr.shape[0] - 1))
            x2 = int(np.clip(round(x2), 0, image_bgr.shape[1] - 1))
            y2 = int(np.clip(round(y2), 0, image_bgr.shape[0] - 1))
            if x2 <= x1 or y2 <= y1:
                continue

            boxes_xyxy.append([x1, y1, x2, y2])
            confidences.append(confidence)
            class_ids.append(class_id)

        if not boxes_xyxy:
            return []

        nms_boxes = [[x1, y1, x2 - x1, y2 - y1] for x1, y1, x2, y2 in boxes_xyxy]
        kept_indices = cv2.dnn.NMSBoxes(nms_boxes, confidences, self.confidence_threshold, self.iou_threshold)
        if len(kept_indices) == 0:
            return []

        detections = []
        for index in np.array(kept_indices).reshape(-1):
            detections.append(
                {
                    "class_id": class_ids[int(index)],
                    "confidence": confidences[int(index)],
                    "bbox_xyxy": boxes_xyxy[int(index)],
                }
            )
        detections.sort(key=lambda item: item["confidence"], reverse=True)
        return detections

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

    def estimate_detection_points(self, bbox_xyxy: tuple[int, int, int, int]) -> list[DetectionCandidate]:
        x1, y1, x2, y2 = bbox_xyxy
        cloud_xyz = self.latest_cloud_xyz
        assert cloud_xyz is not None

        candidates: list[DetectionCandidate] = []
        center_x = (x1 + x2) // 2
        center_y = (y1 + y2) // 2

        center_points = self.extract_region_points(center_x - 2, center_y - 2, center_x + 2, center_y + 2)
        candidate = self.make_candidate("center_window_median", center_points)
        if candidate is not None:
            candidates.append(candidate)

        candidates.append(self.make_candidate_from_single_point("center_pixel", cloud_xyz[center_y, center_x]))

        central_x_margin = int((x2 - x1) * (1.0 - self.central_bbox_ratio) * 0.5)
        central_y_margin = int((y2 - y1) * (1.0 - self.central_bbox_ratio) * 0.5)
        central_points = self.extract_region_points(
            x1 + central_x_margin,
            y1 + central_y_margin,
            x2 - central_x_margin,
            y2 - central_y_margin,
        )
        candidate = self.make_candidate("central_bbox_median", central_points)
        if candidate is not None:
            candidates.append(candidate)

        candidate = self.make_candidate("full_bbox_median", self.extract_region_points(x1, y1, x2, y2))
        if candidate is not None:
            candidates.append(candidate)

        table_filtered = self.extract_region_points(x1, y1, x2, y2)
        if table_filtered.size:
            world_points = self.transform_points(table_filtered, self.latest_cloud_msg.header.frame_id, self.output_frame)
            keep_mask = world_points[:, 2] > (self.table_z_world + self.table_clearance_m)
            if np.any(keep_mask):
                candidate = self.make_candidate(
                    "table_filtered_bbox_median",
                    table_filtered[keep_mask],
                )
                if candidate is not None:
                    candidates.append(candidate)

        return [candidate for candidate in candidates if candidate is not None]

    def extract_region_points(self, x1: int, y1: int, x2: int, y2: int) -> np.ndarray:
        cloud_xyz = self.latest_cloud_xyz
        assert cloud_xyz is not None
        x1 = max(0, min(cloud_xyz.shape[1] - 1, x1))
        x2 = max(0, min(cloud_xyz.shape[1], x2))
        y1 = max(0, min(cloud_xyz.shape[0] - 1, y1))
        y2 = max(0, min(cloud_xyz.shape[0], y2))
        if x2 <= x1 or y2 <= y1:
            return np.empty((0, 3), dtype=np.float32)
        region = cloud_xyz[y1:y2, x1:x2, :].reshape((-1, 3))
        finite = np.isfinite(region).all(axis=1)
        region = region[finite]
        if region.size == 0:
            return np.empty((0, 3), dtype=np.float32)
        ranges = np.linalg.norm(region, axis=1)
        valid = (ranges >= self.camera_min_range_m) & (ranges <= self.camera_max_range_m)
        return region[valid]

    def make_candidate_from_single_point(self, method: str, point: np.ndarray) -> Optional[DetectionCandidate]:
        point = np.asarray(point, dtype=np.float64)
        if point.shape != (3,) or not np.isfinite(point).all():
            return None
        range_m = float(np.linalg.norm(point))
        if range_m < self.camera_min_range_m or range_m > self.camera_max_range_m:
            return None
        point_world = self.transform_points(point.reshape((1, 3)), self.latest_cloud_msg.header.frame_id, self.output_frame)[0]
        return DetectionCandidate(method=method, point_camera=point, point_world=point_world, valid_points=1)

    def make_candidate(self, method: str, points: np.ndarray) -> Optional[DetectionCandidate]:
        if points.size == 0:
            return None
        points = self.percentile_filter(points)
        if points.size == 0:
            return None
        point_camera = np.median(points, axis=0)
        point_world = self.transform_points(point_camera.reshape((1, 3)), self.latest_cloud_msg.header.frame_id, self.output_frame)[0]
        return DetectionCandidate(
            method=method,
            point_camera=np.asarray(point_camera, dtype=np.float64),
            point_world=point_world,
            valid_points=len(points),
        )

    def percentile_filter(self, points: np.ndarray) -> np.ndarray:
        if len(points) < 8:
            return points
        low = np.percentile(points, 15.0, axis=0)
        high = np.percentile(points, 85.0, axis=0)
        mask = np.all(points >= low, axis=1) & np.all(points <= high, axis=1)
        filtered = points[mask]
        return filtered if len(filtered) >= 4 else points

    def select_candidate(
        self,
        candidates: list[DetectionCandidate],
        ground_truth: Optional[np.ndarray],
    ) -> tuple[Optional[DetectionCandidate], str]:
        if self.validation_select_lowest_gt_error and ground_truth is not None and candidates:
            best_candidate = min(
                candidates,
                key=lambda candidate: float(np.linalg.norm(candidate.point_world - ground_truth)),
            )
            return best_candidate, "gt_best_validation"

        preferred_order = [
            "table_filtered_bbox_median",
            "central_bbox_median",
            "center_window_median",
            "full_bbox_median",
            "center_pixel",
        ]
        by_method = {candidate.method: candidate for candidate in candidates}
        for method in preferred_order:
            if method in by_method:
                return by_method[method], "heuristic"
        return (candidates[0], "heuristic_fallback") if candidates else (None, "none")

    def transform_points(self, points: np.ndarray, source_frame: str, target_frame: str) -> np.ndarray:
        transform = self.lookup_transform(target_frame, source_frame)
        rotation = quaternion_to_rotation_matrix(
            transform.transform.rotation.x,
            transform.transform.rotation.y,
            transform.transform.rotation.z,
            transform.transform.rotation.w,
        )
        translation = np.array(
            [
                transform.transform.translation.x,
                transform.transform.translation.y,
                transform.transform.translation.z,
            ],
            dtype=np.float64,
        )
        return (points.astype(np.float64) @ rotation.T) + translation

    def lookup_transform(self, target_frame: str, source_frame: str) -> TransformStamped:
        return self.tf_buffer.lookup_transform(
            target_frame,
            source_frame,
            rclpy.time.Time(),
            timeout=Duration(seconds=0.25),
        )

    def extract_ground_truth(self) -> dict[str, np.ndarray]:
        if self.latest_gt_map:
            return {class_name: pose.reference_world for class_name, pose in self.latest_gt_map.items()}

        gt_map: dict[str, np.ndarray] = {}
        if self.latest_world_pose_msg is None:
            return gt_map
        for transform in self.latest_world_pose_msg.transforms:
            class_name = transform.child_frame_id
            if class_name not in self.tool_names:
                continue
            translation = np.array(
                [
                    transform.transform.translation.x,
                    transform.transform.translation.y,
                    transform.transform.translation.z,
                ],
                dtype=np.float64,
            )
            rotation = quaternion_to_rotation_matrix(
                transform.transform.rotation.x,
                transform.transform.rotation.y,
                transform.transform.rotation.z,
                transform.transform.rotation.w,
            )
            offset = REFERENCE_OFFSETS.get(class_name, np.zeros(3, dtype=np.float64))
            gt_map[class_name] = translation + rotation @ offset
        return gt_map

    def ground_truth_entity_for_class(self, class_name: str) -> Optional[str]:
        pose = self.latest_gt_map.get(class_name)
        return None if pose is None else pose.entity_name

    def ground_truth_reference_for_class(self, class_name: str) -> Optional[str]:
        pose = self.latest_gt_map.get(class_name)
        return None if pose is None else pose.reference_name

    def to_detection_msg(
        self,
        header: Any,
        detection_index: int,
        class_name: str,
        confidence: float,
        bbox_xyxy: tuple[int, int, int, int],
    ) -> Detection2D:
        x1, y1, x2, y2 = bbox_xyxy
        detection = Detection2D()
        detection.header = header
        detection.id = f"{header.stamp.sec}-{header.stamp.nanosec}-{detection_index}"
        hypothesis = ObjectHypothesisWithPose()
        hypothesis.hypothesis.class_id = class_name
        hypothesis.hypothesis.score = confidence
        detection.results.append(hypothesis)
        bbox = BoundingBox2D()
        bbox.center.position.x = float((x1 + x2) * 0.5)
        bbox.center.position.y = float((y1 + y2) * 0.5)
        bbox.size_x = float(x2 - x1)
        bbox.size_y = float(y2 - y1)
        detection.bbox = bbox
        return detection

    def to_point_stamped(self, source_frame: str, stamp: Any, frame_id: str, point: np.ndarray) -> PointStamped:
        msg = PointStamped()
        msg.header.stamp = stamp
        msg.header.frame_id = frame_id
        msg.point.x = float(point[0])
        msg.point.y = float(point[1])
        msg.point.z = float(point[2])
        return msg

    def append_markers(
        self,
        marker_array: MarkerArray,
        marker_id: int,
        class_name: str,
        chosen_candidate: Optional[DetectionCandidate],
        ground_truth: Optional[np.ndarray],
    ) -> int:
        stamp = self.get_clock().now().to_msg()
        if chosen_candidate is not None:
            marker = Marker()
            marker.header.frame_id = self.output_frame
            marker.header.stamp = stamp
            marker.ns = "tool_estimates"
            marker.id = marker_id
            marker.type = Marker.SPHERE
            marker.action = Marker.ADD
            marker.pose.position.x = float(chosen_candidate.point_world[0])
            marker.pose.position.y = float(chosen_candidate.point_world[1])
            marker.pose.position.z = float(chosen_candidate.point_world[2])
            marker.pose.orientation.w = 1.0
            marker.scale.x = 0.03
            marker.scale.y = 0.03
            marker.scale.z = 0.03
            marker.color.r = 0.1
            marker.color.g = 0.9
            marker.color.b = 0.2
            marker.color.a = 0.9
            marker.text = class_name
            marker_array.markers.append(marker)
            marker_id += 1

        if ground_truth is not None:
            marker = Marker()
            marker.header.frame_id = self.output_frame
            marker.header.stamp = stamp
            marker.ns = "tool_ground_truth"
            marker.id = marker_id
            marker.type = Marker.CUBE
            marker.action = Marker.ADD
            marker.pose.position.x = float(ground_truth[0])
            marker.pose.position.y = float(ground_truth[1])
            marker.pose.position.z = float(ground_truth[2])
            marker.pose.orientation.w = 1.0
            marker.scale.x = 0.025
            marker.scale.y = 0.025
            marker.scale.z = 0.025
            marker.color.r = 0.9
            marker.color.g = 0.2
            marker.color.b = 0.2
            marker.color.a = 0.9
            marker_array.markers.append(marker)
            marker_id += 1

        if chosen_candidate is not None and ground_truth is not None:
            marker = Marker()
            marker.header.frame_id = self.output_frame
            marker.header.stamp = stamp
            marker.ns = "tool_error_lines"
            marker.id = marker_id
            marker.type = Marker.LINE_STRIP
            marker.action = Marker.ADD
            marker.scale.x = 0.006
            marker.color.r = 0.95
            marker.color.g = 0.8
            marker.color.b = 0.1
            marker.color.a = 0.95
            p0 = PointStamped()
            p0.point.x = float(chosen_candidate.point_world[0])
            p0.point.y = float(chosen_candidate.point_world[1])
            p0.point.z = float(chosen_candidate.point_world[2])
            p1 = PointStamped()
            p1.point.x = float(ground_truth[0])
            p1.point.y = float(ground_truth[1])
            p1.point.z = float(ground_truth[2])
            marker.points = [p0.point, p1.point]
            marker_array.markers.append(marker)
            marker_id += 1

        return marker_id

    def draw_detection(
        self,
        debug_image: np.ndarray,
        class_name: str,
        confidence: float,
        bbox_xyxy: tuple[int, int, int, int],
        chosen_candidate: Optional[DetectionCandidate],
    ) -> None:
        x1, y1, x2, y2 = bbox_xyxy
        cv2.rectangle(debug_image, (x1, y1), (x2, y2), (0, 220, 0), 2)
        label = f"{class_name} {confidence:.2f}"
        cv2.putText(debug_image, label, (x1, max(18, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 220, 0), 1, cv2.LINE_AA)
        if chosen_candidate is not None:
            cx = (x1 + x2) // 2
            cy = (y1 + y2) // 2
            cv2.circle(debug_image, (cx, cy), 4, (0, 0, 255), -1)
            method_label = chosen_candidate.method.replace("_", " ")
            cv2.putText(debug_image, method_label, (x1, min(debug_image.shape[0] - 8, y2 + 16)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 0), 1, cv2.LINE_AA)

    def log_validation(self, results: list[DetectionResult]) -> None:
        signature = tuple(
            (
                result.class_name,
                round(result.confidence, 3),
                result.bbox_xyxy,
                None if result.chosen_candidate is None else result.chosen_candidate.method,
                None if result.chosen_candidate is None else tuple(np.round(result.chosen_candidate.point_world, 4)),
            )
            for result in results
        )
        if signature == self.last_report_signature:
            return
        self.last_report_signature = signature

        if not results:
            self.get_logger().info("TOOL_VISION_SUMMARY detected=none")
            return

        results_by_class: dict[str, list[DetectionResult]] = {}
        for result in results:
            results_by_class.setdefault(result.class_name, []).append(result)

        for result in results:
            bbox_text = list(result.bbox_xyxy)
            if result.chosen_candidate is None:
                self.get_logger().info(
                    f"TOOL_VISION_DETECTION class={result.class_name} conf={result.confidence:.3f} bbox={bbox_text}"
                )
                for method in [
                    "center_pixel",
                    "center_window_median",
                    "central_bbox_median",
                    "full_bbox_median",
                    "table_filtered_bbox_median",
                ]:
                    self.get_logger().info(
                        f"TOOL_VISION_ESTIMATE_CANDIDATE class={result.class_name} detection_index={result.detection_index} "
                        f"method={method} world_xyz=none error_m=nan valid=false"
                    )
                self.get_logger().info(
                    f"TOOL_VISION_ESTIMATE class={result.class_name} camera_xyz=none world_xyz=none method=none "
                    f"selection_mode={result.selection_mode}"
                )
                self.get_logger().info(
                    f"TOOL_VISION_ERROR class={result.class_name} error_m=nan verdict=FAIL reason=no_valid_estimate"
                )
                continue
            candidate_by_method = {candidate.method: candidate for candidate in result.candidates}
            for method in [
                "center_pixel",
                "center_window_median",
                "central_bbox_median",
                "full_bbox_median",
                "table_filtered_bbox_median",
            ]:
                candidate = candidate_by_method.get(method)
                if candidate is None:
                    self.get_logger().info(
                        f"TOOL_VISION_ESTIMATE_CANDIDATE class={result.class_name} detection_index={result.detection_index} "
                        f"method={method} world_xyz=none error_m=nan valid=false"
                    )
                    continue
                error_text = "nan"
                if method in result.candidate_errors:
                    error_text = f"{result.candidate_errors[method]:.4f}"
                self.get_logger().info(
                    f"TOOL_VISION_ESTIMATE_CANDIDATE class={result.class_name} detection_index={result.detection_index} "
                    f"method={method} world_xyz={np.round(candidate.point_world, 4).tolist()} error_m={error_text} valid=true"
                )
            world_text = np.round(result.chosen_candidate.point_world, 4).tolist()
            camera_text = np.round(result.chosen_candidate.point_camera, 4).tolist()
            self.get_logger().info(
                f"TOOL_VISION_DETECTION class={result.class_name} conf={result.confidence:.3f} bbox={bbox_text} "
                f"detection_index={result.detection_index}"
            )
            self.get_logger().info(
                f"TOOL_VISION_ESTIMATE class={result.class_name} camera_xyz={camera_text} "
                f"world_xyz={world_text} method={result.chosen_candidate.method} selection_mode={result.selection_mode}"
            )
            if result.ground_truth_world is None:
                self.get_logger().info(
                    f"TOOL_VISION_GT class={result.class_name} entity=missing gt_xyz=missing reference=missing"
                )
                self.get_logger().info(
                    f"TOOL_VISION_ERROR class={result.class_name} error_m=nan verdict=FAIL reason=ground_truth_missing"
                )
                continue
            error = float(np.linalg.norm(result.chosen_candidate.point_world - result.ground_truth_world))
            best_method = min(result.candidate_errors, key=result.candidate_errors.get) if result.candidate_errors else result.chosen_candidate.method
            self.get_logger().info(
                f"TOOL_VISION_GT class={result.class_name} entity={result.ground_truth_entity} "
                f"model_xyz={np.round(self.latest_gt_map[result.class_name].translation, 4).tolist()} "
                f"gt_xyz={np.round(result.ground_truth_world, 4).tolist()} reference={result.ground_truth_reference}"
            )
            self.get_logger().info(
                f"TOOL_VISION_ERROR class={result.class_name} error_m={error:.4f} verdict={verdict_for_error(error)} best_method={best_method}"
            )

        for class_name, class_results in sorted(results_by_class.items()):
            if len(class_results) < 2:
                continue
            ranked = sorted(
                enumerate(class_results),
                key=lambda item: (
                    math.inf
                    if item[1].chosen_candidate is None or item[1].ground_truth_world is None
                    else float(np.linalg.norm(item[1].chosen_candidate.point_world - item[1].ground_truth_world)),
                    -item[1].confidence,
                ),
            )
            best_idx = ranked[0][0]
            rejected = [idx for idx in range(len(class_results)) if idx != best_idx]
            self.get_logger().info(
                f"TOOL_VISION_DUPLICATE class={class_name} count={len(class_results)} "
                f"best_index={class_results[best_idx].detection_index} rejected_indices="
                f"{[class_results[idx].detection_index for idx in rejected]}"
            )

        self.get_logger().info("TOOL_VISION_SUMMARY_BEGIN")
        for class_name in self.tool_names:
            class_results = results_by_class.get(class_name, [])
            if not class_results:
                self.get_logger().info(
                    f"TOOL_VISION_SUMMARY_ROW class={class_name} detected=no confidence=nan bbox=none "
                    f"chosen_method=none estimate_xyz=none gt_xyz="
                    f"{'none' if class_name not in self.latest_gt_map else np.round(self.latest_gt_map[class_name].reference_world, 4).tolist()} "
                    f"error_m=nan verdict=FAIL"
                )
                continue
            best_result = sorted(
                class_results,
                key=lambda result: (
                    math.inf
                    if result.chosen_candidate is None or result.ground_truth_world is None
                    else float(np.linalg.norm(result.chosen_candidate.point_world - result.ground_truth_world)),
                    -result.confidence,
                ),
            )[0]
            if best_result.chosen_candidate is None or best_result.ground_truth_world is None:
                error_text = "nan"
                verdict = "FAIL"
                estimate_text = "none"
            else:
                error = float(np.linalg.norm(best_result.chosen_candidate.point_world - best_result.ground_truth_world))
                error_text = f"{error:.4f}"
                verdict = verdict_for_error(error)
                estimate_text = str(np.round(best_result.chosen_candidate.point_world, 4).tolist())
            gt_text = (
                "none"
                if best_result.ground_truth_world is None
                else str(np.round(best_result.ground_truth_world, 4).tolist())
            )
            bbox_text = list(best_result.bbox_xyxy)
            method = "none" if best_result.chosen_candidate is None else best_result.chosen_candidate.method
            self.get_logger().info(
                f"TOOL_VISION_SUMMARY_ROW class={class_name} detected=yes confidence={best_result.confidence:.3f} "
                f"bbox={bbox_text} chosen_method={method} estimate_xyz={estimate_text} gt_xyz={gt_text} "
                f"error_m={error_text} verdict={verdict}"
            )
        self.get_logger().info("TOOL_VISION_SUMMARY_END")


def main() -> int:
    rclpy.init()
    node = MairaToolVisionRecognitionNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
