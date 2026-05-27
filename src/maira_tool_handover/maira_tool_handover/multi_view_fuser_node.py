#!/usr/bin/env python3
import math
from collections import defaultdict, deque
from dataclasses import dataclass
from typing import Deque, Dict, List, Optional, Tuple

import numpy as np
import rclpy
from geometry_msgs.msg import Point, Pose, PoseArray, PoseStamped, Quaternion
from rclpy.node import Node
from sensor_msgs.msg import CameraInfo
from std_msgs.msg import Header, String
from tf2_ros import Buffer, TransformException, TransformListener
from vision_msgs.msg import Detection2D, Detection2DArray


@dataclass
class RaySample:
    origin: np.ndarray
    direction: np.ndarray
    frame_id: str


def normalize_vector(x: float, y: float, z: float) -> np.ndarray:
    vector = np.array([x, y, z], dtype=float)
    norm = np.linalg.norm(vector)
    if norm <= 1e-9:
        return np.array([0.0, 0.0, 1.0], dtype=float)
    return vector / norm


def quaternion_to_rotation_matrix(quaternion: Quaternion) -> np.ndarray:
    x = quaternion.x
    y = quaternion.y
    z = quaternion.z
    w = quaternion.w
    return np.array(
        [
            [1.0 - (2.0 * ((y * y) + (z * z))), 2.0 * ((x * y) - (z * w)), 2.0 * ((x * z) + (y * w))],
            [2.0 * ((x * y) + (z * w)), 1.0 - (2.0 * ((x * x) + (z * z))), 2.0 * ((y * z) - (x * w))],
            [2.0 * ((x * z) - (y * w)), 2.0 * ((y * z) + (x * w)), 1.0 - (2.0 * ((x * x) + (y * y)))],
        ],
        dtype=float,
    )


class MultiViewFuserNode(Node):
    def __init__(self):
        super().__init__("multi_view_fuser")
        self.declare_parameter("camera_info_topic", "/maira7M_camera/camera_info")
        self.declare_parameter("output_frame", "maira7M_root_link")
        self.declare_parameter("camera_frame", "")
        self.declare_parameter("window_size", 20)
        self.declare_parameter("outlier_drop_fraction", 0.2)
        self.declare_parameter("min_rays_to_publish", 3)
        self.declare_parameter("tf_lookup_use_latest", True)

        self.camera_info_topic = self.get_parameter("camera_info_topic").get_parameter_value().string_value
        self.output_frame = self.get_parameter("output_frame").get_parameter_value().string_value
        self.camera_frame_param = self.get_parameter("camera_frame").get_parameter_value().string_value
        self.window_size = max(3, int(self.get_parameter("window_size").value))
        self.outlier_drop_fraction = min(0.49, max(0.0, float(self.get_parameter("outlier_drop_fraction").value)))
        self.min_rays_to_publish = max(1, int(self.get_parameter("min_rays_to_publish").value))
        self.tf_lookup_use_latest = bool(self.get_parameter("tf_lookup_use_latest").value)

        self.camera_matrix: Optional[List[float]] = None
        self.camera_frame = self.camera_frame_param
        self.target_label = ""
        self.latest_target_detection: Optional[Detection2D] = None
        self.target_samples: Dict[str, Deque[RaySample]] = defaultdict(lambda: deque(maxlen=self.window_size))
        self.class_samples: Dict[str, Deque[RaySample]] = defaultdict(lambda: deque(maxlen=self.window_size))
        self.previous_fused_points: Dict[str, np.ndarray] = {}
        self.warned_missing_camera_info = False
        self.warned_tf_fallback = False

        self.points_pub = self.create_publisher(PoseArray, "/tool_points_fused", 10)
        self.target_point_pub = self.create_publisher(PoseStamped, "/target_tool_point_fused", 10)
        self.create_subscription(CameraInfo, self.camera_info_topic, self.camera_info_callback, 10)
        self.create_subscription(Detection2DArray, "/tool_detections", self.detections_callback, 10)
        self.create_subscription(Detection2D, "/target_tool_detection", self.target_detection_callback, 10)
        self.create_subscription(String, "/target_tool_label", self.target_label_callback, 10)

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

    def camera_info_callback(self, msg: CameraInfo):
        self.camera_matrix = list(msg.k)
        if msg.header.frame_id:
            self.camera_frame = msg.header.frame_id

    def target_label_callback(self, msg: String):
        self.target_label = msg.data.strip().lower()

    def target_detection_callback(self, msg: Detection2D):
        self.latest_target_detection = msg

    def detections_callback(self, msg: Detection2DArray):
        fused_results = []
        for detection in msg.detections:
            label = self.get_label(detection)
            if not label:
                continue
            sample = self.make_ray_sample(detection, msg.header.frame_id, msg.header.stamp)
            if sample is None:
                continue
            self.append_sample(self.class_samples[label], sample)
            fused = self.fuse_samples(list(self.class_samples[label]))
            if fused is not None:
                fused_results.append((label, sample.frame_id, fused[0], fused[1]))

            if self.target_label and label == self.target_label:
                self.append_sample(self.target_samples[label], sample)

        self.publish_fused_points(msg.header, fused_results)
        self.publish_target_fused_point(msg.header.stamp)

    def publish_fused_points(self, header, fused_results):
        pose_array = PoseArray()
        pose_array.header = Header()
        pose_array.header.stamp = header.stamp
        pose_array.header.frame_id = header.frame_id
        frame_id = None
        for label, sample_frame, fused_point, mean_residual in fused_results:
            if frame_id is None:
                frame_id = sample_frame
                pose_array.header.frame_id = frame_id
            if sample_frame != frame_id:
                continue
            pose_array.poses.append(self.make_pose(fused_point))
            self.log_stability(label, fused_point, mean_residual, sample_frame)
        self.points_pub.publish(pose_array)

    def publish_target_fused_point(self, stamp):
        if not self.target_label:
            return
        samples = list(self.target_samples.get(self.target_label, []))
        fused = self.fuse_samples(samples)
        if fused is None:
            return
        sample_frame = samples[0].frame_id
        fused_point, mean_residual = fused
        self.log_stability(f"{self.target_label}/target", fused_point, mean_residual, sample_frame)

        msg = PoseStamped()
        msg.header = Header()
        msg.header.stamp = stamp
        msg.header.frame_id = sample_frame
        msg.pose = self.make_pose(fused_point)
        self.target_point_pub.publish(msg)

    def append_sample(self, storage: Deque[RaySample], sample: RaySample):
        if storage and storage[0].frame_id != sample.frame_id:
            storage.clear()
        storage.append(sample)

    def get_label(self, detection: Detection2D) -> str:
        if not detection.results:
            return ""
        return detection.results[0].hypothesis.class_id.strip().lower()

    def make_ray_sample(self, detection: Detection2D, fallback_frame: str, stamp) -> Optional[RaySample]:
        if not self.camera_matrix:
            if not self.warned_missing_camera_info:
                self.get_logger().warning("No CameraInfo received yet; fused rays are waiting for intrinsics.")
                self.warned_missing_camera_info = True
            return None

        camera_frame = self.camera_frame or self.camera_frame_param or fallback_frame
        fx = float(self.camera_matrix[0])
        fy = float(self.camera_matrix[4])
        cx = float(self.camera_matrix[2])
        cy = float(self.camera_matrix[5])
        u = float(detection.bbox.center.position.x)
        v = float(detection.bbox.center.position.y)
        ray_camera = normalize_vector((u - cx) / fx, (v - cy) / fy, 1.0)

        if self.output_frame and camera_frame:
            try:
                transform = self.lookup_transform(self.output_frame, camera_frame, stamp)
                rotation = quaternion_to_rotation_matrix(transform.transform.rotation)
                origin = np.array(
                    [
                        transform.transform.translation.x,
                        transform.transform.translation.y,
                        transform.transform.translation.z,
                    ],
                    dtype=float,
                )
                direction = rotation @ ray_camera
                direction = direction / np.linalg.norm(direction)
                return RaySample(origin=origin, direction=direction, frame_id=self.output_frame)
            except TransformException as exc:
                if not self.warned_tf_fallback:
                    self.get_logger().warning(
                        f"TF unavailable for {camera_frame} -> {self.output_frame}; fusing in camera frame. ({exc})"
                    )
                    self.warned_tf_fallback = True

        return RaySample(origin=np.zeros(3, dtype=float), direction=ray_camera, frame_id=camera_frame)

    def lookup_transform(self, target_frame: str, source_frame: str, stamp):
        try:
            return self.tf_buffer.lookup_transform(target_frame, source_frame, rclpy.time.Time.from_msg(stamp))
        except TransformException:
            if self.tf_lookup_use_latest:
                return self.tf_buffer.lookup_transform(target_frame, source_frame, rclpy.time.Time())
            raise

    def fuse_samples(self, samples: List[RaySample]) -> Optional[Tuple[np.ndarray, float]]:
        if len(samples) < self.min_rays_to_publish:
            return None

        point, residuals = self.solve_least_squares(samples)
        if point is None:
            return None

        keep_count = max(self.min_rays_to_publish, int(math.ceil(len(samples) * (1.0 - self.outlier_drop_fraction))))
        if len(samples) > keep_count:
            ranked = sorted(zip(samples, residuals), key=lambda item: item[1])
            samples = [sample for sample, _ in ranked[:keep_count]]
            point, residuals = self.solve_least_squares(samples)
            if point is None:
                return None

        mean_residual = float(sum(residuals) / len(residuals))
        return point, mean_residual

    def solve_least_squares(self, samples: List[RaySample]) -> Tuple[Optional[np.ndarray], List[float]]:
        lhs = np.zeros((3, 3), dtype=float)
        rhs = np.zeros(3, dtype=float)
        projectors = []
        for sample in samples:
            direction = sample.direction / np.linalg.norm(sample.direction)
            projector = np.eye(3) - np.outer(direction, direction)
            lhs += projector
            rhs += projector @ sample.origin
            projectors.append(projector)

        try:
            point = np.linalg.solve(lhs, rhs)
        except np.linalg.LinAlgError:
            point, _, _, _ = np.linalg.lstsq(lhs, rhs, rcond=None)

        residuals = [
            float(np.linalg.norm(projector @ (point - sample.origin)))
            for projector, sample in zip(projectors, samples)
        ]
        return point, residuals

    def make_pose(self, fused_point: np.ndarray) -> Pose:
        pose = Pose()
        pose.position = Point(x=float(fused_point[0]), y=float(fused_point[1]), z=float(fused_point[2]))
        pose.orientation.w = 1.0
        return pose

    def log_stability(self, label: str, fused_point: np.ndarray, mean_residual: float, frame_id: str):
        previous = self.previous_fused_points.get(label)
        delta_m = float(np.linalg.norm(fused_point - previous)) if previous is not None else 0.0
        self.previous_fused_points[label] = fused_point
        self.get_logger().info(
            f"{label} fused_point=({fused_point[0]:.3f}, {fused_point[1]:.3f}, {fused_point[2]:.3f})"
            f" frame={frame_id} delta_m={delta_m:.4f} residual_mean={mean_residual:.4f}"
        )


def main():
    rclpy.init()
    node = MultiViewFuserNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            try:
                rclpy.shutdown()
            except RuntimeError:
                pass


if __name__ == "__main__":
    main()
