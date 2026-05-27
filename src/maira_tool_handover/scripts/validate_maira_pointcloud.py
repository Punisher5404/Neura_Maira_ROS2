#!/usr/bin/env python3

import time
from dataclasses import dataclass
from typing import Optional

import numpy as np
import rclpy
from geometry_msgs.msg import TransformStamped
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import QoSPresetProfiles
from sensor_msgs.msg import PointCloud2
from sensor_msgs_py import point_cloud2
import tf2_ros
from tf2_msgs.msg import TFMessage


@dataclass(frozen=True)
class RegionCheck:
    name: str
    crop_min: np.ndarray
    crop_max: np.ndarray


@dataclass(frozen=True)
class HammerReference:
    name: str
    point: np.ndarray


@dataclass(frozen=True)
class HammerEstimate:
    name: str
    point: np.ndarray
    crop_min: np.ndarray
    crop_max: np.ndarray


class PointCloudValidator(Node):
    def __init__(self) -> None:
        super().__init__("validate_maira_pointcloud")
        self.declare_parameter("pointcloud_topic", "/maira7M_camera/points")
        self.declare_parameter("target_frame", "world")
        self.declare_parameter("timeout_sec", 20.0)
        self.declare_parameter("save_world_points_path", "")
        self.declare_parameter("crop_min", [0.56, -0.08, 0.36])
        self.declare_parameter("crop_max", [0.86, 0.18, 0.45])
        self.declare_parameter("table_top_z", 0.35)
        self.declare_parameter("table_tolerance_z", 0.02)
        self.pointcloud_topic = self.get_parameter("pointcloud_topic").value
        self.target_frame = self.get_parameter("target_frame").value
        self.timeout_sec = float(self.get_parameter("timeout_sec").value)
        self.save_world_points_path = self.get_parameter("save_world_points_path").value
        self.crop_min = np.array(self.get_parameter("crop_min").value, dtype=np.float64)
        self.crop_max = np.array(self.get_parameter("crop_max").value, dtype=np.float64)
        self.table_top_z = float(self.get_parameter("table_top_z").value)
        self.table_tolerance_z = float(self.get_parameter("table_tolerance_z").value)
        self.latest_cloud: Optional[PointCloud2] = None
        self.latest_world_pose_msg: Optional[TFMessage] = None
        self.tf_buffer = tf2_ros.Buffer(cache_time=Duration(seconds=30.0))
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self, spin_thread=False)
        self.create_subscription(
            PointCloud2,
            self.pointcloud_topic,
            self.pointcloud_callback,
            QoSPresetProfiles.SENSOR_DATA.value,
        )
        self.create_subscription(
            TFMessage,
            "/world/empty/pose/info",
            self.world_pose_callback,
            QoSPresetProfiles.SENSOR_DATA.value,
        )

    def pointcloud_callback(self, msg: PointCloud2) -> None:
        self.latest_cloud = msg

    def world_pose_callback(self, msg: TFMessage) -> None:
        self.latest_world_pose_msg = msg

    def wait_for_cloud(self) -> PointCloud2:
        deadline = time.monotonic() + self.timeout_sec
        while rclpy.ok() and self.latest_cloud is None:
            if time.monotonic() > deadline:
                raise TimeoutError(f"Timed out waiting for {self.pointcloud_topic}")
            rclpy.spin_once(self, timeout_sec=0.2)
        return self.latest_cloud

    def wait_for_world_pose(self) -> TFMessage:
        deadline = time.monotonic() + self.timeout_sec
        while rclpy.ok() and self.latest_world_pose_msg is None:
            if time.monotonic() > deadline:
                raise TimeoutError("Timed out waiting for /world/empty/pose/info")
            rclpy.spin_once(self, timeout_sec=0.2)
        return self.latest_world_pose_msg

    def lookup_transform(self, source_frame: str) -> TransformStamped:
        deadline = time.monotonic() + self.timeout_sec
        while rclpy.ok():
            try:
                return self.tf_buffer.lookup_transform(
                    self.target_frame,
                    source_frame,
                    rclpy.time.Time(),
                    timeout=Duration(seconds=0.5),
                )
            except Exception:
                if time.monotonic() > deadline:
                    raise
                rclpy.spin_once(self, timeout_sec=0.2)
        raise RuntimeError("ROS shutdown while waiting for TF")

    def as_numpy(self, cloud: PointCloud2) -> np.ndarray:
        points = point_cloud2.read_points_numpy(cloud, field_names=("x", "y", "z"), skip_nans=False)
        if points.size == 0:
            return np.empty((0, 3), dtype=np.float32)
        if points.ndim == 1:
            points = points.reshape((-1, 3))
        mask = np.isfinite(points).all(axis=1)
        return np.asarray(points[mask], dtype=np.float32)

    def transform_points(self, points: np.ndarray, source_frame: str) -> np.ndarray:
        transform = self.lookup_transform(source_frame)
        q = transform.transform.rotation
        t = transform.transform.translation
        rotation = np.array(
            [
                [1.0 - 2.0 * (q.y * q.y + q.z * q.z), 2.0 * (q.x * q.y - q.z * q.w), 2.0 * (q.x * q.z + q.y * q.w)],
                [2.0 * (q.x * q.y + q.z * q.w), 1.0 - 2.0 * (q.x * q.x + q.z * q.z), 2.0 * (q.y * q.z - q.x * q.w)],
                [2.0 * (q.x * q.z - q.y * q.w), 2.0 * (q.y * q.z + q.x * q.w), 1.0 - 2.0 * (q.x * q.x + q.y * q.y)],
            ],
            dtype=np.float64,
        )
        translation = np.array([t.x, t.y, t.z], dtype=np.float64)
        return (points.astype(np.float64) @ rotation.T) + translation

    def crop_points(self, points: np.ndarray, crop: RegionCheck) -> np.ndarray:
        mask = np.all(points >= crop.crop_min, axis=1) & np.all(points <= crop.crop_max, axis=1)
        return points[mask]

    def report_region(self, crop: RegionCheck, points: np.ndarray) -> None:
        if points.size == 0:
            self.get_logger().info(
                f"{crop.name}: no points in crop {crop.crop_min.tolist()} to {crop.crop_max.tolist()} -> FAIL"
            )
            return
        bounds_min = points.min(axis=0)
        bounds_max = points.max(axis=0)
        self.get_logger().info(
            f"{crop.name}: count={len(points)} bounds_min={bounds_min.tolist()} bounds_max={bounds_max.tolist()}"
        )

    def hammer_ground_truth_references(self, world_pose_msg: TFMessage) -> list[HammerReference]:
        hammer_model_origin = None
        for transform in world_pose_msg.transforms:
            if transform.child_frame_id == "hammer":
                hammer_model_origin = np.array(
                    [
                        transform.transform.translation.x,
                        transform.transform.translation.y,
                        transform.transform.translation.z,
                    ],
                    dtype=np.float64,
                )
                break
        if hammer_model_origin is None:
            hammer_model_origin = np.array([0.64, -0.02, 0.37], dtype=np.float64)

        handle_center = hammer_model_origin + np.array([0.165, 0.020, 0.020], dtype=np.float64)
        head_center = hammer_model_origin + np.array([0.035, 0.080, 0.020], dtype=np.float64)
        handle_volume = 0.240 * 0.030 * 0.030
        head_volume = 0.070 * 0.160 * 0.040
        collision_composite = (handle_center * handle_volume + head_center * head_volume) / (
            handle_volume + head_volume
        )
        return [
            HammerReference("hammer_model_origin", hammer_model_origin),
            HammerReference("hammer_handle_collision_center", handle_center),
            HammerReference("hammer_head_collision_center", head_center),
            HammerReference("hammer_collision_composite_center", collision_composite),
        ]

    def estimate_hammer(self, world_points: np.ndarray) -> list[HammerEstimate]:
        hammer_crop = RegionCheck("hammer_crop", self.crop_min, self.crop_max)
        crop_points = self.crop_points(world_points, hammer_crop)
        if crop_points.size == 0:
            return []

        # Remove the platform top by keeping points slightly above the top surface.
        hammer_points = crop_points[crop_points[:, 2] > (self.table_top_z + self.table_tolerance_z)]
        if hammer_points.size == 0:
            hammer_points = crop_points

        centroid = hammer_points.mean(axis=0)
        bounds_min = hammer_points.min(axis=0)
        bounds_max = hammer_points.max(axis=0)
        bbox_center = 0.5 * (bounds_min + bounds_max)
        return [
            HammerEstimate("visible_surface_centroid", centroid, bounds_min, bounds_max),
            HammerEstimate("bounding_box_center", bbox_center, bounds_min, bounds_max),
        ]

    def run(self) -> None:
        cloud = self.wait_for_cloud()
        world_pose_msg = self.wait_for_world_pose()
        camera_points = self.as_numpy(cloud)
        if camera_points.size == 0:
            raise RuntimeError("PointCloud2 received but contains no finite xyz points")
        world_points = self.transform_points(camera_points, cloud.header.frame_id)

        self.get_logger().info(f"topic={self.pointcloud_topic}")
        self.get_logger().info(f"frame_id={cloud.header.frame_id}")
        self.get_logger().info(
            f"width={cloud.width} height={cloud.height} point_step={cloud.point_step} row_step={cloud.row_step}"
        )
        self.get_logger().info(
            f"finite_points={len(camera_points)} camera_bounds_min={camera_points.min(axis=0).tolist()} "
            f"camera_bounds_max={camera_points.max(axis=0).tolist()}"
        )
        self.get_logger().info(
            f"{self.target_frame}_bounds_min={world_points.min(axis=0).tolist()} "
            f"{self.target_frame}_bounds_max={world_points.max(axis=0).tolist()}"
        )
        self.get_logger().info(
            f"{self.target_frame}_centroid={world_points.mean(axis=0).tolist()}"
        )

        platform_crop = RegionCheck(
            name="hammer_platform_region",
            crop_min=np.array([0.48, -0.18, 0.32], dtype=np.float64),
            crop_max=np.array([0.80, 0.14, 0.37], dtype=np.float64),
        )
        self.report_region(platform_crop, self.crop_points(world_points, platform_crop))

        references = self.hammer_ground_truth_references(world_pose_msg)
        estimates = self.estimate_hammer(world_points)
        if not estimates:
            self.get_logger().info("hammer_estimate: no points survived hammer crop")
        for estimate in estimates:
            self.get_logger().info(
                f"{estimate.name}: point={estimate.point.tolist()} bounds_min={estimate.crop_min.tolist()} "
                f"bounds_max={estimate.crop_max.tolist()}"
            )
            for reference in references:
                error = float(np.linalg.norm(estimate.point - reference.point))
                verdict = "PASS" if error < 0.05 else "QUESTIONABLE" if error < 0.10 else "FAIL"
                self.get_logger().info(
                    f"{estimate.name} vs {reference.name}: reference={reference.point.tolist()} "
                    f"error_m={error:.4f} result={verdict}"
                )

        if self.save_world_points_path:
            np.save(self.save_world_points_path, world_points)
            self.get_logger().info(f"saved_world_points={self.save_world_points_path}")


def main() -> int:
    rclpy.init()
    node = PointCloudValidator()
    try:
        node.run()
    except Exception as exc:
        node.get_logger().error(str(exc))
        node.destroy_node()
        rclpy.shutdown()
        return 1
    node.destroy_node()
    rclpy.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
