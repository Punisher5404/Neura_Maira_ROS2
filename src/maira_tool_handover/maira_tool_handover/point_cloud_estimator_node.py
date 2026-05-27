#!/usr/bin/env python3
from __future__ import annotations

from collections import deque
import math
import time
from typing import Iterable

import numpy as np
import rclpy
from geometry_msgs.msg import Pose, PoseArray, PoseStamped, Vector3
from rclpy.node import Node
from sensor_msgs.msg import PointCloud2
from sensor_msgs_py import point_cloud2
from std_msgs.msg import ColorRGBA, Header
from tf2_ros import Buffer, TransformException, TransformListener
from visualization_msgs.msg import Marker, MarkerArray


def quaternion_to_matrix(x: float, y: float, z: float, w: float) -> np.ndarray:
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def pointcloud_xyz_array(msg: PointCloud2) -> np.ndarray:
    try:
        points = point_cloud2.read_points_numpy(msg, field_names=("x", "y", "z"), skip_nans=True)
        return np.asarray(points, dtype=np.float32).reshape((-1, 3))
    except Exception:
        rows = point_cloud2.read_points(msg, field_names=("x", "y", "z"), skip_nans=True)
        return np.asarray(list(rows), dtype=np.float32).reshape((-1, 3))


class PointCloudEstimatorNode(Node):
    def __init__(self) -> None:
        super().__init__("point_cloud_estimator")
        self.declare_parameter("point_cloud_topic", "/maira7M_camera/points")
        self.declare_parameter("target_frame", "world")
        self.declare_parameter("tf_lookup_use_latest", True)
        self.declare_parameter("max_points", 60000)
        self.declare_parameter("workspace_min", [0.05, -0.85, 0.34])
        self.declare_parameter("workspace_max", [1.20, 0.85, 1.20])
        self.declare_parameter("table_z", 0.375)
        self.declare_parameter("table_clearance_m", 0.025)
        self.declare_parameter("voxel_size_m", 0.035)
        self.declare_parameter("cluster_tolerance_voxels", 1)
        self.declare_parameter("min_cluster_points", 20)
        self.declare_parameter("max_clusters", 8)
        self.declare_parameter("publish_rate_hz", 5.0)

        self.point_cloud_topic = self.get_parameter("point_cloud_topic").get_parameter_value().string_value
        self.target_frame = self.get_parameter("target_frame").get_parameter_value().string_value
        self.tf_lookup_use_latest = bool(self.get_parameter("tf_lookup_use_latest").value)
        self.max_points = max(1000, int(self.get_parameter("max_points").value))
        self.workspace_min = np.asarray(self.get_parameter("workspace_min").value, dtype=np.float32)
        self.workspace_max = np.asarray(self.get_parameter("workspace_max").value, dtype=np.float32)
        self.table_z = float(self.get_parameter("table_z").value)
        self.table_clearance_m = float(self.get_parameter("table_clearance_m").value)
        self.voxel_size_m = max(0.005, float(self.get_parameter("voxel_size_m").value))
        self.cluster_tolerance_voxels = max(1, int(self.get_parameter("cluster_tolerance_voxels").value))
        self.min_cluster_points = max(1, int(self.get_parameter("min_cluster_points").value))
        self.max_clusters = max(1, int(self.get_parameter("max_clusters").value))
        self.publish_period_sec = 1.0 / max(0.1, float(self.get_parameter("publish_rate_hz").value))
        self.last_publish_time = 0.0

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        self.object_pose_pub = self.create_publisher(PoseStamped, "/perception/object_candidate_pose", 10)
        self.object_candidates_pub = self.create_publisher(PoseArray, "/perception/object_candidates", 10)
        self.obstacle_cloud_pub = self.create_publisher(PointCloud2, "/perception/obstacle_cloud", 10)
        self.markers_pub = self.create_publisher(MarkerArray, "/perception/object_candidate_markers", 10)

        self.create_subscription(PointCloud2, self.point_cloud_topic, self.point_cloud_callback, 10)
        self.get_logger().info(
            f"Point-cloud estimator listening on {self.point_cloud_topic}, publishing in {self.target_frame}"
        )

    def point_cloud_callback(self, msg: PointCloud2) -> None:
        now = time.monotonic()
        if now - self.last_publish_time < self.publish_period_sec:
            return
        self.last_publish_time = now

        points = pointcloud_xyz_array(msg)
        if points.size == 0:
            return

        if points.shape[0] > self.max_points:
            step = int(math.ceil(points.shape[0] / self.max_points))
            points = points[::step]

        finite = np.isfinite(points).all(axis=1)
        points = points[finite]
        if points.size == 0:
            return

        try:
            points = self.transform_points(points, msg.header.frame_id, msg.header.stamp)
        except TransformException as exc:
            self.get_logger().warning(
                f"TF unavailable for {msg.header.frame_id} -> {self.target_frame}; skipping cloud. ({exc})",
                throttle_duration_sec=5.0,
            )
            return

        finite = np.isfinite(points).all(axis=1)
        points = points[finite]
        if points.size == 0:
            return

        in_workspace = np.all((points >= self.workspace_min) & (points <= self.workspace_max), axis=1)
        workspace_points = points[in_workspace]
        if workspace_points.size == 0:
            self.publish_empty(msg.header.stamp)
            return

        # First pass removes the active table plane and leaves object/obstacle geometry.
        non_table = workspace_points[:, 2] > (self.table_z + self.table_clearance_m)
        obstacle_points = workspace_points[non_table]
        if obstacle_points.size == 0:
            self.publish_empty(msg.header.stamp)
            return

        clusters = self.cluster_points(obstacle_points)
        clusters = sorted(clusters, key=lambda item: item.shape[0], reverse=True)[: self.max_clusters]
        self.publish_results(msg.header.stamp, obstacle_points, clusters)

    def transform_points(self, points: np.ndarray, source_frame: str, stamp) -> np.ndarray:
        if not source_frame or source_frame == self.target_frame:
            return points

        try:
            transform = self.tf_buffer.lookup_transform(
                self.target_frame,
                source_frame,
                rclpy.time.Time.from_msg(stamp),
            )
        except TransformException:
            if not self.tf_lookup_use_latest:
                raise
            transform = self.tf_buffer.lookup_transform(self.target_frame, source_frame, rclpy.time.Time())

        translation = transform.transform.translation
        rotation = transform.transform.rotation
        matrix = quaternion_to_matrix(rotation.x, rotation.y, rotation.z, rotation.w).astype(np.float32)
        offset = np.array([translation.x, translation.y, translation.z], dtype=np.float32)
        return (points @ matrix.T) + offset

    def cluster_points(self, points: np.ndarray) -> list[np.ndarray]:
        if points.size == 0:
            return []

        voxel_keys = np.floor(points / self.voxel_size_m).astype(np.int32)
        voxel_to_indices: dict[tuple[int, int, int], list[int]] = {}
        for index, key in enumerate(voxel_keys):
            voxel_to_indices.setdefault(tuple(int(value) for value in key), []).append(index)

        remaining = set(voxel_to_indices.keys())
        clusters: list[np.ndarray] = []
        neighbor_offsets = list(self.neighbor_offsets())

        while remaining:
            seed = remaining.pop()
            queue: deque[tuple[int, int, int]] = deque([seed])
            component = [seed]
            while queue:
                voxel = queue.popleft()
                for offset in neighbor_offsets:
                    candidate = (voxel[0] + offset[0], voxel[1] + offset[1], voxel[2] + offset[2])
                    if candidate not in remaining:
                        continue
                    remaining.remove(candidate)
                    queue.append(candidate)
                    component.append(candidate)

            point_indices: list[int] = []
            for voxel in component:
                point_indices.extend(voxel_to_indices[voxel])
            if len(point_indices) >= self.min_cluster_points:
                clusters.append(points[np.asarray(point_indices, dtype=np.int32)])

        return clusters

    def neighbor_offsets(self) -> Iterable[tuple[int, int, int]]:
        radius = self.cluster_tolerance_voxels
        for x in range(-radius, radius + 1):
            for y in range(-radius, radius + 1):
                for z in range(-radius, radius + 1):
                    if x == 0 and y == 0 and z == 0:
                        continue
                    yield x, y, z

    def publish_results(self, stamp, obstacle_points: np.ndarray, clusters: list[np.ndarray]) -> None:
        header = self.make_header(stamp)
        obstacle_cloud = point_cloud2.create_cloud_xyz32(header, obstacle_points.astype(np.float32).tolist())
        self.obstacle_cloud_pub.publish(obstacle_cloud)

        poses = PoseArray()
        poses.header = header
        markers = MarkerArray()
        markers.markers.append(self.delete_all_marker(header))

        for marker_id, cluster in enumerate(clusters):
            centroid = np.mean(cluster, axis=0)
            minimum = np.min(cluster, axis=0)
            maximum = np.max(cluster, axis=0)

            pose = Pose()
            pose.position.x = float(centroid[0])
            pose.position.y = float(centroid[1])
            pose.position.z = float(centroid[2])
            pose.orientation.w = 1.0
            poses.poses.append(pose)
            markers.markers.append(self.cluster_marker(header, marker_id, centroid, minimum, maximum))

        self.object_candidates_pub.publish(poses)
        self.markers_pub.publish(markers)

        if poses.poses:
            target = PoseStamped()
            target.header = header
            target.pose = poses.poses[0]
            self.object_pose_pub.publish(target)
            self.get_logger().info(
                "object_candidate count=%d primary=(%.3f, %.3f, %.3f) obstacle_points=%d"
                % (
                    len(poses.poses),
                    target.pose.position.x,
                    target.pose.position.y,
                    target.pose.position.z,
                    obstacle_points.shape[0],
                ),
                throttle_duration_sec=2.0,
            )

    def publish_empty(self, stamp) -> None:
        header = self.make_header(stamp)
        poses = PoseArray()
        poses.header = header
        self.object_candidates_pub.publish(poses)
        self.markers_pub.publish(MarkerArray(markers=[self.delete_all_marker(header)]))
        self.obstacle_cloud_pub.publish(point_cloud2.create_cloud_xyz32(header, []))

    def make_header(self, stamp) -> Header:
        msg = Header()
        msg.stamp = stamp
        msg.frame_id = self.target_frame
        return msg

    def delete_all_marker(self, header) -> Marker:
        marker = Marker()
        marker.header = header
        marker.ns = "point_cloud_estimator"
        marker.id = 0
        marker.action = Marker.DELETEALL
        return marker

    def cluster_marker(
        self,
        header,
        marker_id: int,
        centroid: np.ndarray,
        minimum: np.ndarray,
        maximum: np.ndarray,
    ) -> Marker:
        marker = Marker()
        marker.header = header
        marker.ns = "point_cloud_estimator"
        marker.id = marker_id + 1
        marker.type = Marker.CUBE
        marker.action = Marker.ADD
        marker.pose.position.x = float(centroid[0])
        marker.pose.position.y = float(centroid[1])
        marker.pose.position.z = float(centroid[2])
        marker.pose.orientation.w = 1.0
        size = np.maximum(maximum - minimum, np.array([0.03, 0.03, 0.03], dtype=np.float32))
        marker.scale = Vector3(x=float(size[0]), y=float(size[1]), z=float(size[2]))
        marker.color = ColorRGBA(r=0.1, g=0.7, b=0.2, a=0.45)
        marker.lifetime.sec = 1
        return marker


def main() -> None:
    rclpy.init()
    node = PointCloudEstimatorNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
