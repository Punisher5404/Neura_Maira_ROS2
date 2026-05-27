#!/usr/bin/env python3
import math
from typing import Tuple

from cv_bridge import CvBridge
import numpy as np
import rclpy
from geometry_msgs.msg import Point, Pose, PoseArray, PoseStamped, Quaternion
from rclpy.node import Node
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import String
from tf2_ros import Buffer, TransformException, TransformListener
from vision_msgs.msg import Detection2D, Detection2DArray


def normalize_vector(x: float, y: float, z: float) -> Tuple[float, float, float]:
    norm = math.sqrt((x * x) + (y * y) + (z * z))
    if norm <= 1e-9:
        return 0.0, 0.0, 1.0
    return x / norm, y / norm, z / norm


def rotate_vector(quaternion: Quaternion, vector: Tuple[float, float, float]) -> Tuple[float, float, float]:
    x, y, z = vector
    qx = quaternion.x
    qy = quaternion.y
    qz = quaternion.z
    qw = quaternion.w

    uvx = (qy * z) - (qz * y)
    uvy = (qz * x) - (qx * z)
    uvz = (qx * y) - (qy * x)

    uuvx = (qy * uvz) - (qz * uvy)
    uuvy = (qz * uvx) - (qx * uvz)
    uuvz = (qx * uvy) - (qy * uvx)

    return (
        x + (2.0 * ((qw * uvx) + uuvx)),
        y + (2.0 * ((qw * uvy) + uuvy)),
        z + (2.0 * ((qw * uvz) + uuvz)),
    )


class ToolLocalizerNode(Node):
    def __init__(self):
        super().__init__("tool_localizer")
        self.declare_parameter("camera_info_topic", "/maira7M_camera/camera_info")
        self.declare_parameter("output_frame", "maira7M_root_link")
        self.declare_parameter("plane_frame", "maira7M_root_link")
        self.declare_parameter("camera_frame", "")
        self.declare_parameter("use_depth", False)
        self.declare_parameter("depth_image_topic", "/maira7M_camera/depth_image")
        self.declare_parameter("depth_min_m", 0.05)
        self.declare_parameter("depth_max_m", 5.0)
        self.declare_parameter("depth_roi_half_size_px", 2)
        self.declare_parameter("fixed_depth_m", 0.6)
        self.declare_parameter("table_plane_z", 0.37)
        self.declare_parameter("fallback_camera_matrix", [0.0])
        self.declare_parameter("fallback_image_width", 1280)
        self.declare_parameter("fallback_image_height", 720)
        self.declare_parameter("tf_lookup_use_latest", True)

        self.camera_info_topic = self.get_parameter("camera_info_topic").get_parameter_value().string_value
        self.output_frame = self.get_parameter("output_frame").get_parameter_value().string_value
        self.plane_frame = self.get_parameter("plane_frame").get_parameter_value().string_value
        self.camera_frame_param = self.get_parameter("camera_frame").get_parameter_value().string_value
        self.use_depth = bool(self.get_parameter("use_depth").value)
        self.depth_image_topic = self.get_parameter("depth_image_topic").get_parameter_value().string_value
        self.depth_min_m = float(self.get_parameter("depth_min_m").value)
        self.depth_max_m = float(self.get_parameter("depth_max_m").value)
        self.depth_roi_half_size_px = max(0, int(self.get_parameter("depth_roi_half_size_px").value))
        self.fixed_depth_m = float(self.get_parameter("fixed_depth_m").value)
        self.table_plane_z = float(self.get_parameter("table_plane_z").value)
        self.tf_lookup_use_latest = bool(self.get_parameter("tf_lookup_use_latest").value)

        fallback_k = [float(value) for value in self.get_parameter("fallback_camera_matrix").value]
        self.fallback_width = int(self.get_parameter("fallback_image_width").value)
        self.fallback_height = int(self.get_parameter("fallback_image_height").value)
        self.fallback_camera_matrix = fallback_k
        self.camera_matrix = None
        self.camera_frame = self.camera_frame_param
        if len(fallback_k) == 9:
            self.camera_matrix = fallback_k
            if not self.camera_frame:
                self.camera_frame = "maira7M_camera_optical_frame"

        self.points_pub = self.create_publisher(PoseArray, "/tool_points", 10)
        self.target_point_pub = self.create_publisher(PoseStamped, "/target_tool_point", 10)
        self.localization_mode_pub = self.create_publisher(String, "/target_tool_localization_mode", 10)
        self.create_subscription(CameraInfo, self.camera_info_topic, self.camera_info_callback, 10)
        self.create_subscription(Detection2DArray, "/tool_detections", self.detections_callback, 10)
        self.create_subscription(Detection2D, "/target_tool_detection", self.target_detection_callback, 10)
        self.depth_subscription = None
        self.bridge = CvBridge()
        self.latest_depth_image = None
        if self.use_depth:
            self.depth_subscription = self.create_subscription(Image, self.depth_image_topic, self.depth_image_callback, 10)

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.warned_missing_camera_info = False
        self.warned_tf_fallback = False
        self.warned_depth_missing = False

        if self.use_depth:
            self.get_logger().info(f"Depth localization enabled on {self.depth_image_topic}")

    def camera_info_callback(self, msg: CameraInfo):
        self.camera_matrix = list(msg.k)
        if msg.header.frame_id:
            self.camera_frame = msg.header.frame_id

    def depth_image_callback(self, msg: Image):
        self.latest_depth_image = msg

    def detections_callback(self, msg: Detection2DArray):
        poses = PoseArray()
        poses.header = msg.header
        resolved_frame = None
        for detection in msg.detections:
            pose, frame_id, _ = self.localize_detection(detection, msg.header.frame_id, msg.header.stamp)
            poses.poses.append(pose)
            if frame_id:
                resolved_frame = frame_id

        if resolved_frame:
            poses.header.frame_id = resolved_frame
        self.points_pub.publish(poses)

    def target_detection_callback(self, msg: Detection2D):
        pose, frame_id, mode = self.localize_detection(msg, msg.header.frame_id, msg.header.stamp)
        target_msg = PoseStamped()
        target_msg.header = msg.header
        if frame_id:
            target_msg.header.frame_id = frame_id
        target_msg.pose = pose
        self.target_point_pub.publish(target_msg)
        self.localization_mode_pub.publish(String(data=mode))

    def localize_detection(self, detection: Detection2D, fallback_frame: str, stamp) -> Tuple[Pose, str, str]:
        pose = Pose()
        pose.orientation.w = 1.0

        camera_matrix = self.camera_matrix
        camera_frame = self.camera_frame or self.camera_frame_param or fallback_frame
        if not camera_matrix:
            if not self.warned_missing_camera_info:
                self.get_logger().warning("No CameraInfo received yet; using fallback camera matrix parameters.")
                self.warned_missing_camera_info = True
            if len(self.fallback_camera_matrix) == 9:
                camera_matrix = self.fallback_camera_matrix
            else:
                width = float(self.fallback_width)
                height = float(self.fallback_height)
                fx = max(1.0, 0.9 * width)
                fy = max(1.0, 0.9 * height)
                cx = width / 2.0
                cy = height / 2.0
                camera_matrix = [fx, 0.0, cx, 0.0, fy, cy, 0.0, 0.0, 1.0]
            if not camera_frame:
                camera_frame = "maira7M_camera_optical_frame"

        fx = float(camera_matrix[0])
        fy = float(camera_matrix[4])
        cx = float(camera_matrix[2])
        cy = float(camera_matrix[5])
        u = float(detection.bbox.center.position.x)
        v = float(detection.bbox.center.position.y)
        ray_camera = normalize_vector((u - cx) / fx, (v - cy) / fy, 1.0)

        if self.use_depth:
            depth_m = self.sample_depth_m(u, v)
            if depth_m is not None:
                pose.position = Point(
                    x=ray_camera[0] * depth_m,
                    y=ray_camera[1] * depth_m,
                    z=ray_camera[2] * depth_m,
                )
                if camera_frame and self.output_frame and self.output_frame not in {camera_frame, ""}:
                    try:
                        transformed = self.transform_point(self.output_frame, camera_frame, stamp, pose.position)
                        pose.position = transformed
                        return pose, self.output_frame, "depth"
                    except TransformException as exc:
                        if not self.warned_tf_fallback:
                            self.get_logger().warning(
                                f"TF unavailable for depth localization {camera_frame} -> {self.output_frame}; falling back to camera frame. ({exc})"
                            )
                            self.warned_tf_fallback = True
                return pose, camera_frame, "depth"
            if not self.warned_depth_missing:
                self.get_logger().warning("Depth localization enabled but no valid depth sample was available; using geometric fallback.")
                self.warned_depth_missing = True

        intersection_frame = self.output_frame or self.plane_frame
        if camera_frame and intersection_frame:
            try:
                transform = self.lookup_transform(intersection_frame, camera_frame, stamp)
                translation = transform.transform.translation
                rotation = transform.transform.rotation
                ray_output = rotate_vector(rotation, ray_camera)
                if abs(ray_output[2]) > 1e-6:
                    scale = (self.table_plane_z - translation.z) / ray_output[2]
                    if scale > 0.0:
                        pose.position.x = translation.x + (ray_output[0] * scale)
                        pose.position.y = translation.y + (ray_output[1] * scale)
                        pose.position.z = self.table_plane_z
                        return pose, intersection_frame, "plane_intersection"
            except TransformException as exc:
                if not self.warned_tf_fallback:
                    self.get_logger().warning(
                        f"TF unavailable for {camera_frame} -> {intersection_frame}; using camera-frame fixed depth fallback. ({exc})"
                    )
                    self.warned_tf_fallback = True

        pose.position = Point(
            x=ray_camera[0] * self.fixed_depth_m,
            y=ray_camera[1] * self.fixed_depth_m,
            z=ray_camera[2] * self.fixed_depth_m,
        )
        return pose, camera_frame, "fixed_depth"

    def sample_depth_m(self, u: float, v: float):
        if self.latest_depth_image is None:
            return None
        try:
            depth = self.bridge.imgmsg_to_cv2(self.latest_depth_image, desired_encoding="passthrough")
        except Exception as exc:
            self.get_logger().warning(f"Failed to convert depth image: {exc}")
            return None

        if depth is None or depth.size == 0:
            return None
        depth = np.asarray(depth)
        height, width = depth.shape[:2]
        cx = int(round(u))
        cy = int(round(v))
        if cx < 0 or cy < 0 or cx >= width or cy >= height:
            return None

        half = self.depth_roi_half_size_px
        x0 = max(0, cx - half)
        x1 = min(width, cx + half + 1)
        y0 = max(0, cy - half)
        y1 = min(height, cy + half + 1)
        roi = depth[y0:y1, x0:x1]
        if np.issubdtype(roi.dtype, np.integer):
            roi_m = roi.astype(np.float32) / 1000.0
        else:
            roi_m = roi.astype(np.float32)
        valid = np.isfinite(roi_m) & (roi_m >= self.depth_min_m) & (roi_m <= self.depth_max_m)
        if not np.any(valid):
            return None
        return float(np.median(roi_m[valid]))

    def transform_point(self, target_frame: str, source_frame: str, stamp, point: Point) -> Point:
        transform = self.lookup_transform(target_frame, source_frame, stamp)
        translation = transform.transform.translation
        rotation = transform.transform.rotation
        rotated = rotate_vector(rotation, (float(point.x), float(point.y), float(point.z)))
        return Point(
            x=float(translation.x + rotated[0]),
            y=float(translation.y + rotated[1]),
            z=float(translation.z + rotated[2]),
        )

    def lookup_transform(self, target_frame: str, source_frame: str, stamp):
        try:
            return self.tf_buffer.lookup_transform(
                target_frame,
                source_frame,
                rclpy.time.Time.from_msg(stamp),
            )
        except TransformException:
            if self.tf_lookup_use_latest:
                return self.tf_buffer.lookup_transform(target_frame, source_frame, rclpy.time.Time())
            raise


def main():
    rclpy.init()
    node = ToolLocalizerNode()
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
