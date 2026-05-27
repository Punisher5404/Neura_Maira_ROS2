#!/usr/bin/env python3
from pathlib import Path

import cv2
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import CameraInfo


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


class PublishStaticCameraInfoNode(Node):
    def __init__(self):
        super().__init__("publish_static_camera_info")
        self.declare_parameter("camera_info_topic", "/maira7M_camera/camera_info")
        self.declare_parameter("offline_folder", "")
        self.declare_parameter("camera_frame", "maira7M_camera_optical_frame")
        self.declare_parameter("publish_rate_hz", 5.0)
        self.declare_parameter("image_width", 0)
        self.declare_parameter("image_height", 0)
        self.declare_parameter("camera_matrix", [0.0])
        self.declare_parameter("distortion_model", "plumb_bob")
        self.declare_parameter("distortion_coefficients", [0.0, 0.0, 0.0, 0.0, 0.0])

        self.camera_info_topic = self.get_parameter("camera_info_topic").get_parameter_value().string_value
        self.offline_folder = self.get_parameter("offline_folder").get_parameter_value().string_value
        self.camera_frame = self.get_parameter("camera_frame").get_parameter_value().string_value
        self.publish_rate_hz = float(self.get_parameter("publish_rate_hz").value)
        self.image_width = int(self.get_parameter("image_width").value)
        self.image_height = int(self.get_parameter("image_height").value)
        self.camera_matrix = [float(value) for value in self.get_parameter("camera_matrix").value]
        self.distortion_model = self.get_parameter("distortion_model").get_parameter_value().string_value
        self.distortion_coefficients = [
            float(value) for value in self.get_parameter("distortion_coefficients").value
        ]

        self.publisher = self.create_publisher(CameraInfo, self.camera_info_topic, 10)
        self.initialize_dimensions()
        self.camera_info = self.build_camera_info()
        self.timer = self.create_timer(max(0.1, 1.0 / self.publish_rate_hz), self.publish_camera_info)

    def initialize_dimensions(self):
        if self.image_width > 0 and self.image_height > 0:
            return
        if not self.offline_folder:
            self.image_width = max(1, self.image_width or 1280)
            self.image_height = max(1, self.image_height or 720)
            return

        folder = Path(self.offline_folder).expanduser().resolve()
        for image_path in sorted(folder.iterdir()):
            if image_path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            image = cv2.imread(str(image_path))
            if image is None:
                continue
            self.image_height, self.image_width = image.shape[:2]
            self.get_logger().info(
                f"Using offline image dimensions {self.image_width}x{self.image_height} from {image_path.name}"
            )
            return

        self.image_width = max(1, self.image_width or 1280)
        self.image_height = max(1, self.image_height or 720)

    def build_camera_info(self) -> CameraInfo:
        msg = CameraInfo()
        msg.header.frame_id = self.camera_frame
        msg.width = self.image_width
        msg.height = self.image_height
        msg.distortion_model = self.distortion_model
        msg.d = self.distortion_coefficients

        if len(self.camera_matrix) != 9:
            fx = 0.9 * float(self.image_width)
            fy = 0.9 * float(self.image_height)
            cx = float(self.image_width) / 2.0
            cy = float(self.image_height) / 2.0
            self.camera_matrix = [fx, 0.0, cx, 0.0, fy, cy, 0.0, 0.0, 1.0]

        msg.k = self.camera_matrix
        msg.r = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
        msg.p = [
            self.camera_matrix[0],
            0.0,
            self.camera_matrix[2],
            0.0,
            0.0,
            self.camera_matrix[4],
            self.camera_matrix[5],
            0.0,
            0.0,
            0.0,
            1.0,
            0.0,
        ]
        return msg

    def publish_camera_info(self):
        self.camera_info.header.stamp = self.get_clock().now().to_msg()
        self.publisher.publish(self.camera_info)


def main():
    rclpy.init()
    node = PublishStaticCameraInfoNode()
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
