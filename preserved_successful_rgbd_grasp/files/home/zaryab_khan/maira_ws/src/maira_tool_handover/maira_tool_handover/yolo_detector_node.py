#!/usr/bin/env python3
import os
from pathlib import Path

os.environ.setdefault("YOLO_CONFIG_DIR", "/tmp/Ultralytics")

import cv2
from cv_bridge import CvBridge
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from vision_msgs.msg import BoundingBox2D, Detection2D, Detection2DArray, ObjectHypothesisWithPose
from ultralytics import YOLO


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


class YoloDetectorNode(Node):
    def __init__(self):
        super().__init__("yolo_detector")
        self.declare_parameter("image_topic", "/maira7M_camera/image_raw")
        self.declare_parameter("weights_path", "")
        self.declare_parameter("conf_threshold", 0.25)
        self.declare_parameter("iou_threshold", 0.45)
        self.declare_parameter("device", "cpu")
        self.declare_parameter("publish_debug_image", True)
        self.declare_parameter("offline_folder", "")
        self.declare_parameter("rate_hz", 5.0)
        self.declare_parameter("offline_frame_id", "maira7M_camera_optical_frame")
        self.declare_parameter("class_names", ["screwdriver", "spanner", "saw", "hammer"])
        self.declare_parameter("class_aliases", [""])

        self.image_topic = self.get_parameter("image_topic").get_parameter_value().string_value
        self.weights_path = self.get_parameter("weights_path").get_parameter_value().string_value
        self.conf_threshold = self.get_parameter("conf_threshold").value
        self.iou_threshold = self.get_parameter("iou_threshold").value
        self.device = self.get_parameter("device").get_parameter_value().string_value
        self.publish_debug_image = self.get_parameter("publish_debug_image").value
        self.offline_folder = self.get_parameter("offline_folder").get_parameter_value().string_value
        self.rate_hz = float(self.get_parameter("rate_hz").value)
        self.offline_frame_id = self.get_parameter("offline_frame_id").get_parameter_value().string_value
        self.class_names = list(self.get_parameter("class_names").value)
        self.class_aliases = self.parse_class_aliases(self.get_parameter("class_aliases").value)

        if not self.weights_path:
            raise ValueError("weights_path parameter is required")

        self.bridge = CvBridge()
        self.model = YOLO(self.weights_path)
        model_names = getattr(self.model.model, "names", None) or getattr(self.model, "names", None)
        self.class_name_map = self.resolve_class_names(model_names)
        self.detections_pub = self.create_publisher(Detection2DArray, "/tool_detections", 10)
        self.debug_pub = self.create_publisher(Image, "/tool_debug_image", 10)
        self.subscription = None
        self.timer = None
        self.offline_images = []
        self.offline_index = 0

        if self.offline_folder:
            folder = Path(self.offline_folder).expanduser().resolve()
            self.offline_images = sorted(
                path for path in folder.iterdir() if path.suffix.lower() in IMAGE_EXTENSIONS
            )
            if not self.offline_images:
                raise FileNotFoundError(f"No images found in offline_folder: {folder}")
            self.timer = self.create_timer(max(0.01, 1.0 / self.rate_hz), self.process_next_offline_image)
            self.get_logger().info(f"Offline mode enabled with {len(self.offline_images)} images from {folder}")
        else:
            self.subscription = self.create_subscription(Image, self.image_topic, self.image_callback, 10)
            self.get_logger().info(f"Live mode enabled on {self.image_topic}")

    def image_callback(self, msg: Image):
        try:
            image = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
        except Exception as exc:
            self.get_logger().error(f"Failed to convert image: {exc}")
            return
        self.run_inference(image, msg.header)

    def process_next_offline_image(self):
        image_path = self.offline_images[self.offline_index]
        image = cv2.imread(str(image_path))
        if image is None:
            self.get_logger().warning(f"Skipping unreadable image: {image_path}")
            self.offline_index = (self.offline_index + 1) % len(self.offline_images)
            return

        msg = Image()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = self.offline_frame_id
        self.run_inference(image, msg.header)
        self.offline_index = (self.offline_index + 1) % len(self.offline_images)

    def run_inference(self, image, header):
        results = self.model.predict(
            source=image,
            conf=self.conf_threshold,
            iou=self.iou_threshold,
            device=self.device,
            verbose=False,
        )
        result = results[0]
        detections_msg = Detection2DArray()
        detections_msg.header = header

        debug_image = image.copy()
        if result.boxes is not None:
            for idx, box in enumerate(result.boxes):
                detection = self.make_detection(header, idx, box)
                detections_msg.detections.append(detection)
                if self.publish_debug_image:
                    self.draw_detection(debug_image, detection)

        self.detections_pub.publish(detections_msg)

        if self.publish_debug_image:
            debug_msg = self.bridge.cv2_to_imgmsg(debug_image, encoding="bgr8")
            debug_msg.header = header
            self.debug_pub.publish(debug_msg)

    def make_detection(self, header, index, box):
        xyxy = box.xyxy[0].tolist()
        cls_idx = int(box.cls[0].item())
        score = float(box.conf[0].item())
        label = self.class_name_map.get(cls_idx, str(cls_idx))
        label = self.class_aliases.get(label, label)

        detection = Detection2D()
        detection.header = header
        detection.id = f"{header.stamp.sec}-{header.stamp.nanosec}-{index}"

        hypothesis = ObjectHypothesisWithPose()
        hypothesis.hypothesis.class_id = label
        hypothesis.hypothesis.score = score
        detection.results.append(hypothesis)

        x_min, y_min, x_max, y_max = xyxy
        bbox = BoundingBox2D()
        bbox.center.position.x = (x_min + x_max) / 2.0
        bbox.center.position.y = (y_min + y_max) / 2.0
        bbox.center.theta = 0.0
        bbox.size_x = max(0.0, x_max - x_min)
        bbox.size_y = max(0.0, y_max - y_min)
        detection.bbox = bbox
        return detection

    def draw_detection(self, image, detection):
        if not detection.results:
            return
        label = detection.results[0].hypothesis.class_id
        score = float(detection.results[0].hypothesis.score)
        cx = float(detection.bbox.center.position.x)
        cy = float(detection.bbox.center.position.y)
        half_w = float(detection.bbox.size_x) / 2.0
        half_h = float(detection.bbox.size_y) / 2.0
        x_min = int(round(cx - half_w))
        y_min = int(round(cy - half_h))
        x_max = int(round(cx + half_w))
        y_max = int(round(cy + half_h))
        color = (255, 255, 0)
        cv2.rectangle(image, (x_min, y_min), (x_max, y_max), color, 2)
        text = f"{label} {score:.2f}"
        text_y = max(18, y_min - 6)
        cv2.putText(image, text, (x_min, text_y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2, cv2.LINE_AA)

    def resolve_class_names(self, names):
        if isinstance(names, dict) and names:
            return {int(index): str(label) for index, label in names.items()}
        if isinstance(names, (list, tuple)) and names:
            return {index: str(label) for index, label in enumerate(names)}
        return {index: str(label) for index, label in enumerate(self.class_names)}

    @staticmethod
    def parse_class_aliases(entries):
        aliases = {}
        for entry in entries:
            text = str(entry).strip()
            if ":" not in text:
                continue
            source, target = text.split(":", 1)
            source = source.strip()
            target = target.strip()
            if source and target:
                aliases[source] = target
        return aliases


def main():
    rclpy.init()
    node = YoloDetectorNode()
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
