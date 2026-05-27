#!/usr/bin/env python3
import os
from pathlib import Path

os.environ.setdefault("YOLO_CONFIG_DIR", "/tmp/Ultralytics")

import cv2
from cv_bridge import CvBridge
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image, CameraInfo
from vision_msgs.msg import BoundingBox2D, Detection2D, Detection2DArray, ObjectHypothesisWithPose
from geometry_msgs.msg import Point, Pose, PoseStamped
from tf2_ros import Buffer, TransformListener, TransformException
import numpy as np
from ultralytics import YOLO


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
DEBUG_LOG_PATH = Path("/tmp/yolo_debug_log.txt")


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
        self.declare_parameter("depth_image_topic", "/maira7M_camera/depth_image")
        self.declare_parameter("camera_info_topic", "/maira7M_camera/camera_info")
        self.declare_parameter("output_frame", "world")
        self.declare_parameter("use_depth", True)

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
        self.depth_image_topic = self.get_parameter("depth_image_topic").get_parameter_value().string_value
        self.camera_info_topic = self.get_parameter("camera_info_topic").get_parameter_value().string_value
        self.output_frame = self.get_parameter("output_frame").get_parameter_value().string_value
        self.use_depth = bool(self.get_parameter("use_depth").value)
        self.debug_log_path = DEBUG_LOG_PATH

        self.debug_log_path.write_text("", encoding="utf-8")

        if not self.weights_path:
            raise ValueError("weights_path parameter is required")

        self.bridge = CvBridge()
        resolved_weights_path = Path(self.weights_path).expanduser().resolve()
        self.weights_path = str(resolved_weights_path)
        self.model = YOLO(self.weights_path)
        model_names = getattr(self.model.model, "names", None) or getattr(self.model, "names", None)
        self.class_name_map = self.resolve_class_names(model_names)

        # Depth and Camera Info
        self.latest_depth_image = None
        self.camera_matrix = None
        self.depth_subscription = None
        self.camera_info_subscription = None
        if self.use_depth:
            self.depth_subscription = self.create_subscription(Image, self.depth_image_topic, self.depth_callback, 10)
            self.camera_info_subscription = self.create_subscription(CameraInfo, self.camera_info_topic, self.camera_info_callback, 10)

        # TF2 Setup
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        self.log_debug(f"Model path being loaded: {self.weights_path}")
        self.log_debug(f"Using default pretrained yolov8n.pt: {resolved_weights_path.name == 'yolov8n.pt'}")
        self.log_debug(f"Model class map: {model_names}")
        self.log_debug(f"Resolved class_name_map: {self.class_name_map}")
        self.log_debug(f"Configured class_names parameter: {self.class_names}")
        self.log_debug(f"Configured class_aliases parameter: {self.class_aliases}")
        if "spanner" in self.class_names:
            self.log_debug("Source of 'spanner': class_names parameter contains 'spanner'")
        if "spanner" in self.class_aliases:
            self.log_debug("Source of 'spanner': class_aliases source contains 'spanner'")
        if "spanner" in self.class_aliases.values():
            self.log_debug("Source of 'spanner': class_aliases target contains 'spanner'")
        if any(str(label).strip().lower() == "spanner" for label in self.class_name_map.values()):
            self.log_debug("Source of 'spanner': resolved model/class map contains 'spanner'")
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

    def depth_callback(self, msg: Image):
        self.latest_depth_image = msg

    def camera_info_callback(self, msg: CameraInfo):
        self.camera_matrix = list(msg.k)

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
        self.log_debug(f"Running inference for frame_id={header.frame_id} stamp={header.stamp.sec}.{header.stamp.nanosec:09d}")

        debug_image = image.copy()
        if result.boxes is not None:
            for idx, box in enumerate(result.boxes):
                detection = self.make_detection(header, idx, box)
                detections_msg.detections.append(detection)
                if self.publish_debug_image:
                    self.draw_detection(debug_image, detection)
        if result.boxes is None or len(result.boxes) == 0:
            self.log_debug("No detections returned by model")

        self.detections_pub.publish(detections_msg)

        if self.publish_debug_image:
            debug_msg = self.bridge.cv2_to_imgmsg(debug_image, encoding="bgr8")
            debug_msg.header = header
            self.debug_pub.publish(debug_msg)

    def sample_depth_m(self, u: float, v: float, depth_msg: Image):
        if depth_msg is None:
            return None
        try:
            depth = self.bridge.imgmsg_to_cv2(depth_msg, desired_encoding="passthrough")
        except Exception as exc:
            self.get_logger().warning(f"Failed to convert depth image: {exc}")
            return None

        if depth is None or depth.size == 0:
            return None
        depth = np.asarray(depth)
        height, width = depth.shape[:2]
        cx, cy = int(round(u)), int(round(v))
        if cx < 0 or cy < 0 or cx >= width or cy >= height:
            return None

        half = 2  # ROI half size
        x0, x1 = max(0, cx - half), min(width, cx + half + 1)
        y0, y1 = max(0, cy - half), min(height, cy + half + 1)
        roi = depth[y0:y1, x0:x1]
        
        if np.issubdtype(roi.dtype, np.integer):
            roi_m = roi.astype(np.float32) / 1000.0
        else:
            roi_m = roi.astype(np.float32)
            
        valid = np.isfinite(roi_m) & (roi_m > 0.1) & (roi_m < 5.0)
        if not np.any(valid):
            return None
        return float(np.median(roi_m[valid]))

    def make_detection(self, header, index, box):
        xyxy = box.xyxy[0].tolist()
        cls_idx = int(box.cls[0].item())
        score = float(box.conf[0].item())
        raw_class_name = self.class_name_map.get(cls_idx, str(cls_idx))
        label = self.class_aliases.get(raw_class_name, raw_class_name)

        detection = Detection2D()
        detection.header = header
        detection.id = f"{header.stamp.sec}-{header.stamp.nanosec}-{index}"

        hypothesis = ObjectHypothesisWithPose()
        hypothesis.hypothesis.class_id = label
        hypothesis.hypothesis.score = score

        x_min, y_min, x_max, y_max = xyxy
        u = (x_min + x_max) / 2.0
        v = (y_min + y_max) / 2.0

        # 3D Localization
        if self.use_depth and self.latest_depth_image and self.camera_matrix:
            depth_m = self.sample_depth_m(u, v, self.latest_depth_image)
            if depth_m is not None:
                fx, fy = self.camera_matrix[0], self.camera_matrix[4]
                cx, cy_k = self.camera_matrix[2], self.camera_matrix[5]
                
                # Correct projection: X = (u-cx)*Z/fx, Y = (v-cy)*Z/fy
                x_c = (u - cx) * depth_m / fx
                y_c = (v - cy_k) * depth_m / fy
                z_c = depth_m
                
                point_camera = Point(x=float(x_c), y=float(y_c), z=float(z_c))
                
                # Transform to output_frame
                try:
                    # Look up transform from output_frame to camera frame
                    # Usually header.frame_id is the camera optical frame
                    t = self.tf_buffer.lookup_transform(
                        self.output_frame,
                        header.frame_id,
                        rclpy.time.Time() # Use latest for simplicity or header.stamp
                    )
                    
                    # Manual transform to avoid dependency on tf2_geometry_msgs
                    # Rotate point
                    q = t.transform.rotation
                    px, py, pz = point_camera.x, point_camera.y, point_camera.z
                    
                    # Standard quaternion rotation: v' = q * v * q_inv
                    # Simplified implementation:
                    uvx = 2.0 * (q.y * pz - q.z * py)
                    uvy = 2.0 * (q.z * px - q.x * pz)
                    uvz = 2.0 * (q.x * py - q.y * px)
                    
                    res_x = px + q.w * uvx + (q.y * uvz - q.z * uvy)
                    res_y = py + q.w * uvy + (q.z * uvx - q.x * uvz)
                    res_z = pz + q.w * uvz + (q.x * uvy - q.y * uvx)
                    
                    # Add translation
                    hypothesis.pose.pose.position.x = res_x + t.transform.translation.x
                    hypothesis.pose.pose.position.y = res_y + t.transform.translation.y
                    hypothesis.pose.pose.position.z = res_z + t.transform.translation.z
                    hypothesis.pose.pose.orientation.w = 1.0 # Default orientation
                    
                    self.log_debug(f"3D Pos ({label}): {hypothesis.pose.pose.position.x:.3f}, {hypothesis.pose.pose.position.y:.3f}, {hypothesis.pose.pose.position.z:.3f} in {self.output_frame}")
                except Exception as exc:
                    self.get_logger().warning(f"TF Transform failed: {exc}")

        detection.results.append(hypothesis)

        bbox = BoundingBox2D()
        bbox.center.position.x = u
        bbox.center.position.y = v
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

    def log_debug(self, message):
        text = str(message)
        print(text, flush=True)
        self.get_logger().info(text)
        with self.debug_log_path.open("a", encoding="utf-8") as handle:
            handle.write(text + "\n")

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
