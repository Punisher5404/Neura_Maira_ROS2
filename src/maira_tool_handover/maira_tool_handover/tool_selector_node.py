#!/usr/bin/env python3
import copy

import rclpy
from rclpy.node import Node
from std_msgs.msg import String
from vision_msgs.msg import Detection2D, Detection2DArray


class ToolSelectorNode(Node):
    def __init__(self):
        super().__init__("tool_selector")
        self.declare_parameter("selection_mode", "requested")
        self.declare_parameter("accept_request_aliases", ["any", "any_tool", "tool"])
        self.declare_parameter("allowed_labels", [""])

        self.requested_tool = ""
        self.latest_detections = None
        self.selection_mode = str(self.get_parameter("selection_mode").value).strip().lower()
        self.accept_request_aliases = {str(value).strip().lower() for value in self.get_parameter("accept_request_aliases").value}
        self.allowed_labels = {str(value).strip().lower() for value in self.get_parameter("allowed_labels").value if str(value).strip()}

        self.create_subscription(String, "/tool_request", self.request_callback, 10)
        self.create_subscription(Detection2DArray, "/tool_detections", self.detections_callback, 10)
        self.target_detection_pub = self.create_publisher(Detection2D, "/target_tool_detection", 10)
        self.target_label_pub = self.create_publisher(String, "/target_tool_label", 10)

    def request_callback(self, msg: String):
        self.requested_tool = msg.data.strip().lower()
        self.get_logger().info(f"Received tool request: {self.requested_tool}")
        self.publish_best_match()

    def detections_callback(self, msg: Detection2DArray):
        self.latest_detections = msg
        if self.requested_tool:
            self.publish_best_match()

    def publish_best_match(self):
        if not self.requested_tool or self.latest_detections is None:
            return

        best_detection = None
        best_score = -1.0
        best_label = ""
        any_request = self.requested_tool in self.accept_request_aliases
        for detection in self.latest_detections.detections:
            for result in detection.results:
                class_id = result.hypothesis.class_id.strip().lower()
                score = float(result.hypothesis.score)
                if self.allowed_labels and class_id not in self.allowed_labels:
                    continue
                if self.selection_mode == "highest_score" or any_request:
                    matched = True
                else:
                    matched = class_id == self.requested_tool
                if matched and score > best_score:
                    best_detection = copy.deepcopy(detection)
                    best_score = score
                    best_label = class_id

        if best_detection is None:
            self.get_logger().warning(f"No detection matched requested tool '{self.requested_tool}'")
            return

        label_msg = String()
        label_msg.data = best_label or self.requested_tool
        self.target_detection_pub.publish(best_detection)
        self.target_label_pub.publish(label_msg)
        self.get_logger().info(
            f"Selected detection label='{label_msg.data}' score={best_score:.3f} request='{self.requested_tool}' mode='{self.selection_mode}'"
        )


def main():
    rclpy.init()
    node = ToolSelectorNode()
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
