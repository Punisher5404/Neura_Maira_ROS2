#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from vision_msgs.msg import BoundingBox2D, Detection2D, Detection2DArray, ObjectHypothesisWithPose


class PublishFakeDetectionNode(Node):
    def __init__(self):
        super().__init__("publish_fake_detection")
        self.declare_parameter("tool", "screwdriver")
        self.declare_parameter("score", 0.95)
        self.declare_parameter("rate_hz", 1.0)
        self.declare_parameter("bbox_center_x", 320.0)
        self.declare_parameter("bbox_center_y", 240.0)
        self.declare_parameter("bbox_size_x", 120.0)
        self.declare_parameter("bbox_size_y", 80.0)

        self.publisher = self.create_publisher(Detection2DArray, "/tool_detections", 10)
        self.timer = self.create_timer(max(0.1, 1.0 / float(self.get_parameter("rate_hz").value)), self.publish_once)

    def publish_once(self):
        label = self.get_parameter("tool").get_parameter_value().string_value
        score = float(self.get_parameter("score").value)

        detection = Detection2D()
        detection.header.stamp = self.get_clock().now().to_msg()
        detection.header.frame_id = "fake_detection_frame"
        detection.id = "fake-detection"

        hypothesis = ObjectHypothesisWithPose()
        hypothesis.hypothesis.class_id = label
        hypothesis.hypothesis.score = score
        detection.results.append(hypothesis)

        bbox = BoundingBox2D()
        bbox.center.position.x = float(self.get_parameter("bbox_center_x").value)
        bbox.center.position.y = float(self.get_parameter("bbox_center_y").value)
        bbox.center.theta = 0.0
        bbox.size_x = float(self.get_parameter("bbox_size_x").value)
        bbox.size_y = float(self.get_parameter("bbox_size_y").value)
        detection.bbox = bbox

        array_msg = Detection2DArray()
        array_msg.header = detection.header
        array_msg.detections.append(detection)
        self.publisher.publish(array_msg)


def main():
    rclpy.init()
    node = PublishFakeDetectionNode()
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
