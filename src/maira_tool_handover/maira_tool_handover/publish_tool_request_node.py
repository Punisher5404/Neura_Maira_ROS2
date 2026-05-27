#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from std_msgs.msg import String


class PublishToolRequestNode(Node):
    def __init__(self):
        super().__init__("publish_tool_request")
        self.declare_parameter("tool", "screwdriver")
        self.publisher = self.create_publisher(String, "/tool_request", 10)
        self.timer = self.create_timer(0.5, self.publish_once)
        self.sent = False

    def publish_once(self):
        if self.sent:
            return
        msg = String()
        msg.data = self.get_parameter("tool").get_parameter_value().string_value
        self.publisher.publish(msg)
        self.get_logger().info(f"Published tool request: {msg.data}")
        self.sent = True


def main():
    rclpy.init()
    node = PublishToolRequestNode()
    try:
        rclpy.spin_once(node, timeout_sec=1.0)
        rclpy.spin_once(node, timeout_sec=0.5)
    finally:
        node.destroy_node()
        if rclpy.ok():
            try:
                rclpy.shutdown()
            except RuntimeError:
                pass


if __name__ == "__main__":
    main()
