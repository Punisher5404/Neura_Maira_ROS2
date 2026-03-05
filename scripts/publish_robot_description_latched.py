#!/usr/bin/env python3
from pathlib import Path

import rclpy
from rclpy.node import Node
from rclpy.qos import (
    QoSDurabilityPolicy,
    QoSHistoryPolicy,
    QoSProfile,
    QoSReliabilityPolicy,
)
from std_msgs.msg import String


URDF_PATH = Path('/home/zaryab_khan/maira_ws/generated/maira_rg6_collision_fix_attempt_1.urdf')


class RobotDescriptionLatchedPublisher(Node):
    def __init__(self) -> None:
        super().__init__('robot_description_latched_publisher')

        qos = QoSProfile(
            history=QoSHistoryPolicy.KEEP_LAST,
            depth=1,
            reliability=QoSReliabilityPolicy.RELIABLE,
            durability=QoSDurabilityPolicy.TRANSIENT_LOCAL,
        )
        self.publisher = self.create_publisher(String, '/robot_description', qos)

    def publish_once(self, text: str) -> None:
        msg = String()
        msg.data = text
        # Publish a few times to reduce startup race windows.
        for _ in range(5):
            self.publisher.publish(msg)
            rclpy.spin_once(self, timeout_sec=0.05)


def main() -> None:
    if not URDF_PATH.is_file():
        raise FileNotFoundError(f'URDF not found: {URDF_PATH}')

    urdf_text = URDF_PATH.read_text(encoding='utf-8')

    rclpy.init()
    node = RobotDescriptionLatchedPublisher()
    node.publish_once(urdf_text)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
