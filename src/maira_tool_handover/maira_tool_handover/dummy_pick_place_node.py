#!/usr/bin/env python3
import time
import math
import rclpy
from rclpy.node import Node
from std_msgs.msg import Float64MultiArray
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
from geometry_msgs.msg import PoseStamped
from tf2_msgs.msg import TFMessage

class DummyPickPlaceNode(Node):
    def __init__(self):
        super().__init__("dummy_pick_place")
        self.declare_parameter("arm_topic", "/arm_controller/joint_trajectory")
        self.declare_parameter("gripper_topic", "/rg6_reference_controller/commands")
        self.declare_parameter("step_duration", 2.0)
        self.declare_parameter("max_joint_velocity", 0.8) # rad/s
        self.declare_parameter("target_tool", "screwdriver")

        self.arm_pub = self.create_publisher(JointTrajectory, self.get_parameter("arm_topic").value, 10)
        self.gripper_pub = self.create_publisher(Float64MultiArray, self.get_parameter("gripper_topic").value, 10)

        # Subscribe to bridged Gazebo pose topic
        tool_name = self.get_parameter("target_tool").value
        self.pose_sub = self.create_subscription(
            TFMessage,
            f"/model/{tool_name}/pose_static",
            self.pose_callback,
            10
        )

        self.joint_names = [
            "maira7M_joint1", "maira7M_joint2", "maira7M_joint3",
            "maira7M_joint4", "maira7M_joint5", "maira7M_joint6", "maira7M_joint7"
        ]

        self.current_arm_positions = [0.0, 0.3, -0.5, 0.0, 1.2, 0.0, 0.0]
        self.gripper_open = [0.0]
        self.gripper_close = [0.78]

        self.tool_pose = None
        self.state_index = 0
        self.states = [
            "WAIT_FOR_TOPIC",
            "HOME",
            "OPEN_GRIPPER",
            "PREGRASP",
            "GRASP",
            "CLOSE_GRIPPER",
            "LIFT",
            "PLACE_PRE",
            "PLACE",
            "OPEN_GRIPPER_FINAL",
            "HOME_FINAL",
            "DONE"
        ]
        
        self.timer = self.create_timer(2.0, self.run_state_machine)
        self.get_logger().info(f"Dynamic Pick and Place Node Initialized. Querying topic: /model/{tool_name}/pose_static")

    def pose_callback(self, msg: TFMessage):
        tool_name = self.get_parameter("target_tool").value
        for transform in msg.transforms:
            if transform.child_frame_id == tool_name:
                self.tool_pose = type('obj', (object,), {
                    'x': transform.transform.translation.x,
                    'y': transform.transform.translation.y,
                    'z': transform.transform.translation.z
                })()
                return

    def calculate_ik(self, x, y, z):
        j1 = math.atan2(y, x)
        dist = math.sqrt(x**2 + y**2)
        # Safer joint angles for table-height targets (~0.75m)
        j2 = 0.3 + (dist - 0.6) * 0.5
        j3 = -0.5 - (z - 0.75) * 1.2
        j4 = 0.0
        j5 = 1.2 - (dist - 0.6) * 0.3
        j6 = 0.0
        j7 = 0.0
        # Clamp joints to safe ranges
        j2 = max(-0.5, min(1.5, j2))
        j3 = max(-1.5, min(0.5, j3))
        j5 = max(0.3, min(2.0, j5))
        return [float(j1), float(j2), float(j3), float(j4), float(j5), float(j6), float(j7)]

    def run_state_machine(self):
        if self.state_index >= len(self.states):
            self.get_logger().info("Pick and Place Operation Finished Successfully.")
            self.timer.cancel()
            return

        state = self.states[self.state_index]
        self.get_logger().info(f"State: {state}")

        if state == "WAIT_FOR_TOPIC":
            if self.tool_pose:
                self.get_logger().info(f"Found tool at: x={self.tool_pose.x:.3f}, y={self.tool_pose.y:.3f}, z={self.tool_pose.z:.3f}")
                self.state_index += 1
            else:
                self.get_logger().info("Waiting for Gazebo bridged pose topic...")
            return

        # State mapping
        target = None
        if state == "HOME":
            target = [0.0, 0.3, -0.5, 0.0, 1.2, 0.0, 0.0]
        elif state == "OPEN_GRIPPER":
            self.publish_gripper(self.gripper_open)
        elif state == "PREGRASP":
            target = self.calculate_ik(self.tool_pose.x, self.tool_pose.y, self.tool_pose.z + 0.1)
        elif state == "GRASP":
            target = self.calculate_ik(self.tool_pose.x, self.tool_pose.y, self.tool_pose.z)
        elif state == "CLOSE_GRIPPER":
            self.publish_gripper(self.gripper_close)
        elif state == "LIFT":
            target = self.calculate_ik(self.tool_pose.x, self.tool_pose.y, self.tool_pose.z + 0.2)
        elif state == "PLACE_PRE":
            target = self.calculate_ik(0.0, 0.6, 0.95)
        elif state == "PLACE":
            target = self.calculate_ik(0.0, 0.6, 0.85)
        elif state == "OPEN_GRIPPER_FINAL":
            self.publish_gripper(self.gripper_open)
        elif state == "HOME_FINAL":
            target = [0.0, 0.3, -0.5, 0.0, 1.2, 0.0, 0.0]

        if target:
            self.publish_arm_trajectory(target)
        
        self.state_index += 1

    def publish_arm_trajectory(self, target_pos):
        duration = float(self.get_parameter("step_duration").value)
        v_limit = float(self.get_parameter("max_joint_velocity").value)
        
        max_delta = max([abs(t - s) for t, s in zip(target_pos, self.current_arm_positions)])
        actual_duration = max(duration, (max_delta * math.pi) / (2.0 * v_limit)) if max_delta > 1e-6 else duration

        msg = JointTrajectory()
        msg.joint_names = self.joint_names
        num_points = int(actual_duration * 20.0)
        
        for i in range(1, num_points + 1):
            t = (i / num_points) * actual_duration
            alpha = 0.5 * (1.0 - math.cos(math.pi * t / actual_duration))
            point = JointTrajectoryPoint()
            point.positions = [float(self.current_arm_positions[j] + alpha * (target_pos[j] - self.current_arm_positions[j])) for j in range(len(self.joint_names))]
            point.time_from_start.sec, point.time_from_start.nanosec = int(t), int((t - int(t)) * 1e9)
            msg.points.append(point)

        self.arm_pub.publish(msg)
        self.current_arm_positions = list(target_pos)

    def publish_gripper(self, val):
        msg = Float64MultiArray()
        msg.data = [float(v) for v in val]
        self.gripper_pub.publish(msg)

def main():
    rclpy.init()
    node = DummyPickPlaceNode()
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
