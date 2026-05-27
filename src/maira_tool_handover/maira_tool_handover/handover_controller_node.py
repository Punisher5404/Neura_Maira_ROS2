#!/usr/bin/env python3
from typing import List

import rclpy
from geometry_msgs.msg import PoseStamped
from rclpy.node import Node
from std_msgs.msg import Float64MultiArray, String
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
from vision_msgs.msg import Detection2D


def as_float_list(values) -> List[float]:
    return [float(value) for value in values]


class HandoverControllerNode(Node):
    def __init__(self):
        super().__init__("handover_controller")
        self.declare_parameter("dry_run", True)
        self.declare_parameter("publish_in_dry_run", False)
        self.declare_parameter("arm_topic", "/arm_controller/joint_trajectory")
        self.declare_parameter("gripper_topic", "/rg6_reference_controller/commands")
        self.declare_parameter(
            "joint_names",
            [
                "maira7M_joint1",
                "maira7M_joint2",
                "maira7M_joint3",
                "maira7M_joint4",
                "maira7M_joint5",
                "maira7M_joint6",
                "maira7M_joint7",
            ],
        )
        self.declare_parameter("home_joints", [0.0, -0.5, 0.8, 0.0, 1.2, 0.0, 0.0])
        self.declare_parameter("pregrasp_joints", [0.1, -0.4, 0.9, 0.1, 1.1, 0.1, 0.0])
        self.declare_parameter("grasp_joints", [0.15, -0.35, 1.0, 0.15, 1.0, 0.1, 0.0])
        self.declare_parameter("lift_joints", [0.1, -0.2, 0.7, 0.1, 0.8, 0.0, 0.0])
        self.declare_parameter("handover_joints", [-0.2, -0.3, 0.6, 0.0, 0.6, 0.3, 0.0])
        self.declare_parameter("gripper_open_cmd", [0.0])
        self.declare_parameter("gripper_close_cmd", [0.78])
        self.declare_parameter("step_duration_sec", 2.0)

        self.dry_run = bool(self.get_parameter("dry_run").value)
        self.publish_in_dry_run = bool(self.get_parameter("publish_in_dry_run").value)
        self.arm_topic = self.get_parameter("arm_topic").get_parameter_value().string_value
        self.gripper_topic = self.get_parameter("gripper_topic").get_parameter_value().string_value
        self.joint_names = list(self.get_parameter("joint_names").value)
        self.step_duration_sec = float(self.get_parameter("step_duration_sec").value)
        self.positions = {
            "HOME": as_float_list(self.get_parameter("home_joints").value),
            "PREGRASP": as_float_list(self.get_parameter("pregrasp_joints").value),
            "GRASP": as_float_list(self.get_parameter("grasp_joints").value),
            "LIFT": as_float_list(self.get_parameter("lift_joints").value),
            "HANDOVER": as_float_list(self.get_parameter("handover_joints").value),
        }
        self.gripper_open_cmd = as_float_list(self.get_parameter("gripper_open_cmd").value)
        self.gripper_close_cmd = as_float_list(self.get_parameter("gripper_close_cmd").value)

        self.arm_pub = self.create_publisher(JointTrajectory, self.arm_topic, 10)
        self.gripper_pub = self.create_publisher(Float64MultiArray, self.gripper_topic, 10)
        self.plan_pub = self.create_publisher(String, "~/planned_action", 10)
        self.create_subscription(String, "/target_tool_label", self.target_callback, 10)
        self.create_subscription(Detection2D, "/target_tool_detection", self.detection_callback, 10)
        self.create_subscription(PoseStamped, "/target_tool_point", self.target_point_callback, 10)

        self.active_tool = None
        self.pending_steps = []
        self.latest_detection = None
        self.latest_target_point = None
        self.timer = self.create_timer(self.step_duration_sec, self.process_next_step)

    def target_callback(self, msg: String):
        requested = msg.data.strip().lower()
        if not requested:
            return
        if self.pending_steps:
            self.get_logger().warning("Controller is busy; ignoring new request until sequence completes")
            return

        self.active_tool = requested
        self.pending_steps = [
            ("HOME", "arm", self.positions["HOME"]),
            ("PREGRASP", "arm", self.positions["PREGRASP"]),
            ("GRASP", "arm", self.positions["GRASP"]),
            ("GRASP_CLOSE", "gripper", self.gripper_close_cmd),
            ("LIFT", "arm", self.positions["LIFT"]),
            ("HANDOVER", "arm", self.positions["HANDOVER"]),
            ("HANDOVER_OPEN", "gripper", self.gripper_open_cmd),
            ("HOME", "arm", self.positions["HOME"]),
        ]
        self.get_logger().info(f"Starting dry-run handover sequence for '{requested}'")

    def detection_callback(self, msg: Detection2D):
        self.latest_detection = msg

    def target_point_callback(self, msg: PoseStamped):
        self.latest_target_point = msg

    def process_next_step(self):
        if not self.pending_steps:
            return

        state_name, action_type, command = self.pending_steps.pop(0)
        bbox_summary = ""
        if self.latest_detection is not None:
            bbox = self.latest_detection.bbox
            bbox_summary = (
                f" bbox=({bbox.center.position.x:.1f}, {bbox.center.position.y:.1f}, "
                f"{bbox.size_x:.1f}, {bbox.size_y:.1f})"
            )
        point_summary = ""
        if self.latest_target_point is not None:
            point = self.latest_target_point.pose.position
            point_summary = (
                f" target_point=({point.x:.3f}, {point.y:.3f}, {point.z:.3f})"
                f" frame={self.latest_target_point.header.frame_id}"
            )
        log_message = f"{state_name}: {action_type} command for {self.active_tool}{bbox_summary}{point_summary}"
        self.get_logger().info(log_message)

        plan_msg = String()
        plan_msg.data = log_message
        self.plan_pub.publish(plan_msg)

        should_publish = (not self.dry_run) or self.publish_in_dry_run
        if should_publish:
            if action_type == "arm":
                self.arm_pub.publish(self.make_trajectory(command))
            elif action_type == "gripper":
                self.gripper_pub.publish(self.make_gripper_msg(command))

        if not self.pending_steps:
            self.get_logger().info("Sequence complete")
            self.active_tool = None

    def make_trajectory(self, positions):
        trajectory = JointTrajectory()
        trajectory.joint_names = self.joint_names
        point = JointTrajectoryPoint()
        point.positions = positions
        point.time_from_start.sec = max(1, int(round(self.step_duration_sec)))
        trajectory.points.append(point)
        return trajectory

    @staticmethod
    def make_gripper_msg(command):
        msg = Float64MultiArray()
        msg.data = command
        return msg


def main():
    rclpy.init()
    node = HandoverControllerNode()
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
