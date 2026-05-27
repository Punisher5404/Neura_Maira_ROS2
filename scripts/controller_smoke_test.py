#!/usr/bin/env python3
import argparse
import json
import sys
from copy import deepcopy

import rclpy
from builtin_interfaces.msg import Duration
from control_msgs.action import FollowJointTrajectory
from control_msgs.msg import JointTrajectoryControllerState
from rclpy.action import ActionClient
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64MultiArray
from trajectory_msgs.msg import JointTrajectoryPoint


ARM_JOINTS = [
    "maira7M_joint1",
    "maira7M_joint2",
    "maira7M_joint3",
    "maira7M_joint4",
    "maira7M_joint5",
    "maira7M_joint6",
    "maira7M_joint7",
]


class ControllerSmokeNode(Node):
    def __init__(self):
        super().__init__("controller_smoke_test")
        self._joint_state = None
        self._controller_state = None

        self.create_subscription(JointState, "/joint_states", self._joint_state_cb, 10)
        self.create_subscription(
            JointTrajectoryControllerState,
            "/arm_controller/controller_state",
            self._controller_state_cb,
            10,
        )
        self._gripper_pub = self.create_publisher(
            Float64MultiArray, "/rg6_reference_controller/commands", 10
        )
        self._arm_client = ActionClient(
            self, FollowJointTrajectory, "/arm_controller/follow_joint_trajectory"
        )

    def _joint_state_cb(self, msg: JointState):
        self._joint_state = msg

    def _controller_state_cb(self, msg: JointTrajectoryControllerState):
        self._controller_state = msg

    def wait_for_joint_state(self, timeout_sec: float = 5.0) -> JointState:
        end_time = self.get_clock().now().nanoseconds + int(timeout_sec * 1.0e9)
        while self._joint_state is None and self.get_clock().now().nanoseconds < end_time:
            rclpy.spin_once(self, timeout_sec=0.1)
        if self._joint_state is None:
            raise TimeoutError("Timed out waiting for /joint_states")
        return deepcopy(self._joint_state)

    def wait_for_controller_state(
        self, timeout_sec: float = 5.0
    ) -> JointTrajectoryControllerState:
        end_time = self.get_clock().now().nanoseconds + int(timeout_sec * 1.0e9)
        while self._controller_state is None and self.get_clock().now().nanoseconds < end_time:
            rclpy.spin_once(self, timeout_sec=0.1)
        if self._controller_state is None:
            raise TimeoutError("Timed out waiting for /arm_controller/controller_state")
        return deepcopy(self._controller_state)

    def wait_for_action_server(self, timeout_sec: float = 5.0) -> None:
        if not self._arm_client.wait_for_server(timeout_sec=timeout_sec):
            raise TimeoutError("Timed out waiting for /arm_controller/follow_joint_trajectory")

    def current_positions(self) -> dict:
        msg = self.wait_for_joint_state()
        return {name: pos for name, pos in zip(msg.name, msg.position)}

    def send_joint_delta(self, joint_name: str, delta: float, duration_sec: float) -> dict:
        if joint_name not in ARM_JOINTS:
            raise ValueError(f"Unsupported arm joint: {joint_name}")

        self.wait_for_action_server()
        before = self.current_positions()

        goal = FollowJointTrajectory.Goal()
        goal.trajectory.joint_names = list(ARM_JOINTS)
        point = JointTrajectoryPoint()
        point.positions = [before.get(name, 0.0) for name in ARM_JOINTS]
        point.positions[ARM_JOINTS.index(joint_name)] += delta
        point.time_from_start = Duration(sec=int(duration_sec), nanosec=int((duration_sec % 1.0) * 1e9))
        goal.trajectory.points = [point]

        send_future = self._arm_client.send_goal_async(goal)
        rclpy.spin_until_future_complete(self, send_future)
        goal_handle = send_future.result()
        if goal_handle is None:
            raise RuntimeError("No goal handle returned by arm controller")

        accepted = bool(goal_handle.accepted)
        result_error_code = None
        result_error_string = ""
        if accepted:
            result_future = goal_handle.get_result_async()
            rclpy.spin_until_future_complete(self, result_future, timeout_sec=max(duration_sec + 5.0, 10.0))
            result_msg = result_future.result()
            if result_msg is not None:
                result_error_code = int(result_msg.result.error_code)
                result_error_string = result_msg.result.error_string
        else:
            result_error_string = "Goal rejected"

        end_time = self.get_clock().now().nanoseconds + int(2.0e9)
        after = before
        while self.get_clock().now().nanoseconds < end_time:
            rclpy.spin_once(self, timeout_sec=0.1)
            if self._joint_state is not None:
                after = {name: pos for name, pos in zip(self._joint_state.name, self._joint_state.position)}

        controller_state = None
        if self._controller_state is not None:
            controller_state = {
                "joints": list(self._controller_state.joint_names),
                "reference": list(self._controller_state.reference.positions),
                "feedback": list(self._controller_state.feedback.positions),
                "error": list(self._controller_state.error.positions),
            }

        target = before.get(joint_name, 0.0) + delta
        achieved = after.get(joint_name, before.get(joint_name, 0.0))
        return {
            "joint": joint_name,
            "delta_commanded": delta,
            "target_position": target,
            "before_position": before.get(joint_name),
            "after_position": achieved,
            "achieved_delta": achieved - before.get(joint_name, 0.0),
            "accepted": accepted,
            "result_error_code": result_error_code,
            "result_error_string": result_error_string,
            "controller_state": controller_state,
        }

    def send_arm_pose(self, positions: list[float], duration_sec: float) -> dict:
        if len(positions) != len(ARM_JOINTS):
            raise ValueError("Expected 7 arm joint positions")

        self.wait_for_action_server()
        before = self.current_positions()

        goal = FollowJointTrajectory.Goal()
        goal.trajectory.joint_names = list(ARM_JOINTS)
        point = JointTrajectoryPoint()
        point.positions = list(positions)
        point.time_from_start = Duration(sec=int(duration_sec), nanosec=int((duration_sec % 1.0) * 1e9))
        goal.trajectory.points = [point]

        send_future = self._arm_client.send_goal_async(goal)
        rclpy.spin_until_future_complete(self, send_future)
        goal_handle = send_future.result()
        if goal_handle is None:
            raise RuntimeError("No goal handle returned by arm controller")

        accepted = bool(goal_handle.accepted)
        result_error_code = None
        result_error_string = ""
        if accepted:
            result_future = goal_handle.get_result_async()
            rclpy.spin_until_future_complete(self, result_future, timeout_sec=max(duration_sec + 5.0, 10.0))
            result_msg = result_future.result()
            if result_msg is not None:
                result_error_code = int(result_msg.result.error_code)
                result_error_string = result_msg.result.error_string
        else:
            result_error_string = "Goal rejected"

        end_time = self.get_clock().now().nanoseconds + int(2.0e9)
        after = before
        while self.get_clock().now().nanoseconds < end_time:
            rclpy.spin_once(self, timeout_sec=0.1)
            if self._joint_state is not None:
                after = {name: pos for name, pos in zip(self._joint_state.name, self._joint_state.position)}

        errors = {}
        for idx, joint_name in enumerate(ARM_JOINTS):
            errors[joint_name] = after.get(joint_name, 0.0) - positions[idx]

        return {
            "accepted": accepted,
            "result_error_code": result_error_code,
            "result_error_string": result_error_string,
            "before": {name: before.get(name) for name in ARM_JOINTS},
            "target": {name: positions[idx] for idx, name in enumerate(ARM_JOINTS)},
            "after": {name: after.get(name) for name in ARM_JOINTS},
            "error": errors,
            "max_abs_error": max(abs(v) for v in errors.values()),
        }

    def command_gripper(self, position: float, settle_sec: float) -> dict:
        before = self.current_positions()
        msg = Float64MultiArray()
        msg.data = [float(position)]
        self._gripper_pub.publish(msg)

        end_time = self.get_clock().now().nanoseconds + int(settle_sec * 1.0e9)
        after = before
        while self.get_clock().now().nanoseconds < end_time:
            rclpy.spin_once(self, timeout_sec=0.1)
            if self._joint_state is not None:
                after = {name: pos for name, pos in zip(self._joint_state.name, self._joint_state.position)}

        return {
            "commanded_position": position,
            "before_rg6_joint": before.get("rg6_joint"),
            "after_rg6_joint": after.get("rg6_joint"),
            "achieved_delta": after.get("rg6_joint", 0.0) - before.get("rg6_joint", 0.0),
            "before_mirror_joint": before.get("rg6_mirror_joint"),
            "after_mirror_joint": after.get("rg6_mirror_joint"),
        }


def _print(data: dict):
    print(json.dumps(data, indent=2, sort_keys=True))


def main() -> int:
    parser = argparse.ArgumentParser(description="Low-level arm and gripper smoke tests")
    subparsers = parser.add_subparsers(dest="mode", required=True)

    joint_cmd = subparsers.add_parser("joint")
    joint_cmd.add_argument("--joint", required=True)
    joint_cmd.add_argument("--delta", type=float, required=True)
    joint_cmd.add_argument("--duration", type=float, default=2.0)

    pose_cmd = subparsers.add_parser("pose")
    pose_cmd.add_argument("--positions", nargs=len(ARM_JOINTS), type=float, required=True)
    pose_cmd.add_argument("--duration", type=float, default=3.0)

    grip_cmd = subparsers.add_parser("gripper")
    grip_cmd.add_argument("--position", type=float, required=True)
    grip_cmd.add_argument("--settle", type=float, default=2.0)

    args = parser.parse_args()

    rclpy.init()
    node = ControllerSmokeNode()
    try:
        rclpy.spin_once(node, timeout_sec=0.5)
        if args.mode == "joint":
            result = node.send_joint_delta(args.joint, args.delta, args.duration)
        elif args.mode == "pose":
            result = node.send_arm_pose(args.positions, args.duration)
        else:
            result = node.command_gripper(args.position, args.settle)
        _print(result)
        return 0
    except Exception as exc:
        _print({"error": str(exc), "mode": args.mode})
        return 1
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    sys.exit(main())
