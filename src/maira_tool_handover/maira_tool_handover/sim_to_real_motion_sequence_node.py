#!/usr/bin/env python3
import json
import math
import re
import subprocess
import threading
import time

import rclpy
from builtin_interfaces.msg import Duration
from control_msgs.action import FollowJointTrajectory
from geometry_msgs.msg import Pose
from rclpy.action import ActionClient
from rclpy.duration import Duration as RclpyDuration
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import Bool, Float64MultiArray
from tf2_ros import Buffer, TransformListener
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

from maira_tool_handover.moveit_pick_place_node import (
    GRASP_TIP_LINK,
    HOME_JOINT_TARGET,
    MOVEIT_AVAILABLE,
    POINT_REACH_READY_POSE,
    _load_moveit_config,
)
from maira_tool_handover.rl.gazebo_metric_adapter import GazeboMetricRecorder
from maira_tool_handover.rl.gazebo_visual_attachment import GazeboVisualAttachment

if MOVEIT_AVAILABLE:
    from moveit.core.robot_state import RobotState
    from moveit.planning import MoveItPy, PlanRequestParameters


TARGET_FRAME = "world"
VERTICAL_DOWN_QUAT_WXYZ = (0.0, 1.0, 0.0, 0.0)
JOINT_NAMES = [
    "maira7M_joint1",
    "maira7M_joint2",
    "maira7M_joint3",
    "maira7M_joint4",
    "maira7M_joint5",
    "maira7M_joint6",
    "maira7M_joint7",
]
RG6_JOINT_NAMES = [
    "rg6_joint",
    "rg6_mirror_joint",
    "rg6_finger_1_truss_arm_joint",
    "rg6_finger_1_safety_shield_joint",
    "rg6_finger_1_finger_tip_joint",
    "rg6_finger_2_truss_arm_joint",
    "rg6_finger_2_safety_shield_joint",
    "rg6_finger_2_finger_tip_joint",
]
RG6_COMMAND_TOPIC = "/rg6_reference_controller/commands"
RG6_OPEN_VALUE = 0.0
RG6_CLOSE_VALUE = 1.20
MAX_TOTAL_TRAVEL_RAD = 5.0
MAX_SINGLE_JOINT_DELTA_RAD = 1.5
JOINT_FEEDBACK_TIMEOUT_SEC = 8.0
FINAL_POSITION_ERROR_TARGET_M = 0.04
FINAL_ORIENTATION_ERROR_TARGET_RAD = 0.10
POST_EXECUTION_SETTLE_SEC = 0.5
PLANNING_TIME_SEC = 4.0
VELOCITY_SCALE = 0.25
ACCELERATION_SCALE = 0.25
SECONDARY_VELOCITY_SCALE = 0.18
SECONDARY_ACCELERATION_SCALE = 0.18
MANUAL_START_SETTLE_SEC = 0.2
TRAJECTORY_TIMEOUT_MARGIN_SEC = 20.0
SLOW_SIM_TIMEOUT_SCALE = 4.0
JOINT_LIMIT_EPSILON = 1.0e-4
PHYSICS_CLOSE_COMMAND_STEPS = (0.30, 0.60, 0.90, 1.20)
PHYSICS_CLOSE_STEP_SETTLE_SEC = 0.20

PICKUP_GRASP = (0.804, -0.001, 0.368)
PICKUP_PREGRASP = (PICKUP_GRASP[0], PICKUP_GRASP[1], PICKUP_GRASP[2] + 0.12)
PICKUP_LIFT = (PICKUP_GRASP[0], PICKUP_GRASP[1], PICKUP_GRASP[2] + 0.15)
PLACE_LOWER = (0.300, 0.780, 0.360)
PLACE_HOVER = (PLACE_LOWER[0], PLACE_LOWER[1], PLACE_LOWER[2] + 0.15)
HOME_READY = POINT_REACH_READY_POSE


class SimToRealMotionSequenceNode(Node):
    def __init__(self):
        super().__init__("sim_to_real_motion_sequence")
        self.declare_parameter("manual_start_gate", False)
        self.declare_parameter("velocity_scale", VELOCITY_SCALE)
        self.declare_parameter("acceleration_scale", ACCELERATION_SCALE)
        self.declare_parameter("planning_time", PLANNING_TIME_SEC)
        self.declare_parameter("max_total_travel_rad", MAX_TOTAL_TRAVEL_RAD)
        self.declare_parameter("max_single_joint_delta_rad", MAX_SINGLE_JOINT_DELTA_RAD)
        self.declare_parameter("pickup_x", PICKUP_GRASP[0])
        self.declare_parameter("pickup_y", PICKUP_GRASP[1])
        self.declare_parameter("pickup_z", PICKUP_GRASP[2])
        self.declare_parameter("pickup_yaw", 0.0)
        self.declare_parameter("use_pickup_quaternion", False)
        self.declare_parameter("pickup_qx", 1.0)
        self.declare_parameter("pickup_qy", 0.0)
        self.declare_parameter("pickup_qz", 0.0)
        self.declare_parameter("pickup_qw", 0.0)
        self.declare_parameter("place_x", PLACE_LOWER[0])
        self.declare_parameter("place_y", PLACE_LOWER[1])
        self.declare_parameter("place_z", PLACE_LOWER[2])
        self.declare_parameter("place_yaw", 0.0)
        self.declare_parameter("use_place_quaternion", False)
        self.declare_parameter("place_qx", 1.0)
        self.declare_parameter("place_qy", 0.0)
        self.declare_parameter("place_qz", 0.0)
        self.declare_parameter("place_qw", 0.0)
        self.declare_parameter("enable_gripper", False)
        self.declare_parameter("gripper_open_fraction", 0.0)
        self.declare_parameter("gripper_close_fraction", 1.0)
        self.declare_parameter("gripper_close_phase", "PICK_GRASP_DESCEND")
        self.declare_parameter("gripper_open_at_place", True)
        self.declare_parameter("gripper_settle_sec", 1.0)
        self.declare_parameter("debug_tool_name", "")
        self.declare_parameter("verify_tool_motion", False)
        self.declare_parameter("pick_lift_threshold_m", 0.05)
        self.declare_parameter("retention_distance_threshold_m", 0.08)
        self.declare_parameter("place_tolerance_m", 0.08)
        self.declare_parameter("release_distance_threshold_m", 0.12)
        self.declare_parameter("visual_attachment_mode", False)
        self.declare_parameter("visual_attachment_world_name", "empty")

        self.manual_start_gate = bool(self.get_parameter("manual_start_gate").value)
        self.velocity_scale = float(self.get_parameter("velocity_scale").value)
        self.acceleration_scale = float(self.get_parameter("acceleration_scale").value)
        self.planning_time = float(self.get_parameter("planning_time").value)
        self.max_total_travel = float(self.get_parameter("max_total_travel_rad").value)
        self.max_single_joint_delta = float(
            self.get_parameter("max_single_joint_delta_rad").value
        )
        self.pickup_grasp = (
            float(self.get_parameter("pickup_x").value),
            float(self.get_parameter("pickup_y").value),
            float(self.get_parameter("pickup_z").value),
        )
        self.pickup_yaw = float(self.get_parameter("pickup_yaw").value)
        self.use_pickup_quaternion = bool(self.get_parameter("use_pickup_quaternion").value)
        self.pickup_orientation_xyzw = (
            float(self.get_parameter("pickup_qx").value),
            float(self.get_parameter("pickup_qy").value),
            float(self.get_parameter("pickup_qz").value),
            float(self.get_parameter("pickup_qw").value),
        )
        self.pickup_pregrasp = (
            self.pickup_grasp[0],
            self.pickup_grasp[1],
            self.pickup_grasp[2] + 0.12,
        )
        self.pickup_lift = (
            self.pickup_grasp[0],
            self.pickup_grasp[1],
            self.pickup_grasp[2] + 0.15,
        )
        self.place_lower = (
            float(self.get_parameter("place_x").value),
            float(self.get_parameter("place_y").value),
            float(self.get_parameter("place_z").value),
        )
        self.place_yaw = float(self.get_parameter("place_yaw").value)
        self.use_place_quaternion = bool(self.get_parameter("use_place_quaternion").value)
        self.place_orientation_xyzw = (
            float(self.get_parameter("place_qx").value),
            float(self.get_parameter("place_qy").value),
            float(self.get_parameter("place_qz").value),
            float(self.get_parameter("place_qw").value),
        )
        self.place_hover = (
            self.place_lower[0],
            self.place_lower[1],
            self.place_lower[2] + 0.15,
        )
        self.enable_gripper = bool(self.get_parameter("enable_gripper").value)
        self.gripper_open_fraction = float(self.get_parameter("gripper_open_fraction").value)
        self.gripper_close_fraction = float(self.get_parameter("gripper_close_fraction").value)
        self.gripper_close_phase = str(self.get_parameter("gripper_close_phase").value)
        self.gripper_open_at_place = bool(self.get_parameter("gripper_open_at_place").value)
        self.gripper_settle_sec = float(self.get_parameter("gripper_settle_sec").value)
        self.debug_tool_name = str(self.get_parameter("debug_tool_name").value)
        self.verify_tool_motion = bool(self.get_parameter("verify_tool_motion").value)
        self.pick_lift_threshold_m = float(self.get_parameter("pick_lift_threshold_m").value)
        self.retention_distance_threshold_m = float(self.get_parameter("retention_distance_threshold_m").value)
        self.place_tolerance_m = float(self.get_parameter("place_tolerance_m").value)
        self.release_distance_threshold_m = float(self.get_parameter("release_distance_threshold_m").value)
        self.visual_attachment_mode = bool(self.get_parameter("visual_attachment_mode").value)
        self.visual_attachment_world_name = str(self.get_parameter("visual_attachment_world_name").value)

        self._stop_event = threading.Event()
        self.current_joint_positions = {}
        self.joint_state_received = False
        self.manual_start_requested = not self.manual_start_gate
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self, spin_thread=False)
        self.phase_results = []
        self.tool_pose_history = []
        self.metric_recorder = GazeboMetricRecorder(
            joint_names=list(JOINT_NAMES),
            tcp_link=GRASP_TIP_LINK,
            target_frame=TARGET_FRAME,
        )
        self.visual_attachment = None
        if self.visual_attachment_mode:
            self.visual_attachment = GazeboVisualAttachment(
                node=self,
                tf_buffer=self.tf_buffer,
                world_name=self.visual_attachment_world_name,
                target_frame=TARGET_FRAME,
                grasp_link=GRASP_TIP_LINK,
            )

        self.create_subscription(JointState, "/joint_states", self._joint_state_cb, 50)
        self.create_subscription(
            Bool,
            "/maira_tool_handover/start_demo",
            self._start_demo_cb,
            10,
        )
        self.gripper_pub = self.create_publisher(Float64MultiArray, RG6_COMMAND_TOPIC, 10)
        self.arm_action = ActionClient(
            self,
            FollowJointTrajectory,
            "/arm_controller/follow_joint_trajectory",
        )

        if not MOVEIT_AVAILABLE:
            raise RuntimeError("moveit Python package not available")
        config = _load_moveit_config()
        self.moveit = MoveItPy(
            node_name="sim_to_real_motion_moveit_py_internal",
            config_dict=config,
        )
        self.arm = self.moveit.get_planning_component("arm")
        self.plan_params = PlanRequestParameters(self.moveit, "arm")
        self.plan_params.planning_pipeline = "ompl"
        self.plan_params.planner_id = "RRTConnectkConfigDefault"
        self.plan_params.planning_attempts = 3
        self.get_logger().info(
            "Sim-to-real sequence node initialized: OMPL enabled, "
            "planner_id=RRTConnectkConfigDefault, vertical TCP motion only, no object logic."
        )

    def _now_sec(self):
        return float(time.monotonic())

    def _metric_event(self, event_type, **fields):
        payload = self.metric_recorder.to_event_payload(
            event_type,
            self._now_sec(),
            **fields,
        )
        self.get_logger().info(
            "SIM_TO_REAL_METRIC_EVENT " + json.dumps(payload, sort_keys=True)
        )

    def destroy_node(self):
        self._stop_event.set()
        if self.visual_attachment is not None:
            self.visual_attachment.stop_following()
        return super().destroy_node()

    def _joint_state_cb(self, msg):
        for name, position in zip(msg.name, msg.position):
            if (name in JOINT_NAMES or name in RG6_JOINT_NAMES) and math.isfinite(float(position)):
                self.current_joint_positions[name] = float(position)
        if all(name in self.current_joint_positions for name in JOINT_NAMES):
            self.joint_state_received = True
            self.metric_recorder.record_sample(
                self._now_sec(),
                self.current_arm_positions(),
                tcp_pose=None,
            )

    def _start_demo_cb(self, msg):
        if msg.data:
            self.manual_start_requested = True
            self.metric_recorder.mark_first_command_received(self._now_sec())
            self._metric_event("first_command_received")
            self.get_logger().info(
                "Manual start trigger received; sim-to-real motion sequence may begin."
            )

    def wait_for_feedback_ready(self, timeout_sec=JOINT_FEEDBACK_TIMEOUT_SEC):
        deadline = time.monotonic() + timeout_sec
        while not self._stop_event.is_set() and time.monotonic() < deadline:
            if self.joint_state_received:
                return True
            rclpy.spin_once(self, timeout_sec=0.05)
        missing = [name for name in JOINT_NAMES if name not in self.current_joint_positions]
        self.get_logger().error(
            f"Timed out waiting for complete /joint_states feedback; missing={missing}"
        )
        return False

    def wait_for_manual_start(self):
        if self.manual_start_requested:
            return True
        self.get_logger().info(
            "Sim-to-real visual verification is ready. Publish std_msgs/Bool true on "
            "/maira_tool_handover/start_demo to begin motion."
        )
        while not self._stop_event.is_set() and not self.manual_start_requested:
            rclpy.spin_once(self, timeout_sec=0.05)
        if self.manual_start_requested:
            time.sleep(MANUAL_START_SETTLE_SEC)
            return True
        return False

    def vertical_down_quaternion_xyzw(self, yaw):
        half_yaw = 0.5 * float(yaw)
        return (
            math.cos(half_yaw),
            math.sin(half_yaw),
            0.0,
            0.0,
        )

    def make_task_pose(self, xyz, yaw=0.0, orientation_xyzw=None):
        pose = Pose()
        pose.position.x = float(xyz[0])
        pose.position.y = float(xyz[1])
        pose.position.z = float(xyz[2])
        if orientation_xyzw is None:
            qx, qy, qz, qw = self.vertical_down_quaternion_xyzw(yaw)
        else:
            qx, qy, qz, qw = orientation_xyzw
        pose.orientation.w = float(qw)
        pose.orientation.x = float(qx)
        pose.orientation.y = float(qy)
        pose.orientation.z = float(qz)
        return pose

    def query_world_pose_text(self):
        completed = subprocess.run(
            ["bash", "-lc", "gz topic -e -n 1 -t /world/empty/pose/info"],
            capture_output=True,
            text=True,
            timeout=12.0,
            check=False,
        )
        if completed.returncode != 0 or not completed.stdout.strip():
            return None
        return completed.stdout

    def query_entity_pose(self, entity_name):
        text = self.query_world_pose_text()
        if not text:
            return None
        pose_pattern = re.compile(r"pose\s*\{(.*?)\n\}", re.S)
        for block in pose_pattern.findall(text):
            name_match = re.search(r'name:\s*"([^"]+)"', block)
            if not name_match or name_match.group(1).strip() != entity_name:
                continue
            def extract(section, axis, default=0.0):
                section_match = re.search(rf"{section}\s*\{{(.*?)\}}", block, re.S)
                if not section_match:
                    return default
                value_match = re.search(rf"{axis}:\s*([-+0-9.eE]+)", section_match.group(1))
                return float(value_match.group(1)) if value_match else default
            return {
                "name": entity_name,
                "position": {
                    "x": extract("position", "x"),
                    "y": extract("position", "y"),
                    "z": extract("position", "z"),
                },
                "orientation": {
                    "x": extract("orientation", "x"),
                    "y": extract("orientation", "y"),
                    "z": extract("orientation", "z"),
                    "w": extract("orientation", "w", 1.0),
                },
            }
        return None

    def capture_tool_pose(self, event_name):
        if not self.debug_tool_name:
            return None
        pose = self.query_entity_pose(self.debug_tool_name)
        gripper_pose = self.wait_for_pose_measurement(TARGET_FRAME, GRASP_TIP_LINK, timeout_sec=1.0)
        payload = {
            "event": event_name,
            "tool_name": self.debug_tool_name,
            "tool_pose": pose,
            "gripper_pose": self.pose_to_dict_simple(gripper_pose),
            "timestamp": self._now_sec(),
        }
        self.tool_pose_history.append(payload)
        self.get_logger().info("SIM_TO_REAL_TOOL_EVENT " + json.dumps(payload, sort_keys=True))
        return payload

    def tool_gripper_distance(self, tool_pose, gripper_pose):
        if tool_pose is None or gripper_pose is None:
            return None
        dx = float(tool_pose["position"]["x"]) - float(gripper_pose.position.x)
        dy = float(tool_pose["position"]["y"]) - float(gripper_pose.position.y)
        dz = float(tool_pose["position"]["z"]) - float(gripper_pose.position.z)
        return math.sqrt(dx * dx + dy * dy + dz * dz)

    def pose_to_dict_simple(self, pose):
        if pose is None:
            return None
        return {
            "position": {
                "x": float(pose.position.x),
                "y": float(pose.position.y),
                "z": float(pose.position.z),
            },
            "orientation": {
                "x": float(pose.orientation.x),
                "y": float(pose.orientation.y),
                "z": float(pose.orientation.z),
                "w": float(pose.orientation.w),
            },
        }

    def tool_gripper_distance_dict(self, tool_pose_dict, gripper_pose_dict):
        if tool_pose_dict is None or gripper_pose_dict is None:
            return None
        dx = float(tool_pose_dict["position"]["x"]) - float(gripper_pose_dict["position"]["x"])
        dy = float(tool_pose_dict["position"]["y"]) - float(gripper_pose_dict["position"]["y"])
        dz = float(tool_pose_dict["position"]["z"]) - float(gripper_pose_dict["position"]["z"])
        return math.sqrt(dx * dx + dy * dy + dz * dz)

    def verify_pick_and_place(self, tool_state_before_lift, tool_state_after_lift, tool_state_after_release):
        tool_pose_before_lift = (tool_state_before_lift or {}).get("tool_pose")
        tool_pose_after_lift = (tool_state_after_lift or {}).get("tool_pose")
        tool_pose_after_release = (tool_state_after_release or {}).get("tool_pose")
        gripper_pose_after_lift = (tool_state_after_lift or {}).get("gripper_pose")
        gripper_pose_after_release = (tool_state_after_release or {}).get("gripper_pose")
        lifted = False
        retained = False
        placed = False
        released = False
        failure_reason = None
        lift_delta_z = None
        lift_gripper_distance = None
        release_gripper_distance = None
        place_distance = None
        if tool_pose_before_lift and tool_pose_after_lift:
            lift_delta_z = (
                float(tool_pose_after_lift["position"]["z"]) -
                float(tool_pose_before_lift["position"]["z"])
            )
            lifted = lift_delta_z >= self.pick_lift_threshold_m
        if tool_pose_after_lift and gripper_pose_after_lift:
            lift_gripper_distance = self.tool_gripper_distance_dict(tool_pose_after_lift, gripper_pose_after_lift)
            retained = (
                lift_gripper_distance is not None
                and lift_gripper_distance <= self.retention_distance_threshold_m
            )
        if tool_pose_after_release:
            dx = float(tool_pose_after_release["position"]["x"]) - float(self.place_lower[0])
            dy = float(tool_pose_after_release["position"]["y"]) - float(self.place_lower[1])
            dz = float(tool_pose_after_release["position"]["z"]) - float(self.place_lower[2])
            place_distance = math.sqrt(dx * dx + dy * dy + dz * dz)
            placed = place_distance <= self.place_tolerance_m
        if tool_pose_after_release and gripper_pose_after_release:
            release_gripper_distance = self.tool_gripper_distance_dict(tool_pose_after_release, gripper_pose_after_release)
            released = (
                release_gripper_distance is not None
                and release_gripper_distance >= self.release_distance_threshold_m
            )
        pick_success = lifted and retained
        place_success = placed and released
        task_success = pick_success and place_success
        if not pick_success:
            failure_reason = "tool_not_lifted" if not lifted else "tool_dropped_during_lift"
        elif not place_success:
            failure_reason = "place_failed" if not placed else "release_failed"
        return {
            "tool_pose_before_lift": tool_pose_before_lift,
            "tool_pose_after_lift": tool_pose_after_lift,
            "tool_pose_after_release": tool_pose_after_release,
            "gripper_pose_after_lift": gripper_pose_after_lift,
            "gripper_pose_after_release": gripper_pose_after_release,
            "lift_delta_z_m": lift_delta_z,
            "lift_gripper_distance_m": lift_gripper_distance,
            "release_gripper_distance_m": release_gripper_distance,
            "place_distance_m": place_distance,
            "tool_lifted": lifted,
            "tool_retained": retained,
            "tool_released_at_target": placed,
            "tool_released_from_gripper": released,
            "pick_success": pick_success,
            "place_success": place_success,
            "task_success": task_success,
            "failure_reason": failure_reason,
        }

    def current_arm_positions(self):
        return [self.current_joint_positions.get(name, 0.0) for name in JOINT_NAMES]

    def sanitize_arm_joint_positions(self, joints):
        sanitized = []
        for value in joints:
            sanitized.append(
                max(-math.pi + JOINT_LIMIT_EPSILON, min(math.pi - JOINT_LIMIT_EPSILON, float(value)))
            )
        return sanitized

    def current_gripper_positions(self):
        return {name: self.current_joint_positions.get(name) for name in RG6_JOINT_NAMES}

    def _gripper_command_value(self, close_fraction):
        close_fraction = max(0.0, min(1.0, float(close_fraction)))
        return RG6_OPEN_VALUE + ((RG6_CLOSE_VALUE - RG6_OPEN_VALUE) * close_fraction)

    def send_gripper_command(self, close_fraction, event_name, phase_name):
        command_value = self._gripper_command_value(close_fraction)
        before_state = self.current_gripper_positions()
        if command_value > RG6_OPEN_VALUE + 1.0e-6:
            staged_commands = [step for step in PHYSICS_CLOSE_COMMAND_STEPS if step < command_value]
            staged_commands.append(command_value)
        else:
            staged_commands = [command_value]
        for index, staged_command in enumerate(staged_commands):
            msg = Float64MultiArray()
            msg.data = [float(staged_command)] * len(RG6_JOINT_NAMES)
            self.gripper_pub.publish(msg)
            settle_sec = self.gripper_settle_sec if index == len(staged_commands) - 1 else PHYSICS_CLOSE_STEP_SETTLE_SEC
            settle_deadline = time.monotonic() + max(settle_sec, 0.1)
            while time.monotonic() < settle_deadline and not self._stop_event.is_set():
                rclpy.spin_once(self, timeout_sec=0.05)
        after_state = self.current_gripper_positions()
        deltas = []
        for joint_name in RG6_JOINT_NAMES:
            before = before_state.get(joint_name)
            after = after_state.get(joint_name)
            if before is None or after is None:
                continue
            deltas.append(abs(float(after) - float(before)))
        moved_detected = max(deltas) >= 0.01 if deltas else None
        payload = {
            "event": event_name,
            "phase_name": phase_name,
            "command_topic": RG6_COMMAND_TOPIC,
            "message_type": "std_msgs/msg/Float64MultiArray",
            "joint_names": list(RG6_JOINT_NAMES),
            "close_fraction": float(close_fraction),
            "command_value": float(command_value),
            "before_state": before_state,
            "after_state": after_state,
            "moved_detected": moved_detected,
            "success": True,
        }
        self.get_logger().info("SIM_TO_REAL_GRIPPER_EVENT " + json.dumps(payload, sort_keys=True))
        return payload

    def joints_to_text(self, joints):
        return "[" + ", ".join(f"{float(value):.3f}" for value in joints) + "]"

    def pose_to_text(self, pose):
        if pose is None:
            return "unavailable"
        return (
            f"({pose.position.x:.3f}, {pose.position.y:.3f}, {pose.position.z:.3f}; "
            f"{pose.orientation.w:.4f}, {pose.orientation.x:.4f}, "
            f"{pose.orientation.y:.4f}, {pose.orientation.z:.4f})"
        )

    def quaternion_angular_error(self, current, target):
        current_q = [
            float(current.orientation.x),
            float(current.orientation.y),
            float(current.orientation.z),
            float(current.orientation.w),
        ]
        target_q = [
            float(target.orientation.x),
            float(target.orientation.y),
            float(target.orientation.z),
            float(target.orientation.w),
        ]
        current_norm = math.sqrt(sum(value * value for value in current_q))
        target_norm = math.sqrt(sum(value * value for value in target_q))
        if current_norm <= 1.0e-9 or target_norm <= 1.0e-9:
            return float("inf")
        current_q = [value / current_norm for value in current_q]
        target_q = [value / target_norm for value in target_q]
        dot = abs(sum(a * b for a, b in zip(current_q, target_q)))
        dot = max(-1.0, min(1.0, dot))
        return 2.0 * math.acos(dot)

    def pose_error(self, current_pose, target_pose):
        dx = float(target_pose.position.x) - float(current_pose.position.x)
        dy = float(target_pose.position.y) - float(current_pose.position.y)
        dz = float(target_pose.position.z) - float(current_pose.position.z)
        position_error = math.sqrt(dx * dx + dy * dy + dz * dz)
        orientation_error = self.quaternion_angular_error(current_pose, target_pose)
        return position_error, orientation_error

    def joint_travel_metrics(self, joints, reference):
        deltas = [float(goal) - float(start) for goal, start in zip(joints, reference)]
        total_joint_travel = sum(abs(value) for value in deltas)
        max_joint_delta = max(abs(value) for value in deltas)
        return deltas, total_joint_travel, max_joint_delta

    def _rotation_matrix_to_quaternion(self, matrix):
        trace = float(matrix[0, 0] + matrix[1, 1] + matrix[2, 2])
        if trace > 0.0:
            scale = math.sqrt(trace + 1.0) * 2.0
            qw = 0.25 * scale
            qx = (matrix[2, 1] - matrix[1, 2]) / scale
            qy = (matrix[0, 2] - matrix[2, 0]) / scale
            qz = (matrix[1, 0] - matrix[0, 1]) / scale
        elif matrix[0, 0] > matrix[1, 1] and matrix[0, 0] > matrix[2, 2]:
            scale = math.sqrt(1.0 + matrix[0, 0] - matrix[1, 1] - matrix[2, 2]) * 2.0
            qw = (matrix[2, 1] - matrix[1, 2]) / scale
            qx = 0.25 * scale
            qy = (matrix[0, 1] + matrix[1, 0]) / scale
            qz = (matrix[0, 2] + matrix[2, 0]) / scale
        elif matrix[1, 1] > matrix[2, 2]:
            scale = math.sqrt(1.0 + matrix[1, 1] - matrix[0, 0] - matrix[2, 2]) * 2.0
            qw = (matrix[0, 2] - matrix[2, 0]) / scale
            qx = (matrix[0, 1] + matrix[1, 0]) / scale
            qy = 0.25 * scale
            qz = (matrix[1, 2] + matrix[2, 1]) / scale
        else:
            scale = math.sqrt(1.0 + matrix[2, 2] - matrix[0, 0] - matrix[1, 1]) * 2.0
            qw = (matrix[1, 0] - matrix[0, 1]) / scale
            qx = (matrix[0, 2] + matrix[2, 0]) / scale
            qy = (matrix[1, 2] + matrix[2, 1]) / scale
            qz = 0.25 * scale
        return (qx, qy, qz, qw)

    def robot_state_for_joints(self, joints):
        robot_model = self.moveit.get_robot_model()
        state = RobotState(robot_model)
        state.set_joint_group_positions("arm", list(joints))
        state.update()
        return state

    def link_pose_from_state(self, state, link_name):
        tf = state.get_global_link_transform(link_name)
        pose = Pose()
        pose.position.x = float(tf[0, 3])
        pose.position.y = float(tf[1, 3])
        pose.position.z = float(tf[2, 3])
        qx, qy, qz, qw = self._rotation_matrix_to_quaternion(tf)
        pose.orientation.x = qx
        pose.orientation.y = qy
        pose.orientation.z = qz
        pose.orientation.w = qw
        return pose

    def get_link_pose_for_joints(self, joints, link_name):
        return self.link_pose_from_state(self.robot_state_for_joints(joints), link_name)

    def get_current_link_pose(self, link_name):
        return self.get_link_pose_for_joints(self.current_arm_positions(), link_name)

    def get_tf_pose(self, target_frame, source_frame):
        try:
            transform = self.tf_buffer.lookup_transform(
                target_frame,
                source_frame,
                rclpy.time.Time(),
                timeout=RclpyDuration(seconds=0.25),
            )
        except Exception:
            return None
        pose = Pose()
        pose.position.x = float(transform.transform.translation.x)
        pose.position.y = float(transform.transform.translation.y)
        pose.position.z = float(transform.transform.translation.z)
        pose.orientation.x = float(transform.transform.rotation.x)
        pose.orientation.y = float(transform.transform.rotation.y)
        pose.orientation.z = float(transform.transform.rotation.z)
        pose.orientation.w = float(transform.transform.rotation.w)
        return pose

    def wait_for_pose_measurement(self, target_frame, source_frame, timeout_sec=3.0):
        deadline = time.monotonic() + timeout_sec
        latest_pose = None
        while not self._stop_event.is_set() and time.monotonic() < deadline:
            latest_pose = self.get_tf_pose(target_frame, source_frame)
            if latest_pose is not None:
                return latest_pose
            time.sleep(0.05)
        return latest_pose

    def max_joint_error_to_target(self, joint_positions):
        errors = []
        for idx, name in enumerate(JOINT_NAMES):
            errors.append(abs(float(joint_positions[idx]) - float(self.current_joint_positions[name])))
        return max(errors) if errors else float("inf")

    def wait_until_joint_target_reached(self, joint_positions, target_pose, description, timeout_sec):
        deadline = time.monotonic() + timeout_sec
        while not self._stop_event.is_set() and time.monotonic() < deadline:
            max_joint_error = (
                self.max_joint_error_to_target(joint_positions)
                if self.joint_state_received
                else float("inf")
            )
            current_pose = self.get_tf_pose(TARGET_FRAME, GRASP_TIP_LINK)
            if current_pose is None and self.joint_state_received:
                current_pose = self.get_current_link_pose(GRASP_TIP_LINK)
            if current_pose is None:
                time.sleep(0.05)
                continue
            position_error, orientation_error = self.pose_error(current_pose, target_pose)
            if (
                position_error <= FINAL_POSITION_ERROR_TARGET_M
                and orientation_error <= FINAL_ORIENTATION_ERROR_TARGET_RAD
            ):
                self.get_logger().info(
                    f"Reached {description}: max_joint_error={max_joint_error:.4f} rad, "
                    f"{GRASP_TIP_LINK}_position_error={position_error:.4f} m, "
                    f"{GRASP_TIP_LINK}_orientation_error={orientation_error:.4f} rad"
                )
                return True
            rclpy.spin_once(self, timeout_sec=0.1)
        return False

    def trajectory_duration_sec(self, trajectory):
        if not trajectory.points:
            return 0.0
        point = trajectory.points[-1].time_from_start
        return float(point.sec) + (float(point.nanosec) * 1.0e-9)

    def execute_follow_joint_trajectory(self, trajectory, target_positions, target_pose, description):
        if not self.arm_action.wait_for_server(timeout_sec=2.0):
            self.get_logger().error("Arm action server is not available")
            return False
        goal = FollowJointTrajectory.Goal()
        goal.trajectory = trajectory
        duration_sec = self.trajectory_duration_sec(trajectory)
        self.get_logger().info(
            f"Executing {description}: duration={duration_sec:.2f}s "
            f"target_joints={self.joints_to_text(target_positions)}"
        )
        self.metric_recorder.mark_first_trajectory_sent(self._now_sec())
        self._metric_event(
            "first_trajectory_sent",
            phase_name=description,
            trajectory_duration=duration_sec,
            selected_joints=[float(value) for value in target_positions],
            target_pose=self.metric_recorder.current_target_pose,
        )
        send_future = self.arm_action.send_goal_async(goal)
        rclpy.spin_until_future_complete(self, send_future, timeout_sec=5.0)
        if not send_future.done():
            self.get_logger().error(f"Timed out waiting for goal acceptance for {description}")
            return False
        goal_handle = send_future.result()
        if goal_handle is None or not goal_handle.accepted:
            self.get_logger().error(f"Arm action rejected goal: {description}")
            return False
        result_future = goal_handle.get_result_async()
        timeout_sec = max((duration_sec * SLOW_SIM_TIMEOUT_SCALE) + TRAJECTORY_TIMEOUT_MARGIN_SEC, 30.0)
        rclpy.spin_until_future_complete(self, result_future, timeout_sec=timeout_sec)
        if not result_future.done():
            self.get_logger().error(f"Timed out waiting for action result for {description}")
            return False
        result = result_future.result()
        if result is not None and int(result.result.error_code) != 0:
            self.get_logger().error(
                f"Action reported failure for {description}: "
                f"error_code={int(result.result.error_code)} "
                f"error_string='{result.result.error_string}'"
            )
            return False
        time.sleep(POST_EXECUTION_SETTLE_SEC)
        reached = self.wait_until_joint_target_reached(
            target_positions,
            target_pose,
            description,
            timeout_sec=5.0,
        )
        if not reached:
            self.get_logger().error(f"Target not reached for {description}")
            return False
        return True

    def move_home_if_needed(self):
        max_error = self.max_joint_error_to_target(HOME_JOINT_TARGET)
        if math.isfinite(max_error) and max_error <= 0.05:
            self.get_logger().info(
                f"Skipping explicit zero-home move: already within {max_error:.4f} rad of home"
            )
            return True
        safe_home = self.sanitize_arm_joint_positions(HOME_JOINT_TARGET)
        home_pose = self.get_link_pose_for_joints(safe_home, GRASP_TIP_LINK)
        point = JointTrajectoryPoint()
        point.positions = list(safe_home)
        point.time_from_start = Duration(sec=6, nanosec=0)
        traj = JointTrajectory()
        traj.joint_names = list(JOINT_NAMES)
        traj.points = [point]
        return self.execute_follow_joint_trajectory(
            traj,
            list(safe_home),
            home_pose,
            "startup_zero_home",
        )

    def candidate_score(self, joints, reference_joints, target_pose, max_total_travel, max_single_joint_delta):
        fk_pose = self.get_link_pose_for_joints(joints, GRASP_TIP_LINK)
        fk_position_error, fk_orientation_error = self.pose_error(fk_pose, target_pose)
        deltas, total_joint_travel, max_joint_delta = self.joint_travel_metrics(
            joints, reference_joints
        )
        base_usage = abs(float(deltas[0]))
        shoulder_swing = abs(float(deltas[1])) + abs(float(deltas[2])) + abs(float(deltas[3]))
        wrist_usage = abs(float(deltas[6]))
        reject_reasons = []
        if fk_position_error > 0.003:
            reject_reasons.append("fk_position_error")
        if fk_orientation_error > 0.02:
            reject_reasons.append("fk_orientation_error")
        if total_joint_travel > max_total_travel:
            reject_reasons.append("total_joint_travel")
        if max_joint_delta > max_single_joint_delta:
            reject_reasons.append("max_joint_delta")
        cost = (
            5000.0 * fk_position_error
            + 1200.0 * fk_orientation_error
            + 5.0 * total_joint_travel
            + 12.0 * max_joint_delta
            + 4.0 * base_usage
            + 3.0 * shoulder_swing
            + 1.0 * wrist_usage
        )
        return {
            "joints": list(joints),
            "fk_pose": fk_pose,
            "fk_position_error": fk_position_error,
            "fk_orientation_error": fk_orientation_error,
            "joint_deltas": deltas,
            "total_joint_travel": total_joint_travel,
            "max_joint_delta": max_joint_delta,
            "cost": cost,
            "accepted": len(reject_reasons) == 0,
            "rejection_reason": "ok" if not reject_reasons else ",".join(reject_reasons),
        }

    def solve_single_best_ik(self, phase_name, target_pose, max_total_travel, max_single_joint_delta):
        reference_joints = self.current_arm_positions()
        robot_model = self.moveit.get_robot_model()
        seed_sets = [
            ("current_seed", reference_joints),
            ("home_seed", HOME_JOINT_TARGET),
            ("elbow_seed", [0.0, 0.6, -0.4, -1.4, 0.0, -1.3, 0.0]),
        ]
        candidates = []
        seen = set()
        for seed_name, seed in seed_sets:
            state = RobotState(robot_model)
            state.set_joint_group_positions("arm", list(seed))
            state.update()
            solved = state.set_from_ik("arm", target_pose, GRASP_TIP_LINK, timeout=0.15)
            if not solved:
                self.get_logger().info(
                    f"Rejected IK candidate for {phase_name}: seed={seed_name} solve_failed"
                )
                continue
            joints = list(state.get_joint_group_positions("arm"))
            rounded_key = tuple(round(value, 4) for value in joints)
            if rounded_key in seen:
                continue
            seen.add(rounded_key)
            candidate = self.candidate_score(
                joints,
                reference_joints,
                target_pose,
                max_total_travel,
                max_single_joint_delta,
            )
            candidate["candidate_id"] = seed_name
            candidates.append(candidate)
        candidates.sort(key=lambda item: (not item["accepted"], item["cost"]))
        for candidate in candidates:
            self.get_logger().info(
                f"SIM_TO_REAL_CANDIDATE phase={phase_name} candidate_id={candidate['candidate_id']} "
                f"accepted={candidate['accepted']} rejection_reason={candidate['rejection_reason']} "
                f"joints={self.joints_to_text(candidate['joints'])} "
                f"fk_pose={self.pose_to_text(candidate['fk_pose'])} "
                f"fk_position_error={candidate['fk_position_error']:.4f} "
                f"fk_orientation_error={candidate['fk_orientation_error']:.4f} "
                f"total_joint_travel={candidate['total_joint_travel']:.4f} "
                f"max_joint_delta={candidate['max_joint_delta']:.4f} "
                f"cost={candidate['cost']:.4f}"
            )
        return next((candidate for candidate in candidates if candidate["accepted"]), None)

    def execute_phase(self, phase_name, target_pose):
        result = {
            "phase": phase_name,
            "target_pose": target_pose,
            "ik_success": False,
            "plan_success": False,
            "execution_success": False,
            "selected_joints": None,
            "fk_position_error": None,
            "fk_orientation_error": None,
            "total_joint_travel": None,
            "max_joint_delta": None,
            "trajectory_duration": None,
            "final_pose": None,
            "final_position_error": None,
            "final_orientation_error": None,
            "attempt_label": None,
            "velocity_scale": None,
            "acceleration_scale": None,
        }
        self.metric_recorder.start_phase(phase_name, self._now_sec(), target_pose=target_pose)
        self._metric_event(
            "phase_start",
            phase_name=phase_name,
            target_pose=self.metric_recorder.current_target_pose,
        )
        attempt_settings = [
            (
                f"{phase_name}_attempt_1",
                self.velocity_scale,
                self.acceleration_scale,
                self.max_total_travel,
                self.max_single_joint_delta,
            ),
            (
                f"{phase_name}_attempt_2",
                SECONDARY_VELOCITY_SCALE,
                SECONDARY_ACCELERATION_SCALE,
                5.5,
                2.0,
            ),
        ]
        for attempt_label, velocity_scale, acceleration_scale, max_total_travel, max_single_joint_delta in attempt_settings:
            self.get_logger().info(
                f"{attempt_label}: target={self.pose_to_text(target_pose)} "
                f"max_total_travel={max_total_travel:.2f} "
                f"max_single_joint_delta={max_single_joint_delta:.2f}"
            )
            selected = self.solve_single_best_ik(
                phase_name, target_pose, max_total_travel, max_single_joint_delta
            )
            if selected is None:
                continue
            result["ik_success"] = True
            result["selected_joints"] = list(selected["joints"])
            result["fk_position_error"] = float(selected["fk_position_error"])
            result["fk_orientation_error"] = float(selected["fk_orientation_error"])
            result["total_joint_travel"] = float(selected["total_joint_travel"])
            result["max_joint_delta"] = float(selected["max_joint_delta"])
            result["attempt_label"] = attempt_label
            result["velocity_scale"] = float(velocity_scale)
            result["acceleration_scale"] = float(acceleration_scale)
            self.get_logger().info(
                f"{attempt_label}: selected exactly one IK solution candidate_id={selected['candidate_id']} "
                f"joints={self.joints_to_text(selected['joints'])} "
                f"fk_position_error={selected['fk_position_error']:.4f} "
                f"fk_orientation_error={selected['fk_orientation_error']:.4f} "
                f"total_joint_travel={selected['total_joint_travel']:.4f} "
                f"max_joint_delta={selected['max_joint_delta']:.4f}"
            )

            original_planning_time = self.plan_params.planning_time
            original_velocity_scale = self.plan_params.max_velocity_scaling_factor
            original_acceleration_scale = self.plan_params.max_acceleration_scaling_factor
            try:
                self.plan_params.planning_time = float(self.planning_time)
                self.plan_params.max_velocity_scaling_factor = float(velocity_scale)
                self.plan_params.max_acceleration_scaling_factor = float(acceleration_scale)
                robot_model = self.moveit.get_robot_model()
                start_state = RobotState(robot_model)
                start_state.set_joint_group_positions("arm", self.sanitize_arm_joint_positions(self.current_arm_positions()))
                start_state.update()
                goal_state = RobotState(robot_model)
                selected["joints"] = self.sanitize_arm_joint_positions(selected["joints"])
                goal_state.set_joint_group_positions("arm", selected["joints"])
                goal_state.update()
                self.arm.set_start_state(robot_state=start_state)
                self.arm.set_goal_state(robot_state=goal_state)
                plan = self.arm.plan(self.plan_params)
            finally:
                self.plan_params.planning_time = original_planning_time
                self.plan_params.max_velocity_scaling_factor = original_velocity_scale
                self.plan_params.max_acceleration_scaling_factor = original_acceleration_scale

            if not plan:
                self.get_logger().error(f"{attempt_label}: MoveIt planning failed")
                continue

            result["plan_success"] = True
            robot_traj_msg = plan.trajectory.get_robot_trajectory_msg(JOINT_NAMES)
            result["trajectory_duration"] = self.trajectory_duration_sec(
                robot_traj_msg.joint_trajectory
            )
            self.get_logger().info(
                f"{attempt_label}: planner=geometric::RRTConnect planning_time={self.planning_time:.2f}s "
                f"velocity_scale={velocity_scale:.2f} acceleration_scale={acceleration_scale:.2f} "
                f"trajectory_duration={result['trajectory_duration']:.2f}s"
            )
            result["execution_success"] = self.execute_follow_joint_trajectory(
                robot_traj_msg.joint_trajectory,
                list(selected["joints"]),
                target_pose,
                phase_name,
            )
            final_pose = self.wait_for_pose_measurement(TARGET_FRAME, GRASP_TIP_LINK, timeout_sec=3.0)
            if final_pose is None:
                final_pose = self.get_link_pose_for_joints(self.current_arm_positions(), GRASP_TIP_LINK)
            result["final_pose"] = final_pose
            final_position_error, final_orientation_error = self.pose_error(final_pose, target_pose)
            result["final_position_error"] = float(final_position_error)
            result["final_orientation_error"] = float(final_orientation_error)
            self.get_logger().info(
                f"{attempt_label}: final_pose={self.pose_to_text(final_pose)} "
                f"final_position_error={final_position_error:.4f} m "
                f"final_orientation_error={final_orientation_error:.4f} rad"
            )
            self.get_logger().info(
                f"SIM_TO_REAL_PHASE_RESULT phase={phase_name} target_pose={self.pose_to_text(target_pose)} "
                f"selected_joints={self.joints_to_text(selected['joints'])} "
                f"fk_precheck_position_error={selected['fk_position_error']:.4f} "
                f"fk_precheck_orientation_error={selected['fk_orientation_error']:.4f} "
                f"plan_success={result['plan_success']} execution_success={result['execution_success']} "
                f"final_tf_position_error={final_position_error:.4f} "
                f"final_tf_orientation_error={final_orientation_error:.4f} "
                f"trajectory_duration={result['trajectory_duration']:.2f}"
            )
            self.metric_recorder.end_phase(
                phase_name,
                self._now_sec(),
                target_pose=target_pose,
                selected_joints=list(selected["joints"]),
                trajectory_duration=result["trajectory_duration"],
                final_position_error=final_position_error,
                final_orientation_error=final_orientation_error,
                success=result["execution_success"],
            )
            self._metric_event(
                "phase_end",
                phase_name=phase_name,
                target_pose=self.metric_recorder.phase_events[-1].target_pose,
                selected_joints=[float(value) for value in selected["joints"]],
                trajectory_duration=result["trajectory_duration"],
                final_position_error=final_position_error,
                final_orientation_error=final_orientation_error,
                success=result["execution_success"],
            )
            if result["execution_success"]:
                return result
        self.metric_recorder.end_phase(
            phase_name,
            self._now_sec(),
            target_pose=target_pose,
            selected_joints=(
                list(result["selected_joints"]) if result["selected_joints"] is not None else None
            ),
            trajectory_duration=result["trajectory_duration"],
            final_position_error=result["final_position_error"],
            final_orientation_error=result["final_orientation_error"],
            success=False,
        )
        self._metric_event(
            "phase_end",
            phase_name=phase_name,
            target_pose=self.metric_recorder.phase_events[-1].target_pose,
            selected_joints=result["selected_joints"],
            trajectory_duration=result["trajectory_duration"],
            final_position_error=result["final_position_error"],
            final_orientation_error=result["final_orientation_error"],
            success=False,
        )
        return result

    def sequence_targets(self):
        pickup_orientation = self.pickup_orientation_xyzw if self.use_pickup_quaternion else None
        place_orientation = self.place_orientation_xyzw if self.use_place_quaternion else None
        return [
            ("HOME_READY", self.make_task_pose(HOME_READY, 0.0)),
            ("PICK_PREGRASP", self.make_task_pose(self.pickup_pregrasp, self.pickup_yaw, pickup_orientation)),
            ("PICK_GRASP_DESCEND", self.make_task_pose(self.pickup_grasp, self.pickup_yaw, pickup_orientation)),
            ("PICK_LIFT", self.make_task_pose(self.pickup_lift, self.pickup_yaw, pickup_orientation)),
            ("PLACE_HOVER", self.make_task_pose(self.place_hover, self.place_yaw, place_orientation)),
            ("PLACE_LOWER", self.make_task_pose(self.place_lower, self.place_yaw, place_orientation)),
            ("PLACE_RETREAT", self.make_task_pose(self.place_hover, self.place_yaw, place_orientation)),
            ("HOME_FINAL", self.make_task_pose(HOME_READY, 0.0)),
        ]

    def run(self):
        self.metric_recorder.start_episode(self._now_sec())
        self._metric_event("episode_start")
        self.get_logger().info(
            "Sim-to-real motion sequence starting. Tool motion is physical unless "
            f"visual_attachment_mode is enabled ({self.visual_attachment_mode})."
        )
        self.capture_tool_pose("scene_ready")
        for phase_name, pose in self.sequence_targets():
            self.get_logger().info(f"Waypoint {phase_name}: {self.pose_to_text(pose)}")
        if not self.wait_for_feedback_ready():
            return False
        if not self.wait_for_manual_start():
            return False
        if not self.manual_start_gate:
            self.metric_recorder.mark_first_command_received(self._now_sec())
            self._metric_event("first_command_received")
        if not self.move_home_if_needed():
            self.metric_recorder.finish_episode(self._now_sec(), False)
            self._metric_event("episode_failed", reason="startup_zero_home_failed")
            return False
        if self.enable_gripper:
            self.send_gripper_command(
                self.gripper_open_fraction,
                "gripper_open",
                "PRE_SEQUENCE",
            )
        tool_pose_before_lift = None
        tool_pose_after_lift = None
        tool_pose_after_release = None
        for phase_name, pose in self.sequence_targets():
            result = self.execute_phase(phase_name, pose)
            self.phase_results.append(result)
            if not (
                result["ik_success"]
                and result["plan_success"]
                and result["execution_success"]
            ):
                self.get_logger().error(f"Phase {phase_name} failed")
                self.metric_recorder.finish_episode(self._now_sec(), False)
                self._metric_event("episode_failed", reason=f"{phase_name}_failed")
                return False
            if self.enable_gripper and phase_name == self.gripper_close_phase:
                self.send_gripper_command(
                    self.gripper_close_fraction,
                    "gripper_close",
                    phase_name,
                )
                tool_pose_before_lift = self.capture_tool_pose("after_close_before_lift")
                if self.visual_attachment is not None and self.debug_tool_name:
                    self.visual_attachment.attach(self.debug_tool_name)
            if self.enable_gripper and self.gripper_open_at_place and phase_name == "PLACE_LOWER":
                self.send_gripper_command(
                    self.gripper_open_fraction,
                    "gripper_open",
                    phase_name,
                )
                if self.visual_attachment is not None and self.debug_tool_name:
                    self.visual_attachment.detach(self.debug_tool_name, final_position=self.place_lower)
                tool_pose_after_release = self.capture_tool_pose("after_release")
            if phase_name == "PICK_LIFT":
                tool_pose_after_lift = self.capture_tool_pose("after_lift")
        self.get_logger().info(
            "Sim-to-real motion sequence complete: home -> pickup -> place -> home finished."
        )
        verification = None
        task_success = True
        if self.verify_tool_motion and self.debug_tool_name:
            verification = self.verify_pick_and_place(
                tool_state_before_lift=tool_pose_before_lift,
                tool_state_after_lift=tool_pose_after_lift,
                tool_state_after_release=tool_pose_after_release,
            )
            task_success = bool(verification.get("task_success"))
            self.get_logger().info(
                "SIM_TO_REAL_TOOL_VERIFICATION " + json.dumps(verification, sort_keys=True)
            )
        self.metric_recorder.finish_episode(self._now_sec(), task_success)
        metrics = self.metric_recorder.compute_metrics()
        if verification is not None:
            metrics["tool_verification"] = verification
            metrics["pick_success"] = verification.get("pick_success")
            metrics["place_success"] = verification.get("place_success")
            metrics["task_success"] = verification.get("task_success")
            metrics["failure_reason"] = verification.get("failure_reason")
        if task_success:
            self._metric_event("episode_complete", metrics=metrics)
            return True
        self._metric_event(
            "episode_failed",
            reason=(verification or {}).get("failure_reason", "verification_failed"),
            metrics=metrics,
        )
        return False


def main(args=None):
    rclpy.init(args=args)
    node = SimToRealMotionSequenceNode()
    try:
        ok = node.run()
        if not ok:
            node.get_logger().error("Sim-to-real motion sequence failed")
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
