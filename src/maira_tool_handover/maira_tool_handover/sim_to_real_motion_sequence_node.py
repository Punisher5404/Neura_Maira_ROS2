#!/usr/bin/env python3
import math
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
from std_msgs.msg import Bool
from tf2_ros import Buffer, TransformListener
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

from maira_tool_handover.moveit_pick_place_node import (
    GRASP_TIP_LINK,
    HOME_JOINT_TARGET,
    MOVEIT_AVAILABLE,
    POINT_REACH_READY_POSE,
    _load_moveit_config,
)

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

        self.manual_start_gate = bool(self.get_parameter("manual_start_gate").value)
        self.velocity_scale = float(self.get_parameter("velocity_scale").value)
        self.acceleration_scale = float(self.get_parameter("acceleration_scale").value)
        self.planning_time = float(self.get_parameter("planning_time").value)
        self.max_total_travel = float(self.get_parameter("max_total_travel_rad").value)
        self.max_single_joint_delta = float(
            self.get_parameter("max_single_joint_delta_rad").value
        )

        self._stop_event = threading.Event()
        self.current_joint_positions = {}
        self.joint_state_received = False
        self.manual_start_requested = not self.manual_start_gate
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self, spin_thread=False)
        self.phase_results = []

        self.create_subscription(JointState, "/joint_states", self._joint_state_cb, 50)
        self.create_subscription(
            Bool,
            "/maira_tool_handover/start_demo",
            self._start_demo_cb,
            10,
        )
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

    def destroy_node(self):
        self._stop_event.set()
        return super().destroy_node()

    def _joint_state_cb(self, msg):
        for name, position in zip(msg.name, msg.position):
            if name in JOINT_NAMES and math.isfinite(float(position)):
                self.current_joint_positions[name] = float(position)
        if all(name in self.current_joint_positions for name in JOINT_NAMES):
            self.joint_state_received = True

    def _start_demo_cb(self, msg):
        if msg.data:
            self.manual_start_requested = True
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

    def make_task_pose(self, xyz):
        pose = Pose()
        pose.position.x = float(xyz[0])
        pose.position.y = float(xyz[1])
        pose.position.z = float(xyz[2])
        pose.orientation.w = float(VERTICAL_DOWN_QUAT_WXYZ[0])
        pose.orientation.x = float(VERTICAL_DOWN_QUAT_WXYZ[1])
        pose.orientation.y = float(VERTICAL_DOWN_QUAT_WXYZ[2])
        pose.orientation.z = float(VERTICAL_DOWN_QUAT_WXYZ[3])
        return pose

    def current_arm_positions(self):
        return [self.current_joint_positions.get(name, 0.0) for name in JOINT_NAMES]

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
        home_pose = self.get_link_pose_for_joints(HOME_JOINT_TARGET, GRASP_TIP_LINK)
        point = JointTrajectoryPoint()
        point.positions = list(HOME_JOINT_TARGET)
        point.time_from_start = Duration(sec=6, nanosec=0)
        traj = JointTrajectory()
        traj.joint_names = list(JOINT_NAMES)
        traj.points = [point]
        return self.execute_follow_joint_trajectory(
            traj,
            list(HOME_JOINT_TARGET),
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
                start_state.set_joint_group_positions("arm", self.current_arm_positions())
                start_state.update()
                goal_state = RobotState(robot_model)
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
            if result["execution_success"]:
                return result
        return result

    def sequence_targets(self):
        return [
            ("HOME_READY", self.make_task_pose(HOME_READY)),
            ("PICK_PREGRASP", self.make_task_pose(PICKUP_PREGRASP)),
            ("PICK_GRASP_DESCEND", self.make_task_pose(PICKUP_GRASP)),
            ("PICK_LIFT", self.make_task_pose(PICKUP_LIFT)),
            ("PLACE_HOVER", self.make_task_pose(PLACE_HOVER)),
            ("PLACE_LOWER", self.make_task_pose(PLACE_LOWER)),
            ("PLACE_RETREAT", self.make_task_pose(PLACE_HOVER)),
            ("HOME_FINAL", self.make_task_pose(HOME_READY)),
        ]

    def run(self):
        self.get_logger().info(
            "Sim-to-real motion sequence starting. No hammer/tools are spawned, "
            "no fake attach exists, and no SetEntityPose object motion is used."
        )
        for phase_name, pose in self.sequence_targets():
            self.get_logger().info(f"Waypoint {phase_name}: {self.pose_to_text(pose)}")
        if not self.wait_for_feedback_ready():
            return False
        if not self.wait_for_manual_start():
            return False
        if not self.move_home_if_needed():
            return False
        for phase_name, pose in self.sequence_targets():
            result = self.execute_phase(phase_name, pose)
            self.phase_results.append(result)
            if not (
                result["ik_success"]
                and result["plan_success"]
                and result["execution_success"]
            ):
                self.get_logger().error(f"Phase {phase_name} failed")
                return False
        self.get_logger().info(
            "Sim-to-real motion sequence complete: home -> pickup -> place -> home finished."
        )
        return True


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
