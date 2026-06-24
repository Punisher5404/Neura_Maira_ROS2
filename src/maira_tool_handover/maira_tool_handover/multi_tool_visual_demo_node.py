#!/usr/bin/env python3
import json
import math
import os
import re
import threading
import time
from copy import deepcopy
from pathlib import Path

import rclpy
import yaml
from builtin_interfaces.msg import Duration
from control_msgs.action import FollowJointTrajectory
from geometry_msgs.msg import Pose
from rclpy.action import ActionClient
from rclpy.duration import Duration as RclpyDuration
from rclpy.node import Node
from ros_gz_interfaces.msg import Entity
from ros_gz_interfaces.srv import SetEntityPose
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64MultiArray
from tf2_ros import Buffer, TransformListener
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

from ament_index_python.packages import get_package_share_directory

try:
    from moveit.core.robot_state import RobotState
    from moveit.planning import MoveItPy, PlanRequestParameters
except ImportError as exc:
    raise RuntimeError("MoveItPy is required for multi_tool_visual_demo_node") from exc


WORKSPACE_DIR = Path("/home/zaryab_khan/maira_ws")
URDF_PATH = WORKSPACE_DIR / "generated" / "maira_rg6_reference_project.urdf"
RESULTS_DIR = WORKSPACE_DIR / "demo_results"
WORLD_NAME = "empty"
TARGET_FRAME = "world"
GRASP_LINK = "rg6_grasp_frame"
ARM_ACTION = "/arm_controller/follow_joint_trajectory"
GRIPPER_TOPIC = "/rg6_reference_controller/commands"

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

HOME_JOINTS = [0.0, 0.35, -0.35, -1.25, 0.0, -1.25, 0.0]
DISPLAY_JOINTS = [0.0, 0.55, -0.45, -1.40, 0.0, -1.15, 0.0]
OPEN_COMMAND = 0.0
CLOSE_COMMAND = 1.0
FOLLOW_PERIOD_SEC = 1.0 / 30.0
TOOL_Z = 0.76
FINAL_HOLD_SEC = 10.0
USE_MOVEIT_TRAJECTORY_PLANNING = False

# Model-origin poses. Grasp centers are computed from the per-tool local offsets.
TOOL_DEMO_CONFIG = {
    "screwdriver": {
        "source_pose": [0.64, -0.30, TOOL_Z, 0.0],
        "place_pose": [0.48, 0.34, TOOL_Z, 0.0],
        "grasp_center_offset": [0.063, 0.008, 0.010],
        "pregrasp_height": 0.30,
        "lift_height": 0.22,
        "close_command": 0.85,
    },
    "hammer": {
        "source_pose": [0.62, 0.00, TOOL_Z, 0.0],
        "place_pose": [0.48, 0.50, TOOL_Z, 0.0],
        "grasp_center_offset": [0.165, 0.020, 0.024],
        "pregrasp_height": 0.32,
        "lift_height": 0.24,
        "close_command": 1.0,
    },
    "wrench": {
        "source_pose": [0.64, 0.30, TOOL_Z, 0.0],
        "place_pose": [0.48, 0.66, TOOL_Z, 0.0],
        "grasp_center_offset": [0.108, 0.020, 0.012],
        "pregrasp_height": 0.30,
        "lift_height": 0.22,
        "close_command": 0.90,
    },
}
TOOL_SEQUENCE = ["screwdriver", "hammer", "wrench"]


def _load_moveit_config():
    pkg = get_package_share_directory("maira_moveit_config")
    with open(URDF_PATH, encoding="utf-8") as stream:
        urdf = stream.read()
    with open(os.path.join(pkg, "config", "maira.srdf"), encoding="utf-8") as stream:
        srdf = stream.read()
    with open(os.path.join(pkg, "config", "kinematics.yaml"), encoding="utf-8") as stream:
        kinematics = yaml.safe_load(stream)
    with open(os.path.join(pkg, "config", "joint_limits.yaml"), encoding="utf-8") as stream:
        joint_limits = yaml.safe_load(stream)
    with open(os.path.join(pkg, "config", "ompl_planning.yaml"), encoding="utf-8") as stream:
        ompl_config = yaml.safe_load(stream)
    return {
        "robot_description": urdf,
        "robot_description_semantic": srdf,
        "robot_description_kinematics": kinematics,
        "robot_description_planning": joint_limits,
        "planning_pipelines": ompl_config.get("planning_pipelines", {"pipeline_names": ["ompl"]}),
        "ompl": {
            **ompl_config.get("ompl", {}),
            "planning_plugins": ["ompl_interface/OMPLPlanner"],
            "request_adapters": [
                "default_planning_request_adapters/CheckStartStateBounds",
                "default_planning_request_adapters/ResolveConstraintFrames",
                "default_planning_request_adapters/ValidateWorkspaceBounds",
                "default_planning_request_adapters/CheckStartStateCollision",
            ],
            "response_adapters": [
                "default_planning_response_adapters/AddTimeOptimalParameterization",
                "default_planning_response_adapters/ValidateSolution",
            ],
            "start_state_max_bounds_error": 0.2,
        },
        "arm": ompl_config.get("arm", {}),
        "trajectory_execution": {
            "allowed_execution_duration_scaling": 10.0,
            "allowed_goal_duration_margin": 10.0,
            "allowed_start_tolerance": 0.5,
            "wait_for_trajectory_completion": True,
            "execution_duration_monitoring": False,
        },
        "current_state_monitor": {
            "wait_for_current_state_on_start": False,
            "joint_state_qos": "sensor_data",
        },
    }


def quat_normalize(q):
    norm = math.sqrt(sum(v * v for v in q))
    if norm <= 1.0e-9:
        return [0.0, 0.0, 0.0, 1.0]
    return [v / norm for v in q]


def quat_multiply(a, b):
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return quat_normalize([
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    ])


def quat_inverse(q):
    x, y, z, w = quat_normalize(q)
    return [-x, -y, -z, w]


def quat_rotate(q, v):
    qv = [v[0], v[1], v[2], 0.0]
    rotated = quat_multiply(quat_multiply(q, qv), quat_inverse(q))
    return rotated[:3]


def pose_to_xyzquat(pose):
    return [
        float(pose.position.x),
        float(pose.position.y),
        float(pose.position.z),
    ], quat_normalize([
        float(pose.orientation.x),
        float(pose.orientation.y),
        float(pose.orientation.z),
        float(pose.orientation.w),
    ])


def make_pose(x, y, z, quat_xyzw):
    pose = Pose()
    pose.position.x = float(x)
    pose.position.y = float(y)
    pose.position.z = float(z)
    pose.orientation.x = float(quat_xyzw[0])
    pose.orientation.y = float(quat_xyzw[1])
    pose.orientation.z = float(quat_xyzw[2])
    pose.orientation.w = float(quat_xyzw[3])
    return pose


def yaw_to_quat(yaw):
    return [0.0, 0.0, math.sin(yaw * 0.5), math.cos(yaw * 0.5)]


class MultiToolVisualDemoNode(Node):
    def __init__(self):
        super().__init__("multi_tool_visual_demo")
        self.current_joints = {}
        self.joint_state_ready = False
        self.stop_event = threading.Event()
        self.attached_tool = None
        self.attach_offset_xyz = [0.0, 0.0, 0.0]
        self.attach_offset_quat = [0.0, 0.0, 0.0, 1.0]
        self.current_tool_pose = None
        self.per_tool_results = []
        self.start_time = time.monotonic()

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self, spin_thread=False)
        self.create_subscription(JointState, "/joint_states", self._joint_state_cb, 50)
        self.gripper_pub = self.create_publisher(Float64MultiArray, GRIPPER_TOPIC, 10)
        self.arm_trajectory_pub = self.create_publisher(
            JointTrajectory,
            "/arm_controller/joint_trajectory",
            10,
        )
        self.arm_action = ActionClient(self, FollowJointTrajectory, ARM_ACTION)
        self.set_pose_client = self.create_client(
            SetEntityPose,
            f"/world/{WORLD_NAME}/set_pose",
        )

        self.moveit = MoveItPy(
            node_name="multi_tool_visual_demo_moveit_py_internal",
            config_dict=_load_moveit_config(),
        )
        self.arm = self.moveit.get_planning_component("arm")
        self.plan_params = PlanRequestParameters(self.moveit, "arm")
        self.plan_params.planning_pipeline = "ompl"
        self.plan_params.planner_id = "RRTConnectkConfigDefault"
        self.plan_params.planning_attempts = 4
        self.plan_params.planning_time = 5.0
        self.plan_params.max_velocity_scaling_factor = 0.22
        self.plan_params.max_acceleration_scaling_factor = 0.18
        self.robot_model = self.moveit.get_robot_model()

        self.follow_thread = threading.Thread(target=self._follow_loop, daemon=True)
        self.follow_thread.start()

    def destroy_node(self):
        self.stop_event.set()
        self.follow_thread.join(timeout=1.0)
        return super().destroy_node()

    def _joint_state_cb(self, msg):
        for name, position in zip(msg.name, msg.position):
            if name in JOINT_NAMES or name in RG6_JOINT_NAMES:
                self.current_joints[name] = float(position)
        self.joint_state_ready = all(name in self.current_joints for name in JOINT_NAMES)

    def current_arm_positions(self):
        return [self.current_joints.get(name, 0.0) for name in JOINT_NAMES]

    def wait_ready(self):
        deadline = time.monotonic() + 90.0
        while rclpy.ok() and time.monotonic() < deadline:
            if (
                self.joint_state_ready
                and self.set_pose_client.wait_for_service(timeout_sec=0.1)
            ):
                return True
            rclpy.spin_once(self, timeout_sec=0.1)
        return False

    def vertical_grasp_quat(self):
        # Same vertical tool approach convention used by the existing demos.
        return [1.0, 0.0, 0.0, 0.0]

    def tool_model_pose(self, tool_name, place=False):
        cfg = TOOL_DEMO_CONFIG[tool_name]
        x, y, z, yaw = cfg["place_pose" if place else "source_pose"]
        return make_pose(x, y, z, yaw_to_quat(yaw))

    def grasp_center(self, tool_name, place=False):
        cfg = TOOL_DEMO_CONFIG[tool_name]
        x, y, z, yaw = cfg["place_pose" if place else "source_pose"]
        ox, oy, oz = cfg["grasp_center_offset"]
        wx = x + math.cos(yaw) * ox - math.sin(yaw) * oy
        wy = y + math.sin(yaw) * ox + math.cos(yaw) * oy
        return [wx, wy, z + oz]

    def task_pose(self, xyz):
        return make_pose(xyz[0], xyz[1], xyz[2], self.vertical_grasp_quat())

    def link_pose_for_joints(self, joints, link_name=GRASP_LINK):
        state = RobotState(self.robot_model)
        state.set_joint_group_positions("arm", list(joints))
        state.update()
        transform = state.get_global_link_transform(link_name)
        pose = Pose()
        pose.position.x = float(transform[0, 3])
        pose.position.y = float(transform[1, 3])
        pose.position.z = float(transform[2, 3])
        pose.orientation.x, pose.orientation.y, pose.orientation.z, pose.orientation.w = self.rotation_to_quat(transform)
        return pose

    def rotation_to_quat(self, matrix):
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
        return quat_normalize([qx, qy, qz, qw])

    def get_gripper_pose(self):
        try:
            transform = self.tf_buffer.lookup_transform(
                TARGET_FRAME,
                GRASP_LINK,
                rclpy.time.Time(),
                timeout=RclpyDuration(seconds=0.25),
            )
        except Exception:
            return self.link_pose_for_joints(self.current_arm_positions())
        return make_pose(
            transform.transform.translation.x,
            transform.transform.translation.y,
            transform.transform.translation.z,
            [
                transform.transform.rotation.x,
                transform.transform.rotation.y,
                transform.transform.rotation.z,
                transform.transform.rotation.w,
            ],
        )

    def solve_ik(self, target_pose, description):
        seeds = [
            self.current_arm_positions(),
            HOME_JOINTS,
            [0.0, 0.65, -0.45, -1.55, 0.0, -1.25, 0.0],
            [0.45, 0.45, -0.25, -1.35, 0.15, -1.20, 0.0],
            [-0.45, 0.45, -0.25, -1.35, -0.15, -1.20, 0.0],
        ]
        best = None
        reference = self.current_arm_positions()
        for seed in seeds:
            state = RobotState(self.robot_model)
            state.set_joint_group_positions("arm", list(seed))
            state.update()
            if not state.set_from_ik("arm", target_pose, GRASP_LINK, timeout=0.25):
                continue
            joints = [max(-math.pi + 1.0e-4, min(math.pi - 1.0e-4, float(v))) for v in state.get_joint_group_positions("arm")]
            travel = sum(abs(a - b) for a, b in zip(joints, reference))
            if best is None or travel < best[0]:
                best = (travel, joints)
        if best is None:
            self.get_logger().error(f"IK failed for {description}")
            return None
        return best[1]

    def plan_to_joints(self, joints):
        if not USE_MOVEIT_TRAJECTORY_PLANNING:
            return None
        start_state = RobotState(self.robot_model)
        start_state.set_joint_group_positions("arm", self.current_arm_positions())
        start_state.update()
        goal_state = RobotState(self.robot_model)
        goal_state.set_joint_group_positions("arm", joints)
        goal_state.update()
        self.arm.set_start_state(robot_state=start_state)
        self.arm.set_goal_state(robot_state=goal_state)
        plan = self.arm.plan(self.plan_params)
        if not plan:
            return None
        return plan.trajectory.get_robot_trajectory_msg(JOINT_NAMES).joint_trajectory

    def make_direct_trajectory(self, joints, seconds):
        point = JointTrajectoryPoint()
        point.positions = [float(v) for v in joints]
        point.velocities = [0.0] * len(JOINT_NAMES)
        point.time_from_start = Duration(sec=int(seconds), nanosec=int((seconds % 1.0) * 1.0e9))
        traj = JointTrajectory()
        traj.joint_names = list(JOINT_NAMES)
        traj.points = [point]
        return traj

    def execute_trajectory(self, trajectory, description):
        duration = 0.0
        if trajectory.points:
            t = trajectory.points[-1].time_from_start
            duration = float(t.sec) + float(t.nanosec) * 1.0e-9
        self.get_logger().info(f"Publishing {description}: duration={duration:.2f}s")
        self.arm_trajectory_pub.publish(trajectory)
        deadline = time.monotonic() + max(duration * 1.35 + 0.8, 1.5)
        while rclpy.ok() and time.monotonic() < deadline:
            rclpy.spin_once(self, timeout_sec=0.05)
        return True

    def move_to_pose(self, pose, description):
        joints = self.solve_ik(pose, description)
        if joints is None:
            return False
        trajectory = self.plan_to_joints(joints)
        if trajectory is None:
            self.get_logger().warn(f"MoveIt plan failed for {description}; using direct joint fallback")
            trajectory = self.make_direct_trajectory(joints, 5.0)
        return self.execute_trajectory(trajectory, description)

    def move_to_joints(self, joints, description, seconds=5.0):
        trajectory = self.plan_to_joints(joints)
        if trajectory is None:
            trajectory = self.make_direct_trajectory(joints, seconds)
        return self.execute_trajectory(trajectory, description)

    def send_gripper(self, value, settle_sec):
        stages = [float(value)]
        if value > 0.05:
            stages = [min(value, 0.35), min(value, 0.70), float(value)]
        for command in stages:
            msg = Float64MultiArray()
            msg.data = [command] * len(RG6_JOINT_NAMES)
            self.gripper_pub.publish(msg)
            end_time = time.monotonic() + (settle_sec if command == stages[-1] else 0.25)
            while time.monotonic() < end_time:
                rclpy.spin_once(self, timeout_sec=0.05)

    def set_model_pose(self, tool_name, pose, wait=False):
        request = SetEntityPose.Request()
        request.entity = Entity()
        request.entity.name = tool_name
        request.entity.type = Entity.MODEL
        request.pose = pose
        future = self.set_pose_client.call_async(request)
        if not wait:
            return True
        rclpy.spin_until_future_complete(self, future, timeout_sec=1.0)
        return future.done()

    def _follow_loop(self):
        while not self.stop_event.is_set():
            if self.attached_tool:
                gripper_pose = self.get_gripper_pose()
                g_xyz, g_quat = pose_to_xyzquat(gripper_pose)
                offset_world = quat_rotate(g_quat, self.attach_offset_xyz)
                tool_xyz = [g_xyz[i] + offset_world[i] for i in range(3)]
                tool_quat = quat_multiply(g_quat, self.attach_offset_quat)
                pose = make_pose(tool_xyz[0], tool_xyz[1], tool_xyz[2], tool_quat)
                self.current_tool_pose = pose
                self.set_model_pose(self.attached_tool, pose, wait=False)
            time.sleep(FOLLOW_PERIOD_SEC)

    def attach_tool(self, tool_name):
        gripper_pose = self.get_gripper_pose()
        tool_pose = self.tool_model_pose(tool_name, place=False)
        g_xyz, g_quat = pose_to_xyzquat(gripper_pose)
        t_xyz, t_quat = pose_to_xyzquat(tool_pose)
        delta_world = [t_xyz[i] - g_xyz[i] for i in range(3)]
        self.attach_offset_xyz = quat_rotate(quat_inverse(g_quat), delta_world)
        self.attach_offset_quat = quat_multiply(quat_inverse(g_quat), t_quat)
        self.current_tool_pose = deepcopy(tool_pose)
        self.attached_tool = tool_name

    def detach_tool(self, tool_name):
        final_pose = self.tool_model_pose(tool_name, place=True)
        self.attached_tool = None
        self.current_tool_pose = final_pose
        self.set_model_pose(tool_name, final_pose, wait=True)
        return final_pose

    def stage_log(self, index, text):
        self.get_logger().info(f"[{index}/3] {text}")

    def run_tool(self, index, tool_name):
        cfg = TOOL_DEMO_CONFIG[tool_name]
        result = {
            "tool": tool_name,
            "completed": False,
            "attachment_activated": False,
            "attachment_deactivated": False,
            "motion_failures": [],
        }
        center = self.grasp_center(tool_name, place=False)
        place_center = self.grasp_center(tool_name, place=True)
        safe_approach = self.task_pose([center[0], center[1], center[2] + cfg["pregrasp_height"] + 0.10])
        pregrasp = self.task_pose([center[0], center[1], center[2] + cfg["pregrasp_height"]])
        grasp = self.task_pose([center[0], center[1], center[2] + 0.055])
        lift = self.task_pose([center[0], center[1], center[2] + cfg["lift_height"]])
        transport = self.task_pose([0.42, 0.18, 1.02])
        place_hover = self.task_pose([place_center[0], place_center[1], place_center[2] + cfg["lift_height"]])
        place_lower = self.task_pose([place_center[0], place_center[1], place_center[2] + 0.060])

        self.stage_log(index, f"Approaching {tool_name}")
        for description, pose in [
            ("safe approach", safe_approach),
            ("pre-grasp", pregrasp),
        ]:
            if not self.move_to_pose(pose, f"{tool_name} {description}"):
                result["motion_failures"].append(description)
                self.per_tool_results.append(result)
                return False

        self.stage_log(index, "Opening gripper")
        self.send_gripper(OPEN_COMMAND, 0.6)
        if not self.move_to_pose(grasp, f"{tool_name} descend"):
            result["motion_failures"].append("descend")
            self.per_tool_results.append(result)
            return False

        self.stage_log(index, "Closing gripper")
        self.send_gripper(float(cfg["close_command"]) * CLOSE_COMMAND, 0.8)
        self.attach_tool(tool_name)
        result["attachment_activated"] = True
        self.stage_log(index, "Tool attached")
        time.sleep(0.6)

        self.stage_log(index, f"Lifting {tool_name}")
        for description, pose in [
            ("lift", lift),
            ("transport", transport),
            ("place hover", place_hover),
            ("place lower", place_lower),
        ]:
            if description == "transport":
                self.stage_log(index, f"Transporting {tool_name}")
            if not self.move_to_pose(pose, f"{tool_name} {description}"):
                result["motion_failures"].append(description)
                self.per_tool_results.append(result)
                return False
            if description == "lift":
                time.sleep(0.5)

        self.stage_log(index, f"Releasing {tool_name}")
        self.send_gripper(OPEN_COMMAND, 0.8)
        final_pose = self.detach_tool(tool_name)
        result["attachment_deactivated"] = True
        time.sleep(0.6)
        self.move_to_pose(place_hover, f"{tool_name} retreat")
        self.stage_log(index, f"{tool_name.capitalize()} placed")
        result["completed"] = True
        result["final_pose"] = self.pose_dict(final_pose)
        self.per_tool_results.append(result)
        time.sleep(1.0)
        return True

    def pose_dict(self, pose):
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

    def write_summary(self, success):
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        path = RESULTS_DIR / f"multi_tool_visual_demo_{timestamp}.json"
        summary = {
            "success": bool(success),
            "tool_order": list(TOOL_SEQUENCE),
            "source_poses": {name: TOOL_DEMO_CONFIG[name]["source_pose"] for name in TOOL_SEQUENCE},
            "target_poses": {name: TOOL_DEMO_CONFIG[name]["place_pose"] for name in TOOL_SEQUENCE},
            "attachment_method": "Gazebo SetEntityPose pose-following from rg6_grasp_frame after gripper close",
            "per_tool_completion": self.per_tool_results,
            "final_poses": {
                name: self.pose_dict(self.tool_model_pose(name, place=True))
                for name in TOOL_SEQUENCE
            },
            "total_duration_sec": time.monotonic() - self.start_time,
        }
        path.write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
        self.get_logger().info(f"Demo summary written: {path}")
        return path

    def run_demo(self):
        if not self.wait_ready():
            self.get_logger().error("Controllers, joint states, or SetEntityPose service were not ready")
            self.write_summary(False)
            return False
        self.send_gripper(OPEN_COMMAND, 0.5)
        self.move_to_joints(HOME_JOINTS, "home/display start", seconds=6.0)
        success = True
        for index, tool_name in enumerate(TOOL_SEQUENCE, start=1):
            if not self.run_tool(index, tool_name):
                success = False
                break
        self.move_to_joints(DISPLAY_JOINTS, "final clean display pose", seconds=6.0)
        self.get_logger().info("DEMO COMPLETE" if success else "DEMO FAILED")
        self.write_summary(success)
        end_time = time.monotonic() + FINAL_HOLD_SEC
        while time.monotonic() < end_time and rclpy.ok():
            rclpy.spin_once(self, timeout_sec=0.1)
        return success


def main():
    rclpy.init()
    node = MultiToolVisualDemoNode()
    try:
        node.run_demo()
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
