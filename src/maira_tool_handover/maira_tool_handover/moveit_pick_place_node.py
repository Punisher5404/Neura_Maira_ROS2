#!/usr/bin/env python3
import os
import math
import re
import subprocess
import threading
import time
import yaml
from copy import deepcopy
import rclpy
from builtin_interfaces.msg import Duration
from control_msgs.action import FollowJointTrajectory
from rclpy.node import Node
from rclpy.action import ActionClient
from rclpy.qos import DurabilityPolicy, QoSProfile
from rclpy.duration import Duration as RclpyDuration
from geometry_msgs.msg import Pose
from moveit_msgs.msg import CollisionObject
from ros_gz_interfaces.msg import Entity
from ros_gz_interfaces.msg import Contacts
from ros_gz_interfaces.srv import SetEntityPose
from sensor_msgs.msg import JointState
from shape_msgs.msg import SolidPrimitive
from std_msgs.msg import Bool
from std_msgs.msg import Float64MultiArray
from tf2_msgs.msg import TFMessage
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
from ament_index_python.packages import get_package_share_directory
from tf2_ros import Buffer, TransformListener

try:
    from moveit.planning import MoveItPy, PlanRequestParameters
    from moveit.core.robot_state import RobotState
    MOVEIT_AVAILABLE = True
except ImportError:
    MOVEIT_AVAILABLE = False

URDF_PATH = "/home/zaryab_khan/maira_ws/generated/maira_rg6_reference_project.urdf"
JOINT_REACHED_TOLERANCE_RAD = 0.12
JOINT_REACHED_STABLE_SAMPLES = 3
JOINT_FEEDBACK_TIMEOUT_SEC = 8.0
PLANNING_TIME_SEC = 4.0
VELOCITY_SCALE = 0.25
ACCELERATION_SCALE = 0.25
TRAJECTORY_TIME_SCALE = 2.5
SLOW_SIM_TIMEOUT_SCALE = 4.0
SLOW_SIM_TIMEOUT_MARGIN_SEC = 20.0
POST_MANUAL_START_SETTLE_SEC = 0.2
MAX_PICK_PLACE_ATTEMPTS = 1
IK_ATTEMPTS_PER_ORIENTATION = 30
IK_POSITION_TOLERANCE_M = 0.03
TASK_POSITION_TOLERANCE_M = 0.035
TASK_ORIENTATION_TOLERANCE_RAD = 0.45
VERTICAL_GRASP_ROLL_DEGREES = (-45, -30, -15, 0, 15, 30, 45)
MAX_LIVE_VERTICAL_CANDIDATES = 1
WORLD_DOWN_AXIS = (0.0, 0.0, -1.0)
GRASP_APPROACH_AXIS_LOCAL = (0.0, 0.0, 1.0)
# The two RG6 finger origins are mirrored about the gripper centerline and the
# fingertips close toward each other laterally in the rg6_grasp_frame Y
# direction. Using local +X here incorrectly rejects the historical good
# hammer-grasp candidates before motion starts.
GRIPPER_CLOSING_AXIS_LOCAL = (0.0, 1.0, 0.0)
HAMMER_SHAFT_AXIS_LOCAL = (1.0, 0.0, 0.0)
VERTICAL_APPROACH_MAX_DEVIATION_DEG = 10.0
SHAFT_TO_CLOSING_TARGET_DEG = 90.0
SHAFT_TO_CLOSING_TOLERANCE_DEG = 15.0
GRASP_TIP_LINK = "rg6_grasp_frame"
FALLBACK_TIP_LINK = "maira7M_flange"
MEASURED_RG6_CLOSED_PINCH_CENTER_LOCAL = (0.0, 0.0, -0.006)
CAPTURE_ZONE_CENTER_LOCAL = MEASURED_RG6_CLOSED_PINCH_CENTER_LOCAL
CAPTURE_ZONE_HALF_EXTENTS_LOCAL = (0.035, 0.065, 0.030)
# Along the hammer shaft direction we allow a wider corridor because the
# handle may be grasped along a short span of its length. Along the RG6
# closing axis we keep the zone tighter because that is what determines
# whether the handle is actually centered between the pads before close.
CAPTURE_ZONE_SHAFT_AXIS_HALF_EXTENT_M = 0.080
CAPTURE_ZONE_CLOSING_AXIS_HALF_EXTENT_M = 0.030
CAPTURE_ZONE_DWELL_SAMPLES = 2
CAPTURE_ZONE_SAMPLE_PERIOD_SEC = 0.10
CAPTURE_ZONE_MAX_CENTER_DRIFT_M = 0.040
CAPTURE_ZONE_NORMAL_Z_ERROR_M = 0.030
CAPTURE_ZONE_STRONG_DISTANCE_M = 0.090
CAPTURE_ZONE_STRONG_Z_ERROR_M = 0.020
CAPTURE_ZONE_HOLD_BEFORE_CLOSE_SEC = 0.15
ATTACHED_TOOL_UPDATE_PERIOD_SEC = 0.25
GRIPPER_OPEN_COMMAND = 0.0
GRIPPER_CLOSE_COMMAND = 1.20
GRIPPER_CLOSE_SETTLE_SEC = 1.0
PHYSICS_PRE_CLOSE_SETTLE_SEC = 0.30
PHYSICS_CLOSE_COMMAND_STEPS = (0.30, 0.60, 0.90, 1.20)
PHYSICS_CLOSE_STEP_SETTLE_SEC = 0.20
PHYSICS_POST_CLOSE_SETTLE_SEC = 0.60
PHYSICS_MINI_LIFT_DELTA_Z = 0.05
PHYSICS_CAPTURE_MIN_LIFT_M = 0.03
PHYSICS_RELEASE_SETTLE_SEC = 0.80
GRIPPER_COMMAND_JOINT_COUNT = 8
DEMO_SAFE_MIN_CLOSE_POSITION = 1.0
HOME_JOINT_TARGET = [0.0] * 7
HOME_SKIP_MAX_ERROR_RAD = 0.05
PRE_CLOSE_MAX_HAMMER_DISPLACEMENT_M = 0.030
SOURCE_PLATFORM_POSE = (0.64, -0.02, 0.175)
SOURCE_PLATFORM_SIZE = (0.30, 0.30, 0.35)
PLACE_PLATFORM_POSE = (0.30, 0.78, 0.10)
PLACE_PLATFORM_SIZE = (0.30, 0.30, 0.20)
PLACE_PLATFORM_TOP_Z = PLACE_PLATFORM_POSE[2] + (PLACE_PLATFORM_SIZE[2] / 2.0)
PLACE_RELEASE_CLEARANCE_Z = 0.005
PLATFORM_COLLISION_PADDING = (0.04, 0.04, 0.04)
PLATFORM_COLLISION_OBJECTS = {
    "source_platform_collision": (SOURCE_PLATFORM_POSE, SOURCE_PLATFORM_SIZE),
    "place_platform_collision": (PLACE_PLATFORM_POSE, PLACE_PLATFORM_SIZE),
}
POINT_REACH_READY_POSE = (0.35, 0.30, 0.78)
POINT_REACH_SOURCE_ABOVE_CLEARANCE_Z = 0.32
POINT_REACH_SOURCE_SIDE_CLEARANCE_Z = 0.22
POINT_REACH_PLACE_ABOVE_CLEARANCE_Z = 0.30
POINT_REACH_PLACE_LOWER_CLEARANCE_Z = 0.16
IK_REVIEW_FORWARD_POSE = (0.35, 0.30, 0.78)
IK_REVIEW_SOURCE_PREGRASP_POSE = (SOURCE_PLATFORM_POSE[0], SOURCE_PLATFORM_POSE[1], SOURCE_PLATFORM_POSE[2] + SOURCE_PLATFORM_SIZE[2] / 2.0 + POINT_REACH_SOURCE_ABOVE_CLEARANCE_Z)
IK_REVIEW_PLACE_HOVER_POSE = (PLACE_PLATFORM_POSE[0], PLACE_PLATFORM_POSE[1], PLACE_PLATFORM_TOP_Z + POINT_REACH_PLACE_ABOVE_CLEARANCE_Z)
IK_REVIEW_DANCE_PROBE_POSE = (PLACE_PLATFORM_POSE[0], PLACE_PLATFORM_POSE[1], PLACE_PLATFORM_TOP_Z + POINT_REACH_PLACE_LOWER_CLEARANCE_Z)
IK_REVIEW_SEEDED_ATTEMPTS = 1
IK_REVIEW_RANDOM_ATTEMPTS = 24
SINGLE_SOLUTION_MAX_JOINT_DELTA_RAD = 2.6
SINGLE_SOLUTION_MAX_TOTAL_TRAVEL_RAD = 8.5
SINGLE_SOLUTION_MAX_FK_POSITION_ERROR_M = 0.003
SINGLE_SOLUTION_MAX_FK_ORIENTATION_ERROR_RAD = 0.02
SINGLE_SOLUTION_MAX_ORIENTATION_ERROR_AT_TARGET_RAD = 0.20
SINGLE_SOLUTION_MAX_POSITION_ERROR_AT_TARGET_M = 0.04
TOOL_CONFIGS = {
    "screwdriver": {
        "grasp_offset": (0.063, 0.0, 0.005),
        "collision_center_offset": (0.063, 0.0, 0.009),
        "collision_half_extents": (0.063, 0.009, 0.009),
        "pregrasp_z_offset": 0.24,
        "label": "screwdriver",
    },
    "hammer": {
        # Grasp the handle, not the head. Mesh bounds are roughly
        # 0.300 x 0.162 x 0.040 m after scale.
        "collision_center_offset": (0.165, 0.020, 0.020),
        "collision_half_extents": (0.120, 0.015, 0.015),
        # URDF-derived closed-gripper collision geometry at q=1.20:
        # finger-tip midpoint ~= local (0, 0, -0.0159), flex-finger midpoint
        # ~= local (0, 0, +0.0038). Aim the handle centerline at the midpoint
        # of that simulated pinch region instead of the old open-pad estimate.
        # Live Gazebo measurements show the handle sits ~15-20 mm too high in the
        # gripper frame at the nominal grasp pose. Bias the target deeper so the
        # handle enters the closing region instead of hovering above it.
        "pad_center_offset_in_grasp_frame": (0.0, 0.0, -0.022),
        "preferred_grasp_orientation": (0.6830, 0.6830, -0.1830, -0.1830),
        "pregrasp_z_offset": 0.22,
        "label": "hammer handle",
    },
}
GRASP_CARTESIAN_WAYPOINTS = 4
POSE_ECHO_TIMEOUT_SEC = 3.0

def _load_moveit_config():
    pkg = get_package_share_directory("maira_moveit_config")
    with open(URDF_PATH) as f:
        urdf = f.read()
    with open(os.path.join(pkg, "config", "maira.srdf")) as f:
        srdf = f.read()
    with open(os.path.join(pkg, "config", "kinematics.yaml")) as f:
        kinematics = yaml.safe_load(f)
    with open(os.path.join(pkg, "config", "joint_limits.yaml")) as f:
        joint_limits = yaml.safe_load(f)
    with open(os.path.join(pkg, "config", "ompl_planning.yaml")) as f:
        ompl_config = yaml.safe_load(f)
    return {
        "robot_description": urdf,
        "robot_description_semantic": srdf,
        "robot_description_kinematics": kinematics,
        "robot_description_planning": joint_limits,
        "planning_pipelines": ompl_config.get(
            "planning_pipelines", {"pipeline_names": ["ompl"]}
        ),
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
                "default_planning_response_adapters/DisplayMotionPath",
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
        "move_group": {
            "trajectory_execution": {
                "allowed_start_tolerance": 0.5,
            },
        },
        "current_state_monitor": {
            "wait_for_current_state_on_start": False,
            "joint_state_qos": "sensor_data",
        },
        "moveit_controller_manager": "moveit_simple_controller_manager/MoveItSimpleControllerManager",
        "moveit_simple_controller_manager": {
            "controller_names": ["arm_controller"],
            "arm_controller": {
                "type": "FollowJointTrajectory",
                "action_ns": "follow_joint_trajectory",
                "default": True,
                "joints": [
                    "maira7M_joint1",
                    "maira7M_joint2",
                    "maira7M_joint3",
                    "maira7M_joint4",
                    "maira7M_joint5",
                    "maira7M_joint6",
                    "maira7M_joint7",
                ],
            },
        },
    }

class MoveItPickPlaceNode(Node):
    def __init__(self):
        super().__init__("moveit_pick_place")
        self.declare_parameter("target_tool", "hammer")
        self.declare_parameter("gripper_topic", "/rg6_reference_controller/commands")
        self.declare_parameter("update_attached_tool_pose", False)
        self.declare_parameter("demo_safe_attachment_fallback", True)
        self.declare_parameter("manual_start_gate", False)
        self.declare_parameter("point_reach_test_mode", False)
        self.declare_parameter("ik_fk_review_mode", False)
        self.declare_parameter("physics_grasp_mode", False)
        self.declare_parameter("world_name", "empty")

        tool_name = self.get_parameter("target_tool").value
        self.tool_name = str(tool_name)
        self.world_name = str(self.get_parameter("world_name").value)
        self.tool_config = TOOL_CONFIGS.get(tool_name, TOOL_CONFIGS["hammer"])
        self.joint_names = [
            "maira7M_joint1", "maira7M_joint2", "maira7M_joint3",
            "maira7M_joint4", "maira7M_joint5", "maira7M_joint6", "maira7M_joint7"
        ]

        self.gripper_pub = self.create_publisher(
            Float64MultiArray,
            self.get_parameter("gripper_topic").value,
            10
        )
        tool_pose_qos = QoSProfile(depth=1)
        tool_pose_qos.durability = DurabilityPolicy.TRANSIENT_LOCAL
        self.pose_sub = self.create_subscription(
            TFMessage,
            f"/model/{tool_name}/pose_static",
            lambda msg: self.pose_callback(msg, "model_pose_static"),
            tool_pose_qos
        )
        self.model_pose_sub = self.create_subscription(
            TFMessage,
            f"/model/{tool_name}/pose",
            lambda msg: self.pose_callback(msg, "model_pose"),
            10,
        )
        self.world_pose_sub = self.create_subscription(
            TFMessage,
            f"/world/{self.world_name}/pose/info",
            lambda msg: self.pose_callback(msg, "world_pose_info"),
            10,
        )
        self.joint_state_sub = self.create_subscription(
            JointState,
            "/joint_states",
            self.joint_state_callback,
            10
        )
        self.contact_sub = self.create_subscription(
            Contacts,
            f"/{tool_name}/contacts",
            self.contact_callback,
            10,
        )
        self.start_sub = self.create_subscription(
            Bool,
            "/maira_tool_handover/start_demo",
            self.start_callback,
            10,
        )
        self.arm_action = ActionClient(
            self,
            FollowJointTrajectory,
            "/arm_controller/follow_joint_trajectory",
        )
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self, spin_thread=False)

        self.tool_pose = None
        self.tool_orientation = None
        self.tool_pose_source = None
        self.tool_entity_name = None
        self.current_joint_positions = {}
        self.joint_state_received = False
        self.pregrasp_joints = None
        self.grasp_joints = None
        self.pregrasp_pose = None
        self.grasp_pose = None
        self.place_hover_joints = None
        self.place_release_joints = None
        self.place_target = None
        self.task_targets = {}
        self.vertical_grasp_candidates = []
        self.active_grasp_candidate = None
        self.latest_contacts = []
        self.latest_contact_time = 0.0
        self.last_gripper_command = None
        self.state = "WAIT_TOOL"
        self.moveit = None
        self.arm = None
        self.scene_monitor = None
        self.planning_frame = "world"
        self.platform_collision_objects_ready = False
        self.tool_attached = False
        self.demo_safe_attachment_active = False
        self.demo_safe_attachment_enabled = bool(
            self.get_parameter("demo_safe_attachment_fallback").value
        )
        self.demo_safe_handle_center_local = CAPTURE_ZONE_CENTER_LOCAL
        self.demo_safe_tool_orientation_local = (1.0, 0.0, 0.0, 0.0)
        self.tool_pose_service_name = None
        self.tool_pose_client = None
        self.attached_tool_name = tool_name
        self.place_release_pose = None
        self.place_hover_pose = None
        self.place_lower_pose = None
        self.lift_pose = None
        self.mini_lift_pose = None
        self.retreat_pose = None
        self.update_attached_tool_pose_enabled = bool(
            self.get_parameter("update_attached_tool_pose").value
        )
        self.current_attempt_index = 0
        self.capture_zone_hits = 0
        self.capture_zone_latched = False
        self.capture_zone_last_local_center = None
        self.capture_zone_latched_local_center = None
        self.approach_start_handle_center = None
        self.arm_command_count = 0
        self._last_joint_state_issue_log = 0.0
        self._stop_event = threading.Event()
        self._manual_start_event = threading.Event()
        self._sequence_started = False
        self.manual_start_gate = bool(self.get_parameter("manual_start_gate").value)
        self.point_reach_test_mode = bool(
            self.get_parameter("point_reach_test_mode").value
        )
        self.ik_fk_review_mode = bool(
            self.get_parameter("ik_fk_review_mode").value
        )
        self.physics_grasp_mode = bool(
            self.get_parameter("physics_grasp_mode").value
        )
        self.point_reach_results = []
        self.ik_review_results = []
        if self.point_reach_test_mode or self.ik_fk_review_mode:
            self.demo_safe_attachment_enabled = False
            self.get_logger().warn(
                "Diagnostic mode enabled: pick-place, gripper close, hammer contact, "
                "and fallback attachment are disabled."
            )
        if self.physics_grasp_mode:
            self.demo_safe_attachment_enabled = False
            self.update_attached_tool_pose_enabled = False
            self.get_logger().warn(
                "PHYSICS_GRASP_MODE enabled: fake_attach disabled, fallback_attach disabled, "
                "attached_tool_pose_update disabled, SetEntityPose carry disabled."
            )
        self.stage_timings = {}
        self.phase_reports = {}
        self.pose_plan = {}
        self.sequence_motion_start_time = None
        self.first_arm_command_time = None
        self._last_pose_refresh_attempt = 0.0

        if MOVEIT_AVAILABLE:
            try:
                config = _load_moveit_config()
                os.environ.setdefault("ROS_DOMAIN_ID", "0")
                self.moveit = MoveItPy(
                    node_name="moveit_py_internal",
                    config_dict=config,
                    launch_params_filepaths=[],
                )
                self.arm = self.moveit.get_planning_component("arm")
                self.scene_monitor = self.moveit.get_planning_scene_monitor()
                self.plan_params = PlanRequestParameters(self.moveit, "arm")
                self.plan_params.planning_pipeline = "ompl"
                self.plan_params.planner_id = "RRTConnectkConfigDefault"
                self.plan_params.planning_time = PLANNING_TIME_SEC
                self.plan_params.planning_attempts = 3
                self.plan_params.max_velocity_scaling_factor = VELOCITY_SCALE
                self.plan_params.max_acceleration_scaling_factor = ACCELERATION_SCALE
                self.get_logger().info("MoveItPy initialized successfully")
            except Exception as e:
                self.get_logger().error(f"MoveItPy init failed: {e}")
                self.moveit = None
        else:
            self.get_logger().error("moveit Python package not available")

        self.attach_timer = self.create_timer(
            ATTACHED_TOOL_UPDATE_PERIOD_SEC, self.update_attached_tool_pose
        )
        self.worker = threading.Thread(target=self.run_sequence, daemon=True)
        self.worker.start()
        self.get_logger().info(f"Node started. Waiting for {tool_name}...")
        if self.manual_start_gate:
            self.get_logger().info(
                "Visual verification mode enabled. Motion will wait for "
                "/maira_tool_handover/start_demo std_msgs/Bool data=true."
            )

    def pose_callback(self, msg: TFMessage, source_label="unknown"):
        candidates = {
            self.tool_name,
            f"{self.tool_name}::link",
            f"{self.world_name}/{self.tool_name}",
            f"{self.world_name}::{self.tool_name}",
        }
        for transform in msg.transforms:
            child = str(transform.child_frame_id)
            if child in candidates or child.endswith(f"::{self.tool_name}") or child.endswith(f"/{self.tool_name}"):
                self.tool_pose = transform.transform.translation
                self.tool_orientation = transform.transform.rotation
                self.tool_pose_source = source_label
                self.tool_entity_name = child
                return

    def joint_state_callback(self, msg: JointState):
        invalid_positions = []
        for name, pos in zip(msg.name, msg.position):
            if not math.isfinite(float(pos)):
                invalid_positions.append(name)
                continue
            self.current_joint_positions[name] = float(pos)
        if invalid_positions:
            now = time.monotonic()
            if now - self._last_joint_state_issue_log > 1.0:
                self.get_logger().warn(
                    f"Ignoring non-finite joint positions from /joint_states: {invalid_positions}"
                )
                self._last_joint_state_issue_log = now
        self.joint_state_received = self.has_valid_arm_joint_feedback()

    def contact_callback(self, msg: Contacts):
        self.latest_contacts = list(msg.contacts)
        self.latest_contact_time = time.monotonic()

    def try_refresh_tool_pose_from_ros_topic(self):
        if self.tool_pose is not None:
            return True
        now = time.monotonic()
        if now - self._last_pose_refresh_attempt < 1.5:
            return False
        self._last_pose_refresh_attempt = now
        topic = f"/model/{self.tool_name}/pose_static"
        try:
            result = subprocess.run(
                ["timeout", str(int(POSE_ECHO_TIMEOUT_SEC)), "ros2", "topic", "echo", topic, "--once"],
                check=False,
                capture_output=True,
                text=True,
                timeout=POSE_ECHO_TIMEOUT_SEC + 1.0,
            )
        except Exception as exc:
            self.get_logger().warn(f"Tool pose refresh via {topic} failed: {exc}")
            return False
        if result.returncode != 0 or not result.stdout:
            return False
        text = result.stdout
        pattern = re.compile(
            rf"child_frame_id:\s+{re.escape(self.tool_name)}\s+.*?translation:\s+"
            r"x:\s+([\-0-9.eE]+)\s+y:\s+([\-0-9.eE]+)\s+z:\s+([\-0-9.eE]+)\s+"
            r"rotation:\s+x:\s+([\-0-9.eE]+)\s+y:\s+([\-0-9.eE]+)\s+z:\s+([\-0-9.eE]+)\s+w:\s+([\-0-9.eE]+)",
            re.S,
        )
        match = pattern.search(text)
        if not match:
            return False
        values = [float(group) for group in match.groups()]
        pose = type("ToolTranslation", (), {})()
        pose.x, pose.y, pose.z = values[0], values[1], values[2]
        orientation = type("ToolRotation", (), {})()
        orientation.x, orientation.y, orientation.z, orientation.w = values[3], values[4], values[5], values[6]
        self.tool_pose = pose
        self.tool_orientation = orientation
        self.tool_pose_source = "ros_topic_echo_fallback"
        self.tool_entity_name = self.tool_name
        self.get_logger().info(
            f"Recovered {self.tool_name} pose via ROS topic fallback: "
            f"x={pose.x:.3f} y={pose.y:.3f} z={pose.z:.3f}"
        )
        return True

    def start_callback(self, msg: Bool):
        if msg.data:
            self._manual_start_event.set()
            self.get_logger().info("Manual start trigger received; demo motion may begin.")

    def publish_gripper(self, val):
        msg = Float64MultiArray()
        msg.data = [float(val)] * GRIPPER_COMMAND_JOINT_COUNT
        self.last_gripper_command = float(val)
        self.gripper_pub.publish(msg)

    def stop(self):
        self._stop_event.set()
        if hasattr(self, "worker") and self.worker.is_alive():
            self.worker.join(timeout=2.0)

    def wait_for_feedback_ready(self, timeout_sec=JOINT_FEEDBACK_TIMEOUT_SEC):
        deadline = time.monotonic() + timeout_sec
        while not self._stop_event.is_set() and time.monotonic() < deadline:
            if self.has_valid_arm_joint_feedback():
                return True
            time.sleep(0.05)
        missing = [
            name for name in self.joint_names
            if (
                name not in self.current_joint_positions
                or not math.isfinite(float(self.current_joint_positions[name]))
            )
        ]
        self.get_logger().error(
            f"Timed out waiting for complete /joint_states feedback; missing={missing}"
        )
        return False

    def wait_for_future(self, future, timeout_sec, description):
        deadline = time.monotonic() + timeout_sec
        while not self._stop_event.is_set() and time.monotonic() < deadline:
            if future.done():
                return future.result()
            time.sleep(0.02)
        self.get_logger().error(f"Timed out waiting for {description}")
        return None

    def measured_joint_error(self, joint_positions):
        errors = {}
        for idx, name in enumerate(self.joint_names):
            current = self.current_joint_positions.get(name)
            if current is None:
                errors[name] = float("inf")
            else:
                errors[name] = float(joint_positions[idx]) - float(current)
        max_error = max(abs(value) for value in errors.values())
        return max_error, errors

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

    def measured_task_error(self, target_pose, link_name=GRASP_TIP_LINK):
        current_pose = self.get_link_pose(link_name)
        if current_pose is None or target_pose is None:
            return float("inf"), float("inf"), None
        dx = float(target_pose.position.x) - float(current_pose.position.x)
        dy = float(target_pose.position.y) - float(current_pose.position.y)
        dz = float(target_pose.position.z) - float(current_pose.position.z)
        position_error = math.sqrt(dx * dx + dy * dy + dz * dz)
        orientation_error = self.quaternion_angular_error(current_pose, target_pose)
        return position_error, orientation_error, current_pose

    def pose_error(self, current_pose, target_pose):
        if current_pose is None or target_pose is None:
            return float("inf"), float("inf")
        dx = float(target_pose.position.x) - float(current_pose.position.x)
        dy = float(target_pose.position.y) - float(current_pose.position.y)
        dz = float(target_pose.position.z) - float(current_pose.position.z)
        position_error = math.sqrt(dx * dx + dy * dy + dz * dz)
        orientation_error = self.quaternion_angular_error(current_pose, target_pose)
        return position_error, orientation_error

    def current_arm_positions(self):
        return [
            self.current_joint_positions.get(name, 0.0)
            for name in self.joint_names
        ]

    def current_rg6_pose(self):
        return self.get_link_pose(GRASP_TIP_LINK)

    def pose_to_text(self, pose):
        if pose is None:
            return "unavailable"
        return (
            f"({pose.position.x:.3f}, {pose.position.y:.3f}, {pose.position.z:.3f}; "
            f"{pose.orientation.w:.4f}, {pose.orientation.x:.4f}, "
            f"{pose.orientation.y:.4f}, {pose.orientation.z:.4f})"
        )

    def joints_to_text(self, joints):
        return "[" + ", ".join(f"{float(value):.3f}" for value in joints) + "]"

    def pose_from_translation_rotation(self, translation, rotation):
        pose = Pose()
        pose.position.x = float(translation.x)
        pose.position.y = float(translation.y)
        pose.position.z = float(translation.z)
        pose.orientation.x = float(rotation.x)
        pose.orientation.y = float(rotation.y)
        pose.orientation.z = float(rotation.z)
        pose.orientation.w = float(rotation.w)
        return pose

    def log_phase_result(self, label, result):
        if not result:
            return
        self.phase_reports[label] = result
        selected = result.get("selected_joints")
        self.get_logger().info(
            f"MOTION_PHASE_RESULT label={label} target_pose={self.pose_to_text(result.get('target_pose'))} "
            f"selected_joints={self.joints_to_text(selected) if selected else 'unavailable'} "
            f"fk_precheck_position_error={result.get('fk_precheck_position_error', float('inf')):.4f} "
            f"fk_precheck_orientation_error={result.get('fk_precheck_orientation_error', float('inf')):.4f} "
            f"total_joint_travel={result.get('total_joint_travel', float('inf')):.4f} "
            f"max_joint_delta={result.get('max_joint_delta', float('inf')):.4f} "
            f"plan_success={result.get('plan_success')} execution_success={result.get('execution_success')} "
            f"final_tf_position_error={result.get('final_tf_position_error', float('inf')):.4f} "
            f"final_tf_orientation_error={result.get('final_tf_orientation_error', float('inf')):.4f} "
            f"planner_id={result.get('planner_id')} planning_pipeline={result.get('planning_pipeline')}"
        )

    def has_valid_arm_joint_feedback(self):
        return all(
            name in self.current_joint_positions
            and math.isfinite(float(self.current_joint_positions[name]))
            for name in self.joint_names
        )

    def max_joint_error_to_target(self, joint_positions):
        max_error, _errors = self.measured_joint_error(joint_positions)
        return float(max_error)

    def log_arm_command(self, description, target_positions, duration_sec, command_kind):
        self.arm_command_count += 1
        if self.first_arm_command_time is None and self.sequence_motion_start_time is not None:
            self.first_arm_command_time = time.monotonic()
        self.get_logger().info(
            f"Arm command #{self.arm_command_count}: stage={self.state} "
            f"kind={command_kind} description={description} "
            f"duration={duration_sec:.2f}s "
            f"target_joints={[round(float(value), 3) for value in target_positions]}"
        )

    def angular_distance(self, a, b):
        return math.atan2(math.sin(a - b), math.cos(a - b))

    def _quat_multiply(self, first, second):
        aw, ax, ay, az = first
        bw, bx, by, bz = second
        return (
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        )

    def _normalize_wxyz(self, quat):
        norm = math.sqrt(sum(value * value for value in quat))
        if norm <= 1.0e-9:
            return quat
        return tuple(value / norm for value in quat)

    def _roll_about_local_z(self, quat, roll_rad):
        half = 0.5 * roll_rad
        local_z_roll = (math.cos(half), 0.0, 0.0, math.sin(half))
        return self._normalize_wxyz(self._quat_multiply(quat, local_z_roll))

    def _world_down_grasp_orientation(self):
        # rg6_grasp_frame local +Z is the gripper approach axis. This base
        # orientation maps that axis to world -Z; roll variants preserve it.
        return (0.0, 1.0, 0.0, 0.0)

    def _rotate_vector_wxyz(self, quat, vector):
        qw, qx, qy, qz = self._normalize_wxyz(quat)
        vx, vy, vz = vector
        # Rotation matrix for quaternion stored as (w, x, y, z).
        return (
            (1.0 - 2.0 * (qy * qy + qz * qz)) * vx
            + 2.0 * (qx * qy - qz * qw) * vy
            + 2.0 * (qx * qz + qy * qw) * vz,
            2.0 * (qx * qy + qz * qw) * vx
            + (1.0 - 2.0 * (qx * qx + qz * qz)) * vy
            + 2.0 * (qy * qz - qx * qw) * vz,
            2.0 * (qx * qz - qy * qw) * vx
            + 2.0 * (qy * qz + qx * qw) * vy
            + (1.0 - 2.0 * (qx * qx + qy * qy)) * vz,
        )

    def _quat_conjugate(self, quat):
        qw, qx, qy, qz = self._normalize_wxyz(quat)
        return (qw, -qx, -qy, -qz)

    def approach_axis_world(self, orientation):
        return self._rotate_vector_wxyz(orientation, GRASP_APPROACH_AXIS_LOCAL)

    def closing_axis_world(self, orientation):
        return self._rotate_vector_wxyz(orientation, GRIPPER_CLOSING_AXIS_LOCAL)

    def _vector_angle_deg(self, first, second):
        first_norm = math.sqrt(sum(value * value for value in first))
        second_norm = math.sqrt(sum(value * value for value in second))
        if first_norm <= 1.0e-9 or second_norm <= 1.0e-9:
            return 180.0
        dot = sum(a * b for a, b in zip(first, second)) / (first_norm * second_norm)
        dot = max(-1.0, min(1.0, dot))
        return math.degrees(math.acos(dot))

    def hammer_shaft_axis_world(self):
        if self.tool_orientation is None:
            return HAMMER_SHAFT_AXIS_LOCAL
        quat = (
            float(self.tool_orientation.w),
            float(self.tool_orientation.x),
            float(self.tool_orientation.y),
            float(self.tool_orientation.z),
        )
        return self._rotate_vector_wxyz(quat, HAMMER_SHAFT_AXIS_LOCAL)

    def approach_axis_deviation_deg(self, orientation):
        axis = self.approach_axis_world(orientation)
        return self._vector_angle_deg(axis, WORLD_DOWN_AXIS)

    def calibrated_grasp_frame_target(self, orientation):
        center = self.tool_collision_center()
        if center is None:
            return None
        pad_offset = self.tool_config.get("pad_center_offset_in_grasp_frame")
        if pad_offset is None:
            return center
        world_pad_offset = self._rotate_vector_wxyz(orientation, pad_offset)
        return (
            center[0] - world_pad_offset[0],
            center[1] - world_pad_offset[1],
            center[2] - world_pad_offset[2],
        )

    def reset_capture_zone_state(self):
        self.capture_zone_hits = 0
        self.capture_zone_latched = False
        self.capture_zone_last_local_center = None
        self.capture_zone_latched_local_center = None

    def hammer_handle_center_in_gripper_frame(self):
        center = self.tool_collision_center()
        grasp_pose = self.get_link_pose(GRASP_TIP_LINK)
        if center is None or grasp_pose is None:
            return None
        grasp_position = (
            float(grasp_pose.position.x),
            float(grasp_pose.position.y),
            float(grasp_pose.position.z),
        )
        grasp_orientation = (
            float(grasp_pose.orientation.w),
            float(grasp_pose.orientation.x),
            float(grasp_pose.orientation.y),
            float(grasp_pose.orientation.z),
        )
        world_delta = (
            center[0] - grasp_position[0],
            center[1] - grasp_position[1],
            center[2] - grasp_position[2],
        )
        return self._rotate_vector_wxyz(self._quat_conjugate(grasp_orientation), world_delta)

    def capture_zone_status(self):
        local_center = self.hammer_handle_center_in_gripper_frame()
        if local_center is None:
            return None
        handle_half_extents = self.tool_config.get("collision_half_extents", (0.0, 0.0, 0.0))
        expanded_half_extents = (
            max(CAPTURE_ZONE_SHAFT_AXIS_HALF_EXTENT_M, CAPTURE_ZONE_HALF_EXTENTS_LOCAL[0]),
            CAPTURE_ZONE_CLOSING_AXIS_HALF_EXTENT_M + handle_half_extents[1],
            CAPTURE_ZONE_HALF_EXTENTS_LOCAL[2] + handle_half_extents[2],
        )
        inside = all(
            abs(local_center[idx] - CAPTURE_ZONE_CENTER_LOCAL[idx]) <= expanded_half_extents[idx]
            for idx in range(3)
        )
        finger_links = [
            "rg6_finger_1_finger_tip",
            "rg6_finger_1_flex_finger",
            "rg6_finger_2_finger_tip",
            "rg6_finger_2_flex_finger",
        ]
        min_finger_to_handle_distance = float("inf")
        center_world = self.tool_collision_center()
        if center_world is not None:
            for link_name in finger_links:
                pose = self.get_link_pose(link_name)
                if pose is None:
                    continue
                dist = math.sqrt(
                    (float(pose.position.x) - center_world[0]) ** 2
                    + (float(pose.position.y) - center_world[1]) ** 2
                    + (float(pose.position.z) - center_world[2]) ** 2
                )
                min_finger_to_handle_distance = min(min_finger_to_handle_distance, dist)
        if math.isinf(min_finger_to_handle_distance):
            min_finger_to_handle_distance = float("inf")
        return {
            "local_center": local_center,
            "zone_center": CAPTURE_ZONE_CENTER_LOCAL,
            "zone_half_extents": CAPTURE_ZONE_HALF_EXTENTS_LOCAL,
            "expanded_half_extents": expanded_half_extents,
            "inside": inside,
            "min_finger_to_handle_distance": min_finger_to_handle_distance,
            "z_error": abs(local_center[2] - CAPTURE_ZONE_CENTER_LOCAL[2]),
        }

    def pre_close_hammer_displacement(self):
        if self.approach_start_handle_center is None:
            return 0.0
        current_center = self.tool_collision_center()
        if current_center is None:
            return float("inf")
        return math.sqrt(
            (current_center[0] - self.approach_start_handle_center[0]) ** 2
            + (current_center[1] - self.approach_start_handle_center[1]) ** 2
            + (current_center[2] - self.approach_start_handle_center[2]) ** 2
        )

    def wait_for_capture_confirmation(self, description):
        self.capture_zone_hits = 0
        self.capture_zone_last_local_center = None
        deadline = time.monotonic() + (
            CAPTURE_ZONE_DWELL_SAMPLES * CAPTURE_ZONE_SAMPLE_PERIOD_SEC * 3.0
        )
        while not self._stop_event.is_set() and time.monotonic() < deadline:
            status = self.capture_zone_status()
            if status is None:
                self.capture_zone_hits = 0
                self.capture_zone_last_local_center = None
                time.sleep(CAPTURE_ZONE_SAMPLE_PERIOD_SEC)
                continue
            local_center = status["local_center"]
            drift_ok = True
            if self.capture_zone_last_local_center is not None:
                drift = math.sqrt(
                    sum(
                        (local_center[idx] - self.capture_zone_last_local_center[idx]) ** 2
                        for idx in range(3)
                    )
                )
                drift_ok = drift <= CAPTURE_ZONE_MAX_CENTER_DRIFT_M
            normal_capture_sample = (
                status["inside"]
                and drift_ok
                and status["z_error"] <= CAPTURE_ZONE_NORMAL_Z_ERROR_M
            )
            if normal_capture_sample:
                self.capture_zone_hits += 1
            else:
                self.capture_zone_hits = 0
            self.capture_zone_last_local_center = local_center
            strong_capture = (
                status["inside"]
                and status["z_error"] <= CAPTURE_ZONE_STRONG_Z_ERROR_M
                and status["min_finger_to_handle_distance"] <= CAPTURE_ZONE_STRONG_DISTANCE_M
            )
            self.get_logger().info(
                f"{description} capture check: local_center="
                f"({local_center[0]:.4f}, {local_center[1]:.4f}, {local_center[2]:.4f}), "
                f"zone_center={tuple(round(v, 4) for v in CAPTURE_ZONE_CENTER_LOCAL)}, "
                f"expanded_half_extents={tuple(round(v, 4) for v in status['expanded_half_extents'])}, "
                f"inside={status['inside']}, drift_ok={drift_ok}, "
                f"z_error={status['z_error']:.4f}, "
                f"normal_capture_sample={normal_capture_sample}, "
                f"hits={self.capture_zone_hits}/{CAPTURE_ZONE_DWELL_SAMPLES}, "
                f"strong_capture={strong_capture}, "
                f"min_finger_to_handle_distance={status['min_finger_to_handle_distance']:.4f}"
            )
            if strong_capture or self.capture_zone_hits >= CAPTURE_ZONE_DWELL_SAMPLES:
                self.capture_zone_latched = True
                self.capture_zone_latched_local_center = local_center
                reason = "strong capture" if strong_capture else "dwell capture"
                self.get_logger().info(
                    f"{description} capture latched by {reason}: local_center="
                    f"({local_center[0]:.4f}, {local_center[1]:.4f}, {local_center[2]:.4f}), "
                    f"min_finger_to_handle_distance={status['min_finger_to_handle_distance']:.4f}, "
                    f"z_error={status['z_error']:.4f}"
                )
                return True
            time.sleep(CAPTURE_ZONE_SAMPLE_PERIOD_SEC)
        return False

    def hold_current_arm_pose(self, description, hold_sec=CAPTURE_ZONE_HOLD_BEFORE_CLOSE_SEC):
        hold_joints = self.current_arm_positions()
        self.get_logger().info(
            f"Passive hold at current arm pose for {description}; no corrective arm "
            f"goal will be sent. joints={[round(value, 3) for value in hold_joints]}"
        )
        if hold_sec > 0.0:
            time.sleep(hold_sec)
        return True

    def vertical_grasp_orientation_candidates(self):
        candidates = []
        seen = set()
        base = self._world_down_grasp_orientation()
        for roll_deg in VERTICAL_GRASP_ROLL_DEGREES:
            orientation = self._roll_about_local_z(base, math.radians(roll_deg))
            approach_axis = self.approach_axis_world(orientation)
            deviation_deg = self.approach_axis_deviation_deg(orientation)
            if deviation_deg > VERTICAL_APPROACH_MAX_DEVIATION_DEG:
                self.get_logger().warn(
                    f"Rejected non-vertical grasp candidate roll={roll_deg} deg: "
                    f"approach_axis=({approach_axis[0]:.3f}, {approach_axis[1]:.3f}, "
                    f"{approach_axis[2]:.3f}) deviates {deviation_deg:.2f} deg from world -Z"
                )
                continue
            key = tuple(round(value, 4) for value in orientation)
            if key in seen:
                continue
            seen.add(key)
            candidates.append(
                (f"vdown_{roll_deg:+d}", orientation, roll_deg, deviation_deg, approach_axis)
            )
        return candidates

    def orientation_candidates(self, label):
        base_orientations = [
            (0.7071, 0.7071, 0.0, 0.0),
            (0.6830, 0.6830, 0.1830, 0.1830),
            (0.6830, 0.6830, -0.1830, -0.1830),
            (0.5, 0.5, 0.5, 0.5),
            (0.5, 0.5, -0.5, -0.5),
        ]
        if label != "grasp":
            return base_orientations
        if self.tool_config.get("preferred_grasp_orientation") is not None:
            return [
                orientation
                for _cid, orientation, _roll, _deviation, _axis
                in self.vertical_grasp_orientation_candidates()
            ]

        # Roll variants let the wrist rotate the RG6 about its approach axis
        # without forcing larger base/shoulder changes for the same target point.
        roll_angles = [
            math.radians(angle)
            for angle in (-135, -90, -45, 0, 45, 90, 135, 180)
        ]
        candidates = []
        seen = set()
        for base in base_orientations:
            for roll in roll_angles:
                rolled = self._roll_about_local_z(base, roll)
                key = tuple(round(value, 4) for value in rolled)
                if key in seen:
                    continue
                seen.add(key)
                candidates.append(rolled)
        return candidates

    def joint_distance_cost(self, joints, reference):
        weights = [2.5, 1.8, 1.2, 1.0, 0.8, 0.8, 0.5]
        cost = 0.0
        for idx, (joint, ref) in enumerate(zip(joints, reference)):
            delta = self.angular_distance(float(joint), float(ref))
            cost += weights[idx] * delta * delta
        return cost

    def grasp_alignment_cost(self, joints, reference):
        upstream_weights = [3.0, 2.3, 1.8, 1.5, 1.2, 1.0]
        upstream_cost = 0.0
        for idx, weight in enumerate(upstream_weights):
            delta = self.angular_distance(float(joints[idx]), float(reference[idx]))
            upstream_cost += weight * delta * delta

        joint7_delta = abs(self.angular_distance(float(joints[6]), float(reference[6])))
        wrist_cost = 0.04 * joint7_delta * joint7_delta
        wrist_reward = 0.25 * min(joint7_delta, 0.8)
        excessive_wrist_penalty = 0.0
        if joint7_delta > 1.4:
            excessive_wrist_penalty = 2.0 * (joint7_delta - 1.4) ** 2

        return upstream_cost + wrist_cost + excessive_wrist_penalty - wrist_reward

    def posture_penalty(self, joints, link4_x):
        penalty = 0.0
        joint1 = abs(float(joints[0]))
        joint2 = abs(float(joints[1]))
        joint4 = abs(float(joints[3]))
        if joint1 > 1.8:
            penalty += 8.0 * (joint1 - 1.8) ** 2
        if joint2 > 1.75:
            penalty += 4.0 * (joint2 - 1.75) ** 2
        if joint4 > 1.85:
            penalty += 6.0 * (joint4 - 1.85) ** 2
        if link4_x < 0.30:
            penalty += 12.0 * (0.30 - link4_x) ** 2
        return penalty

    def link_x_for_joints(self, joints, link_name="maira7M_link4"):
        robot_model = self.moveit.get_robot_model()
        state = RobotState(robot_model)
        state.set_joint_group_positions("arm", joints)
        state.update()
        transform = state.get_global_link_transform(link_name)
        return float(transform[0, 3])

    def make_task_pose(self, x, y, z, orientation):
        qw, qx, qy, qz = orientation
        pose = Pose()
        pose.position.x = float(x)
        pose.position.y = float(y)
        pose.position.z = float(z)
        pose.orientation.w = float(qw)
        pose.orientation.x = float(qx)
        pose.orientation.y = float(qy)
        pose.orientation.z = float(qz)
        return pose

    def make_box_collision_object(self, object_id, pose_xyz, size_xyz):
        padded_size = tuple(
            float(size_xyz[idx]) + float(PLATFORM_COLLISION_PADDING[idx])
            for idx in range(3)
        )
        obj = CollisionObject()
        obj.header.frame_id = self.planning_frame
        obj.id = object_id
        primitive = SolidPrimitive()
        primitive.type = SolidPrimitive.BOX
        primitive.dimensions = list(padded_size)
        pose = Pose()
        pose.position.x = float(pose_xyz[0])
        pose.position.y = float(pose_xyz[1])
        pose.position.z = float(pose_xyz[2])
        pose.orientation.w = 1.0
        obj.primitives.append(primitive)
        obj.primitive_poses.append(pose)
        obj.operation = CollisionObject.ADD
        return obj, padded_size

    def add_platform_collision_objects(self):
        if self.platform_collision_objects_ready:
            return True
        if self.scene_monitor is None:
            self.get_logger().error("No planning scene monitor available")
            return False
        try:
            with self.scene_monitor.read_only() as scene:
                self.planning_frame = scene.planning_frame
        except Exception as exc:
            self.get_logger().warn(
                f"Could not query planning frame from planning scene; using {self.planning_frame}: {exc}"
            )

        accepted = []
        for object_id, (pose_xyz, size_xyz) in PLATFORM_COLLISION_OBJECTS.items():
            obj, padded_size = self.make_box_collision_object(object_id, pose_xyz, size_xyz)
            try:
                self.scene_monitor.process_collision_object(obj)
                accepted.append(object_id)
                self.get_logger().info(
                    f"MoveIt collision object added: id={object_id}, frame={self.planning_frame}, "
                    f"pose=({pose_xyz[0]:.3f}, {pose_xyz[1]:.3f}, {pose_xyz[2]:.3f}), "
                    f"gazebo_size={size_xyz}, padded_size={tuple(round(v, 3) for v in padded_size)}"
                )
            except Exception as exc:
                self.get_logger().error(
                    f"Failed to add MoveIt collision object {object_id}: {exc}"
                )
                return False
        self.platform_collision_objects_ready = len(accepted) == len(PLATFORM_COLLISION_OBJECTS)
        return self.platform_collision_objects_ready

    def _finite_pose(self, pose):
        values = (
            pose.position.x,
            pose.position.y,
            pose.position.z,
            pose.orientation.x,
            pose.orientation.y,
            pose.orientation.z,
            pose.orientation.w,
        )
        return all(math.isfinite(float(value)) for value in values)

    def trajectory_collision_free(self, robot_trajectory, description):
        if self.scene_monitor is None:
            self.get_logger().warn(
                f"Cannot validate collision-free trajectory for {description}: no planning scene monitor"
            )
            return False
        try:
            invalid_index = []
            with self.scene_monitor.read_only() as scene:
                valid = scene.is_path_valid(robot_trajectory, "arm", True, invalid_index)
            self.get_logger().info(
                f"MoveIt path collision check for {description}: collision_free={valid}, "
                f"invalid_index={invalid_index}"
            )
            return bool(valid)
        except TypeError:
            try:
                with self.scene_monitor.read_only() as scene:
                    valid = scene.is_path_valid(robot_trajectory, "arm", True)
                self.get_logger().info(
                    f"MoveIt path collision check for {description}: collision_free={valid}"
                )
                return bool(valid)
            except Exception as exc:
                self.get_logger().warn(
                    f"MoveIt path collision check unavailable for {description}: {exc}"
                )
                return False
        except Exception as exc:
            self.get_logger().warn(
                f"MoveIt path collision check failed for {description}: {exc}"
            )
            return False

    def arm_state_colliding(self, joints, description):
        if not self.platform_collision_objects_ready or self.scene_monitor is None:
            return False
        try:
            state = self.robot_state_for_joints(joints)
            with self.scene_monitor.read_only() as scene:
                colliding = scene.is_state_colliding(state, "arm", False)
            if colliding:
                self.get_logger().info(
                    f"Rejected IK candidate for {description}: arm state collides "
                    "with planning-scene objects"
                )
            return bool(colliding)
        except Exception as exc:
            self.get_logger().warn(
                f"Could not collision-check IK candidate for {description}: {exc}"
            )
            return False

    def joint_travel_metrics(self, joints, reference):
        deltas = [
            self.angular_distance(float(joint), float(ref))
            for joint, ref in zip(joints, reference)
        ]
        abs_deltas = [abs(delta) for delta in deltas]
        total_joint_travel = sum(abs_deltas)
        max_joint_delta = max(abs_deltas) if abs_deltas else 0.0
        return deltas, total_joint_travel, max_joint_delta

    def awkward_posture_metric(self, joints):
        joint1 = abs(float(joints[0]))
        joint2 = abs(float(joints[1]))
        joint4 = abs(float(joints[3]))
        joint6 = abs(float(joints[5]))
        joint7 = abs(float(joints[6]))
        return (
            0.8 * max(0.0, joint1 - 1.4)
            + 0.8 * max(0.0, joint2 - 1.6)
            + 0.7 * max(0.0, joint4 - 1.7)
            + 0.4 * max(0.0, joint6 - 2.3)
            + 0.3 * max(0.0, joint7 - 2.5)
        )

    def path_complexity_metric(self, deltas):
        abs_deltas = [abs(value) for value in deltas]
        if not abs_deltas:
            return 0.0
        return sum(value * value for value in abs_deltas)

    def target_context_frames(self, target_pose):
        return {
            "target_pose_frame": self.planning_frame,
            "planning_frame": self.planning_frame,
            "ik_tip_link": GRASP_TIP_LINK,
            "fk_link": GRASP_TIP_LINK,
            "validation_tf_frame": self.planning_frame,
            "current_rg6_grasp_frame_pose": self.pose_to_text(self.current_rg6_pose()),
            "target_pose": self.pose_to_text(target_pose),
        }

    def log_target_frame_context(self, label, target_pose, selected_fk_pose=None, final_tf_pose=None):
        context = self.target_context_frames(target_pose)
        message = (
            f"{label} frame audit: target_pose_frame={context['target_pose_frame']}, "
            f"planning_frame={context['planning_frame']}, ik_tip_link={context['ik_tip_link']}, "
            f"fk_link={context['fk_link']}, validation_tf_frame={context['validation_tf_frame']}, "
            f"target_pose={context['target_pose']}, "
            f"current_rg6_grasp_frame_pose={context['current_rg6_grasp_frame_pose']}"
        )
        if selected_fk_pose is not None:
            message += f", selected_fk_pose={self.pose_to_text(selected_fk_pose)}"
        if final_tf_pose is not None:
            message += f", final_measured_tf_pose={self.pose_to_text(final_tf_pose)}"
        self.get_logger().info(message)

    def apply_grasp_candidate(self, candidate):
        self.active_grasp_candidate = candidate
        self.pregrasp_joints = candidate["pregrasp_joints"]
        self.grasp_joints = candidate["grasp_joints"]
        self.pregrasp_pose = candidate["pregrasp_pose"]
        self.grasp_pose = candidate["grasp_pose"]
        self.task_targets["pregrasp"] = {
            "pose": candidate["pregrasp_pose"],
            "tip_link": GRASP_TIP_LINK,
            "orientation_idx": candidate["candidate_id"],
            "orientation": candidate["orientation"],
        }
        self.task_targets["grasp"] = {
            "pose": candidate["grasp_pose"],
            "tip_link": GRASP_TIP_LINK,
            "orientation_idx": candidate["candidate_id"],
            "orientation": candidate["orientation"],
        }

    def trajectory_duration_sec(self, trajectory):
        if not trajectory.points:
            return 0.0
        final_time = trajectory.points[-1].time_from_start
        return float(final_time.sec) + float(final_time.nanosec) / 1.0e9

    def scale_trajectory_timing(self, trajectory, scale):
        scaled = deepcopy(trajectory)
        for point in scaled.points:
            seconds = (
                float(point.time_from_start.sec)
                + float(point.time_from_start.nanosec) / 1.0e9
            ) * scale
            point.time_from_start = Duration(
                sec=int(seconds),
                nanosec=int((seconds % 1.0) * 1e9),
            )
        return scaled

    def wait_until_joint_target_reached(
        self,
        joint_positions,
        description,
        timeout_sec,
        tolerance=JOINT_REACHED_TOLERANCE_RAD,
        task_target_pose=None,
    ):
        deadline = time.monotonic() + timeout_sec
        stable_samples = 0
        required_stable_samples = 1 if self.manual_start_gate else JOINT_REACHED_STABLE_SAMPLES
        best_error = float("inf")
        best_errors = {}
        best_task_position_error = float("inf")
        best_task_orientation_error = float("inf")
        task_required = task_target_pose is not None
        while not self._stop_event.is_set() and time.monotonic() < deadline:
            if not self.joint_state_received:
                time.sleep(0.05)
                continue
            max_error, errors = self.measured_joint_error(joint_positions)
            task_position_error = 0.0
            task_orientation_error = 0.0
            task_reached = True
            if task_required:
                task_position_error, task_orientation_error, _pose = self.measured_task_error(
                    task_target_pose
                )
                task_reached = (
                    task_position_error <= TASK_POSITION_TOLERANCE_M
                    and task_orientation_error <= TASK_ORIENTATION_TOLERANCE_RAD
                )
                if task_position_error < best_task_position_error:
                    best_task_position_error = task_position_error
                    best_task_orientation_error = task_orientation_error
            if max_error < best_error:
                best_error = max_error
                best_errors = errors
            if max_error <= tolerance and task_reached:
                stable_samples += 1
                if stable_samples >= required_stable_samples:
                    if task_required:
                        self.get_logger().info(
                            f"Reached {description}: max_joint_error={max_error:.4f} rad, "
                            f"{GRASP_TIP_LINK}_position_error={task_position_error:.4f} m, "
                            f"{GRASP_TIP_LINK}_orientation_error={task_orientation_error:.4f} rad"
                        )
                    else:
                        self.get_logger().info(
                            f"Reached {description}: max_joint_error={max_error:.4f} rad"
                        )
                    return True
            else:
                stable_samples = 0
            time.sleep(0.1)

        rounded = {
            name: round(error, 4)
            for name, error in best_errors.items()
            if name in self.joint_names
        }
        if task_required:
            joint_ok = best_error <= tolerance
            task_ok = (
                best_task_position_error <= TASK_POSITION_TOLERANCE_M
                and best_task_orientation_error <= TASK_ORIENTATION_TOLERANCE_RAD
            )
            self.get_logger().error(
                f"Target not reached for {description}: best_max_joint_error="
                f"{best_error:.4f} rad, joint_tolerance={tolerance:.4f} rad, "
                f"best_{GRASP_TIP_LINK}_position_error={best_task_position_error:.4f} m, "
                f"position_tolerance={TASK_POSITION_TOLERANCE_M:.4f} m, "
                f"best_{GRASP_TIP_LINK}_orientation_error={best_task_orientation_error:.4f} rad, "
                f"orientation_tolerance={TASK_ORIENTATION_TOLERANCE_RAD:.4f} rad, "
                f"joint_ok={joint_ok}, task_ok={task_ok}, best_errors={rounded}"
            )
        else:
            self.get_logger().error(
                f"Target not reached for {description}: best_max_joint_error="
                f"{best_error:.4f} rad, tolerance={tolerance:.4f} rad, "
                f"best_errors={rounded}"
            )
        return False

    def execute_follow_joint_trajectory(
        self,
        trajectory,
        target_positions,
        description,
        task_target_pose=None,
        command_kind="primary",
    ):
        if not self.wait_for_feedback_ready():
            return False
        if not self.arm_action.wait_for_server(timeout_sec=2.0):
            self.get_logger().error("Arm action server is not available")
            return False
        if not all(math.isfinite(float(value)) for value in target_positions):
            self.get_logger().error(
                f"Refusing to send arm command with non-finite target positions for {description}: "
                f"{target_positions}"
            )
            return False

        goal = FollowJointTrajectory.Goal()
        goal.trajectory = trajectory
        duration_sec = self.trajectory_duration_sec(goal.trajectory)
        self.log_arm_command(description, target_positions, duration_sec, command_kind)

        send_future = self.arm_action.send_goal_async(goal)
        goal_handle = self.wait_for_future(
            send_future,
            timeout_sec=5.0,
            description=f"goal acceptance for {description}",
        )
        if goal_handle is None:
            self.get_logger().error(f"No goal handle returned for: {description}")
            return False
        if not goal_handle.accepted:
            self.get_logger().error(f"Arm action rejected goal: {description}")
            return False

        result_future = goal_handle.get_result_async()
        timeout_sec = max(
            (duration_sec * SLOW_SIM_TIMEOUT_SCALE) + SLOW_SIM_TIMEOUT_MARGIN_SEC,
            45.0,
        )
        reached = self.wait_until_joint_target_reached(
            target_positions,
            description,
            timeout_sec=timeout_sec,
            task_target_pose=task_target_pose,
        )
        if not reached:
            if result_future.done():
                result = result_future.result()
                if result is not None:
                    self.get_logger().error(
                        f"Action result for failed {description}: "
                        f"error_code={int(result.result.error_code)} "
                        f"error_string='{result.result.error_string}'"
                    )
            return False

        if result_future.done():
            result = result_future.result()
            if result is not None and int(result.result.error_code) != 0:
                self.get_logger().error(
                    f"Action reported failure after reaching {description}: "
                    f"error_code={int(result.result.error_code)} "
                    f"error_string='{result.result.error_string}'"
                )
                return False
        return True

    def execute_joint_goal(
        self,
        joint_positions,
        description,
        task_target_pose=None,
        duration_override=None,
        command_kind="primary",
    ):
        current = [self.current_joint_positions.get(name, 0.0) for name in self.joint_names]
        max_delta = max(abs(goal - start) for goal, start in zip(joint_positions, current))
        duration_sec = duration_override
        if duration_sec is None:
            duration_sec = max(2.0, min(8.0, 2.0 + (max_delta / 0.4)))

        point = JointTrajectoryPoint()
        point.positions = list(joint_positions)
        point.time_from_start = Duration(
            sec=int(duration_sec),
            nanosec=int((duration_sec % 1.0) * 1e9),
        )

        trajectory = JointTrajectory()
        trajectory.joint_names = list(self.joint_names)
        trajectory.points = [point]
        return self.execute_follow_joint_trajectory(
            trajectory,
            list(joint_positions),
            description,
            task_target_pose=task_target_pose,
            command_kind=command_kind,
        )

    def move_home_if_needed(self, description):
        if not self.wait_for_feedback_ready():
            return False
        max_error = self.max_joint_error_to_target(HOME_JOINT_TARGET)
        if math.isfinite(max_error) and max_error <= HOME_SKIP_MAX_ERROR_RAD:
            self.get_logger().info(
                f"Skipping {description}: arm already within "
                f"{max_error:.4f} rad of home target"
            )
            return True
        return self.plan_and_execute(HOME_JOINT_TARGET, description)

    def _rotation_matrix_to_quaternion(self, matrix):
        m00 = float(matrix[0, 0]); m01 = float(matrix[0, 1]); m02 = float(matrix[0, 2])
        m10 = float(matrix[1, 0]); m11 = float(matrix[1, 1]); m12 = float(matrix[1, 2])
        m20 = float(matrix[2, 0]); m21 = float(matrix[2, 1]); m22 = float(matrix[2, 2])
        trace = m00 + m11 + m22
        if trace > 0.0:
            s = (trace + 1.0) ** 0.5 * 2.0
            qw = 0.25 * s
            qx = (m21 - m12) / s
            qy = (m02 - m20) / s
            qz = (m10 - m01) / s
        elif m00 > m11 and m00 > m22:
            s = (1.0 + m00 - m11 - m22) ** 0.5 * 2.0
            qw = (m21 - m12) / s
            qx = 0.25 * s
            qy = (m01 + m10) / s
            qz = (m02 + m20) / s
        elif m11 > m22:
            s = (1.0 + m11 - m00 - m22) ** 0.5 * 2.0
            qw = (m02 - m20) / s
            qx = (m01 + m10) / s
            qy = 0.25 * s
            qz = (m12 + m21) / s
        else:
            s = (1.0 + m22 - m00 - m11) ** 0.5 * 2.0
            qw = (m10 - m01) / s
            qx = (m02 + m20) / s
            qy = (m12 + m21) / s
            qz = 0.25 * s
        return qx, qy, qz, qw

    def _current_robot_state(self):
        if not self.current_joint_positions:
            return None
        robot_model = self.moveit.get_robot_model()
        state = RobotState(robot_model)
        start_positions = [self.current_joint_positions.get(name, 0.0) for name in self.joint_names]
        state.set_joint_group_positions("arm", start_positions)
        if "rg6_joint" in self.current_joint_positions:
            try:
                state.set_joint_group_positions(
                    "gripper",
                    [self.current_joint_positions["rg6_joint"]],
                )
            except Exception:
                pass
        state.update()
        return state

    def robot_state_for_joints(self, joints):
        if self.moveit is None:
            return None
        robot_model = self.moveit.get_robot_model()
        state = RobotState(robot_model)
        state.set_joint_group_positions("arm", list(joints))
        if "rg6_joint" in self.current_joint_positions:
            try:
                state.set_joint_group_positions(
                    "gripper",
                    [self.current_joint_positions["rg6_joint"]],
                )
            except Exception:
                pass
        state.update()
        return state

    def get_link_pose(self, link_name):
        if self.moveit is None:
            return None
        state = self._current_robot_state()
        if state is None:
            return None
        return self.link_pose_from_state(state, link_name)

    def link_pose_from_state(self, state, link_name):
        if state is None:
            return None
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
        state = self.robot_state_for_joints(joints)
        if state is None:
            return None
        return self.link_pose_from_state(state, link_name)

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

    def ensure_set_pose_client(self):
        if self.physics_grasp_mode:
            self.get_logger().warn(
                "PHYSICS_GRASP_MODE: refusing to create SetEntityPose client because fake carry is disabled"
            )
            return False
        if self.tool_pose_client is not None:
            return self.tool_pose_client is not None
        for service_name, service_types in self.get_service_names_and_types():
            if "ros_gz_interfaces/srv/SetEntityPose" in service_types:
                self.tool_pose_service_name = service_name
                self.tool_pose_client = self.create_client(SetEntityPose, service_name)
                self.get_logger().info(f"Using Gazebo pose service: {service_name}")
                break
        return self.tool_pose_client is not None

    def set_tool_pose(self, pose):
        if self.physics_grasp_mode:
            self.get_logger().error(
                "PHYSICS_GRASP_MODE: SetEntityPose direct hammer motion is disabled"
            )
            return False
        if not self.ensure_set_pose_client():
            self.get_logger().warn("SetEntityPose service not available yet")
            return False
        if not self.tool_pose_client.wait_for_service(timeout_sec=1.0):
            self.get_logger().warn("Timed out waiting for SetEntityPose service")
            return False
        request = SetEntityPose.Request()
        request.entity = Entity(name=self.attached_tool_name, type=Entity.MODEL)
        request.pose = pose
        future = self.tool_pose_client.call_async(request)
        result = self.wait_for_future(
            future,
            timeout_sec=2.0,
            description=f"SetEntityPose for {self.attached_tool_name}",
        )
        return bool(result and result.success)

    def send_tool_pose_update(self, pose):
        if self.physics_grasp_mode:
            return
        if not self.ensure_set_pose_client():
            return
        if not self.tool_pose_client.service_is_ready():
            return
        request = SetEntityPose.Request()
        request.entity = Entity(name=self.attached_tool_name, type=Entity.MODEL)
        request.pose = pose
        self.tool_pose_client.call_async(request)

    def update_attached_tool_pose(self):
        if not self.update_attached_tool_pose_enabled:
            return
        if (
            not self.tool_attached
            or not self.demo_safe_attachment_active
            or not self.joint_state_received
        ):
            return
        pose = self.demo_safe_attached_tool_pose()
        if pose is None:
            return
        self.send_tool_pose_update(pose)

    def demo_safe_attached_tool_pose(self):
        grasp_pose = self.get_link_pose(GRASP_TIP_LINK)
        if grasp_pose is None:
            return None
        grasp_orientation = (
            float(grasp_pose.orientation.w),
            float(grasp_pose.orientation.x),
            float(grasp_pose.orientation.y),
            float(grasp_pose.orientation.z),
        )
        model_to_handle = self.tool_config.get("collision_center_offset", (0.0, 0.0, 0.0))
        handle_local = self.demo_safe_handle_center_local
        model_origin_local = (
            handle_local[0] - model_to_handle[0],
            handle_local[1] - model_to_handle[1],
            handle_local[2] - model_to_handle[2],
        )
        world_offset = self._rotate_vector_wxyz(grasp_orientation, model_origin_local)
        pose = Pose()
        pose.position.x = float(grasp_pose.position.x) + world_offset[0]
        pose.position.y = float(grasp_pose.position.y) + world_offset[1]
        pose.position.z = float(grasp_pose.position.z) + world_offset[2]
        world_tool_orientation = self._quat_multiply(
            grasp_orientation,
            self.demo_safe_tool_orientation_local,
        )
        pose.orientation.w = float(world_tool_orientation[0])
        pose.orientation.x = float(world_tool_orientation[1])
        pose.orientation.y = float(world_tool_orientation[2])
        pose.orientation.z = float(world_tool_orientation[3])
        return pose

    def activate_demo_safe_attachment(self, close_diagnostics):
        if self.physics_grasp_mode:
            self.get_logger().warn(
                "PHYSICS_GRASP_MODE: demo-safe attachment fallback is disabled"
            )
            return False
        if not self.demo_safe_attachment_enabled:
            return False
        if self.capture_zone_latched_local_center is None:
            self.get_logger().warn(
                "Demo-safe attachment fallback refused: capture zone was not latched"
            )
            return False
        actual_gripper = self.current_joint_positions.get("rg6_joint")
        if actual_gripper is None or actual_gripper < DEMO_SAFE_MIN_CLOSE_POSITION:
            self.get_logger().warn(
                "Demo-safe attachment fallback refused: gripper did not reach "
                f"closed threshold {DEMO_SAFE_MIN_CLOSE_POSITION:.2f}; actual={actual_gripper}"
            )
            return False
        if close_diagnostics["min_finger_link_center_distance"] > 0.16:
            self.get_logger().warn(
                "Demo-safe attachment fallback refused: finger-to-handle distance "
                f"{close_diagnostics['min_finger_link_center_distance']:.3f} m is too large"
            )
            return False
        if not self.ensure_set_pose_client():
            self.get_logger().warn(
                "Demo-safe attachment fallback refused: SetEntityPose service unavailable"
            )
            return False

        grasp_pose = self.get_link_pose(GRASP_TIP_LINK)
        if grasp_pose is None:
            self.get_logger().warn(
                "Demo-safe attachment fallback refused: no rg6_grasp_frame pose available"
            )
            return False
        grasp_orientation = (
            float(grasp_pose.orientation.w),
            float(grasp_pose.orientation.x),
            float(grasp_pose.orientation.y),
            float(grasp_pose.orientation.z),
        )
        tool_orientation = None
        if self.tool_orientation is not None:
            tool_orientation = (
                float(self.tool_orientation.w),
                float(self.tool_orientation.x),
                float(self.tool_orientation.y),
                float(self.tool_orientation.z),
            )

        self.tool_attached = True
        self.demo_safe_attachment_active = True
        if self.capture_zone_latched_local_center is not None:
            self.demo_safe_handle_center_local = tuple(self.capture_zone_latched_local_center)
        else:
            self.demo_safe_handle_center_local = tuple(CAPTURE_ZONE_CENTER_LOCAL)
        if tool_orientation is not None:
            self.demo_safe_tool_orientation_local = self._quat_multiply(
                self._quat_conjugate(grasp_orientation),
                tool_orientation,
            )
        else:
            self.demo_safe_tool_orientation_local = (1.0, 0.0, 0.0, 0.0)
        pose = self.demo_safe_attached_tool_pose()
        if pose is None or not self.set_tool_pose(pose):
            self.tool_attached = False
            self.demo_safe_attachment_active = False
            self.get_logger().warn(
                "Demo-safe attachment fallback failed: could not set initial attached pose"
            )
            return False
        self.get_logger().warn(
            "DEMO-SAFE ATTACHMENT FALLBACK ENABLED: no fresh physical RG6 contact "
            "was reported, but capture was latched, the arm froze, and the gripper "
            f"closed to rg6_joint={actual_gripper:.3f}. Hammer pose will be locked "
            f"to {GRASP_TIP_LINK} until release."
        )
        return True

    def release_tool_to_place_pose(self):
        if self.physics_grasp_mode:
            self.get_logger().warn(
                "PHYSICS_GRASP_MODE: release_tool_to_place_pose is disabled; hammer must release by physics only"
            )
            return False
        if self.place_release_pose is None:
            return False
        release_pose = deepcopy(self.place_release_pose)
        attached_pose = self.demo_safe_attached_tool_pose()
        if attached_pose is not None:
            release_pose.orientation = attached_pose.orientation
        self.tool_attached = False
        self.demo_safe_attachment_active = False
        released = self.set_tool_pose(release_pose)
        if released:
            self.get_logger().info(
                f"Released tool to place pose x={release_pose.position.x:.3f} "
                f"y={release_pose.position.y:.3f} "
                f"z={release_pose.position.z:.3f}"
            )
        return released

    def plan_and_execute(self, joint_positions, description="moving", task_target_pose=None):
        if self.arm is None:
            self.get_logger().warn("MoveItPy not ready")
            return False
        try:
            self.get_logger().info(f"Planning: {description}")
            robot_model = self.moveit.get_robot_model()
            goal_state = RobotState(robot_model)
            goal_state.set_joint_group_positions("arm", joint_positions)
            goal_state.update()
            if self.joint_state_received and self.current_joint_positions:
                start_state = RobotState(robot_model)
                start_positions = [
                    self.current_joint_positions.get(name, 0.0)
                    for name in self.joint_names
                ]
                start_state.set_joint_group_positions("arm", start_positions)
                start_state.update()
                self.arm.set_start_state(robot_state=start_state)
                self.get_logger().info(
                    f"Start state set from joint_states: {[round(p, 3) for p in start_positions]}"
                )
            else:
                self.get_logger().warn(
                    "No joint states received yet, using set_start_state_to_current_state fallback"
                )
                self.arm.set_start_state_to_current_state()
            self.arm.set_goal_state(robot_state=goal_state)
            plan = self.arm.plan(self.plan_params)
            if plan:
                try:
                    traj = plan.trajectory
                    waypoint_durations = list(traj.get_waypoint_durations())
                    num_pts = len(waypoint_durations)
                    dur = float(traj.duration)
                    self.get_logger().info(
                        f"Trajectory: {num_pts} waypoints, total={dur:.2f}s"
                    )
                    if self.platform_collision_objects_ready:
                        if not self.trajectory_collision_free(traj, description):
                            self.get_logger().error(
                                f"Refusing to execute {description}: MoveIt reported the "
                                "planned path is not collision-free with the platform boxes"
                            )
                            return False
                except Exception as diag_err:
                    self.get_logger().warn(f"Trajectory diagnostic skipped: {diag_err}")
                try:
                    robot_traj_msg = plan.trajectory.get_robot_trajectory_msg(
                        self.joint_names
                    )
                    planned_trajectory = self.scale_trajectory_timing(
                        robot_traj_msg.joint_trajectory,
                        TRAJECTORY_TIME_SCALE,
                    )
                    target_positions = list(planned_trajectory.points[-1].positions)
                    self.get_logger().info(
                        f"Executing planned trajectory for {description}: "
                        f"{len(planned_trajectory.points)} points, "
                        f"scaled_total={self.trajectory_duration_sec(planned_trajectory):.2f}s"
                    )
                    exec_result = self.execute_follow_joint_trajectory(
                        planned_trajectory,
                        target_positions,
                        description,
                        task_target_pose=task_target_pose,
                        command_kind="primary",
                    )
                except Exception as traj_err:
                    self.get_logger().warn(
                        f"Falling back to final-point trajectory for {description}: {traj_err}"
                    )
                    exec_result = self.execute_joint_goal(
                        joint_positions,
                        description,
                        task_target_pose=task_target_pose,
                        command_kind="fallback_final_point",
                    )
                if not exec_result:
                    self.get_logger().warn(f"Execution failed: {description}")
                    return False
                self.get_logger().info(f"Executed: {description}")
                return True
            else:
                self.get_logger().warn(f"Planning failed: {description}")
                return False
        except Exception as e:
            self.get_logger().error(f"Error during {description}: {e}")
            return False

    def move_to_grasp_frame_pose(
        self,
        target_pose,
        label,
        planning_time=PLANNING_TIME_SEC,
        velocity_scale=VELOCITY_SCALE,
        acceleration_scale=ACCELERATION_SCALE,
    ):
        result = {
            "label": label,
            "target_pose": deepcopy(target_pose),
            "ik_success": False,
            "plan_success": False,
            "execution_success": False,
            "final_pose": None,
            "final_position_error": float("inf"),
            "final_orientation_error": float("inf"),
            "final_tf_position_error": float("inf"),
            "final_tf_orientation_error": float("inf"),
            "selected_joints": None,
            "fk_precheck_position_error": float("inf"),
            "fk_precheck_orientation_error": float("inf"),
            "total_joint_travel": float("inf"),
            "max_joint_delta": float("inf"),
            "planner_id": getattr(self.plan_params, "planner_id", ""),
            "planning_pipeline": getattr(self.plan_params, "planning_pipeline", ""),
            "runtime_sec": 0.0,
        }
        start_time = time.monotonic()
        if not self.wait_for_feedback_ready():
            result["runtime_sec"] = time.monotonic() - start_time
            return result
        if self.arm is None or self.moveit is None:
            self.get_logger().error(f"{label}: MoveItPy is not ready")
            result["runtime_sec"] = time.monotonic() - start_time
            return result
        if not self.platform_collision_objects_ready:
            self.get_logger().error(
                f"{label}: refusing motion because source/place collision objects are not ready"
            )
            result["runtime_sec"] = time.monotonic() - start_time
            return result
        if not self._finite_pose(target_pose):
            self.get_logger().error(f"{label}: target pose contains non-finite values")
            result["runtime_sec"] = time.monotonic() - start_time
            return result

        selection = self.compute_single_best_ik_solution(
            target_pose,
            label,
            reference_joints=self.current_arm_positions(),
            tip_links=(GRASP_TIP_LINK,),
            orientations=[(
                float(target_pose.orientation.w),
                float(target_pose.orientation.x),
                float(target_pose.orientation.y),
                float(target_pose.orientation.z),
            )],
        )
        result["ik_success"] = bool(selection and selection.get("accepted"))
        if not result["ik_success"]:
            result["runtime_sec"] = time.monotonic() - start_time
            self.get_logger().error(
                f"{label}: IK failed for {GRASP_TIP_LINK}; no motion sent"
            )
            return result
        selected = selection["selected_candidate"]
        joints = list(selected["joints"])
        result["selected_joints"] = list(joints)
        precheck_target_pose = selected["target_pose"]
        precheck_fk_pose = selected["fk_pose"]
        result["fk_precheck_position_error"] = float(selected["fk_position_error"])
        result["fk_precheck_orientation_error"] = float(selected["fk_orientation_error"])
        result["total_joint_travel"] = float(selected["total_joint_travel"])
        result["max_joint_delta"] = float(selected["max_joint_delta"])
        self.log_target_frame_context(
            label,
            precheck_target_pose,
            selected_fk_pose=precheck_fk_pose,
        )

        original_planning_time = self.plan_params.planning_time
        original_velocity_scale = self.plan_params.max_velocity_scaling_factor
        original_acceleration_scale = self.plan_params.max_acceleration_scaling_factor
        try:
            self.plan_params.planning_time = float(planning_time)
            self.plan_params.max_velocity_scaling_factor = float(velocity_scale)
            self.plan_params.max_acceleration_scaling_factor = float(acceleration_scale)

            robot_model = self.moveit.get_robot_model()
            goal_state = RobotState(robot_model)
            goal_state.set_joint_group_positions("arm", joints)
            goal_state.update()

            start_state = RobotState(robot_model)
            start_state.set_joint_group_positions("arm", self.current_arm_positions())
            start_state.update()
            self.arm.set_start_state(robot_state=start_state)
            self.arm.set_goal_state(robot_state=goal_state)
            plan = self.arm.plan(self.plan_params)
        except Exception as exc:
            self.get_logger().error(f"{label}: planning setup failed: {exc}")
            result["runtime_sec"] = time.monotonic() - start_time
            return result
        finally:
            self.plan_params.planning_time = original_planning_time
            self.plan_params.max_velocity_scaling_factor = original_velocity_scale
            self.plan_params.max_acceleration_scaling_factor = original_acceleration_scale

        if not plan:
            result["runtime_sec"] = time.monotonic() - start_time
            self.get_logger().error(f"{label}: MoveIt planning failed; no motion sent")
            return result

        result["plan_success"] = True
        try:
            traj = plan.trajectory
            if not self.trajectory_collision_free(traj, label):
                self.get_logger().error(
                    f"{label}: MoveIt trajectory is not collision-free with planning-scene boxes"
                )
                result["plan_success"] = False
                result["runtime_sec"] = time.monotonic() - start_time
                return result
            robot_traj_msg = traj.get_robot_trajectory_msg(self.joint_names)
            planned_trajectory = self.scale_trajectory_timing(
                robot_traj_msg.joint_trajectory,
                TRAJECTORY_TIME_SCALE,
            )
        except Exception as exc:
            self.get_logger().error(
                f"{label}: planned trajectory conversion failed, refusing execution: {exc}"
            )
            result["plan_success"] = False
            result["runtime_sec"] = time.monotonic() - start_time
            return result

        target_positions = list(planned_trajectory.points[-1].positions)
        execution_success = self.execute_follow_joint_trajectory(
            planned_trajectory,
            target_positions,
            label,
            task_target_pose=precheck_target_pose,
            command_kind="planned_pose_motion",
        )
        result["execution_success"] = bool(execution_success)

        final_position_error, final_orientation_error, final_pose = self.measured_task_error(
            precheck_target_pose,
            link_name=GRASP_TIP_LINK,
        )
        final_tf_pose = self.get_tf_pose(self.planning_frame, GRASP_TIP_LINK)
        final_tf_position_error, final_tf_orientation_error = self.pose_error(
            final_tf_pose,
            precheck_target_pose,
        )
        result["final_pose"] = final_pose
        result["final_position_error"] = final_position_error
        result["final_orientation_error"] = final_orientation_error
        result["final_tf_position_error"] = final_tf_position_error
        result["final_tf_orientation_error"] = final_tf_orientation_error
        result["runtime_sec"] = time.monotonic() - start_time
        self.log_target_frame_context(
            label,
            precheck_target_pose,
            selected_fk_pose=precheck_fk_pose,
            final_tf_pose=final_tf_pose,
        )

        final_pose_text = "unavailable"
        if final_pose is not None:
            final_pose_text = (
                f"({final_pose.position.x:.3f}, {final_pose.position.y:.3f}, {final_pose.position.z:.3f}; "
                f"{final_pose.orientation.w:.4f}, {final_pose.orientation.x:.4f}, "
                f"{final_pose.orientation.y:.4f}, {final_pose.orientation.z:.4f})"
            )
        self.get_logger().info(
            f"{label}: target_pose=("
            f"{precheck_target_pose.position.x:.3f}, {precheck_target_pose.position.y:.3f}, {precheck_target_pose.position.z:.3f}; "
            f"{precheck_target_pose.orientation.w:.4f}, {precheck_target_pose.orientation.x:.4f}, "
            f"{precheck_target_pose.orientation.y:.4f}, {precheck_target_pose.orientation.z:.4f}), "
            f"ik_success={result['ik_success']}, plan_success={result['plan_success']}, "
            f"execution_success={result['execution_success']}, final_pose={final_pose_text}, "
            f"final_position_error={final_position_error:.4f} m, "
            f"final_orientation_error={final_orientation_error:.4f} rad, "
            f"final_tf_position_error={final_tf_position_error:.4f} m, "
            f"final_tf_orientation_error={final_tf_orientation_error:.4f} rad, "
            f"duration={result['runtime_sec']:.2f}s"
        )
        return result

    def execute_single_solution_to_target(
        self,
        target_pose,
        label,
        planning_time=5.0,
        velocity_scale=0.3,
        acceleration_scale=0.3,
    ):
        return self.move_to_grasp_frame_pose(
            target_pose=target_pose,
            label=label,
            planning_time=planning_time,
            velocity_scale=velocity_scale,
            acceleration_scale=acceleration_scale,
        )

    def solve_ik_for_pose(self, x, y, z, reference_joints=None, label="target"):
        # Prefer near-top-down RG6 grasp-frame poses and score every valid IK branch.
        orientations = self.orientation_candidates(label)
        return self.solve_ik_for_pose_with_orientations(
            x, y, z, orientations, reference_joints=reference_joints, label=label
        )

    def evaluate_point_reach_candidate(
        self,
        joints,
        target_pose,
        reference_joints,
        tip_link,
        orientation_idx,
        orientation,
        candidate_id,
        label,
    ):
        fk_pose = self.get_link_pose_for_joints(joints, tip_link)
        fk_position_error, fk_orientation_error = self.pose_error(fk_pose, target_pose)
        deltas, total_joint_travel, max_joint_delta = self.joint_travel_metrics(
            joints, reference_joints
        )
        wrist_usage = abs(float(deltas[6]))
        base_usage = abs(float(deltas[0]))
        shoulder_swing = abs(float(deltas[1])) + abs(float(deltas[2])) + abs(float(deltas[3]))
        collision_valid = not self.arm_state_colliding(joints, label)
        link4_x = self.link_x_for_joints(joints, "maira7M_link4")
        awkward_posture = self.awkward_posture_metric(joints)
        path_complexity = self.path_complexity_metric(deltas)

        reject_reasons = []
        if fk_position_error > SINGLE_SOLUTION_MAX_FK_POSITION_ERROR_M:
            reject_reasons.append(f"fk_position_error>{SINGLE_SOLUTION_MAX_FK_POSITION_ERROR_M}")
        if fk_orientation_error > SINGLE_SOLUTION_MAX_FK_ORIENTATION_ERROR_RAD:
            reject_reasons.append(
                f"fk_orientation_error>{SINGLE_SOLUTION_MAX_FK_ORIENTATION_ERROR_RAD}"
            )
        if total_joint_travel > SINGLE_SOLUTION_MAX_TOTAL_TRAVEL_RAD:
            reject_reasons.append(
                f"total_joint_travel>{SINGLE_SOLUTION_MAX_TOTAL_TRAVEL_RAD}"
            )
        if max_joint_delta > SINGLE_SOLUTION_MAX_JOINT_DELTA_RAD:
            reject_reasons.append(
                f"max_joint_delta>{SINGLE_SOLUTION_MAX_JOINT_DELTA_RAD}"
            )
        if not collision_valid:
            reject_reasons.append("colliding")
        if link4_x < -0.10:
            reject_reasons.append("link4_x_too_low")

        cost = (
            5000.0 * fk_position_error
            + 1200.0 * fk_orientation_error
            + 4.0 * total_joint_travel
            + 10.0 * max_joint_delta
            + 2.5 * base_usage
            + 1.5 * shoulder_swing
            + 0.8 * wrist_usage
            + 6.0 * awkward_posture
            + 1.5 * path_complexity
            + 8.0 * max(0.0, 0.20 - link4_x)
            + 0.03 * orientation_idx
            + self.posture_penalty(joints, link4_x)
        )
        if not collision_valid:
            cost += 1.0e6

        accepted = len(reject_reasons) == 0
        return {
            "candidate_id": candidate_id,
            "joints": list(joints),
            "fk_pose": fk_pose,
            "fk_position_error": fk_position_error,
            "fk_orientation_error": fk_orientation_error,
            "joint_deltas": deltas,
            "total_joint_travel": total_joint_travel,
            "max_joint_delta": max_joint_delta,
            "wrist_usage": wrist_usage,
            "base_usage": base_usage,
            "shoulder_swing": shoulder_swing,
            "collision_valid": collision_valid,
            "awkward_posture_metric": awkward_posture,
            "path_complexity_metric": path_complexity,
            "cost": cost,
            "accepted": accepted,
            "rejection_reason": "ok" if accepted else ",".join(reject_reasons),
            "tip_link": tip_link,
            "orientation_idx": orientation_idx,
            "orientation": orientation,
            "target_pose": deepcopy(target_pose),
            "link4_x": link4_x,
        }

    def enumerate_ik_candidates(
        self,
        target_pose,
        label,
        reference_joints=None,
        tip_links=None,
        orientations=None,
    ):
        robot_model = self.moveit.get_robot_model()
        reference = list(reference_joints or self.current_arm_positions())
        if tip_links is None:
            tip_links = (GRASP_TIP_LINK,)
        if orientations is None:
            orientations = [(
                float(target_pose.orientation.w),
                float(target_pose.orientation.x),
                float(target_pose.orientation.y),
                float(target_pose.orientation.z),
            )]

        candidates = []
        seen = set()
        candidate_index = 0
        for tip_link in tip_links:
            for orientation_idx, (qw, qx, qy, qz) in enumerate(orientations):
                pose = Pose()
                pose.position.x = float(target_pose.position.x)
                pose.position.y = float(target_pose.position.y)
                pose.position.z = float(target_pose.position.z)
                pose.orientation.w = float(qw)
                pose.orientation.x = float(qx)
                pose.orientation.y = float(qy)
                pose.orientation.z = float(qz)

                seeded_state = RobotState(robot_model)
                seeded_state.set_joint_group_positions("arm", reference)
                seeded_state.update()
                seed_states = [seeded_state]
                for _ in range(IK_REVIEW_RANDOM_ATTEMPTS):
                    rs = RobotState(robot_model)
                    rs.set_to_random_positions()
                    seed_states.append(rs)

                for attempt_idx, rs in enumerate(seed_states):
                    try:
                        solved = rs.set_from_ik("arm", pose, tip_link, timeout=0.1)
                    except Exception:
                        break
                    if not solved:
                        continue
                    joints = list(rs.get_joint_group_positions("arm"))
                    rounded_key = tuple(round(value, 4) for value in joints)
                    if rounded_key in seen:
                        continue
                    seen.add(rounded_key)
                    candidate_index += 1
                    candidate = self.evaluate_point_reach_candidate(
                        joints=joints,
                        target_pose=pose,
                        reference_joints=reference,
                        tip_link=tip_link,
                        orientation_idx=orientation_idx,
                        orientation=(qw, qx, qy, qz),
                        candidate_id=f"{label}_cand_{candidate_index:02d}",
                        label=label,
                    )
                    candidate["attempt_idx"] = attempt_idx
                    candidates.append(candidate)
        candidates.sort(key=lambda item: (not item["accepted"], item["cost"]))
        return candidates

    def log_ik_fk_candidate_table(self, label, target_pose, candidates):
        self.get_logger().info(
            f"IK/FK review table for {label}: target_pose={self.pose_to_text(target_pose)} "
            f"candidate_count={len(candidates)}"
        )
        for candidate in candidates:
            joint_delta_text = "[" + ", ".join(
                f"{float(delta):+.3f}" for delta in candidate["joint_deltas"]
            ) + "]"
            self.get_logger().info(
                f"IK_REVIEW_ROW label={label} candidate_id={candidate['candidate_id']} "
                f"accepted={candidate['accepted']} rejection_reason={candidate['rejection_reason']} "
                f"tip={candidate['tip_link']} fk_pose={self.pose_to_text(candidate['fk_pose'])} "
                f"fk_position_error={candidate['fk_position_error']:.4f} "
                f"fk_orientation_error={candidate['fk_orientation_error']:.4f} "
                f"joint_vector={self.joints_to_text(candidate['joints'])} "
                f"joint_delta={joint_delta_text} total_joint_travel={candidate['total_joint_travel']:.4f} "
                f"max_joint_delta={candidate['max_joint_delta']:.4f} "
                f"joint7_wrist_usage={candidate['wrist_usage']:.4f} "
                f"collision_valid={candidate['collision_valid']} "
                f"awkward_posture_metric={candidate['awkward_posture_metric']:.4f} "
                f"path_complexity_metric={candidate['path_complexity_metric']:.4f} "
                f"cost={candidate['cost']:.4f}"
            )

    def compute_single_best_ik_solution(
        self,
        target_pose,
        label,
        reference_joints=None,
        tip_links=None,
        orientations=None,
    ):
        if not self.wait_for_feedback_ready():
            return None
        self.log_target_frame_context(label, target_pose)
        candidates = self.enumerate_ik_candidates(
            target_pose,
            label,
            reference_joints=reference_joints,
            tip_links=tip_links,
            orientations=orientations,
        )
        self.log_ik_fk_candidate_table(label, target_pose, candidates)
        if not candidates:
            self.get_logger().error(f"{label}: no IK candidates found")
            return None
        selected = next((candidate for candidate in candidates if candidate["accepted"]), None)
        if selected is None:
            self.get_logger().error(f"{label}: all IK candidates rejected")
            return {
                "label": label,
                "target_pose": deepcopy(target_pose),
                "candidate_count": len(candidates),
                "candidates": candidates,
                "selected_candidate": None,
                "accepted": False,
            }
        self.log_target_frame_context(
            label,
            target_pose,
            selected_fk_pose=selected["fk_pose"],
        )
        self.get_logger().info(
            f"{label}: selected exactly one IK solution candidate_id={selected['candidate_id']} "
            f"joints={self.joints_to_text(selected['joints'])} "
            f"fk_position_error={selected['fk_position_error']:.4f} "
            f"fk_orientation_error={selected['fk_orientation_error']:.4f} "
            f"total_joint_travel={selected['total_joint_travel']:.4f} "
            f"max_joint_delta={selected['max_joint_delta']:.4f} cost={selected['cost']:.4f}"
        )
        return {
            "label": label,
            "target_pose": deepcopy(target_pose),
            "candidate_count": len(candidates),
            "candidates": candidates,
            "selected_candidate": selected,
            "accepted": True,
        }

    def solve_ik_for_pose_with_orientations(
        self,
        x,
        y,
        z,
        orientations,
        reference_joints=None,
        label="target",
        store_target=True,
        tip_links=None,
    ):
        if not orientations:
            self.get_logger().error(f"{label}: no orientations supplied for IK")
            return None
        target_pose = self.make_task_pose(x, y, z, orientations[0])
        selection = self.compute_single_best_ik_solution(
            target_pose,
            label,
            reference_joints=reference_joints,
            tip_links=tip_links,
            orientations=orientations,
        )
        if not selection or not selection.get("accepted"):
            self.get_logger().error(
                f"IK failed for {label} x={x:.3f} y={y:.3f} z={z:.3f}"
            )
            return None
        selected = selection["selected_candidate"]
        selected_target_pose = selected["target_pose"]
        if store_target:
            self.task_targets[label] = {
                "pose": selected_target_pose,
                "tip_link": selected["tip_link"],
                "orientation_idx": selected["orientation_idx"],
                "orientation": selected["orientation"],
            }
        return list(selected["joints"])

    def solve_ik_for_fixed_orientation(
        self,
        x,
        y,
        z,
        orientation,
        reference_joints=None,
        label="target",
        store_target=True,
        tip_links=None,
    ):
        return self.solve_ik_for_pose_with_orientations(
            x,
            y,
            z,
            [orientation],
            reference_joints=reference_joints,
            label=label,
            store_target=store_target,
            tip_links=tip_links,
        )

    def move_to_target_pose(
        self,
        target_name,
        x,
        y,
        z,
        orientation=None,
        reference_joints=None,
        vertical=False,
        tip_link=GRASP_TIP_LINK,
        duration_override=None,
    ):
        self.get_logger().info(
            f"General MoveIt target request {target_name}: position=({x:.3f}, {y:.3f}, {z:.3f}), "
            f"orientation={'fixed' if orientation is not None else 'generated'}, "
            f"vertical={vertical}, tip_link={tip_link}"
        )
        if orientation is not None:
            orientations = [orientation]
        elif vertical:
            orientations = [
                candidate_orientation
                for _candidate_id, candidate_orientation, _roll, _deviation, _axis
                in self.vertical_grasp_orientation_candidates()
            ]
        else:
            orientations = self.orientation_candidates(target_name)

        joints = self.solve_ik_for_pose_with_orientations(
            x,
            y,
            z,
            orientations,
            reference_joints=reference_joints,
            label=target_name,
            store_target=True,
            tip_links=(tip_link,),
        )
        if joints is None:
            self.get_logger().error(
                f"General MoveIt target {target_name} failed IK acquisition; robot will remain still"
            )
            return None

        target_pose = self.task_target_pose(target_name)
        if target_pose is None:
            self.get_logger().error(
                f"General MoveIt target {target_name} has no stored task target"
            )
            return None

        fk_position_error, fk_orientation_error, _ = self.measured_task_error(
            target_pose,
            link_name=tip_link,
        )
        self.get_logger().info(
            f"General MoveIt target {target_name}: selected_joints="
            f"{[round(joint, 3) for joint in joints]}, "
            f"fk_position_error={fk_position_error:.4f} m, "
            f"fk_orientation_error={fk_orientation_error:.4f} rad"
        )

        if not self.execute_joint_goal(
            joints,
            target_name,
            task_target_pose=target_pose,
            duration_override=duration_override,
            command_kind="general_pose_target",
        ):
            self.get_logger().error(f"General MoveIt target {target_name} execution failed")
            return None

        final_position_error, final_orientation_error, _ = self.measured_task_error(
            target_pose,
            link_name=tip_link,
        )
        self.get_logger().info(
            f"General MoveIt target {target_name} completed: "
            f"final_position_error={final_position_error:.4f} m, "
            f"final_orientation_error={final_orientation_error:.4f} rad"
        )
        return {
            "joints": joints,
            "pose": target_pose,
            "tip_link": tip_link,
            "final_position_error": final_position_error,
            "final_orientation_error": final_orientation_error,
        }

    def plan_to_target_pose(
        self,
        target_name,
        x,
        y,
        z,
        orientation,
        reference_joints=None,
        tip_link=GRASP_TIP_LINK,
    ):
        self.get_logger().info(
            f"Collision-aware point target {target_name}: position=({x:.3f}, {y:.3f}, {z:.3f}), "
            f"orientation={[round(value, 4) for value in orientation]}, tip_link={tip_link}"
        )
        joints = self.solve_ik_for_pose_with_orientations(
            x,
            y,
            z,
            [orientation],
            reference_joints=reference_joints or self.current_arm_positions(),
            label=target_name,
            store_target=True,
            tip_links=(tip_link,),
        )
        if joints is None:
            self.get_logger().error(
                f"Collision-aware point target {target_name} failed IK; no motion sent"
            )
            return False
        target_pose = self.task_target_pose(target_name)
        if target_pose is None:
            self.get_logger().error(f"No stored task pose for {target_name}")
            return False
        if not self.plan_and_execute(joints, target_name, task_target_pose=target_pose):
            return False
        final_position_error, final_orientation_error, _pose = self.measured_task_error(
            target_pose,
            link_name=tip_link,
        )
        self.get_logger().info(
            f"Collision-aware point target {target_name} finished: "
            f"final_position_error={final_position_error:.4f} m, "
            f"final_orientation_error={final_orientation_error:.4f} rad"
        )
        return True

    def log_robot_model_summary(self):
        rg6_pose = self.get_link_pose(GRASP_TIP_LINK)
        flange_pose = self.get_link_pose(FALLBACK_TIP_LINK)
        tf_pose = self.get_tf_pose(self.planning_frame, GRASP_TIP_LINK)
        self.get_logger().info(
            f"MoveIt robot summary: group=arm, joints={self.joint_names}, "
            f"controller=/arm_controller/follow_joint_trajectory, tip={GRASP_TIP_LINK}, "
            f"fallback_flange={FALLBACK_TIP_LINK}, planning_frame={self.planning_frame}"
        )
        if rg6_pose is not None:
            self.get_logger().info(
                f"TF check {GRASP_TIP_LINK}: x={rg6_pose.position.x:.3f} "
                f"y={rg6_pose.position.y:.3f} z={rg6_pose.position.z:.3f} "
                f"q=({rg6_pose.orientation.w:.4f}, {rg6_pose.orientation.x:.4f}, "
                f"{rg6_pose.orientation.y:.4f}, {rg6_pose.orientation.z:.4f})"
            )
        if flange_pose is not None:
            self.get_logger().info(
                f"TF check {FALLBACK_TIP_LINK}: x={flange_pose.position.x:.3f} "
                f"y={flange_pose.position.y:.3f} z={flange_pose.position.z:.3f}"
            )
        if tf_pose is not None:
            self.get_logger().info(
                f"TF tree check {self.planning_frame}->{GRASP_TIP_LINK}: "
                f"{self.pose_to_text(tf_pose)}"
            )

    def build_ik_fk_review_targets(self):
        orientation = self._world_down_grasp_orientation()
        current_pose = self.current_rg6_pose()
        if current_pose is None:
            current_pose = self.make_task_pose(
                POINT_REACH_READY_POSE[0],
                POINT_REACH_READY_POSE[1],
                POINT_REACH_READY_POSE[2],
                orientation,
            )
        return [
            ("current_noop_target", deepcopy(current_pose)),
            (
                "safe_forward_reachable_target",
                self.make_task_pose(
                    IK_REVIEW_FORWARD_POSE[0],
                    IK_REVIEW_FORWARD_POSE[1],
                    IK_REVIEW_FORWARD_POSE[2],
                    orientation,
                ),
            ),
            (
                "raised_source_pregrasp_target",
                self.make_task_pose(
                    IK_REVIEW_SOURCE_PREGRASP_POSE[0],
                    IK_REVIEW_SOURCE_PREGRASP_POSE[1],
                    IK_REVIEW_SOURCE_PREGRASP_POSE[2],
                    orientation,
                ),
            ),
            (
                "place_box_hover_target",
                self.make_task_pose(
                    IK_REVIEW_PLACE_HOVER_POSE[0],
                    IK_REVIEW_PLACE_HOVER_POSE[1],
                    IK_REVIEW_PLACE_HOVER_POSE[2],
                    orientation,
                ),
            ),
            (
                "dance_probe_target",
                self.make_task_pose(
                    IK_REVIEW_DANCE_PROBE_POSE[0],
                    IK_REVIEW_DANCE_PROBE_POSE[1],
                    IK_REVIEW_DANCE_PROBE_POSE[2],
                    orientation,
                ),
            ),
        ]

    def run_ik_fk_review(self):
        self.transition("IK_FK_REVIEW")
        self.log_robot_model_summary()
        if not self.add_platform_collision_objects():
            self.get_logger().error("IK/FK review failed: platform objects were not accepted")
            return False
        self.ik_review_results = []
        for label, target_pose in self.build_ik_fk_review_targets():
            selection = self.compute_single_best_ik_solution(target_pose, label)
            if selection is None:
                self.get_logger().error(f"IK/FK review target {label} failed to produce a result")
                return False
            self.ik_review_results.append(selection)
        self.get_logger().info(
            "IK/FK review complete. No motion was executed in MAIRA_IK_FK_REVIEW mode."
        )
        return True

    def run_point_reach_tests(self):
        self.transition("POINT_REACH_DIAGNOSTIC")
        self.log_robot_model_summary()
        if not self.add_platform_collision_objects():
            self.get_logger().error("Point-reach diagnostic failed: platform objects were not accepted")
            return False

        top_source_z = SOURCE_PLATFORM_POSE[2] + SOURCE_PLATFORM_SIZE[2] / 2.0
        top_place_z = PLACE_PLATFORM_TOP_Z
        orientation = self._world_down_grasp_orientation()
        current_pose = self.current_rg6_pose()
        if current_pose is None:
            current_pose = self.make_task_pose(
                POINT_REACH_READY_POSE[0],
                POINT_REACH_READY_POSE[1],
                POINT_REACH_READY_POSE[2],
                orientation,
            )
        ready_pose = self.make_task_pose(
            POINT_REACH_READY_POSE[0],
            POINT_REACH_READY_POSE[1],
            POINT_REACH_READY_POSE[2],
            orientation,
        )
        tests = [
            ("current_noop_target", deepcopy(current_pose)),
            ("safe_forward_reachable_target", ready_pose),
            (
                "above_source_box",
                self.make_task_pose(
                    SOURCE_PLATFORM_POSE[0],
                    SOURCE_PLATFORM_POSE[1],
                    top_source_z + POINT_REACH_SOURCE_ABOVE_CLEARANCE_Z,
                    orientation,
                ),
            ),
            (
                "above_place_box",
                self.make_task_pose(
                    PLACE_PLATFORM_POSE[0],
                    PLACE_PLATFORM_POSE[1],
                    top_place_z + POINT_REACH_PLACE_ABOVE_CLEARANCE_Z,
                    orientation,
                ),
            ),
            ("return_ready_home_target", ready_pose),
        ]

        self.point_reach_results = []
        for name, target_pose in tests:
            self.transition(name.upper())
            result = self.execute_single_solution_to_target(
                target_pose,
                name,
                planning_time=5.0,
                velocity_scale=0.3,
                acceleration_scale=0.3,
            )
            self.point_reach_results.append(result)
            self.stage_timings[name] = result["runtime_sec"]
            if not (
                result["ik_success"]
                and result["plan_success"]
                and result["execution_success"]
            ):
                self.get_logger().error(f"Point-reach diagnostic target {name} failed")
                return False
            self.get_logger().info(
                f"Point-reach diagnostic target {name} passed in {self.stage_timings[name]:.2f}s"
            )
        return True

    def task_target_pose(self, label):
        target = self.task_targets.get(label)
        if not target:
            self.get_logger().warn(f"No task-space target stored for {label}")
            return None
        if target.get("tip_link") != GRASP_TIP_LINK:
            self.get_logger().warn(
                f"{label} IK used tip {target.get('tip_link')}; validating {GRASP_TIP_LINK}"
            )
        return target.get("pose")

    def execute_grasp_descent(self):
        target_pose = self.task_target_pose("grasp")
        if target_pose is None:
            self.get_logger().error("Grasp target unavailable")
            return False
        result = self.execute_single_solution_to_target(
            target_pose,
            "grasp",
            planning_time=PLANNING_TIME_SEC,
            velocity_scale=VELOCITY_SCALE,
            acceleration_scale=ACCELERATION_SCALE,
        )
        self.log_phase_result("grasp", result)
        if not (
            result["ik_success"]
            and result["plan_success"]
            and result["execution_success"]
        ):
            return False
        captured = self.wait_for_capture_confirmation("grasp final pose")
        self.get_logger().info(f"Grasp capture confirmation after pose execution: {captured}")
        if captured:
            self.hold_current_arm_pose("capture hold before close")
        return True

    def execute_candidate_vertical_descent(self, candidate):
        self.reset_capture_zone_state()
        orientation = candidate["orientation"]
        start_z = float(candidate["pregrasp_pose"].position.z)
        end_z = float(candidate["grasp_pose"].position.z)
        x = float(candidate["grasp_pose"].position.x)
        y = float(candidate["grasp_pose"].position.y)
        previous_joints = self.current_arm_positions()
        points = []
        for idx in range(1, GRASP_CARTESIAN_WAYPOINTS + 1):
            fraction = idx / float(GRASP_CARTESIAN_WAYPOINTS)
            waypoint_z = start_z + (end_z - start_z) * fraction
            waypoint_joints = self.solve_ik_for_fixed_orientation(
                x,
                y,
                waypoint_z,
                orientation,
                reference_joints=previous_joints,
                label=f"{candidate['candidate_id']} world-vertical waypoint {idx}",
                store_target=False,
            )
            if waypoint_joints is None:
                self.get_logger().error(
                    f"{candidate['candidate_id']} world-vertical descent IK failed "
                    f"at waypoint {idx}/{GRASP_CARTESIAN_WAYPOINTS}"
                )
                return False
            previous_joints = waypoint_joints
            point = JointTrajectoryPoint()
            point.positions = list(waypoint_joints)
            duration_sec = 0.9 + idx * 0.9
            point.time_from_start = Duration(
                sec=int(duration_sec),
                nanosec=int((duration_sec % 1.0) * 1e9),
            )
            points.append(point)
            candidate["grasp_joints"] = list(waypoint_joints)

        final_pose = self.make_task_pose(x, y, end_z, orientation)
        trajectory = JointTrajectory()
        trajectory.joint_names = list(self.joint_names)
        trajectory.points = points
        self.get_logger().info(
            f"Executing {candidate['candidate_id']} as one smooth world-frame vertical "
            f"descent trajectory: x={x:.3f} y={y:.3f} z={start_z:.3f}->{end_z:.3f}, "
            f"waypoints={len(points)}, approach_axis=({candidate['approach_axis'][0]:.3f}, "
            f"{candidate['approach_axis'][1]:.3f}, {candidate['approach_axis'][2]:.3f}), "
            f"world_down_deviation={candidate['approach_deviation_deg']:.2f} deg"
        )
        if not self.execute_follow_joint_trajectory(
            trajectory,
            list(points[-1].positions),
            f"{candidate['candidate_id']} smooth vertical descent",
            task_target_pose=final_pose,
        ):
            return False
        if self.wait_for_capture_confirmation(f"{candidate['candidate_id']} final vertical descent"):
            self.hold_current_arm_pose(f"{candidate['candidate_id']} capture hold before close")
            self.get_logger().info(
                f"{candidate['candidate_id']} captured tool inside gripper zone after "
                "smooth descent; no further arm corrections will be sent before close"
            )
            return True

        self.get_logger().warn(
            f"{candidate['candidate_id']} completed smooth vertical descent but never "
            "latched the hammer capture zone; refusing to continue to close"
        )
        return False

    def execute_vertical_candidate_tests(self):
        tested = self.vertical_grasp_candidates[:MAX_LIVE_VERTICAL_CANDIDATES]
        if not tested:
            self.get_logger().error("No vertical grasp candidates available for execution")
            return False
        candidate = tested[0]
        self.apply_grasp_candidate(candidate)
        candidate_id = candidate["candidate_id"]
        self.get_logger().info(
            f"Executing selected vertical grasp candidate without live scene cycling: "
            f"shortlist_size={len(tested)}, "
            f"selected={candidate_id}, roll={candidate['roll_deg']} deg, "
            f"target=({candidate['target'][0]:.3f}, {candidate['target'][1]:.3f}, {candidate['target'][2]:.3f}), "
            f"approach_axis=({candidate['approach_axis'][0]:.3f}, "
            f"{candidate['approach_axis'][1]:.3f}, {candidate['approach_axis'][2]:.3f}), "
            f"closing_axis=({candidate['closing_axis'][0]:.3f}, "
            f"{candidate['closing_axis'][1]:.3f}, {candidate['closing_axis'][2]:.3f}), "
            f"shaft_vs_closing_angle={candidate['shaft_closing_angle_deg']:.2f} deg, "
            f"world_down_deviation={candidate['approach_deviation_deg']:.2f} deg, "
            f"cost={candidate['cost']:.3f}, joints={[round(j, 3) for j in candidate['grasp_joints']]}"
        )
        return self.execute_candidate_vertical_descent(candidate)

    def execute_pregrasp_approach(self):
        target_pose = self.task_target_pose("pregrasp")
        result = self.execute_single_solution_to_target(
            target_pose,
            "pregrasp",
            planning_time=PLANNING_TIME_SEC,
            velocity_scale=VELOCITY_SCALE,
            acceleration_scale=ACCELERATION_SCALE,
        )
        self.log_phase_result("pregrasp", result)
        return bool(
            result["ik_success"]
            and result["plan_success"]
            and result["execution_success"]
        )

    def direct_joint_duration(self, joint_positions, min_sec=4.0, max_sec=12.0, gain=3.0):
        current = self.current_arm_positions()
        max_delta = max(abs(goal - start) for goal, start in zip(joint_positions, current))
        return max(min_sec, min(max_sec, min_sec + (max_delta * gain)))

    def execute_lift_up(self):
        if self.lift_pose is None:
            self.get_logger().error("Lift pose unavailable")
            return False
        pre_lift_center = self.tool_collision_center() if self.physics_grasp_mode else None
        result = self.execute_single_solution_to_target(
            self.lift_pose,
            "lift",
            planning_time=PLANNING_TIME_SEC,
            velocity_scale=VELOCITY_SCALE,
            acceleration_scale=ACCELERATION_SCALE,
        )
        self.log_phase_result("lift", result)
        ok = bool(
            result["ik_success"]
            and result["plan_success"]
            and result["execution_success"]
        )
        if ok and self.physics_grasp_mode:
            return self.verify_physics_capture_after_lift("lift", pre_lift_center)
        return ok

    def execute_mini_lift(self):
        if not self.physics_grasp_mode:
            return True
        if self.mini_lift_pose is None:
            self.get_logger().error("Mini-lift pose unavailable")
            return False
        pre_lift_center = self.tool_collision_center()
        result = self.execute_single_solution_to_target(
            self.mini_lift_pose,
            "mini_lift",
            planning_time=PLANNING_TIME_SEC,
            velocity_scale=VELOCITY_SCALE,
            acceleration_scale=ACCELERATION_SCALE,
        )
        self.log_phase_result("mini_lift", result)
        if not (
            result["ik_success"]
            and result["plan_success"]
            and result["execution_success"]
        ):
            return False
        return self.verify_physics_capture_after_lift("mini_lift", pre_lift_center)

    def execute_place_hover(self):
        if self.place_hover_pose is None:
            self.get_logger().error("Place hover target unavailable")
            return False
        result = self.execute_single_solution_to_target(
            self.place_hover_pose,
            "place_hover",
            planning_time=PLANNING_TIME_SEC,
            velocity_scale=VELOCITY_SCALE,
            acceleration_scale=ACCELERATION_SCALE,
        )
        self.log_phase_result("place_hover", result)
        return bool(
            result["ik_success"]
            and result["plan_success"]
            and result["execution_success"]
        )

    def execute_place_lower(self):
        if self.place_lower_pose is None:
            self.get_logger().error("Place lower target unavailable")
            return False
        result = self.execute_single_solution_to_target(
            self.place_lower_pose,
            "place",
            planning_time=PLANNING_TIME_SEC,
            velocity_scale=VELOCITY_SCALE,
            acceleration_scale=ACCELERATION_SCALE,
        )
        self.log_phase_result("place", result)
        return bool(
            result["ik_success"]
            and result["plan_success"]
            and result["execution_success"]
        )

    def tool_collision_center(self):
        if self.tool_pose is None:
            return None
        offset = self.tool_config["collision_center_offset"]
        return (
            float(self.tool_pose.x) + offset[0],
            float(self.tool_pose.y) + offset[1],
            float(self.tool_pose.z) + offset[2],
        )

    def hammer_model_pose(self):
        if self.tool_pose is None or self.tool_orientation is None:
            return None
        pose = Pose()
        pose.position.x = float(self.tool_pose.x)
        pose.position.y = float(self.tool_pose.y)
        pose.position.z = float(self.tool_pose.z)
        pose.orientation.x = float(self.tool_orientation.x)
        pose.orientation.y = float(self.tool_orientation.y)
        pose.orientation.z = float(self.tool_orientation.z)
        pose.orientation.w = float(self.tool_orientation.w)
        return pose

    def contact_summary(self):
        age = time.monotonic() - self.latest_contact_time
        fresh_contacts = age <= 1.0
        rg6_contacts = []
        ground_contacts = []
        for contact in self.latest_contacts:
            names = [
                contact.collision1.name.lower(),
                contact.collision2.name.lower(),
            ]
            if any("rg6" in name for name in names):
                rg6_contacts.append(
                    (contact.collision1.name, contact.collision2.name, len(contact.positions))
                )
            if any("ground" in name for name in names):
                ground_contacts.append(
                    (contact.collision1.name, contact.collision2.name, len(contact.positions))
                )
        return fresh_contacts, rg6_contacts, ground_contacts

    def grasp_alignment_snapshot(self, label):
        center = self.tool_collision_center()
        grasp_pose = self.get_link_pose(GRASP_TIP_LINK)
        hammer_pose = self.hammer_model_pose()
        hammer_axis = self.hammer_shaft_axis_world()
        capture_status = self.capture_zone_status()
        handle_to_jaw_angle_deg = float("inf")
        local_center = None
        lateral_offset_error = float("inf")
        vertical_offset_error = float("inf")
        between_prongs = False
        closing_axis = None
        if grasp_pose is not None:
            grasp_orientation = (
                float(grasp_pose.orientation.w),
                float(grasp_pose.orientation.x),
                float(grasp_pose.orientation.y),
                float(grasp_pose.orientation.z),
            )
            closing_axis = self.closing_axis_world(grasp_orientation)
            handle_to_jaw_angle_deg = self._vector_angle_deg(hammer_axis, closing_axis)
        if capture_status is not None:
            local_center = capture_status["local_center"]
            lateral_offset_error = abs(local_center[1] - CAPTURE_ZONE_CENTER_LOCAL[1])
            vertical_offset_error = abs(local_center[2] - CAPTURE_ZONE_CENTER_LOCAL[2])
            between_prongs = bool(capture_status["inside"])
        self.get_logger().info(
            f"{label} alignment: hammer_pose={self.pose_to_text(hammer_pose)}, "
            f"handle_center={center}, handle_axis_world=({hammer_axis[0]:.3f}, "
            f"{hammer_axis[1]:.3f}, {hammer_axis[2]:.3f}), "
            f"jaw_closing_axis_world="
            f"{f'({closing_axis[0]:.3f}, {closing_axis[1]:.3f}, {closing_axis[2]:.3f})' if closing_axis is not None else 'unavailable'}, "
            f"handle_to_jaw_angle_deg={handle_to_jaw_angle_deg:.2f}, "
            f"handle_center_in_gripper={local_center}, "
            f"lateral_offset_error={lateral_offset_error:.4f}, "
            f"vertical_offset_error={vertical_offset_error:.4f}, "
            f"between_prongs={between_prongs}"
        )
        return {
            "hammer_pose": hammer_pose,
            "handle_center": center,
            "handle_axis_world": hammer_axis,
            "jaw_closing_axis_world": closing_axis,
            "handle_to_jaw_angle_deg": handle_to_jaw_angle_deg,
            "handle_center_in_gripper": local_center,
            "lateral_offset_error": lateral_offset_error,
            "vertical_offset_error": vertical_offset_error,
            "between_prongs": between_prongs,
            "capture_status": capture_status,
        }

    def log_grasp_diagnostics(self, label):
        center = self.tool_collision_center()
        grasp_pose = self.get_link_pose(GRASP_TIP_LINK)
        alignment = self.grasp_alignment_snapshot(label)
        finger_links = [
            "rg6_finger_1_finger_tip",
            "rg6_finger_1_flex_finger",
            "rg6_finger_2_finger_tip",
            "rg6_finger_2_flex_finger",
        ]
        pose_parts = []
        min_center_distance = float("inf")
        if center is not None:
            cx, cy, cz = center
            self.get_logger().info(
                f"{label} {self.tool_config['label']} collision center estimate: "
                f"x={cx:.4f} y={cy:.4f} z={cz:.4f}, "
                f"half_extents={self.tool_config['collision_half_extents']}"
            )
        if grasp_pose is not None:
            self.get_logger().info(
                f"{label} {GRASP_TIP_LINK} pose: "
                f"x={grasp_pose.position.x:.4f} y={grasp_pose.position.y:.4f} "
                f"z={grasp_pose.position.z:.4f} q=("
                f"{grasp_pose.orientation.x:.4f}, {grasp_pose.orientation.y:.4f}, "
                f"{grasp_pose.orientation.z:.4f}, {grasp_pose.orientation.w:.4f})"
            )
        for link_name in finger_links:
            pose = self.get_link_pose(link_name)
            if pose is None:
                pose_parts.append(f"{link_name}=unavailable")
                continue
            if center is not None:
                dist = math.sqrt(
                    (pose.position.x - center[0]) ** 2
                    + (pose.position.y - center[1]) ** 2
                    + (pose.position.z - center[2]) ** 2
                )
                min_center_distance = min(min_center_distance, dist)
                pose_parts.append(
                    f"{link_name}=(x={pose.position.x:.4f}, y={pose.position.y:.4f}, "
                    f"z={pose.position.z:.4f}, center_dist={dist:.4f})"
                )
            else:
                pose_parts.append(
                    f"{link_name}=(x={pose.position.x:.4f}, y={pose.position.y:.4f}, "
                    f"z={pose.position.z:.4f})"
                )
        if pose_parts:
            self.get_logger().info(f"{label} finger poses: " + "; ".join(pose_parts))
        fresh_contacts, rg6_contacts, ground_contacts = self.contact_summary()
        actual_gripper = self.current_joint_positions.get("rg6_joint")
        self.get_logger().info(
            f"{label} gripper state: commanded={self.last_gripper_command}, "
            f"actual_rg6_joint={actual_gripper}, "
            f"min_finger_link_center_distance={min_center_distance:.4f}, "
            f"fresh_contacts={fresh_contacts}, rg6_contact_count={len(rg6_contacts)}, "
            f"ground_contact_count={len(ground_contacts)}, rg6_contacts={rg6_contacts[:4]}"
        )
        return {
            "fresh_contacts": fresh_contacts,
            "rg6_contact_count": len(rg6_contacts),
            "ground_contact_count": len(ground_contacts),
            "min_finger_link_center_distance": min_center_distance,
            "alignment": alignment,
        }

    def send_physics_close_sequence(self):
        self.get_logger().info(
            f"PHYSICS_GRASP_MODE: settling for {PHYSICS_PRE_CLOSE_SETTLE_SEC:.2f}s before close"
        )
        time.sleep(PHYSICS_PRE_CLOSE_SETTLE_SEC)
        for command in PHYSICS_CLOSE_COMMAND_STEPS:
            self.publish_gripper(command)
            self.get_logger().info(
                f"PHYSICS_GRASP_MODE close step sent: command={command:.3f}, "
                f"settle={PHYSICS_CLOSE_STEP_SETTLE_SEC:.2f}s"
            )
            time.sleep(PHYSICS_CLOSE_STEP_SETTLE_SEC)
        time.sleep(PHYSICS_POST_CLOSE_SETTLE_SEC)

    def verify_physics_capture_after_lift(self, label, pre_lift_center):
        post_lift_center = self.tool_collision_center()
        alignment = self.grasp_alignment_snapshot(label)
        fresh_contacts, rg6_contacts, ground_contacts = self.contact_summary()
        if pre_lift_center is None or post_lift_center is None:
            self.get_logger().error(
                f"{label}: missing hammer center estimate; cannot verify physics capture"
            )
            return False
        delta_z = float(post_lift_center[2]) - float(pre_lift_center[2])
        between_prongs = bool(alignment["between_prongs"])
        ground_clear = len(ground_contacts) == 0
        success = (
            delta_z >= PHYSICS_CAPTURE_MIN_LIFT_M
            and between_prongs
            and ground_clear
        )
        self.get_logger().info(
            f"{label} physics capture check: pre_lift_center={pre_lift_center}, "
            f"post_lift_center={post_lift_center}, delta_z={delta_z:.4f} m, "
            f"between_prongs={between_prongs}, fresh_contacts={fresh_contacts}, "
            f"rg6_contact_count={len(rg6_contacts)}, ground_contact_count={len(ground_contacts)}, "
            f"success={success}"
        )
        return success

    def solve_place_targets(self, reference_joints=None):
        top_z = PLACE_PLATFORM_TOP_Z
        hover_z = top_z + 0.22
        lower_z = top_z + 0.10
        release_z = top_z + PLACE_RELEASE_CLEARANCE_Z
        carry_orientation = None
        if self.active_grasp_candidate is not None:
            carry_orientation = self.active_grasp_candidate["orientation"]
        if reference_joints is None:
            reference_joints = self.current_arm_positions()
        candidates = [
            (PLACE_PLATFORM_POSE[0], PLACE_PLATFORM_POSE[1]),
            (PLACE_PLATFORM_POSE[0] + 0.05, PLACE_PLATFORM_POSE[1]),
            (PLACE_PLATFORM_POSE[0] - 0.05, PLACE_PLATFORM_POSE[1]),
        ]
        ranked = []
        for x, y in candidates:
            if carry_orientation is not None:
                hover = self.solve_ik_for_fixed_orientation(
                    x,
                    y,
                    hover_z,
                    carry_orientation,
                    reference_joints=reference_joints,
                    label="place hover",
                )
                lower = self.solve_ik_for_fixed_orientation(
                    x,
                    y,
                    lower_z,
                    carry_orientation,
                    reference_joints=hover or reference_joints,
                    label="place lower",
                )
            else:
                hover = self.solve_ik_for_pose(
                    x, y, hover_z, reference_joints=reference_joints, label="place hover"
                )
                lower = self.solve_ik_for_pose(
                    x, y, lower_z, reference_joints=hover or reference_joints, label="place lower"
                )
            if hover and lower:
                hover_pose = (
                    self.make_task_pose(x, y, hover_z, carry_orientation)
                    if carry_orientation is not None
                    else self.task_target_pose("place hover")
                )
                lower_pose = (
                    self.make_task_pose(x, y, lower_z, carry_orientation)
                    if carry_orientation is not None
                    else self.task_target_pose("place lower")
                )
                score = (
                    self.joint_distance_cost(hover, reference_joints)
                    + self.joint_distance_cost(lower, hover)
                    + 0.15 * abs(self.angular_distance(float(hover[6]), float(reference_joints[6])))
                )
                release_pose = Pose()
                release_pose.position.x = x
                release_pose.position.y = y
                release_pose.position.z = release_z
                if self.tool_orientation is not None:
                    release_pose.orientation = deepcopy(self.tool_orientation)
                else:
                    release_pose.orientation.w = 1.0
                self.get_logger().info(
                    f"Place box candidate: box_center=({PLACE_PLATFORM_POSE[0]:.3f}, "
                    f"{PLACE_PLATFORM_POSE[1]:.3f}, {PLACE_PLATFORM_POSE[2]:.3f}), "
                    f"box_size={PLACE_PLATFORM_SIZE}, "
                    f"gripper_hover=({x:.3f}, {y:.3f}, {hover_z:.3f}), "
                    f"gripper_lower=({x:.3f}, {y:.3f}, {lower_z:.3f}), "
                    f"release_pose=({release_pose.position.x:.3f}, {release_pose.position.y:.3f}, "
                    f"{release_pose.position.z:.3f}), carry_orientation="
                    f"{[round(value, 4) for value in carry_orientation] if carry_orientation else 'free'}, "
                    f"score={score:.3f}, hover_joints={[round(v, 3) for v in hover]}, "
                    f"lower_joints={[round(v, 3) for v in lower]}"
                )
                ranked.append(
                    {
                        "score": score,
                        "x": x,
                        "y": y,
                        "hover": hover,
                        "lower": lower,
                        "hover_pose": hover_pose,
                        "lower_pose": lower_pose,
                        "release_pose": release_pose,
                    }
                )
        if not ranked:
            return None, None
        ranked.sort(key=lambda item: item["score"])
        best = ranked[0]
        self.place_target = {
            "x": best["x"],
            "y": best["y"],
            "hover_z": hover_z,
            "release_z": lower_z,
        }
        self.place_hover_pose = best["hover_pose"]
        self.place_lower_pose = best["lower_pose"]
        self.place_release_pose = best["release_pose"]
        retreat_pose = deepcopy(best["hover_pose"])
        self.retreat_pose = retreat_pose
        self.pose_plan["place_hover"] = deepcopy(self.place_hover_pose)
        self.pose_plan["place"] = deepcopy(self.place_lower_pose)
        self.pose_plan["retreat"] = deepcopy(self.retreat_pose)
        self.get_logger().info(
            f"Place box target selected: box_center=({PLACE_PLATFORM_POSE[0]:.3f}, "
            f"{PLACE_PLATFORM_POSE[1]:.3f}, {PLACE_PLATFORM_POSE[2]:.3f}), "
            f"box_size={PLACE_PLATFORM_SIZE}, "
            f"gripper_hover=({best['x']:.3f}, {best['y']:.3f}, {hover_z:.3f}), "
            f"gripper_lower=({best['x']:.3f}, {best['y']:.3f}, {lower_z:.3f}), "
            f"release_pose=({best['release_pose'].position.x:.3f}, {best['release_pose'].position.y:.3f}, "
            f"{best['release_pose'].position.z:.3f}), score={best['score']:.3f}"
        )
        return best["hover"], best["lower"]

    def transition(self, state):
        self.state = state
        self.get_logger().info(f"State -> {state}")

    def fail_sequence(self, reason):
        self.transition("FAILED")
        self.get_logger().error(reason)

    def reset_after_failure(self, attempt, reason):
        self.get_logger().warn(
            f"Attempt {attempt} failed: {reason}. Resetting before retry."
        )
        self.tool_attached = False
        self.demo_safe_attachment_active = False
        self.open_gripper()
        self.plan_and_execute([0, 0, 0, 0, 0, 0, 0], "reset home after failure")
        time.sleep(1.0)

    def compute_vertical_grasp_candidates(self):
        center = self.tool_collision_center()
        if center is None:
            return False
        current = self.current_arm_positions()
        candidates = []
        orientations = self.vertical_grasp_orientation_candidates()
        hammer_shaft_axis = self.hammer_shaft_axis_world()
        self.get_logger().info(
            f"Enumerating {len(orientations)} vertical-only grasp orientations "
            f"for {self.tool_config['label']} at handle center=({center[0]:.3f}, "
            f"{center[1]:.3f}, {center[2]:.3f})"
        )
        self.get_logger().info(
            f"Hammer shaft axis in world frame=({hammer_shaft_axis[0]:.3f}, "
            f"{hammer_shaft_axis[1]:.3f}, {hammer_shaft_axis[2]:.3f}); "
            f"RG6 closing axis is {GRASP_TIP_LINK} local +Y"
        )
        for orientation_index, (
            candidate_id,
            orientation,
            roll_deg,
            approach_deviation_deg,
            approach_axis,
        ) in enumerate(orientations):
            closing_axis = self.closing_axis_world(orientation)
            shaft_closing_angle_deg = self._vector_angle_deg(
                hammer_shaft_axis,
                closing_axis,
            )
            if abs(shaft_closing_angle_deg - SHAFT_TO_CLOSING_TARGET_DEG) > SHAFT_TO_CLOSING_TOLERANCE_DEG:
                self.get_logger().warn(
                    f"Vertical IK candidate {candidate_id} rejected: hammer shaft vs RG6 "
                    f"closing-axis angle {shaft_closing_angle_deg:.2f} deg is outside "
                    f"{SHAFT_TO_CLOSING_TARGET_DEG:.1f}±{SHAFT_TO_CLOSING_TOLERANCE_DEG:.1f} deg"
                )
                continue
            target = self.calibrated_grasp_frame_target(orientation)
            if target is None:
                continue
            x, y, z = target
            world_pad_offset = self._rotate_vector_wxyz(
                orientation,
                self.tool_config["pad_center_offset_in_grasp_frame"],
            )
            pregrasp_z = z + self.tool_config["pregrasp_z_offset"]
            pregrasp_joints = self.solve_ik_for_fixed_orientation(
                x,
                y,
                pregrasp_z,
                orientation,
                reference_joints=current,
                label=f"{candidate_id} pregrasp",
                store_target=False,
            )
            if not pregrasp_joints:
                self.get_logger().warn(
                    f"Vertical IK candidate {candidate_id} rejected: no pregrasp IK"
                )
                continue
            grasp_joints = self.solve_ik_for_fixed_orientation(
                x,
                y,
                z,
                orientation,
                reference_joints=pregrasp_joints,
                label=f"{candidate_id} final grasp",
                store_target=False,
            )
            if not grasp_joints:
                self.get_logger().warn(
                    f"Vertical IK candidate {candidate_id} rejected: no final grasp IK"
                )
                continue
            link4_x = self.link_x_for_joints(grasp_joints, "maira7M_link4")
            joint_cost = self.joint_distance_cost(grasp_joints, pregrasp_joints)
            posture = self.posture_penalty(grasp_joints, link4_x)
            wrist_delta = abs(
                self.angular_distance(float(grasp_joints[6]), float(pregrasp_joints[6]))
            )
            cost = joint_cost + posture + 0.05 * orientation_index
            pregrasp_pose = self.make_task_pose(x, y, pregrasp_z, orientation)
            grasp_pose = self.make_task_pose(x, y, z, orientation)
            candidate = {
                "candidate_id": candidate_id,
                "orientation": orientation,
                "roll_deg": roll_deg,
                "approach_deviation_deg": approach_deviation_deg,
                "approach_axis": approach_axis,
                "closing_axis": closing_axis,
                "shaft_closing_angle_deg": shaft_closing_angle_deg,
                "target": (x, y, z),
                "world_pad_offset": world_pad_offset,
                "pregrasp_joints": pregrasp_joints,
                "grasp_joints": grasp_joints,
                "pregrasp_pose": pregrasp_pose,
                "grasp_pose": grasp_pose,
                "joint_cost": joint_cost,
                "posture": posture,
                "link4_x": link4_x,
                "wrist_delta": wrist_delta,
                "cost": cost,
            }
            candidates.append(candidate)
            self.get_logger().info(
                f"Vertical IK candidate {candidate_id}: solved roll={roll_deg} deg, "
                f"orientation={[round(v, 4) for v in orientation]}, "
                f"approach_axis=({approach_axis[0]:.3f}, {approach_axis[1]:.3f}, {approach_axis[2]:.3f}), "
                f"closing_axis=({closing_axis[0]:.3f}, {closing_axis[1]:.3f}, {closing_axis[2]:.3f}), "
                f"shaft_vs_closing_angle={shaft_closing_angle_deg:.2f} deg, "
                f"world_down_deviation={approach_deviation_deg:.2f} deg, "
                f"target=({x:.3f}, {y:.3f}, {z:.3f}), "
                f"pad_offset_world=({world_pad_offset[0]:.3f}, {world_pad_offset[1]:.3f}, {world_pad_offset[2]:.3f}), "
                f"joint_cost={joint_cost:.3f}, posture={posture:.3f}, "
                f"link4_x={link4_x:.3f}, wrist_delta={wrist_delta:.3f}, "
                f"total_cost={cost:.3f}, "
                f"grasp_joints={[round(j, 3) for j in grasp_joints]}"
            )

        if not candidates:
            self.get_logger().error("No valid world-frame vertical hammer grasp IK candidates found")
            return False
        candidates.sort(
            key=lambda item: (
                abs(item["shaft_closing_angle_deg"] - SHAFT_TO_CLOSING_TARGET_DEG),
                item["cost"],
                -item["link4_x"],
            )
        )
        self.vertical_grasp_candidates = candidates
        kept = ", ".join(
            f"{candidate['candidate_id']}(cost={candidate['cost']:.3f})"
            for candidate in candidates[:MAX_LIVE_VERTICAL_CANDIDATES]
        )
        self.get_logger().info(
            f"Kept {len(candidates)} valid world-frame vertical IK candidates; "
            f"live-test shortlist: {kept}"
        )
        return True

    def compute_motion_targets(self):
        self.task_targets = {}
        self.vertical_grasp_candidates = []
        self.active_grasp_candidate = None
        self.phase_reports = {}
        self.pose_plan = {}
        self.reset_capture_zone_state()
        self.approach_start_handle_center = self.tool_collision_center()
        preferred_orientation = self.tool_config.get("preferred_grasp_orientation")
        if preferred_orientation is not None:
            if not self.compute_vertical_grasp_candidates():
                return False
            self.apply_grasp_candidate(self.vertical_grasp_candidates[0])
            x = self.grasp_pose.position.x
            y = self.grasp_pose.position.y
            z = self.grasp_pose.position.z
        else:
            grasp_offset = self.tool_config["grasp_offset"]
            x = self.tool_pose.x + grasp_offset[0]
            y = self.tool_pose.y + grasp_offset[1]
            z = self.tool_pose.z + grasp_offset[2]
            pregrasp_z = z + self.tool_config["pregrasp_z_offset"]
            self.pregrasp_pose = Pose()
            self.pregrasp_pose.position.x = float(x)
            self.pregrasp_pose.position.y = float(y)
            self.pregrasp_pose.position.z = float(pregrasp_z)
            self.grasp_pose = Pose()
            self.grasp_pose.position.x = float(x)
            self.grasp_pose.position.y = float(y)
            self.grasp_pose.position.z = float(z)
        current = self.current_arm_positions()

        self.get_logger().info(
            f"Scene configuration: source_platform_pose={SOURCE_PLATFORM_POSE} "
            f"source_platform_size={SOURCE_PLATFORM_SIZE}, "
            f"hammer_pose_source={self.tool_pose_source}, hammer_entity_name={self.tool_entity_name}, "
            f"hammer_spawn_pose=({self.tool_pose.x:.3f}, {self.tool_pose.y:.3f}, {self.tool_pose.z:.3f}), "
            f"place_platform_pose={PLACE_PLATFORM_POSE}, place_platform_size={PLACE_PLATFORM_SIZE}"
        )
        self.get_logger().info(
            f"Tool found at model origin x={self.tool_pose.x:.3f} "
            f"y={self.tool_pose.y:.3f} z={self.tool_pose.z:.3f}; "
            f"using {self.tool_config['label']} grasp target x={x:.3f} y={y:.3f} z={z:.3f}"
        )
        self.get_logger().info("Solving scored IK for pick and place poses...")

        if preferred_orientation is not None:
            self.get_logger().info(
                f"Selected best geometry-valid vertical candidate {self.active_grasp_candidate['candidate_id']} "
                "for the live scene. No other candidates will be executed physically."
            )
        else:
            self.pregrasp_joints = self.solve_ik_for_pose(
                x,
                y,
                self.pregrasp_pose.position.z,
                reference_joints=current,
                label="pregrasp",
            )
        if not self.pregrasp_joints:
            return False
        pregrasp_target = self.task_target_pose("pregrasp")
        if pregrasp_target is not None:
            self.pregrasp_pose.orientation = pregrasp_target.orientation
        pregrasp_orientation = self.task_targets.get("pregrasp", {}).get("orientation")
        if pregrasp_orientation is None:
            return False
        if preferred_orientation is None:
            self.grasp_joints = self.solve_ik_for_fixed_orientation(
                x,
                y,
                self.grasp_pose.position.z,
                pregrasp_orientation,
                reference_joints=self.pregrasp_joints,
                label="grasp",
            )
            if not self.grasp_joints:
                self.get_logger().warn(
                    "Fixed-orientation vertical grasp IK failed; falling back to scored grasp IK"
                )
                self.grasp_joints = self.solve_ik_for_pose(
                    x,
                    y,
                    self.grasp_pose.position.z,
                    reference_joints=self.pregrasp_joints,
                    label="grasp",
                )
        if not self.grasp_joints:
            return False
        grasp_target = self.task_target_pose("grasp")
        if grasp_target is not None:
            self.grasp_pose.orientation = grasp_target.orientation
        self.get_logger().info(
            "Grasp orientation matched to reachable pregrasp orientation for vertical descent"
        )
        lift_z = min(
            float(self.pregrasp_pose.position.z),
            float(self.grasp_pose.position.z) + 0.14,
        )
        grasp_orientation = self.task_targets.get("grasp", {}).get("orientation")
        self.lift_pose = self.make_task_pose(
            float(self.grasp_pose.position.x),
            float(self.grasp_pose.position.y),
            lift_z,
            grasp_orientation,
        )
        self.mini_lift_pose = self.make_task_pose(
            float(self.grasp_pose.position.x),
            float(self.grasp_pose.position.y),
            float(self.grasp_pose.position.z) + PHYSICS_MINI_LIFT_DELTA_Z,
            grasp_orientation,
        )
        self.pose_plan["pregrasp"] = deepcopy(self.pregrasp_pose)
        self.pose_plan["grasp"] = deepcopy(self.grasp_pose)
        self.pose_plan["mini_lift"] = deepcopy(self.mini_lift_pose)
        self.pose_plan["lift"] = deepcopy(self.lift_pose)
        self.place_hover_joints = None
        self.place_release_joints = None
        self.place_target = None
        self.place_release_pose = None
        self.place_hover_pose = None
        self.place_lower_pose = None
        self.mini_lift_pose = None
        self.retreat_pose = None
        return True

    def ensure_place_targets(self, reference_joints=None):
        if self.place_hover_pose is not None and self.place_lower_pose is not None:
            return True
        self.get_logger().info("Solving place-box targets on demand before transfer...")
        self.place_hover_joints, self.place_release_joints = self.solve_place_targets(
            reference_joints=reference_joints or self.current_arm_positions()
        )
        return bool(self.place_hover_pose and self.place_lower_pose)

    def execute_retreat(self):
        if self.retreat_pose is None:
            self.get_logger().error("Retreat pose unavailable")
            return False
        result = self.execute_single_solution_to_target(
            self.retreat_pose,
            "retreat",
            planning_time=PLANNING_TIME_SEC,
            velocity_scale=VELOCITY_SCALE,
            acceleration_scale=ACCELERATION_SCALE,
        )
        self.log_phase_result("retreat", result)
        return bool(
            result["ik_success"]
            and result["plan_success"]
            and result["execution_success"]
        )

    def execute_pick_place_steps(self):
        steps = [
            ("HOME", lambda: self.move_home_if_needed("home position")),
            ("OPEN_GRIPPER", self.open_gripper),
            ("PREGRASP", self.execute_pregrasp_approach),
            ("GRASP", self.execute_grasp_descent),
            ("CLOSE_GRIPPER", self.close_gripper),
        ]
        if self.physics_grasp_mode:
            steps.append(("MINI_LIFT", self.execute_mini_lift))
        steps.extend(
            [
                ("LIFT", self.execute_lift_up),
                ("PLACE_PLAN", self.ensure_place_targets),
                ("PLACE_HOVER", self.execute_place_hover),
                ("PLACE_LOWER", self.execute_place_lower),
                ("OPEN_AND_RELEASE", self.open_and_release),
                ("PLACE_RETREAT", self.execute_retreat),
                ("HOME_FINAL", lambda: self.move_home_if_needed("return home")),
            ]
        )

        for state, action in steps:
            if self._stop_event.is_set():
                return False
            self.transition(state)
            stage_start = time.monotonic()
            if not action():
                self.get_logger().error(f"State {state} failed")
                return False
            self.stage_timings[state] = time.monotonic() - stage_start
            self.get_logger().info(
                f"Stage timing {state}: {self.stage_timings[state]:.2f}s"
            )
        return True

    def wait_for_tool_and_joint_state(self):
        last_log = 0.0
        while not self._stop_event.is_set():
            tool_ready = (
                self.tool_pose is not None
                or self.point_reach_test_mode
                or self.ik_fk_review_mode
            )
            if tool_ready and self.joint_state_received:
                return True
            now = time.monotonic()
            if now - last_log > 2.0:
                if not tool_ready:
                    self.try_refresh_tool_pose_from_ros_topic()
                    self.get_logger().info("Waiting for tool pose...")
                if not self.joint_state_received:
                    self.get_logger().info("Waiting for joint states...")
                last_log = now
            time.sleep(0.1)
        return False

    def wait_for_manual_start_if_needed(self):
        if not self.manual_start_gate:
            return True
        self.get_logger().info(
            "Visual verification mode ready. Robot, tool pose, and joint states are "
            "available. Publish std_msgs/Bool true on /maira_tool_handover/start_demo "
            "to begin motion."
        )
        while not self._stop_event.is_set():
            if self._manual_start_event.is_set():
                return True
            time.sleep(0.1)
        return False

    def run_sequence(self):
        if self._sequence_started:
            return
        self._sequence_started = True

        if not self.wait_for_tool_and_joint_state():
            return

        if not self.wait_for_manual_start_if_needed():
            return

        time.sleep(POST_MANUAL_START_SETTLE_SEC)
        self.sequence_motion_start_time = time.monotonic()
        self.log_robot_model_summary()
        if self.physics_grasp_mode:
            self.get_logger().warn(
                "PHYSICS_GRASP_MODE audit: fake_attach disabled=yes, "
                "fallback_attach disabled=yes, attached_tool_pose_update disabled=yes, "
                "SetEntityPose carry disabled=yes. Hammer must move only by Gazebo physics."
            )
        if not self.add_platform_collision_objects():
            self.fail_sequence("Could not add source/place platform collision objects.")
            return
        if self.ik_fk_review_mode:
            if self.run_ik_fk_review():
                self.transition("DONE")
            else:
                self.fail_sequence("IK/FK review failed.")
            return
        if self.point_reach_test_mode:
            if self.run_point_reach_tests():
                self.transition("DONE")
                total_runtime = time.monotonic() - self.sequence_motion_start_time
                self.get_logger().info(
                    f"Collision-aware point-reaching diagnostic complete. "
                    f"total_runtime={total_runtime:.2f}s stage_timings="
                    f"{{{', '.join(f'{k}:{v:.2f}s' for k, v in self.stage_timings.items())}}}"
                )
            else:
                self.fail_sequence("Collision-aware point-reaching diagnostic failed.")
            return

        max_attempts = 1 if self.manual_start_gate else MAX_PICK_PLACE_ATTEMPTS
        for attempt in range(1, max_attempts + 1):
            if self._stop_event.is_set():
                return
            self.current_attempt_index = attempt - 1
            self.transition(f"ATTEMPT_{attempt}")
            self.get_logger().info(
                f"IK acquisition started for attempt {attempt}: tool_pose=("
                f"{self.tool_pose.x:.3f}, {self.tool_pose.y:.3f}, {self.tool_pose.z:.3f})"
            )
            if not self.compute_motion_targets():
                self.get_logger().error(
                    f"IK acquisition failed for attempt {attempt}; no arm commands will be sent"
                )
                self.reset_after_failure(attempt, "IK target generation failed")
                continue
            self.get_logger().info(
                f"Attempt {attempt}: IK acquisition succeeded. "
                f"Chosen pregrasp joints={[round(j, 3) for j in self.pregrasp_joints]}, "
                f"grasp joints={[round(j, 3) for j in self.grasp_joints]}. "
                "Arm commands are now unlocked."
            )
            if self.execute_pick_place_steps():
                self.transition("DONE")
                total_runtime = time.monotonic() - self.sequence_motion_start_time
                first_motion_delay = None
                if self.first_arm_command_time is not None:
                    first_motion_delay = self.first_arm_command_time - self.sequence_motion_start_time
                self.get_logger().info(
                    f"Pick and place complete! first_motion_delay="
                    f"{first_motion_delay:.2f}s total_runtime={total_runtime:.2f}s "
                    f"stage_timings={{{', '.join(f'{k}:{v:.2f}s' for k, v in self.stage_timings.items())}}}"
                    if first_motion_delay is not None
                    else f"Pick and place complete! total_runtime={total_runtime:.2f}s "
                    f"stage_timings={{{', '.join(f'{k}:{v:.2f}s' for k, v in self.stage_timings.items())}}}"
                )
                return
            if attempt < max_attempts:
                self.reset_after_failure(attempt, "motion/planning/execution failure")

        self.fail_sequence(
            f"Pick and place failed after {max_attempts} attempts."
        )

    def open_gripper(self):
        self.publish_gripper(GRIPPER_OPEN_COMMAND)
        self.get_logger().info("Gripper opened")
        return True

    def close_gripper(self):
        if self.capture_zone_latched_local_center is not None:
            latched = self.capture_zone_latched_local_center
            self.get_logger().info(
                f"Closing from latched capture zone center in {GRASP_TIP_LINK}: "
                f"({latched[0]:.4f}, {latched[1]:.4f}, {latched[2]:.4f})"
            )
        pre_close_displacement = self.pre_close_hammer_displacement()
        self.get_logger().info(
            f"Pre-close hammer displacement from approach start: "
            f"{pre_close_displacement:.4f} m "
            f"(threshold={PRE_CLOSE_MAX_HAMMER_DISPLACEMENT_M:.4f} m)"
        )
        if pre_close_displacement > PRE_CLOSE_MAX_HAMMER_DISPLACEMENT_M:
            self.get_logger().error(
                "Refusing to close because the hammer was shoved/toppled before grasp. "
                f"Measured displacement={pre_close_displacement:.4f} m"
            )
            return False
        self.log_grasp_diagnostics("before close")
        if self.physics_grasp_mode:
            self.send_physics_close_sequence()
        else:
            self.publish_gripper(GRIPPER_CLOSE_COMMAND)
            self.get_logger().info(f"Gripper close command sent: {GRIPPER_CLOSE_COMMAND:.3f}")
            time.sleep(GRIPPER_CLOSE_SETTLE_SEC)
        close_diagnostics = self.log_grasp_diagnostics("after close")
        actual_gripper = self.current_joint_positions.get("rg6_joint")
        close_threshold_satisfied = (
            actual_gripper is not None and actual_gripper >= DEMO_SAFE_MIN_CLOSE_POSITION
        )
        self.get_logger().info(
            f"Close threshold check: actual_rg6_joint={actual_gripper} "
            f"threshold={DEMO_SAFE_MIN_CLOSE_POSITION:.3f} "
            f"close_threshold_satisfied={close_threshold_satisfied}"
        )
        if close_threshold_satisfied:
            self.get_logger().info(
                "Proceeding to lift path because capture latched and gripper reached "
                "the closed threshold."
            )
        if close_diagnostics["rg6_contact_count"] <= 0:
            self.get_logger().error(
                "Physical grasp did not report fresh Gazebo RG6 contact after close."
            )
            if self.physics_grasp_mode:
                alignment = close_diagnostics.get("alignment") or {}
                between_prongs = bool(alignment.get("between_prongs"))
                min_distance = float(close_diagnostics.get("min_finger_link_center_distance", float("inf")))
                if between_prongs and min_distance <= 0.11:
                    self.get_logger().warn(
                        "PHYSICS_GRASP_MODE: no live contact telemetry, but the handle remains "
                        "between the jaws at close. Proceeding to physical lift verification "
                        "based on real hammer displacement instead of aborting at CLOSE_GRIPPER."
                    )
                    self.tool_attached = False
                    self.demo_safe_attachment_active = False
                    return True
                self.tool_attached = False
                self.demo_safe_attachment_active = False
                self.get_logger().error(
                    "PHYSICS_GRASP_MODE: refusing fake attach after failed close contact check"
                )
                return False
            if close_threshold_satisfied and self.activate_demo_safe_attachment(close_diagnostics):
                return True
            self.tool_attached = False
            self.demo_safe_attachment_active = False
            self.get_logger().error(
                "No physical contact and demo-safe fallback could not be activated "
                "after the close threshold check. Not marking tool as attached."
            )
            return False
        self.tool_attached = True
        self.demo_safe_attachment_active = False
        self.get_logger().info(
            "Physical RG6 contact observed; continuing without demo-safe pose follower"
        )
        return True

    def open_and_release(self):
        self.publish_gripper(GRIPPER_OPEN_COMMAND)
        if self.physics_grasp_mode:
            self.tool_attached = False
            self.demo_safe_attachment_active = False
            time.sleep(PHYSICS_RELEASE_SETTLE_SEC)
            self.get_logger().info(
                "PHYSICS_GRASP_MODE: gripper opened for physical release; no scripted hammer detach was used"
            )
            self.grasp_alignment_snapshot("after release")
            return True
        time.sleep(0.4)
        released = self.release_tool_to_place_pose()
        self.get_logger().info(f"Gripper opened for release (tool_released={released})")
        return released

def main():
    rclpy.init()
    node = MoveItPickPlaceNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.stop()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()

if __name__ == "__main__":
    main()
