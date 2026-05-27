import math
import os
from textwrap import dedent

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, IncludeLaunchDescription, LogInfo, SetEnvironmentVariable, TimerAction
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


ROBOT_BASE_XY = (0.0, 0.0)
ROBOT_BASE_RADIUS_M = 0.30
PLATFORM_CENTER_X = 0.95
PLATFORM_CENTER_Y = 0.00
PLATFORM_CENTER_Z = 0.00
PLATFORM_SIZE_X = 0.60
PLATFORM_SIZE_Y = 0.45
PLATFORM_SIZE_Z = 0.20
TABLE_MARGIN_M = 0.03
TOOL_TOP_Z = PLATFORM_CENTER_Z + (PLATFORM_SIZE_Z / 2.0) + 0.02
TOOL_SPECS = [
    ("wrench", PLATFORM_CENTER_X - 0.18, PLATFORM_CENTER_Y + 0.14, TOOL_TOP_Z, 0.30),
    ("screwdriver", PLATFORM_CENTER_X + 0.00, PLATFORM_CENTER_Y + 0.14, TOOL_TOP_Z, -0.20),
    ("hammer", PLATFORM_CENTER_X + 0.18, PLATFORM_CENTER_Y + 0.08, TOOL_TOP_Z, 0.18),
    ("screw", PLATFORM_CENTER_X - 0.12, PLATFORM_CENTER_Y - 0.14, TOOL_TOP_Z, 1.57),
    ("plier", PLATFORM_CENTER_X + 0.12, PLATFORM_CENTER_Y - 0.14, TOOL_TOP_Z, -0.35),
]
TOOL_MODEL_FILES = {
    "wrench": "validation_dark/wrench_dark.sdf",
    "screw": "validation_dark/screw_dark.sdf",
    "screwdriver": "validation_dark/screwdriver_dark.sdf",
    "hammer": "validation_dark/hammer_dark.sdf",
    "plier": "validation_dark/plier_dark.sdf",
}
OBSERVATION_JOINTS = [3.14159, 0.374381, 3.14159, 1.646922, 0.073406, 1.868554, 0.003056]


def validation_platform_sdf() -> str:
    return dedent(
        f"""
        <sdf version="1.9">
          <model name="validation_platform">
            <static>true</static>
            <self_collide>false</self_collide>
            <link name="link">
              <collision name="collision">
                <geometry>
                  <box>
                    <size>{PLATFORM_SIZE_X:.6f} {PLATFORM_SIZE_Y:.6f} {PLATFORM_SIZE_Z:.6f}</size>
                  </box>
                </geometry>
              </collision>
              <visual name="visual">
                <geometry>
                  <box>
                    <size>{PLATFORM_SIZE_X:.6f} {PLATFORM_SIZE_Y:.6f} {PLATFORM_SIZE_Z:.6f}</size>
                  </box>
                </geometry>
                <material>
                  <ambient>0.35 0.20 0.10 1</ambient>
                  <diffuse>0.45 0.27 0.14 1</diffuse>
                  <specular>0.08 0.08 0.08 1</specular>
                </material>
              </visual>
            </link>
          </model>
        </sdf>
        """
    ).strip()


def preflight_scene() -> None:
    table_min_x = PLATFORM_CENTER_X - (PLATFORM_SIZE_X / 2.0)
    table_max_x = PLATFORM_CENTER_X + (PLATFORM_SIZE_X / 2.0)
    table_min_y = PLATFORM_CENTER_Y - (PLATFORM_SIZE_Y / 2.0)
    table_max_y = PLATFORM_CENTER_Y + (PLATFORM_SIZE_Y / 2.0)
    robot_inside_table = table_min_x <= ROBOT_BASE_XY[0] <= table_max_x and table_min_y <= ROBOT_BASE_XY[1] <= table_max_y
    dx = max(table_min_x - ROBOT_BASE_XY[0], 0.0, ROBOT_BASE_XY[0] - table_max_x)
    dy = max(table_min_y - ROBOT_BASE_XY[1], 0.0, ROBOT_BASE_XY[1] - table_max_y)
    min_distance_to_table = math.hypot(dx, dy)
    table_intersects_robot_base = min_distance_to_table < ROBOT_BASE_RADIUS_M
    table_center_distance = math.hypot(PLATFORM_CENTER_X - ROBOT_BASE_XY[0], PLATFORM_CENTER_Y - ROBOT_BASE_XY[1])

    tools_inside = True
    tools_on_top = True
    for _name, x, y, z, _yaw in TOOL_SPECS:
        inside = (table_min_x + TABLE_MARGIN_M) <= x <= (table_max_x - TABLE_MARGIN_M) and (table_min_y + TABLE_MARGIN_M) <= y <= (table_max_y - TABLE_MARGIN_M)
        on_top = z >= (PLATFORM_CENTER_Z + (PLATFORM_SIZE_Z / 2.0))
        tools_inside = tools_inside and inside
        tools_on_top = tools_on_top and on_top

    print(f"VALIDATION_SCENE_PREFLIGHT robot_base_xy={ROBOT_BASE_XY}")
    print(f"VALIDATION_SCENE_PREFLIGHT table_center={[PLATFORM_CENTER_X, PLATFORM_CENTER_Y, PLATFORM_CENTER_Z]}")
    print(f"VALIDATION_SCENE_PREFLIGHT table_size={[PLATFORM_SIZE_X, PLATFORM_SIZE_Y, PLATFORM_SIZE_Z]}")
    print(f"VALIDATION_SCENE_PREFLIGHT table_footprint_min={[table_min_x, table_min_y]}")
    print(f"VALIDATION_SCENE_PREFLIGHT table_footprint_max={[table_max_x, table_max_y]}")
    print(f"VALIDATION_SCENE_PREFLIGHT min_robot_table_distance_xy={min_distance_to_table:.3f}")
    print(f"VALIDATION_SCENE_PREFLIGHT table_center_distance_xy={table_center_distance:.3f}")
    print(f"VALIDATION_SCENE_PREFLIGHT tool_positions={[(name, round(x, 3), round(y, 3), round(z, 3)) for name, x, y, z, _yaw in TOOL_SPECS]}")

    reasons = []
    if robot_inside_table:
        reasons.append("robot_base_inside_table_footprint")
    if table_intersects_robot_base:
        reasons.append("table_intersects_robot_base_radius")
    if table_center_distance < 0.65:
        reasons.append("table_center_too_close_to_robot_base")
    if not tools_inside:
        reasons.append("tool_outside_tabletop_margin")
    if not tools_on_top:
        reasons.append("tool_below_tabletop")

    if reasons:
        print(f"VALIDATION_SCENE_PREFLIGHT result=FAIL reason={','.join(reasons)}")
        raise RuntimeError(f"Validation scene preflight failed: {', '.join(reasons)}")

    print("VALIDATION_SCENE_PREFLIGHT robot_inside_table_footprint=no")
    print("VALIDATION_SCENE_PREFLIGHT table_intersects_robot_base=no")
    print(f"VALIDATION_SCENE_PREFLIGHT all_tools_inside_tabletop={'yes' if tools_inside else 'no'}")
    print(f"VALIDATION_SCENE_PREFLIGHT all_tools_on_top={'yes' if tools_on_top else 'no'}")
    print("VALIDATION_SCENE_PREFLIGHT result=PASS reason=safe_front_of_robot_layout")


def spawn_entity(name: str, *, model_file: str | None = None, model_string: str | None = None, x: float, y: float, z: float, yaw: float | None = None) -> Node:
    arguments = ["-name", name, "-x", str(x), "-y", str(y), "-z", str(z)]
    if model_file is not None:
        arguments.extend(["-file", model_file])
    if model_string is not None:
        arguments.extend(["-string", model_string])
    if yaw is not None:
        arguments.extend(["-Y", str(yaw)])
    return Node(package="ros_gz_sim", executable="create", output="screen", arguments=arguments)


def generate_launch_description():
    preflight_scene()

    pkg_handover = get_package_share_directory("maira_tool_handover")
    pkg_custom = get_package_share_directory("maira7m_custom")
    models_dir = os.path.join(pkg_handover, "models")
    config_file = os.path.join(pkg_handover, "config", "tool_vision_validation.yaml")

    resource_path = os.path.join(pkg_handover, "models") + ":" + os.path.join(pkg_handover, "..") + ":" + os.path.join(pkg_custom, "..")

    gui_arg = DeclareLaunchArgument("gui", default_value="true")
    run_vision_arg = DeclareLaunchArgument("run_vision", default_value="false")
    send_observation_arg = DeclareLaunchArgument("send_observation_pose", default_value="false")

    robot_bringup = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(pkg_custom, "launch", "maira_rg6_reference_project.launch.py"))
    )

    platform = spawn_entity(
        "validation_platform",
        model_string=validation_platform_sdf(),
        x=PLATFORM_CENTER_X,
        y=PLATFORM_CENTER_Y,
        z=PLATFORM_CENTER_Z,
    )
    tool_nodes = [
        spawn_entity(name, model_file=os.path.join(models_dir, TOOL_MODEL_FILES[name]), x=x, y=y, z=z, yaw=yaw)
        for name, x, y, z, yaw in TOOL_SPECS
    ]

    world_pose_bridge = Node(
        package="ros_gz_bridge",
        executable="parameter_bridge",
        arguments=["/world/empty/pose/info@tf2_msgs/msg/TFMessage[gz.msgs.Pose_V"],
        ros_arguments=["--ros-args", "--param", "qos_overrides./world/empty/pose/info.publisher.durability:=volatile"],
        output="screen",
    )

    clock_bridge = Node(
        package="ros_gz_bridge",
        executable="parameter_bridge",
        arguments=["/clock@rosgraph_msgs/msg/Clock[gz.msgs.Clock"],
        output="screen",
    )

    observation_goal = ExecuteProcess(
        cmd=[
            "ros2",
            "action",
            "send_goal",
            "/arm_controller/follow_joint_trajectory",
            "control_msgs/action/FollowJointTrajectory",
            "{trajectory: {joint_names: ['maira7M_joint1','maira7M_joint2','maira7M_joint3','maira7M_joint4','maira7M_joint5','maira7M_joint6','maira7M_joint7'], points: [{positions: [3.14159, 0.374381, 3.14159, 1.646922, 0.073406, 1.868554, 0.003056], time_from_start: {sec: 24}}]}, goal_time_tolerance: {sec: 24}}",
        ],
        output="screen",
        condition=IfCondition(LaunchConfiguration("send_observation_pose")),
    )

    vision_node = Node(
        package="maira_tool_handover",
        executable="maira_tool_vision_recognition_node",
        name="maira_tool_vision_recognition_node",
        output="screen",
        parameters=[config_file],
        condition=IfCondition(LaunchConfiguration("run_vision")),
    )

    return LaunchDescription(
        [
            gui_arg,
            run_vision_arg,
            send_observation_arg,
            SetEnvironmentVariable("GZ_SIM_RESOURCE_PATH", resource_path),
            SetEnvironmentVariable("IGN_GAZEBO_RESOURCE_PATH", resource_path),
            SetEnvironmentVariable("MAIRA_GZ_GUI", LaunchConfiguration("gui")),
            SetEnvironmentVariable("MAIRA_VISUAL_VERIFY", "1"),
            LogInfo(msg="VALIDATION_SCENE mode: gui-only until explicitly enabled for motion/vision"),
            robot_bringup,
            clock_bridge,
            TimerAction(period=10.0, actions=[platform, *tool_nodes, world_pose_bridge]),
            TimerAction(period=30.0, actions=[observation_goal]),
            TimerAction(period=75.0, actions=[vision_node]),
        ]
    )
