import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription, OpaqueFunction, SetEnvironmentVariable, TimerAction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_ros.actions import Node
from launch.substitutions import EnvironmentVariable


def _assert_clean_session(context):
    import subprocess

    allow_existing = EnvironmentVariable("MAIRA_ALLOW_EXISTING_SIM", default_value="0").perform(context)
    if allow_existing.lower() in ("1", "true", "yes"):
        return []

    current_pid = os.getpid()
    ps = subprocess.run(["ps", "-eo", "pid=,args="], check=False, capture_output=True, text=True)
    stale_patterns = (
        "gz sim",
        "ros2 run ros_gz_sim create",
        "ros2 run controller_manager spawner",
        "moveit_pick_place_node",
        "multi_tool_visual_demo_node",
        "multi_tool_visual_demo",
    )
    offenders = []
    for line in ps.stdout.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        pid_text, _, args = stripped.partition(" ")
        try:
            pid = int(pid_text)
        except ValueError:
            continue
        if pid != current_pid and any(pattern in args for pattern in stale_patterns):
            offenders.append(stripped)
    if offenders:
        details = "\n".join(offenders[:12])
        raise RuntimeError(
            "Refusing to start multi-tool visual demo because stale simulation/controller "
            "processes are already running. Stop them first, or set "
            f"MAIRA_ALLOW_EXISTING_SIM=1 if intentional.\n{details}"
        )
    return []


def _spawn_model(models_dir, name, rel_path, x, y, z, yaw=0.0):
    return Node(
        package="ros_gz_sim",
        executable="create",
        output="screen",
        arguments=[
            "-name",
            name,
            "-file",
            os.path.join(models_dir, rel_path),
            "-x",
            str(x),
            "-y",
            str(y),
            "-z",
            str(z),
            "-Y",
            str(yaw),
        ],
    )


def generate_launch_description():
    os.environ["MAIRA_GZ_GUI"] = "1"
    pkg_handover = get_package_share_directory("maira_tool_handover")
    pkg_custom = get_package_share_directory("maira7m_custom")
    models_dir = os.path.join(pkg_handover, "models")
    resource_path = os.path.join(pkg_handover, "models") + ":" + os.path.join(pkg_handover, "..") + ":" + os.path.join(pkg_custom, "..")

    robot_bringup = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(pkg_custom, "launch", "maira_rg6_reference_project.launch.py")
        )
    )

    table = _spawn_model(models_dir, "workspace_table", "table/model.sdf", 0.58, 0.18, 0.375)
    screwdriver = _spawn_model(models_dir, "screwdriver", "visual_demo_screwdriver/visual_demo_screwdriver.sdf", 0.64, -0.30, 0.76)
    hammer = _spawn_model(models_dir, "hammer", "visual_demo_hammer/visual_demo_hammer.sdf", 0.62, 0.00, 0.76)
    wrench = _spawn_model(models_dir, "wrench", "visual_demo_wrench/visual_demo_wrench.sdf", 0.64, 0.30, 0.76)
    slot_1 = _spawn_model(models_dir, "slot_1_screwdriver", "target_marker/target_marker.sdf", 0.48, 0.34, 0.785)
    slot_2 = _spawn_model(models_dir, "slot_2_hammer", "target_marker/target_marker.sdf", 0.48, 0.50, 0.785)
    slot_3 = _spawn_model(models_dir, "slot_3_wrench", "target_marker/target_marker.sdf", 0.48, 0.66, 0.785)

    clock_bridge = Node(
        package="ros_gz_bridge",
        executable="parameter_bridge",
        arguments=["/clock@rosgraph_msgs/msg/Clock[gz.msgs.Clock"],
        output="screen",
    )

    set_pose_bridge = Node(
        package="ros_gz_bridge",
        executable="parameter_bridge",
        arguments=["/world/empty/set_pose@ros_gz_interfaces/srv/SetEntityPose"],
        output="screen",
    )

    demo_node = Node(
        package="maira_tool_handover",
        executable="multi_tool_visual_demo_node",
        output="screen",
        parameters=[{"use_sim_time": True}],
    )

    return LaunchDescription(
        [
            OpaqueFunction(function=_assert_clean_session),
            SetEnvironmentVariable("GZ_SIM_RESOURCE_PATH", resource_path),
            SetEnvironmentVariable("IGN_GAZEBO_RESOURCE_PATH", resource_path),
            robot_bringup,
            clock_bridge,
            set_pose_bridge,
            TimerAction(period=10.0, actions=[table, screwdriver, hammer, wrench, slot_1, slot_2, slot_3]),
            TimerAction(period=22.0, actions=[demo_node]),
        ]
    )
