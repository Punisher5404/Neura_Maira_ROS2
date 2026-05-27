import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import ExecuteProcess, IncludeLaunchDescription, OpaqueFunction, TimerAction, SetEnvironmentVariable
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_ros.actions import Node
from launch.substitutions import EnvironmentVariable


def _assert_clean_session(context):
    import subprocess

    allow_existing = EnvironmentVariable(
        "MAIRA_ALLOW_EXISTING_SIM", default_value="0"
    ).perform(context)
    if allow_existing.lower() in ("1", "true", "yes"):
        return []

    current_pid = os.getpid()
    ps = subprocess.run(
        ["ps", "-eo", "pid=,args="],
        check=False,
        capture_output=True,
        text=True,
    )
    stale_patterns = (
        "gz sim",
        "ros2 run ros_gz_sim create",
        "ros2 run controller_manager spawner",
        "moveit_pick_place_node",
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
        if pid == current_pid:
            continue
        if any(pattern in args for pattern in stale_patterns):
            offenders.append(stripped)

    if offenders:
        details = "\n".join(offenders[:12])
        raise RuntimeError(
            "Refusing to start MAiRA physics-grasp demo because stale simulation/controller "
            "processes are already running. Stop them first, or set "
            "MAIRA_ALLOW_EXISTING_SIM=1 if this is intentional.\n"
            f"{details}"
        )
    return []


def generate_launch_description():
    pkg_handover = get_package_share_directory("maira_tool_handover")
    pkg_custom = get_package_share_directory("maira7m_custom")
    pick_place_delay = float(os.environ.get("MAIRA_PICK_PLACE_DELAY", "15.0"))
    visual_verify = os.environ.get("MAIRA_VISUAL_VERIFY", "0").lower() in (
        "1",
        "true",
        "yes",
    )

    resource_path = os.path.join(pkg_handover, "models") + ":" + \
                    os.path.join(pkg_handover, "..") + ":" + \
                    os.path.join(pkg_custom, "..")

    robot_bringup = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(pkg_custom, "launch", "maira_rg6_reference_project.launch.py")
        )
    )

    tool_spawner = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(pkg_handover, "launch", "spawn_tools.launch.py")
        )
    )

    pick_place_script = "/home/zaryab_khan/maira_ws/src/maira_tool_handover/maira_tool_handover/moveit_pick_place_node.py"
    pick_place_node = ExecuteProcess(
        cmd=[
            "python3",
            pick_place_script,
            "--ros-args",
            "-p", "use_sim_time:=true",
            "-p", "update_attached_tool_pose:=false",
            "-p", "demo_safe_attachment_fallback:=false",
            "-p", "physics_grasp_mode:=true",
            "-p", f"manual_start_gate:={'true' if visual_verify else 'false'}",
            "-p", "world_name:=empty",
        ],
        output="screen",
    )

    clock_bridge = Node(
        package="ros_gz_bridge",
        executable="parameter_bridge",
        arguments=["/clock@rosgraph_msgs/msg/Clock[gz.msgs.Clock"],
        output="screen",
    )

    return LaunchDescription(
        [
            OpaqueFunction(function=_assert_clean_session),
            SetEnvironmentVariable("GZ_SIM_RESOURCE_PATH", resource_path),
            SetEnvironmentVariable("IGN_GAZEBO_RESOURCE_PATH", resource_path),
            robot_bringup,
            clock_bridge,
            TimerAction(period=10.0, actions=[tool_spawner]),
            TimerAction(period=pick_place_delay, actions=[pick_place_node]),
        ]
    )
