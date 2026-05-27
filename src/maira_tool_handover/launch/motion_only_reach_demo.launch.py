import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription, OpaqueFunction, SetEnvironmentVariable, TimerAction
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
        "motion_only_reach_node",
        "moveit_pick_place_node",
        "ros2 launch maira_tool_handover motion_only_reach_demo.launch.py",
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
            "Refusing to start MAiRA motion-only demo because stale simulation "
            "processes are already running. Stop them first, or set "
            "MAIRA_ALLOW_EXISTING_SIM=1 if this is intentional.\n"
            f"{details}"
        )
    return []


def generate_launch_description():
    pkg_handover = get_package_share_directory("maira_tool_handover")
    pkg_custom = get_package_share_directory("maira7m_custom")
    visual_verify = os.environ.get("MAIRA_VISUAL_VERIFY", "0").lower() in (
        "1",
        "true",
        "yes",
    )
    target_x = os.environ.get("MAIRA_REACH_TARGET_X", "0.64")
    target_y = os.environ.get("MAIRA_REACH_TARGET_Y", "-0.02")
    target_z = os.environ.get("MAIRA_REACH_TARGET_Z", "0.67")

    robot_bringup = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(pkg_custom, "launch", "maira_rg6_reference_project.launch.py")
        )
    )

    target_marker = Node(
        package="ros_gz_sim",
        executable="create",
        output="screen",
        arguments=[
            "-name",
            "reach_target_marker",
            "-file",
            os.path.join(pkg_handover, "models", "target_marker", "target_marker.sdf"),
            "-x",
            target_x,
            "-y",
            target_y,
            "-z",
            target_z,
        ],
    )

    motion_only_node = Node(
        package="maira_tool_handover",
        executable="motion_only_reach_node",
        output="screen",
        parameters=[
            {
                "use_sim_time": True,
                "manual_start_gate": visual_verify,
                "target_x": float(target_x),
                "target_y": float(target_y),
                "target_z": float(target_z),
            }
        ],
    )

    return LaunchDescription(
        [
            OpaqueFunction(function=_assert_clean_session),
            SetEnvironmentVariable(
                "GZ_SIM_RESOURCE_PATH",
                os.path.join(pkg_handover, "models") + ":" + os.path.join(pkg_handover, ".."),
            ),
            SetEnvironmentVariable(
                "IGN_GAZEBO_RESOURCE_PATH",
                os.path.join(pkg_handover, "models") + ":" + os.path.join(pkg_handover, ".."),
            ),
            robot_bringup,
            TimerAction(period=10.0, actions=[target_marker]),
            TimerAction(period=15.0, actions=[motion_only_node]),
        ]
    )
