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
        "sim_to_real_motion_sequence_node",
        "moveit_pick_place_node",
        "run_gazebo_online_rl_training",
        "rl_gazebo_epoch_demo.launch.py",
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
            "Refusing to start Gazebo RL epoch demo because stale simulation processes are already running. "
            "Stop them first, or set MAIRA_ALLOW_EXISTING_SIM=1 if this is intentional.\n"
            f"{details}"
        )
    return []


def generate_launch_description():
    pkg_handover = get_package_share_directory("maira_tool_handover")
    pkg_custom = get_package_share_directory("maira7m_custom")

    robot_bringup = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(pkg_custom, "launch", "maira_rg6_reference_project.launch.py")
        )
    )

    source_platform = Node(
        package="ros_gz_sim",
        executable="create",
        output="screen",
        arguments=[
            "-name",
            "rl_source_platform",
            "-file",
            os.path.join(pkg_handover, "models", "hammer_platform", "hammer_platform.sdf"),
            "-x",
            "0.64",
            "-y",
            "-0.02",
            "-z",
            "0.175",
        ],
    )

    place_platform = Node(
        package="ros_gz_sim",
        executable="create",
        output="screen",
        arguments=[
            "-name",
            "rl_place_platform",
            "-file",
            os.path.join(pkg_handover, "models", "place_platform", "place_platform.sdf"),
            "-x",
            "0.30",
            "-y",
            "0.78",
            "-z",
            "0.10",
        ],
    )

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
            clock_bridge,
            set_pose_bridge,
            TimerAction(period=10.0, actions=[source_platform]),
            TimerAction(period=11.0, actions=[place_platform]),
        ]
    )
