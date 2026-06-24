import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import ExecuteProcess, IncludeLaunchDescription, OpaqueFunction, SetEnvironmentVariable, TimerAction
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
        "sim_to_real_motion_sequence_node",
        "ros2 launch maira_tool_handover motion_only_reach_demo.launch.py",
        "ros2 launch maira_tool_handover sim_to_real_motion_sequence_demo.launch.py",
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
            "Refusing to start MAiRA sim-to-real motion sequence because stale "
            "simulation processes are already running. Stop them first, or set "
            "MAIRA_ALLOW_EXISTING_SIM=1 if this is intentional.\n"
            f"{details}"
        )
    return []


def generate_launch_description():
    pkg_handover = get_package_share_directory("maira_tool_handover")
    pkg_custom = get_package_share_directory("maira7m_custom")
    workspace_src = os.path.normpath(
        os.path.join(pkg_handover, "..", "..", "..", "src", "maira_tool_handover")
    )
    visual_verify = os.environ.get("MAIRA_VISUAL_VERIFY", "0").lower() in (
        "1",
        "true",
        "yes",
    )

    pickup_x = os.environ.get("MAIRA_PICKUP_X", "0.804")
    pickup_y = os.environ.get("MAIRA_PICKUP_Y", "-0.001")
    pickup_z = os.environ.get("MAIRA_PICKUP_Z", "0.368")
    place_x = os.environ.get("MAIRA_PLACE_X", "0.300")
    place_y = os.environ.get("MAIRA_PLACE_Y", "0.780")
    place_z = os.environ.get("MAIRA_PLACE_Z", "0.360")

    robot_bringup = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(pkg_custom, "launch", "maira_rg6_reference_project.launch.py")
        )
    )

    pickup_marker = Node(
        package="ros_gz_sim",
        executable="create",
        output="screen",
        arguments=[
            "-name",
            "sim_to_real_pickup_marker",
            "-file",
            os.path.join(pkg_handover, "models", "target_marker", "target_marker.sdf"),
            "-x",
            pickup_x,
            "-y",
            pickup_y,
            "-z",
            pickup_z,
        ],
    )

    place_marker = Node(
        package="ros_gz_sim",
        executable="create",
        output="screen",
        arguments=[
            "-name",
            "sim_to_real_place_marker",
            "-file",
            os.path.join(pkg_handover, "models", "target_marker", "target_marker.sdf"),
            "-x",
            place_x,
            "-y",
            place_y,
            "-z",
            place_z,
        ],
    )

    sequence_node = ExecuteProcess(
        cmd=[
            "python3",
            "-m",
            "maira_tool_handover.sim_to_real_motion_sequence_node",
            "--ros-args",
            "-p",
            "use_sim_time:=true",
            "-p",
            f"manual_start_gate:={'true' if visual_verify else 'false'}",
            "-p",
            f"pickup_x:={pickup_x}",
            "-p",
            f"pickup_y:={pickup_y}",
            "-p",
            f"pickup_z:={pickup_z}",
            "-p",
            f"place_x:={place_x}",
            "-p",
            f"place_y:={place_y}",
            "-p",
            f"place_z:={place_z}",
        ],
        additional_env={
            "PYTHONPATH": workspace_src
            + (
                ":" + os.environ["PYTHONPATH"]
                if os.environ.get("PYTHONPATH")
                else ""
            )
        },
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
            TimerAction(period=10.0, actions=[pickup_marker]),
            TimerAction(period=11.0, actions=[place_marker]),
            TimerAction(period=15.0, actions=[sequence_node]),
        ]
    )
