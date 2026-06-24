import os

from launch import LaunchDescription
from launch.actions import OpaqueFunction, SetEnvironmentVariable
from launch_ros.actions import Node


def _assert_clean_session(context):
    import subprocess

    allow_existing = os.environ.get("MAIRA_ALLOW_EXISTING_SIM", "0")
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
        "run_gazebo_multi_tool_visual_demo",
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
            "Refusing to start multi-tool visual demo because stale simulation processes are already running. "
            "Stop them first, or set MAIRA_ALLOW_EXISTING_SIM=1 if this is intentional.\n"
            f"{details}"
        )
    return []


def generate_launch_description():
    runner = Node(
        package="maira_tool_handover",
        executable="run_gazebo_multi_tool_visual_demo",
        name="gazebo_multi_tool_visual_demo",
        output="screen",
    )

    return LaunchDescription(
        [
            OpaqueFunction(function=_assert_clean_session),
            SetEnvironmentVariable("MAIRA_GZ_GUI", "1"),
            SetEnvironmentVariable("MAIRA_VISUAL_VERIFY", "1"),
            runner,
        ]
    )
