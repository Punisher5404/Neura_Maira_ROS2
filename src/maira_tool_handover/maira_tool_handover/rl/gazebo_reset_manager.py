from __future__ import annotations

import subprocess


CLEANUP_PATTERNS = [
    "gz sim",
    "ros2 launch",
    "sim_to_real_motion_sequence_node",
    "moveit_pick_place_node",
    "parameter_bridge",
    "robot_state_publisher",
    "controller_manager",
]


def cleanup_stale_processes() -> list[dict[str, int | str]]:
    results = []
    for pattern in CLEANUP_PATTERNS:
        command = f'pkill -f "{pattern}" || true'
        completed = subprocess.run(["bash", "-lc", command], capture_output=True, text=True)
        results.append(
            {
                "pattern": pattern,
                "returncode": completed.returncode,
            }
        )
    return results
