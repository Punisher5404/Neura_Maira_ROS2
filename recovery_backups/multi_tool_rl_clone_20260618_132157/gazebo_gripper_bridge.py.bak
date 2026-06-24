from __future__ import annotations

import json
import re
import subprocess
import time
from dataclasses import dataclass
from typing import Any

from maira_tool_handover.rl.gazebo_episode_runner import _overlay_setup_shell, _sanitized_subprocess_env


COMMAND_TOPIC = "/rg6_reference_controller/commands"
MESSAGE_TYPE = "std_msgs/msg/Float64MultiArray"
JOINT_STATE_TOPIC = "/joint_states"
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
OPEN_COMMAND_VALUE = 0.0
FULL_CLOSE_COMMAND_VALUE = 1.20
MOVE_DETECTION_THRESHOLD = 0.01


def _run_shell(command: str, timeout_sec: float = 20.0) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["bash", "-lc", f"{_overlay_setup_shell()} && {command}"],
        capture_output=True,
        text=True,
        timeout=timeout_sec,
        check=False,
        env=_sanitized_subprocess_env(),
    )


def _extract_yaml_list(text: str, start_key: str, end_key: str) -> list[str]:
    pattern = re.compile(rf"{re.escape(start_key)}:\n(.*?)(?:\n{re.escape(end_key)}:|\Z)", re.S)
    match = pattern.search(text)
    if not match:
        return []
    values = []
    for line in match.group(1).splitlines():
        stripped = line.strip()
        if stripped.startswith("- "):
            values.append(stripped[2:].strip())
    return values


def parse_joint_state_text(text: str) -> dict[str, Any]:
    names = _extract_yaml_list(text, "name", "position")
    position_strings = _extract_yaml_list(text, "position", "velocity")
    positions = []
    for value in position_strings:
        try:
            positions.append(float(value))
        except ValueError:
            positions.append(float("nan"))
    joint_map = {}
    for name, position in zip(names, positions):
        joint_map[name] = position
    return {
        "names": names,
        "positions": positions,
        "joint_map": joint_map,
    }


@dataclass
class GripperCommandProfile:
    command_topic: str = COMMAND_TOPIC
    message_type: str = MESSAGE_TYPE
    joint_names: list[str] | None = None
    open_value: float = OPEN_COMMAND_VALUE
    close_value: float = FULL_CLOSE_COMMAND_VALUE

    def resolved_joint_names(self) -> list[str]:
        return list(self.joint_names) if self.joint_names is not None else list(RG6_JOINT_NAMES)


class GazeboGripperBridge:
    def __init__(self, profile: GripperCommandProfile | None = None):
        self.profile = profile or GripperCommandProfile()

    def get_state(self) -> dict[str, Any]:
        completed = _run_shell(f"ros2 topic echo {JOINT_STATE_TOPIC} --once", timeout_sec=8.0)
        result = {
            "success": completed.returncode == 0,
            "command_topic": self.profile.command_topic,
            "message_type": self.profile.message_type,
            "joint_names": self.profile.resolved_joint_names(),
            "stdout_tail": completed.stdout[-2000:],
            "stderr_tail": completed.stderr[-2000:],
        }
        if completed.returncode != 0:
            result["joint_map"] = {}
            return result
        parsed = parse_joint_state_text(completed.stdout)
        result["joint_map"] = {
            name: parsed["joint_map"].get(name)
            for name in self.profile.resolved_joint_names()
        }
        return result

    def _publish_positions(self, command_value: float) -> subprocess.CompletedProcess:
        payload = ", ".join([f"{command_value:.5f}"] * len(self.profile.resolved_joint_names()))
        return _run_shell(
            f"ros2 topic pub --once {self.profile.command_topic} {self.profile.message_type} "
            f"\"{{data: [{payload}]}}\"",
            timeout_sec=12.0,
        )

    def command(self, close_fraction: float) -> dict[str, Any]:
        close_fraction = max(0.0, min(1.0, float(close_fraction)))
        command_value = self.profile.open_value + (
            (self.profile.close_value - self.profile.open_value) * close_fraction
        )
        before_state = self.get_state()
        completed = self._publish_positions(command_value)
        time.sleep(1.0)
        after_state = self.get_state()
        moved_detected = None
        if before_state.get("joint_map") and after_state.get("joint_map"):
            deltas = []
            for joint in self.profile.resolved_joint_names():
                before = before_state["joint_map"].get(joint)
                after = after_state["joint_map"].get(joint)
                if before is None or after is None:
                    continue
                deltas.append(abs(float(after) - float(before)))
            if deltas:
                moved_detected = max(deltas) >= MOVE_DETECTION_THRESHOLD
        return {
            "success": completed.returncode == 0,
            "command_topic": self.profile.command_topic,
            "message_type": self.profile.message_type,
            "joint_names": self.profile.resolved_joint_names(),
            "close_fraction": close_fraction,
            "command_value": command_value,
            "stdout_tail": completed.stdout[-2000:],
            "stderr_tail": completed.stderr[-2000:],
            "before_state": before_state.get("joint_map"),
            "after_state": after_state.get("joint_map"),
            "moved_detected": moved_detected,
        }

    def open(self) -> dict[str, Any]:
        return self.command(0.0)

    def close(self, close_fraction: float = 1.0) -> dict[str, Any]:
        return self.command(close_fraction)


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--open", action="store_true")
    parser.add_argument("--close", type=float, default=None)
    parser.add_argument("--cycle", action="store_true")
    args = parser.parse_args(argv)

    bridge = GazeboGripperBridge()
    if args.cycle:
        payload = {
            "open_command_result": bridge.open(),
            "close_command_result": bridge.close(1.0),
        }
    elif args.open:
        payload = bridge.open()
    elif args.close is not None:
        payload = bridge.close(args.close)
    else:
        payload = bridge.get_state()
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
