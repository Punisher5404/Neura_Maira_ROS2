from __future__ import annotations

import math
import random
import re
import subprocess
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from maira_tool_handover.rl.gazebo_episode_runner import WORKSPACE_ROOT, _overlay_setup_shell, _sanitized_subprocess_env


MODELS_ROOT = WORKSPACE_ROOT / "src/maira_tool_handover/models"
WORLD_NAME = "empty"
SOURCE_PLATFORM_X_RANGE = (0.54, 0.76)
SOURCE_PLATFORM_Y_RANGE = (-0.12, 0.08)
MIN_TOOL_SPACING_M = 0.085

TOOL_CLASS_CONFIG = {
    "hammer": {"difficulty": 0.80, "risk": 0.50, "z_spawn": 0.372, "nominal_grasp_z_offset": 0.0, "spawn_center_offset": (0.165, 0.020)},
    "screwdriver": {"difficulty": 0.55, "risk": 0.35, "z_spawn": 0.372, "nominal_grasp_z_offset": 0.0, "spawn_center_offset": (0.063, 0.008)},
    "wrench": {"difficulty": 0.60, "risk": 0.30, "z_spawn": 0.372, "nominal_grasp_z_offset": 0.0, "spawn_center_offset": (0.108, 0.020)},
    "plier": {"difficulty": 0.65, "risk": 0.40, "z_spawn": 0.372, "nominal_grasp_z_offset": 0.0, "spawn_center_offset": (0.100, 0.020)},
    "screw": {"difficulty": 0.90, "risk": 0.60, "z_spawn": 0.372, "nominal_grasp_z_offset": 0.0, "spawn_center_offset": (0.0, 0.0)},
}


@dataclass
class SpawnedTool:
    name: str
    tool_class: str
    x: float
    y: float
    z: float
    yaw: float
    sdf_path: str
    difficulty: float
    risk: float


class GazeboPoseQueryError(RuntimeError):
    def __init__(self, message: str, diagnostics: dict[str, Any]):
        super().__init__(message)
        self.diagnostics = diagnostics


def _run_shell(command: str, timeout_sec: float = 20.0) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["bash", "-lc", f"{_overlay_setup_shell()} && {command}"],
        capture_output=True,
        text=True,
        timeout=timeout_sec,
        check=False,
        env=_sanitized_subprocess_env(),
    )


class GazeboToolSceneManager:
    def __init__(
        self,
        world_name: str = WORLD_NAME,
        pose_query_timeout_sec: float = 15.0,
        pose_query_max_attempts: int = 5,
        pose_query_retry_delay_sec: float = 2.0,
    ):
        self.world_name = world_name
        self.pose_query_timeout_sec = float(pose_query_timeout_sec)
        self.pose_query_max_attempts = int(pose_query_max_attempts)
        self.pose_query_retry_delay_sec = float(pose_query_retry_delay_sec)
        self.last_pose_query_attempts = 0

    def remove_entity(self, entity_name: str, timeout_sec: float = 10.0) -> dict[str, Any]:
        command = (
            f"gz service -s /world/{self.world_name}/remove "
            "--reqtype gz.msgs.Entity "
            "--reptype gz.msgs.Boolean "
            f"--timeout {int(timeout_sec * 1000)} "
            f"--req 'name: \"{entity_name}\" type: MODEL'"
        )
        completed = _run_shell(command, timeout_sec=max(timeout_sec + 2.0, 12.0))
        stdout = completed.stdout[-2000:]
        stderr = completed.stderr[-2000:]
        success = completed.returncode == 0 and "data: true" in stdout.lower()
        return {
            "entity_name": entity_name,
            "returncode": completed.returncode,
            "stdout": stdout,
            "stderr": stderr,
            "success": success,
        }

    def entity_names_in_world(self) -> set[str]:
        pose_text = self.query_world_pose_text()
        return set(re.findall(r'name:\s*"([^"]+)"', pose_text))

    def wait_for_entities_removed(self, entity_names: list[str], timeout_sec: float = 20.0) -> bool:
        if not entity_names:
            return True
        deadline = time.monotonic() + timeout_sec
        wanted = set(entity_names)
        while time.monotonic() < deadline:
            try:
                existing = self.entity_names_in_world()
            except GazeboPoseQueryError:
                time.sleep(self.pose_query_retry_delay_sec)
                continue
            if wanted.isdisjoint(existing):
                return True
            time.sleep(0.5)
        return False

    def delete_tools(self, entity_names: list[str], timeout_sec: float = 20.0) -> dict[str, Any]:
        removals = [self.remove_entity(name) for name in entity_names]
        removed = self.wait_for_entities_removed(entity_names, timeout_sec=timeout_sec)
        return {
            "requested_entities": list(entity_names),
            "removals": removals,
            "success": removed,
        }

    def wait_for_tool_poses(self, plan: list[SpawnedTool], timeout_sec: float = 30.0) -> list[dict[str, Any]]:
        deadline = time.monotonic() + timeout_sec
        while time.monotonic() < deadline:
            results = self.query_tool_poses(plan, fallback_to_spawn_pose=False)
            if all(tool.get("real_pose_available") and tool.get("position") is not None for tool in results):
                return results
            time.sleep(0.5)
        raise GazeboPoseQueryError(
            "Timed out waiting for spawned tool poses to become available",
            {
                "timeout_sec": timeout_sec,
                "tool_names": [tool.name for tool in plan],
                "attempts": self.last_pose_query_attempts,
            },
        )

    def _diagnostic_snapshot(self) -> dict[str, Any]:
        services = _run_shell("gz service -l | grep -E 'create|world|entity' || true", timeout_sec=8.0)
        topics = _run_shell("gz topic -l | grep -E 'pose|world|empty' || true", timeout_sec=8.0)
        processes = subprocess.run(
            ["bash", "-lc", "ps -eo pid,etime,cmd | grep -E 'gz sim|ros2 launch|ros_gz_sim create' | grep -v grep || true"],
            capture_output=True,
            text=True,
            timeout=8.0,
            check=False,
            env=_sanitized_subprocess_env(),
        )
        return {
            "services": services.stdout.strip(),
            "topics": topics.stdout.strip(),
            "processes": processes.stdout.strip(),
        }

    def _gazebo_process_alive(self) -> bool:
        processes = self._diagnostic_snapshot()["processes"]
        return "gz sim" in processes

    def _topic_exists(self, topic_name: str) -> bool:
        topics = _run_shell("gz topic -l", timeout_sec=8.0)
        return topic_name in topics.stdout

    def _service_exists(self, service_name: str) -> bool:
        services = _run_shell("gz service -l", timeout_sec=8.0)
        return service_name in services.stdout

    def wait_for_gazebo_world_ready(self, timeout_sec: float = 120.0, require_pose_sample: bool = True) -> dict[str, Any]:
        deadline = time.monotonic() + timeout_sec
        last_services = ""
        last_topics = ""
        while time.monotonic() < deadline:
            services = _run_shell("gz service -l", timeout_sec=10.0)
            topics = _run_shell("gz topic -l", timeout_sec=10.0)
            last_services = services.stdout
            last_topics = topics.stdout
            has_create = f"/world/{self.world_name}/create" in services.stdout
            has_pose_topic = f"/world/{self.world_name}/pose/info" in topics.stdout
            if has_create and has_pose_topic:
                pose_ok = True
                pose_probe = None
                if require_pose_sample:
                    pose_probe = _run_shell(
                        f"gz topic -e -n 1 -t /world/{self.world_name}/pose/info",
                        timeout_sec=5.0,
                    )
                    pose_ok = pose_probe.returncode == 0 and bool(pose_probe.stdout.strip())
                if pose_ok:
                    return {
                        "ready": True,
                        "create_service": has_create,
                        "pose_topic": has_pose_topic,
                        "pose_probe_ok": pose_ok,
                    }
            time.sleep(2.0)

        diagnostics = self._diagnostic_snapshot()
        raise RuntimeError(
            "Gazebo world did not become ready before tool spawning. "
            f"Expected /world/{self.world_name}/create and /world/{self.world_name}/pose/info.\n"
            f"services:\n{diagnostics['services']}\n"
            f"topics:\n{diagnostics['topics']}\n"
            f"processes:\n{diagnostics['processes']}"
        )

    def model_path_for(self, tool_class: str) -> Path:
        return MODELS_ROOT / tool_class / f"{tool_class}.sdf"

    def build_spawn_plan(
        self,
        num_tools: int,
        tool_classes: list[str],
        seed: int | None = None,
    ) -> list[SpawnedTool]:
        rng = random.Random(seed)
        selected_classes = list(tool_classes[:num_tools])
        if len(selected_classes) < num_tools:
            raise RuntimeError(
                f"Requested {num_tools} tools but only {len(tool_classes)} classes were provided"
            )

        positions: list[tuple[float, float, float]] = []
        plan: list[SpawnedTool] = []
        for index, tool_class in enumerate(selected_classes):
            config = TOOL_CLASS_CONFIG[tool_class]
            chosen = None
            for _ in range(200):
                center_x = rng.uniform(*SOURCE_PLATFORM_X_RANGE)
                center_y = rng.uniform(*SOURCE_PLATFORM_Y_RANGE)
                yaw = rng.uniform(-math.pi, math.pi)
                if all(math.hypot(center_x - px, center_y - py) >= MIN_TOOL_SPACING_M for px, py, _ in positions):
                    chosen = (center_x, center_y, yaw)
                    break
            if chosen is None:
                raise RuntimeError(f"Could not place {tool_class} with safe spacing on source platform")
            center_x, center_y, yaw = chosen
            offset_x, offset_y = config.get("spawn_center_offset", (0.0, 0.0))
            x = center_x - ((math.cos(yaw) * offset_x) - (math.sin(yaw) * offset_y))
            y = center_y - ((math.sin(yaw) * offset_x) + (math.cos(yaw) * offset_y))
            positions.append((center_x, center_y, yaw))
            name = f"tool_{tool_class}_{index}"
            plan.append(
                SpawnedTool(
                    name=name,
                    tool_class=tool_class,
                    x=x,
                    y=y,
                    z=float(config["z_spawn"]),
                    yaw=yaw,
                    sdf_path=str(self.model_path_for(tool_class)),
                    difficulty=float(config["difficulty"]),
                    risk=float(config["risk"]),
                )
            )
        return plan

    def spawn_tools(self, plan: list[SpawnedTool]) -> list[dict[str, Any]]:
        self.wait_for_gazebo_world_ready(timeout_sec=120.0, require_pose_sample=False)
        results = []
        for tool in plan:
            command = (
                "ros2 run ros_gz_sim create "
                f"-name {tool.name} "
                f"-file {tool.sdf_path} "
                f"-x {tool.x} -y {tool.y} -z {tool.z} -Y {tool.yaw}"
            )
            try:
                completed = _run_shell(command, timeout_sec=90.0)
            except subprocess.TimeoutExpired as exc:
                diagnostics = self._diagnostic_snapshot()
                raise RuntimeError(
                    "Tool spawn timed out.\n"
                    f"command: {' '.join(exc.cmd) if isinstance(exc.cmd, list) else exc.cmd}\n"
                    f"timeout_sec: {exc.timeout}\n"
                    f"stdout_tail:\n{(exc.stdout or '')[-2000:]}\n"
                    f"stderr_tail:\n{(exc.stderr or '')[-2000:]}\n"
                    f"services:\n{diagnostics['services']}\n"
                    f"topics:\n{diagnostics['topics']}\n"
                    f"processes:\n{diagnostics['processes']}"
                ) from exc
            results.append(
                {
                    "tool": asdict(tool),
                    "returncode": completed.returncode,
                    "stdout": completed.stdout[-2000:],
                    "stderr": completed.stderr[-2000:],
                    "success": completed.returncode == 0,
                }
            )
            time.sleep(0.4)
        return results

    def query_world_pose_text(self) -> str:
        topic_name = f"/world/{self.world_name}/pose/info"
        create_service = f"/world/{self.world_name}/create"
        attempt_diagnostics = []
        self.last_pose_query_attempts = 0
        for attempt in range(1, self.pose_query_max_attempts + 1):
            self.last_pose_query_attempts = attempt
            topic_exists = self._topic_exists(topic_name)
            service_exists = self._service_exists(create_service)
            gazebo_alive = self._gazebo_process_alive()
            if not gazebo_alive or not topic_exists:
                attempt_diagnostics.append(
                    {
                        "attempt": attempt,
                        "timeout_sec": self.pose_query_timeout_sec,
                        "topic_exists": topic_exists,
                        "create_service_exists": service_exists,
                        "gazebo_process_alive": gazebo_alive,
                        "stdout_tail": "",
                        "stderr_tail": "",
                    }
                )
                time.sleep(self.pose_query_retry_delay_sec)
                continue
            try:
                completed = _run_shell(
                    f"gz topic -e -n 1 -t {topic_name}",
                    timeout_sec=self.pose_query_timeout_sec,
                )
                attempt_diagnostics.append(
                    {
                        "attempt": attempt,
                        "timeout_sec": self.pose_query_timeout_sec,
                        "topic_exists": topic_exists,
                        "create_service_exists": service_exists,
                        "gazebo_process_alive": gazebo_alive,
                        "stdout_tail": completed.stdout[-2000:],
                        "stderr_tail": completed.stderr[-2000:],
                        "returncode": completed.returncode,
                    }
                )
                if completed.returncode == 0 and completed.stdout.strip():
                    return completed.stdout
            except subprocess.TimeoutExpired as exc:
                attempt_diagnostics.append(
                    {
                        "attempt": attempt,
                        "timeout_sec": self.pose_query_timeout_sec,
                        "topic_exists": topic_exists,
                        "create_service_exists": service_exists,
                        "gazebo_process_alive": gazebo_alive,
                        "stdout_tail": (exc.stdout or "")[-2000:],
                        "stderr_tail": (exc.stderr or "")[-2000:],
                        "timeout": True,
                    }
                )
            time.sleep(self.pose_query_retry_delay_sec)

        diagnostics = self._diagnostic_snapshot()
        payload = {
            "attempt_count": self.pose_query_max_attempts,
            "per_attempt_timeout_sec": self.pose_query_timeout_sec,
            "topic_exists": self._topic_exists(topic_name),
            "create_service_exists": self._service_exists(create_service),
            "gazebo_process_alive": self._gazebo_process_alive(),
            "attempts": attempt_diagnostics,
            "services": diagnostics["services"],
            "topics": diagnostics["topics"],
            "processes": diagnostics["processes"],
        }
        raise GazeboPoseQueryError(
            f"Gazebo pose query failed after {self.pose_query_max_attempts} attempts for {topic_name}",
            payload,
        )

    def parse_world_pose_text(self, text: str, expected_entities: list[str]) -> dict[str, dict[str, Any]]:
        pose_pattern = re.compile(r"pose\s*\{(.*?)\n\}", re.S)
        parsed: dict[str, dict[str, Any]] = {}

        def extract_scalar(block: str, section: str, axis: str, default: float = 0.0) -> float:
            section_match = re.search(rf"{section}\s*\{{(.*?)\}}", block, re.S)
            if not section_match:
                return default
            value_match = re.search(rf"{axis}:\s*([-+0-9.eE]+)", section_match.group(1))
            if not value_match:
                return default
            return float(value_match.group(1))

        for block in pose_pattern.findall(text):
            name_match = re.search(r'name:\s*"([^"]+)"', block)
            if not name_match:
                continue
            entity_name = name_match.group(1).strip()
            if entity_name not in expected_entities:
                continue
            parsed[entity_name] = {
                "position": [
                    extract_scalar(block, "position", "x"),
                    extract_scalar(block, "position", "y"),
                    extract_scalar(block, "position", "z"),
                ],
                "orientation": [
                    extract_scalar(block, "orientation", "x"),
                    extract_scalar(block, "orientation", "y"),
                    extract_scalar(block, "orientation", "z"),
                    extract_scalar(block, "orientation", "w", 1.0),
                ],
                "real_pose_available": True,
            }
        return parsed

    def query_tool_poses(self, plan: list[SpawnedTool], fallback_to_spawn_pose: bool = True) -> list[dict[str, Any]]:
        expected = [tool.name for tool in plan]
        pose_text = self.query_world_pose_text()
        pose_map = self.parse_world_pose_text(pose_text, expected)
        results = []
        for tool in plan:
            pose_entry = pose_map.get(tool.name)
            results.append(
                {
                    "name": tool.name,
                    "class": tool.tool_class,
                    "position": pose_entry["position"] if pose_entry else ([tool.x, tool.y, tool.z] if fallback_to_spawn_pose else None),
                    "orientation": pose_entry["orientation"] if pose_entry else ([0.0, 0.0, 0.0, 1.0] if fallback_to_spawn_pose else None),
                    "available": pose_entry is not None,
                    "difficulty": tool.difficulty,
                    "risk": tool.risk,
                    "real_pose_available": bool(pose_entry),
                }
            )
        return results
