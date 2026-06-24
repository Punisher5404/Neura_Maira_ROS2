from __future__ import annotations

import random
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from maira_tool_handover.rl.gazebo_episode_runner import WORKSPACE_ROOT, _overlay_setup_shell, _sanitized_subprocess_env
from maira_tool_handover.rl.gazebo_gripper_bridge import GazeboGripperBridge, JOINT_STATE_TOPIC, parse_joint_state_text
from maira_tool_handover.rl.gazebo_motion_bridge import GazeboMotionBridge
from maira_tool_handover.rl.gazebo_reset_manager import cleanup_stale_processes
from maira_tool_handover.rl.gazebo_rewards import compute_grasp_reward_details, compute_ordering_reward_details
from maira_tool_handover.rl.gazebo_tool_scene_manager import GazeboPoseQueryError, GazeboToolSceneManager


BRINGUP_LAUNCH = WORKSPACE_ROOT / "src/maira_tool_handover/launch/rl_gazebo_epoch_demo.launch.py"
HOME_READY_POSE = np.array([0.35, 0.30, 0.78], dtype=np.float32)
HOME_JOINT_TARGET = np.zeros((7,), dtype=np.float32)
ARM_JOINT_NAMES = [
    "maira7M_joint1",
    "maira7M_joint2",
    "maira7M_joint3",
    "maira7M_joint4",
    "maira7M_joint5",
    "maira7M_joint6",
    "maira7M_joint7",
]


@dataclass
class GazeboRLEnvConfig:
    headless: bool
    gui_final: bool
    post_episode_hold_sec: int
    timeout_sec: int
    reset_mode: str
    num_tools: int
    tool_classes: list[str]
    seed: int
    training_motion_mode: str = "full"


class GazeboRLEnv:
    def __init__(self, config: GazeboRLEnvConfig):
        self.config = config
        self.scene_manager = GazeboToolSceneManager()
        self.motion_bridge = GazeboMotionBridge(timeout_sec=config.timeout_sec, training_motion_mode=config.training_motion_mode)
        self.gripper_bridge = GazeboGripperBridge()
        self.launch_process: subprocess.Popen[str] | None = None
        self.launch_log_path: Path | None = None
        self.launch_log_handle = None
        self.spawn_plan = []
        self.current_tools: list[dict[str, Any]] = []
        self.requested_tools: list[str] = []
        self.completed_tools: list[str] = []
        self.last_success = False
        self.retry_count = 0
        self.infrastructure_failure_count = 0
        self.last_reset_metadata: dict[str, Any] = {}
        self.last_phase_timings: dict[str, float] = {}

    @staticmethod
    def tool_class_index(tool_class: str | None, max_tools: int) -> float:
        class_order = ["hammer", "screwdriver", "wrench", "plier", "screw"]
        if tool_class not in class_order:
            return -1.0
        return float(class_order.index(tool_class)) / float(max(1, max_tools - 1))

    @staticmethod
    def tool_index_by_class(tools: list[dict[str, Any]]) -> dict[str, int]:
        return {tool.get("class"): idx for idx, tool in enumerate(tools)}

    def requested_tool_name(self) -> str | None:
        return self.requested_tools[0] if self.requested_tools else None

    def requested_tool_class(self) -> str | None:
        name = self.requested_tool_name()
        if not name:
            return None
        parts = name.split("_")
        return parts[1] if len(parts) >= 3 else None

    def _run_shell_popen(self, command: str) -> subprocess.Popen[str]:
        self.launch_log_path = WORKSPACE_ROOT / "log" / "gazebo_online_rl_bringup.log"
        self.launch_log_path.parent.mkdir(parents=True, exist_ok=True)
        self.launch_log_handle = self.launch_log_path.open("a", encoding="utf-8")
        return subprocess.Popen(
            ["bash", "-lc", f"{_overlay_setup_shell()} && {command}"],
            stdout=self.launch_log_handle,
            stderr=subprocess.STDOUT,
            text=True,
            env=_sanitized_subprocess_env(),
        )

    def _bringup_command(self) -> str:
        gui_value = "0" if self.config.headless and not self.config.gui_final else "1"
        visual_value = "1" if self.config.gui_final else "0"
        return (
            f"cd {WORKSPACE_ROOT} && "
            "export MAIRA_ALLOW_EXISTING_SIM=1 && "
            f"export MAIRA_GZ_GUI={gui_value} && "
            f"export MAIRA_VISUAL_VERIFY={visual_value} && "
            f"ros2 launch {BRINGUP_LAUNCH}"
        )

    def close(self):
        if self.config.gui_final and self.config.post_episode_hold_sec > 0:
            time.sleep(float(self.config.post_episode_hold_sec))
        if self.launch_process is not None and self.launch_process.poll() is None:
            self.launch_process.terminate()
            try:
                self.launch_process.wait(timeout=10.0)
            except subprocess.TimeoutExpired:
                self.launch_process.kill()
        if self.launch_log_handle is not None:
            self.launch_log_handle.close()
            self.launch_log_handle = None
        cleanup_stale_processes()
        self.launch_process = None
        self.current_tools = []

    def _start_bringup(self):
        timings = self.last_phase_timings
        bringup_started = time.monotonic()
        cleanup_stale_processes()
        self.current_tools = []
        self.launch_process = self._run_shell_popen(self._bringup_command())
        self.scene_manager.wait_for_gazebo_world_ready(timeout_sec=120.0, require_pose_sample=False)
        timings["bringup_startup_s"] = time.monotonic() - bringup_started
        controller_started = time.monotonic()
        self._wait_for_controllers_active(timeout_sec=60.0)
        timings["controller_ready_s"] = time.monotonic() - controller_started
        robot_started = time.monotonic()
        self._wait_for_robot_start_state(timeout_sec=15.0)
        timings["robot_ready_s"] = time.monotonic() - robot_started

    def _run_overlay_command(self, command: str, timeout_sec: float = 20.0) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ["bash", "-lc", f"{_overlay_setup_shell()} && {command}"],
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            check=False,
            env=_sanitized_subprocess_env(),
        )

    def _controllers_active(self) -> bool:
        completed = self._run_overlay_command("ros2 control list_controllers", timeout_sec=12.0)
        if completed.returncode != 0:
            return False
        text = completed.stdout
        required = {
            "joint_state_broadcaster": "active",
            "arm_controller": "active",
            "rg6_reference_controller": "active",
        }
        return all(name in text and state in text for name, state in required.items())

    def _wait_for_controllers_active(self, timeout_sec: float) -> bool:
        deadline = time.monotonic() + timeout_sec
        while time.monotonic() < deadline:
            if self._controllers_active():
                return True
            time.sleep(0.5)
        raise RuntimeError("Controllers did not become active before timeout")

    def _joint_state_snapshot(self) -> dict[str, Any]:
        completed = self._run_overlay_command(f"ros2 topic echo {JOINT_STATE_TOPIC} --once", timeout_sec=10.0)
        if completed.returncode != 0:
            return {"success": False, "joint_map": {}, "stdout": completed.stdout, "stderr": completed.stderr}
        parsed = parse_joint_state_text(completed.stdout)
        return {
            "success": True,
            "joint_map": parsed.get("joint_map", {}),
            "stdout": completed.stdout,
            "stderr": completed.stderr,
        }

    def _robot_at_start_state(self, tolerance_rad: float = 0.08) -> bool:
        snapshot = self._joint_state_snapshot()
        if not snapshot["success"]:
            return False
        errors = []
        for index, joint_name in enumerate(ARM_JOINT_NAMES):
            value = snapshot["joint_map"].get(joint_name)
            if value is None:
                return False
            errors.append(abs(float(value) - float(HOME_JOINT_TARGET[index])))
        return bool(errors) and max(errors) <= tolerance_rad

    def _wait_for_robot_start_state(self, timeout_sec: float, tolerance_rad: float = 0.08) -> bool:
        deadline = time.monotonic() + timeout_sec
        while time.monotonic() < deadline:
            if self._robot_at_start_state(tolerance_rad=tolerance_rad):
                return True
            time.sleep(0.2)
        raise RuntimeError("Robot did not return to start state before timeout")

    def _reset_gripper_open(self) -> dict[str, Any]:
        return self.gripper_bridge.open()

    def _scene_reset(self, seed: int) -> dict[str, Any]:
        timings = self.last_phase_timings
        timings["bringup_startup_s"] = 0.0
        timings["average_full_relaunch_time_s"] = 0.0
        persistent_stack_reused = self.launch_process is not None and self.launch_process.poll() is None
        fallback_relaunch_used = False
        scene_reset_failed = False
        if not persistent_stack_reused:
            self._start_bringup()
        else:
            try:
                controller_started = time.monotonic()
                self._wait_for_controllers_active(timeout_sec=15.0)
                timings["controller_ready_s"] = time.monotonic() - controller_started
                robot_started = time.monotonic()
                self._wait_for_robot_start_state(timeout_sec=10.0)
                timings["robot_ready_s"] = time.monotonic() - robot_started
            except Exception:
                scene_reset_failed = True
                fallback_relaunch_used = True
                relaunch_started = time.monotonic()
                self.close()
                self._start_bringup()
                timings["average_full_relaunch_time_s"] = time.monotonic() - relaunch_started
                cleanup_result = {"requested_entities": [], "removals": [], "success": True}
                gripper_reset_result = self._reset_gripper_open()
                self.spawn_plan = self.scene_manager.build_spawn_plan(
                    num_tools=self.config.num_tools,
                    tool_classes=self.config.tool_classes,
                    seed=seed,
                )
                spawn_started = time.monotonic()
                spawn_results = self.scene_manager.spawn_tools(self.spawn_plan)
                timings["tool_spawn_s"] = time.monotonic() - spawn_started
                pose_started = time.monotonic()
                self.current_tools = self.scene_manager.wait_for_tool_poses(self.spawn_plan, timeout_sec=30.0)
                timings["pose_query_s"] = time.monotonic() - pose_started
                return {
                    "spawn_results": spawn_results,
                    "persistent_stack_reused": False,
                    "scene_reset_success": False,
                    "scene_reset_failed": True,
                    "fallback_relaunch_used": True,
                    "controllers_active": self._controllers_active(),
                    "robot_at_start_state": self._robot_at_start_state(),
                    "gripper_reset": bool(gripper_reset_result.get("success")),
                    "old_tools_removed": True,
                    "new_tools_spawned": all(item.get("success") for item in spawn_results),
                    "tool_poses_available": all(tool.get("real_pose_available") for tool in self.current_tools),
                    "gripper_reset_result": gripper_reset_result,
                    "tool_cleanup_result": cleanup_result,
                }

        tool_cleanup_started = time.monotonic()
        cleanup_result = self.scene_manager.delete_tools([tool["name"] for tool in self.current_tools], timeout_sec=20.0)
        timings["tool_cleanup_s"] = time.monotonic() - tool_cleanup_started
        gripper_reset_started = time.monotonic()
        gripper_reset_result = self._reset_gripper_open()
        timings["gripper_execution_s"] = time.monotonic() - gripper_reset_started
        reset_ok = (
            self._controllers_active()
            and self._robot_at_start_state()
            and cleanup_result.get("success", False)
            and bool(gripper_reset_result.get("success"))
        )
        if not reset_ok and self.config.reset_mode == "scene":
            scene_reset_failed = True
            fallback_relaunch_used = True
            relaunch_started = time.monotonic()
            self.close()
            self._start_bringup()
            timings["average_full_relaunch_time_s"] = time.monotonic() - relaunch_started
            cleanup_result = {"requested_entities": [], "removals": [], "success": True}
            gripper_reset_result = self._reset_gripper_open()

        spawn_started = time.monotonic()
        self.spawn_plan = self.scene_manager.build_spawn_plan(
            num_tools=self.config.num_tools,
            tool_classes=self.config.tool_classes,
            seed=seed,
        )
        spawn_results = self.scene_manager.spawn_tools(self.spawn_plan)
        timings["tool_spawn_s"] = time.monotonic() - spawn_started
        pose_started = time.monotonic()
        self.current_tools = self.scene_manager.wait_for_tool_poses(self.spawn_plan, timeout_sec=30.0)
        timings["pose_query_s"] = time.monotonic() - pose_started
        return {
            "spawn_results": spawn_results,
            "persistent_stack_reused": persistent_stack_reused and not fallback_relaunch_used,
            "scene_reset_success": not scene_reset_failed,
            "scene_reset_failed": scene_reset_failed,
            "fallback_relaunch_used": fallback_relaunch_used,
            "controllers_active": self._controllers_active(),
            "robot_at_start_state": self._robot_at_start_state(),
            "gripper_reset": bool(gripper_reset_result.get("success")),
            "old_tools_removed": bool(cleanup_result.get("success")),
            "new_tools_spawned": all(item.get("success") for item in spawn_results),
            "tool_poses_available": all(tool.get("real_pose_available") for tool in self.current_tools),
            "gripper_reset_result": gripper_reset_result,
            "tool_cleanup_result": cleanup_result,
        }

    def build_ordering_observation_for(
        self,
        tools: list[dict[str, Any]],
        requested_tool_name: str | None,
        completed_tools: list[str] | None = None,
        retry_count: int | None = None,
        last_success: bool | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        completed_set = completed_tools if completed_tools is not None else self.completed_tools
        retry_value = self.retry_count if retry_count is None else retry_count
        success_value = self.last_success if last_success is None else last_success
        requested_class = None
        if requested_tool_name:
            parts = requested_tool_name.split("_")
            requested_class = parts[1] if len(parts) >= 3 else None
        max_tools = max(5, self.config.num_tools)
        features: list[float] = []
        action_mask = np.zeros((max_tools,), dtype=np.float32)
        for index in range(max_tools):
            if index < len(tools):
                tool = tools[index]
                action_mask[index] = 1.0 if tool.get("available", False) else 0.0
                pos = np.asarray(tool["position"], dtype=np.float32)
                delta = pos - HOME_READY_POSE
                dist = float(np.linalg.norm(delta))
                requested = 1.0 if tool["name"] == requested_tool_name else 0.0
                requested_class_match = 1.0 if tool.get("class") == requested_class else 0.0
                done = 1.0 if tool["name"] in completed_set else 0.0
                features.extend(
                    [
                        1.0,
                        requested,
                        done,
                        self.tool_class_index(tool.get("class"), max_tools),
                        pos[0],
                        pos[1],
                        pos[2],
                        dist,
                        float(tool.get("difficulty", 0.0)),
                        requested_class_match,
                    ]
                )
            else:
                features.extend([0.0] * 10)
        features.extend(
            [
                float(retry_value),
                1.0 if success_value else 0.0,
                self.tool_class_index(requested_class, max_tools),
                float(len(completed_set)),
            ]
        )
        return np.asarray(features, dtype=np.float32), action_mask

    def sample_ordering_training_case(self, sample_index: int, seed: int) -> dict[str, Any]:
        rng = random.Random(seed + sample_index)
        shuffled_tools = list(self.current_tools)
        rng.shuffle(shuffled_tools)
        requested_tool = rng.choice(shuffled_tools)
        ordering_observation, action_mask = self.build_ordering_observation_for(
            tools=shuffled_tools,
            requested_tool_name=requested_tool["name"],
            completed_tools=[],
            retry_count=0,
            last_success=False,
        )
        class_mapping = self.tool_index_by_class(shuffled_tools)
        return {
            "tools": shuffled_tools,
            "requested_tools": [requested_tool["name"]],
            "requested_tool_class": requested_tool["class"],
            "requested_tool_index": class_mapping.get(requested_tool["class"]),
            "class_mapping": class_mapping,
            "ordering_observation": ordering_observation,
            "ordering_action_mask": action_mask,
        }

    def _generate_requested_tools(self, tools: list[dict[str, Any]], seed: int) -> list[str]:
        rng = random.Random(seed)
        chosen = rng.choice(tools)
        return [chosen["name"]]

    def build_ordering_observation(self) -> tuple[np.ndarray, np.ndarray]:
        return self.build_ordering_observation_for(
            tools=self.current_tools,
            requested_tool_name=self.requested_tool_name(),
            completed_tools=self.completed_tools,
            retry_count=self.retry_count,
            last_success=self.last_success,
        )

    def build_grasp_observation(self, selected_tool: dict[str, Any]) -> np.ndarray:
        pos = np.asarray(selected_tool["position"], dtype=np.float32)
        quat = np.asarray(selected_tool["orientation"], dtype=np.float32)
        delta = pos - HOME_READY_POSE
        return np.asarray(
            [
                float(delta[0]),
                float(delta[1]),
                float(delta[2]),
                float(quat[2]),
                float(quat[3]),
                float(selected_tool.get("difficulty", 0.0)),
                float(selected_tool.get("risk", 0.0)),
                float(self.retry_count),
                1.0 if self.last_success else 0.0,
            ],
            dtype=np.float32,
        )

    def reset(self, seed: int | None = None) -> dict[str, Any]:
        active_seed = self.config.seed if seed is None else int(seed)
        self.last_phase_timings = {}
        if self.config.reset_mode == "relaunch":
            self.close()
            self._start_bringup()
            self.spawn_plan = self.scene_manager.build_spawn_plan(
                num_tools=self.config.num_tools,
                tool_classes=self.config.tool_classes,
                seed=active_seed,
            )
            try:
                spawn_started = time.monotonic()
                spawn_results = self.scene_manager.spawn_tools(self.spawn_plan)
                self.last_phase_timings["tool_spawn_s"] = time.monotonic() - spawn_started
            except Exception as exc:
                launch_alive = self.launch_process is not None and self.launch_process.poll() is None
                raise RuntimeError(
                    "Failed to spawn tools after Gazebo bringup. "
                    f"launch_process_alive={launch_alive} "
                    f"launch_log_path={self.launch_log_path}"
                ) from exc
            pose_started = time.monotonic()
            self.current_tools = self.scene_manager.wait_for_tool_poses(self.spawn_plan, timeout_sec=30.0)
            self.last_phase_timings["pose_query_s"] = time.monotonic() - pose_started
            self.last_reset_metadata = {
                "persistent_stack_reused": False,
                "scene_reset_success": False,
                "scene_reset_failed": False,
                "fallback_relaunch_used": False,
                "controllers_active": True,
                "robot_at_start_state": True,
                "gripper_reset": True,
                "old_tools_removed": True,
                "new_tools_spawned": all(item.get("success") for item in spawn_results),
                "tool_poses_available": all(tool.get("real_pose_available") for tool in self.current_tools),
                "gripper_reset_result": None,
                "tool_cleanup_result": None,
            }
        else:
            self.last_reset_metadata = self._scene_reset(active_seed)
            spawn_results = self.last_reset_metadata.get("spawn_results", [])
        self.requested_tools = self._generate_requested_tools(self.current_tools, active_seed)
        self.completed_tools = []
        self.last_success = False
        self.retry_count = 0
        ordering_observation, action_mask = self.build_ordering_observation()
        return {
            "spawn_results": spawn_results,
            "tools": self.current_tools,
            "requested_tools": self.requested_tools,
            "requested_tool_class": self.requested_tool_class(),
            "requested_tool_index": self.tool_index_by_class(self.current_tools).get(self.requested_tool_class()),
            "class_mapping": self.tool_index_by_class(self.current_tools),
            "ordering_observation": ordering_observation,
            "ordering_action_mask": action_mask,
            "seed": active_seed,
            "phase_timings": dict(self.last_phase_timings),
            "reset_metadata": dict(self.last_reset_metadata),
        }

    def step(self, ordering_action: int, grasp_action: list[float]) -> tuple[dict[str, Any], float, bool, bool, dict[str, Any]]:
        ordering_observation, action_mask = self.build_ordering_observation()
        requested_tool_class = self.requested_tool_class()
        class_mapping = self.tool_index_by_class(self.current_tools)
        selected_tool = self.current_tools[ordering_action] if 0 <= ordering_action < len(self.current_tools) else None
        grasp_observation = self.build_grasp_observation(selected_tool) if selected_tool else np.zeros((9,), dtype=np.float32)
        if selected_tool is None or not selected_tool.get("available", False):
            self.retry_count += 1
            ordering_reward_info = compute_ordering_reward_details(None, requested_tool_class, False, None, retry_count=self.retry_count)
            grasp_reward_info = compute_grasp_reward_details(None, False, None, grasp_action, False, None, "invalid_tool", None)
            info = {
                "execution_success": False,
                "reach_success": False,
                "grasp_success_available": False,
                "grasp_success": None,
                "retrieval_success_available": False,
                "retrieval_success": None,
                "failure_reason": "invalid_tool",
                "selected_tool_name": None,
                "selected_tool_pose": None,
                "ordering_observation": ordering_observation.tolist(),
                "grasp_observation": grasp_observation.tolist(),
                "ordering_action": int(ordering_action),
                "grasp_action": [float(v) for v in grasp_action],
                "reward_ordering": ordering_reward_info["total"],
                "reward_grasp": grasp_reward_info["total"],
                "ordering_reward_breakdown": ordering_reward_info,
                "grasp_reward_breakdown": grasp_reward_info,
                "requested_tool_class": requested_tool_class,
                "requested_tool_index": class_mapping.get(requested_tool_class),
                "selected_tool_class": None,
                "selected_tool_index": None,
                "correct_selection": False,
                "class_mapping": class_mapping,
                "metrics": None,
            }
            return info, float(ordering_reward_info["total"]) + float(grasp_reward_info["total"]), True, False, info

        motion_result = self.motion_bridge.execute(selected_tool, grasp_action)
        tool_verification = ((motion_result.metrics or {}).get("tool_verification") or {})
        final_tool_poses = None
        final_pose_query_success = True
        final_pose_query_error = None
        infrastructure_failure = False
        infrastructure_failure_reason = None
        pose_query_attempts = self.scene_manager.last_pose_query_attempts
        try:
            final_tool_poses = self.scene_manager.query_tool_poses(self.spawn_plan, fallback_to_spawn_pose=False)
            pose_query_attempts = self.scene_manager.last_pose_query_attempts
        except GazeboPoseQueryError as exc:
            final_pose_query_success = False
            final_pose_query_error = {"message": str(exc), "diagnostics": exc.diagnostics}
            infrastructure_failure = True
            infrastructure_failure_reason = "final_pose_query_timeout"
            self.infrastructure_failure_count += 1
        planning_success = bool(motion_result.metrics)
        trajectory_execution_success = bool(motion_result.metrics and motion_result.metrics.get("success"))
        reach_success = bool(trajectory_execution_success)
        pick_success = tool_verification.get("pick_success")
        place_success = tool_verification.get("place_success")
        task_success = tool_verification.get("task_success")
        tracking_error_position = None
        if motion_result.metrics and motion_result.metrics.get("tracking_error"):
            tracking_error_position = motion_result.metrics["tracking_error"].get("final_position_error_m")
        close_result = (motion_result.gripper_command_result or {}).get("close_command_result") or {}
        grasp_saturation_flags = motion_result.grasp_action_applied and [
            abs(float(motion_result.grasp_action_applied[0])) >= 0.019999,
            abs(float(motion_result.grasp_action_applied[1])) >= 0.019999,
            abs(float(motion_result.grasp_action_applied[2])) >= 0.009999,
            abs(float(motion_result.grasp_action_applied[3])) >= 0.349999,
            float(motion_result.grasp_action_applied[4]) <= 0.250001 or float(motion_result.grasp_action_applied[4]) >= 0.999999,
        ]
        ordering_reward_info = compute_ordering_reward_details(
            selected_tool=selected_tool,
            requested_tool_class=requested_tool_class,
            execution_success=reach_success,
            metrics=motion_result.metrics,
            retry_count=self.retry_count,
        )
        grasp_reward_info = compute_grasp_reward_details(
            selected_tool=selected_tool,
            execution_success=reach_success,
            tracking_error_position=tracking_error_position,
            grasp_action=grasp_action,
            retrieval_success_available=False,
            retrieval_success=None,
            failure_reason=motion_result.failure_reason,
            metrics=motion_result.metrics,
            gripper_moved_detected=close_result.get("moved_detected"),
            mapped_close_fraction=motion_result.gripper_command_sent,
            saturation_count=sum(1 for flag in grasp_saturation_flags if flag),
        )
        if reach_success and ordering_reward_info["correct_selection"]:
            self.completed_tools.append(selected_tool["name"])
        self.last_success = bool(task_success if task_success is not None else reach_success)
        info = {
            "planning_success": planning_success,
            "trajectory_execution_success": trajectory_execution_success,
            "execution_success": reach_success,
            "reach_success": reach_success,
            "grasp_success_available": pick_success is not None,
            "grasp_success": pick_success,
            "retrieval_success_available": place_success is not None,
            "retrieval_success": place_success,
            "pick_success": pick_success,
            "place_success": place_success,
            "task_success": task_success,
            "failure_reason": motion_result.failure_reason,
            "selected_tool_name": selected_tool["name"],
            "selected_tool_pose": selected_tool,
            "queried_final_tool_poses": final_tool_poses,
            "requested_tool_class": requested_tool_class,
            "requested_tool_index": class_mapping.get(requested_tool_class),
            "selected_tool_class": selected_tool.get("class"),
            "selected_tool_index": class_mapping.get(selected_tool.get("class")),
            "correct_selection": bool(ordering_reward_info["correct_selection"]),
            "class_mapping": class_mapping,
            "ordering_observation": ordering_observation.tolist(),
            "grasp_observation": grasp_observation.tolist(),
            "ordering_action": int(ordering_action),
            "grasp_action": [float(v) for v in grasp_action],
            "grasp_correction": [float(v) for v in grasp_action[:4]],
            "final_pickup_pose": motion_result.final_pickup_pose,
            "gripper_command_result": motion_result.gripper_command_result,
            "tool_verification": tool_verification,
            "reward_ordering": ordering_reward_info["total"],
            "reward_grasp": grasp_reward_info["total"],
            "ordering_reward_breakdown": ordering_reward_info,
            "grasp_reward_breakdown": grasp_reward_info,
            "final_pose_query_success": final_pose_query_success,
            "final_pose_query_error": final_pose_query_error,
            "initial_pose_query_success": True,
            "pose_query_attempts": pose_query_attempts,
            "infrastructure_failure": infrastructure_failure,
            "infrastructure_failure_reason": infrastructure_failure_reason,
            "episode_recoverable": infrastructure_failure,
            "gazebo_process_alive": self.launch_process is not None and self.launch_process.poll() is None,
            "metrics": motion_result.metrics,
            "motion_bridge": GazeboMotionBridge.to_dict(motion_result),
        }
        total_reward = float(ordering_reward_info["total"]) + float(grasp_reward_info["total"])
        return info, total_reward, True, False, info
