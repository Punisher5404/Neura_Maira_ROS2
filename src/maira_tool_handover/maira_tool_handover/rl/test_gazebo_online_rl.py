from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from maira_tool_handover.rl.controller_baselines import (
    action_within_bounds,
    choose_greedy_ordering,
    choose_heuristic_ordering,
    greedy_grasp_action,
    heuristic_grasp_action,
)
from maira_tool_handover.rl.gazebo_motion_bridge import GazeboMotionBridge, MotionBridgeResult
from maira_tool_handover.rl.gazebo_online_policies import GraspRLAgent
from maira_tool_handover.rl.gazebo_rewards import compute_grasp_reward_details, compute_ordering_reward_details
from maira_tool_handover.rl.gazebo_rl_env import GazeboRLEnv, GazeboRLEnvConfig
from maira_tool_handover.rl.gazebo_tool_scene_manager import GazeboPoseQueryError, GazeboToolSceneManager


class GazeboOnlineRLTests(unittest.TestCase):
    def make_env(self, reset_mode: str = "relaunch") -> GazeboRLEnv:
        return GazeboRLEnv(
            GazeboRLEnvConfig(
                headless=True,
                gui_final=False,
                post_episode_hold_sec=0,
                timeout_sec=300,
                reset_mode=reset_mode,
                num_tools=4,
                tool_classes=["hammer", "screwdriver", "wrench", "plier"],
                seed=1,
                training_motion_mode="full",
            )
        )

    def test_ordering_label_mapping_is_stable(self):
        tools = [
            {"name": "tool_hammer_0", "class": "hammer"},
            {"name": "tool_screwdriver_1", "class": "screwdriver"},
            {"name": "tool_wrench_2", "class": "wrench"},
            {"name": "tool_plier_3", "class": "plier"},
        ]
        expected = {"hammer": 0, "screwdriver": 1, "wrench": 2, "plier": 3}
        for _ in range(100):
            self.assertEqual(GazeboRLEnv.tool_index_by_class(tools), expected)

    def test_ordering_reward_prefers_correct_tool(self):
        hammer = {"name": "tool_hammer_0", "class": "hammer", "risk": 0.5, "difficulty": 0.8}
        wrench = {"name": "tool_wrench_2", "class": "wrench", "risk": 0.3, "difficulty": 0.6}
        correct = compute_ordering_reward_details(hammer, "hammer", True, {"joint_cost": 10.0, "makespan": 100.0})
        wrong = compute_ordering_reward_details(wrench, "hammer", True, {"joint_cost": 10.0, "makespan": 100.0})
        self.assertGreater(correct["total"], wrong["total"])
        self.assertTrue(correct["correct_selection"])
        self.assertFalse(wrong["correct_selection"])

    def test_grasp_reward_function_still_penalizes_small_close(self):
        reward = compute_grasp_reward_details(
            selected_tool={"name": "tool_hammer_0", "class": "hammer"},
            execution_success=True,
            tracking_error_position=0.001,
            grasp_action=[0.0, 0.0, 0.0, 0.0, 0.25],
            retrieval_success_available=False,
            retrieval_success=None,
            failure_reason=None,
            metrics={"joint_cost": 10.0, "makespan": 100.0},
            gripper_moved_detected=False,
            mapped_close_fraction=0.10,
            saturation_count=0,
        )
        self.assertLess(reward["close_fraction_penalty"], 0.0)

    def test_bounded_grasp_action_does_not_clip_to_edges(self):
        np.random.seed(0)
        agent = GraspRLAgent(
            obs_dim=9,
            action_low=np.asarray([-0.02, -0.02, -0.01, -0.35, 0.0], dtype=np.float32),
            action_high=np.asarray([0.02, 0.02, 0.01, 0.35, 1.0], dtype=np.float32),
        )
        saturations = []
        for _ in range(200):
            selection = agent.select_action(np.zeros((9,), dtype=np.float32), deterministic=False)
            action = np.asarray(selection.action, dtype=np.float32)
            self.assertTrue(np.isfinite(selection.log_prob))
            self.assertGreaterEqual(action[4], 0.25 - 1e-6)
            self.assertLessEqual(action[4], 1.0 + 1e-6)
            saturations.append(selection.diagnostics["action_saturation_flags"])
        saturation_rate = np.mean(saturations, axis=0)
        self.assertLess(float(saturation_rate[0]), 0.5)
        self.assertLess(float(saturation_rate[1]), 0.5)
        self.assertLess(float(saturation_rate[2]), 0.5)
        self.assertLess(float(saturation_rate[3]), 0.5)

    def test_grasp_pickup_pose_mapping_regression(self):
        bridge = GazeboMotionBridge(timeout_sec=10, training_motion_mode="full")
        selected_tool = {
            "name": "tool_hammer_0",
            "class": "hammer",
            "position": [0.70, 0.05, 0.372],
            "orientation": [0.0, 0.0, 0.0, 1.0],
        }
        grasp_action = [0.01, -0.01, 0.005, 0.1, 0.6]
        pose = bridge._final_pickup_pose(selected_tool, grasp_action)
        self.assertAlmostEqual(pose["z"], 0.377, places=6)
        self.assertTrue(isinstance(pose["x"], float))
        self.assertTrue(isinstance(pose["y"], float))

    def test_pose_query_retries_and_succeeds(self):
        manager = GazeboToolSceneManager()
        timeout_exc = subprocess.TimeoutExpired(cmd="gz topic -e -n 1 -t /world/empty/pose/info", timeout=15.0)
        success = subprocess.CompletedProcess(args=["gz"], returncode=0, stdout='pose { name: "tool_hammer_0" }\n', stderr="")
        with mock.patch.object(manager, "_topic_exists", return_value=True), \
             mock.patch.object(manager, "_service_exists", return_value=True), \
             mock.patch.object(manager, "_gazebo_process_alive", return_value=True), \
             mock.patch("maira_tool_handover.rl.gazebo_tool_scene_manager._run_shell", side_effect=[timeout_exc, timeout_exc, success]):
            text = manager.query_world_pose_text()
        self.assertIn("pose", text)
        self.assertEqual(manager.last_pose_query_attempts, 3)

    def test_delete_tools_waits_until_removed(self):
        manager = GazeboToolSceneManager()
        with mock.patch.object(manager, "remove_entity", side_effect=lambda name, timeout_sec=10.0: {"entity_name": name, "success": True}), \
             mock.patch.object(manager, "wait_for_entities_removed", return_value=True):
            result = manager.delete_tools(["tool_hammer_0", "tool_wrench_2"])
        self.assertTrue(result["success"])
        self.assertEqual(len(result["removals"]), 2)

    def test_scene_reset_falls_back_to_relaunch(self):
        env = self.make_env(reset_mode="scene")
        env.launch_process = mock.Mock()
        env.launch_process.poll.return_value = None
        env.current_tools = [{"name": "tool_hammer_0"}]
        env.spawn_plan = []
        env.scene_manager.delete_tools = mock.Mock(return_value={"success": False})
        env.scene_manager.build_spawn_plan = mock.Mock(return_value=[])
        env.scene_manager.spawn_tools = mock.Mock(return_value=[])
        env.scene_manager.wait_for_tool_poses = mock.Mock(return_value=[])
        env._controllers_active = mock.Mock(return_value=True)
        env._robot_at_start_state = mock.Mock(return_value=True)
        env._wait_for_controllers_active = mock.Mock(return_value=True)
        env._wait_for_robot_start_state = mock.Mock(return_value=True)
        env._reset_gripper_open = mock.Mock(return_value={"success": True})
        env.close = mock.Mock()
        env._start_bringup = mock.Mock()
        metadata = env._scene_reset(seed=1)
        self.assertTrue(metadata["fallback_relaunch_used"])
        env._start_bringup.assert_called_once()

    def test_sample_ordering_training_case_varies_requested_class(self):
        env = self.make_env()
        env.current_tools = [
            {"name": "tool_hammer_0", "class": "hammer", "available": True, "position": [0.60, 0.0, 0.37], "difficulty": 0.8, "risk": 0.5},
            {"name": "tool_screwdriver_1", "class": "screwdriver", "available": True, "position": [0.62, 0.01, 0.37], "difficulty": 0.55, "risk": 0.35},
            {"name": "tool_wrench_2", "class": "wrench", "available": True, "position": [0.65, 0.02, 0.37], "difficulty": 0.60, "risk": 0.30},
            {"name": "tool_plier_3", "class": "plier", "available": True, "position": [0.68, 0.03, 0.37], "difficulty": 0.65, "risk": 0.40},
        ]
        observed = set()
        for index in range(20):
            sample = env.sample_ordering_training_case(index, seed=5)
            observed.add(sample["requested_tool_class"])
        self.assertGreaterEqual(len(observed), 3)

    def test_final_pose_query_failure_is_nonfatal(self):
        env = self.make_env()
        env.current_tools = [
            {"name": "tool_hammer_0", "class": "hammer", "available": True, "position": [0.6, 0.0, 0.37], "orientation": [0.0, 0.0, 0.0, 1.0], "difficulty": 0.8, "risk": 0.5}
        ]
        env.requested_tools = ["tool_hammer_0"]
        env.spawn_plan = []
        env.motion_bridge = mock.Mock()
        env.motion_bridge.execute.return_value = MotionBridgeResult(
            success=True,
            failure_reason=None,
            metrics_log_path=None,
            metrics={"joint_cost": 10.0, "makespan": 100.0, "tracking_error": {"final_position_error_m": 0.001}},
            final_pickup_pose={"x": 0.6, "y": 0.0, "z": 0.37},
            grasp_action_applied=[0.0, 0.0, 0.0, 0.0, 0.4],
            gripper_command_sent=0.4,
            gripper_command_result={"close_command_result": {"moved_detected": True}},
            returncode=0,
            stdout_tail="",
            stderr_tail="",
            phase_timings={"motion_planning_s": 1.0, "motion_execution_s": 2.0, "gripper_execution_s": 0.5},
        )
        env.scene_manager.query_tool_poses = mock.Mock(side_effect=GazeboPoseQueryError("timeout", {"attempts": 5}))
        _info, _reward, _term, _trunc, step_info = env.step(0, [0.0, 0.0, 0.0, 0.0, 0.4])
        self.assertFalse(step_info["final_pose_query_success"])
        self.assertTrue(step_info["infrastructure_failure"])

    def test_conflicting_flags_are_rejected(self):
        from maira_tool_handover.rl import run_gazebo_online_rl_training as training

        args = argparse.Namespace(
            resume=False,
            resume_ordering=True,
            resume_grasp=False,
            reset_ordering=True,
            reset_grasp=False,
            ordering_checkpoint_prefix="a",
            grasp_checkpoint_prefix="b",
            ordering_updates_per_scene=1,
            grasp_updates_per_scene=1,
        )
        with self.assertRaises(SystemExit):
            training.validate_args(args)

    def test_invalid_grasp_updates_per_scene_is_rejected(self):
        from maira_tool_handover.rl import run_gazebo_online_rl_training as training

        args = argparse.Namespace(
            resume=False,
            resume_ordering=False,
            resume_grasp=False,
            reset_ordering=False,
            reset_grasp=False,
            ordering_checkpoint_prefix="a",
            grasp_checkpoint_prefix="b",
            ordering_updates_per_scene=20,
            grasp_updates_per_scene=2,
        )
        with self.assertRaises(SystemExit):
            training.validate_args(args)

    def test_same_seed_generates_same_spawn_plan(self):
        manager = GazeboToolSceneManager()
        plan_a = manager.build_spawn_plan(4, ["hammer", "screwdriver", "wrench", "plier"], seed=701)
        plan_b = manager.build_spawn_plan(4, ["hammer", "screwdriver", "wrench", "plier"], seed=701)
        self.assertEqual(
            [(
                tool.name,
                tool.tool_class,
                round(tool.x, 6),
                round(tool.y, 6),
                round(tool.z, 6),
                round(tool.yaw, 6),
            ) for tool in plan_a],
            [(
                tool.name,
                tool.tool_class,
                round(tool.x, 6),
                round(tool.y, 6),
                round(tool.z, 6),
                round(tool.yaw, 6),
            ) for tool in plan_b],
        )

    def test_heuristic_ordering_respects_requested_class(self):
        tools = [
            {"name": "tool_hammer_0", "class": "hammer", "available": True, "position": [0.7, 0.0, 0.37], "difficulty": 0.8, "risk": 0.5},
            {"name": "tool_screwdriver_1", "class": "screwdriver", "available": True, "position": [0.6, 0.0, 0.37], "difficulty": 0.55, "risk": 0.35},
        ]
        result = choose_heuristic_ordering(tools, "hammer")
        self.assertEqual(result["selected_tool"]["class"], "hammer")

    def test_greedy_ordering_wrong_class_cannot_win_on_distance_alone(self):
        tools = [
            {"name": "tool_hammer_0", "class": "hammer", "available": True, "position": [0.8, 0.0, 0.37], "difficulty": 0.8, "risk": 0.5},
            {"name": "tool_screwdriver_1", "class": "screwdriver", "available": True, "position": [0.35, 0.30, 0.37], "difficulty": 0.55, "risk": 0.35},
        ]
        result = choose_greedy_ordering(tools, "hammer")
        self.assertEqual(result["selected_tool"]["class"], "hammer")
        self.assertGreaterEqual(float(result["cost_components"]["wrong_class_penalty"]), 0.0)

    def test_heuristic_grasp_action_stays_within_bounds(self):
        result = heuristic_grasp_action({"class": "hammer"})
        self.assertTrue(action_within_bounds(result["action"]))

    def test_greedy_grasp_action_stays_within_bounds(self):
        result = greedy_grasp_action(
            {"class": "plier", "position": [0.68, 0.01, 0.372], "risk": 0.4, "difficulty": 0.65}
        )
        self.assertTrue(action_within_bounds(result["action"]))

    def test_comparison_fingerprint_unchanged_detection(self):
        from maira_tool_handover.rl import run_gazebo_controller_comparison as comparison

        temp_root = Path(tempfile.mkdtemp(prefix="comparison_fingerprint_test_"))
        policy_dir = temp_root / "policies"
        log_dir = temp_root / "logs"
        policy_dir.mkdir(parents=True)
        log_dir.mkdir(parents=True)
        ordering_latest = policy_dir / "gazebo_ordering_v2_latest.zip"
        ordering_best = policy_dir / "gazebo_ordering_v2_best.zip"
        ordering_state = policy_dir / "gazebo_ordering_v2_training_state.json"
        grasp_latest = policy_dir / "gazebo_grasp_sac_latest.zip"
        grasp_best = policy_dir / "gazebo_grasp_sac_best.zip"
        grasp_state = policy_dir / "gazebo_grasp_sac_training_state.json"
        env_state = policy_dir / "gazebo_environment_training_state.json"
        current_progress = log_dir / "gazebo_online_rl" / "current_training_progress.json"
        current_progress.parent.mkdir(parents=True)
        for path in [ordering_latest, ordering_best, grasp_latest, grasp_best]:
            path.write_bytes(b"checkpoint")
        ordering_state.write_text(json.dumps({"training_episode_count": 10}), encoding="utf-8")
        grasp_state.write_text(json.dumps({"training_episode_count": 20}), encoding="utf-8")
        env_state.write_text(json.dumps({"global_environment_episode_index": 30}), encoding="utf-8")
        current_progress.write_text(json.dumps({"status": "running"}), encoding="utf-8")
        with mock.patch.object(comparison, "POLICY_DIR", policy_dir), \
             mock.patch.object(comparison, "ENVIRONMENT_STATE_PATH", env_state), \
             mock.patch.object(comparison, "LEGACY_ORDERING_STATE_PATH", ordering_state), \
             mock.patch.object(comparison, "LEGACY_GRASP_STATE_PATH", grasp_state), \
             mock.patch.object(comparison, "CURRENT_PROGRESS_PATH", current_progress):
            before = comparison.fingerprint_paths("gazebo_ordering_v2", "gazebo_grasp_sac")
            after = comparison.fingerprint_paths("gazebo_ordering_v2", "gazebo_grasp_sac")
            result = comparison.verify_fingerprints_unchanged(before, after)
        self.assertTrue(result["unchanged"])

    def test_comparison_eval_executes_one_real_step_per_scene(self):
        from maira_tool_handover.rl import run_gazebo_controller_comparison as comparison

        temp_root = Path(tempfile.mkdtemp(prefix="comparison_eval_test_"))

        class FakeEnv:
            def __init__(self):
                self.step_calls = 0
                self.closed = False

            def reset(self, seed=None):
                return {
                    "tools": [
                        {"name": "tool_hammer_0", "class": "hammer", "available": True, "position": [0.6, 0.0, 0.37], "orientation": [0.0, 0.0, 0.0, 1.0], "difficulty": 0.8, "risk": 0.5},
                        {"name": "tool_screwdriver_1", "class": "screwdriver", "available": True, "position": [0.65, 0.02, 0.37], "orientation": [0.0, 0.0, 0.0, 1.0], "difficulty": 0.55, "risk": 0.35},
                    ],
                    "requested_tools": ["tool_hammer_0"],
                    "requested_tool_class": "hammer",
                    "requested_tool_index": 0,
                    "class_mapping": {"hammer": 0, "screwdriver": 1},
                    "ordering_observation": np.zeros((54,), dtype=np.float32),
                    "ordering_action_mask": np.asarray([1, 1, 0, 0, 0], dtype=np.float32),
                }

            def build_grasp_observation(self, _selected_tool):
                return np.zeros((9,), dtype=np.float32)

            def step(self, ordering_action, grasp_action):
                self.step_calls += 1
                info = {
                    "correct_selection": ordering_action == 0,
                    "execution_success": True,
                    "reach_success": True,
                    "reward_ordering": 80.0,
                    "reward_grasp": 20.0,
                    "final_pickup_pose": {"x": 0.6, "y": 0.0, "z": 0.37},
                    "gripper_command_result": {"moved_detected": True},
                    "final_pose_query_success": True,
                    "grasp_success": None,
                    "grasp_success_available": False,
                    "retrieval_success": None,
                    "retrieval_success_available": False,
                    "infrastructure_failure": False,
                    "failure_reason": None,
                    "ordering_reward_breakdown": {"total": 80.0},
                    "grasp_reward_breakdown": {"total": 20.0},
                    "metrics": {"joint_cost": 10.0, "makespan": 100.0, "tracking_error": {"final_position_error_m": 0.001}},
                    "motion_bridge": {"phase_timings": {"motion_planning_s": 1.0, "motion_execution_s": 2.0}},
                }
                return info, 100.0, True, False, info

            def close(self):
                self.closed = True

        fake_env = FakeEnv()
        args = argparse.Namespace(
            headless=True,
            timeout_sec=300,
            reset_mode="relaunch",
            num_tools=4,
            training_motion_mode="full",
            tool_classes="hammer,screwdriver,wrench,plier",
        )
        with mock.patch.object(comparison, "make_env", return_value=fake_env), \
             mock.patch.object(comparison, "cleanup_stale_processes", return_value=[]):
            episodes, _summary = comparison.run_controller_eval(
                args=args,
                label="heuristic",
                ordering_controller="heuristic",
                grasp_controller="heuristic",
                seeds=[701, 702],
                ordering_prefix="gazebo_ordering_v2",
                grasp_prefix="gazebo_grasp_sac",
                comparison_root=temp_root,
            )
        self.assertEqual(fake_env.step_calls, 2)
        self.assertEqual(len(episodes), 2)
        self.assertTrue((temp_root / "heuristic" / "episode_01_seed_701.json").is_file())

    def test_environment_counter_resolves_from_highest_available_source(self):
        from maira_tool_handover.rl import run_gazebo_online_rl_training as training

        temp_root = Path(tempfile.mkdtemp(prefix="gazebo_counter_test_"))
        policy_dir = temp_root / "policies"
        logs_root = temp_root / "logs" / "gazebo_online_rl" / "run_x"
        policy_dir.mkdir(parents=True)
        logs_root.mkdir(parents=True)
        (policy_dir / "gazebo_grasp_training_state.json").write_text(json.dumps({"global_episode_count": 533}), encoding="utf-8")
        (logs_root / "episode_000532.json").write_text("{}", encoding="utf-8")
        (logs_root / "episode_000533.json").write_text("{}", encoding="utf-8")
        (temp_root / "logs" / "gazebo_online_rl").mkdir(parents=True, exist_ok=True)
        (temp_root / "logs" / "gazebo_online_rl" / "current_training_progress.json").write_text(json.dumps({"global_episode_index": 533}), encoding="utf-8")

        with mock.patch.object(training, "POLICY_DIR", policy_dir), \
             mock.patch.object(training, "GAZEBO_ONLINE_ROOT", temp_root / "logs" / "gazebo_online_rl"), \
             mock.patch.object(training, "CURRENT_PROGRESS_PATH", temp_root / "logs" / "gazebo_online_rl" / "current_training_progress.json"), \
             mock.patch.object(training, "ENVIRONMENT_STATE_PATH", policy_dir / "gazebo_environment_training_state.json"), \
             mock.patch.object(training, "LEGACY_GRASP_STATE_PATH", policy_dir / "gazebo_grasp_training_state.json"), \
             mock.patch.object(training, "LEGACY_ORDERING_STATE_PATH", policy_dir / "gazebo_ordering_training_state.json"):
            resolved = training.resolve_environment_state()
        self.assertEqual(resolved.global_environment_episode_index, 533)

    def test_archive_reset_copies_old_ordering_files_without_overwrite(self):
        from maira_tool_handover.rl import run_gazebo_online_rl_training as training

        temp_root = Path(tempfile.mkdtemp(prefix="gazebo_archive_test_"))
        policy_dir = temp_root / "policies"
        archive_root = policy_dir / "archive"
        policy_dir.mkdir(parents=True)
        (policy_dir / "gazebo_ordering_ppo_latest.zip").write_text("latest", encoding="utf-8")
        (policy_dir / "gazebo_ordering_ppo_best.zip").write_text("best", encoding="utf-8")
        (policy_dir / "gazebo_ordering_training_state.json").write_text(json.dumps({"global_episode_count": 533, "best_total_reward": 12.0}), encoding="utf-8")

        with mock.patch.object(training, "POLICY_DIR", policy_dir), \
             mock.patch.object(training, "ARCHIVE_ROOT", archive_root):
            archive_dir = training.maybe_archive_existing_ordering(training.DEFAULT_ORDERING_PREFIX, 533, True)
        self.assertIsNotNone(archive_dir)
        self.assertTrue((Path(archive_dir) / "gazebo_ordering_ppo_latest.zip").is_file())
        self.assertTrue((policy_dir / "gazebo_ordering_ppo_latest.zip").is_file())

    def test_initialization_check_only_reset_ordering_resume_grasp(self):
        from maira_tool_handover.rl import run_gazebo_online_rl_training as training

        temp_root = Path(tempfile.mkdtemp(prefix="gazebo_init_test_"))
        policy_dir = temp_root / "policies"
        logs_root = temp_root / "logs" / "gazebo_online_rl"
        policy_dir.mkdir(parents=True)
        logs_root.mkdir(parents=True)
        (policy_dir / "gazebo_grasp_training_state.json").write_text(json.dumps({"global_episode_count": 533, "training_episode_count": 531}), encoding="utf-8")
        dummy_agent = GraspRLAgent(
            obs_dim=9,
            action_low=np.asarray([-0.02, -0.02, -0.01, -0.35, 0.0], dtype=np.float32),
            action_high=np.asarray([0.02, 0.02, 0.01, 0.35, 1.0], dtype=np.float32),
        )
        dummy_agent.save(policy_dir / "gazebo_grasp_sac_latest.zip")
        (logs_root / "current_training_progress.json").write_text(json.dumps({"global_episode_index": 533}), encoding="utf-8")
        run_dir = temp_root / "run_check"
        args = argparse.Namespace(
            episodes=3,
            resume=False,
            resume_ordering=False,
            resume_grasp=True,
            reset_ordering=True,
            reset_grasp=False,
            ordering_checkpoint_prefix="gazebo_ordering_v2",
            grasp_checkpoint_prefix="gazebo_grasp_sac",
            initialization_check_only=True,
            mode="full_gazebo_tools",
            train_ordering=False,
            train_grasp=False,
            train_both=True,
            eval_only=False,
            headless=True,
            gui_final=False,
            post_episode_hold_sec=0,
            save_every=5,
            save_on_exit=True,
            update_every=1,
            ordering_updates_per_scene=1,
            grasp_updates_per_scene=1,
            seed=1,
            num_tools=4,
            tool_classes="hammer,screwdriver,wrench,plier",
            timeout_sec=1,
            reset_mode="relaunch",
            training_motion_mode="full",
            continue_run_dir=str(run_dir),
            max_consecutive_infra_failures=5,
        )

        with mock.patch.object(training, "POLICY_DIR", policy_dir), \
             mock.patch.object(training, "GAZEBO_ONLINE_ROOT", logs_root), \
             mock.patch.object(training, "LATEST_ONLINE_SUMMARY", logs_root / "latest.json"), \
             mock.patch.object(training, "CURRENT_PROGRESS_PATH", logs_root / "current_training_progress.json"), \
             mock.patch.object(training, "ENVIRONMENT_STATE_PATH", policy_dir / "gazebo_environment_training_state.json"), \
             mock.patch.object(training, "LEGACY_GRASP_STATE_PATH", policy_dir / "gazebo_grasp_training_state.json"), \
             mock.patch.object(training, "LEGACY_ORDERING_STATE_PATH", policy_dir / "gazebo_ordering_training_state.json"), \
             mock.patch.object(training, "ARCHIVE_ROOT", policy_dir / "archive"), \
             mock.patch.object(training, "parse_args", return_value=args), \
             mock.patch("builtins.print") as print_mock:
            training.main()

        printed = "".join(str(call.args[0]) for call in print_mock.call_args_list if call.args)
        self.assertIn('"ordering_initialization": "fresh"', printed)
        self.assertIn('"grasp_initialization": "resumed"', printed)
        self.assertIn('"ordering_start_episode_count": 0', printed)
        self.assertIn('"grasp_start_episode_count": 531', printed)
        self.assertIn('"run_global_episode_start": 533', printed)

    def test_recoverable_episode_failure_does_not_abort_short_run(self):
        from maira_tool_handover.rl import run_gazebo_online_rl_training as training

        temp_root = Path(tempfile.mkdtemp(prefix="gazebo_online_rl_test_"))

        class FakeEnv:
            def __init__(self, _config):
                self.step_calls = 0

            def build_grasp_observation(self, _tool):
                return np.zeros((9,), dtype=np.float32)

            def reset(self, seed=None):
                return {
                    "spawn_results": [],
                    "tools": [
                        {"name": "tool_hammer_0", "class": "hammer", "available": True, "position": [0.6, 0.0, 0.37], "orientation": [0.0, 0.0, 0.0, 1.0], "difficulty": 0.8, "risk": 0.5},
                        {"name": "tool_screwdriver_1", "class": "screwdriver", "available": True, "position": [0.65, 0.02, 0.37], "orientation": [0.0, 0.0, 0.0, 1.0], "difficulty": 0.55, "risk": 0.35},
                    ],
                    "requested_tools": ["tool_hammer_0"],
                    "requested_tool_class": "hammer",
                    "requested_tool_index": 0,
                    "class_mapping": {"hammer": 0, "screwdriver": 1},
                    "ordering_observation": np.zeros((54,), dtype=np.float32),
                    "ordering_action_mask": np.asarray([1, 1, 0, 0, 0], dtype=np.float32),
                    "seed": seed,
                    "phase_timings": {},
                    "reset_metadata": {
                        "persistent_stack_reused": False,
                        "scene_reset_success": True,
                        "scene_reset_failed": False,
                        "fallback_relaunch_used": False,
                    },
                }

            def sample_ordering_training_case(self, sample_index, seed):
                return self.reset(seed=seed)

            def step(self, ordering_action, grasp_action):
                self.step_calls += 1
                if self.step_calls == 1:
                    raise GazeboPoseQueryError("forced timeout", {"attempt_count": 5})
                step_info = {
                    "execution_success": True,
                    "reach_success": True,
                    "grasp_success_available": False,
                    "grasp_success": None,
                    "retrieval_success_available": False,
                    "retrieval_success": None,
                    "failure_reason": None,
                    "selected_tool_name": "tool_hammer_0",
                    "selected_tool_pose": {"name": "tool_hammer_0", "class": "hammer"},
                    "requested_tool_class": "hammer",
                    "requested_tool_index": 0,
                    "selected_tool_class": "hammer",
                    "selected_tool_index": 0,
                    "correct_selection": True,
                    "class_mapping": {"hammer": 0, "screwdriver": 1},
                    "final_pickup_pose": {"x": 0.6, "y": 0.0, "z": 0.37},
                    "gripper_command_result": {"close_command_result": {"moved_detected": True, "phase_name": "PICK_GRASP_DESCEND"}},
                    "reward_ordering": 85.0,
                    "reward_grasp": 20.0,
                    "ordering_reward_breakdown": {"total": 85.0},
                    "grasp_reward_breakdown": {"total": 20.0},
                    "final_pose_query_success": True,
                    "final_pose_query_error": None,
                    "initial_pose_query_success": True,
                    "pose_query_attempts": 1,
                    "infrastructure_failure": False,
                    "infrastructure_failure_reason": None,
                    "metrics": {"joint_cost": 10.0, "makespan": 100.0, "operational_latency_s": 0.5},
                    "motion_bridge": {"success": True, "phase_timings": {"motion_planning_s": 1.0, "motion_execution_s": 2.0, "gripper_execution_s": 0.5}},
                }
                return step_info, 105.0, True, False, step_info

            def close(self):
                return None

        args = argparse.Namespace(
            episodes=3,
            resume=False,
            resume_ordering=False,
            resume_grasp=False,
            reset_ordering=False,
            reset_grasp=False,
            ordering_checkpoint_prefix="ordering_test",
            grasp_checkpoint_prefix="grasp_test",
            initialization_check_only=False,
            mode="full_gazebo_tools",
            train_ordering=True,
            train_grasp=True,
            train_both=True,
            eval_only=False,
            headless=True,
            gui_final=False,
            post_episode_hold_sec=0,
            save_every=5,
            save_on_exit=True,
            update_every=1,
            ordering_updates_per_scene=2,
            grasp_updates_per_scene=1,
            seed=1,
            num_tools=4,
            tool_classes="hammer,screwdriver,wrench,plier",
            timeout_sec=1,
            reset_mode="relaunch",
            training_motion_mode="full",
            continue_run_dir=str(temp_root / "run_test"),
            max_consecutive_infra_failures=5,
        )

        with mock.patch.object(training, "GAZEBO_ONLINE_ROOT", temp_root), \
             mock.patch.object(training, "LATEST_ONLINE_SUMMARY", temp_root / "latest.json"), \
             mock.patch.object(training, "CURRENT_PROGRESS_PATH", temp_root / "progress.json"), \
             mock.patch.object(training, "ENVIRONMENT_STATE_PATH", temp_root / "environment.json"), \
             mock.patch.object(training, "ARCHIVE_ROOT", temp_root / "archive"), \
             mock.patch.object(training, "POLICY_DIR", temp_root / "policies"), \
             mock.patch.object(training, "parse_args", return_value=args), \
             mock.patch.object(training, "GazeboRLEnv", FakeEnv):
            training.main()

        summary = json.loads((temp_root / "run_test" / "gazebo_online_rl_summary.json").read_text())
        self.assertEqual(summary["episodes_in_run"], 3)
        self.assertEqual(summary["infrastructure_failure_count"], 1)
        self.assertEqual(summary["ordering_training_episode_count_end"], 4)
        self.assertEqual(summary["grasp_training_episode_count_end"], 2)


if __name__ == "__main__":
    unittest.main()
