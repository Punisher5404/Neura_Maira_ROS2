#!/usr/bin/env python3
from __future__ import annotations

import json
import os
import shutil
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import rclpy

from path_planning_core import TABLE_TOP_Z, TOPDOWN_Z_AXIS, ArmKinematics, ObjectTargetRequest, classify_pose_solution, generate_object_motion_targets
from rgbd_iteration_common import (
    CLOSE_VALUE,
    GENERATED_URDF,
    OPEN_VALUE,
    POSE_REACHED_TOL,
    RgbdIterationNode,
    TOOL_CENTER_Z,
    choose_pick_yaw_deg,
    json_dump,
    pick_lift_metrics,
    sample_tool_pose,
)


OUTPUT_DIR = Path("/home/zaryab_khan/maira_ws/generated/rgbd_grasp_recording_run")
YOLO_WEIGHTS = Path("/home/zaryab_khan/models/tools/best.pt")
PRESERVED_ROOT = Path("/home/zaryab_khan/maira_ws/preserved_successful_rgbd_grasp")
OBSERVATION_TARGET = np.array([0.46, 0.0, 0.98], dtype=float)
OBSERVATION_X_AXIS = np.array([1.0, 0.0, 0.0], dtype=float)
PREGRASP_HEIGHT = 0.11
DESCEND_HEIGHT = 0.0
RETREAT_HEIGHT = 0.17
STARTUP_SETTLE_SEC = 3.0
OBSERVATION_PAUSE_SEC = 1.0
PREGRASP_PAUSE_SEC = 1.2
LIFT_PAUSE_SEC = 2.0
EXIT_PAUSE_SEC = 1.0


class RecordingNode(RgbdIterationNode):
    def __init__(self) -> None:
        super().__init__()
        self.debug_model = None
        self.debug_model_error = ""
        self.debug_model_loaded = False
        self._load_debug_model()

    def _load_debug_model(self) -> None:
        if not YOLO_WEIGHTS.exists():
            self.debug_model_error = f"Missing weights: {YOLO_WEIGHTS}"
            return
        try:
            os.environ.setdefault("YOLO_CONFIG_DIR", "/tmp/Ultralytics")
            from ultralytics import YOLO

            self.debug_model = YOLO(str(YOLO_WEIGHTS))
            self.debug_model_loaded = True
        except Exception as exc:
            self.debug_model_error = str(exc)

    def render_debug_image(self, bgr_image: np.ndarray, path: Path) -> dict[str, Any]:
        path.parent.mkdir(parents=True, exist_ok=True)
        if self.debug_model_loaded and self.debug_model is not None:
            try:
                rendered = bgr_image.copy()
                result = self.debug_model.predict(source=rendered, conf=0.28, iou=0.45, device="cpu", verbose=False)[0]
                detection_count = 0
                model_names = getattr(self.debug_model.model, "names", {}) or getattr(self.debug_model, "names", {})
                if result.boxes is not None:
                    for box in result.boxes:
                        xyxy = box.xyxy[0].tolist()
                        cls_idx = int(box.cls[0].item())
                        score = float(box.conf[0].item())
                        label = str(model_names.get(cls_idx, cls_idx))
                        x_min, y_min, x_max, y_max = [int(round(value)) for value in xyxy]
                        cv2.rectangle(rendered, (x_min, y_min), (x_max, y_max), (255, 255, 0), 2)
                        cv2.putText(
                            rendered,
                            f"{label} {score:.2f}",
                            (x_min, max(18, y_min - 6)),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.7,
                            (255, 255, 0),
                            2,
                            cv2.LINE_AA,
                        )
                        detection_count += 1
                cv2.imwrite(str(path), rendered)
                return {"available": True, "path": str(path), "detection_count": detection_count}
            except Exception as exc:
                self.debug_model_error = str(exc)

        placeholder = np.zeros((480, 640, 3), dtype=np.uint8)
        cv2.putText(placeholder, "debug image unavailable", (55, 220), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
        if self.debug_model_error:
            cv2.putText(placeholder, self.debug_model_error[:48], (20, 270), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1, cv2.LINE_AA)
        cv2.imwrite(str(path), placeholder)
        return {"available": False, "path": str(path), "error": self.debug_model_error}

    def capture_local_depth(self, stem: str) -> dict[str, Any]:
        stats = self.depth_snapshot(stem)
        source_path = stats.get("path")
        if source_path:
            local_path = OUTPUT_DIR / f"{stem}_depth_mm.png"
            shutil.copy2(source_path, local_path)
            stats["path"] = str(local_path)
        return stats

    def capture_named_images(self, stem: str) -> dict[str, Any]:
        wrist = self.bridge.imgmsg_to_cv2(self.latest_images["maira"], desired_encoding="bgr8")
        overview = self.bridge.imgmsg_to_cv2(self.latest_images["overview"], desired_encoding="bgr8")
        wrist_path = OUTPUT_DIR / f"{stem}_wrist_rgb.png"
        overview_path = OUTPUT_DIR / f"{stem}_overview.png"
        cv2.imwrite(str(wrist_path), wrist)
        cv2.imwrite(str(overview_path), overview)
        return {
            "wrist_rgb": str(wrist_path),
            "overview": str(overview_path),
            "wrist_debug": self.render_debug_image(wrist, OUTPUT_DIR / f"{stem}_wrist_debug.png"),
            "depth": self.capture_local_depth(stem),
        }


def build_request(center: np.ndarray, yaw_deg: float) -> ObjectTargetRequest:
    return ObjectTargetRequest(
        object_name="screwdriver_grasp_green",
        object_center=(float(center[0]), float(center[1]), float(center[2])),
        yaw_deg=yaw_deg,
        approach_height=PREGRASP_HEIGHT,
        grasp_height=DESCEND_HEIGHT,
        retreat_height=RETREAT_HEIGHT,
        table_top_z=TABLE_TOP_Z,
        min_table_clearance=0.015,
    )


def solve_targets(kinematics: ArmKinematics, seed: np.ndarray, request: ObjectTargetRequest) -> tuple[dict[str, Any], dict[str, Any]]:
    generated = generate_object_motion_targets(request)
    solved: dict[str, Any] = {}
    solve_seed = seed.copy()
    for name in ("pregrasp", "descend", "retreat"):
        target = generated[name]
        target_position = np.array(target.position, dtype=float)
        solution = kinematics.solve_pose(
            target_position,
            np.array(target.desired_x_axis, dtype=float),
            np.array(target.desired_z_axis, dtype=float),
            solve_seed,
        )
        reachable, reasons = classify_pose_solution(solution, target_position)
        if name == "descend":
            reasons = [reason for reason in reasons if reason != "target_z_too_close_to_table"]
            reachable = len(reasons) == 0
        solved[name] = {
            "target_position": target_position,
            "solution": solution,
            "reachable": reachable,
            "reasons": reasons,
        }
        solve_seed = solution["joints"].copy()
    return generated, solved


def run_motion_stage_recording(
    node: RecordingNode,
    kinematics: ArmKinematics,
    solution: dict[str, Any],
    target_position: np.ndarray,
    duration_sec: float,
    settle_sec: float,
) -> dict[str, Any]:
    action = node.execute_joint_goal(solution["joints"], duration_sec=duration_sec, timeout_sec=240.0)
    joint_reached = bool(action.get("succeeded")) and node.wait_until_close(solution["joints"], timeout_sec=120.0)
    node.spin_for(settle_sec)
    current_transform = kinematics.fk(node.current_joint_positions())
    return {
        "action": action,
        "joint_reached": joint_reached,
        "target_position": [float(v) for v in target_position],
        "target_joints": [round(float(v), 6) for v in solution["joints"]],
        "achieved_pose": {
            "position": [round(float(v), 6) for v in current_transform[:3, 3]],
            "x_axis": [round(float(v), 6) for v in current_transform[:3, 0]],
            "z_axis": [round(float(v), 6) for v in current_transform[:3, 2]],
        },
        "achieved_pose_error": float(np.linalg.norm(current_transform[:3, 3] - target_position)),
        "rg6_joint": node.current_rg6_joint(),
    }


def write_summary_text(summary: dict[str, Any]) -> None:
    lines = ["RGB-D Recording Rerun Summary"]
    for key, value in summary.items():
        if isinstance(value, (dict, list, bool)):
            lines.append(f"{key}={json.dumps(value)}")
        else:
            lines.append(f"{key}={value}")
    (OUTPUT_DIR / "rerun_summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    if not GENERATED_URDF.exists():
        raise FileNotFoundError(f"Missing generated URDF: {GENERATED_URDF}")

    step_log: list[dict[str, Any]] = []
    kinematics = ArmKinematics(GENERATED_URDF)
    rclpy.init()
    node = RecordingNode()
    summary: dict[str, Any] = {
        "preserved_root": str(PRESERVED_ROOT),
        "manifest_json": str(PRESERVED_ROOT / "preserved_files_manifest.json"),
        "manifest_txt": str(PRESERVED_ROOT / "preserved_files_manifest.txt"),
        "rerun_output_dir": str(OUTPUT_DIR),
        "startup_settle_sec": STARTUP_SETTLE_SEC,
        "observation_pause_sec": OBSERVATION_PAUSE_SEC,
        "pregrasp_pause_sec": PREGRASP_PAUSE_SEC,
        "lift_pause_sec": LIFT_PAUSE_SEC,
        "used_known_target_logic": True,
        "detection_used_for_grasp": False,
        "debug_image_sidecar_used": False,
        "debug_image_available": bool(node.debug_model_loaded),
        "debug_image_error": node.debug_model_error,
        "final_result": "failure",
        "exact_blocker_if_failed": "",
    }

    def log_step(name: str, **payload: Any) -> None:
        event = {"step": name, "time_wall": time.time(), **payload}
        step_log.append(event)
        json_dump(OUTPUT_DIR / "step_log.json", step_log)

    try:
        node.wait_for_camera()
        node.wait_for_motion_ready()
        node.spin_for(STARTUP_SETTLE_SEC)
        node.publish_gripper(OPEN_VALUE)
        node.spin_for(0.8)

        initial_images = node.capture_named_images("initial")
        summary["initial_images"] = initial_images
        log_step("initial_images", **initial_images)

        observation_solution = kinematics.solve_pose(
            OBSERVATION_TARGET,
            OBSERVATION_X_AXIS,
            TOPDOWN_Z_AXIS,
            node.current_joint_positions(),
        )
        reachable, reasons = classify_pose_solution(observation_solution, OBSERVATION_TARGET)
        summary["observation_pose_reachable"] = reachable
        summary["observation_pose_reasons"] = reasons
        if not reachable:
            raise RuntimeError(f"Observation pose failed reachability checks: {reasons}")

        observation = run_motion_stage_recording(node, kinematics, observation_solution, OBSERVATION_TARGET, 6.0, 1.0)
        summary["observation"] = observation
        observation_images = node.capture_named_images("observation")
        summary["observation_images"] = observation_images
        log_step("observation_move", motion=observation, images=observation_images)
        if (not observation["joint_reached"]) or observation["achieved_pose_error"] > POSE_REACHED_TOL:
            raise RuntimeError("Observation pose did not converge closely enough during rerun.")
        node.spin_for(OBSERVATION_PAUSE_SEC)

        live_tool_before = sample_tool_pose()
        target_point = np.array(
            [float(live_tool_before["position"][0]), float(live_tool_before["position"][1]), TOOL_CENTER_Z],
            dtype=float,
        )
        summary["target_source_used"] = "gazebo_live_entity_pose"
        summary["target_point"] = target_point.tolist()
        summary["live_tool_pose_before"] = live_tool_before

        yaw_deg = choose_pick_yaw_deg(live_tool_before["orientation_xyzw"])
        request = build_request(target_point, yaw_deg)
        _, solved = solve_targets(kinematics, node.current_joint_positions(), request)
        summary["pick_request"] = {
            "object_name": request.object_name,
            "object_center": list(request.object_center),
            "yaw_deg": request.yaw_deg,
            "approach_height": request.approach_height,
            "grasp_height": request.grasp_height,
            "retreat_height": request.retreat_height,
        }
        summary["pick_reachability"] = {name: payload["reasons"] for name, payload in solved.items()}
        for name, payload in solved.items():
            if not payload["reachable"]:
                raise RuntimeError(f"{name} target failed reachability checks: {payload['reasons']}")

        pregrasp = run_motion_stage_recording(node, kinematics, solved["pregrasp"]["solution"], solved["pregrasp"]["target_position"], 5.0, 1.0)
        summary["pregrasp"] = pregrasp
        pregrasp_images = node.capture_named_images("pregrasp")
        summary["pregrasp_images"] = pregrasp_images
        log_step("pregrasp", motion=pregrasp, images=pregrasp_images)
        if (not pregrasp["joint_reached"]) or pregrasp["achieved_pose_error"] > POSE_REACHED_TOL:
            raise RuntimeError("Pregrasp did not converge closely enough during rerun.")
        node.spin_for(PREGRASP_PAUSE_SEC)

        descend = run_motion_stage_recording(node, kinematics, solved["descend"]["solution"], solved["descend"]["target_position"], 3.5, 1.2)
        summary["descend"] = descend
        descend_images = node.capture_named_images("descend")
        summary["descend_images"] = descend_images
        log_step("descend", motion=descend, images=descend_images)
        if (not descend["joint_reached"]) or descend["achieved_pose_error"] > POSE_REACHED_TOL:
            raise RuntimeError("Descend did not converge closely enough during rerun.")

        node.publish_gripper(CLOSE_VALUE)
        node.spin_for(1.5)
        summary["close_sent"] = True
        summary["close_rg6_joint"] = node.current_rg6_joint()
        log_step("close", close_rg6_joint=summary["close_rg6_joint"])

        retreat = run_motion_stage_recording(node, kinematics, solved["retreat"]["solution"], solved["retreat"]["target_position"], 4.5, 1.2)
        summary["retreat"] = retreat
        lift_images = node.capture_named_images("retreat_or_lift")
        summary["lift_images"] = lift_images
        log_step("retreat", motion=retreat, images=lift_images)
        if (not retreat["joint_reached"]) or retreat["achieved_pose_error"] > POSE_REACHED_TOL:
            raise RuntimeError("Retreat did not converge closely enough during rerun.")
        node.spin_for(LIFT_PAUSE_SEC)

        live_tool_after = sample_tool_pose()
        gripper_pose = kinematics.fk(node.current_joint_positions())
        lift = pick_lift_metrics(live_tool_before, live_tool_after, gripper_pose)
        summary["live_tool_pose_after"] = live_tool_after
        summary["lift_validation"] = lift
        summary["final_result"] = "success" if lift["pick_succeeded"] else "grasp_attempt_failed_no_lift"
        if not lift["pick_succeeded"]:
            summary["exact_blocker_if_failed"] = "Rerun completed but the tool did not lift and stay associated with the gripper."

        node.spin_for(EXIT_PAUSE_SEC)
        return_code = 0 if summary["final_result"] == "success" else 1
    except Exception as exc:
        summary["exact_blocker_if_failed"] = str(exc)
        return_code = 1
    finally:
        json_dump(OUTPUT_DIR / "rerun_summary.json", summary)
        write_summary_text(summary)
        if (PRESERVED_ROOT / "preserved_files_manifest.json").exists():
            shutil.copy2(PRESERVED_ROOT / "preserved_files_manifest.json", OUTPUT_DIR / "preserved_files_manifest.json")
        if (PRESERVED_ROOT / "preserved_files_manifest.txt").exists():
            shutil.copy2(PRESERVED_ROOT / "preserved_files_manifest.txt", OUTPUT_DIR / "preserved_files_manifest.txt")
        node.destroy_node()
        if rclpy.ok():
            try:
                rclpy.shutdown()
            except RuntimeError:
                pass
    return return_code


if __name__ == "__main__":
    raise SystemExit(main())
