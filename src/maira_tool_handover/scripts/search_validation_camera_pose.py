#!/usr/bin/env python3
from __future__ import annotations

import importlib.util
import json
import math
import sys
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

sys.path.append("/home/zaryab_khan/maira_ws/scripts")
from path_planning_core import ARM_JOINTS, ArmKinematics, rotation_matrix_from_rpy  # type: ignore


WORKSPACE = Path("/home/zaryab_khan/maira_ws")
GENERATED_URDF = WORKSPACE / "generated" / "maira_rg6_reference_project.urdf"
VALIDATION_LAUNCH = WORKSPACE / "src" / "maira_tool_handover" / "launch" / "tool_vision_validation.launch.py"
TABLE_SDF = WORKSPACE / "src" / "maira_tool_handover" / "models" / "table" / "model.sdf"
OUTPUT_JSON = WORKSPACE / "generated" / "tool_vision_validation" / "camera_pose_search.json"


@dataclass
class ProjectionResult:
    name: str
    world_xyz: list[float]
    camera_xyz: list[float]
    pixel_uv: list[float]
    inside: bool
    margin_px: float


@dataclass
class Candidate:
    score: float
    joints: list[float]
    table_center_error_m: float
    camera_xyz: list[float]
    camera_optical_z_world: list[float]
    optical_yaw_deg: float
    height_above_table_m: float
    projected: list[ProjectionResult]
    all_inside: bool
    min_margin_px: float
    grasp_limit_margin: float
    pos_error_m: float
    x_align: float
    z_align: float


def load_validation_layout() -> dict:
    spec = importlib.util.spec_from_file_location("tool_vision_validation_launch", VALIDATION_LAUNCH)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return {
        "platform_center": np.array([module.PLATFORM_CENTER_X, module.PLATFORM_CENTER_Y, module.PLATFORM_CENTER_Z], dtype=float),
        "tool_specs": [
            {
                "name": name,
                "xyz": np.array([x, y, z], dtype=float),
                "yaw": float(yaw),
            }
            for name, x, y, z, yaw in module.TOOL_SPECS
        ],
    }


def load_table_size() -> np.ndarray:
    root = ET.parse(TABLE_SDF).getroot()
    size_text = root.find(".//visual/geometry/box/size").text
    return np.fromstring(size_text, sep=" ")


def load_fixed_transform(target_link: str) -> np.ndarray:
    root = ET.parse(GENERATED_URDF).getroot()
    parent_to_joint = {}
    for joint in root.findall("joint"):
        child = joint.find("child")
        if child is not None:
            parent_to_joint[child.attrib["link"]] = joint

    chain = []
    link = target_link
    while link in parent_to_joint:
        joint = parent_to_joint[link]
        chain.append(joint)
        link = joint.find("parent").attrib["link"]
    chain.reverse()

    transform = np.eye(4)
    for joint in chain:
        origin = joint.find("origin")
        if origin is not None:
            xyz = np.fromstring(origin.attrib.get("xyz", "0 0 0"), sep=" ")
            rpy = np.fromstring(origin.attrib.get("rpy", "0 0 0"), sep=" ")
            local = np.eye(4)
            local[:3, :3] = rotation_matrix_from_rpy(rpy)
            local[:3, 3] = xyz
            transform = transform @ local
    return transform


def camera_intrinsics(width: int = 640, height: int = 480, hfov_rad: float = 1.047) -> tuple[float, float, float, float]:
    fx = width / (2.0 * math.tan(hfov_rad / 2.0))
    vfov = 2.0 * math.atan((height / width) * math.tan(hfov_rad / 2.0))
    fy = height / (2.0 * math.tan(vfov / 2.0))
    cx = width / 2.0
    cy = height / 2.0
    return fx, fy, cx, cy


def build_transform(rotation: np.ndarray, translation: np.ndarray) -> np.ndarray:
    transform = np.eye(4)
    transform[:3, :3] = rotation
    transform[:3, 3] = translation
    return transform


def project_point(T_world_camera_optical: np.ndarray, world_point: np.ndarray, fx: float, fy: float, cx: float, cy: float) -> tuple[np.ndarray, np.ndarray]:
    T_camera_world = np.linalg.inv(T_world_camera_optical)
    camera_point_h = T_camera_world @ np.array([world_point[0], world_point[1], world_point[2], 1.0], dtype=float)
    camera_point = camera_point_h[:3]
    z = camera_point[2]
    if z <= 1e-6:
        return camera_point, np.array([math.nan, math.nan], dtype=float)
    u = fx * (camera_point[0] / z) + cx
    v = fy * (camera_point[1] / z) + cy
    return camera_point, np.array([u, v], dtype=float)


def project_margin(pixel: np.ndarray, width: int = 640, height: int = 480) -> float:
    if not np.isfinite(pixel).all():
        return float("-inf")
    return min(pixel[0], width - pixel[0], pixel[1], height - pixel[1])


def optical_rotation(yaw_deg: float) -> np.ndarray:
    yaw_rad = math.radians(yaw_deg)
    x_axis = np.array([math.cos(yaw_rad), math.sin(yaw_rad), 0.0], dtype=float)
    z_axis = np.array([0.0, 0.0, -1.0], dtype=float)
    y_axis = np.cross(z_axis, x_axis)
    rotation = np.column_stack((x_axis, y_axis, z_axis))
    return rotation


def table_hit_point(camera_xyz: np.ndarray, optical_z_world: np.ndarray, tabletop_z: float) -> np.ndarray:
    dz = optical_z_world[2]
    if abs(dz) < 1e-8:
        return np.array([math.nan, math.nan, tabletop_z], dtype=float)
    t = (tabletop_z - camera_xyz[2]) / dz
    return camera_xyz + t * optical_z_world


def candidate_score(
    kinematics: ArmKinematics,
    T_grasp_to_cam_optical: np.ndarray,
    target_camera_xyz: np.ndarray,
    yaw_deg: float,
    tool_points: list[dict],
    table_center: np.ndarray,
    tabletop_z: float,
    seed_joints: np.ndarray,
) -> Candidate | None:
    R_cam = optical_rotation(yaw_deg)
    T_world_cam = build_transform(R_cam, target_camera_xyz)
    T_world_grasp = T_world_cam @ np.linalg.inv(T_grasp_to_cam_optical)
    target_position = T_world_grasp[:3, 3]
    desired_x_axis = T_world_grasp[:3, 0]
    desired_z_axis = T_world_grasp[:3, 2]

    try:
        solved = kinematics.solve_pose(target_position, desired_x_axis, desired_z_axis, seed_joints)
    except RuntimeError:
        return None

    joints = solved["joints"]
    # Recompute camera pose from solved joints.
    # Use the same fixed transform, so camera evaluation matches the solver output.
    grasp_transform = kinematics.fk(joints)
    camera_transform = grasp_transform @ T_grasp_to_cam_optical
    camera_xyz = camera_transform[:3, 3]
    optical_z_world = camera_transform[:3, 2]
    hit = table_hit_point(camera_xyz, optical_z_world, tabletop_z)
    table_center_error = float(np.linalg.norm(hit[:2] - table_center[:2]))

    fx, fy, cx, cy = camera_intrinsics()
    projected: list[ProjectionResult] = []
    all_inside = True
    min_margin = float("inf")
    for tool in tool_points:
        camera_xyz_point, uv = project_point(camera_transform, tool["xyz"], fx, fy, cx, cy)
        margin = project_margin(uv)
        inside = bool(np.isfinite(uv).all() and 0.0 <= uv[0] <= 640.0 and 0.0 <= uv[1] <= 480.0)
        all_inside = all_inside and inside and margin >= 20.0
        min_margin = min(min_margin, margin)
        projected.append(
            ProjectionResult(
                name=tool["name"],
                world_xyz=np.round(tool["xyz"], 4).tolist(),
                camera_xyz=np.round(camera_xyz_point, 4).tolist(),
                pixel_uv=np.round(uv, 2).tolist(),
                inside=inside,
                margin_px=float(margin),
            )
        )

    # Primary terms: all tools in frame with margin, optical axis intersects near table center,
    # camera stays near vertical, and solver remains away from joint limits.
    vertical_error = 1.0 - float(np.dot(optical_z_world, np.array([0.0, 0.0, -1.0], dtype=float)))
    score = (
        (0.0 if all_inside else 1000.0)
        + max(0.0, 20.0 - min_margin) * 2.0
        + table_center_error * 500.0
        + vertical_error * 200.0
        + solved["pos_error"] * 400.0
        + max(0.0, 0.05 - solved["limit_margin"]) * 100.0
    )

    return Candidate(
        score=float(score),
        joints=np.round(joints, 6).tolist(),
        table_center_error_m=round(table_center_error, 6),
        camera_xyz=np.round(camera_xyz, 6).tolist(),
        camera_optical_z_world=np.round(optical_z_world, 6).tolist(),
        optical_yaw_deg=float(yaw_deg),
        height_above_table_m=round(float(camera_xyz[2] - tabletop_z), 6),
        projected=projected,
        all_inside=bool(all_inside),
        min_margin_px=round(float(min_margin), 3),
        grasp_limit_margin=round(float(solved["limit_margin"]), 6),
        pos_error_m=round(float(solved["pos_error"]), 6),
        x_align=round(float(solved["x_align"]), 6),
        z_align=round(float(solved["z_align"]), 6),
    )


def main() -> int:
    layout = load_validation_layout()
    table_size = load_table_size()
    table_center = layout["platform_center"].copy()
    tabletop_z = float(table_center[2] + table_size[2] / 2.0)
    tool_points = layout["tool_specs"]
    tool_layout_center = np.mean([tool["xyz"] for tool in tool_points], axis=0)
    look_at = np.array([tool_layout_center[0], tool_layout_center[1], tabletop_z], dtype=float)

    kinematics = ArmKinematics(GENERATED_URDF)
    T_grasp_to_cam_optical = np.linalg.inv(kinematics.fk(np.zeros(len(ARM_JOINTS), dtype=float))) @ load_fixed_transform("maira7M_camera_optical_frame")
    seed_joints = np.array([3.14159, 0.374381, 3.14159, 1.646922, 0.073406, 1.868554, 0.003056], dtype=float)

    candidates: list[Candidate] = []
    x_offsets = [-0.06, -0.02, 0.02, 0.06]
    y_offsets = [-0.06, -0.02, 0.02, 0.06]
    heights = [0.78, 0.88, 0.98]
    yaws = [0.0, 45.0, 90.0, 135.0]
    for dx in x_offsets:
        for dy in y_offsets:
            for height in heights:
                target_camera_xyz = np.array([look_at[0] + dx, look_at[1] + dy, tabletop_z + height], dtype=float)
                for yaw in yaws:
                    candidate = candidate_score(
                        kinematics,
                        T_grasp_to_cam_optical,
                        target_camera_xyz,
                        yaw,
                        tool_points,
                        look_at,
                        tabletop_z,
                        seed_joints,
                    )
                    if candidate is not None:
                        candidates.append(candidate)

    candidates.sort(key=lambda item: item.score)
    best = candidates[0] if candidates else None
    summary = {
        "table_center": np.round(table_center, 6).tolist(),
        "tabletop_height": round(tabletop_z, 6),
        "table_size": np.round(table_size, 6).tolist(),
        "tool_layout_center": np.round(tool_layout_center, 6).tolist(),
        "target_look_at_point": np.round(look_at, 6).tolist(),
        "best_candidate": asdict(best) if best else None,
        "top_candidates": [asdict(candidate) for candidate in candidates[:10]],
    }
    OUTPUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_JSON.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0 if best else 1


if __name__ == "__main__":
    raise SystemExit(main())
