#!/usr/bin/env python3
from __future__ import annotations

import json
import math
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import minimize


ARM_JOINTS = [
    "maira7M_joint1",
    "maira7M_joint2",
    "maira7M_joint3",
    "maira7M_joint4",
    "maira7M_joint5",
    "maira7M_joint6",
    "maira7M_joint7",
]
OPEN_VALUE = 0.55
TABLE_TOP_Z = 0.75
TOPDOWN_Z_AXIS = np.array([0.0, 0.0, -1.0], dtype=float)
AXIS_ALIGN_MIN = 0.93


@dataclass(frozen=True)
class TargetCase:
    name: str
    position: tuple[float, float, float]
    yaw_deg: float
    expected_reachable: bool
    note: str


@dataclass(frozen=True)
class PoseTarget:
    label: str
    position: tuple[float, float, float]
    yaw_deg: float
    desired_x_axis: tuple[float, float, float]
    desired_z_axis: tuple[float, float, float]


@dataclass(frozen=True)
class ObjectTargetRequest:
    object_name: str
    object_center: tuple[float, float, float]
    yaw_deg: float = 0.0
    approach_height: float = 0.12
    grasp_height: float = 0.02
    retreat_height: float = 0.18
    table_top_z: float = TABLE_TOP_Z
    min_table_clearance: float = 0.02


def build_default_target_cases() -> list[TargetCase]:
    return [
        TargetCase("center_safe", (0.62, 0.00, 0.86), 0.0, True, "Central top-down target above the table."),
        TargetCase("left_safe", (0.58, 0.18, 0.87), 25.0, True, "Reachable point over the left-front area."),
        TargetCase("right_edge", (0.88, -0.18, 0.88), -55.0, True, "Edge target near the far-right side of the table."),
        TargetCase("far_boundary", (1.08, 0.00, 0.90), 0.0, True, "Boundary test near the practical reach limit."),
        TargetCase("too_far", (1.32, 0.00, 0.90), 0.0, False, "Intentionally unreachable far target."),
    ]


def yaw_to_x_axis(yaw_deg: float) -> np.ndarray:
    yaw = math.radians(yaw_deg)
    return np.array([math.cos(yaw), math.sin(yaw), 0.0], dtype=float)


def rotation_matrix_from_rpy(rpy: np.ndarray) -> np.ndarray:
    roll, pitch, yaw = rpy
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    return np.array(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ]
    )


def pose_summary(transform: np.ndarray) -> dict[str, list[float]]:
    return {
        "position": [round(float(value), 6) for value in transform[:3, 3]],
        "x_axis": [round(float(value), 6) for value in transform[:3, 0]],
        "z_axis": [round(float(value), 6) for value in transform[:3, 2]],
    }


def json_dump(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def classify_pose_solution(solution: dict, target_position: np.ndarray, table_top_z: float = TABLE_TOP_Z) -> tuple[bool, list[str]]:
    reasons = []
    if target_position[2] <= table_top_z + 0.04:
        reasons.append("target_z_too_close_to_table")
    if solution["pos_error"] > 0.03:
        reasons.append(f"position_error_too_high:{solution['pos_error']:.4f}")
    if solution["z_align"] < AXIS_ALIGN_MIN:
        reasons.append(f"topdown_alignment_too_low:{solution['z_align']:.4f}")
    if solution["x_align"] < 0.55:
        reasons.append(f"yaw_alignment_too_low:{solution['x_align']:.4f}")
    return (len(reasons) == 0, reasons)


def generate_object_motion_targets(request: ObjectTargetRequest) -> dict[str, PoseTarget]:
    desired_x = tuple(float(v) for v in yaw_to_x_axis(request.yaw_deg))
    desired_z = tuple(float(v) for v in TOPDOWN_Z_AXIS)
    center = np.array(request.object_center, dtype=float)
    safe_floor_z = request.table_top_z + request.min_table_clearance
    descend_z = max(center[2] + request.grasp_height, safe_floor_z)
    pregrasp_z = max(center[2] + request.approach_height, descend_z + 0.04)
    retreat_z = max(center[2] + request.retreat_height, pregrasp_z)

    xy = (float(center[0]), float(center[1]))
    return {
        "pregrasp": PoseTarget(
            label="pregrasp",
            position=(xy[0], xy[1], float(pregrasp_z)),
            yaw_deg=request.yaw_deg,
            desired_x_axis=desired_x,
            desired_z_axis=desired_z,
        ),
        "descend": PoseTarget(
            label="descend",
            position=(xy[0], xy[1], float(descend_z)),
            yaw_deg=request.yaw_deg,
            desired_x_axis=desired_x,
            desired_z_axis=desired_z,
        ),
        "retreat": PoseTarget(
            label="retreat",
            position=(xy[0], xy[1], float(retreat_z)),
            yaw_deg=request.yaw_deg,
            desired_x_axis=desired_x,
            desired_z_axis=desired_z,
        ),
    }


class ArmKinematics:
    def __init__(self, urdf_path: Path) -> None:
        root = ET.parse(urdf_path).getroot()
        self.parent_to_joint = {}
        self.joints_by_name = {}
        for joint in root.findall("joint"):
            self.joints_by_name[joint.attrib["name"]] = joint
            child = joint.find("child")
            if child is not None:
                self.parent_to_joint[child.attrib["link"]] = joint

        self.arm_limits = []
        self.arm_limit_centers = []
        for joint_name in ARM_JOINTS:
            joint = self.joints_by_name[joint_name]
            limit = joint.find("limit")
            lower = float(limit.attrib["lower"])
            upper = float(limit.attrib["upper"])
            self.arm_limits.append((lower, upper))
            self.arm_limit_centers.append((lower + upper) / 2.0)

        self.chain_to_grasp = self._chain_to("rg6_grasp_frame")

    def _chain_to(self, target_link: str) -> list[ET.Element]:
        chain = []
        link = target_link
        while link in self.parent_to_joint:
            joint = self.parent_to_joint[link]
            chain.append(joint)
            link = joint.find("parent").attrib["link"]
        return list(reversed(chain))

    def _origin_transform(self, joint: ET.Element) -> np.ndarray:
        transform = np.eye(4)
        origin = joint.find("origin")
        if origin is None:
            return transform
        xyz = np.fromstring(origin.attrib.get("xyz", "0 0 0"), sep=" ")
        rpy = np.fromstring(origin.attrib.get("rpy", "0 0 0"), sep=" ")
        transform[:3, :3] = rotation_matrix_from_rpy(rpy)
        transform[:3, 3] = xyz
        return transform

    @staticmethod
    def _axis_rotation(axis: np.ndarray, angle: float) -> np.ndarray:
        axis = np.array(axis, dtype=float)
        axis /= np.linalg.norm(axis)
        x, y, z = axis
        c = math.cos(angle)
        s = math.sin(angle)
        C = 1.0 - c
        rotation = np.array(
            [
                [c + x * x * C, x * y * C - z * s, x * z * C + y * s],
                [y * x * C + z * s, c + y * y * C, y * z * C - x * s],
                [z * x * C - y * s, z * y * C + x * s, c + z * z * C],
            ]
        )
        transform = np.eye(4)
        transform[:3, :3] = rotation
        return transform

    def fk(self, arm_positions: np.ndarray) -> np.ndarray:
        transform = np.eye(4)
        for joint in self.chain_to_grasp:
            transform = transform @ self._origin_transform(joint)
            if joint.attrib.get("type") != "fixed":
                joint_name = joint.attrib["name"]
                if joint_name in ARM_JOINTS:
                    angle = arm_positions[ARM_JOINTS.index(joint_name)]
                elif joint_name.startswith("rg6_"):
                    angle = OPEN_VALUE
                else:
                    angle = 0.0
                axis = np.fromstring(joint.find("axis").attrib.get("xyz", "0 0 1"), sep=" ")
                transform = transform @ self._axis_rotation(axis, angle)
        return transform

    def solve_pose(self, target_position: np.ndarray, desired_x_axis: np.ndarray, desired_z_axis: np.ndarray, seed: np.ndarray) -> dict:
        desired_x_axis = desired_x_axis / np.linalg.norm(desired_x_axis)
        desired_z_axis = desired_z_axis / np.linalg.norm(desired_z_axis)
        seeds = [
            seed.copy(),
            np.zeros(len(ARM_JOINTS), dtype=float),
            np.array(self.arm_limit_centers, dtype=float),
            np.array([0.0, -0.5, 0.0, 1.0, 0.0, -0.7, 0.0], dtype=float),
        ]

        best = None
        for candidate_seed in seeds:
            def cost(positions: np.ndarray) -> float:
                transform = self.fk(positions)
                position = transform[:3, 3]
                rotation = transform[:3, :3]
                x_axis = rotation[:, 0]
                z_axis = rotation[:, 2]
                pos_cost = 1200.0 * np.sum((position - target_position) ** 2)
                x_cost = 45.0 * np.sum((x_axis - desired_x_axis) ** 2)
                z_cost = 80.0 * np.sum((z_axis - desired_z_axis) ** 2)
                smooth_cost = 0.025 * np.sum((positions - seed) ** 2)
                center_cost = 0.003 * np.sum((positions - np.array(self.arm_limit_centers)) ** 2)
                return pos_cost + x_cost + z_cost + smooth_cost + center_cost

            result = minimize(
                cost,
                candidate_seed,
                method="L-BFGS-B",
                bounds=self.arm_limits,
                options={"maxiter": 500},
            )
            if not result.success:
                continue
            transform = self.fk(result.x)
            position = transform[:3, 3]
            rotation = transform[:3, :3]
            x_axis = rotation[:, 0]
            z_axis = rotation[:, 2]
            pos_error = float(np.linalg.norm(position - target_position))
            x_align = float(np.dot(x_axis, desired_x_axis))
            z_align = float(np.dot(z_axis, desired_z_axis))
            limit_margin = min(
                min(value - lower, upper - value) for value, (lower, upper) in zip(result.x, self.arm_limits)
            )
            candidate = {
                "joints": result.x.copy(),
                "cost": float(result.fun),
                "pos_error": pos_error,
                "x_align": x_align,
                "z_align": z_align,
                "limit_margin": float(limit_margin),
                "transform": transform,
            }
            if best is None or candidate["cost"] < best["cost"]:
                best = candidate
        if best is None:
            raise RuntimeError("IK solver failed to converge for all seeds.")
        return best


def target_case_to_dict(case: TargetCase) -> dict[str, Any]:
    return asdict(case)


def pose_target_to_dict(target: PoseTarget) -> dict[str, Any]:
    return asdict(target)
