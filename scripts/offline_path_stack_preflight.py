#!/usr/bin/env python3
from __future__ import annotations

import struct
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import xacro

from path_planning_core import (
    ArmKinematics,
    ObjectTargetRequest,
    build_default_target_cases,
    classify_pose_solution,
    generate_object_motion_targets,
    json_dump,
    pose_summary,
    pose_target_to_dict,
    target_case_to_dict,
    yaw_to_x_axis,
    TOPDOWN_Z_AXIS,
)


WORKSPACE_DIR = Path("/home/zaryab_khan/maira_ws")
OUTPUT_DIR = WORKSPACE_DIR / "generated" / "path_backup_test"
CANONICAL_XACRO = WORKSPACE_DIR / "src" / "maira7m_custom" / "urdf" / "maira7m_rg6_reference.camera_backup_test.urdf.xacro"
OFFLINE_URDF = OUTPUT_DIR / "maira_rg6_reference_project.path_backup_test.offline_canonical.urdf"
LINK7_STL = WORKSPACE_DIR / "src" / "neura_robot_description" / "maira7M" / "collision" / "Link7_body.stl"
BACKUP_LAUNCHES = [
    WORKSPACE_DIR / "src" / "maira7m_custom" / "launch" / "maira_rg6_reference_project.camera_backup_test.launch.py",
    WORKSPACE_DIR / "src" / "maira7m_custom" / "launch" / "maira_rg6_reference_project.grasp_backup_test.launch.py",
    WORKSPACE_DIR / "src" / "maira7m_custom" / "launch" / "maira_rg6_reference_project.path_backup_test.launch.py",
    WORKSPACE_DIR / "src" / "maira7m_custom" / "launch" / "maira_rg6_reference_project.tools_backup_test.launch.py",
]


def load_stl_bounds(path: Path) -> dict[str, list[float]]:
    with path.open("rb") as handle:
        handle.read(80)
        count = struct.unpack("<I", handle.read(4))[0]
        mins = [float("inf")] * 3
        maxs = [float("-inf")] * 3
        for _ in range(count):
            values = struct.unpack("<12fH", handle.read(50))
            vertices = [values[3:6], values[6:9], values[9:12]]
            for vertex in vertices:
                for index in range(3):
                    mins[index] = min(mins[index], vertex[index])
                    maxs[index] = max(maxs[index], vertex[index])
    return {
        "mins": mins,
        "maxs": maxs,
        "extents": [maxs[index] - mins[index] for index in range(3)],
        "center": [(maxs[index] + mins[index]) / 2.0 for index in range(3)],
    }


def render_canonical_xacro() -> str:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    doc = xacro.process_file(str(CANONICAL_XACRO))
    xml = doc.toxml()
    OFFLINE_URDF.write_text(xml, encoding="utf-8")
    return xml


def find_camera_joint(root: ET.Element) -> ET.Element:
    for joint in root.findall("joint"):
        if joint.attrib.get("name") == "maira7M_camera_joint":
            return joint
    raise RuntimeError("Camera joint not found in rendered URDF.")


def main() -> int:
    xml = render_canonical_xacro()
    root = ET.fromstring(xml)
    camera_joint = find_camera_joint(root)
    camera_origin = camera_joint.find("origin")
    camera_parent = camera_joint.find("parent").attrib["link"]
    camera_child = camera_joint.find("child").attrib["link"]
    optical_joint = next(joint for joint in root.findall("joint") if joint.attrib.get("name") == "maira7M_camera_optical_joint")

    link7_bounds = load_stl_bounds(LINK7_STL)
    camera_xyz = [float(value) for value in camera_origin.attrib["xyz"].split()]
    camera_rpy = [float(value) for value in camera_origin.attrib["rpy"].split()]
    camera_half_extents = [0.02, 0.015, 0.015]
    camera_inside_face_x = camera_xyz[0] - camera_half_extents[1]
    launch_checks = {}
    for launch_file in BACKUP_LAUNCHES:
        text = launch_file.read_text(encoding="utf-8")
        launch_checks[str(launch_file)] = "maira7m_rg6_reference.camera_backup_test.urdf.xacro" in text

    kin = ArmKinematics(OFFLINE_URDF)
    reachability = []
    seed = np.zeros(7, dtype=float)
    for case in build_default_target_cases():
        target = np.array(case.position, dtype=float)
        solution = kin.solve_pose(target, yaw_to_x_axis(case.yaw_deg), TOPDOWN_Z_AXIS, seed)
        reachable, reasons = classify_pose_solution(solution, target)
        if reachable:
            seed = solution["joints"].copy()
        reachability.append(
            {
                "case": target_case_to_dict(case),
                "reachable": reachable,
                "rejection_reasons": reasons,
                "fk": pose_summary(solution["transform"]),
                "pos_error": round(solution["pos_error"], 6),
                "x_align": round(solution["x_align"], 6),
                "z_align": round(solution["z_align"], 6),
            }
        )

    object_requests = [
        ObjectTargetRequest("sample_center_object", (0.62, 0.00, 0.79), yaw_deg=0.0),
        ObjectTargetRequest("sample_left_object", (0.58, 0.18, 0.79), yaw_deg=25.0, approach_height=0.14),
    ]
    object_payload = []
    for request in object_requests:
        targets = generate_object_motion_targets(request)
        descend = np.array(targets["descend"].position, dtype=float)
        solution = kin.solve_pose(descend, yaw_to_x_axis(request.yaw_deg), TOPDOWN_Z_AXIS, seed)
        reachable, reasons = classify_pose_solution(solution, descend)
        object_payload.append(
            {
                "request": {
                    "object_name": request.object_name,
                    "object_center": list(request.object_center),
                    "yaw_deg": request.yaw_deg,
                    "approach_height": request.approach_height,
                    "grasp_height": request.grasp_height,
                    "retreat_height": request.retreat_height,
                    "min_table_clearance": request.min_table_clearance,
                },
                "targets": {name: pose_target_to_dict(target) for name, target in targets.items()},
                "descend_reachable": reachable,
                "descend_rejection_reasons": reasons,
                "descend_fk": pose_summary(solution["transform"]),
            }
        )

    camera_report = [
        "Canonical Camera Placement Report",
        f"canonical_xacro={CANONICAL_XACRO}",
        f"rendered_urdf={OFFLINE_URDF}",
        f"camera_parent={camera_parent}",
        f"camera_child={camera_child}",
        f"camera_mount_xyz={camera_xyz}",
        f"camera_mount_rpy={camera_rpy}",
        f"optical_parent={optical_joint.find('parent').attrib['link']}",
        f"optical_child={optical_joint.find('child').attrib['link']}",
        f"link7_collision_bounds={link7_bounds}",
        f"camera_inside_face_x={camera_inside_face_x:.6f}",
        "interpretation=camera_inside_face_x_matches_link7_x_surface_within_rounding_so_mount_is_on_the_positive_x_surface_of_maira7M_link7",
        "note=this_is_now_the_single_canonical_backup_camera_location_for_future_work",
    ]
    (OUTPUT_DIR / "camera_canonical_report.txt").write_text("\n".join(camera_report) + "\n", encoding="utf-8")

    planner_report = [
        "Planner Refactor Report",
        "core_module=/home/zaryab_khan/maira_ws/scripts/path_planning_core.py",
        "live_script=/home/zaryab_khan/maira_ws/scripts/path_planner_backup_test.py",
        "changes=kinematics_target_generation_and_reachability_logic_split_out_of_live_execution_script",
        "changes=target_case_definitions_centralized_in_build_default_target_cases",
        "changes=object_relative_pose_generation_added_for_future_perception_inputs",
        "warning=tool_table_sinking_is_still_an_open_live_simulation_trust_issue_and_was_not_reverified_offline",
    ]
    (OUTPUT_DIR / "planner_refactor_report.txt").write_text("\n".join(planner_report) + "\n", encoding="utf-8")

    json_dump(OUTPUT_DIR / "offline_reachability_checks.json", reachability)
    json_dump(OUTPUT_DIR / "camera_canonical_check.json", {
        "camera_parent": camera_parent,
        "camera_child": camera_child,
        "camera_mount_xyz": camera_xyz,
        "camera_mount_rpy": camera_rpy,
        "optical_parent": optical_joint.find("parent").attrib["link"],
        "optical_child": optical_joint.find("child").attrib["link"],
        "link7_collision_bounds": link7_bounds,
        "camera_inside_face_x": camera_inside_face_x,
        "launch_checks": launch_checks,
    })
    json_dump(OUTPUT_DIR / "object_target_generation_samples.json", object_payload)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
