#!/usr/bin/env python3
from __future__ import annotations

from pathlib import Path

from path_planning_core import (
    ObjectTargetRequest,
    generate_object_motion_targets,
    json_dump,
    pose_target_to_dict,
)


OUTPUT_DIR = Path("/home/zaryab_khan/maira_ws/generated/path_backup_test")


def main() -> int:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    requests = [
        ObjectTargetRequest("sample_center_object", (0.62, 0.00, 0.79), yaw_deg=0.0),
        ObjectTargetRequest("sample_left_object", (0.58, 0.18, 0.79), yaw_deg=25.0, approach_height=0.14),
        ObjectTargetRequest("sample_right_object", (0.88, -0.18, 0.80), yaw_deg=-55.0, retreat_height=0.22),
    ]

    payload = []
    lines = [
        "Object-Relative Target Generation Report",
        "note=tool_table_contact_is_still_suspect_so_generated_targets_only_enforce_table_clearance_not_contact_truth",
    ]
    for request in requests:
        generated = generate_object_motion_targets(request)
        payload.append(
            {
                "request": {
                    "object_name": request.object_name,
                    "object_center": list(request.object_center),
                    "yaw_deg": request.yaw_deg,
                    "approach_height": request.approach_height,
                    "grasp_height": request.grasp_height,
                    "retreat_height": request.retreat_height,
                    "table_top_z": request.table_top_z,
                    "min_table_clearance": request.min_table_clearance,
                },
                "targets": {name: pose_target_to_dict(target) for name, target in generated.items()},
            }
        )
        lines.append(f"{request.object_name}: object_center={request.object_center} yaw_deg={request.yaw_deg}")
        for name, target in generated.items():
            lines.append(f"  {name}={target.position}")

    json_dump(OUTPUT_DIR / "object_target_generation_samples.json", payload)
    (OUTPUT_DIR / "object_target_generation_report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
