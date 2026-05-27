#!/usr/bin/env python3
from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path


WORKSPACE = Path("/home/zaryab_khan/maira_ws")
PRESERVED_ROOT = WORKSPACE / "preserved_successful_rgbd_grasp"
PRESERVED_FILES_ROOT = PRESERVED_ROOT / "files"
MANIFEST_JSON = PRESERVED_ROOT / "preserved_files_manifest.json"
MANIFEST_TXT = PRESERVED_ROOT / "preserved_files_manifest.txt"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def copy_entry(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if source.is_dir():
        shutil.copytree(source, destination, dirs_exist_ok=True)
    else:
        shutil.copy2(source, destination)


def main() -> int:
    entries = [
        {
            "path": WORKSPACE / "src/maira7m_custom/urdf/maira7m_rg6_reference.rgbd_backup_test.urdf.xacro",
            "reason": "Successful RGB-D wrist camera robot description with canonical mount unchanged.",
            "category": "camera_launch",
        },
        {
            "path": WORKSPACE / "src/maira7m_custom/launch/maira_rg6_reference_project.rgbd_grasp_test.launch.py",
            "reason": "Successful RGB-D Gazebo/bridge/controller launch used in the grasp run.",
            "category": "camera_launch",
        },
        {
            "path": WORKSPACE / "worlds/maira_rg6_mount_world.rgbd_grasp_test.sdf",
            "reason": "Successful one-tool backup test world with the centerline screwdriver placement that reran cleanly.",
            "category": "scene",
        },
        {
            "path": WORKSPACE / "scripts/run_saved_maira_rg6_reference_project_rgbd_grasp_test.sh",
            "reason": "Saved launcher script used to bring up the successful RGB-D stack.",
            "category": "camera_launch",
        },
        {
            "path": WORKSPACE / "config/maira_rg6_reference_controllers.yaml",
            "reason": "Controller configuration used by the successful RGB-D launch.",
            "category": "control",
        },
        {
            "path": WORKSPACE / "generated/maira_rg6_reference_project.rgbd_grasp_test.urdf",
            "reason": "Generated URDF consumed by the grasp scripts during the successful run.",
            "category": "generated_runtime",
        },
        {
            "path": WORKSPACE / "scripts/path_planning_core.py",
            "reason": "IK/FK and motion-target generation used by the successful controlled grasp scripts.",
            "category": "control",
        },
        {
            "path": WORKSPACE / "scripts/rgbd_iteration_common.py",
            "reason": "Shared runtime helpers used by the successful RGB-D validation/grasp scripts.",
            "category": "grasp_logic",
        },
        {
            "path": WORKSPACE / "scripts/rgbd_camera_sanity_check.py",
            "reason": "Stage A script used in the successful RGB-D branch validation.",
            "category": "grasp_logic",
        },
        {
            "path": WORKSPACE / "scripts/rgbd_observation_pose_check.py",
            "reason": "Stage B script used in the successful observation-pose validation.",
            "category": "grasp_logic",
        },
        {
            "path": WORKSPACE / "scripts/rgbd_known_target_grasp_demo.py",
            "reason": "Exact Stage C known-target grasp script used for the successful lift.",
            "category": "grasp_logic",
        },
        {
            "path": WORKSPACE / "models/screwdriver_grasp_green",
            "reason": "Single grasp-friendly tool model used in the successful controlled grasp scene.",
            "category": "scene",
        },
        {
            "path": WORKSPACE / "generated/rgbd_grasp_iteration",
            "reason": "Existing successful evidence folder proving the RGB-D branch and controlled grasp result.",
            "category": "evidence",
        },
        {
            "path": WORKSPACE / "src/maira_tool_handover/maira_tool_handover/yolo_detector_node.py",
            "reason": "Debug-image publisher used for the recording rerun identification images without changing the grasp trigger.",
            "category": "recording_debug",
        },
        {
            "path": WORKSPACE / "src/maira_tool_handover/config/rgbd_any_tool_grasp_demo.yaml",
            "reason": "YOLO debug-node parameters used for the recording rerun debug image sidecar.",
            "category": "recording_debug",
        },
        {
            "path": Path("/home/zaryab_khan/models/tools/best.pt"),
            "reason": "External YOLO weights used only for the recording rerun debug image sidecar.",
            "category": "recording_debug",
        },
    ]

    PRESERVED_FILES_ROOT.mkdir(parents=True, exist_ok=True)
    manifest: list[dict[str, object]] = []
    for entry in entries:
        source = Path(entry["path"])
        if not source.exists():
            raise FileNotFoundError(f"Missing preserve source: {source}")

        rel = source.relative_to(source.anchor) if source.is_absolute() else source
        dest = PRESERVED_FILES_ROOT / rel
        copy_entry(source, dest)

        item = {
            "source_path": str(source),
            "preserved_copy_path": str(dest),
            "category": entry["category"],
            "reason": entry["reason"],
            "kind": "directory" if source.is_dir() else "file",
        }
        if source.is_file():
            item["size_bytes"] = source.stat().st_size
            item["sha256"] = sha256_file(source)
        manifest.append(item)

    payload = {
        "preserved_root": str(PRESERVED_ROOT),
        "preserved_files_root": str(PRESERVED_FILES_ROOT),
        "manifest_count": len(manifest),
        "files": manifest,
        "notes": [
            "Protected original files were not modified or copied as authoritative sources for this successful branch.",
            "The preserved set reflects the exact successful controlled RGB-D known-target grasp path plus the minimal debug-image sidecar used for recording rerun images.",
        ],
    }

    MANIFEST_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    lines = [
        "Preserved Successful RGB-D Grasp Manifest",
        f"preserved_root={PRESERVED_ROOT}",
        f"preserved_files_root={PRESERVED_FILES_ROOT}",
        f"manifest_count={len(manifest)}",
    ]
    for item in manifest:
        lines.append(
            f"{item['category']}: {item['source_path']} -> {item['preserved_copy_path']} ({item['kind']})"
        )
        lines.append(f"reason={item['reason']}")
    MANIFEST_TXT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(MANIFEST_JSON)
    print(MANIFEST_TXT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
