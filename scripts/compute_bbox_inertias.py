import os
import trimesh

MESH_DIR = os.path.expanduser("~/maira_ws/src/neura_robot_description/maira7M/meshes")

targets = [
    "Link0_body.stl",
    "Link1_body.stl",
    "Link2_body.stl",
    "Link3_body.stl",
    "Link4_body.stl",
    "Link5_body.stl",
    "Link6_body.stl",
    "Link7_body.stl",
]

print("Mesh bounding box extents (meters):\n")

for name in targets:
    path = os.path.join(MESH_DIR, name)
    if not os.path.exists(path):
        print(f"{name:15s}  NOT FOUND")
        continue

    mesh = trimesh.load_mesh(path, force='mesh')
    x, y, z = mesh.extents
    print(f"{name:15s}  x={x:.4f}  y={y:.4f}  z={z:.4f}")
