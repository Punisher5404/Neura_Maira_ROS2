import os, re
import trimesh

DYN_IN  = os.path.expanduser("~/maira_ws/src/neura_robot_description/maira7M/urdf/maira7M_dynamic_parameters_nominal.xacro")
DYN_OUT = os.path.expanduser("~/maira_ws/src/neura_robot_description/maira7M/urdf/maira7M_dynamic_parameters_clean.xacro")
MESH_DIR = os.path.expanduser("~/maira_ws/src/neura_robot_description/maira7M/meshes")

LINKS = list(range(0, 8))  # 0..7
BODY_MESH = {i: f"Link{i}_body.stl" for i in LINKS}

def box_inertia(m, x, y, z):
    ixx = (m/12.0) * (y*y + z*z)
    iyy = (m/12.0) * (x*x + z*z)
    izz = (m/12.0) * (x*x + y*y)
    return ixx, iyy, izz

with open(DYN_IN, "r", encoding="utf-8") as f:
    txt = f.read()

masses = {}
for i in LINKS:
    m = re.search(rf'name="mass_{i}".*?value\s*=\s*"([^"]+)"', txt)
    if not m:
        raise RuntimeError(f"Could not find mass_{i} in {DYN_IN}")
    masses[i] = float(m.group(1))

new_I = {}
print("Computing inertias from mesh bounding boxes:")
units_scale = 1.0

# detect mm vs m from Link0
probe = os.path.join(MESH_DIR, BODY_MESH[0])
mesh0 = trimesh.load_mesh(probe, force="mesh")
x0, y0, z0 = [float(v) for v in mesh0.extents]
if max(x0, y0, z0) > 10.0:
    units_scale = 0.001
    print("  Detected large STL units -> assuming millimeters. Scaling extents by 0.001 to meters.")
else:
    print("  STL units look like meters.")

def clamp(v, floor=1e-5):
    return max(v, floor)

for i in LINKS:
    mesh_path = os.path.join(MESH_DIR, BODY_MESH[i])
    if not os.path.exists(mesh_path):
        raise RuntimeError(f"Missing mesh: {mesh_path}")

    mesh = trimesh.load_mesh(mesh_path, force="mesh")
    x, y, z = [float(v) * units_scale for v in mesh.extents]

    ixx, iyy, izz = box_inertia(masses[i], x, y, z)
    ixx, iyy, izz = clamp(ixx), clamp(iyy), clamp(izz)

    new_I[i] = (ixx, iyy, izz, x, y, z)
    print(f"  Link{i}: m={masses[i]:.3f} kg, extents=({x:.4f},{y:.4f},{z:.4f}) m -> "
          f"I=({ixx:.6f},{iyy:.6f},{izz:.6f}) kg*m^2")

def replace_prop(name, value, s):
    return re.sub(
        rf'(<xacro:property\s+name="{re.escape(name)}"\s+value\s*=\s*")([^"]+)(".*?\/>)',
        rf'\g<1>{value}\g<3>',
        s
    )

out = txt
for i in LINKS:
    ixx, iyy, izz, *_ = new_I[i]
    out = replace_prop(f"i_xx_{i}", f"{ixx:.8f}", out)
    out = replace_prop(f"i_yy_{i}", f"{iyy:.8f}", out)
    out = replace_prop(f"i_zz_{i}", f"{izz:.8f}", out)

    out = replace_prop(f"i_xy_{i}", "0.0", out)
    out = replace_prop(f"i_xz_{i}", "0.0", out)
    out = replace_prop(f"i_yz_{i}", "0.0", out)

with open(DYN_OUT, "w", encoding="utf-8") as f:
    f.write(out)

print(f"\nWrote cleaned inertias to:\n  {DYN_OUT}")
print("Next: point maira7M.urdf.xacro to use maira7M_dynamic_parameters_clean (see instructions).")
