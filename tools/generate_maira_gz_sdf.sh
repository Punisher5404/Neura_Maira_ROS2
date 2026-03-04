#!/usr/bin/env bash
set -eo pipefail

# Safe source (avoid the AMENT_TRACE_SETUP_FILES nounset crash)
set +u
source /opt/ros/jazzy/setup.bash
source ~/maira_ws/install/setup.bash
set -u 2>/dev/null || true

URDF_DIR="$HOME/maira_ws/src/neura_robot_description/maira7M/urdf"
URDF_FILE="$URDF_DIR/maira7M.urdf"
TMP_SDF="/tmp/maira7m.sdf"
OUT_SDF="$HOME/maira_ws/maira7m_gz.sdf"

cd "$URDF_DIR"

echo "Generating SDF from: $URDF_FILE"
gz sdf -p "$URDF_FILE" > "$TMP_SDF"

echo "TMP_SDF size:"
wc -c "$TMP_SDF" || true

python3 - << 'PY'
from pathlib import Path
import re

tmp_sdf = Path("/tmp/maira7m.sdf")
s = tmp_sdf.read_text(errors="ignore")

if len(s.strip()) < 1000:
    print("ERROR: /tmp/maira7m.sdf looks too small / empty. First 200 chars:")
    print(s[:200])
    raise SystemExit(1)

# Fix mesh URIs (keep your existing hardcoded base for now)
base = "/home/zaryab_khan/maira_ws/install/share/neura_robot_description/"
s = s.replace("package://neura_robot_description/", f"file://{base}")
s = s.replace("model://neura_robot_description/",  f"file://{base}")

# Remove Gazebo Classic camera plugin if present
s = re.sub(r'<plugin[^>]*libgazebo_ros_camera\.so[^>]*>.*?</plugin>\s*', '',
           s, flags=re.DOTALL)

# Make model static (leave this for now; later we’ll remove for control)
s, _ = re.subn(r'(<model[^>]*>)', r'\1\n  <static>true</static>', s, count=1)

# --- Find links robustly: supports single or double quotes ---
link_names = re.findall(r"<link\s+name=['\"]([^'\"]+)['\"]", s)
print(f"Found {len(link_names)} links. Examples: {link_names[:8]}")

if not link_names:
    print("ERROR: No <link name=...> tags found in SDF.")
    print("This usually means gz sdf output is not what we expect.")
    raise SystemExit(2)

# Choose link7 if present, else last link containing '7'
target = None
for name in link_names:
    if name.lower() == "link7":
        target = name
        break
if target is None:
    for name in link_names[::-1]:
        if "7" in name:
            target = name
            break
if target is None:
    target = link_names[-1]

# Inject camera sensor into chosen link
pat = rf"(<link\s+name=['\"]{re.escape(target)}['\"]>)(.*?)(</link>)"
m = re.search(pat, s, flags=re.DOTALL)
if not m:
    raise SystemExit(f"ERROR: couldn't extract link block for {target}")

open_tag, body, close_tag = m.group(1), m.group(2), m.group(3)

if 'name="wrist_camera"' not in body and "name='wrist_camera'" not in body:
    sensor = """
    <sensor name="wrist_camera" type="camera">
      <pose>0 0 0.05 0 0 0</pose>
      <camera>
        <horizontal_fov>1.047</horizontal_fov>
        <image>
          <width>640</width>
          <height>480</height>
          <format>R8G8B8</format>
        </image>
        <clip>
          <near>0.05</near>
          <far>5.0</far>
        </clip>
      </camera>
      <always_on>true</always_on>
      <update_rate>30</update_rate>
      <visualize>true</visualize>
    </sensor>
    """
    body = body + sensor + "\n"
    s = s[:m.start()] + open_tag + body + close_tag + s[m.end():]
    print(f"Injected wrist_camera into link: {target}")
else:
    print(f"wrist_camera already present in link: {target}")

out = Path("/home/zaryab_khan/maira_ws/maira7m_gz.sdf")
out.write_text(s)
print(f"Wrote: {out}")
PY

echo "Done."
