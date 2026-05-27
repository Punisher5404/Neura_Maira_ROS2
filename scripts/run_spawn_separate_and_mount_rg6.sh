#!/usr/bin/env bash
set -euo pipefail

LOG_FILE=/tmp/maira_rg6_mount_test.log
: > "$LOG_FILE"
exec > >(tee -a "$LOG_FILE") 2>&1

ROOT_DIR="/home/zaryab_khan/maira_ws"
MOUNT_WORLD="$ROOT_DIR/worlds/maira_rg6_mount_world.sdf"
MAIRA_URDF_SRC="$ROOT_DIR/generated/maira7m_only_stable.urdf"
RG6_URDF_SRC_DEFAULT="$ROOT_DIR/generated/rg6_mesh.urdf"
RG6_URDF_SRC_FALLBACK="$ROOT_DIR/generated/rg6_standalone.urdf"
MAIRA_CTRL_YAML="$ROOT_DIR/config/maira_controllers.yaml"
RG6_CTRL_YAML="$ROOT_DIR/config/rg6_standalone_controllers.yaml"

DEMO_MODE="${DEMO_MODE:-1}"
PAUSE_AFTER_ATTACH="${PAUSE_AFTER_ATTACH:-0}"
KEEP_OPEN_SEC="${KEEP_OPEN_SEC:-0}"

# Active flange-targeted mount transform for the separate-entity attach flow.
# The detachable joint preserves the child pose at attach time, so these values
# define the effective final RG6 mount by controlling the spawn pose of rg6_sep.
# The MAiRA plugin still attaches to maira7M_link7, but this script composes the
# fixed link7->flange transform first so the RG6 is aligned to the real flange.
LINK7_TO_FLANGE_X="${LINK7_TO_FLANGE_X:-0.0}"
LINK7_TO_FLANGE_Y="${LINK7_TO_FLANGE_Y:-0.115}"
LINK7_TO_FLANGE_Z="${LINK7_TO_FLANGE_Z:-0.0}"
LINK7_TO_FLANGE_R="${LINK7_TO_FLANGE_R:--1.5707963267948966}"
LINK7_TO_FLANGE_P="${LINK7_TO_FLANGE_P:--1.5707963267948966}"
LINK7_TO_FLANGE_YAW="${LINK7_TO_FLANGE_YAW:-0.0}"

RG6_FLANGE_X="${RG6_FLANGE_X:--0.0463501}"
RG6_FLANGE_Y="${RG6_FLANGE_Y:--0.037757175}"
RG6_FLANGE_Z="${RG6_FLANGE_Z:--0.042629757}"
RG6_FLANGE_R="${RG6_FLANGE_R:-0.0}"
RG6_FLANGE_P="${RG6_FLANGE_P:--1.5707963267948966}"
RG6_FLANGE_YAW="${RG6_FLANGE_YAW:--1.5707963267948966}"

GZ_LOG=/tmp/maira_rg6_gz_sim.log
RSP_MAIRA_LOG=/tmp/rsp_maira.log
RSP_RG6_LOG=/tmp/rsp_rg6.log

echo "[$(date -Is)] Starting two-entity MAiRA+RG6 mount test"
echo "[$(date -Is)] DEMO_MODE=$DEMO_MODE PAUSE_AFTER_ATTACH=$PAUSE_AFTER_ATTACH KEEP_OPEN_SEC=$KEEP_OPEN_SEC"

if [[ ! -f "$MAIRA_URDF_SRC" ]]; then
  echo "ERROR: Missing MAiRA URDF: $MAIRA_URDF_SRC"
  exit 1
fi
if [[ ! -f "$MOUNT_WORLD" ]]; then
  echo "ERROR: Missing mount world: $MOUNT_WORLD"
  exit 1
fi

RG6_URDF_SRC="$RG6_URDF_SRC_DEFAULT"
if [[ ! -f "$RG6_URDF_SRC" ]]; then
  RG6_URDF_SRC="$RG6_URDF_SRC_FALLBACK"
fi
if [[ ! -f "$RG6_URDF_SRC" ]]; then
  echo "ERROR: Missing RG6 URDF at $RG6_URDF_SRC_DEFAULT and $RG6_URDF_SRC_FALLBACK"
  exit 1
fi

if [[ ! -f "$MAIRA_CTRL_YAML" ]]; then
  echo "ERROR: Missing MAiRA controller YAML: $MAIRA_CTRL_YAML"
  exit 1
fi

set +u
if [[ -f /opt/ros/jazzy/setup.bash ]]; then
  # shellcheck disable=SC1091
  source /opt/ros/jazzy/setup.bash
fi
if [[ -f "$ROOT_DIR/install/setup.bash" ]]; then
  # shellcheck disable=SC1091
  source "$ROOT_DIR/install/setup.bash"
fi
set -u

export GZ_SIM_RESOURCE_PATH="$ROOT_DIR/install/share:$ROOT_DIR/src:${GZ_SIM_RESOURCE_PATH:-}"
export IGN_GAZEBO_RESOURCE_PATH="$ROOT_DIR/install/share:$ROOT_DIR/src:${IGN_GAZEBO_RESOURCE_PATH:-}"

echo "[$(date -Is)] GZ_SIM_RESOURCE_PATH=$GZ_SIM_RESOURCE_PATH"
echo "[$(date -Is)] IGN_GAZEBO_RESOURCE_PATH=$IGN_GAZEBO_RESOURCE_PATH"

cleanup() {
  set +e
  if [[ "$DEMO_MODE" == "1" ]]; then
    echo "[$(date -Is)] DEMO_MODE=1, skipping cleanup. Processes remain running for visual verification."
    return
  fi
  echo "[$(date -Is)] Cleaning up background processes"
  kill "${GZ_PID:-}" "${RSP_MAIRA_PID:-}" "${RSP_RG6_PID:-}" >/dev/null 2>&1 || true
  pkill -f "robot_state_publisher.*robot_state_publisher_maira" >/dev/null 2>&1 || true
  pkill -f "robot_state_publisher.*robot_state_publisher_rg6" >/dev/null 2>&1 || true
  pkill -f "gz sim" >/dev/null 2>&1 || true
  sleep 1
}
trap cleanup EXIT

safe_kill_old() {
  echo "[$(date -Is)] Killing old Gazebo/ROS processes (safe)"
  pkill -f "gz sim|robot_state_publisher|ros_gz_sim create|controller_manager/spawner" >/dev/null 2>&1 || true
  sleep 2
  pkill -9 -f "gz sim|robot_state_publisher|ros_gz_sim create|controller_manager/spawner" >/dev/null 2>&1 || true
  sleep 1
}

wait_for_gz_world_service() {
  local attempts=50
  local svc="/world/empty/create"
  for _ in $(seq 1 "$attempts"); do
    if gz service -l 2>/dev/null | grep -q "^${svc}$"; then
      return 0
    fi
    sleep 1
  done
  echo "ERROR: Timed out waiting for Gazebo service ${svc}"
  return 1
}

pick_joint_states_topic_for_joint() {
  local joint="$1"
  local topic
  for topic in $(ros2 topic list 2>/dev/null | grep joint_states || true); do
    if joint_pos_from_topic "$topic" "$joint" >/dev/null 2>&1; then
      echo "$topic"
      return 0
    fi
  done
  return 1
}

joint_pos_from_topic() {
  local topic="$1"
  local joint="$2"
  local dump
  dump=$(mktemp)
  if ! timeout 10s ros2 topic echo --once "$topic" sensor_msgs/msg/JointState >"$dump" 2>/dev/null; then
    rm -f "$dump"
    return 1
  fi

  python3 - "$dump" "$joint" <<'PY'
import sys
path, joint = sys.argv[1], sys.argv[2]
with open(path, 'r', encoding='utf-8') as f:
    lines = [l.rstrip('\n') for l in f]

names, pos = [], []
section = None
for line in lines:
    s = line.strip()
    if s == 'name:':
        section = 'name'
        continue
    if s == 'position:':
        section = 'position'
        continue
    if s.endswith(':') and not s.startswith('-'):
        section = None
        continue
    if section in ('name', 'position') and s.startswith('- '):
        val = s[2:].strip()
        if section == 'name':
            names.append(val.strip('"\''))
        else:
            try:
                pos.append(float(val))
            except ValueError:
                pass

if not names or not pos:
    sys.exit(2)

n = min(len(names), len(pos))
for i in range(n):
    if names[i] == joint:
        print(pos[i])
        sys.exit(0)
sys.exit(3)
PY
  local rc=$?
  rm -f "$dump"
  return $rc
}

spawn_controller_with_candidates() {
  local controller="$1"
  shift
  local cm
  for cm in "$@"; do
    if timeout 45s ros2 run controller_manager spawner "$controller" --controller-manager "$cm" --controller-manager-timeout 30 >/dev/null 2>&1; then
      echo "$cm"
      return 0
    fi
  done
  return 1
}

report_rg6_visual_issues() {
  local patt="Unable to find file|Could not resolve|MeshManager|package://|model://"
  local out
  out=$(grep -Ei "$patt" "$GZ_LOG" | grep -Ei "rg6|RG6|rg6_description" || true)
  if [[ -n "$out" ]]; then
    echo "[$(date -Is)] RG6 visual/resource diagnostics (from $GZ_LOG):"
    echo "$out"
    return 1
  fi
  echo "[$(date -Is)] No RG6 mesh/resource resolution errors found in Gazebo log."
  return 0
}

print_mount_topics() {
  echo "[$(date -Is)] Detachable-joint topics:"
  gz topic -l | grep -E "/maira_rg6_mount/(state|attach|detach)" | head -n 30 || true
}

wait_attach_state_true() {
  local dump="${1:-}"
  local own_dump=0
  if [[ -z "$dump" ]]; then
    dump=$(mktemp)
    own_dump=1
    timeout 5s gz topic -e --json-output -t /maira_rg6_mount/state >"$dump" 2>/dev/null || true
  fi
  python3 - "$dump" <<'PY'
import json
import sys

def is_attached_msg(obj):
    if isinstance(obj, dict):
        # Most common variants: {"data":"attached"} or {"attached":true}
        if "data" in obj:
            v = obj["data"]
            if isinstance(v, bool):
                return v
            if isinstance(v, str):
                return v.strip().lower() == "attached"
        if "attached" in obj and isinstance(obj["attached"], bool):
            return obj["attached"]
        for vv in obj.values():
            if is_attached_msg(vv):
                return True
    if isinstance(obj, list):
        return any(is_attached_msg(v) for v in obj)
    return False

path = sys.argv[1]
seen = False
with open(path, "r", encoding="utf-8") as f:
    for line in f:
        line = line.strip()
        if not line:
            continue
        seen = True
        try:
            obj = json.loads(line)
        except Exception:
            continue
        if is_attached_msg(obj):
            print("attached state observed")
            sys.exit(0)

if not seen:
    print("no state messages received")
else:
    print("state messages received but no attached state")
sys.exit(1)
PY
  local rc=$?
  if [[ "$own_dump" == "1" ]]; then
    rm -f "$dump"
  fi
  return $rc
}

discover_pose_name() {
  local dump
  dump=$(mktemp)
  if ! timeout 8s gz topic -e -n 1 --json-output -t /world/empty/pose/info >"$dump" 2>/dev/null; then
    rm -f "$dump"
    return 1
  fi
  python3 - "$dump" "$@" <<'PY'
import json
import sys

path = sys.argv[1]
cands = sys.argv[2:]
with open(path, "r", encoding="utf-8") as f:
    obj = json.load(f)
names = {p.get("name", "") for p in obj.get("pose", [])}
for c in cands:
    if c in names:
        print(c)
        sys.exit(0)
sys.exit(1)
PY
  local rc=$?
  rm -f "$dump"
  return $rc
}

sample_pose_xyz_by_name() {
  local name="$1"
  local dump
  dump=$(mktemp)
  if ! timeout 8s gz topic -e -n 1 --json-output -t /world/empty/pose/info >"$dump" 2>/dev/null; then
    rm -f "$dump"
    return 1
  fi
  python3 - "$dump" "$name" <<'PY'
import json
import sys

path, name = sys.argv[1], sys.argv[2]
with open(path, "r", encoding="utf-8") as f:
    obj = json.load(f)
for p in obj.get("pose", []):
    if p.get("name", "") == name:
        pos = p.get("position", {})
        x = float(pos.get("x", 0.0))
        y = float(pos.get("y", 0.0))
        z = float(pos.get("z", 0.0))
        print(f"{x} {y} {z}")
        sys.exit(0)
sys.exit(1)
PY
  local rc=$?
  rm -f "$dump"
  return $rc
}

sample_pose_se3_by_name() {
  local name="$1"
  local dump
  dump=$(mktemp)
  if ! timeout 8s gz topic -e -n 1 --json-output -t /world/empty/pose/info >"$dump" 2>/dev/null; then
    rm -f "$dump"
    return 1
  fi
  python3 - "$dump" "$name" <<'PY'
import json
import sys

path, name = sys.argv[1], sys.argv[2]
with open(path, "r", encoding="utf-8") as f:
    obj = json.load(f)
for p in obj.get("pose", []):
    if p.get("name", "") == name:
        pos = p.get("position", {})
        rot = p.get("orientation", {})
        print(
            f"{float(pos.get('x', 0.0))} "
            f"{float(pos.get('y', 0.0))} "
            f"{float(pos.get('z', 0.0))} "
            f"{float(rot.get('x', 0.0))} "
            f"{float(rot.get('y', 0.0))} "
            f"{float(rot.get('z', 0.0))} "
            f"{float(rot.get('w', 1.0))}"
        )
        sys.exit(0)
sys.exit(1)
PY
  local rc=$?
  rm -f "$dump"
  return $rc
}

compose_spawn_pose_from_parent() {
  python3 - "$@" <<'PY'
import math
import sys

px, py, pz, qx, qy, qz, qw, lx, ly, lz, rr, rp, ry = map(float, sys.argv[1:])

def quat_to_matrix(x, y, z, w):
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    return [
        [1 - 2 * (yy + zz), 2 * (xy - wz), 2 * (xz + wy)],
        [2 * (xy + wz), 1 - 2 * (xx + zz), 2 * (yz - wx)],
        [2 * (xz - wy), 2 * (yz + wx), 1 - 2 * (xx + yy)],
    ]

def rpy_to_matrix(r, p, y):
    cr, sr = math.cos(r), math.sin(r)
    cp, sp = math.cos(p), math.sin(p)
    cy, sy = math.cos(y), math.sin(y)
    return [
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp, cp * sr, cp * cr],
    ]

def matmul(a, b):
    return [[sum(a[i][k] * b[k][j] for k in range(3)) for j in range(3)] for i in range(3)]

def matvec(a, v):
    return [sum(a[i][k] * v[k] for k in range(3)) for i in range(3)]

def matrix_to_rpy(r):
    pitch = math.atan2(-r[2][0], math.sqrt(r[0][0] ** 2 + r[1][0] ** 2))
    if abs(abs(pitch) - math.pi / 2) < 1e-6:
      roll = 0.0
      yaw = math.atan2(-r[0][1], r[1][1])
    else:
      roll = math.atan2(r[2][1], r[2][2])
      yaw = math.atan2(r[1][0], r[0][0])
    return roll, pitch, yaw

parent_r = quat_to_matrix(qx, qy, qz, qw)
local_r = rpy_to_matrix(rr, rp, ry)
world_r = matmul(parent_r, local_r)
dx, dy, dz = matvec(parent_r, [lx, ly, lz])
roll, pitch, yaw = matrix_to_rpy(world_r)
print(f"{px + dx} {py + dy} {pz + dz} {roll} {pitch} {yaw}")
PY
}

rpy_to_quat() {
  python3 - "$@" <<'PY'
import math
import sys

r, p, y = map(float, sys.argv[1:])
cr, sr = math.cos(r / 2.0), math.sin(r / 2.0)
cp, sp = math.cos(p / 2.0), math.sin(p / 2.0)
cy, sy = math.cos(y / 2.0), math.sin(y / 2.0)
qx = sr * cp * cy - cr * sp * sy
qy = cr * sp * cy + sr * cp * sy
qz = cr * cp * sy - sr * sp * cy
qw = cr * cp * cy + sr * sp * sy
print(f"{qx} {qy} {qz} {qw}")
PY
}

safe_kill_old

# Runtime copies only; tracked source files remain unchanged.
MAIRA_URDF_RT=$(mktemp /tmp/maira7m_mount_test_XXXXXX.urdf)
RG6_URDF_RT=$(mktemp /tmp/rg6_mount_test_XXXXXX.urdf)
MAIRA_CTRL_RT=$(mktemp /tmp/maira_mount_test_ctrl_XXXXXX.yaml)
RG6_CTRL_RT=$(mktemp /tmp/rg6_mount_test_ctrl_XXXXXX.yaml)
cp "$MAIRA_URDF_SRC" "$MAIRA_URDF_RT"
cp "$RG6_URDF_SRC" "$RG6_URDF_RT"
cp "$MAIRA_CTRL_YAML" "$MAIRA_CTRL_RT"
if [[ -f "$RG6_CTRL_YAML" ]]; then
  cp "$RG6_CTRL_YAML" "$RG6_CTRL_RT"
fi

# Controller YAML namespaced blocks so both managers can coexist.
sed -i "s#^controller_manager:#/maira7m_sep/controller_manager:#" "$MAIRA_CTRL_RT"
cat >> "$MAIRA_CTRL_RT" <<'YAML'
/maira7m_sep/arm_controller:
  ros__parameters:
    joints:
      - maira7M_joint1
      - maira7M_joint2
      - maira7M_joint3
      - maira7M_joint4
      - maira7M_joint5
      - maira7M_joint6
      - maira7M_joint7
    command_interfaces: [position]
    state_interfaces: [position, velocity]
YAML

if [[ -s "$RG6_CTRL_RT" ]]; then
  sed -i "s#^controller_manager:#/rg6_sep/controller_manager:#" "$RG6_CTRL_RT"
  cat >> "$RG6_CTRL_RT" <<'YAML'
/rg6_sep/gripper_controller:
  ros__parameters:
    joints:
      - rg6_right_finger_joint
      - rg6_left_finger_joint
    command_interfaces: [position]
    state_interfaces: [position, velocity]
    allow_partial_joints_goal: false
YAML
fi

# Runtime ROS/Gazebo patching for MAiRA and RG6.
sed -i "s#<robot_param_node>robot_state_publisher</robot_param_node>#<robot_param_node>robot_state_publisher_maira</robot_param_node>#g" "$MAIRA_URDF_RT"
sed -i "0,/<plugin filename=\"\/opt\/ros\/jazzy\/lib\/libgz_ros2_control-system.so\" name=\"gz_ros2_control::GazeboSimROS2ControlPlugin\">/s//&\\n      <ros><namespace>\\/maira7m_sep<\\/namespace><\\/ros>/" "$MAIRA_URDF_RT"
sed -i "s#<parameters>${MAIRA_CTRL_YAML}</parameters>#<parameters>${MAIRA_CTRL_RT}</parameters>#g" "$MAIRA_URDF_RT"
sed -i "/<\\/robot>/i\\  <gazebo>\\n    <plugin filename=\"gz-sim-detachable-joint-system\" name=\"gz::sim::systems::DetachableJoint\">\\n      <parent_link>maira7M_link7<\\/parent_link>\\n      <child_model>rg6_sep<\\/child_model>\\n      <child_link>rg6_base<\\/child_link>\\n      <attach_topic>\\/maira_rg6_mount\\/attach<\\/attach_topic>\\n      <detach_topic>\\/maira_rg6_mount\\/detach<\\/detach_topic>\\n      <output_topic>\\/maira_rg6_mount\\/state<\\/output_topic>\\n    <\\/plugin>\\n  <\\/gazebo>" "$MAIRA_URDF_RT"

if grep -q "<robot_param_node>robot_state_publisher</robot_param_node>" "$RG6_URDF_RT"; then
  sed -i "s#<robot_param_node>robot_state_publisher</robot_param_node>#<robot_param_node>robot_state_publisher_rg6</robot_param_node>#g" "$RG6_URDF_RT"
fi
if grep -q "libgz_ros2_control-system.so" "$RG6_URDF_RT"; then
  sed -i "0,/<plugin filename=\"\/opt\/ros\/jazzy\/lib\/libgz_ros2_control-system.so\" name=\"gz_ros2_control::GazeboSimROS2ControlPlugin\">/s//&\\n      <ros><namespace>\\/rg6_sep<\\/namespace><\\/ros>/" "$RG6_URDF_RT"
  sed -i "s#<parameters>${RG6_CTRL_YAML}</parameters>#<parameters>${RG6_CTRL_RT}</parameters>#g" "$RG6_URDF_RT"
else
  sed -i "/<\\/robot>/i\\  <ros2_control name=\"GazeboSimSystem\" type=\"system\">\\n    <hardware>\\n      <plugin>gz_ros2_control/GazeboSimSystem</plugin>\\n    </hardware>\\n    <joint name=\"rg6_right_finger_joint\">\\n      <command_interface name=\"position\"/>\\n      <state_interface name=\"position\"/>\\n      <state_interface name=\"velocity\"/>\\n    </joint>\\n    <joint name=\"rg6_left_finger_joint\">\\n      <command_interface name=\"position\"/>\\n      <state_interface name=\"position\"/>\\n      <state_interface name=\"velocity\"/>\\n    </joint>\\n  </ros2_control>\\n  <gazebo>\\n    <plugin filename=\"/opt/ros/jazzy/lib/libgz_ros2_control-system.so\" name=\"gz_ros2_control::GazeboSimROS2ControlPlugin\">\\n      <ros><namespace>/rg6_sep</namespace></ros>\\n      <parameters>${RG6_CTRL_RT}</parameters>\\n      <robot_param>robot_description</robot_param>\\n      <robot_param_node>robot_state_publisher_rg6</robot_param_node>\\n    </plugin>\\n  </gazebo>" "$RG6_URDF_RT"
fi

# Automatic RG6 visual fix: package://rg6_description -> absolute path for Gazebo Harmonic reliability.
if grep -q "package://rg6_description/" "$RG6_URDF_RT"; then
  echo "[$(date -Is)] Applying RG6 mesh URI runtime fix: package://rg6_description -> absolute path"
  sed -i "s#package://rg6_description/#${ROOT_DIR}/src/rg6_description/#g" "$RG6_URDF_RT"
fi

GZ_CMD=${GZ_CMD:-"gz sim -r $MOUNT_WORLD"}
echo "[$(date -Is)] Launching Gazebo: $GZ_CMD"
bash -lc "$GZ_CMD" > "$GZ_LOG" 2>&1 &
GZ_PID=$!

wait_for_gz_world_service

echo "[$(date -Is)] Starting robot_state_publisher_maira"
ros2 run robot_state_publisher robot_state_publisher "$MAIRA_URDF_RT" \
  --ros-args -r __node:=robot_state_publisher_maira -r __ns:=/maira7m_sep -p use_sim_time:=true >"$RSP_MAIRA_LOG" 2>&1 &
RSP_MAIRA_PID=$!
sleep 2

echo "[$(date -Is)] Spawning MAiRA entity maira7m_sep"
ros2 run ros_gz_sim create -name maira7m_sep -file "$MAIRA_URDF_RT"

echo "[$(date -Is)] Starting robot_state_publisher_rg6"
ros2 run robot_state_publisher robot_state_publisher "$RG6_URDF_RT" \
  --ros-args -r __node:=robot_state_publisher_rg6 -r __ns:=/rg6_sep -p use_sim_time:=true >"$RSP_RG6_LOG" 2>&1 &
RSP_RG6_PID=$!
sleep 2

PARENT_SPAWN_NAME=$(discover_pose_name "maira7M_link7" "maira7m_sep::maira7M_link7" "maira7M_flange" "maira7m_sep::maira7M_flange" || true)
RG6_SPAWN_X="0.0"
RG6_SPAWN_Y="0.0"
RG6_SPAWN_Z="0.8"
RG6_SPAWN_R="0.0"
RG6_SPAWN_P="0.0"
RG6_SPAWN_YAW="0.0"
if [[ -n "${PARENT_SPAWN_NAME:-}" ]]; then
  PARENT_SPAWN_POSE=$(sample_pose_se3_by_name "$PARENT_SPAWN_NAME" || true)
  if [[ -n "${PARENT_SPAWN_POSE:-}" ]]; then
    read -r PX PY PZ QX QY QZ QW <<<"$PARENT_SPAWN_POSE"
    # Pose discovery usually returns maira7M_link7 because the flange link has no
    # visuals. Compose the fixed link7->flange transform first, then the tuned
    # flange->rg6 mount transform so the child lands on the true flange geometry.
    FLANGE_POSE=$(compose_spawn_pose_from_parent \
      "$PX" "$PY" "$PZ" "$QX" "$QY" "$QZ" "$QW" \
      "$LINK7_TO_FLANGE_X" "$LINK7_TO_FLANGE_Y" "$LINK7_TO_FLANGE_Z" \
      "$LINK7_TO_FLANGE_R" "$LINK7_TO_FLANGE_P" "$LINK7_TO_FLANGE_YAW")
    read -r FX FY FZ FR FP FYAW <<<"$FLANGE_POSE"
    FLANGE_QUAT=$(rpy_to_quat "$FR" "$FP" "$FYAW")
    read -r FQX FQY FQZ FQW <<<"$FLANGE_QUAT"
    RG6_SPAWN_POSE=$(compose_spawn_pose_from_parent \
      "$FX" "$FY" "$FZ" "$FQX" "$FQY" "$FQZ" "$FQW" \
      "$RG6_FLANGE_X" "$RG6_FLANGE_Y" "$RG6_FLANGE_Z" \
      "$RG6_FLANGE_R" "$RG6_FLANGE_P" "$RG6_FLANGE_YAW")
    read -r RG6_SPAWN_X RG6_SPAWN_Y RG6_SPAWN_Z RG6_SPAWN_R RG6_SPAWN_P RG6_SPAWN_YAW <<<"$RG6_SPAWN_POSE"
  fi
fi
echo "[$(date -Is)] Active RG6 mount path: DetachableJoint parent=maira7M_link7 child=rg6_base; flange-target xyz=[$RG6_FLANGE_X $RG6_FLANGE_Y $RG6_FLANGE_Z] rpy=[$RG6_FLANGE_R $RG6_FLANGE_P $RG6_FLANGE_YAW]"
echo "[$(date -Is)] Spawning RG6 entity rg6_sep with computed world pose: x=$RG6_SPAWN_X y=$RG6_SPAWN_Y z=$RG6_SPAWN_Z R=$RG6_SPAWN_R P=$RG6_SPAWN_P Y=$RG6_SPAWN_YAW"
ros2 run ros_gz_sim create -name rg6_sep \
  -x "$RG6_SPAWN_X" -y "$RG6_SPAWN_Y" -z "$RG6_SPAWN_Z" \
  -R "$RG6_SPAWN_R" -P "$RG6_SPAWN_P" -Y "$RG6_SPAWN_YAW" \
  -file "$RG6_URDF_RT"

sleep 2
report_rg6_visual_issues || true

MOUNT_TOPICS=$(gz topic -l | grep -E "/maira_rg6_mount/(state|attach|detach)" | head -n 30 || true)
echo "[$(date -Is)] Detachable-joint topic snapshot:"
printf '%s\n' "$MOUNT_TOPICS"
if [[ -z "${MOUNT_TOPICS// }" ]]; then
  echo "ERROR: DetachableJoint topics are missing. Plugin not loaded."
  exit 1
fi
if ! grep -q "/maira_rg6_mount/attach" <<<"$MOUNT_TOPICS"; then
  echo "ERROR: Missing /maira_rg6_mount/attach topic. Plugin not ready for attach commands."
  exit 1
fi
if ! grep -q "/maira_rg6_mount/state" <<<"$MOUNT_TOPICS"; then
  echo "ERROR: Missing /maira_rg6_mount/state topic. Plugin state channel unavailable."
  exit 1
fi

echo "[$(date -Is)] Mounting RG6 to MAiRA flange via DetachableJoint attach topic"
ATTACH_STATE_DUMP=$(mktemp)
(timeout 5s gz topic -e --json-output -t /maira_rg6_mount/state >"$ATTACH_STATE_DUMP" 2>/dev/null) &
ATTACH_STATE_PID=$!
sleep 0.5
gz topic -t /maira_rg6_mount/detach -m gz.msgs.Empty -p 'unused: true' || true
sleep 1
gz topic -t /maira_rg6_mount/attach -m gz.msgs.Empty -p 'unused: true'
wait "$ATTACH_STATE_PID" || true
if ! wait_attach_state_true "$ATTACH_STATE_DUMP"; then
  echo "ERROR: Attach state did not report attached status within 5s"
  rm -f "$ATTACH_STATE_DUMP"
  exit 1
fi
rm -f "$ATTACH_STATE_DUMP"
echo "[$(date -Is)] Attach state confirmed. Letting physics settle for 2s."
sleep 2

CM_MAIRA_CANDIDATES=(
  /maira7m_sep/controller_manager
  /controller_manager
)

CM_RG6_CANDIDATES=(
  /rg6_sep/controller_manager
  /controller_manager
)

echo "[$(date -Is)] Spawning MAiRA arm controllers"
MAIRA_CM=$(spawn_controller_with_candidates arm_controller "${CM_MAIRA_CANDIDATES[@]}" || true)
if [[ -z "${MAIRA_CM:-}" ]]; then
  echo "ERROR: Could not spawn arm_controller for MAiRA"
  exit 1
fi
if ! timeout 45s ros2 run controller_manager spawner joint_state_broadcaster --controller-manager "$MAIRA_CM" --controller-manager-timeout 30 >/dev/null 2>&1; then
  echo "ERROR: Could not spawn joint_state_broadcaster using $MAIRA_CM"
  exit 1
fi

MAIRA_NS="${MAIRA_CM%/controller_manager}"
if [[ "$MAIRA_NS" == "$MAIRA_CM" ]]; then
  MAIRA_NS=""
fi
ARM_TRAJ_TOPIC="${MAIRA_NS}/arm_controller/joint_trajectory"
ARM_TRAJ_TOPIC="${ARM_TRAJ_TOPIC//\/\//\/}"

sleep 2
MAIRA_JS_TOPIC=$(pick_joint_states_topic_for_joint maira7M_joint1 || true)
if [[ -z "${MAIRA_JS_TOPIC:-}" ]]; then
  MAIRA_JS_TOPIC="/maira7m_sep/joint_states"
fi

echo "[$(date -Is)] Spawning RG6 gripper controllers"
RG6_CM=$(spawn_controller_with_candidates gripper_controller "${CM_RG6_CANDIDATES[@]}" || true)
if [[ -z "${RG6_CM:-}" ]]; then
  echo "ERROR: Could not spawn gripper_controller for RG6"
  exit 1
fi
if ! timeout 45s ros2 run controller_manager spawner joint_state_broadcaster --controller-manager "$RG6_CM" --controller-manager-timeout 30 >/dev/null 2>&1; then
  echo "ERROR: Could not spawn joint_state_broadcaster using $RG6_CM"
  exit 1
fi

RG6_NS="${RG6_CM%/controller_manager}"
if [[ "$RG6_NS" == "$RG6_CM" ]]; then
  RG6_NS=""
fi
RG6_CMD_TOPIC="${RG6_NS}/gripper_controller/joint_trajectory"
RG6_CMD_TOPIC="${RG6_CMD_TOPIC//\/\//\/}"
RG6_JS_TOPIC=$(pick_joint_states_topic_for_joint rg6_right_finger_joint || true)
if [[ -z "${RG6_JS_TOPIC:-}" ]]; then
  RG6_JS_TOPIC="/rg6_sep/joint_states"
fi

echo "[$(date -Is)] Manual control endpoints: MAiRA cm=$MAIRA_CM arm_topic=$ARM_TRAJ_TOPIC joint_states=$MAIRA_JS_TOPIC"
echo "[$(date -Is)] Manual control endpoints: RG6 cm=$RG6_CM gripper_topic=$RG6_CMD_TOPIC joint_states=$RG6_JS_TOPIC"

if [[ "$PAUSE_AFTER_ATTACH" == "1" ]]; then
  echo "[$(date -Is)] PAUSE_AFTER_ATTACH=1: Pausing 30s for screenshots"
  sleep 30
fi

FLANGE_POSE_NAME=$(discover_pose_name "maira7m_sep::maira7M_flange" "maira7M_flange" "maira7m_sep::maira7M_link7" "maira7M_link7" || true)
RG6_POSE_NAME=$(discover_pose_name "rg6_sep" "rg6_sep::rg6_base" "rg6_base" || true)
if [[ -z "${FLANGE_POSE_NAME:-}" || -z "${RG6_POSE_NAME:-}" ]]; then
  echo "ERROR: Could not discover pose names for flange or RG6 in /world/empty/pose/info"
  exit 1
fi
echo "[$(date -Is)] Pose tracking names: flange='$FLANGE_POSE_NAME' rg6='$RG6_POSE_NAME'"
RG6_POSE_BEFORE=$(sample_pose_xyz_by_name "$RG6_POSE_NAME" || true)
FLANGE_POSE_BEFORE=$(sample_pose_xyz_by_name "$FLANGE_POSE_NAME" || true)
if [[ -z "${RG6_POSE_BEFORE:-}" || -z "${FLANGE_POSE_BEFORE:-}" ]]; then
  echo "ERROR: Could not sample initial poses for RG6/flange"
  exit 1
fi
echo "[$(date -Is)] Initial poses: rg6=[$RG6_POSE_BEFORE] flange=[$FLANGE_POSE_BEFORE]"

MAIRA_J1_BEFORE=$(joint_pos_from_topic "$MAIRA_JS_TOPIC" maira7M_joint1 || echo "nan")
echo "[$(date -Is)] MAiRA joint1 before: $MAIRA_J1_BEFORE (topic: $MAIRA_JS_TOPIC)"
echo "[$(date -Is)] MAiRA joint_states snapshot BEFORE motion:"
timeout 8s ros2 topic echo --once "$MAIRA_JS_TOPIC" sensor_msgs/msg/JointState || true

VISIBLE_POSE='[1.0, -0.8, 0.8, -1.0, 0.7, 0.5, -0.5]'
HOME_POSE='[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]'

echo "[$(date -Is)] Commanding visible multi-joint pose: $VISIBLE_POSE"
ros2 topic pub --once "$ARM_TRAJ_TOPIC" trajectory_msgs/msg/JointTrajectory "{joint_names: [maira7M_joint1, maira7M_joint2, maira7M_joint3, maira7M_joint4, maira7M_joint5, maira7M_joint6, maira7M_joint7], points: [{positions: [1.0, -0.8, 0.8, -1.0, 0.7, 0.5, -0.5], time_from_start: {sec: 5, nanosec: 0}}]}" >/dev/null
sleep 6

MAIRA_J1_AT_POSE=$(joint_pos_from_topic "$MAIRA_JS_TOPIC" maira7M_joint1 || echo "nan")
echo "[$(date -Is)] MAiRA joint1 at visible pose: $MAIRA_J1_AT_POSE"
RG6_POSE_AT_POSE=$(sample_pose_xyz_by_name "$RG6_POSE_NAME" || true)
FLANGE_POSE_AT_POSE=$(sample_pose_xyz_by_name "$FLANGE_POSE_NAME" || true)
echo "[$(date -Is)] Pose at visible arm pose: rg6=[$RG6_POSE_AT_POSE] flange=[$FLANGE_POSE_AT_POSE]"

echo "[$(date -Is)] Returning MAiRA to home pose: $HOME_POSE"
ros2 topic pub --once "$ARM_TRAJ_TOPIC" trajectory_msgs/msg/JointTrajectory "{joint_names: [maira7M_joint1, maira7M_joint2, maira7M_joint3, maira7M_joint4, maira7M_joint5, maira7M_joint6, maira7M_joint7], points: [{positions: [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], time_from_start: {sec: 5, nanosec: 0}}]}" >/dev/null
sleep 6

MAIRA_J1_AFTER=$(joint_pos_from_topic "$MAIRA_JS_TOPIC" maira7M_joint1 || echo "nan")
echo "[$(date -Is)] MAiRA joint1 after home:  $MAIRA_J1_AFTER"
echo "[$(date -Is)] MAiRA joint_states snapshot AFTER motion:"
timeout 8s ros2 topic echo --once "$MAIRA_JS_TOPIC" sensor_msgs/msg/JointState || true

RG6_RIGHT_BEFORE=$(joint_pos_from_topic "$RG6_JS_TOPIC" rg6_right_finger_joint || echo "nan")
RG6_LEFT_BEFORE=$(joint_pos_from_topic "$RG6_JS_TOPIC" rg6_left_finger_joint || echo "nan")
echo "[$(date -Is)] RG6 fingers before: right=$RG6_RIGHT_BEFORE left=$RG6_LEFT_BEFORE (topic: $RG6_JS_TOPIC)"
RG6_RIGHT_OPEN="nan"
RG6_LEFT_OPEN="nan"

if [[ -n "${RG6_CM:-}" ]]; then
  echo "[$(date -Is)] Commanding RG6 via controller topic: $RG6_CMD_TOPIC"
  ros2 topic pub --once "$RG6_CMD_TOPIC" trajectory_msgs/msg/JointTrajectory "{joint_names: [rg6_right_finger_joint, rg6_left_finger_joint], points: [{positions: [-0.08, 0.08], time_from_start: {sec: 2, nanosec: 0}}]}" >/dev/null || true
  sleep 3
  RG6_RIGHT_OPEN=$(joint_pos_from_topic "$RG6_JS_TOPIC" rg6_right_finger_joint || echo "nan")
  RG6_LEFT_OPEN=$(joint_pos_from_topic "$RG6_JS_TOPIC" rg6_left_finger_joint || echo "nan")
  echo "[$(date -Is)] RG6 fingers open: right=$RG6_RIGHT_OPEN left=$RG6_LEFT_OPEN"
  ros2 topic pub --once "$RG6_CMD_TOPIC" trajectory_msgs/msg/JointTrajectory "{joint_names: [rg6_right_finger_joint, rg6_left_finger_joint], points: [{positions: [0.0, 0.0], time_from_start: {sec: 2, nanosec: 0}}]}" >/dev/null || true
else
  echo "[$(date -Is)] RG6 controller manager not found; attempting direct Gazebo joint command topic"
  RG6_GZ_TOPIC_RIGHT="/model/rg6_sep/joint/rg6_right_finger_joint/0/cmd_pos"
  RG6_GZ_TOPIC_LEFT="/model/rg6_sep/joint/rg6_left_finger_joint/0/cmd_pos"
  gz topic -t "$RG6_GZ_TOPIC_RIGHT" -m gz.msgs.Double -p 'data: 0.08' || true
  gz topic -t "$RG6_GZ_TOPIC_LEFT" -m gz.msgs.Double -p 'data: 0.08' || true
  sleep 3
  RG6_RIGHT_OPEN=$(joint_pos_from_topic "$RG6_JS_TOPIC" rg6_right_finger_joint || echo "nan")
  RG6_LEFT_OPEN=$(joint_pos_from_topic "$RG6_JS_TOPIC" rg6_left_finger_joint || echo "nan")
  echo "[$(date -Is)] RG6 fingers open: right=$RG6_RIGHT_OPEN left=$RG6_LEFT_OPEN"
  gz topic -t "$RG6_GZ_TOPIC_RIGHT" -m gz.msgs.Double -p 'data: 0.0' || true
  gz topic -t "$RG6_GZ_TOPIC_LEFT" -m gz.msgs.Double -p 'data: 0.0' || true
fi
sleep 3

RG6_RIGHT_AFTER=$(joint_pos_from_topic "$RG6_JS_TOPIC" rg6_right_finger_joint || echo "nan")
RG6_LEFT_AFTER=$(joint_pos_from_topic "$RG6_JS_TOPIC" rg6_left_finger_joint || echo "nan")
echo "[$(date -Is)] RG6 fingers after:  right=$RG6_RIGHT_AFTER left=$RG6_LEFT_AFTER"

MAIRA_MOVED=FAIL
RG6_MOVED=FAIL
RG6_FOLLOWS_MAIRA=FAIL
NO_FATAL_GZ=PASS

if python3 - "$MAIRA_J1_BEFORE" "$MAIRA_J1_AT_POSE" <<'PY'
import sys, math
try:
    a = float(sys.argv[1]); b = float(sys.argv[2])
    ok = math.isfinite(a) and math.isfinite(b) and abs(b - a) > 0.3
except Exception:
    ok = False
print("PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
PY
then
  MAIRA_MOVED=PASS
fi

if python3 - "$RG6_RIGHT_BEFORE" "$RG6_RIGHT_OPEN" "$RG6_RIGHT_AFTER" "$RG6_LEFT_BEFORE" "$RG6_LEFT_OPEN" "$RG6_LEFT_AFTER" <<'PY'
import sys, math
try:
    right_before = float(sys.argv[1]); right_open = float(sys.argv[2]); right_after = float(sys.argv[3])
    left_before = float(sys.argv[4]); left_open = float(sys.argv[5]); left_after = float(sys.argv[6])
    ok = (
      math.isfinite(right_before) and math.isfinite(right_open) and math.isfinite(right_after) and
      math.isfinite(left_before) and math.isfinite(left_open) and math.isfinite(left_after) and
      abs(right_open - right_before) > 5e-4 and
      abs(left_open - left_before) > 5e-4 and
      abs(right_after) < 5e-3 and
      abs(left_after) < 5e-3
    )
except Exception:
    ok = False
print("PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
PY
then
  RG6_MOVED=PASS
fi

if python3 - "$RG6_POSE_BEFORE" "$RG6_POSE_AT_POSE" "$FLANGE_POSE_BEFORE" "$FLANGE_POSE_AT_POSE" <<'PY'
import math
import sys

def parse_xyz(s):
    v = [float(x) for x in s.split()]
    if len(v) != 3:
        raise ValueError("xyz length")
    return v

def dist(a, b):
    return math.sqrt(sum((a[i] - b[i]) ** 2 for i in range(3)))

try:
    rg6_b = parse_xyz(sys.argv[1])
    rg6_p = parse_xyz(sys.argv[2])
    flg_b = parse_xyz(sys.argv[3])
    flg_p = parse_xyz(sys.argv[4])
    rg6_delta = dist(rg6_b, rg6_p)
    flange_delta = dist(flg_b, flg_p)
    at_pose_sep = dist(rg6_p, flg_p)
    ok = flange_delta > 0.05 and rg6_delta > 0.05 and at_pose_sep < 0.45 and abs(rg6_delta - flange_delta) < 0.40
except Exception:
    ok = False

print("PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
PY
then
  RG6_FOLLOWS_MAIRA=PASS
fi

if grep -Eiq "fatal|segmentation fault|assertion.*failed" "$GZ_LOG"; then
  NO_FATAL_GZ=FAIL
fi

echo
echo "========== MOUNT TEST SUMMARY =========="
echo "MAiRA arm moved (joint1 changed): $MAIRA_MOVED"
echo "RG6 joint moved (finger changed):   $RG6_MOVED"
echo "RG6 follows MAiRA flange motion:    $RG6_FOLLOWS_MAIRA"
echo "No fatal Gazebo errors:             $NO_FATAL_GZ"
echo "Log file: $LOG_FILE"
echo "Gazebo log: $GZ_LOG"
echo "========================================"

if ! report_rg6_visual_issues; then
  echo "[$(date -Is)] RG6 visual issue detected. Runtime URI fix was already applied to RG6 URDF copy at: $RG6_URDF_RT"
fi

echo
echo "Visual verification hints:"
echo "1) In Gazebo entity tree, click model 'maira7m_sep' then link 'maira7M_flange'."
echo "2) Model 'rg6_sep' should appear mounted at/near maira7M_flange and move with MAiRA arm motion."
echo "3) Replay motion by re-running trajectory command to /maira7m_sep/arm_controller/joint_trajectory if needed."

if [[ "$KEEP_OPEN_SEC" =~ ^[0-9]+$ ]] && (( KEEP_OPEN_SEC > 0 )); then
  echo "[$(date -Is)] KEEP_OPEN_SEC=$KEEP_OPEN_SEC: keeping simulation open for $KEEP_OPEN_SEC seconds"
  sleep "$KEEP_OPEN_SEC"
fi

if [[ "$DEMO_MODE" == "1" ]]; then
  disown "$GZ_PID" "$RSP_MAIRA_PID" "$RSP_RG6_PID" >/dev/null 2>&1 || true
  echo "[$(date -Is)] DEMO_MODE=1 complete: leaving Gazebo + ROS processes running."
  if [[ "$MAIRA_MOVED" == "PASS" && "$RG6_FOLLOWS_MAIRA" == "PASS" && "$NO_FATAL_GZ" == "PASS" ]]; then
    exit 0
  fi
  exit 2
fi

if [[ "$MAIRA_MOVED" == "PASS" && "$RG6_FOLLOWS_MAIRA" == "PASS" && "$NO_FATAL_GZ" == "PASS" ]]; then
  exit 0
fi
exit 2
