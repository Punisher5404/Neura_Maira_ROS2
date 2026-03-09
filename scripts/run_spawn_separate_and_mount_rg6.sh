#!/usr/bin/env bash
set -euo pipefail

LOG_FILE=/tmp/maira_rg6_mount_test.log
: > "$LOG_FILE"
exec > >(tee -a "$LOG_FILE") 2>&1

ROOT_DIR="/home/zaryab_khan/maira_ws"
MAIRA_URDF_SRC="$ROOT_DIR/generated/maira7m_only_stable.urdf"
RG6_URDF_SRC_DEFAULT="$ROOT_DIR/generated/rg6_mesh.urdf"
RG6_URDF_SRC_FALLBACK="$ROOT_DIR/generated/rg6_standalone.urdf"
MAIRA_CTRL_YAML="$ROOT_DIR/config/maira_controllers.yaml"
RG6_CTRL_YAML="$ROOT_DIR/config/rg6_standalone_controllers.yaml"

DEMO_MODE="${DEMO_MODE:-1}"
PAUSE_AFTER_ATTACH="${PAUSE_AFTER_ATTACH:-0}"
KEEP_OPEN_SEC="${KEEP_OPEN_SEC:-0}"

GZ_LOG=/tmp/maira_rg6_gz_sim.log
RSP_MAIRA_LOG=/tmp/rsp_maira.log
RSP_RG6_LOG=/tmp/rsp_rg6.log

echo "[$(date -Is)] Starting two-entity MAiRA+RG6 mount test"
echo "[$(date -Is)] DEMO_MODE=$DEMO_MODE PAUSE_AFTER_ATTACH=$PAUSE_AFTER_ATTACH KEEP_OPEN_SEC=$KEEP_OPEN_SEC"

if [[ ! -f "$MAIRA_URDF_SRC" ]]; then
  echo "ERROR: Missing MAiRA URDF: $MAIRA_URDF_SRC"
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
    command_interfaces:
      - position
YAML
fi

# Runtime ROS/Gazebo patching for MAiRA and RG6.
sed -i "s#<robot_param_node>robot_state_publisher</robot_param_node>#<robot_param_node>robot_state_publisher_maira</robot_param_node>#g" "$MAIRA_URDF_RT"
sed -i "0,/<plugin filename=\"\/opt\/ros\/jazzy\/lib\/libgz_ros2_control-system.so\" name=\"gz_ros2_control::GazeboSimROS2ControlPlugin\">/s//&\\n      <ros><namespace>\\/maira7m_sep<\\/namespace><\\/ros>/" "$MAIRA_URDF_RT"
sed -i "s#<parameters>${MAIRA_CTRL_YAML}</parameters>#<parameters>${MAIRA_CTRL_RT}</parameters>#g" "$MAIRA_URDF_RT"

if grep -q "<robot_param_node>robot_state_publisher</robot_param_node>" "$RG6_URDF_RT"; then
  sed -i "s#<robot_param_node>robot_state_publisher</robot_param_node>#<robot_param_node>robot_state_publisher_rg6</robot_param_node>#g" "$RG6_URDF_RT"
fi
if grep -q "libgz_ros2_control-system.so" "$RG6_URDF_RT"; then
  sed -i "0,/<plugin filename=\"\/opt\/ros\/jazzy\/lib\/libgz_ros2_control-system.so\" name=\"gz_ros2_control::GazeboSimROS2ControlPlugin\">/s//&\\n      <ros><namespace>\\/rg6_sep<\\/namespace><\\/ros>/" "$RG6_URDF_RT"
  sed -i "s#<parameters>${RG6_CTRL_YAML}</parameters>#<parameters>${RG6_CTRL_RT}</parameters>#g" "$RG6_URDF_RT"
else
  sed -i "/<\\/robot>/i\\  <ros2_control name=\"GazeboSimSystem\" type=\"system\">\\n    <hardware>\\n      <plugin>gz_ros2_control/GazeboSimSystem</plugin>\\n    </hardware>\\n    <joint name=\"rg6_right_finger_joint\">\\n      <command_interface name=\"position\"/>\\n      <state_interface name=\"position\"/>\\n      <state_interface name=\"velocity\"/>\\n    </joint>\\n  </ros2_control>\\n  <gazebo>\\n    <plugin filename=\"/opt/ros/jazzy/lib/libgz_ros2_control-system.so\" name=\"gz_ros2_control::GazeboSimROS2ControlPlugin\">\\n      <ros><namespace>/rg6_sep</namespace></ros>\\n      <parameters>${RG6_CTRL_RT}</parameters>\\n      <robot_param>robot_description</robot_param>\\n      <robot_param_node>robot_state_publisher_rg6</robot_param_node>\\n    </plugin>\\n  </gazebo>" "$RG6_URDF_RT"
fi

# Automatic RG6 visual fix: package://rg6_description -> absolute path for Gazebo Harmonic reliability.
if grep -q "package://rg6_description/" "$RG6_URDF_RT"; then
  echo "[$(date -Is)] Applying RG6 mesh URI runtime fix: package://rg6_description -> absolute path"
  sed -i "s#package://rg6_description/#${ROOT_DIR}/src/rg6_description/#g" "$RG6_URDF_RT"
fi

# Inject detachable mount system under MAiRA model.
sed -i "/<\\/gazebo>/i\\    <plugin filename=\"gz-sim-detachable-joint-system\" name=\"gz::sim::systems::DetachableJoint\">\\n      <parent_link>maira7M_flange<\\/parent_link>\\n      <child_model>rg6_sep<\\/child_model>\\n      <child_link>rg6_base<\\/child_link>\\n      <detach_topic>\\/maira_rg6_mount\\/detach<\\/detach_topic>\\n      <attach_topic>\\/maira_rg6_mount\\/attach<\\/attach_topic>\\n      <output_topic>\\/maira_rg6_mount\\/state<\\/output_topic>\\n    <\\/plugin>" "$MAIRA_URDF_RT"

GZ_CMD=${GZ_CMD:-"gz sim -r empty.sdf"}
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

echo "[$(date -Is)] Spawning RG6 entity rg6_sep at x=0.6"
ros2 run ros_gz_sim create -name rg6_sep -x 0.6 -y 0.0 -z 0.5 -file "$RG6_URDF_RT"

sleep 2
report_rg6_visual_issues || true

echo "[$(date -Is)] Mounting RG6 to MAiRA flange via DetachableJoint attach topic"
gz topic -t /maira_rg6_mount/attach -m gz.msgs.Empty -p 'unused: true'

if [[ "$PAUSE_AFTER_ATTACH" == "1" ]]; then
  echo "[$(date -Is)] PAUSE_AFTER_ATTACH=1: Pausing 30s for screenshots"
  sleep 30
fi

CM_MAIRA_CANDIDATES=(
  /maira7m_sep/controller_manager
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

echo "[$(date -Is)] Returning MAiRA to home pose: $HOME_POSE"
ros2 topic pub --once "$ARM_TRAJ_TOPIC" trajectory_msgs/msg/JointTrajectory "{joint_names: [maira7M_joint1, maira7M_joint2, maira7M_joint3, maira7M_joint4, maira7M_joint5, maira7M_joint6, maira7M_joint7], points: [{positions: [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], time_from_start: {sec: 5, nanosec: 0}}]}" >/dev/null
sleep 6

MAIRA_J1_AFTER=$(joint_pos_from_topic "$MAIRA_JS_TOPIC" maira7M_joint1 || echo "nan")
echo "[$(date -Is)] MAiRA joint1 after home:  $MAIRA_J1_AFTER"
echo "[$(date -Is)] MAiRA joint_states snapshot AFTER motion:"
timeout 8s ros2 topic echo --once "$MAIRA_JS_TOPIC" sensor_msgs/msg/JointState || true

CM_RG6_CANDIDATES=(
  /rg6_sep/controller_manager
  /controller_manager
)

RG6_CM=$(spawn_controller_with_candidates gripper_controller "${CM_RG6_CANDIDATES[@]}" || true)
RG6_NS=""
if [[ -n "${RG6_CM:-}" ]]; then
  timeout 45s ros2 run controller_manager spawner joint_state_broadcaster --controller-manager "$RG6_CM" --controller-manager-timeout 30 >/dev/null 2>&1 || true
  RG6_NS="${RG6_CM%/controller_manager}"
  if [[ "$RG6_NS" == "$RG6_CM" ]]; then
    RG6_NS=""
  fi
fi

RG6_JS_TOPIC=$(pick_joint_states_topic_for_joint rg6_right_finger_joint || true)
if [[ -z "${RG6_JS_TOPIC:-}" ]]; then
  RG6_JS_TOPIC="/rg6_sep/joint_states"
fi
RG6_BEFORE=$(joint_pos_from_topic "$RG6_JS_TOPIC" rg6_right_finger_joint || echo "nan")
echo "[$(date -Is)] RG6 finger before: $RG6_BEFORE (topic: $RG6_JS_TOPIC)"
RG6_MID="nan"

if [[ -n "${RG6_CM:-}" ]]; then
  RG6_CMD_TOPIC="${RG6_NS}/gripper_controller/commands"
  RG6_CMD_TOPIC="${RG6_CMD_TOPIC//\/\//\/}"
  echo "[$(date -Is)] Commanding RG6 via controller topic: $RG6_CMD_TOPIC"
  ros2 topic pub --once "$RG6_CMD_TOPIC" std_msgs/msg/Float64MultiArray "{data: [0.03]}" >/dev/null || true
  sleep 3
  RG6_MID=$(joint_pos_from_topic "$RG6_JS_TOPIC" rg6_right_finger_joint || echo "nan")
  echo "[$(date -Is)] RG6 finger mid(close): $RG6_MID"
  ros2 topic pub --once "$RG6_CMD_TOPIC" std_msgs/msg/Float64MultiArray "{data: [0.0]}" >/dev/null || true
else
  echo "[$(date -Is)] RG6 controller manager not found; attempting direct Gazebo joint command topic"
  RG6_GZ_TOPIC="/model/rg6_sep/joint/rg6_right_finger_joint/0/cmd_pos"
  gz topic -t "$RG6_GZ_TOPIC" -m gz.msgs.Double -p 'data: 0.03' || true
  sleep 3
  RG6_MID=$(joint_pos_from_topic "$RG6_JS_TOPIC" rg6_right_finger_joint || echo "nan")
  echo "[$(date -Is)] RG6 finger mid(close): $RG6_MID"
  gz topic -t "$RG6_GZ_TOPIC" -m gz.msgs.Double -p 'data: 0.0' || true
fi
sleep 3

RG6_AFTER=$(joint_pos_from_topic "$RG6_JS_TOPIC" rg6_right_finger_joint || echo "nan")
echo "[$(date -Is)] RG6 finger after:  $RG6_AFTER"

MAIRA_MOVED=FAIL
RG6_MOVED=FAIL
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

if python3 - "$RG6_BEFORE" "$RG6_MID" "$RG6_AFTER" <<'PY'
import sys, math
try:
    before = float(sys.argv[1]); mid = float(sys.argv[2]); after = float(sys.argv[3])
    ok = (
      math.isfinite(before) and math.isfinite(mid) and math.isfinite(after) and
      (abs(mid - before) > 5e-4 or abs(after - mid) > 5e-4)
    )
except Exception:
    ok = False
print("PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
PY
then
  RG6_MOVED=PASS
fi

if grep -Eiq "fatal|segmentation fault|assertion.*failed" "$GZ_LOG"; then
  NO_FATAL_GZ=FAIL
fi

echo
echo "========== MOUNT TEST SUMMARY =========="
echo "MAiRA arm moved (joint1 changed): $MAIRA_MOVED"
echo "RG6 joint moved (finger changed):   $RG6_MOVED"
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
echo "2) Model 'rg6_sep' should appear mounted at/near maira7M_flange (spawned with initial +x offset before attach)."
echo "3) Replay motion by re-running trajectory command to /maira7m_sep/arm_controller/joint_trajectory if needed."

if [[ "$KEEP_OPEN_SEC" =~ ^[0-9]+$ ]] && (( KEEP_OPEN_SEC > 0 )); then
  echo "[$(date -Is)] KEEP_OPEN_SEC=$KEEP_OPEN_SEC: keeping simulation open for $KEEP_OPEN_SEC seconds"
  sleep "$KEEP_OPEN_SEC"
fi

if [[ "$DEMO_MODE" == "1" ]]; then
  disown "$GZ_PID" "$RSP_MAIRA_PID" "$RSP_RG6_PID" >/dev/null 2>&1 || true
  echo "[$(date -Is)] DEMO_MODE=1 complete: leaving Gazebo + ROS processes running."
  if [[ "$MAIRA_MOVED" == "PASS" && "$RG6_MOVED" == "PASS" && "$NO_FATAL_GZ" == "PASS" ]]; then
    exit 0
  fi
  exit 2
fi

if [[ "$MAIRA_MOVED" == "PASS" && "$RG6_MOVED" == "PASS" && "$NO_FATAL_GZ" == "PASS" ]]; then
  exit 0
fi
exit 2
