#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="/home/zaryab_khan/maira_ws"
WORLD_SCRIPT="${ROOT_DIR}/scripts/run_saved_maira_rg6_reference_project_tools_backup_test.sh"
LOG_DIR="${ROOT_DIR}/generated/gazebo_localization_test"
WORLD_LOG="${LOG_DIR}/world.log"
PERCEPTION_LOG="${LOG_DIR}/perception.log"
mkdir -p "${LOG_DIR}"

cleanup() {
  if [[ -n "${PERCEPTION_PID:-}" ]]; then
    kill -INT "${PERCEPTION_PID}" >/dev/null 2>&1 || true
    wait "${PERCEPTION_PID}" >/dev/null 2>&1 || true
  fi
  if [[ -n "${WORLD_PID:-}" ]]; then
    kill -INT "${WORLD_PID}" >/dev/null 2>&1 || true
    wait "${WORLD_PID}" >/dev/null 2>&1 || true
  fi
}
trap cleanup EXIT

set +u
source /opt/ros/jazzy/setup.bash
source "${ROOT_DIR}/install/setup.bash"
set -u

world_running=0
if ros2 node list 2>/dev/null | grep -Eq '^/robot_state_publisher$|^/maira_camera_bridge$'; then
  world_running=1
fi

if [[ "${world_running}" -eq 0 ]]; then
  echo "Launching Gazebo tool world"
  "${WORLD_SCRIPT}" >"${WORLD_LOG}" 2>&1 &
  WORLD_PID=$!
  sleep 12
else
  echo "Gazebo tool world already running"
fi

echo "Launching live perception stack"
ros2 launch maira_tool_handover demo_live.launch.py >"${PERCEPTION_LOG}" 2>&1 &
PERCEPTION_PID=$!
sleep 8

echo "Publishing screwdriver request"
ros2 run maira_tool_handover publish_tool_request --ros-args -p tool:=screwdriver >/dev/null
sleep 2

JOINT_NAMES="[maira7M_joint1, maira7M_joint2, maira7M_joint3, maira7M_joint4, maira7M_joint5, maira7M_joint6, maira7M_joint7]"
declare -a TARGETS=(
  "[0.00, -0.50, 0.80, 0.00, 1.20, 0.00, 0.00]"
  "[0.12, -0.45, 0.82, 0.00, 1.18, 0.00, 0.00]"
  "[-0.10, -0.55, 0.88, 0.00, 1.12, 0.00, 0.00]"
  "[0.05, -0.42, 0.76, 0.08, 1.10, 0.00, 0.00]"
)
declare -a FUSED_POINTS=()
declare -a FUSED_DELTAS=()

extract_point() {
  python3 -c 'import re, sys
text = sys.stdin.read()
m = re.search(r"x:\s*([-0-9.eE]+).*?y:\s*([-0-9.eE]+).*?z:\s*([-0-9.eE]+)", text, re.S)
if not m:
    sys.exit(1)
print(",".join(m.groups()))'
}

point_distance() {
  python3 - "$1" "$2" <<'PY'
import math
import sys
a = [float(x) for x in sys.argv[1].split(",")]
b = [float(x) for x in sys.argv[2].split(",")]
print(f"{math.dist(a, b):.6f}")
PY
}

for index in "${!TARGETS[@]}"; do
  target="${TARGETS[$index]}"
  step=$((index + 1))
  echo "Move ${step}: ${target}"
  if ! timeout 10 ros2 topic pub --once /arm_controller/joint_trajectory trajectory_msgs/msg/JointTrajectory "{joint_names: ${JOINT_NAMES}, points: [{positions: ${target}, time_from_start: {sec: 3}}]}"; then
    echo "Motion step ${step} failed to publish"
  fi
  sleep 4

  base_text="$(timeout 10 ros2 topic echo /target_tool_point --once || true)"
  fused_text="$(timeout 10 ros2 topic echo /target_tool_point_fused --once || true)"

  if [[ -n "${base_text}" ]]; then
    echo "target_tool_point:"
    printf '%s\n' "${base_text}"
  else
    echo "target_tool_point: missing"
  fi

  if [[ -n "${fused_text}" ]]; then
    echo "target_tool_point_fused:"
    printf '%s\n' "${fused_text}"
  else
    echo "target_tool_point_fused: missing"
  fi

  if fused_point="$(printf '%s' "${fused_text}" | extract_point 2>/dev/null)"; then
    FUSED_POINTS+=("${fused_point}")
    if [[ "${#FUSED_POINTS[@]}" -ge 2 ]]; then
      prev_index=$(( ${#FUSED_POINTS[@]} - 2 ))
      current_index=$(( ${#FUSED_POINTS[@]} - 1 ))
      delta="$(point_distance "${FUSED_POINTS[$prev_index]}" "${FUSED_POINTS[$current_index]}")"
      FUSED_DELTAS+=("${delta}")
      echo "fused delta from previous move: ${delta} m"
    fi
  fi
done

status="FAIL"
if [[ "${#FUSED_POINTS[@]}" -ge 2 ]]; then
  status="PASS"
  if [[ "${#FUSED_DELTAS[@]}" -ge 2 ]]; then
    first_delta="${FUSED_DELTAS[0]}"
    last_index=$(( ${#FUSED_DELTAS[@]} - 1 ))
    last_delta="${FUSED_DELTAS[$last_index]}"
    if ! python3 - "$first_delta" "$last_delta" <<'PY'
import sys
first_delta = float(sys.argv[1])
last_delta = float(sys.argv[2])
sys.exit(0 if last_delta <= first_delta else 1)
PY
    then
      status="FAIL"
    fi
  fi
fi

echo "FUSED_POINTS=${FUSED_POINTS[*]}"
echo "FUSED_DELTAS=${FUSED_DELTAS[*]}"
echo "${status}"
