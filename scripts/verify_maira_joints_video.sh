#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="/home/zaryab_khan/maira_ws"
TRAJ_TOPIC="${TRAJ_TOPIC:-/arm_controller/joint_trajectory}"
CONTROLLER_MANAGER="${CONTROLLER_MANAGER:-/controller_manager}"
WAIT_TIMEOUT_SEC="${WAIT_TIMEOUT_SEC:-60}"
MOVE_SEC="${MOVE_SEC:-2.7}"
PAUSE_SEC="${PAUSE_SEC:-0.7}"
ANGLE_DEG="${ANGLE_DEG:-20}"
DRY_RUN=0

for arg in "$@"; do
  case "$arg" in
    --dry-run)
      DRY_RUN=1
      ;;
    *)
      echo "Unknown argument: $arg" >&2
      echo "Usage: $0 [--dry-run]" >&2
      exit 2
      ;;
  esac
done

set +u
source /opt/ros/jazzy/setup.bash
source "$ROOT_DIR/install/setup.bash"
set -u

readonly JOINT_NAMES=(
  maira7M_joint1
  maira7M_joint2
  maira7M_joint3
  maira7M_joint4
  maira7M_joint5
  maira7M_joint6
  maira7M_joint7
)

deg_to_rad() {
  python3 - "$1" <<'PY'
import math
import sys
print(f"{float(sys.argv[1]) * math.pi / 180.0:.6f}")
PY
}

wait_for_arm_controller() {
  local deadline
  deadline=$((SECONDS + WAIT_TIMEOUT_SEC))

  echo "Waiting for arm_controller to become active on ${CONTROLLER_MANAGER}..."
  while (( SECONDS < deadline )); do
    if ros2 control list_controllers \
      --controller-manager "$CONTROLLER_MANAGER" \
      --spin-time 0.2 2>/dev/null | awk '$1 == "arm_controller" && $3 == "active" { found = 1 } END { exit(found ? 0 : 1) }'
    then
      echo "arm_controller is active."
      return 0
    fi
    sleep 1
  done

  echo "Timed out waiting for arm_controller to become active after ${WAIT_TIMEOUT_SEC}s." >&2
  return 1
}

build_trajectory_message() {
  local target_joint="$1"
  local delta_rad="$2"

  python3 - "$target_joint" "$delta_rad" "$MOVE_SEC" "$PAUSE_SEC" "${JOINT_NAMES[@]}" <<'PY'
import sys

target_joint = sys.argv[1]
delta = float(sys.argv[2])
move_sec = float(sys.argv[3])
pause_sec = float(sys.argv[4])
joints = sys.argv[5:]

positions = [0.0] * len(joints)
index = joints.index(target_joint)

schedule = [
    ( delta, move_sec),
    ( delta, move_sec + pause_sec),
    ( 0.0, 2 * move_sec + pause_sec),
    ( 0.0, 2 * move_sec + 2 * pause_sec),
    (-delta, 3 * move_sec + 2 * pause_sec),
    (-delta, 3 * move_sec + 3 * pause_sec),
    ( 0.0, 4 * move_sec + 3 * pause_sec),
]

joint_names = ", ".join(joints)
point_chunks = []
for value, time_from_start in schedule:
    point_positions = positions[:]
    point_positions[index] = value
    formatted_positions = ", ".join(f"{entry:.6f}" for entry in point_positions)
    total_nanosec = int(round(time_from_start * 1_000_000_000))
    sec = total_nanosec // 1_000_000_000
    nanosec = total_nanosec % 1_000_000_000
    point_chunks.append(
        "{positions: [" + formatted_positions + "], time_from_start: {sec: "
        + str(sec) + ", nanosec: " + str(nanosec) + "}}"
    )

print(
    "{joint_names: ["
    + joint_names
    + "], points: ["
    + ", ".join(point_chunks)
    + "]}"
)
PY
}

main() {
  local delta_rad
  local per_joint_sec
  delta_rad="$(deg_to_rad "$ANGLE_DEG")"
  per_joint_sec="$(python3 - "$MOVE_SEC" "$PAUSE_SEC" <<'PY'
import sys
move_sec = float(sys.argv[1])
pause_sec = float(sys.argv[2])
print(f"{4 * move_sec + 3 * pause_sec:.1f}")
PY
)"

  if (( ! DRY_RUN )); then
    wait_for_arm_controller
  fi

  echo "Running video verification on ${#JOINT_NAMES[@]} joints with ${ANGLE_DEG} deg swings."
  echo "Trajectory topic: ${TRAJ_TOPIC}"
  echo "Per-joint sequence time: ${per_joint_sec}s"

  local joint
  local message
  for joint in "${JOINT_NAMES[@]}"; do
    message="$(build_trajectory_message "$joint" "$delta_rad")"
    echo "Publishing sequence for ${joint}..."
    if (( DRY_RUN )); then
      echo "$message"
    else
      ros2 topic pub --once "$TRAJ_TOPIC" trajectory_msgs/msg/JointTrajectory "$message" >/dev/null
      sleep "$per_joint_sec"
    fi
  done
}

main "$@"
