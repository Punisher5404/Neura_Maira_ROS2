#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="/home/zaryab_khan/maira_ws"
URDF_FILE="${URDF_FILE:-$ROOT_DIR/generated/rg6_mesh.urdf}"
RVIZ_CONFIG="${RVIZ_CONFIG:-$ROOT_DIR/config/rg6_standalone.rviz}"
RSP_PARAMS="/tmp/rg6_standalone_rviz_rsp.yaml"
RSP_LOG="/tmp/rg6_standalone_rviz_rsp.log"
JSP_LOG="/tmp/rg6_standalone_rviz_jsp.log"
TF_LOG="/tmp/rg6_standalone_rviz_tf.log"
RVIZ_LOG="/tmp/rg6_standalone_rviz.log"
START_RVIZ="${START_RVIZ:-1}"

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

if [[ ! -f "$URDF_FILE" ]]; then
  echo "URDF file not found: $URDF_FILE" >&2
  echo "Regenerate it first with:" >&2
  echo "  xacro $ROOT_DIR/src/rg6_description/urdf/rg6.urdf.xacro -o $ROOT_DIR/generated/rg6_mesh.urdf" >&2
  exit 1
fi

if [[ ! -f "$RVIZ_CONFIG" ]]; then
  echo "RViz config not found: $RVIZ_CONFIG" >&2
  exit 1
fi

export RG6_STANDALONE_RVIZ_URDF="$URDF_FILE"

python3 - <<'PY'
import os
from pathlib import Path
from textwrap import indent

urdf_path = Path(os.environ["RG6_STANDALONE_RVIZ_URDF"])
params_path = Path("/tmp/rg6_standalone_rviz_rsp.yaml")
urdf_text = urdf_path.read_text()

params_path.write_text(
    "robot_state_publisher_rg6_standalone_rviz:\n"
    "  ros__parameters:\n"
    "    use_sim_time: false\n"
    "    robot_description: |\n"
    f"{indent(urdf_text, '      ')}"
)
PY

pkill -f "robot_state_publisher.*robot_state_publisher_rg6_standalone_rviz" >/dev/null 2>&1 || true
pkill -f "joint_state_publisher.*joint_state_publisher_rg6_standalone_rviz" >/dev/null 2>&1 || true
pkill -f "static_transform_publisher.*rg6_world_to_base_tf" >/dev/null 2>&1 || true
sleep 1

cleanup() {
  jobs -p | xargs -r kill >/dev/null 2>&1 || true
}
trap cleanup EXIT INT TERM

ros2 run robot_state_publisher robot_state_publisher \
  --ros-args \
  -r __node:=robot_state_publisher_rg6_standalone_rviz \
  --params-file "$RSP_PARAMS" >"$RSP_LOG" 2>&1 &

ros2 run joint_state_publisher joint_state_publisher "$URDF_FILE" \
  --ros-args \
  -r __node:=joint_state_publisher_rg6_standalone_rviz >"$JSP_LOG" 2>&1 &

ros2 run tf2_ros static_transform_publisher \
  --x 0 --y 0 --z 0 \
  --roll 0 --pitch 0 --yaw 0 \
  --frame-id world \
  --child-frame-id rg6_base \
  --ros-args \
  -r __node:=rg6_world_to_base_tf >"$TF_LOG" 2>&1 &

sleep 2

echo "Standalone RG6 RViz TF pipeline is running."
echo "Root link: rg6_base"
echo "Fixed Frame: world"
echo "Robot Description topic: /robot_description"
echo "Logs: $RSP_LOG $JSP_LOG $TF_LOG $RVIZ_LOG"

if [[ "$START_RVIZ" != "0" ]]; then
  rviz2 -d "$RVIZ_CONFIG" >"$RVIZ_LOG" 2>&1
else
  echo "START_RVIZ=0, leaving RViz closed for headless verification."
  sleep "${KEEP_OPEN_SEC:-30}"
fi
