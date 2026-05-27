#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="/home/zaryab_khan/maira_ws"
WORLD_FILE="$ROOT_DIR/worlds/maira_rg6_mount_world.sdf"
TMP_URDF="/tmp/maira7m_rg6_reference.urdf"

set +u
source /opt/ros/jazzy/setup.bash
source "$ROOT_DIR/install/setup.bash"
set -u

export GZ_SIM_RESOURCE_PATH="$ROOT_DIR/install/share:$ROOT_DIR/src:${GZ_SIM_RESOURCE_PATH:-}"
export IGN_GAZEBO_RESOURCE_PATH="$GZ_SIM_RESOURCE_PATH"

xacro "$ROOT_DIR/src/maira7m_custom/urdf/maira7m_rg6_reference.urdf.xacro" > "$TMP_URDF"

cleanup() {
  set +e
  kill "${RSP_PID:-}" "${GZ_PID:-}" >/dev/null 2>&1 || true
}
trap cleanup EXIT

ros2 run robot_state_publisher robot_state_publisher "$TMP_URDF" \
  --ros-args -p use_sim_time:=true > /tmp/maira_rg6_reference_rsp.log 2>&1 &
RSP_PID=$!

sleep 2

gz sim -r "$WORLD_FILE" > /tmp/maira_rg6_reference_gz.log 2>&1 &
GZ_PID=$!

sleep 4

ros2 run ros_gz_sim create -name maira7m_rg6_reference -file "$TMP_URDF"

sleep 4

ros2 run controller_manager spawner joint_state_broadcaster --controller-manager /controller_manager --controller-manager-timeout 30
ros2 run controller_manager spawner arm_controller --controller-manager /controller_manager --controller-manager-timeout 30
ros2 run controller_manager spawner rg6_reference_controller --controller-manager /controller_manager --controller-manager-timeout 30

echo "MAiRA arm command: /arm_controller/joint_trajectory"
echo "RG6 reference command: /rg6_reference_controller/commands"
echo "Example open:"
echo "ros2 topic pub --once /rg6_reference_controller/commands std_msgs/msg/Float64MultiArray '{data: [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]}'"
echo "Example close:"
echo "ros2 topic pub --once /rg6_reference_controller/commands std_msgs/msg/Float64MultiArray '{data: [1.3, 1.3, 1.3, 1.3, 1.3, 1.3, 1.3, 1.3]}'"

wait "$GZ_PID"
