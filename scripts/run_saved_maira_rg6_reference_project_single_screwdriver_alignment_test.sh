#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="/home/zaryab_khan/maira_ws"

cleanup_old_project_processes() {
  pkill -f "gz sim" >/dev/null 2>&1 || true
  pkill -f "ros2 run controller_manager spawner" >/dev/null 2>&1 || true
  pkill -f "robot_state_publisher.*maira_rg6_reference_project.single_screwdriver_alignment_test.urdf" >/dev/null 2>&1 || true
  pkill -f "maira_rg6_reference_project.single_screwdriver_alignment_test.launch.py" >/dev/null 2>&1 || true
  pkill -f "ros_gz_bridge.*maira7M_camera" >/dev/null 2>&1 || true
  pkill -f "ros_gz_bridge.*overview_camera" >/dev/null 2>&1 || true
  pkill -f "ros_gz_image image_bridge.*maira7M_camera" >/dev/null 2>&1 || true
}

set +u
source /opt/ros/jazzy/setup.bash
source "$ROOT_DIR/install/setup.bash"
set -u

export GZ_SIM_RESOURCE_PATH="$ROOT_DIR/models:${GZ_SIM_RESOURCE_PATH:-}"
export IGN_GAZEBO_RESOURCE_PATH="$ROOT_DIR/models:${IGN_GAZEBO_RESOURCE_PATH:-}"

cleanup_old_project_processes

exec ros2 launch /home/zaryab_khan/maira_ws/src/maira7m_custom/launch/maira_rg6_reference_project.single_screwdriver_alignment_test.launch.py
