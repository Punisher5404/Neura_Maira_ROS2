#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="/home/zaryab_khan/maira_ws"

cleanup_old_project_processes() {
  pkill -f "gz sim" >/dev/null 2>&1 || true
  pkill -f "ros2 run controller_manager spawner" >/dev/null 2>&1 || true
  pkill -f "robot_state_publisher.*maira_rg6_reference_project.urdf" >/dev/null 2>&1 || true
  pkill -f "ros2 launch maira7m_custom maira_rg6_reference_project.launch.py" >/dev/null 2>&1 || true
}

set +u
source /opt/ros/jazzy/setup.bash
source "$ROOT_DIR/install/setup.bash"
set -u

cleanup_old_project_processes

exec ros2 launch maira7m_custom maira_rg6_reference_project.launch.py
