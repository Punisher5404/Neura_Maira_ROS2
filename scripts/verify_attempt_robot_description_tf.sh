#!/usr/bin/env bash
set -euo pipefail

URDF_XACRO="/home/zaryab_khan/maira_ws/src/maira7m_custom/urdf/maira_rg6_collision_fix_attempt_1.urdf.xacro"
URDF_OUT="/home/zaryab_khan/maira_ws/generated/maira_rg6_collision_fix_attempt_1.urdf"
URDF_BAK="/home/zaryab_khan/maira_ws/generated/maira_rg6_collision_fix_attempt_1.BACKUP_pre_verify.urdf"
LOG_DIR="/tmp/maira_tf_verify"
mkdir -p "$LOG_DIR" /tmp/ros_log /tmp/gzlog

set +u
source /opt/ros/jazzy/setup.bash
source /home/zaryab_khan/maira_ws/install/setup.bash
set -u
export GZ_SIM_RESOURCE_PATH=/home/zaryab_khan/maira_ws/install/share:/home/zaryab_khan/maira_ws/src:$GZ_SIM_RESOURCE_PATH
export IGN_GAZEBO_RESOURCE_PATH=$GZ_SIM_RESOURCE_PATH
export ROS_LOG_DIR=/tmp/ros_log
export GZ_LOG_PATH=/tmp/gzlog

pkill -9 -f "gz sim|robot_state_publisher|ros_gz_sim create|controller_manager/spawner|tf2_echo|ros2 daemon" || true
sleep 1

if [[ -f "$URDF_OUT" ]]; then
  cp "$URDF_OUT" "$URDF_BAK"
fi
xacro "$URDF_XACRO" > "$URDF_OUT"

echo "=== deterministic source check ==="
rg -n "rg6_mount_joint" "$URDF_OUT"

# Start Gazebo + RSP from the same URDF file (not launch, no ambiguity)
gz sim -s -r empty.sdf > "$LOG_DIR/gz.log" 2>&1 &
GZ_PID=$!
sleep 4

ros2 run robot_state_publisher robot_state_publisher "$URDF_OUT" --ros-args -p use_sim_time:=true > "$LOG_DIR/rsp.log" 2>&1 &
RSP_PID=$!
sleep 3

ros2 run ros_gz_sim create -name maira7m_rg6 -file "$URDF_OUT" > "$LOG_DIR/spawn.log" 2>&1 || true
sleep 2

# If topic is not provided by RSP in your distro setup, publish a latched String copy.
if ! ros2 topic list --no-daemon | grep -q "^/robot_description$"; then
  python3 - <<'PY'
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, QoSDurabilityPolicy, QoSReliabilityPolicy, QoSHistoryPolicy
from std_msgs.msg import String
p='/home/zaryab_khan/maira_ws/generated/maira_rg6_collision_fix_attempt_1.urdf'
with open(p,'r',encoding='utf-8') as f:
    text=f.read()
rclpy.init()
n=Node('robot_description_latch_pub')
q=QoSProfile(history=QoSHistoryPolicy.KEEP_LAST, depth=1,
             reliability=QoSReliabilityPolicy.RELIABLE,
             durability=QoSDurabilityPolicy.TRANSIENT_LOCAL)
pub=n.create_publisher(String, '/robot_description', q)
m=String(); m.data=text
for _ in range(5):
    pub.publish(m)
    rclpy.spin_once(n, timeout_sec=0.1)
n.destroy_node(); rclpy.shutdown()
PY
fi

# Required checks
echo
echo "## CMD: ros2 topic list | grep robot_description"
ros2 topic list --no-daemon | grep robot_description || true

echo
echo "## CMD: ros2 topic echo --once /robot_description | head -n 30"
ros2 topic echo --once /robot_description --no-daemon | head -n 30 || true

echo
echo "## CMD: ros2 topic echo --once /robot_description | grep -n rg6_mount_joint -A3 -B3"
ros2 topic echo --once /robot_description --no-daemon | grep -n rg6_mount_joint -A3 -B3 || true

echo
echo "## CMD: ros2 topic echo --once /tf_static | grep -n \"maira7M_flange\" -A3 -B1"
ros2 topic echo --once /tf_static --no-daemon | grep -n "maira7M_flange" -A3 -B1 || true

echo
echo "## CMD: ros2 topic echo --once /tf_static | grep -n \"rg6_base\" -A3 -B1"
ros2 topic echo --once /tf_static --no-daemon | grep -n "rg6_base" -A3 -B1 || true

echo
echo "## CMD: ros2 run tf2_ros tf2_echo maira7M_flange rg6_base"
timeout 8 ros2 run tf2_ros tf2_echo maira7M_flange rg6_base --ros-args --disable-external-lib-logs || true

# Print a short transform sample if available
TF_SAMPLE=$(timeout 6 ros2 run tf2_ros tf2_echo maira7M_flange rg6_base 2>/dev/null | sed -n '1,20p' || true)
echo
echo "## TF SAMPLE"
echo "$TF_SAMPLE"

echo
echo "Logs:"
echo "  $LOG_DIR/gz.log"
echo "  $LOG_DIR/rsp.log"
echo "  $LOG_DIR/spawn.log"

echo "Cleanup: pkill -9 -f 'gz sim|robot_state_publisher|ros_gz_sim create|tf2_echo|ros2 daemon'"
