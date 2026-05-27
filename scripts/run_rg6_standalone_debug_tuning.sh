#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="/home/zaryab_khan/maira_ws"
WORLD_FILE="$ROOT_DIR/worlds/maira_rg6_mount_world.sdf"
RG6_SRC_URDF="$ROOT_DIR/generated/rg6_mesh.urdf"
TMP_URDF="/tmp/rg6_tune_debug.urdf"
TMP_CTRL="/tmp/rg6_tune_debug_ctrl.yaml"
GZ_LOG="/tmp/rg6_tune_debug_gz.log"
RSP_LOG="/tmp/rg6_tune_debug_rsp.log"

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

pkill -f "gz sim|robot_state_publisher.*rg6_tune_debug|ros_gz_sim create.*rg6_tune_debug|controller_manager/spawner" >/dev/null 2>&1 || true
sleep 2

python3 - <<'PY'
from pathlib import Path

root = Path("/home/zaryab_khan/maira_ws")
src = (root / "generated/rg6_mesh.urdf").read_text()

src = src.replace(
    "  <!-- ========= Links ========= -->\n",
    """  <!-- ========= Links ========= -->
  <link name="world"/>
  <joint name="world_joint" type="fixed">
    <parent link="world"/>
    <child link="rg6_base"/>
    <origin xyz="0 0 0.5" rpy="0 0 0"/>
  </joint>
""",
    1,
)

debug_block = """
  <material name="debug_red"><color rgba="1 0 0 1"/></material>
  <material name="debug_green"><color rgba="0 1 0 1"/></material>
  <material name="debug_blue"><color rgba="0 0 1 1"/></material>
  <material name="debug_yellow"><color rgba="1 1 0 1"/></material>
  <material name="debug_white"><color rgba="1 1 1 0.85"/></material>

  <link name="rg6_base_axis_x">
    <visual>
      <origin xyz="0.04 0 0" rpy="0 0 0"/>
      <geometry><box size="0.08 0.004 0.004"/></geometry>
      <material name="debug_red"/>
    </visual>
  </link>
  <joint name="rg6_base_axis_x_joint" type="fixed">
    <parent link="rg6_base"/>
    <child link="rg6_base_axis_x"/>
    <origin xyz="0 0 0.07" rpy="0 0 0"/>
  </joint>

  <link name="rg6_base_axis_y">
    <visual>
      <origin xyz="0 0.04 0" rpy="0 0 0"/>
      <geometry><box size="0.004 0.08 0.004"/></geometry>
      <material name="debug_green"/>
    </visual>
  </link>
  <joint name="rg6_base_axis_y_joint" type="fixed">
    <parent link="rg6_base"/>
    <child link="rg6_base_axis_y"/>
    <origin xyz="0 0 0.07" rpy="0 0 0"/>
  </joint>

  <link name="rg6_base_axis_z">
    <visual>
      <origin xyz="0 0 0.04" rpy="0 0 0"/>
      <geometry><box size="0.004 0.004 0.08"/></geometry>
      <material name="debug_blue"/>
    </visual>
  </link>
  <joint name="rg6_base_axis_z_joint" type="fixed">
    <parent link="rg6_base"/>
    <child link="rg6_base_axis_z"/>
    <origin xyz="0 0 0.07" rpy="0 0 0"/>
  </joint>

  <link name="rg6_right_finger_axis_x">
    <visual>
      <origin xyz="0.02 0 0" rpy="0 0 0"/>
      <geometry><box size="0.04 0.003 0.003"/></geometry>
      <material name="debug_red"/>
    </visual>
  </link>
  <joint name="rg6_right_finger_axis_x_joint" type="fixed">
    <parent link="rg6_right_finger"/>
    <child link="rg6_right_finger_axis_x"/>
    <origin xyz="0 -0.0005 0" rpy="0 0 0"/>
  </joint>

  <link name="rg6_right_finger_axis_y">
    <visual>
      <origin xyz="0 0.02 0" rpy="0 0 0"/>
      <geometry><box size="0.003 0.04 0.003"/></geometry>
      <material name="debug_green"/>
    </visual>
  </link>
  <joint name="rg6_right_finger_axis_y_joint" type="fixed">
    <parent link="rg6_right_finger"/>
    <child link="rg6_right_finger_axis_y"/>
    <origin xyz="0 -0.0005 0" rpy="0 0 0"/>
  </joint>

  <link name="rg6_right_finger_axis_z">
    <visual>
      <origin xyz="0 0 0.02" rpy="0 0 0"/>
      <geometry><box size="0.003 0.003 0.04"/></geometry>
      <material name="debug_blue"/>
    </visual>
  </link>
  <joint name="rg6_right_finger_axis_z_joint" type="fixed">
    <parent link="rg6_right_finger"/>
    <child link="rg6_right_finger_axis_z"/>
    <origin xyz="0 -0.0005 0" rpy="0 0 0"/>
  </joint>

  <link name="rg6_left_finger_axis_x">
    <visual>
      <origin xyz="0.02 0 0" rpy="0 0 0"/>
      <geometry><box size="0.04 0.003 0.003"/></geometry>
      <material name="debug_red"/>
    </visual>
  </link>
  <joint name="rg6_left_finger_axis_x_joint" type="fixed">
    <parent link="rg6_left_finger"/>
    <child link="rg6_left_finger_axis_x"/>
    <origin xyz="0 0.0005 0" rpy="0 0 0"/>
  </joint>

  <link name="rg6_left_finger_axis_y">
    <visual>
      <origin xyz="0 0.02 0" rpy="0 0 0"/>
      <geometry><box size="0.003 0.04 0.003"/></geometry>
      <material name="debug_green"/>
    </visual>
  </link>
  <joint name="rg6_left_finger_axis_y_joint" type="fixed">
    <parent link="rg6_left_finger"/>
    <child link="rg6_left_finger_axis_y"/>
    <origin xyz="0 0.0005 0" rpy="0 0 0"/>
  </joint>

  <link name="rg6_left_finger_axis_z">
    <visual>
      <origin xyz="0 0 0.02" rpy="0 0 0"/>
      <geometry><box size="0.003 0.003 0.04"/></geometry>
      <material name="debug_blue"/>
    </visual>
  </link>
  <joint name="rg6_left_finger_axis_z_joint" type="fixed">
    <parent link="rg6_left_finger"/>
    <child link="rg6_left_finger_axis_z"/>
    <origin xyz="0 0.0005 0" rpy="0 0 0"/>
  </joint>

  <link name="rg6_aperture_ruler">
    <visual>
      <origin xyz="0 0 0" rpy="0 0 0"/>
      <geometry><box size="0.004 0.160 0.004"/></geometry>
      <material name="debug_white"/>
    </visual>
  </link>
  <joint name="rg6_aperture_ruler_joint" type="fixed">
    <parent link="rg6_base"/>
    <child link="rg6_aperture_ruler"/>
    <origin xyz="0.249331 0 0.005007" rpy="0 0 0"/>
  </joint>

  <link name="rg6_aperture_center_tick">
    <visual>
      <origin xyz="0 0 0" rpy="0 0 0"/>
      <geometry><box size="0.012 0.004 0.012"/></geometry>
      <material name="debug_yellow"/>
    </visual>
  </link>
  <joint name="rg6_aperture_center_tick_joint" type="fixed">
    <parent link="rg6_base"/>
    <child link="rg6_aperture_center_tick"/>
    <origin xyz="0.249331 0 0.005007" rpy="0 0 0"/>
  </joint>

  <link name="rg6_aperture_plus_80mm_tick">
    <visual>
      <origin xyz="0 0 0" rpy="0 0 0"/>
      <geometry><box size="0.012 0.004 0.012"/></geometry>
      <material name="debug_yellow"/>
    </visual>
  </link>
  <joint name="rg6_aperture_plus_80mm_tick_joint" type="fixed">
    <parent link="rg6_base"/>
    <child link="rg6_aperture_plus_80mm_tick"/>
    <origin xyz="0.249331 0.08 0.005007" rpy="0 0 0"/>
  </joint>

  <link name="rg6_aperture_minus_80mm_tick">
    <visual>
      <origin xyz="0 0 0" rpy="0 0 0"/>
      <geometry><box size="0.012 0.004 0.012"/></geometry>
      <material name="debug_yellow"/>
    </visual>
  </link>
  <joint name="rg6_aperture_minus_80mm_tick_joint" type="fixed">
    <parent link="rg6_base"/>
    <child link="rg6_aperture_minus_80mm_tick"/>
    <origin xyz="0.249331 -0.08 0.005007" rpy="0 0 0"/>
  </joint>
"""

src = src.replace("</robot>", debug_block + """
  <ros2_control name="GazeboSimSystem" type="system">
    <hardware>
      <plugin>gz_ros2_control/GazeboSimSystem</plugin>
    </hardware>
    <joint name="rg6_right_finger_joint">
      <state_interface name="position"/>
      <state_interface name="velocity"/>
    </joint>
    <joint name="rg6_left_finger_joint">
      <command_interface name="position"/>
      <state_interface name="position"/>
      <state_interface name="velocity"/>
    </joint>
  </ros2_control>
  <gazebo>
    <plugin filename="/opt/ros/jazzy/lib/libgz_ros2_control-system.so" name="gz_ros2_control::GazeboSimROS2ControlPlugin">
      <parameters>/tmp/rg6_tune_debug_ctrl.yaml</parameters>
      <robot_param>robot_description</robot_param>
      <robot_param_node>robot_state_publisher_rg6_tune_debug</robot_param_node>
    </plugin>
  </gazebo>
</robot>""")

src = src.replace("package://rg6_description/", "/home/zaryab_khan/maira_ws/src/rg6_description/")
Path("/tmp/rg6_tune_debug.urdf").write_text(src)
Path("/tmp/rg6_tune_debug_ctrl.yaml").write_text(
    """controller_manager:
  ros__parameters:
    update_rate: 250

    joint_state_broadcaster:
      type: joint_state_broadcaster/JointStateBroadcaster

    gripper_controller:
      type: joint_trajectory_controller/JointTrajectoryController

gripper_controller:
  ros__parameters:
    joints:
      - rg6_left_finger_joint
    command_interfaces: [position]
    state_interfaces: [position, velocity]
    allow_partial_joints_goal: false
"""
)
PY

gz sim -r "$WORLD_FILE" >"$GZ_LOG" 2>&1 &
GZ_PID=$!

for _ in $(seq 1 30); do
  if gz service -l 2>/dev/null | grep -q '^/world/empty/create$'; then
    break
  fi
  sleep 1
done

ros2 run robot_state_publisher robot_state_publisher "$TMP_URDF" \
  --ros-args -r __node:=robot_state_publisher_rg6_tune_debug -p use_sim_time:=true >"$RSP_LOG" 2>&1 &
RSP_PID=$!

sleep 2
ros2 run ros_gz_sim create -name rg6_tune_debug -file "$TMP_URDF"

timeout 45s ros2 run controller_manager spawner gripper_controller --controller-manager /controller_manager --controller-manager-timeout 30 >/dev/null
timeout 45s ros2 run controller_manager spawner joint_state_broadcaster --controller-manager /controller_manager --controller-manager-timeout 30 >/dev/null

echo "Standalone RG6 debug tuning target is running."
echo "Gazebo world: $WORLD_FILE"
echo "Model name: rg6_tune_debug"
echo "Controller manager: /controller_manager"
echo "Command topic: /gripper_controller/joint_trajectory"
echo "Joint states: /joint_states"
echo "Logs: $GZ_LOG and $RSP_LOG"

sleep "${KEEP_OPEN_SEC:-120}"
