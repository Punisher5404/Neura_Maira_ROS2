# Neura MAiRA ROS 2 Workspace

ROS 2 Jazzy + Gazebo Harmonic workspace for MAiRA 7M and RG6 integration.

## Current Status

### Working functionality
- MAiRA arm-only is stable in Gazebo.
- `arm_controller` works with `joint_trajectory_controller` (JointTrajectory tested).
- Combined MAiRA+RG6 model spawns successfully.
- Combined MAiRA+RG6 arm motion is verified.
- Visual mesh loading is fixed by exporting `GZ_SIM_RESOURCE_PATH` / `IGN_GAZEBO_RESOURCE_PATH`.

### Known issues
- RG6 prismatic joint is not reliably moving in the collision-fix attempt model.
- Mount alignment and collision tuning are still in progress.

## Key Entry Files
- `src/maira7m_custom/urdf/maira7m_rg6.urdf.xacro`
- `src/maira7m_custom/urdf/maira_rg6_collision_fix_attempt_1.urdf.xacro`
- `config/maira_controllers.yaml`
- `src/maira7m_custom/launch/rsp_maira_rg6.launch.py`
- `src/maira7m_custom/launch/rsp_attempt_rg6.launch.py`
- `scripts/publish_robot_description_latched.py`
- `regen_urdfs.sh`

## Quickstart

### 1) Environment
```bash
export HOME=/tmp
export ROS_LOG_DIR=/tmp/ros_log
export GZ_LOG_PATH=/tmp/gzlog
mkdir -p /tmp/ros_log /tmp/gzlog

source /opt/ros/jazzy/setup.bash
cd /home/zaryab_khan/maira_ws
source /home/zaryab_khan/maira_ws/install/setup.bash

export GZ_SIM_RESOURCE_PATH=/home/zaryab_khan/maira_ws/install/share:/home/zaryab_khan/maira_ws/src:$GZ_SIM_RESOURCE_PATH
export IGN_GAZEBO_RESOURCE_PATH=$GZ_SIM_RESOURCE_PATH
```

### 2) Build
```bash
cd /home/zaryab_khan/maira_ws
source /opt/ros/jazzy/setup.bash
colcon build --merge-install --symlink-install
source /home/zaryab_khan/maira_ws/install/setup.bash
```

### 3) Regenerate URDF artifacts
```bash
cd /home/zaryab_khan/maira_ws
bash /home/zaryab_khan/maira_ws/regen_urdfs.sh
```

### 4) Scenario A: MAiRA only
Terminal 1:
```bash
gz sim -v 4 empty.sdf
```
Terminal 2:
```bash
ros2 run robot_state_publisher robot_state_publisher /home/zaryab_khan/maira_ws/generated/maira7m_only_stable.urdf --ros-args -p use_sim_time:=true
```
Terminal 3:
```bash
ros2 run ros_gz_sim create -name maira7m_only -file /home/zaryab_khan/maira_ws/generated/maira7m_only_stable.urdf
```

### 5) Scenario B: RG6 only
Terminal 1:
```bash
gz sim -v 4 empty.sdf
```
Terminal 2:
```bash
ros2 run robot_state_publisher robot_state_publisher /home/zaryab_khan/maira_ws/generated/rg6_standalone.urdf --ros-args -p use_sim_time:=true
```
Terminal 3:
```bash
ros2 run ros_gz_sim create -name rg6_only -file /home/zaryab_khan/maira_ws/generated/rg6_standalone.urdf
```

### 6) Scenario C: Combined MAiRA + RG6 (baseline)
Terminal 1:
```bash
gz sim -v 4 empty.sdf
```
Terminal 2:
```bash
ros2 launch maira7m_custom rsp_maira_rg6.launch.py
```
Terminal 3:
```bash
ros2 run ros_gz_sim create -name maira7m_rg6 -file /home/zaryab_khan/maira_ws/generated/maira7m_rg6_full.urdf
gz service -s /world/empty/control --reqtype gz.msgs.WorldControl --reptype gz.msgs.Boolean --timeout 5000 --req "pause: false"
ros2 run controller_manager spawner joint_state_broadcaster --controller-manager /controller_manager
ros2 run controller_manager spawner arm_controller --controller-manager /controller_manager
ros2 run controller_manager spawner gripper_controller --controller-manager /controller_manager
```

### 7) Scenario D: Combined (attempt, deterministic robot_description)
Terminal 1:
```bash
gz sim -v 4 empty.sdf
```
Terminal 2:
```bash
ros2 launch maira7m_custom rsp_attempt_rg6.launch.py
```
Terminal 3:
```bash
python3 /home/zaryab_khan/maira_ws/scripts/publish_robot_description_latched.py
```
Terminal 4:
```bash
ros2 run ros_gz_sim create -name maira7m_rg6_attempt -file /home/zaryab_khan/maira_ws/generated/maira_rg6_collision_fix_attempt_1.urdf
gz service -s /world/empty/control --reqtype gz.msgs.WorldControl --reptype gz.msgs.Boolean --timeout 5000 --req "pause: false"
ros2 run controller_manager spawner joint_state_broadcaster --controller-manager /controller_manager
ros2 run controller_manager spawner arm_controller --controller-manager /controller_manager
ros2 run controller_manager spawner gripper_controller --controller-manager /controller_manager
```

## Motion Demo
Send one trajectory point and verify `/joint_states` changed:
```bash
ros2 topic pub --once /arm_controller/joint_trajectory trajectory_msgs/msg/JointTrajectory "{joint_names: [maira7M_joint1, maira7M_joint2, maira7M_joint3, maira7M_joint4, maira7M_joint5, maira7M_joint6, maira7M_joint7], points: [{positions: [0.0, 0.4, 0.0, 0.0, 0.0, 0.0, 0.0], time_from_start: {sec: 3, nanosec: 0}}]}"
ros2 topic echo --once /joint_states
```

## Troubleshooting

### Invisible robot/meshes in Gazebo
- Confirm:
```bash
echo $GZ_SIM_RESOURCE_PATH
echo $IGN_GAZEBO_RESOURCE_PATH
```
- Must include:
  - `/home/zaryab_khan/maira_ws/install/share`
  - `/home/zaryab_khan/maira_ws/src`

### `robot_description` race / controller manager waiting forever
- Run deterministic RSP launch:
```bash
ros2 launch maira7m_custom rsp_attempt_rg6.launch.py
```
- Publish latched `/robot_description` once:
```bash
python3 /home/zaryab_khan/maira_ws/scripts/publish_robot_description_latched.py
```

## Roadmap
- Fix RG6 prismatic joint reliability in combined collision-fix attempt.
- Integrate MoveIt 2 planning pipeline.
- Add perception/tool detection integration for grasp workflows.
