# NEURA MAiRA RG6 Archive

This repository archives the ROS 2 Jazzy workspace for the NEURA MAiRA 7M robot with an OnRobot RG6 gripper, Gazebo simulation assets, MoveIt configuration, RGB-D perception, tool handover demos, and reinforcement-learning experiments.

The archive was prepared from:

- Workspace: `/home/zaryab_khan/maira_ws`
- ROS distribution: ROS 2 Jazzy
- Simulator: Gazebo Harmonic / `gz sim`
- Robot: NEURA MAiRA 7M
- Gripper: OnRobot RG6
- Primary package: `src/maira_tool_handover`

## Repository Contents

- `src/maira_tool_handover`: perception, tool selection, pick/place, sim-to-real motion, RL training/evaluation, launch files, Gazebo tool models, and package metadata.
- `src/maira7m_custom`: MAiRA 7M plus RG6 Xacro/URDF and launch files.
- `src/onrobot_rg6_reference_description`: RG6 reference description, meshes, config, and Xacro.
- `src/maira_moveit_config`: MoveIt SRDF, kinematics, joint limits, controllers, and planning config.
- `src/maira_description`, `src/neura_robot_description`, `src/rg6_description`: supporting robot-description packages and imported reference assets.
- `generated/maira_rg6_reference_project.urdf`: generated combined MAiRA+RG6 robot description.
- `models/`: Gazebo tool models and selected trained tool-detection weights under `models/tools`.
- `ml_tool_detection/`: YOLO training, export, and inference scripts.
- `worlds/`, `config/`, `scripts/`, `tools/`: simulation worlds, controller configs, helper scripts, and URDF/SDF generation tools.
- `docs/archive/`: archive manifests, environment snapshots, restoration steps, and external-backup notes.

## Main Pipelines

The perception pipeline uses RGB-D camera data and YOLO-based tool detection, with important code in:

- `src/maira_tool_handover/maira_tool_handover/yolo_detector_node.py`
- `src/maira_tool_handover/maira_tool_handover/tool_selector_node.py`
- `src/maira_tool_handover/config/rgbd_any_tool_grasp_demo.yaml`
- `src/maira_tool_handover/launch/rgbd_any_tool_grasp_demo.launch.py`

The manipulation pipeline combines MoveIt pick/place behavior, RG6 control, and sim-to-real motion sequencing:

- `src/maira_tool_handover/maira_tool_handover/moveit_pick_place_node.py`
- `src/maira_tool_handover/maira_tool_handover/sim_to_real_motion_sequence_node.py`
- `src/maira_tool_handover/launch/master_pick_place_demo.launch.py`
- `src/maira_tool_handover/launch/multi_tool_visual_pick_place_demo.launch.py`

The reinforcement-learning work is under:

- `src/maira_tool_handover/maira_tool_handover/rl/`
- `src/maira_tool_handover/maira_tool_handover/rl/policies/`
- `src/maira_tool_handover/maira_tool_handover/rl/logs/`

## Build

```bash
source /opt/ros/jazzy/setup.bash
rosdep install --from-paths src --ignore-src -r -y
colcon build --merge-install --symlink-install
source install/setup.bash
```

Python dependencies are captured in `docs/archive/environment/`. Package-specific requirements include:

- `ml_tool_detection/requirements.txt`
- `src/maira_tool_handover/rl_requirements.txt`

## Example Launch Commands

```bash
source /opt/ros/jazzy/setup.bash
source install/setup.bash

ros2 launch maira_tool_handover rgbd_any_tool_grasp_demo.launch.py
ros2 launch maira_tool_handover master_pick_place_demo.launch.py
ros2 launch maira_tool_handover multi_tool_visual_pick_place_demo.launch.py
ros2 launch maira_tool_handover gazebo_multi_tool_visual_demo.launch.py
ros2 launch maira_tool_handover rl_gazebo_epoch_demo.launch.py
```

## Trained Models

Known tool-detection model files were copied from `/home/zaryab_khan/models/tools` into:

- `models/tools/best.pt`
- `models/tools/best.onnx`
- `models/tools/data.yaml`

RL policy checkpoints are under `src/maira_tool_handover/maira_tool_handover/rl/policies/`.

## Known Limitations

- Git LFS is required for binary assets. During archive preparation, system `git-lfs` was unavailable, so a user-local binary was unpacked under `/home/zaryab_khan/.local/git-lfs/usr/bin/git-lfs`.
- Some raw runtime outputs, virtualenvs, build products, ROS logs, and private home-directory files are excluded or documented as external backup items.
- This repository is not a full WSL system image. A separate WSL export is still required before deleting the distribution.

