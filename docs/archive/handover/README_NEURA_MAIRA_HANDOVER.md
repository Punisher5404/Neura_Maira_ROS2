# Neura MAiRA Framework Handover

## Overview

This workspace contains a ROS 2 Jazzy + Gazebo Harmonic framework for vision-guided robotic manipulation using the MAiRA 7M robot, RG6 gripper, MoveIt 2, RGB-D perception, tool selection, grasp planning, reinforcement learning, and deterministic heuristic/greedy baselines.

Main pipeline:

```text
RGB-D camera
→ detector
→ 2D bounding box
→ depth projection
→ 3D point in camera frame
→ TF2 transform to robot base
→ tool selection
→ grasp pose
→ MoveIt planning
→ trajectory execution
→ RG6 command
```

The next intended task is integration of Grounding DINO as a modular visual detector.

## Recommended system

```text
Ubuntu 24.04
ROS 2 Jazzy
Gazebo Harmonic
MoveIt 2
Python 3
```

Original workspace:

```text
/home/zaryab_khan/maira_ws
```

## Extract and enter

```bash
unzip neura_maira_framework_handover_<date>.zip
cd maira_ws
```

## Install dependencies

```bash
source /opt/ros/jazzy/setup.bash
cd /path/to/maira_ws
rosdep update
rosdep install --from-paths src --ignore-src -r -y
```

Recommended ROS packages include:

```text
ros-jazzy-desktop
ros-jazzy-moveit
ros-jazzy-ros-gz
ros-jazzy-ros2-control
ros-jazzy-ros2-controllers
python3-colcon-common-extensions
python3-rosdep
python3-vcstool
```

## Create a fresh Python environment

Do not reuse the transferred `.venv`.

```bash
cd /path/to/maira_ws
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel
find . -iname '*requirements*.txt' -print
```

Install the relevant requirement files found in the workspace. Install Grounding DINO and PyTorch according to the receiving machine's CUDA/GPU setup.

## Build

```bash
cd /path/to/maira_ws
source /opt/ros/jazzy/setup.bash

colcon build   --merge-install   --symlink-install

source install/setup.bash
```

Targeted build:

```bash
colcon build   --merge-install   --symlink-install   --packages-select maira_tool_handover
```

## Important files

```text
src/maira_tool_handover/
src/maira_tool_handover/maira_tool_handover/yolo_detector_node.py
src/maira_tool_handover/maira_tool_handover/tool_selector_node.py
src/maira_tool_handover/config/rgbd_any_tool_grasp_demo.yaml
src/maira_tool_handover/launch/rgbd_any_tool_grasp_demo.launch.py
src/maira_tool_handover/maira_tool_handover/rl/gazebo_rl_env.py
src/maira_tool_handover/maira_tool_handover/rl/gazebo_motion_bridge.py
src/maira_tool_handover/maira_tool_handover/rl/gazebo_tool_scene_manager.py
src/maira_tool_handover/maira_tool_handover/rl/run_gazebo_online_rl_training.py
src/maira_tool_handover/maira_tool_handover/rl/run_gazebo_controller_comparison.py
src/maira_tool_handover/maira_tool_handover/rl/controller_baselines.py
```

## Launch the existing pipeline

```bash
cd /path/to/maira_ws
source /opt/ros/jazzy/setup.bash
source install/setup.bash

ros2 launch maira_tool_handover rgbd_any_tool_grasp_demo.launch.py
```

Show launch arguments:

```bash
ros2 launch maira_tool_handover rgbd_any_tool_grasp_demo.launch.py --show-args
```

## Inspect camera topics and frames

```bash
ros2 topic list | grep -Ei 'camera|image|depth|points'
ros2 topic list | grep camera_info
ros2 run tf2_tools view_frames
```

Do not move the existing RGB-D camera unless intentionally redesigning the robot model.

## Grounding DINO integration

Create a separate node, for example:

```text
src/maira_tool_handover/maira_tool_handover/grounding_dino_detector_node.py
```

The node should:

1. Subscribe to RGB images.
2. Run Grounding DINO with configurable prompts.
3. Filter boxes by text and box thresholds.
4. Publish labels and bounding boxes.
5. Select a valid tool detection.
6. use aligned depth inside the box.
7. calculate median valid depth.
8. project the detection to a 3D camera-frame point.
9. publish through the existing downstream ROS interface.
10. preserve the existing TF2 camera-to-base path.

Suggested prompts:

```text
hammer
screwdriver
wrench
pliers
screw
tool
```

The grasp pipeline should accept any valid detected tool even when exact class classification is imperfect.

## Preserve existing detector interfaces

Inspect the current YOLO node:

```bash
grep -R   "create_publisher\|create_subscription\|declare_parameter"   src/maira_tool_handover/maira_tool_handover/yolo_detector_node.py
```

Inspect the selector:

```bash
grep -R   "create_publisher\|create_subscription\|declare_parameter"   src/maira_tool_handover/maira_tool_handover/tool_selector_node.py
```

The Grounding DINO node should ideally publish the same message types and topics.

## RGB-D projection

For pixel `(u,v)`, depth `Z`, and camera intrinsics:

```text
X = (u - cx) × Z / fx
Y = (v - cy) × Z / fy
Z = depth
```

Use a central crop of the box, reject invalid values, and use median valid depth instead of a single center pixel.

## TF2

Transform:

```text
camera optical frame → robot base frame
```

Inspect with:

```bash
ros2 run tf2_ros tf2_echo <base_frame> <camera_frame>
```

Do not hard-code transforms already available in TF.

## RL policies

Ordering checkpoint family:

```text
gazebo_ordering_v2
```

Grasp checkpoint family:

```text
gazebo_grasp_sac
```

Do not reset or overwrite the policies while integrating perception. Do not modify grasp reward logic, grasp action mapping, or RG6 close-fraction mapping unless a confirmed bug is found.

## Tests

```bash
cd /path/to/maira_ws
source /opt/ros/jazzy/setup.bash
source install/setup.bash

PYTHONPATH=src/maira_tool_handover .venv/bin/python -m py_compile   src/maira_tool_handover/maira_tool_handover/rl/*.py

PYTHONPATH=src/maira_tool_handover .venv/bin/python -m unittest   src.maira_tool_handover.maira_tool_handover.rl.test_gazebo_online_rl
```

## Find hard-coded paths

```bash
grep -RIn   --exclude-dir=.git   --exclude-dir=build   --exclude-dir=install   --exclude-dir=log   '/home/zaryab_khan'   .
```

Search model/checkpoint references:

```bash
grep -RIn   --exclude-dir=.git   --exclude-dir=build   --exclude-dir=install   --exclude-dir=log   'best.pt\|models/tools\|checkpoint'   src
```

## Useful debugging

```bash
ros2 node list
ros2 topic list
ros2 topic info <topic>
ros2 topic echo <topic> --once
ros2 param list <node>
ros2 control list_controllers
pgrep -af 'gz sim|ros2 launch|move_group'
```

## Recommended Grounding DINO workflow

1. Build the workspace unchanged.
2. Launch the current simulation.
3. identify RGB, depth, camera-info, and TF frame names.
4. record current YOLO ROS interfaces.
5. create the Grounding DINO node.
6. publish annotated images first.
7. match the YOLO output interface.
8. add depth projection.
9. validate the camera-frame point.
10. validate the base-frame point against Gazebo ground truth.
11. connect to grasp execution only after position validation.

Initial acceptance test:

```text
Tool spawns in Gazebo.
Grounding DINO detects it.
Bounding box is visible.
Median depth is valid.
3D camera-frame point is correct.
Base-frame point is close to Gazebo ground truth.
No robot motion is executed during this validation.
```

## Important constraints

Do not initially:

- move the RGB-D camera,
- fabricate depth,
- hard-code Gazebo world coordinates,
- overwrite the YOLO implementation,
- train RL during perception debugging,
- modify trained checkpoints,
- modify grasp reward/action mappings,
- or run multiple Gazebo instances.

## Current evaluation limitation

The current `execution_success` metric primarily represents successful planning and motion-sequence execution. It does not yet fully verify physical pickup, retention, lift, or retrieval.
