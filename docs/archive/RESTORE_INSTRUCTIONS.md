# Restore Instructions

Replace `<repository-url>` with the final GitHub URL.

```bash
git clone <repository-url>
cd <repository>
git lfs pull

source /opt/ros/jazzy/setup.bash

rosdep install \
  --from-paths src \
  --ignore-src \
  -r \
  -y

colcon build \
  --merge-install \
  --symlink-install

source install/setup.bash
```

## Python Dependencies

Install package-specific dependencies as needed:

```bash
python3 -m pip install -r ml_tool_detection/requirements.txt
python3 -m pip install -r src/maira_tool_handover/rl_requirements.txt
```

Environment snapshots are available in `docs/archive/environment/`:

- `apt_packages.tsv`
- `python_system_requirements.txt`
- `python_venv_requirements.txt`
- `python_pre_ros_venv_requirements.txt`
- `ros2_packages.txt`
- `ros2_doctor_report.txt`
- `system_summary.txt`

## Model Paths

The YOLO tool detector archive copy is stored at:

```text
models/tools/best.pt
models/tools/best.onnx
models/tools/data.yaml
```

RL policy checkpoints are stored at:

```text
src/maira_tool_handover/maira_tool_handover/rl/policies
```

## Common Launches

```bash
ros2 launch maira_tool_handover rgbd_any_tool_grasp_demo.launch.py
ros2 launch maira_tool_handover master_pick_place_demo.launch.py
ros2 launch maira_tool_handover multi_tool_visual_pick_place_demo.launch.py
ros2 launch maira_tool_handover gazebo_multi_tool_visual_demo.launch.py
ros2 launch maira_tool_handover rl_gazebo_epoch_demo.launch.py
```

## Git LFS

Binary assets are configured in `.gitattributes`. If `git-lfs` is not installed:

```bash
sudo apt update
sudo apt install -y git-lfs
git lfs install
git lfs pull
```

During archive preparation, a user-local fallback binary was used:

```bash
PATH=/home/zaryab_khan/.local/git-lfs/usr/bin:$PATH git lfs version
```

