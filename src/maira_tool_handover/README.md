# MAiRA Tool Handover

ROS 2 Jazzy starter kit for:

- YOLO-based tool detection
- request-driven target selection
- dry-run pick and handover sequencing

The detector supports either:

- live images from `/maira7M_camera/image_raw`
- offline images from a folder for validation without Gazebo

## Python Runtime Setup

Create the workspace-local virtual environment once:

```bash
cd /home/zaryab_khan/maira_ws
src/maira_tool_handover/scripts/setup_workspace_venv.sh
```

This creates `/home/zaryab_khan/maira_ws/.venv` and installs:

- `torch` and `torchvision` from the CPU wheel index
- `numpy<2` to stay compatible with ROS Jazzy `cv_bridge`
- `ultralytics`
- `opencv-python<4.11`
- `PyYAML`
- `onnx`

Verify the detector runtime:

```bash
YOLO_CONFIG_DIR=/tmp/Ultralytics /home/zaryab_khan/maira_ws/.venv/bin/python -c "from ultralytics import YOLO; m=YOLO('/home/zaryab_khan/models/tools/best.pt'); print('OK', getattr(m.model,'names',None) or getattr(m,'names',None))"
```

No manual venv activation is required for `ros2 run` or `ros2 launch` after this. The installed package executables resolve the workspace `.venv` automatically.

## Build

```bash
cd /home/zaryab_khan/maira_ws
source /opt/ros/jazzy/setup.bash
colcon build --merge-install --packages-select maira_tool_handover
source install/setup.bash
```

Copy the trained weights once into the stable WSL path used by the default config:

```bash
mkdir -p /home/zaryab_khan/models/tools
cp /mnt/c/Users/Lenovo/Downloads/best.pt /home/zaryab_khan/models/tools/best.pt
ls -lh /home/zaryab_khan/models/tools/best.pt
```

If `cv_bridge` is missing, install it in the system ROS environment:

```bash
sudo apt install ros-jazzy-cv-bridge
```

## Offline Demo

```bash
cd /home/zaryab_khan/maira_ws
source /opt/ros/jazzy/setup.bash
source install/setup.bash
ros2 launch maira_tool_handover demo_offline.launch.py offline_folder:=/home/zaryab_khan/maira_ws/generated/grasp_backup_test
```

If you do not have a prepared image folder yet, pass any folder containing `.jpg`, `.png`, `.jpeg`, `.bmp`, `.tif`, `.tiff`, or `.webp` images.

Trigger a request:

```bash
ros2 run maira_tool_handover publish_tool_request --ros-args -p tool:=screwdriver
```

Inspect outputs:

```bash
ros2 topic echo /target_tool_label
ros2 topic echo /tool_detections
ros2 topic echo /tool_points
ros2 topic echo /target_tool_point
```

Bypass YOLO entirely and validate selector/controller wiring:

```bash
ros2 run maira_tool_handover publish_fake_detection --ros-args -p tool:=hammer
ros2 run maira_tool_handover publish_tool_request --ros-args -p tool:=hammer
```

## Live Demo Later

```bash
ros2 launch maira_tool_handover demo_live.launch.py
```

`/tool_points` publishes one pose per detection. When TF from the camera frame into `output_frame` is available, the localizer intersects the detection ray with the configured table plane. Without TF, it falls back to a fixed-depth point in the camera frame so offline validation still works.
