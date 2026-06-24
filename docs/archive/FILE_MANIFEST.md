# File Manifest

## ROS Packages

- `src/maira_tool_handover`: primary package for perception, tool selection, pick/place, motion sequencing, RL, launch files, and Gazebo tool models.
- `src/maira7m_custom`: custom MAiRA 7M + RG6 robot description and launches.
- `src/onrobot_rg6_reference_description`: OnRobot RG6 reference Xacro, meshes, and configuration.
- `src/maira_moveit_config`: MoveIt SRDF, kinematics, controllers, joint limits, and OMPL planning configuration.
- `src/maira_description`: supporting MAiRA description package.
- `src/neura_robot_description`: supporting NEURA robot description package.
- `src/rg6_description`: additional RG6 description assets and large STL meshes.

## Main Source Directories

- `src/maira_tool_handover/maira_tool_handover`
- `src/maira_tool_handover/maira_tool_handover/rl`
- `src/maira_tool_handover/launch`
- `src/maira_tool_handover/config`
- `src/maira_tool_handover/models`
- `ml_tool_detection`
- `scripts`
- `tools`

## Robot Descriptions

- `src/maira7m_custom/urdf/maira7m_rg6_reference.urdf.xacro`
- `src/onrobot_rg6_reference_description/urdf/onrobot_rg6_reference.urdf.xacro`
- `generated/maira_rg6_reference_project.urdf`
- `src/maira_moveit_config/config/maira.srdf`
- `src/maira_moveit_config/config/kinematics.yaml`
- `src/maira_moveit_config/config/joint_limits.yaml`
- `src/maira_moveit_config/config/moveit_controllers.yaml`
- `src/maira_moveit_config/config/ompl_planning.yaml`

## Simulation Assets

- `worlds/`
- `models/`
- `src/maira_tool_handover/models/`
- `src/onrobot_rg6_reference_description/meshes/`
- `src/rg6_description/meshes/`

## Trained Models and Policies

- `models/tools/best.pt`
- `models/tools/best.onnx`
- `models/tools/data.yaml`
- `src/maira_tool_handover/maira_tool_handover/rl/policies/`

## Results and Reports

- `README_NEURA_MAIRA_HANDOVER.md`
- `RL_HEURISTIC_EVALUATION_SUMMARY.md`
- `src/maira_tool_handover/maira_tool_handover/rl/logs/`
- root-level RL comparison zip summaries, including `maira_rl_and_baseline_comparison_bundle_20260616_0939.zip`
- generated screenshots and URDF variants under `generated/`

## Excluded by `.gitignore`

- `build/`
- `install/`
- `log/`
- `.venv*/`
- Python bytecode and cache directories
- ROS bags and database recordings
- runtime PID/lock/log files
- `demo_results/`
- repository metadata backup directories
- Windows `Zone.Identifier` files
- locally downloaded `.deb` packages

## External Dependencies

- ROS 2 Jazzy from `/opt/ros/jazzy`
- Gazebo Harmonic / `gz sim`
- Python dependencies listed in `docs/archive/environment/`
- System packages listed in `docs/archive/environment/apt_packages.tsv`
- Git LFS for binary assets

