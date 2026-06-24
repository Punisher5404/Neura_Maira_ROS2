# RUNBOOK — MAiRA7M + RG6 (ROS 2 Jazzy + Gazebo Harmonic)

## Reset
pkill -9 -f "gz sim|gz sim server|gz sim gui|ros2 launch maira7m_custom|robot_state_publisher|controller_manager/spawner|ros_gz_sim create" || true

## Generate stable URDF
mkdir -p ~/maira_ws/generated
source /opt/ros/jazzy/setup.bash
source ~/maira_ws/install/setup.bash
xacro ~/maira_ws/src/maira7m_custom/urdf/maira7m_rg6.urdf.xacro > ~/maira_ws/generated/maira7m_rg6_full.urdf

## Gazebo (Terminal 1)
export GZ_SIM_RESOURCE_PATH=$GZ_SIM_RESOURCE_PATH:$HOME/maira_ws/install/share:$HOME/maira_ws/src:/opt/ros/jazzy/share
gz sim -v 4 empty.sdf

## robot_state_publisher (Terminal 2)
ros2 launch maira7m_custom rsp_maira_rg6.launch.py

## Spawn + controllers (Terminal 3)
ros2 run ros_gz_sim create -name maira7m_rg6 -file ~/maira_ws/generated/maira7m_rg6_full.urdf
gz service -s /world/empty/control --reqtype gz.msgs.WorldControl --reptype gz.msgs.Boolean --timeout 5000 --req "pause: false"
ros2 run controller_manager spawner joint_state_broadcaster --controller-manager /controller_manager
ros2 run controller_manager spawner arm_controller --controller-manager /controller_manager
ros2 run controller_manager spawner gripper_controller --controller-manager /controller_manager
ros2 topic pub --once /gripper_controller/commands std_msgs/msg/Float64MultiArray "{data: [0.02]}"
