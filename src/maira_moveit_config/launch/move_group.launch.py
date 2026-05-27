import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch_ros.actions import Node
from moveit_configs_utils import MoveItConfigsBuilder

def generate_launch_description():
    urdf_path = "/home/zaryab_khan/maira_ws/generated/maira_rg6_reference_project.urdf"
    with open(urdf_path, "r") as f:
        robot_description = f.read()

    pkg = get_package_share_directory("maira_moveit_config")

    robot_description_semantic = {
        "robot_description_semantic": open(os.path.join(pkg, "config", "maira.srdf")).read()
    }
    kinematics_yaml = os.path.join(pkg, "config", "kinematics.yaml")
    ompl_yaml = os.path.join(pkg, "config", "ompl_planning.yaml")
    controllers_yaml = os.path.join(pkg, "config", "moveit_controllers.yaml")
    joint_limits_yaml = os.path.join(pkg, "config", "joint_limits.yaml")

    move_group_node = Node(
        package="moveit_ros_move_group",
        executable="move_group",
        output="screen",
        parameters=[
            {"robot_description": robot_description},
            robot_description_semantic,
            {"use_sim_time": False},
            {"planning_plugin": "ompl_interface/OMPLPlanner"},
            {"request_adapters": "default_planner_request_adapters/AddTimeOptimalParameterization"},
            {"start_state_max_bounds_error": 0.1},
        ],
    )

    return LaunchDescription([move_group_node])
