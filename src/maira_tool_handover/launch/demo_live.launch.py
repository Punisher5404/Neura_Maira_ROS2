from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    config_path = LaunchConfiguration("config_file")
    weights_path = LaunchConfiguration("weights_path")

    return LaunchDescription(
        [
            DeclareLaunchArgument(
                "config_file",
                default_value=PathJoinSubstitution(
                    [FindPackageShare("maira_tool_handover"), "config", "default.yaml"]
                ),
            ),
            DeclareLaunchArgument("weights_path", default_value="/home/zaryab_khan/models/tools/best.pt"),
            Node(
                package="maira_tool_handover",
                executable="yolo_detector",
                name="yolo_detector",
                output="screen",
                parameters=[config_path, {"weights_path": weights_path, "offline_folder": "", "use_sim_time": True}],
            ),
            Node(
                package="maira_tool_handover",
                executable="tool_selector",
                name="tool_selector",
                output="screen",
                parameters=[config_path, {"use_sim_time": True}],
            ),
            Node(
                package="maira_tool_handover",
                executable="tool_localizer",
                name="tool_localizer",
                output="screen",
                parameters=[config_path, {"use_sim_time": True}],
            ),
            Node(
                package="maira_tool_handover",
                executable="multi_view_fuser",
                name="multi_view_fuser",
                output="screen",
                parameters=[config_path, {"use_sim_time": True}],
            ),
            Node(
                package="maira_tool_handover",
                executable="handover_controller",
                name="handover_controller",
                output="screen",
                parameters=[config_path, {"dry_run": True, "use_sim_time": True}],
            ),
        ]
    )
