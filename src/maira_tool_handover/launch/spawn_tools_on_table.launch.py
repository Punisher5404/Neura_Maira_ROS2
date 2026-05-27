import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import ExecuteProcess, SetEnvironmentVariable
from launch_ros.actions import Node

def generate_launch_description():
    package_name = "maira_tool_handover"
    pkg_share = get_package_share_directory(package_name)
    models_dir = os.path.join(pkg_share, "models")
    
    gz_resource_path = SetEnvironmentVariable(
        name="GZ_SIM_RESOURCE_PATH",
        value=[os.path.join(pkg_share), ":", models_dir]
    )

    table_spawn = Node(
        package="ros_gz_sim",
        executable="create",
        output="screen",
        arguments=[
            "-name", "workspace_table",
            "-file", os.path.join(models_dir, "table", "model.sdf"),
            "-x", "0.6",
            "-y", "0.0",
            "-z", "0.375",
        ],
    )

    tools = [
        {"name": "plier", "x": 0.5, "y": -0.2},
        {"name": "wrench", "x": 0.5, "y": 0.2},
        {"name": "screw", "x": 0.7, "y": -0.2},
        {"name": "screwdriver", "x": 0.7, "y": 0.2},
        {"name": "hammer", "x": 0.6, "y": 0.0},
    ]

    spawn_nodes = [table_spawn]
    for tool in tools:
        spawn_nodes.append(
            Node(
                package="ros_gz_sim",
                executable="create",
                output="screen",
                arguments=[
                    "-name", tool["name"],
                    "-file", os.path.join(models_dir, tool["name"], f"{tool['name']}.sdf"),
                    "-x", str(tool["x"]),
                    "-y", str(tool["y"]),
                    "-z", "0.76",
                ],
            )
        )

    # Bridge for tool poses to ROS 2 topics
    # We bridge /model/screwdriver/pose to /screwdriver_pose
    bridge = Node(
        package="ros_gz_bridge",
        executable="parameter_bridge",
        arguments=[
            "/model/screwdriver/pose@geometry_msgs/msg/PoseStamped[gz.msgs.Pose",
            "/model/plier/pose@geometry_msgs/msg/PoseStamped[gz.msgs.Pose",
            "/model/wrench/pose@geometry_msgs/msg/PoseStamped[gz.msgs.Pose",
            "/model/screw/pose@geometry_msgs/msg/PoseStamped[gz.msgs.Pose",
            "/model/hammer/pose@geometry_msgs/msg/PoseStamped[gz.msgs.Pose",
        ],
        output="screen"
    )

    return LaunchDescription([
        gz_resource_path,
        *spawn_nodes,
        bridge
    ])
