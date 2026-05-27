import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import SetEnvironmentVariable
from launch_ros.actions import Node

HAMMER_X = 0.64
HAMMER_Y = -0.02
PLATFORM_SIZE = (0.30, 0.30, 0.35)
PLATFORM_TOP_Z = PLATFORM_SIZE[2]
HAMMER_SPAWN_Z = 0.37
PLACE_PLATFORM_X = 0.30
PLACE_PLATFORM_Y = 0.78
PLACE_PLATFORM_SIZE = (0.30, 0.30, 0.20)
PLACE_PLATFORM_TOP_Z = PLACE_PLATFORM_SIZE[2]

def generate_launch_description():
    package_name = "maira_tool_handover"
    pkg_share = get_package_share_directory(package_name)
    models_dir = os.path.join(pkg_share, "models")

    gz_resource_path = SetEnvironmentVariable(
        name="GZ_SIM_RESOURCE_PATH",
        value=[os.path.join(pkg_share), ":", models_dir]
    )

    tools = [
        {
            "name": "hammer_platform",
            "x": HAMMER_X,
            "y": HAMMER_Y,
            "z": PLATFORM_TOP_Z / 2.0,
            "yaw": 0.0,
        },
        # Keep hammer X/Y fixed and only raise Z for the elevated debug scene.
        {"name": "hammer", "x": HAMMER_X, "y": HAMMER_Y, "z": HAMMER_SPAWN_Z, "yaw": 0.0},
        {
            "name": "place_platform",
            "x": PLACE_PLATFORM_X,
            "y": PLACE_PLATFORM_Y,
            "z": PLACE_PLATFORM_TOP_Z / 2.0,
            "yaw": 0.0,
        },
    ]

    spawn_nodes = []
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
                    "-z", str(tool["z"]),
                    "-Y", str(tool["yaw"]),
                ],
            )
        )

    # Bridge Gazebo model poses to ROS 2 topics
    bridge_args = []
    for tool in tools:
        if tool["name"] != "hammer":
            continue
        bridge_args.append(
            "/world/empty/pose/info@tf2_msgs/msg/TFMessage[gz.msgs.Pose_V"
        )
        bridge_args.append(
            f"/model/{tool['name']}/pose@tf2_msgs/msg/TFMessage[gz.msgs.Pose_V"
        )
        bridge_args.append(
            f"/model/{tool['name']}/pose_static@tf2_msgs/msg/TFMessage[gz.msgs.Pose_V"
        )
        bridge_args.append(
            f"/{tool['name']}/contacts@ros_gz_interfaces/msg/Contacts[gz.msgs.Contacts"
        )

    bridge = Node(
        package="ros_gz_bridge",
        executable="parameter_bridge",
        arguments=bridge_args,
        ros_arguments=[
            "--ros-args",
            "--param", "qos_overrides./world/empty/pose/info.publisher.durability:=volatile",
            "--param", "qos_overrides./model/hammer/pose.publisher.durability:=volatile",
            "--param", "qos_overrides./model/hammer/pose_static.publisher.durability:=transient_local",
        ],
        output="screen"
    )

    return LaunchDescription([
        gz_resource_path,
        *spawn_nodes,
        bridge,
    ])
