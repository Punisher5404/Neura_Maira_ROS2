import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription, SetEnvironmentVariable, TimerAction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_ros.actions import Node


HAMMER_X = 0.64
HAMMER_Y = -0.02
HAMMER_YAW = 0.0
HAMMER_SPAWN_Z = 0.37
PLATFORM_SIZE = (0.30, 0.30, 0.35)
PLATFORM_TOP_Z = PLATFORM_SIZE[2]


def generate_launch_description():
    pkg_handover = get_package_share_directory("maira_tool_handover")
    pkg_custom = get_package_share_directory("maira7m_custom")
    models_dir = os.path.join(pkg_handover, "models")
    resource_path = os.path.join(pkg_handover, "models") + ":" + \
                    os.path.join(pkg_handover, "..") + ":" + \
                    os.path.join(pkg_custom, "..")

    robot_bringup = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(pkg_custom, "launch", "maira_rg6_reference_project.launch.py")
        )
    )

    gz_resource_path = SetEnvironmentVariable(
        name="GZ_SIM_RESOURCE_PATH",
        value=[os.path.join(pkg_handover), ":", models_dir],
    )

    hammer_platform = Node(
        package="ros_gz_sim",
        executable="create",
        output="screen",
        arguments=[
            "-name", "hammer_platform",
            "-file", os.path.join(models_dir, "hammer_platform", "hammer_platform.sdf"),
            "-x", str(HAMMER_X),
            "-y", str(HAMMER_Y),
            "-z", str(PLATFORM_TOP_Z / 2.0),
            "-Y", "0.0",
        ],
    )

    hammer = Node(
        package="ros_gz_sim",
        executable="create",
        output="screen",
        arguments=[
            "-name", "hammer",
            "-file", os.path.join(models_dir, "hammer", "hammer.sdf"),
            "-x", str(HAMMER_X),
            "-y", str(HAMMER_Y),
            "-z", str(HAMMER_SPAWN_Z),
            "-Y", str(HAMMER_YAW),
        ],
    )

    hammer_pose_bridge = Node(
        package="ros_gz_bridge",
        executable="parameter_bridge",
        arguments=[
            "/world/empty/pose/info@tf2_msgs/msg/TFMessage[gz.msgs.Pose_V",
            "/model/hammer/pose@tf2_msgs/msg/TFMessage[gz.msgs.Pose_V",
            "/model/hammer/pose_static@tf2_msgs/msg/TFMessage[gz.msgs.Pose_V",
            "/hammer/contacts@ros_gz_interfaces/msg/Contacts[gz.msgs.Contacts",
        ],
        ros_arguments=[
            "--ros-args",
            "--param", "qos_overrides./world/empty/pose/info.publisher.durability:=volatile",
            "--param", "qos_overrides./model/hammer/pose.publisher.durability:=volatile",
            "--param", "qos_overrides./model/hammer/pose_static.publisher.durability:=transient_local",
        ],
        output="screen",
    )

    clock_bridge = Node(
        package="ros_gz_bridge",
        executable="parameter_bridge",
        arguments=["/clock@rosgraph_msgs/msg/Clock[gz.msgs.Clock"],
        output="screen",
    )

    return LaunchDescription(
        [
            SetEnvironmentVariable("GZ_SIM_RESOURCE_PATH", resource_path),
            SetEnvironmentVariable("IGN_GAZEBO_RESOURCE_PATH", resource_path),
            gz_resource_path,
            robot_bringup,
            clock_bridge,
            TimerAction(period=10.0, actions=[hammer_platform, hammer, hammer_pose_bridge]),
        ]
    )
