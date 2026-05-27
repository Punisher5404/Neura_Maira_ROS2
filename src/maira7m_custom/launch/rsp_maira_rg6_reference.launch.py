from launch import LaunchDescription
from launch.substitutions import Command, FindExecutable, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    xacro_file = PathJoinSubstitution(
        [FindPackageShare("maira7m_custom"), "urdf", "maira7m_rg6_reference.urdf.xacro"]
    )
    robot_description = Command([FindExecutable(name="xacro"), " ", xacro_file])

    return LaunchDescription(
        [
            Node(
                package="robot_state_publisher",
                executable="robot_state_publisher",
                name="robot_state_publisher",
                output="screen",
                parameters=[
                    {
                        "use_sim_time": True,
                        "robot_description": ParameterValue(robot_description, value_type=str),
                    }
                ],
            )
        ]
    )
