from pathlib import Path

from launch import LaunchDescription
from launch_ros.actions import Node


URDF_PATH = Path('/home/zaryab_khan/maira_ws/generated/maira_rg6_collision_fix_attempt_1.urdf')


def generate_launch_description():
    if not URDF_PATH.is_file():
        raise FileNotFoundError(f'URDF not found: {URDF_PATH}')

    robot_description_text = URDF_PATH.read_text(encoding='utf-8')

    return LaunchDescription([
        Node(
            package='robot_state_publisher',
            executable='robot_state_publisher',
            name='robot_state_publisher',
            output='screen',
            parameters=[
                {
                    'use_sim_time': True,
                    'robot_description': robot_description_text,
                }
            ],
        )
    ])
