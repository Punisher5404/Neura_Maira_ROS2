import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import ExecuteProcess, SetEnvironmentVariable, TimerAction
from launch_ros.actions import Node


def spawn_entity(name, model_file, x, y, z, yaw=None):
    arguments = [
        "-name", name,
        "-file", model_file,
        "-x", str(x),
        "-y", str(y),
        "-z", str(z),
    ]
    if yaw is not None:
        arguments.extend(["-Y", str(yaw)])

    return Node(
        package="ros_gz_sim",
        executable="create",
        output="screen",
        arguments=arguments,
    )


def generate_launch_description():
    package_name = "maira_tool_handover"
    pkg_share = get_package_share_directory(package_name)
    models_dir = os.path.join(pkg_share, "models")

    gz_resource_path = SetEnvironmentVariable(
        name="GZ_SIM_RESOURCE_PATH",
        value=[pkg_share, ":", models_dir],
    )

    gazebo = ExecuteProcess(
        cmd=["gz", "sim", "-r", "empty.sdf"],
        output="screen",
    )

    table = spawn_entity(
        "workspace_table",
        os.path.join(models_dir, "table", "model.sdf"),
        0.6,
        0.0,
        0.375,
    )

    tool_specs = [
        ("plier", 0.35, -0.30, 0.77, -0.45),
        ("wrench", 0.35, 0.30, 0.77, 0.35),
        ("screw", 0.65, -0.28, 0.77, 1.57),
        ("screwdriver", 0.75, 0.26, 0.77, -0.25),
        ("hammer", 0.85, 0.00, 0.77, 0.20),
    ]
    tools = [
        spawn_entity(
            name,
            os.path.join(models_dir, name, f"{name}.sdf"),
            x,
            y,
            z,
            yaw,
        )
        for name, x, y, z, yaw in tool_specs
    ]

    # Delay create requests slightly so the empty Gazebo world exists first.
    spawn_scene = TimerAction(period=2.0, actions=[table, *tools])

    return LaunchDescription([
        gz_resource_path,
        gazebo,
        spawn_scene,
    ])
