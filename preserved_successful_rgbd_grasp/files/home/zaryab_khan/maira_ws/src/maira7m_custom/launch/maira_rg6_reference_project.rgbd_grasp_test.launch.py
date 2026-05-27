from pathlib import Path

from launch import LaunchDescription
from launch.actions import ExecuteProcess, LogInfo, RegisterEventHandler, SetEnvironmentVariable, TimerAction
from launch.event_handlers import OnProcessExit
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue

import xacro


WORKSPACE_DIR = Path("/home/zaryab_khan/maira_ws")
WORLD_FILE = WORKSPACE_DIR / "worlds" / "maira_rg6_mount_world.rgbd_grasp_test.sdf"
XACRO_FILE = WORKSPACE_DIR / "src" / "maira7m_custom" / "urdf" / "maira7m_rg6_reference.rgbd_backup_test.urdf.xacro"
GENERATED_URDF = WORKSPACE_DIR / "generated" / "maira_rg6_reference_project.rgbd_grasp_test.urdf"


def _render_robot_description() -> str:
    GENERATED_URDF.parent.mkdir(parents=True, exist_ok=True)
    doc = xacro.process_file(str(XACRO_FILE))
    xml = doc.toxml()
    GENERATED_URDF.write_text(xml, encoding="utf-8")
    return xml


def generate_launch_description():
    robot_description = _render_robot_description()
    resource_path = f"{WORKSPACE_DIR}/install/share:{WORKSPACE_DIR}/src:{WORKSPACE_DIR}/models"

    gz_sim = ExecuteProcess(
        cmd=["gz", "sim", "-r", str(WORLD_FILE)],
        output="screen",
    )

    spawn_robot = ExecuteProcess(
        cmd=["ros2", "run", "ros_gz_sim", "create", "-name", "maira7m_rg6_reference", "-file", str(GENERATED_URDF)],
        output="screen",
    )

    joint_state_spawner = ExecuteProcess(
        cmd=[
            "ros2",
            "run",
            "controller_manager",
            "spawner",
            "joint_state_broadcaster",
            "--controller-manager",
            "/controller_manager",
            "--controller-manager-timeout",
            "30",
        ],
        output="screen",
    )

    arm_spawner = ExecuteProcess(
        cmd=[
            "ros2",
            "run",
            "controller_manager",
            "spawner",
            "arm_controller",
            "--controller-manager",
            "/controller_manager",
            "--controller-manager-timeout",
            "30",
        ],
        output="screen",
    )

    gripper_spawner = ExecuteProcess(
        cmd=[
            "ros2",
            "run",
            "controller_manager",
            "spawner",
            "rg6_reference_controller",
            "--controller-manager",
            "/controller_manager",
            "--controller-manager-timeout",
            "30",
        ],
        output="screen",
    )

    camera_bridge = Node(
        package="ros_gz_bridge",
        executable="parameter_bridge",
        name="maira_camera_bridge",
        output="screen",
        arguments=[
            "/clock@rosgraph_msgs/msg/Clock[gz.msgs.Clock",
            "/maira7M_camera/image@sensor_msgs/msg/Image@gz.msgs.Image",
            "/maira7M_camera/camera_info@sensor_msgs/msg/CameraInfo@gz.msgs.CameraInfo",
            "/maira7M_camera/depth_image@sensor_msgs/msg/Image@gz.msgs.Image",
            "/maira7M_camera/points@sensor_msgs/msg/PointCloud2@gz.msgs.PointCloudPacked",
            "/overview_camera/image_raw@sensor_msgs/msg/Image@gz.msgs.Image",
            "/overview_camera/camera_info@sensor_msgs/msg/CameraInfo@gz.msgs.CameraInfo",
        ],
        remappings=[
            ("/maira7M_camera/image", "/maira7M_camera/image_raw"),
        ],
    )

    return LaunchDescription(
        [
            SetEnvironmentVariable("GZ_SIM_RESOURCE_PATH", f"{resource_path}:${{GZ_SIM_RESOURCE_PATH}}"),
            SetEnvironmentVariable("IGN_GAZEBO_RESOURCE_PATH", f"{resource_path}:${{IGN_GAZEBO_RESOURCE_PATH}}"),
            LogInfo(msg=f"Saved URDF: {GENERATED_URDF}"),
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
            ),
            camera_bridge,
            gz_sim,
            TimerAction(period=4.0, actions=[spawn_robot]),
            RegisterEventHandler(OnProcessExit(target_action=spawn_robot, on_exit=[joint_state_spawner])),
            RegisterEventHandler(OnProcessExit(target_action=joint_state_spawner, on_exit=[arm_spawner])),
            RegisterEventHandler(
                OnProcessExit(
                    target_action=arm_spawner,
                    on_exit=[
                        gripper_spawner,
                        LogInfo(msg="MAiRA arm command: /arm_controller/follow_joint_trajectory"),
                        LogInfo(msg="RGB remapped topic: /maira7M_camera/image_raw"),
                        LogInfo(msg="Depth topic: /maira7M_camera/depth_image"),
                        LogInfo(msg="Point cloud topic: /maira7M_camera/points"),
                    ],
                )
            ),
        ]
    )
