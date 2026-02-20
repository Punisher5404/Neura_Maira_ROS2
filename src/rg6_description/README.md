RG6 Gripper Description (ROS 2 – Gazebo Harmonic)

Overview

This package contains a simplified simulation model of the OnRobot RG6 gripper for use with ROS 2 (Jazzy) and Gazebo Harmonic.

The model is intentionally simplified for stable physics simulation:

* One prismatic degree of freedom (parallel jaw motion)
* Left finger mimics right finger
* Visual meshes from original CAD
* Collision geometry limited to finger pads only (for stable grasping)
* Designed to attach to MAiRA robot flange or any compatible tool flange

This is a kinematic abstraction of the real RG6 mechanism. Internal linkages and motor transmission are not simulated.

Package Structure

rg6_description/
├── CMakeLists.txt
├── package.xml
├── README.md
├── urdf/
│    └── rg6.urdf.xacro
└── meshes/
├── visual/
│    ├── RG6_Base.STL
│    ├── RG6_left_finger.STL
│    └── RG6_right_finger.STL
└── collision/   (optional or unused if pad-only collisions are enabled)

Requirements

* Ubuntu 24.04 (or compatible)
* ROS 2 Jazzy
* Gazebo Harmonic
* xacro
* colcon

Installation

1. Place the package inside a ROS 2 workspace

Example workspace:

```
~/maira_ws
```

Copy the package into:

```
~/maira_ws/src
```

2) Build the workspace

```
cd ~/maira_ws
colcon build --merge-install
source install/setup.bash
```

If your workspace uses isolated install layout, omit --merge-install.

Generate URDF

To generate a standalone URDF file from the xacro:

```
ros2 run xacro xacro \
  src/rg6_description/urdf/rg6.urdf.xacro \
  > /tmp/rg6.urdf
```

Visual Test in RViz

Terminal 1:

```
cd ~/maira_ws
source install/setup.bash
ros2 run robot_state_publisher robot_state_publisher /tmp/rg6.urdf
```

Terminal 2:

```
cd ~/maira_ws
source install/setup.bash
ros2 run joint_state_publisher_gui joint_state_publisher_gui
```

Terminal 3:

```
rviz2
```

In RViz:

* Set Fixed Frame to: rg6_base
* Add display: RobotModel
* Enable "Collision" to inspect collision geometry
* Disable "Visual" to inspect collision only (optional)

Move the slider for:

```
rg6_right_finger_joint
```

The left finger will move symmetrically using a mimic joint.

Gazebo Notes

* Only pad collision boxes are enabled.
* Full mesh collisions are disabled to ensure stable simulation.
* Visual meshes may overlap; this does not affect physics.
* Collision geometry should not overlap at spawn to avoid instability.
* Finger motion is modeled as linear abstraction of the parallel jaw mechanism.

Key Parameters (Inside rg6.urdf.xacro)

The following parameters can be tuned:

finger_home_y
Initial half-distance of each finger from the centerline.

finger_travel
Maximum travel of each finger.

pad_x, pad_y, pad_z
Local position of the collision box relative to the finger link frame.

pad_sx, pad_sy, pad_sz
Size of the collision box (finger pad).

These parameters allow adjustment of:

* Closed position
* Maximum opening (approx. 160 mm total)
* Pad collision alignment

Mounting to Another Robot

To mount the RG6 to another robot:

1. Include the xacro file in the main robot description:

   <xacro:include filename="$(find rg6_description)/urdf/rg6.urdf.xacro"/>

2. Add a fixed joint between the robot flange and rg6_base:

    <joint name="rg6_mount_joint" type="fixed">
      <parent link="tool0"/>
      <child link="rg6_base"/>
      <origin xyz="0 0 0" rpy="0 0 0"/>
    </joint>

Adjust the origin values to align the gripper properly with the flange.

Known Simplifications

* Internal linkage mechanism is not modeled.
* Motion is represented as a single prismatic joint.
* No actuator or torque model is included.
* Designed for industrial pick-and-place simulation scenarios.

Author

Developed for MAiRA robot simulation using ROS 2 Jazzy and Gazebo Harmonic.
