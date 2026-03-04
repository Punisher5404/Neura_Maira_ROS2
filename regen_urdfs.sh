#!/usr/bin/env bash
set -e
source /opt/ros/jazzy/setup.bash
source /home/zaryab_khan/maira_ws/install/setup.bash

mkdir -p /home/zaryab_khan/maira_ws/generated

xacro /home/zaryab_khan/maira_ws/src/neura_robot_description/maira7M/urdf/maira7M.urdf.xacro \
  -o /home/zaryab_khan/maira_ws/generated/maira7m_only_baseline.urdf

xacro /home/zaryab_khan/maira_ws/src/neura_robot_description/maira7M/urdf/maira7M.urdf.xacro \
  -o /home/zaryab_khan/maira_ws/generated/maira7m_only_stable.urdf

xacro /home/zaryab_khan/maira_ws/src/rg6_description/urdf/rg6.urdf.xacro \
  -o /home/zaryab_khan/maira_ws/generated/rg6_mesh.urdf

xacro /home/zaryab_khan/maira_ws/src/maira7m_custom/urdf/maira7m_rg6.urdf.xacro \
  -o /home/zaryab_khan/maira_ws/generated/maira7m_rg6_full.urdf
