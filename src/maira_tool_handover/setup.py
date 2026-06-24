import os
from glob import glob
from setuptools import find_packages, setup


package_name = "maira_tool_handover"


def package_files(directory):
    paths = []
    for (path, directories, filenames) in os.walk(directory):
        for filename in filenames:
            paths.append((os.path.join("share", package_name, path), [os.path.join(path, filename)]))
    return paths


data_files = [
    ("share/ament_index/resource_index/packages", [f"resource/{package_name}"]),
    (f"share/{package_name}", ["package.xml"]),
    (f"share/{package_name}/launch", glob("launch/*.py")),
    (f"share/{package_name}/config", glob("config/*.yaml")),
]

data_files.extend(package_files("models"))

script_files = [path for path in glob("scripts/*") if os.path.isfile(path)]


setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=["test"]),
    scripts=script_files,
    data_files=data_files,
    entry_points={
        "console_scripts": [
            "dummy_pick_place_node = maira_tool_handover.dummy_pick_place_node:main",
            "motion_only_reach_node = maira_tool_handover.motion_only_reach_node:main",
            "moveit_pick_place_node = maira_tool_handover.moveit_pick_place_node:main",
            "multi_tool_visual_demo_node = maira_tool_handover.multi_tool_visual_demo_node:main",
            "point_cloud_estimator_node = maira_tool_handover.point_cloud_estimator_node:main",
            "run_gazebo_multi_tool_visual_demo = maira_tool_handover.rl.run_gazebo_multi_tool_visual_demo:main",
            "sim_to_real_motion_sequence_node = maira_tool_handover.sim_to_real_motion_sequence_node:main",
        ],
    },
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="Zaryab Khan",
    maintainer_email="zaryab@example.com",
    description="Perception and dry-run handover starter kit for MAiRA 7M + RG6.",
    license="Apache-2.0",
)
