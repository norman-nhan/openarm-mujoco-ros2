#!/usr/bin/env python3
"""Bring up the physical OpenArm, MoveIt, Femto Bolt and grasp pipeline."""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription, LaunchContext
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, OpaqueFunction, TimerAction
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterFile, ParameterValue
from moveit_configs_utils import MoveItConfigsBuilder


def moveit_and_pipeline_nodes(context: LaunchContext):
    description_share = get_package_share_directory("openarm_description")
    moveit_share = get_package_share_directory("openarm_bimanual_moveit_config")
    control_share = get_package_share_directory("openarm_mujoco_control")
    xacro_path = os.path.join(
        description_share,
        "assets/robot/openarm_v1.0/urdf/openarm_v10.urdf.xacro",
    )

    moveit_config = (
        MoveItConfigsBuilder("openarm", package_name="openarm_bimanual_moveit_config")
        .robot_description(
            file_path=xacro_path,
            mappings={
                "arm_type": "v10",
                "bimanual": "true",
                "ros2_control": "true",
                "use_fake_hardware": "false",
                "left_can_interface": context.perform_substitution(LaunchConfiguration("left_can_interface")),
                "right_can_interface": context.perform_substitution(LaunchConfiguration("right_can_interface")),
                "can_fd": "true",
            },
        )
        .robot_description_semantic(
            file_path="config/openarm_v1.0/openarm_bimanual.srdf"
        )
        .robot_description_kinematics(
            file_path="config/openarm_v1.0/kinematics.yaml"
        )
        .joint_limits(file_path="config/openarm_v1.0/joint_limits.yaml")
        .trajectory_execution(
            file_path="config/openarm_v1.0/moveit_controllers.yaml"
        )
        .planning_pipelines(pipelines=["ompl"], default_planning_pipeline="ompl")
        .to_moveit_configs()
    )
    moveit_params = moveit_config.to_dict()
    # Let tools which are not given the full parameter dictionary obtain both
    # descriptions from MoveGroup's transient-local topics.
    moveit_params["publish_robot_description"] = True
    moveit_params["publish_robot_description_semantic"] = True
    moveit_params["trajectory_execution.allowed_start_tolerance"] = 0.02

    # Assumption camera looks down 90 deg, I will fix this later
    camera_tf = Node(
        package="tf2_ros",
        executable="static_transform_publisher",
        name="world_to_camera_tf",
        output="screen",
        arguments=[
            "--x", "0.15",
            "--y", "0.0",
            "--z", "0.82",
            "--qx", "0.0",
            "--qy", "0.7071068",
            "--qz", "0.0",
            "--qw", "0.7071068",
            "--frame-id", "world",
            "--child-frame-id", context.perform_substitution(LaunchConfiguration("camera_base_frame")),
        ],
    )

    move_group = Node(
        package="moveit_ros_move_group",
        executable="move_group",
        name="move_group",
        output="screen",
        parameters=[moveit_params],
    )

    rviz = Node(
        package="rviz2",
        executable="rviz2",
        name="rviz2",
        output="screen",
        arguments=["-d", os.path.join(control_share, "config", "real_scene.rviz")],
        parameters=[moveit_params],
        condition=IfCondition(LaunchConfiguration("launch_moveit_rviz")),
    )

    pipeline = [
        Node(package="openarm_mujoco_control", executable="register_collision_obj.py", output="screen"),
        Node(package="openarm_mujoco_control", executable="obj_detect_node.py", output="screen"),
        Node(package="openarm_mujoco_control", executable="detect_affordance_node.py", output="screen"),
        # Node(package="openarm_mujoco_control", executable="predict_grasp_node.py", output="screen"),
        Node(package="openarm_mujoco_control", executable="predict_graspnet_node.py", output="screen"),
        Node(
            package="openarm_mujoco_control", 
            executable="exec_grasp.py", 
            parameters=[ParameterFile(os.path.join(control_share, "config", "planning_constraints.yaml"))],
            output="screen"
        ),
    ]

    gravity_compensation = [
        Node(
            package="controller_manager",
            executable="spawner",
            name="left_gravity_compensation_spawner",
            arguments=[
                "left_gravity_compensation_controller",
                "--controller-manager",
                "/controller_manager",
            ],
            output="screen",
            condition=IfCondition(LaunchConfiguration("enable_gravity_compensation")),
        ),
        Node(
            package="controller_manager",
            executable="spawner",
            name="right_gravity_compensation_spawner",
            arguments=[
                "right_gravity_compensation_controller",
                "--controller-manager",
                "/controller_manager",
            ],
            output="screen",
            condition=IfCondition(LaunchConfiguration("enable_gravity_compensation")),
        ),
        Node(
            package="openarm_mujoco_control",
            executable="gravity_compensation_node",
            name="left_gravity_compensation",
            output="screen",
            parameters=[{
                "robot_description": moveit_params["robot_description"],
                "root_link": "openarm_body_link0",
                "tip_link": "openarm_left_hand",
                "command_topic": "/left_gravity_compensation_controller/commands",
                "torque_scale": ParameterValue(
                    LaunchConfiguration("gravity_compensation_scale"),
                    value_type=float,
                ),
            }],
            condition=IfCondition(LaunchConfiguration("enable_gravity_compensation")),
        ),
        Node(
            package="openarm_mujoco_control",
            executable="gravity_compensation_node",
            name="right_gravity_compensation",
            output="screen",
            parameters=[{
                "robot_description": moveit_params["robot_description"],
                "root_link": "openarm_body_link0",
                "tip_link": "openarm_right_hand",
                "command_topic": "/right_gravity_compensation_controller/commands",
                "torque_scale": ParameterValue(
                    LaunchConfiguration("gravity_compensation_scale"),
                    value_type=float,
                ),
            }],
            condition=IfCondition(LaunchConfiguration("enable_gravity_compensation")),
        ),
    ]

    return [
        camera_tf,
        move_group,
        rviz,
        TimerAction(period=3.0, actions=pipeline),
        TimerAction(period=5.0, actions=gravity_compensation),
    ]


def generate_launch_description():
    bringup_share = get_package_share_directory("openarm_bringup")
    camera_share = get_package_share_directory("orbbec_camera")

    bringup = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(bringup_share, "launch", "openarm.bimanual.launch.py")
        ),
        launch_arguments={
            "arm_type": "v10",
            "use_fake_hardware": "false",
            "left_can_interface": LaunchConfiguration("left_can_interface"),
            "right_can_interface": LaunchConfiguration("right_can_interface"),
            "launch_rviz": "false",
        }.items(),
    )

    camera = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(camera_share, "launch", "femto_bolt.launch.py")
        ),
        launch_arguments={
            "enable_color": "true",
            "enable_depth": "true",
            "color_width": "1280",
            "color_height": "720",
            "depth_width": "640",
            "depth_height": "576",
            "depth_registration": "true",
            "align_mode": "SW",
            "align_target_stream": "COLOR",
            "enable_frame_sync": "true",
        }.items(),
    )

    return LaunchDescription([
        DeclareLaunchArgument("left_can_interface", default_value="can1"),
        DeclareLaunchArgument("right_can_interface", default_value="can0"),
        DeclareLaunchArgument("camera_base_frame", default_value="camera_link"),
        DeclareLaunchArgument("launch_moveit_rviz", default_value="true"),
        DeclareLaunchArgument(
            "enable_gravity_compensation",
            default_value="false",
            description="Add KDL gravity torque feed-forward through ros2_control",
        ),
        # Start with zero feed-forward even when enabled. Increase this
        # deliberately after checking torque direction on supported hardware.
        DeclareLaunchArgument(
            "gravity_compensation_scale",
            default_value="0.0",
            description="Gravity feed-forward multiplier; validate from 0.0 upward",
        ),
        bringup,
        camera,
        OpaqueFunction(function=moveit_and_pipeline_nodes),
    ])
