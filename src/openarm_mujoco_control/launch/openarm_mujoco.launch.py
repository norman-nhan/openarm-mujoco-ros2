import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction, Shutdown
from launch.substitutions import Command, FindExecutable, LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterFile, ParameterValue

from moveit_configs_utils import MoveItConfigsBuilder


def moveit_nodes_builder():
    arm_type = "openarm_v1.0"
    config_dir = "openarm_v1.0"

    description_path = get_package_share_directory("openarm_description")
    moveit_path = get_package_share_directory("openarm_bimanual_moveit_config")

    urdf_xacro_path = os.path.join(
        description_path,
        "assets", "robot", config_dir,
        "urdf", "openarm_v10.urdf.xacro",
    )

    moveit_config = (
        MoveItConfigsBuilder(
            "openarm",
            package_name="openarm_bimanual_moveit_config",
        )
        .robot_description(
            file_path=urdf_xacro_path,
            mappings={
                "arm_type": arm_type,
                "bimanual": "true",
                "use_fake_hardware": "true",
                "ros2_control": "true",
                "left_can_interface": "can1",
                "right_can_interface": "can0",
                "can_fd": "true",
            },
        )
        .robot_description_semantic(
            file_path=f"config/{config_dir}/openarm_bimanual.srdf"
        )
        .robot_description_kinematics(
            file_path=f"config/{config_dir}/kinematics.yaml"
        )
        .joint_limits(
            file_path=f"config/{config_dir}/joint_limits.yaml"
        )
        .trajectory_execution(
            file_path=f"config/{config_dir}/moveit_controllers.yaml"
        )
        .planning_pipelines(
            pipelines=["ompl"],
            default_planning_pipeline="ompl",
        )
        .to_moveit_configs()
    )

    params = moveit_config.to_dict()
    params["use_sim_time"] = True

    rviz_config = os.path.join(
        moveit_path,
        "config", config_dir, "moveit.rviz",
    )
    
    return [
        Node(
            package="moveit_ros_move_group",
            executable="move_group",
            parameters=[params],
            output="screen",
        ),
        Node(
            package="rviz2",
            executable="rviz2",
            arguments=["-d", rviz_config],
            parameters=[params],
            output="screen",
        ),
    ]


def launch_setup(context):
    package_share = get_package_share_directory("openarm_mujoco_control")
    scene = LaunchConfiguration("scene")
    headless = LaunchConfiguration("headless")
    mujoco_xacro_path = os.path.join(package_share, "urdf", "openarm_mujoco.urdf.xacro")
    
    # Declare the xacro command. The equivalent command: 
    # > xacro xacro_path scene:=scene headless:=headless
    robot_description_content = Command([
            PathJoinSubstitution([FindExecutable(name="xacro")]),
            " ", mujoco_xacro_path,
            " scene:=", scene,
            " headless:=", headless,
            " bimanual:=true",
            " ros2_control:=false", 
        ]
    )
    robot_description = {
        "robot_description": ParameterValue(
            robot_description_content.perform(context), 
            value_type=str
        ) # Run xacro command save result as str.
    }
    robot_state_publisher_node = Node(
        package="robot_state_publisher",
        executable="robot_state_publisher",
        name="robot_state_publisher",
        output="screen",
        parameters=[
            robot_description,
            {"use_sim_time": True},
        ],
    )    
    controller_path = os.path.join(package_share, "config", "mujoco_controllers.yaml")
    cam_cfg_path = os.path.join(package_share, "config", "mujoco_cameras.yaml")
    mujoco_ros2_control_node = Node(
        package="mujoco_ros2_control",
        executable="ros2_control_node",
        parameters=[
            {"use_sim_time": True}, 
            ParameterFile(controller_path),
            ParameterFile(cam_cfg_path),
        ],
        remappings=([
                ("~/robot_description", "/robot_description"), # remap /robot_description from private to global
            ]
        ),
        emulate_tty=True,
        output="both",
        on_exit=Shutdown(),
    )
    nodes = [robot_state_publisher_node, mujoco_ros2_control_node]

    # create controller manager node for each controller
    controller_list = [
        "joint_state_broadcaster",
        "left_joint_trajectory_controller",
        "right_joint_trajectory_controller",
        "left_gripper_controller",
        "right_gripper_controller",
    ]
    for controller in controller_list:
        nodes.append(
            Node(
                package="controller_manager",
                executable="spawner",
                arguments=[controller, "--param-file", controller_path],
                output="both",
            )
        )

    nodes.extend(moveit_nodes_builder())
    collision_obj_node = Node(
        package="openarm_mujoco_control",
        executable="register_collision_obj.py",
        name="mujoco_collision_obj_publisher",
        output="screen",
        # parameters=[{"use_sim_time": True}],
    )
    mujoco_pc_node = Node(
        package="openarm_mujoco_control",
        executable="pc_node.py",
        name="mujoco_cloud_publisher",
        output="screen",
        parameters=[ParameterFile(cam_cfg_path),],
        # parameters=[{"use_sim_time": True}],
    )
    cam_static_tf_node = Node(
        package="openarm_mujoco_control",
        executable="pub_cam_static_tf.py",
        name="cam_static_tf_publisher",
        output="screen",
        parameters=[{"xml_path": scene.perform(context)}]
    )
    nodes.extend([collision_obj_node, mujoco_pc_node, cam_static_tf_node])
    return nodes


def generate_launch_description():
    return LaunchDescription(
        [
            DeclareLaunchArgument(
                "scene",
                default_value="/ros2_ws/src/openarm_mujoco_control/assets/scene.xml",
                description="Absolute path to the OpenArm MJCF scene",
            ),
            DeclareLaunchArgument(
                "headless",
                default_value="false",
                description="Run MuJoCo without its viewer",
            ),
            OpaqueFunction(function=launch_setup),
        ]
    )
