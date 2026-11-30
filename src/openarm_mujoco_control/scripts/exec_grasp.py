#!/usr/bin/env python3

from copy import deepcopy

import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.action import ActionClient
from rclpy.task import Future
from visualization_msgs.msg import Marker, MarkerArray
from geometry_msgs.msg import PoseArray, PoseStamped, Point
from action_msgs.msg import GoalStatus
from moveit_msgs.msg import (
    MoveItErrorCodes,
    Constraints,
    PositionConstraint,
    OrientationConstraint
)
from shape_msgs.msg import SolidPrimitive
from moveit_msgs.action import MoveGroup, ExecuteTrajectory
from moveit_msgs.srv import GetCartesianPath, GetPositionIK
from scipy.spatial.transform import Rotation
import numpy as np

class ExecGrasp(Node):
    def __init__(self):
        super().__init__("exec_grasp_node")
        default_params = {
            "grasp_pose_topic": "/grasp_candidates",
            "side": "left",
            "pre_grasp_dist": 0.05,

            # Constraints
            "constraints.position_tolerance": 0.01,
            "constraints.orientation_tolerance": 0.15,

            # Planning configs
            "planning.max_velocity_scaling_factor": 0.1,
            "planning.max_acceleration_scaling_factor": 0.1,

            # Cartesian planning
            "cartesian.max_step": 0.005,
            "cartesian.jump_threshold": 0.0,
            "cartesian.avoid_collisions": True,
            "cartesian.min_fraction": 1.0,
        }

        for p,v in default_params.items():
            self.declare_parameter(p, v)
        side = self.get_parameter("side").value
        self.arm_group = f"{side}_arm"
        self.ee_link = f"openarm_{side}_hand_tcp"
        self.gripper_group = f"{side}_gripper"
        self.create_subscription(
            PoseArray,
            self.get_parameter("grasp_pose_topic").value,
            self.grasp_pose_callback,
            qos_profile=qos_profile_sensor_data
        )
        self.debug_pose_pub = self.create_publisher(
            MarkerArray,
            "/debug_grasp_pose",
            10,
        )
        self.cartesian_client = self.create_client(
            GetCartesianPath,
            "/compute_cartesian_path"
        )
        self.ik_client = self.create_client(
            GetPositionIK,
            "/compute_ik",
        )
        self.exec_traj_client = ActionClient(
            self, ExecuteTrajectory, "/execute_trajectory",
        )
        self.move_group_client = ActionClient(
            self, MoveGroup, "/move_action",
        )
        
        self.get_logger().info("=== exec_grasp_node initialized! ===")

    def publish_pose_marker(
        self,
        target: PoseStamped,
        ns: str = "debug_pose",
        marker_id: int = 0,
        axis_length: float = 0.08,
    ):
        marker_array = MarkerArray()

        p = target.pose.position
        q = target.pose.orientation

        origin = np.array([p.x, p.y, p.z])

        rot = Rotation.from_quat(
            [q.x, q.y, q.z, q.w]
        ).as_matrix()

        # RGB corresponds to XYZ
        colors = [
            (1.0, 0.0, 0.0),
            (0.0, 1.0, 0.0),
            (0.0, 0.0, 1.0),
        ]

        for i in range(3):
            endpoint = origin + axis_length * rot[:, i]

            marker = Marker()
            marker.header = target.header
            marker.ns = ns
            marker.id = marker_id * 3 + i

            marker.type = Marker.ARROW
            marker.action = Marker.ADD
            marker.pose.orientation.w = 1.0

            # Shaft diameter, head diameter, head length
            marker.scale.x = 0.004
            marker.scale.y = 0.008
            marker.scale.z = 0.015

            marker.color.r = colors[i][0]
            marker.color.g = colors[i][1]
            marker.color.b = colors[i][2]
            marker.color.a = 1.0

            marker.points = [
                Point(
                    x=float(origin[0]),
                    y=float(origin[1]),
                    z=float(origin[2]),
                ),
                Point(
                    x=float(endpoint[0]),
                    y=float(endpoint[1]),
                    z=float(endpoint[2]),
                ),
            ]

            marker_array.markers.append(marker)

        self.debug_pose_pub.publish(marker_array)

    def ik_callback(self, future: Future, target: PoseStamped):
        try:
            response = future.result()
        except Exception as exc:
            self.get_logger().error(f"IK failed: {exc}")
            return

        code = response.error_code.val

        if code != MoveItErrorCodes.SUCCESS:
            self.get_logger().warning(
                f"No valid IK solution: "
                f"{self.moveit_error_name(code)}"
            )
            return

        self.get_logger().info("Valid IK solution found")

        self.move_to_pose(
            target,
            position_tolerance=self.get_parameter("constraints.position_tolerance").value,
            orientation_tolerance=self.get_parameter("constraints.orientation_tolerance").value,
        )

    def check_ik(self, target: PoseStamped):
        if not self.ik_client.service_is_ready():
            self.get_logger().error("IK service unavailable")
            return

        request = GetPositionIK.Request()

        request.ik_request.group_name = self.arm_group
        request.ik_request.ik_link_name = self.ee_link
        request.ik_request.pose_stamped = target

        request.ik_request.robot_state.is_diff = True

        request.ik_request.timeout.sec = 2
        request.ik_request.avoid_collisions = False

        future = self.ik_client.call_async(request)

        future.add_done_callback(
            lambda f: self.ik_callback(f, target)
        )
    
    def grasp_pose_callback(self, msg: PoseArray):
        if not msg.poses:
            self.get_logger().warning("Received an empty grasp candidate array")
            return
        if not msg.header.frame_id:
            self.get_logger().error("Grasp candidates have an empty frame_id")
            return
        chosen_grasp = PoseStamped()
        chosen_grasp.header = msg.header
        chosen_grasp.pose = msg.poses[0]
        self.chosen_grasp = chosen_grasp
        self.get_logger().info(
            "Planning candidate 0 in frame '%s': "
            "position=(%.4f, %.4f, %.4f), quaternion=(%.4f, %.4f, %.4f, %.4f)"
            % (
                chosen_grasp.header.frame_id,
                chosen_grasp.pose.position.x,
                chosen_grasp.pose.position.y,
                chosen_grasp.pose.position.z,
                chosen_grasp.pose.orientation.x,
                chosen_grasp.pose.orientation.y,
                chosen_grasp.pose.orientation.z,
                chosen_grasp.pose.orientation.w,
            )
        )
        self.pre_grasp(
            # grasp_pose=chosen_grasp,
            pre_grasp_dist=float(self.get_parameter("pre_grasp_dist").value)
        )
        # self.approach()
        # self.close_gripper()
        # self.handover()
        
    def pre_grasp(self, pre_grasp_dist=0.05):
        target = deepcopy(self.chosen_grasp)

        q = target.pose.orientation
        rot = Rotation.from_quat(
            [q.x, q.y, q.z, q.w]
        ).as_matrix()

        # OpenArm TCP approach direction: local Z-axis
        approach_direction = rot[:, 2]

        target.pose.position.x -= float(
            pre_grasp_dist * approach_direction[0]
        )
        target.pose.position.y -= float(
            pre_grasp_dist * approach_direction[1]
        )
        target.pose.position.z -= float(
            pre_grasp_dist * approach_direction[2]
        )

        self.get_logger().info(
            f"Pre-grasp position: "
            f"({target.pose.position.x:.4f}, "
            f"{target.pose.position.y:.4f}, "
            f"{target.pose.position.z:.4f})"
        )

        # Visualize original grasp
        self.publish_pose_marker(
            self.chosen_grasp,
            ns="grasp",
            axis_length=0.05,
        )

        # Visualize pre-grasp
        self.publish_pose_marker(
            target,
            ns="pre_grasp",
            axis_length=0.05,
        )

        self.check_ik(target)
    
    def move_to_pose(
        self,
        target: PoseStamped,
        planning_time: float = 5.0,
        position_tolerance: float = 0.01,
        orientation_tolerance: float = 0.15,
    ):
        if not self.move_group_client.server_is_ready():
            self.get_logger().error("MoveGroup server unavailable")
            return

        goal = MoveGroup.Goal()
        request = goal.request
        request.max_velocity_scaling_factor = self.get_parameter(
            "planning.max_velocity_scaling_factor"
        ).value

        request.max_acceleration_scaling_factor = self.get_parameter(
            "planning.max_acceleration_scaling_factor"
        ).value

        request.group_name = self.arm_group

        # Use the robot's current state.
        request.start_state.is_diff = True

        # These are request limits, not MoveGroup configuration.
        request.num_planning_attempts = 1
        request.allowed_planning_time = planning_time

        # Leave these empty to use MoveGroup's configured defaults:
        # request.pipeline_id = ""
        # request.planner_id = ""

        position_constraint = PositionConstraint()
        position_constraint.header = target.header
        position_constraint.link_name = self.ee_link
        position_constraint.weight = 1.0

        region = SolidPrimitive()
        region.type = SolidPrimitive.SPHERE
        region.dimensions = [position_tolerance]

        position_constraint.constraint_region.primitives.append(region)
        position_constraint.constraint_region.primitive_poses.append(target.pose)

        orientation_constraint = OrientationConstraint()
        orientation_constraint.header = target.header
        orientation_constraint.link_name = self.ee_link
        orientation_constraint.orientation = target.pose.orientation
        orientation_constraint.absolute_x_axis_tolerance = orientation_tolerance
        orientation_constraint.absolute_y_axis_tolerance = orientation_tolerance
        orientation_constraint.absolute_z_axis_tolerance = orientation_tolerance
        orientation_constraint.weight = 1.0

        goal_constraint = Constraints()
        goal_constraint.position_constraints.append(position_constraint)
        goal_constraint.orientation_constraints.append(orientation_constraint)
        request.goal_constraints.append(goal_constraint)

        goal.planning_options.plan_only = False
        goal.planning_options.planning_scene_diff.is_diff = True
        goal.planning_options.planning_scene_diff.robot_state.is_diff = True

        future = self.move_group_client.send_goal_async(goal)
        future.add_done_callback(self.goal_response_callback)

    def goal_response_callback(self, future: Future):
        goal_handle = future.result()
        if not goal_handle.accepted:
            self.get_logger().error("Goal rejected")
            return
        self.get_logger().info("Goal accepted")
        result_future = goal_handle.get_result_async()
        result_future.add_done_callback(self.result_callback)
    
    def result_callback(self, future: Future):
        response = future.result()
        if (
            response.status ==  GoalStatus.STATUS_SUCCEEDED
            and response.result.error_code.val == MoveItErrorCodes.SUCCESS
        ):
            self.get_logger().info("Reached goal")
            # transition to approach
            self.approach()
        else:
            code = response.result.error_code.val
            self.get_logger().error(
                f"Motion failed: action_status={response.status}, "
                f"moveit_error={code} ({self.moveit_error_name(code)})"
            )

    @staticmethod
    def moveit_error_name(value: int) -> str:
        for name in dir(MoveItErrorCodes):
            if name.isupper() and getattr(MoveItErrorCodes, name, None) == value:
                return name
        return "UNKNOWN"
            
    def approach(self):
        if not self.cartesian_client.service_is_ready():
            self.get_logger().error("Cartersian path service unavailable!")
            return
        self.get_logger().info("Computing approach trajectory...")
        request = GetCartesianPath.Request()
        request.header = self.chosen_grasp.header
        request.group_name = self.arm_group
        request.link_name = self.ee_link
        
        # Start from current robot state
        request.start_state.is_diff = True
        # Cartesian target
        request.waypoints = [self.chosen_grasp.pose]
        # Cartesian planning configuration
        cartesian_params = self.get_parameters_by_prefix("cartesian")
        for n,p in cartesian_params.items():
            if hasattr(request, n):
                setattr(request, n, p.value)
        
        future = self.cartesian_client.call_async(request)
        future.add_done_callback(self.cartesian_callback)
    
    def cartesian_callback(self, future: Future):
        try:
            response = future.result()
        except Exception as e:
            self.get_logger().error(f"Cartesian planning failed: {e}")
            return
        
        if response.error_code.val != MoveItErrorCodes.SUCCESS:
            self.get_logger().error(f"Cartesian planning erro: {response.error_code.val}")
            return
        
        fraction = response.fraction
        self.get_logger().info(f"Cartesian path computed: {fraction * 100:.2f}%")
        if fraction < self.get_parameter("cartesian.min_fraction"):
            self.get_logger().error("Incomplete Cartesian path")
            return
        
        if not response.solution.joint_trajectory.points:
            self.get_logger().error("Empty Cartesian trajectory")
            return
        
        self.exec_traj(response.solution)
        
    def exec_traj(self, traj):
        if not self.exec_traj_client.server_is_ready():
            self.get_logger().error("ExecuteTrajectory server unavailable!")
            return
        
        goal = ExecuteTrajectory.Goal()
        goal.trajectory = traj
        future = self.exec_traj_client.send_goal_async(goal)
        future.add_done_callback(self.exec_traj_res_callback)
        
    def exec_traj_res_callback(self, future: Future):
        try: 
            goal_handle = future.result()
        except Exception as e:
            self.get_logger().error(str(e))
            return
        
        if not goal_handle.accepted:
            self.get_logger().error("Trajectory execution rejected!")
            return
        
        result_future = goal_handle.get_resutl_async()
        result_future.add_done_callback(self.exec_traj_result_callback)
        
    def exec_traj_result_callback(self, future: Future):
        try: 
            response = future.result()
        except Exception as e:
            self.get_logger().error(str(e))
            return
        
        if (
            response.status == GoalStatus.STATUS_SUCCEEDED
            and response.result.error_code.val == MoveItErrorCodes.SUCCESS
        ):
            self.get_logger().info("Reached grasp pose")
        else:
            self.get_logger().error("Trajectory execution failed")

def main():
    rclpy.init()
    node = ExecGrasp()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()

if __name__ == "__main__":
    main()
