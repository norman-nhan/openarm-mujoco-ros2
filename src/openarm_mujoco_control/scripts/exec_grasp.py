#!/usr/bin/env python3

from copy import deepcopy

import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.action import ActionClient
from rclpy.task import Future
from rclpy.duration import Duration
from rclpy.time import Time

from sensor_msgs.msg import JointState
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
from trajectory_msgs.msg import JointTrajectoryPoint

from moveit_msgs.action import MoveGroup, ExecuteTrajectory
from control_msgs.action import FollowJointTrajectory

from moveit_msgs.srv import GetCartesianPath, GetPositionIK

from tf2_ros import Buffer, TransformListener
from tf2_geometry_msgs import do_transform_pose_stamped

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
            
            # Gripper
            "gripper.open_position": 0.035,
            "gripper.closed_position": 0.0,
            "gripper.duration": 5.0,

            # Lifting
            "lift.distance": 0.05,
            "lift.reference_frame": "world",
        }

        for p,v in default_params.items():
            self.declare_parameter(p, v)
        side = self.get_parameter("side").value
        
        self.arm_group = f"{side}_arm"
        self.ee_link = f"openarm_{side}_hand_tcp"
        self.gripper_group = f"{side}_gripper"
        self.gripper_joint_name = f"openarm_{side}_finger_joint1"
        self.gripper_action_name = f"/{side}_gripper_controller/follow_joint_trajectory"

        # Grasp poses subscription
        self.create_subscription(
            PoseArray,
            self.get_parameter("grasp_pose_topic").value,
            self.grasp_pose_callback,
            qos_profile=qos_profile_sensor_data
        )
        # Joint states subscription
        self.gripper_pos = None
        self.create_subscription(
            JointState,
            "/joint_states",
            self.joint_state_callback,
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
        self.gripper_client = ActionClient(
            self,
            FollowJointTrajectory,
            self.gripper_action_name,
        )
        # TF
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(
            self.tf_buffer,
            self,
        )

        # Execution state
        self.busy = False
        self.chosen_grasp = None

        # Grasp candidate selection
        self.grasp_candidates = []
        self.grasp_index = 0
        
        self.get_logger().info("=== exec_grasp_node initialized! ===")

    # === CALLBACKS ===
    def joint_state_callback(self, msg: JointState):
        if self.gripper_joint_name in msg.name:
            idx = msg.name.index(self.gripper_joint_name)
            self.gripper_pos = msg.position[idx]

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

    def pre_grasp_ik_callback(
        self,
        future: Future,
        target: PoseStamped,
    ):
        try:
            response = future.result()

            code = response.error_code.val

            if code != MoveItErrorCodes.SUCCESS:
                if code in (
                    MoveItErrorCodes.NO_IK_SOLUTION,
                    MoveItErrorCodes.TIMED_OUT,
                ):
                    self.reject_grasp(
                        f"Pre-grasp IK: {self.moveit_error_name(code)}"
                    )
                else:
                    self.execution_failed(
                        f"IK service error: {self.moveit_error_name(code)}"
                    )
                return

            self.get_logger().info(
                "Valid pre-grasp IK found"
            )

            # Store the valid pre-grasp target
            self.pre_grasp_target = deepcopy(target)

            # Check final grasp IK using the pre-grasp
            # IK solution as the initial joint configuration
            self.check_ik(
                target=self.chosen_grasp,
                done_callback=self.grasp_ik_callback,
                seed_state=response.solution,
            )

        except Exception as exc:
            self.execution_failed(f"Pre-grasp IK failed: {exc}")

    def grasp_ik_callback(
        self,
        future: Future,
        target: PoseStamped,
    ):
        try:
            response = future.result()

            code = response.error_code.val

            if code != MoveItErrorCodes.SUCCESS:
                if code in (
                    MoveItErrorCodes.NO_IK_SOLUTION,
                    MoveItErrorCodes.TIMED_OUT,
                ):
                    self.reject_grasp(
                        f"Grasp IK: {self.moveit_error_name(code)}"
                    )
                else:
                    self.execution_failed(
                        f"IK service error: {self.moveit_error_name(code)}"
                    )
                return

            self.get_logger().info(
                f"=== Selected grasp candidate "
                f"{self.grasp_index + 1} ==="
            )

            self.move_to_pose(
                self.pre_grasp_target,
                position_tolerance=self.get_parameter(
                    "constraints.position_tolerance"
                ).value,
                orientation_tolerance=self.get_parameter(
                    "constraints.orientation_tolerance"
                ).value,
            )

        except Exception as exc:
            self.execution_failed(f"Grasp IK failed: {exc}")

    def check_ik(
        self,
        target: PoseStamped,
        done_callback,
        seed_state=None,
    ):
        if not self.ik_client.service_is_ready():
            self.execution_failed("IK service unavailable")
            return

        request = GetPositionIK.Request()

        ik = request.ik_request

        ik.group_name = self.arm_group
        ik.ik_link_name = self.ee_link
        ik.pose_stamped = target

        if seed_state is not None:
            ik.robot_state = deepcopy(seed_state)

        ik.robot_state.is_diff = True

        ik.timeout.sec = 1
        ik.avoid_collisions = True

        future = self.ik_client.call_async(request)

        future.add_done_callback(
            lambda f: done_callback(f, target)
        )

    # === GRIPPER CONTROL ===
    def move_gripper(self, position: float, done_callback):
        if not self.gripper_client.server_is_ready():
            self.execution_failed("Gripper server unavailable")
            return
        if self.gripper_pos is None:
            self.execution_failed("Gripper joint state unavailable")
            return
        
        goal = FollowJointTrajectory.Goal()
        goal.trajectory.joint_names = [self.gripper_joint_name]

        # generate smooth traj
        q0 = self.gripper_pos
        qf = float(position)
        num_points = 20 # num points decide smoothness
        duration = float(self.get_parameter("gripper.duration").value)
        for i in range(1, num_points+1):
            step = i/num_points
            # Smoothstep interpolation
            alpha = 10*step**3 - 15*step**4 + 6*step**5
            point = JointTrajectoryPoint()
            point.positions = [q0 + (qf - q0) * alpha]
            point.time_from_start = Duration(
                seconds=duration * step
            ).to_msg()
            goal.trajectory.points.append(point)

        future = self.gripper_client.send_goal_async(goal)
        future.add_done_callback(
            lambda f: self.gripper_response_callback(
                f,
                done_callback,
            )
        )

    def gripper_response_callback(self, future, done_callback):
        try:
            goal_handle = future.result()

            if not goal_handle.accepted:
                self.execution_failed("Gripper goal rejected")
                return

            result_future = goal_handle.get_result_async()

            result_future.add_done_callback(
                lambda f: self.gripper_result_callback(
                    f,
                    done_callback,
                )
            )

        except Exception as exc:
            self.execution_failed(str(exc))

    def gripper_result_callback(self, future, done_callback):
        try:
            response = future.result()

            success = (
                response.status == GoalStatus.STATUS_SUCCEEDED
                and response.result.error_code
                    == FollowJointTrajectory.Result.SUCCESSFUL
            )

            if not success:
                self.execution_failed(
                    f"Gripper motion failed: "
                    f"{response.result.error_string}"
                )
                return

            self.get_logger().info("Gripper motion completed")

            done_callback()

        except Exception as exc:
            self.execution_failed(str(exc))

    def open_gripper(self):
        self.get_logger().info("Opening gripper...")

        self.move_gripper(
            position=self.get_parameter("gripper.open_position").value,
            done_callback=self.try_next_grasp,
        )

    def grasp_pose_callback(self, msg: PoseArray):
        if self.busy:
            self.get_logger().warning(
                "Grasp execution in progress"
            )
            return

        if not msg.poses or not msg.header.frame_id:
            return

        try:
            reference_frame = self.get_parameter(
                "lift.reference_frame"
            ).value

            transform = self.tf_buffer.lookup_transform(
                reference_frame,
                msg.header.frame_id,
                Time.from_msg(msg.header.stamp),
            )

            candidates = []

            for pose in msg.poses:
                candidate = PoseStamped()
                candidate.header = deepcopy(msg.header)
                candidate.pose = deepcopy(pose)

                candidate = do_transform_pose_stamped(
                    candidate,
                    transform,
                )

                candidates.append(candidate)

        except Exception as exc:
            self.get_logger().error(
                f"Grasp transformation failed: {exc}"
            )
            return

        self.grasp_candidates = candidates
        self.grasp_index = 0
        self.chosen_grasp = None
        self.busy = True

        self.get_logger().info(
            f"Received {len(self.grasp_candidates)} grasp candidates"
        )

        try:
            self.open_gripper()
        except Exception as exc:
            self.execution_failed(f"Cannot start grasp execution: {exc}")

    def try_next_grasp(self):
        if self.grasp_index >= len(self.grasp_candidates):
            self.execution_failed("No feasible IK found for any grasp candidate")
            return

        self.chosen_grasp = deepcopy(
            self.grasp_candidates[self.grasp_index]
        )

        self.get_logger().info(
            f"Testing grasp candidate "
            f"{self.grasp_index + 1}/{len(self.grasp_candidates)}"
        )

        self.pre_grasp()

    def reject_grasp(self, reason: str):
        self.get_logger().warning(
            f"Candidate {self.grasp_index + 1} rejected: {reason}"
        )

        self.grasp_index += 1

        self.try_next_grasp()

    def pre_grasp(self):
        target = deepcopy(self.chosen_grasp)

        distance = self.get_parameter(
            "pre_grasp_dist"
        ).value

        q = target.pose.orientation

        rotation = Rotation.from_quat(
            [q.x, q.y, q.z, q.w]
        ).as_matrix()

        approach = rotation[:, 2]

        target.pose.position.x -= float(distance * approach[0])
        target.pose.position.y -= float(distance * approach[1])
        target.pose.position.z -= float(distance * approach[2])

        # Visualize the candidate currently being tested
        self.publish_pose_marker(
            self.chosen_grasp,
            ns="grasp",
        )

        self.publish_pose_marker(
            target,
            ns="pre_grasp",
        )

        # Check pre-grasp IK first
        self.check_ik(
            target=target,
            done_callback=self.pre_grasp_ik_callback,
        )

    def move_to_pose(
        self,
        target: PoseStamped,
        planning_time: float = 5.0,
        position_tolerance: float = 0.01,
        orientation_tolerance: float = 0.15,
    ):
        if not self.move_group_client.server_is_ready():
            self.execution_failed("MoveGroup server unavailable")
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
        try:
            goal_handle = future.result()
            if not goal_handle.accepted:
                self.execution_failed("MoveGroup goal rejected")
                return
            self.get_logger().info("Goal accepted")
            result_future = goal_handle.get_result_async()
            result_future.add_done_callback(self.result_callback)
        except Exception as exc:
            self.execution_failed(f"MoveGroup response failed: {exc}")

    def result_callback(self, future: Future):
        try:
            response = future.result()

            success = (
                response.status == GoalStatus.STATUS_SUCCEEDED
                and response.result.error_code.val
                    == MoveItErrorCodes.SUCCESS
            )

            if not success:
                self.execution_failed(
                    f"Pre-grasp failed: "
                    f"{response.result.error_code.val}"
                )
                return

            self.get_logger().info("Reached pre-grasp")

            self.approach()

        except Exception as exc:
            self.execution_failed(str(exc))

    def move_cartesian(
        self,
        target: PoseStamped,
        done_callback,
    ):
        if not self.cartesian_client.service_is_ready():
            self.execution_failed("Cartesian service unavailable")
            return

        request = GetCartesianPath.Request()

        request.header = target.header
        request.group_name = self.arm_group
        request.link_name = self.ee_link

        request.start_state.is_diff = True

        request.waypoints = [target.pose]

        cartesian_params = self.get_parameters_by_prefix(
            "cartesian"
        )

        for name, param in cartesian_params.items():
            if hasattr(request, name):
                setattr(request, name, param.value)

        future = self.cartesian_client.call_async(request)

        future.add_done_callback(
            lambda f: self.cartesian_callback(
                f,
                done_callback,
            )
        )
    
    @staticmethod
    def moveit_error_name(value: int) -> str:
        for name in dir(MoveItErrorCodes):
            if name.isupper() and getattr(MoveItErrorCodes, name, None) == value:
                return name
        return "UNKNOWN"
                
    def approach(self):
        self.get_logger().info("Approaching object...")

        self.move_cartesian(
            target=self.chosen_grasp,
            done_callback=self.close_gripper,
        )

    def close_gripper(self):
        self.get_logger().info("Closing gripper...")

        self.move_gripper(
            position=self.get_parameter("gripper.closed_position").value,
            done_callback=self.lift,
        )

    def lift(self):
        self.get_logger().info("Lifting object...")

        reference_frame = self.get_parameter(
            "lift.reference_frame"
        ).value

        lift_distance = self.get_parameter(
            "lift.distance"
        ).value

        try:
            transform = self.tf_buffer.lookup_transform(
                reference_frame,
                self.ee_link,
                Time(),
            )

        except Exception as exc:
            self.execution_failed(
                f"Cannot obtain current TCP pose: {exc}"
            )
            return

        target = PoseStamped()

        target.header = deepcopy(transform.header)

        translation = transform.transform.translation
        rotation = transform.transform.rotation

        # Maintain X and Y
        target.pose.position.x = translation.x
        target.pose.position.y = translation.y

        # Lift upward in world frame
        target.pose.position.z = translation.z + lift_distance

        # Maintain current orientation
        target.pose.orientation = deepcopy(rotation)

        self.publish_pose_marker(
            target,
            ns="lift",
        )

        self.move_cartesian(
            target=target,
            done_callback=self.execution_finished,
        )

    def cartesian_callback(
        self,
        future: Future,
        done_callback,
    ):
        try:
            response = future.result()

            if response.error_code.val != MoveItErrorCodes.SUCCESS:
                self.execution_failed(
                    f"Cartesian planning failed: "
                    f"{response.error_code.val}"
                )
                return

            fraction = response.fraction

            self.get_logger().info(
                f"Cartesian path computed: {fraction * 100:.2f}%"
            )

            min_fraction = self.get_parameter(
                "cartesian.min_fraction"
            ).value

            if not np.isfinite(fraction) or fraction < min_fraction:
                self.execution_failed("Incomplete Cartesian path")
                return

            if not response.solution.joint_trajectory.points:
                self.execution_failed("Empty Cartesian trajectory")
                return

            self.exec_traj(
                response.solution,
                done_callback,
            )

        except Exception as exc:
            self.execution_failed(str(exc))
        
    def exec_traj(self, traj, done_callback):
        if not self.exec_traj_client.server_is_ready():
            self.execution_failed(
                "ExecuteTrajectory server unavailable"
            )
            return

        goal = ExecuteTrajectory.Goal()
        goal.trajectory = traj

        future = self.exec_traj_client.send_goal_async(goal)

        future.add_done_callback(
            lambda f: self.exec_traj_res_callback(
                f,
                done_callback,
            )
        )
        
    def exec_traj_res_callback(
        self,
        future: Future,
        done_callback,
    ):
        try:
            goal_handle = future.result()

            if not goal_handle.accepted:
                self.execution_failed(
                    "Trajectory execution rejected"
                )
                return

            result_future = goal_handle.get_result_async()

            result_future.add_done_callback(
                lambda f: self.exec_traj_result_callback(
                    f,
                    done_callback,
                )
            )

        except Exception as exc:
            self.execution_failed(str(exc))        

    def exec_traj_result_callback(
        self,
        future: Future,
        done_callback,
    ):
        try:
            response = future.result()

            success = (
                response.status == GoalStatus.STATUS_SUCCEEDED
                and response.result.error_code.val
                    == MoveItErrorCodes.SUCCESS
            )

            if not success:
                self.execution_failed(
                    "Trajectory execution failed"
                )
                return

            done_callback()

        except Exception as exc:
            self.execution_failed(str(exc))

    def reset_execution(self):
        self.chosen_grasp = None
        self.pre_grasp_target = None
        self.grasp_candidates = []
        self.grasp_index = 0
        self.busy = False

    def execution_finished(self):
        self.get_logger().info(
            "=== Grasp and lift completed successfully ==="
        )
        self.reset_execution()

    def execution_failed(self, reason: str):
        self.get_logger().error(
            f"=== Grasp execution failed: {reason} ==="
        )
        self.reset_execution()

def main():
    rclpy.init()
    node = ExecGrasp()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()

if __name__ == "__main__":
    main()
