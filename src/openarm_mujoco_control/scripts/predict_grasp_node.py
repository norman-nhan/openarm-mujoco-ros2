#!/usr/bin/env python3
import os
from pathlib import Path
import numpy as np
import torch
from scipy.spatial.transform import Rotation

import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import PointCloud2
from sensor_msgs_py import point_cloud2
from geometry_msgs.msg import Pose, PoseArray, Point
from visualization_msgs.msg import Marker, MarkerArray
from ament_index_python.packages import get_package_share_directory

from affordance_model.cograspnet import CoGraspNet

class PredictGraspNode(Node):

    def __init__(self):
        super().__init__("predict_grasp_node")
        pkg_share = get_package_share_directory("openarm_mujoco_control")
        default_params = {
            "ckpt": os.path.join(pkg_share, "affordance_model/checkpoints/cograspnet.pt"),
            "input_topic": "/human_affordance_cloud",
            "output_path": "/ros2_ws/test_results/mujoco/grasp_candidates.npz",
            "max_visualized_grasps": 30,
            "device": "cuda",
            # publishing topics
            "grasp_pose_topic": "/grasp_candidates",
            "grasp_marker_topic": "/grasp_markers",
        }

        for p, v in default_params.items():
            self.declare_parameter(p, v)

        self.device = torch.device(self.get_parameter("device").value)

        # Load model
        checkpoint = torch.load(
            self.get_parameter("ckpt").value,
            map_location=self.device,
            weights_only=False,
        )

        self.model = CoGraspNet(
            **checkpoint["model_kwargs"]
        ).to(self.device)

        self.model.load_state_dict(
            checkpoint["model"],
            strict=True,
        )

        self.model.eval()

        self.output_path = Path(
            self.get_parameter("output_path").value
        )

        self.cloud_sub = self.create_subscription(
            PointCloud2,
            str(self.get_parameter("input_topic").value),
            self.cloud_callback,
            qos_profile_sensor_data,
        )
        self.grasp_pub = self.create_publisher(
            PoseArray,
            self.get_parameter("grasp_pose_topic").value,
            10,
        )
        self.marker_pub = self.create_publisher(
            MarkerArray,
            self.get_parameter("grasp_marker_topic").value,
            10,
        )

        self.get_logger().info("=== predict_grasp_node initialized successfully ===")

    def publish_grasp_markers(
        self,
        poses,
        widths,
        source_msg,
    ):
        marker_array = MarkerArray()

        # Remove previously published markers
        clear_marker = Marker()
        clear_marker.action = Marker.DELETEALL
        clear_marker.header.frame_id = source_msg.header.frame_id
        marker_array.markers.append(clear_marker)

        finger_length = 0.04
        wrist_length = 0.025

        for i, (transform, width) in enumerate(
            zip(poses, widths)
        ):
            width = float(np.asarray(width).item())

            translation = transform[:3, 3]
            rotation = transform[:3, :3]

            half_width = width / 2.0

            # Gripper geometry in the local TCP frame
            local_points = np.array([
                # Left finger
                [0, -half_width, 0],
                [-finger_length, -half_width, 0],

                # Right finger
                [0, half_width, 0],
                [-finger_length, half_width, 0],

                # Connect two fingers
                [-finger_length, -half_width, 0],
                [-finger_length, half_width, 0],

                # Wrist
                [-finger_length, 0, 0],
                [-finger_length - wrist_length, 0, 0],

            ], dtype=np.float32)

            # Transform from gripper frame to cloud frame
            world_points = (
                local_points @ rotation.T + translation
            )

            marker = Marker()
            # Visualization uses the latest available transform. This prevents
            # a one-shot marker update being discarded while the camera's TF
            # tree is still being discovered by RViz.
            marker.header.frame_id = source_msg.header.frame_id
            marker.frame_locked = True
            marker.ns = "grasp_candidates"
            marker.id = i

            marker.type = Marker.LINE_LIST
            marker.action = Marker.ADD

            marker.pose.orientation.w = 1.0

            # Line thickness in metres
            marker.scale.x = 0.01
            marker.scale.y = 0.01
            marker.scale.z = 0.01

            # Green gripper
            marker.color.r = 0.0
            marker.color.g = 1.0
            marker.color.b = 0.0
            marker.color.a = 1.0

            for p in world_points:
                point = Point()
                point.x = float(p[0])
                point.y = float(p[1])
                point.z = float(p[2])

                marker.points.append(point)

            marker_array.markers.append(marker)

        self.marker_pub.publish(marker_array)

    def publish_grasps(self, poses, source_msg):
        pose_array = PoseArray()
        pose_array.header = source_msg.header

        for transform in poses:

            translation = transform[:3, 3]
            rotation = transform[:3, :3]

            # Rotation matrix -> quaternion (x, y, z, w)
            quaternion = Rotation.from_matrix(
                rotation
            ).as_quat()

            pose = Pose()

            pose.position.x = float(translation[0])
            pose.position.y = float(translation[1])
            pose.position.z = float(translation[2])

            pose.orientation.x = float(quaternion[0])
            pose.orientation.y = float(quaternion[1])
            pose.orientation.z = float(quaternion[2])
            pose.orientation.w = float(quaternion[3])

            pose_array.poses.append(pose)

        self.grasp_pub.publish(pose_array)

    @staticmethod
    def read_affordance_cloud(msg: PointCloud2):
        cloud = point_cloud2.read_points(
            msg,
            field_names=["x", "y", "z", "affordance"],
            skip_nans=False,
        )

        xyz = np.column_stack([
            cloud["x"],
            cloud["y"],
            cloud["z"],
        ]).astype(np.float32)

        affordance = np.asarray(
            cloud["affordance"],
            dtype=np.float32,
        ).reshape(-1)

        valid = (
            np.isfinite(xyz).all(axis=1)
            & np.isfinite(affordance)
        )

        return xyz[valid], affordance[valid]

    @torch.inference_mode()
    def predict_grasps(self, xyz, affordance):

        points = (
            torch.from_numpy(xyz)
            .unsqueeze(0)
            .to(self.device)
        )

        affordance = (
            torch.from_numpy(affordance)
            .unsqueeze(0)
            .to(self.device)
            .clamp(0.0, 1.0)
        )
        with torch.no_grad():
            prediction = self.model(points, affordance)

        poses = prediction["grasp_poses"][0].cpu().numpy()
        widths = prediction["grasp_widths"][0].cpu().numpy()
        anchors = prediction["anchor_indices"][0].cpu().numpy()

        return poses, widths, anchors

    def cloud_callback(self, msg: PointCloud2):
        try:
            xyz, affordance = self.read_affordance_cloud(msg)

            if len(xyz) == 0:
                self.get_logger().warning("Received empty affordance cloud")
                return

            poses, widths, anchors = self.predict_grasps(
                xyz,
                affordance,
            )
            max_grasps = int(self.get_parameter("max_visualized_grasps").value)

            self.publish_grasps(poses, msg)

            # Visualize all grasp candidates
            self.publish_grasp_markers(
                poses[:max_grasps],
                widths[:max_grasps],
                msg,
            )

            self.get_logger().info(
                f"Generated {len(poses)} grasp candidates"
            )

            self.get_logger().info(
                f"Grasp poses: {poses.shape}, "
                f"Widths: {widths.shape}, "
                f"Anchors: {anchors.shape}"
            )

            self.save_grasps(
                xyz,
                affordance,
                poses,
                widths,
                anchors,
                msg,
            )

        except Exception as exc:
            self.get_logger().error(
                f"Grasp prediction failed: {exc}"
            )

    def save_grasps(
        self,
        xyz,
        affordance,
        poses,
        widths,
        anchors,
        msg,
    ):

        self.output_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        np.savez_compressed(
            self.output_path,
            points=xyz,
            affordance=affordance,
            grasp_poses=poses,
            grasp_widths=widths,
            anchor_indices=anchors,
            frame_id=np.asarray(msg.header.frame_id),
            stamp_sec=msg.header.stamp.sec,
            stamp_nanosec=msg.header.stamp.nanosec,
            units=np.asarray("metres"),
        )

        self.get_logger().info(
            f"Saved grasp candidates to {self.output_path}"
        )


def main(args=None):

    rclpy.init(args=args)
    node = PredictGraspNode()

    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
