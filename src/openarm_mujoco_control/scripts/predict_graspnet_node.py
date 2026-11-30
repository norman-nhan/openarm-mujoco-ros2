#!/usr/bin/env python3
"""Predict parallel-jaw grasps from a segmented object cloud using GraspNet.

This is a drop-in alternative to ``predict_grasp_node.py``.  It deliberately
publishes the same PoseArray and MarkerArray topics, but it consumes the raw
segmented object cloud and does not depend on the affordance or CoGraspNet
models.
"""

import os
from pathlib import Path
import sys

import numpy as np
import torch
from scipy.spatial.transform import Rotation

import rclpy
from geometry_msgs.msg import Point, Pose, PoseArray
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import PointCloud2
from sensor_msgs_py import point_cloud2
from visualization_msgs.msg import Marker, MarkerArray


class PredictGraspNetNode(Node):
    """Run the official GraspNet baseline on target-only PointCloud2 data."""

    def __init__(self):
        super().__init__("predict_graspnet_node")

        defaults = {
            "graspnet_root": "/ros2_ws/src/openarm_mujoco_control/graspnet-baseline",
            "checkpoint": "/ros2_ws/src/openarm_mujoco_control/weights/graspnet.tar",
            "input_topic": "/segmented_object_cloud",
            "grasp_pose_topic": "/grasp_candidates",
            "grasp_marker_topic": "/grasp_markers",
            "output_path": "/ros2_ws/test_results/mujoco/graspnet_candidates.npz",
            "device": "cuda",
            "num_points": 20000,
            "min_input_points": 128,
            "min_score": 0.10,
            "min_gripper_width": 0.008,
            "max_gripper_width": 0.075,
            "max_candidates": 200,
            "max_visualized_grasps": 30,
            # Official GraspNet predictions already store the grasp center in
            # translation[13:16]. Keep that pose unchanged by default. This
            # switch exists only for robots with a separately calibrated TCP
            # convention; grasp depth itself is not a universal TCP offset.
            "apply_depth_offset": False,
        }
        for name, value in defaults.items():
            self.declare_parameter(name, value)

        requested_device = str(self.get_parameter("device").value)
        if requested_device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError(
                "GraspNet was configured for CUDA, but CUDA is unavailable"
            )
        self.device = torch.device(requested_device)
        self.net, self.pred_decode = self.load_model()
        self.output_path = Path(str(self.get_parameter("output_path").value))

        self.cloud_sub = self.create_subscription(
            PointCloud2,
            str(self.get_parameter("input_topic").value),
            self.cloud_callback,
            qos_profile_sensor_data,
        )
        self.grasp_pub = self.create_publisher(
            PoseArray, str(self.get_parameter("grasp_pose_topic").value), 10
        )
        self.marker_pub = self.create_publisher(
            MarkerArray, str(self.get_parameter("grasp_marker_topic").value), 10
        )
        self.get_logger().info(
            "GraspNet ready; reading %s"
            % self.get_parameter("input_topic").value
        )

    def load_model(self):
        """Load the pinned official baseline without installing it as a package."""
        root = Path(str(self.get_parameter("graspnet_root").value))
        checkpoint_path = Path(str(self.get_parameter("checkpoint").value))
        model_path = root / "models" / "graspnet.py"
        if not model_path.is_file():
            raise RuntimeError(
                f"GraspNet source not found at {root}. "
                "Set graspnet_root to the official graspnet-baseline checkout."
            )
        if not checkpoint_path.is_file():
            raise RuntimeError(
                f"GraspNet checkpoint not found at {checkpoint_path}. "
                "Set checkpoint to checkpoint-rs.tar."
            )

        # The upstream repository uses flat imports between these directories.
        for child in ("models", "dataset", "utils", "pointnet2", "knn"):
            path = str(root / child)
            if path not in sys.path:
                sys.path.insert(0, path)
        try:
            from graspnet import GraspNet, pred_decode
        except ImportError as exc:
            raise RuntimeError(
                "Could not import the GraspNet baseline. Build its pointnet2 "
                f"and knn extensions in the active Python environment: {exc}"
            ) from exc

        net = GraspNet(
            input_feature_dim=0,
            num_view=300,
            num_angle=12,
            num_depth=4,
            cylinder_radius=0.05,
            hmin=-0.02,
            hmax_list=[0.01, 0.02, 0.03, 0.04],
            is_training=False,
        ).to(self.device)
        checkpoint = torch.load(
            checkpoint_path,
            map_location=self.device,
            weights_only=False,
        )
        net.load_state_dict(checkpoint["model_state_dict"], strict=True)
        net.eval()
        self.get_logger().info(
            "Loaded GraspNet checkpoint %s (epoch %s)"
            % (checkpoint_path, checkpoint.get("epoch", "unknown"))
        )
        return net, pred_decode

    @staticmethod
    def read_xyz(msg: PointCloud2) -> np.ndarray:
        cloud = point_cloud2.read_points(
            msg, field_names=["x", "y", "z"], skip_nans=False
        )
        xyz = np.column_stack(
            [cloud["x"], cloud["y"], cloud["z"]]
        ).astype(np.float32)
        return xyz[np.isfinite(xyz).all(axis=1)]

    def sample_points(self, xyz: np.ndarray) -> np.ndarray:
        minimum = int(self.get_parameter("min_input_points").value)
        if len(xyz) < minimum:
            raise RuntimeError(
                f"Only {len(xyz)} valid object points; need at least {minimum}"
            )
        count = int(self.get_parameter("num_points").value)
        # Fixed seed makes repeated inference on an unchanged cloud comparable.
        rng = np.random.default_rng(7)
        indices = rng.choice(len(xyz), count, replace=len(xyz) < count)
        return xyz[indices]

    @staticmethod
    def tcp_rotation(grasp_rotation: np.ndarray) -> np.ndarray:
        """Map GraspNet axes to the OpenArm TCP axes.

        GraspNet uses x as approach and y as the finger-closing direction.
        OpenArm uses z as approach and y as the finger-closing direction.
        """
        remap = np.array(
            [[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]],
            dtype=np.float32,
        )
        return grasp_rotation @ remap

    def select_predictions(self, predictions: np.ndarray):
        min_score = float(self.get_parameter("min_score").value)
        min_width = float(self.get_parameter("min_gripper_width").value)
        max_width = float(self.get_parameter("max_gripper_width").value)
        apply_depth = bool(self.get_parameter("apply_depth_offset").value)

        candidates = []
        for row in predictions:
            score = float(row[0])
            width = float(row[1])
            depth = float(row[3])
            if score < min_score or not min_width <= width <= max_width:
                continue
            grasp_rotation = row[4:13].reshape(3, 3)
            center = row[13:16].copy()
            if apply_depth:
                center += depth * grasp_rotation[:, 0]
            candidates.append(
                (score, width, depth, center, self.tcp_rotation(grasp_rotation))
            )

        candidates.sort(key=lambda item: item[0], reverse=True)
        # Remove near-identical outputs while retaining network score order.
        selected = []
        for candidate in candidates:
            if any(
                np.linalg.norm(candidate[3] - old[3]) < 0.018
                and abs(float(np.dot(candidate[4][:, 2], old[4][:, 2]))) > 0.94
                for old in selected
            ):
                continue
            selected.append(candidate)
            if len(selected) >= int(self.get_parameter("max_candidates").value):
                break
        return selected

    @torch.inference_mode()
    def predict(self, sampled_xyz: np.ndarray):
        tensor = torch.from_numpy(sampled_xyz[None]).to(self.device)
        endpoints = self.net({"point_clouds": tensor})
        return self.pred_decode(endpoints)[0].detach().cpu().numpy()

    def publish_poses(self, candidates, source_msg: PointCloud2):
        pose_array = PoseArray()
        pose_array.header = source_msg.header
        for _, _, _, center, rotation in candidates:
            pose = Pose()
            pose.position.x, pose.position.y, pose.position.z = map(float, center)
            quaternion = Rotation.from_matrix(rotation).as_quat()
            pose.orientation.x = float(quaternion[0])
            pose.orientation.y = float(quaternion[1])
            pose.orientation.z = float(quaternion[2])
            pose.orientation.w = float(quaternion[3])
            pose_array.poses.append(pose)
        self.grasp_pub.publish(pose_array)

    def publish_markers(self, candidates, source_msg: PointCloud2):
        marker_array = MarkerArray()
        clear = Marker()
        clear.header = source_msg.header
        clear.action = Marker.DELETEALL
        marker_array.markers.append(clear)

        limit = int(self.get_parameter("max_visualized_grasps").value)
        shown = candidates[:limit]
        count = max(1, len(shown))
        for index, (score, width, _, center, rotation) in enumerate(shown):
            approach = rotation[:, 2]
            closing = rotation[:, 1]
            back = center - 0.04 * approach
            half_width = max(0.004, 0.5 * width)
            left_back = back + half_width * closing
            right_back = back - half_width * closing
            left_tip = center + half_width * closing
            right_tip = center - half_width * closing

            marker = Marker()
            marker.header = source_msg.header
            marker.frame_locked = True
            marker.ns = "graspnet_candidates"
            marker.id = index
            marker.type = Marker.LINE_LIST
            marker.action = Marker.ADD
            marker.pose.orientation.w = 1.0
            marker.scale.x = 0.003
            rank = 1.0 - index / count
            marker.color.r = float(1.0 - rank)
            marker.color.g = float(rank)
            marker.color.b = 0.15
            marker.color.a = 0.9
            for start, end in (
                (back - 0.025 * approach, center),
                (left_back, left_tip),
                (right_back, right_tip),
                (left_back, right_back),
            ):
                marker.points.append(
                    Point(x=float(start[0]), y=float(start[1]), z=float(start[2]))
                )
                marker.points.append(
                    Point(x=float(end[0]), y=float(end[1]), z=float(end[2]))
                )
            marker_array.markers.append(marker)
        self.marker_pub.publish(marker_array)

    def save(self, xyz, predictions, candidates, source_msg):
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        poses = np.repeat(np.eye(4, dtype=np.float32)[None], len(candidates), axis=0)
        if candidates:
            poses[:, :3, :3] = np.stack([item[4] for item in candidates])
            poses[:, :3, 3] = np.stack([item[3] for item in candidates])
        np.savez_compressed(
            self.output_path,
            points=xyz,
            raw_predictions=predictions,
            grasp_poses=poses,
            grasp_widths=np.asarray([item[1] for item in candidates]),
            grasp_depths=np.asarray([item[2] for item in candidates]),
            grasp_scores=np.asarray([item[0] for item in candidates]),
            frame_id=np.asarray(source_msg.header.frame_id),
            stamp_sec=source_msg.header.stamp.sec,
            stamp_nanosec=source_msg.header.stamp.nanosec,
            units=np.asarray("metres"),
        )

    def cloud_callback(self, msg: PointCloud2):
        try:
            xyz = self.read_xyz(msg)
            predictions = self.predict(self.sample_points(xyz))
            candidates = self.select_predictions(predictions)
            if not candidates:
                self.get_logger().warning(
                    "No GraspNet candidates passed score/width filtering "
                    f"({len(predictions)} raw predictions)"
                )
                self.publish_poses([], msg)
                self.publish_markers([], msg)
                return

            self.publish_poses(candidates, msg)
            self.publish_markers(candidates, msg)
            self.save(xyz, predictions, candidates, msg)
            best = candidates[0]
            self.get_logger().info(
                f"GraspNet generated {len(predictions)} raw and "
                f"{len(candidates)} usable candidates; "
                f"best score={best[0]:.3f}, width={best[1]:.3f} m"
            )
        except Exception as exc:
            self.get_logger().error(f"GraspNet prediction failed: {exc}")


def main(args=None):
    rclpy.init(args=args)
    node = PredictGraspNetNode()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
