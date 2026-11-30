#!/usr/bin/env python3
import os
import traceback
from pathlib import Path

import numpy as np
import open3d as o3d
import matplotlib.pyplot as plt
from matplotlib import colormaps

import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import PointCloud2, PointField
from sensor_msgs_py import point_cloud2
from ament_index_python.packages import get_package_share_directory

from affordance_model import DualEncoderHumanAffordanceCVAE

class DetectAffordanceNode(Node):
    """Predict per-point human affordance from segmented object clouds."""
    def __init__(self):
        super().__init__("detect_affordance_node")
        pkg_share = get_package_share_directory("openarm_mujoco_control")
        default_params = {
            "input_topic": "/segmented_object_cloud",
            "output_topic": "/human_affordance_cloud",
            "checkpoint": os.path.join(pkg_share, "affordance_model/checkpoints/dual_encoder_cvae.pt"),
            "num_points": 2048,
            "device": "cuda",
            "out_dir": "/ros2_ws/test_results/mujoco",
        }
        for p,v in default_params.items():
            self.declare_parameter(p, v)
        
        input_topic = self.get_parameter("input_topic").value
        output_topic = self.get_parameter("output_topic").value
        checkpoint = Path(self.get_parameter("checkpoint").value)
        self.input_num_points = int(self.get_parameter("num_points").value)

        if self.input_num_points <= 0:
            raise ValueError("num_points must be positive")
        if not checkpoint.is_file():
            raise FileNotFoundError(f"Affordance checkpoint not found: {checkpoint}")

        self.get_logger().info(f"Loading affordance checkpoint: {checkpoint}")
        self.model = DualEncoderHumanAffordanceCVAE.from_checkpoint(
            checkpoint,
            device=self.get_parameter("device").value,
        )

        self.publisher = self.create_publisher(
            PointCloud2,
            output_topic,
            qos_profile_sensor_data,
        )
        self.subscription = self.create_subscription(
            PointCloud2,
            input_topic,
            self.cloud_callback,
            qos_profile_sensor_data,
        )
        # create out_dir
        self.out_dir = Path(self.get_parameter("out_dir").value)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        
        self.get_logger().info(
            f"DetectAffordanceNode ready: {input_topic} -> {output_topic}"
        )

    def cloud_callback(self, msg: PointCloud2):
        try:
            xyz = point_cloud2.read_points_numpy(
                msg,
                field_names=["x", "y", "z"],
                skip_nans=True,
            )

            xyz = np.asarray(xyz, dtype=np.float32).reshape(-1, 3)
            xyz = xyz[np.isfinite(xyz).all(axis=1)]

            if len(xyz) == 0:
                self.get_logger().warning(
                    "Received an empty segmented cloud"
                )
                return

            # Sample points
            sampled_xyz = self.sample_points(
                xyz,
                self.input_num_points,
            )

            # Predict affordance
            affordance = self.model.predict(
                sampled_xyz,
                deterministic=True,
                normalize=True,
            ).astype(np.float32).reshape(-1)
            
            # Create and publish PointCloud2 FIRST
            output = self.make_affordance_cloud(
                msg,
                sampled_xyz,
                affordance,
            )

            self.publisher.publish(output)

            self.get_logger().info(
                f"Published {len(sampled_xyz)} affordance points "
                f"(min={affordance.min():.3f}, "
                f"max={affordance.max():.3f})"
            )

        except Exception:
            self.get_logger().error(traceback.format_exc())
            return

        # Save visualization independently
        try:
            self.save_affordance_cloud(
                sampled_xyz,
                affordance,
                output_path=self.out_dir / "affordance_pred.ply",
            )

            plt.hist(affordance, bins=50)
            plt.xlabel("Affordance score")
            plt.ylabel("Number of points")
            plt.title("Predicted affordance distribution")
            plt.savefig(self.out_dir / "pred_affordance_distribution.png")
            plt.close()

        except Exception:
            self.get_logger().error(traceback.format_exc())

    @staticmethod
    def sample_points(xyz: np.ndarray, num_points: int) -> np.ndarray:
        """Use FPS for dense clouds and deterministic repetition for sparse ones."""
        count = xyz.shape[0]
        if count > num_points:
            cloud = o3d.geometry.PointCloud()
            cloud.points = o3d.utility.Vector3dVector(xyz.astype(np.float64))
            sampled = cloud.farthest_point_down_sample(num_points)
            return np.asarray(sampled.points, dtype=np.float32)
        if count < num_points:
            indices = np.resize(np.arange(count, dtype=np.int64), num_points)
            return xyz[indices].astype(np.float32, copy=False)
        return xyz.astype(np.float32, copy=False)

    @staticmethod
    def make_affordance_cloud(
        source_msg: PointCloud2,
        xyz: np.ndarray,
        affordance: np.ndarray,
    ) -> PointCloud2:

        xyz = np.asarray(xyz, dtype=np.float32)
        affordance = np.asarray(
            affordance, dtype=np.float32
        ).reshape(-1)

        if len(xyz) != len(affordance):
            raise ValueError("XYZ and affordance size mismatch")

        # Normalize affordance ONLY for visualization
        min_score = affordance.min()
        max_score = affordance.max()

        scores = (
            (affordance - min_score)
            / max(max_score - min_score, 1e-8)
        )

        # Generate Turbo RGB colors
        colors = colormaps["turbo"](scores)[:, :3]
        colors = np.round(colors * 255).astype(np.uint32)

        # Pack RGB into 32 bits
        packed_rgb = (
            (colors[:, 0] << 16)
            | (colors[:, 1] << 8)
            | colors[:, 2]
        )

        fields = [
            PointField(
                name="x", offset=0,
                datatype=PointField.FLOAT32, count=1
            ),
            PointField(
                name="y", offset=4,
                datatype=PointField.FLOAT32, count=1
            ),
            PointField(
                name="z", offset=8,
                datatype=PointField.FLOAT32, count=1
            ),
            PointField(
                name="rgb", offset=12,
                datatype=PointField.FLOAT32, count=1
            ),
            PointField(
                name="affordance", offset=16,
                datatype=PointField.FLOAT32, count=1
            ),
        ]

        # Create a structured array matching PointFields
        cloud_data = np.empty(
            len(xyz),
            dtype=point_cloud2.dtype_from_fields(fields)
        )

        cloud_data["x"] = xyz[:, 0]
        cloud_data["y"] = xyz[:, 1]
        cloud_data["z"] = xyz[:, 2]

        cloud_data["rgb"] = packed_rgb.view(np.float32)

        # Preserve original affordance values
        cloud_data["affordance"] = affordance

        return point_cloud2.create_cloud(
            source_msg.header,
            fields,
            cloud_data,
        )


    @staticmethod
    def save_affordance_cloud(
        xyz: np.ndarray,
        affordance: np.ndarray,
        output_path: str,
    ):
        xyz = np.asarray(xyz, dtype=np.float32)
        affordance = np.asarray(
            affordance, dtype=np.float32
        ).reshape(-1, 1)

        if len(xyz) != len(affordance):
            raise ValueError("XYZ and affordance size mismatch")

        # Normalize ONLY for visualization
        min_score = affordance.min()
        max_score = affordance.max()

        scores = (
            (affordance - min_score)
            / max(max_score - min_score, 1e-8)
        )

        # Generate RGB colors using Turbo colormap
        colors = colormaps["turbo"](
            scores.reshape(-1)
        )[:, :3]

        # Explicitly convert RGB to uint8 [0, 255]
        colors = np.round(colors * 255).astype(np.uint8)

        # Create tensor-based point cloud
        cloud = o3d.t.geometry.PointCloud()

        cloud.point.positions = o3d.core.Tensor(xyz)
        cloud.point.colors = o3d.core.Tensor(colors)

        # Preserve ORIGINAL affordance scores
        cloud.point.affordance = o3d.core.Tensor(affordance)

        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        success = o3d.t.io.write_point_cloud(
            str(output_path),
            cloud,
            write_ascii=False,
        )

        if not success:
            raise IOError(
                f"Failed to save point cloud: {output_path}"
            )
def main(args=None):
    rclpy.init(args=args)
    node = DetectAffordanceNode()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
