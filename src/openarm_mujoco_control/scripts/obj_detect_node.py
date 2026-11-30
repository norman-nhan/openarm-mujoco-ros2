#!/usr/bin/env python3
from pathlib import Path

import rclpy
from rclpy.node import Node

from std_msgs.msg import Header
from sensor_msgs.msg import CameraInfo, Image, PointCloud2, PointField
from sensor_msgs_py import point_cloud2

from message_filters import Subscriber, ApproximateTimeSynchronizer
from rclpy.qos import qos_profile_sensor_data

from openarm_mujoco_control.srv import DetectObj

import cv2
from cv_bridge import CvBridge
import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree

from grounded_sam_utils import (
    load_ground_dino_model, load_mobile_sam,
    run_nms, infer_gdino, infer_sam, 
    get_sv_detections_and_labels, save_segmentation_results
)

class DetectObjNode(Node):
    def __init__(self):
        super().__init__("detect_obj_node")
        self.latest_rgb = None
        self.latest_depth = None
        self.img_h = None
        self.img_w = None
        self.fx = None
        self.fy = None
        self.cx = None
        self.cy = None
        self.depth_encoding = None

        self.gdino, self.processor = load_ground_dino_model()
        self.mbsam = load_mobile_sam()

        default_params = {
            # === realsense ===
            # "info_topic": "/camera/camera/color/camera_info",
            # "rgb_topic": "/camera/camera/color/image_raw",
            # "depth_topic": "/camera/camera/aligned_depth_to_color/image_raw",
            # === femto_bolt ===
            "info_topic": "/camera/color/camera_info",
            "rgb_topic": "/camera/color/image_raw",
            "depth_topic": "/camera/depth/image_raw",
            # Integer depth pixels from the Femto Bolt are millimetres.
            "depth_unit_m": 0.001,
            "cloud_topic": "/segmented_object_cloud",
            # === noise removal ===
            "nb_neighbors": 20,
            "std_ratio": 3.0,
            # "eps": 0.03,
            "min_points": 5,
            # === model confidence threshold ===
            "box_threshold": 0.26,
            "text_threshold": 0.26,
            'nms_threshold': 0.8,
            # save dir
            "out_dir": "/ros2_ws/test_results/mujoco"
        }
        for p,v in default_params.items():
            self.declare_parameter(p, v)

        self.bridge = CvBridge()
        self.rgb_sub = Subscriber(
            self, 
            Image, 
            str(self.get_parameter("rgb_topic").value), 
            qos_profile=qos_profile_sensor_data
        )
        self.depth_sub = Subscriber(
            self, 
            Image, 
            str(self.get_parameter("depth_topic").value), 
            qos_profile=qos_profile_sensor_data
        )
        self.sync = ApproximateTimeSynchronizer(
            [self.rgb_sub, self.depth_sub],
            queue_size=10,
            slop=0.1,
        )
        self.sync.registerCallback(self.rgbd_callback)

        self.cam_info_sub = self.create_subscription(
            CameraInfo, 
            str(self.get_parameter("info_topic").value), 
            self.cam_info_callback, 
            qos_profile=qos_profile_sensor_data
        )
        
        self.srv = self.create_service(
            DetectObj,
            "detect_obj",
            self.detect_obj_callback,
        )
        
        self.pc_pub = self.create_publisher(PointCloud2, str(self.get_parameter("cloud_topic").value), 10)
        
        # create save dir
        self.out_dir = Path(self.get_parameter("out_dir").value)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        
        self.get_logger().info("=== Initialize detect_obj_node completed! ===")

    def cam_info_callback(self, msg: CameraInfo):
        self.img_h = msg.height
        self.img_w = msg.width

        self.fx = msg.k[0]
        self.fy = msg.k[4]
        self.cx = msg.k[2]
        self.cy = msg.k[5]

    def rgbd_callback(self, rgb_msg: Image, depth_msg: Image):
        try:
            # self.get_logger().info("Debug!!")
            self.latest_rgb = self.bridge.imgmsg_to_cv2(
                rgb_msg, desired_encoding="rgb8")
            self.latest_depth = self.bridge.imgmsg_to_cv2(
                depth_msg, desired_encoding="passthrough")
            self.depth_encoding = depth_msg.encoding
            self.latest_stamp = depth_msg.header.stamp
            self.depth_frame = depth_msg.header.frame_id

        except Exception as e:
            self.get_logger().error(str(e))
    

    def detect_obj(self, caption: str):
        if not caption.endswith("."):
            caption += "."

        img = self.latest_rgb.copy()
        boxes, scores, text_labels = infer_gdino(
            model=self.gdino,
            processor=self.processor,
            image=img,
            img_h=self.img_h,
            img_w=self.img_w,
            caption=caption,
            box_threshold=float(self.get_parameter("box_threshold").value),
            text_threshold=float(self.get_parameter("text_threshold").value)
        )
        self.get_logger().info(f"Before NMS: {len(boxes)} boxes")

        if len(boxes) == 0:
            self.get_logger().warn("No objects detected.")
            return

        boxes, scores, text_labels = run_nms(
            boxes=boxes,
            scores=scores,
            text_labels=text_labels,
            threshold=float(self.get_parameter("nms_threshold").value)
        )
        self.get_logger().info(f"After NMS: {len(boxes)} boxes")

        detections, labels = get_sv_detections_and_labels(
            boxes=boxes,
            scores=scores,
            text_labels=text_labels
        )
        sam_detections = infer_sam(
            sam_predictor=self.mbsam,
            image=img,
            detections=detections
        )
        save_segmentation_results(
            image=img,
            detections=sam_detections,
            labels=labels,
            out_box_file=self.out_dir / "groundingdino_annotated_image.jpg",
            out_seg_file=self.out_dir / "grounded_mobile_sam_annotated_image.jpg",
            out_bimask_file=self.out_dir / "grounded_mobile_sam_bin_mask.jpg"
        )

        return sam_detections

    def detect_obj_callback(self, request, response): 
        if self.latest_rgb is None:
            self.get_logger().warn("No synchronized RGB-D image received yet")
            response.success = False
            return response
        
        self.get_logger().info(f"Detecting: {request.caption}")
        try:
            detections = self.detect_obj(request.caption)
            if not detections:
                response.success = False
                return response
            binary_mask = detections.mask[0].astype(bool)
            origin_xyz = self.get_segment_cloud(binary_mask)
            self.save_object_cloud(
                object_xyz=origin_xyz,
                output_path=self.out_dir / "origin_obj_cloud.ply"
            )
            # Remove noise
            filtered_xyz = self.remove_noise(
                origin_xyz,
                nb_neighbors=int(self.get_parameter("nb_neighbors").value),
                std_ratio=float(self.get_parameter("std_ratio").value),
                # eps=int(self.get_parameter("eps").value),
                min_points=int(self.get_parameter("min_points").value),
            )

            self.get_logger().info(
                f"Noise removal: {len(origin_xyz)} -> {len(filtered_xyz)} points"
            )

            if len(filtered_xyz) == 0:
                self.get_logger().warning("No valid object cluster")
                response.success = False
                return response

            self.publish_cloud(filtered_xyz)

            self.get_logger().info(
                f"Extracted {len(filtered_xyz)} valid object points"
            )
            self.save_object_cloud(
                object_xyz=filtered_xyz, 
                output_path=self.out_dir / "filtered_obj_cloud.ply"
            )
            
            response.success = True
        except Exception as e:
            self.get_logger().error(str(e))
            response.success = False
        return response


    def get_segment_cloud(self, binary_mask: np.ndarray) -> np.ndarray:
        """
        Back-project masked pixels from the aligned depth image.

        Args:
            binary_mask: HxW boolean or uint8 mask in the color-image frame.

        Returns:
            Nx3 XYZ points in metres, expressed in the color camera frame.
        """
        if self.latest_depth is None:
            raise RuntimeError("No aligned depth image received")
        if None in (self.fx, self.fy, self.cx, self.cy):
            raise RuntimeError("No color camera intrinsics received")
        if self.fx <= 0.0 or self.fy <= 0.0:
            raise RuntimeError("Invalid color camera intrinsics")

        depth = np.asarray(self.latest_depth)
        if depth.ndim != 2:
            raise RuntimeError(f"Expected a single-channel depth image, got {depth.shape}")

        mask = binary_mask.astype(bool)
        if mask.shape != depth.shape:
            mask = cv2.resize(
                mask.astype(np.uint8),
                (depth.shape[1], depth.shape[0]),
                interpolation=cv2.INTER_NEAREST,
            ).astype(bool)

        # 32FC1 depth is conventionally already in metres. Integer Orbbec
        # depth images use depth_unit_m (normally 0.001 m per pixel unit).
        if self.depth_encoding == "32FC1":
            depth_m = depth.astype(np.float32, copy=False)
        else:
            depth_m = depth.astype(np.float32) * float(self.get_parameter("depth_unit_m").value)

        valid = mask & np.isfinite(depth_m) & (depth_m > 0.0)
        rows, cols = np.nonzero(valid)
        if rows.size == 0:
            return np.empty((0, 3), dtype=np.float32)

        z = depth_m[rows, cols]
        x = (cols.astype(np.float32) - self.cx) * z / self.fx
        y = (rows.astype(np.float32) - self.cy) * z / self.fy
        return np.column_stack((x, y, z)).astype(np.float32, copy=False)

    def publish_cloud(self, xyz: np.ndarray):
        itemsize = np.dtype(np.float32).itemsize # A 32-bit float takes 4 bytes.
        
        cloud_data = np.empty(
            len(xyz),
            dtype=[
                ("x", np.float32),
                ("y", np.float32),
                ("z", np.float32),
            ],
        )

        cloud_data["x"] = xyz[:, 0]
        cloud_data["y"] = xyz[:, 1]
        cloud_data["z"] = xyz[:, 2]

        itemsize = np.dtype(np.float32).itemsize
        # The fields specify what the bytes represents. The first 4 bytes 
        # represents the x-coordinate, the next 4 the y-coordinate, etc.
        fields = [
            PointField(
                name=n,
                offset=i * itemsize,
                datatype=PointField.FLOAT32,
                count=1,
            )
            for i, n in enumerate("xyz")
        ]

        # The PointCloud2 message also has a header which specifies which 
        # coordinate frame it is represented in. 
        header = Header(
            frame_id=self.depth_frame, 
            stamp=self.latest_stamp
        )

        cloud_msg = point_cloud2.create_cloud(
            header,
            fields,
            cloud_data,
        )
        self.get_logger().info("Published segmented cloud!")
        self.pc_pub.publish(cloud_msg)

    def save_object_cloud(
        self,
        object_xyz: np.ndarray,
        output_path: str = "object_cloud.ply",
    ):
        if object_xyz.size == 0:
            self.get_logger().warning("Object cloud is empty; nothing was saved")
            return False

        object_xyz = np.asarray(object_xyz, dtype=np.float64)

        valid = (
            np.isfinite(object_xyz).all(axis=1)
            & (object_xyz[:, 2] > 0)
        )
        object_xyz = object_xyz[valid]

        if len(object_xyz) == 0:
            self.get_logger().warning("Object cloud has no valid XYZ points")
            return False

        cloud = o3d.geometry.PointCloud()
        cloud.points = o3d.utility.Vector3dVector(object_xyz)

        success = o3d.io.write_point_cloud(
            output_path,
            cloud,
            write_ascii=False,
            compressed=False,
        )

        if success:
            self.get_logger().info(
                f"Saved {len(object_xyz)} points to {output_path}"
            )
        else:
            self.get_logger().error(
                f"Failed to save point cloud to {output_path}"
            )

        return success

    def remove_noise(
        self,
        xyz: np.ndarray,
        nb_neighbors: int = 20,
        std_ratio: float = 2.0,
        # eps: float = 0.01,
        min_points: int = 10,
    ) -> np.ndarray:
        self.get_logger().info("Point cloud noise removing...")
        xyz = np.asarray(xyz, dtype=np.float32)

        if len(xyz) == 0:
            self.get_logger().warn("Receive empty cloud!")
            return xyz

        cloud = o3d.geometry.PointCloud()
        cloud.points = o3d.utility.Vector3dVector(xyz)

        # 1. Statistical outlier removal
        self.get_logger().info("Statistical outlier removal...")
        if len(cloud.points) > nb_neighbors:
            cloud, _ = cloud.remove_statistical_outlier(
                nb_neighbors=nb_neighbors,
                std_ratio=std_ratio,
            )

        if len(cloud.points) == 0:
            self.get_logger().warn("Return empty cloud after outlier removal.")
            return np.empty((0, 3), dtype=np.float32)

        # 2. DBSCAN clustering
        tree = cKDTree(cloud.points)
        distances, _ = tree.query(cloud.points, k=min_points)
        k_distances = distances[:, -1]
        eps = float(np.percentile(k_distances, 90))
        self.get_logger().info("DBSCAN clustering...")
        labels = np.asarray(
            cloud.cluster_dbscan(
                eps=eps,
                min_points=min_points,
                print_progress=False,
            )
        )

        # DBSCAN assigns -1 to noise points
        valid_labels = labels[labels >= 0]

        if len(valid_labels) == 0:
            # No valid cluster found
            self.get_logger().warn("No valid cluster found.")
            return np.empty((0, 3), dtype=np.float32)

        # 3. Find the cluster
        largest_cluster = np.bincount(valid_labels).argmax()
        indices = np.where(labels == largest_cluster)[0]
        # cluster_ids = np.unique(valid_labels)
        # nearest_cluster = min(
        #     cluster_ids,
        #     key=lambda cluster_id: np.median(
        #         np.asarray(cloud.points)[labels == cluster_id, 2]
        #     ),
        # )
        # indices = np.where(labels == nearest_cluster)[0]

        # 4. Keep only the largest cluster
        cloud = cloud.select_by_index(indices)

        return np.asarray(cloud.points, dtype=np.float32)

    
def main():
    rclpy.init()
    node = DetectObjNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()

if __name__ == "__main__":
    main()
