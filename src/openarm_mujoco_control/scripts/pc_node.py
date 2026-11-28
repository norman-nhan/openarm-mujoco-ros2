#!/usr/bin/env python3

import numpy as np

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import (
    CameraInfo, Image, PointCloud2, PointField
)
from sensor_msgs_py import point_cloud2
from std_msgs.msg import Header
from cv_bridge import CvBridge

from message_filters import Subscriber, ApproximateTimeSynchronizer
from rclpy.qos import qos_profile_sensor_data

from tf2_ros import TransformException, Buffer, TransformListener
from rclpy.time import Time
from rclpy.duration import Duration
from scipy.spatial.transform import Rotation

class MujocoPointCloudNode(Node):
    latest_rgb: np.ndarray
    latest_depth: np.ndarray
    # intr: np.ndarray
    # extr: np.ndarray

    def __init__(self):
        super().__init__("MujocoPointCloudNode", automatically_declare_parameters_from_overrides=True)
        prefix = "mujoco_plugins.mujoco_camera_plugin.env_camera"
        params = self.get_parameters_by_prefix(prefix)
        self.cam_info_topic = params["info_topic"]
        self.rgb_topic = params["image_topic"]
        self.depth_topic = params["depth_topic"]

        default_params = {
            "cloud_topic": "/env_camera/cloud",
        }
        for p,v in default_params.items():
            self.declare_parameter(p, v)

        self.cloud_topic = self.get_parameter("cloud_topic").value

        self.cam_info_sub = self.create_subscription(
            CameraInfo, str(self.cam_info_topic), self.cam_info_callback, qos_profile=qos_profile_sensor_data
        )
        self.bridge = CvBridge()
        self.rgb_sub = Subscriber(
            self, Image, self.rgb_topic, qos_profile=qos_profile_sensor_data
        )
        self.depth_sub = Subscriber(
            self, Image, self.depth_topic, qos_profile=qos_profile_sensor_data
        )
        self.sync = ApproximateTimeSynchronizer(
            [self.rgb_sub, self.depth_sub],
            queue_size=10,
            slop=0.01,
        )
        self.sync.registerCallback(self.rgbd_callback)
        self.buffer = Buffer()
        self.tf_listener = TransformListener(self.buffer, self)
        self.pc_pub = self.create_publisher(PointCloud2, str(self.cloud_topic), 10)
        timer_period = 1/30.0 # publish at 30 hz
        self.timer = self.create_timer(timer_period, self.cloud_pub_callback)
        # self.latest_rgb = None
        # self.latest_depth = None
        self.intr = None
        self.extr = None
        self.img_h = int()
        self.img_w = int()
        self.cam_frame = str()
        self.latest_stamp = None

        self.get_logger().info("Initialized mujoco_cloud_publisher")
        
    def cam_info_callback(self, msg: CameraInfo):
        self.img_h = msg.height
        self.img_w = msg.width
        self.intr = np.array(msg.k).reshape(3, 3)
        self.cam_frame = msg.header.frame_id
        self.extr = self.get_cam_extr()
    
    def get_cam_extr(self):
        try:
            transform = self.buffer.lookup_transform(
                "world",
                str(self.cam_frame),
                Time(),
                timeout=Duration(seconds=1)
            )
            t = transform.transform.translation
            q = transform.transform.rotation # xyzw
            T = np.eye(4)
            T[:3, :3] = Rotation.from_quat(
                [q.x, q.y, q.z, q.w]
            ).as_matrix()
            T[:3, 3] = [t.x, t.y, t.z]
            return T
        except TransformException as e:
            self.get_logger().warning(str(e))
        
    def rgbd_callback(self, rgb_msg: Image, depth_msg: Image):
        try:
            self.latest_rgb = self.bridge.imgmsg_to_cv2(
                rgb_msg, desired_encoding="rgb8")
            self.latest_depth = self.bridge.imgmsg_to_cv2(
                depth_msg, desired_encoding="passthrough")
            self.latest_stamp = depth_msg.header.stamp

        except Exception as e:
            self.get_logger().error(str(e))    
    
    def rgbd_to_pointcloud(self, depth_trunc: float = 20.0):
        cc, rr = np.meshgrid(np.arange(self.img_w), np.arange(self.img_h), sparse=True)
        valid = (self.latest_depth > 0) & (self.latest_depth < depth_trunc)
        z = np.where(valid, self.latest_depth, np.nan)
        x = np.where(valid, z * (cc - self.intr[0, 2]) / self.intr[0, 0], 0)
        y = np.where(valid, z * (rr - self.intr[1, 2]) / self.intr[1, 1], 0)
        xyz = np.vstack([e.flatten() for e in [x, y, z]]).T
        color = self.latest_rgb.transpose([2, 0, 1]).reshape((3, -1)).T / 255.0
        mask = np.isnan(xyz[:, 2])
        xyz = xyz[~mask]
        color = color[~mask]
        xyz_t = xyz @ self.extr[:3, :3].T + self.extr[:3, 3]
        xyzrgb = np.hstack([xyz_t[:, :3], color]) # xyz + rgb
        return xyzrgb
    
    def cloud_pub_callback(self):
        # Check whether all necessary data is available
        if (
            self.latest_rgb is None
            or self.latest_depth is None
            or self.latest_stamp is None
            or self.intr is None
            or self.cam_frame is None
        ):
            return

        # In a PointCloud2 message, the point cloud is stored as an byte 
        # array. In order to unpack it, we also include some parameters 
        # which desribes the size of each individual point.
        itemsize = np.dtype(np.float32).itemsize # A 32-bit float takes 4 bytes.
        xyzrgb = self.rgbd_to_pointcloud(depth_trunc=20.0)
        points = xyzrgb[:, :3].astype(np.float32)
        colors = np.clip(
            xyzrgb[:, 3:] * 255.0,
            0,
            255,
        ).astype(np.uint32)
        # Pack RGB channels into uint32
        rgb = (
            (colors[:, 0] << 16)
            | (colors[:, 1] << 8)
            | colors[:, 2]
        )

        cloud_data = np.empty(
            len(points),
            dtype=[
                ("x", np.float32),
                ("y", np.float32),
                ("z", np.float32),
                ("rgb", np.uint32),
            ],
        )

        cloud_data["x"] = points[:, 0]
        cloud_data["y"] = points[:, 1]
        cloud_data["z"] = points[:, 2]
        cloud_data["rgb"] = rgb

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

        fields.append(
            PointField(
                name="rgb",
                offset=3 * itemsize,
                datatype=PointField.UINT32,
                count=1,
            )
        )
        # The PointCloud2 message also has a header which specifies which 
        # coordinate frame it is represented in. 
        header = Header(
            frame_id="world", 
            stamp=self.latest_stamp
        )

        cloud_msg = point_cloud2.create_cloud(
            header,
            fields,
            cloud_data,
        )
        self.pc_pub.publish(cloud_msg)


def main():
    rclpy.init()
    node = MujocoPointCloudNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()