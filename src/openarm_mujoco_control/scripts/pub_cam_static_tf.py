#!/usr/bin/env python3
import os
from ament_index_python.packages import get_package_share_directory
import rclpy
from rclpy.node import Node
from tf2_ros import StaticTransformBroadcaster
from geometry_msgs.msg import TransformStamped

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

class CamStaticTFPublisher(Node):
    def __init__(self):
        super().__init__("cam_static_tf_publisher")
        pkg_share = get_package_share_directory("openarm_mujoco_control")
        self.declare_parameter("xml_path", os.path.join(pkg_share, "assets/scene.xml"))
        self.static_tf_broadcaster = StaticTransformBroadcaster(self)
    
        xml_path = self.get_parameter("xml_path").value
        model = mj.MjModel.from_xml_path(xml_path)
        data = mj.MjData(model)    
        mj.mj_forward(model, data)
        
        transforms = []

        self.get_logger().info(
            f"Found {model.ncam} cameras in {xml_path}"
        )

        for cam_id in range(model.ncam):

            cam_name = mj.mj_id2name(
                model,
                mj.mjtObj.mjOBJ_CAMERA,
                cam_id,
            )

            if cam_name is None:
                continue

            body_id = model.cam_bodyid[cam_id]
            cam_mode = model.cam_mode[cam_id]

            body_name = mj.mj_id2name(
                model,
                mj.mjtObj.mjOBJ_BODY,
                int(body_id),
            )

            self.get_logger().info(
                f"Camera: {cam_name}, "
                f"body: {body_name}, "
                f"body_id: {body_id}, "
                f"mode: {cam_mode}"
            )

            # Skip cameras not fixed directly to world
            if (
                body_id != 0
                or cam_mode != mj.mjtCamLight.mjCAMLIGHT_FIXED
            ):
                self.get_logger().warning(
                    f"Skipping camera {cam_name}: not fixed to world"
                )
                continue

            pos = data.cam_xpos[cam_id].copy()
            rot = data.cam_xmat[cam_id].reshape(3, 3).copy()

            # MuJoCo to ROS optical convention
            rot = rot @ np.diag([1, -1, -1])
            quat = Rotation.from_matrix(rot).as_quat()

            tf = self.create_static_tf(
                pos=pos,
                quat=quat,
                parent_frame="world",
                child_frame=cam_name,
            )

            transforms.append(tf)

            self.get_logger().info(
                f"Prepared TF: world -> {cam_name}"
            )

        if transforms:
            self.static_tf_broadcaster.sendTransform(transforms)

            self.get_logger().info(
                f"Published {len(transforms)} static transformations"
            )
        else:
            self.get_logger().error(
                "No valid static camera transformations found!"
            )

    def create_static_tf(self, pos, quat, parent_frame, child_frame):
        tf = TransformStamped()

        tf.header.stamp = self.get_clock().now().to_msg()
        tf.header.frame_id = parent_frame
        tf.child_frame_id = child_frame

        tf.transform.translation.x = float(pos[0])
        tf.transform.translation.y = float(pos[1])
        tf.transform.translation.z = float(pos[2])

        tf.transform.rotation.x = float(quat[0])
        tf.transform.rotation.y = float(quat[1])
        tf.transform.rotation.z = float(quat[2])
        tf.transform.rotation.w = float(quat[3])

        return tf

def main():
    rclpy.init()
    node = CamStaticTFPublisher()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()
    
if __name__ == "__main__":
    main()