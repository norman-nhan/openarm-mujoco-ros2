#!/usr/bin/env python3
import numpy as np

import rclpy
from rclpy.node import Node
from rclpy.task import Future

from geometry_msgs.msg import Pose
from shape_msgs.msg import SolidPrimitive
from moveit_msgs.msg import CollisionObject, PlanningScene
from moveit_msgs.srv import ApplyPlanningScene

class CollisionObjPublisher(Node):
    def __init__(self):
        super().__init__("moveit_planning_scene_publisher")

        self.client = self.create_client(
            ApplyPlanningScene,
            "/apply_planning_scene",
        )

        while not self.client.wait_for_service(timeout_sec=1.0):
            self.get_logger().info("Waiting for MoveIt planning scene...")

        table = CollisionObject()
        table.header.frame_id = "world"
        table.id = "mujoco_table"
        table.operation = CollisionObject.ADD

        box = SolidPrimitive()
        box.type = SolidPrimitive.BOX
        # mujoco_dims = [0.40, 0.45, 0.025]
        # ros2_dims = 2*np.array(mujoco_dims)
        # box.dimensions = ros2_dims.tolist()
        box.dimensions = [0.25, 0.9, 0.01]
        pose = Pose()
        # pose.position.x = 0.5
        # pose.position.y = 0.0
        # pose.position.z = 0.375
        # pose.orientation.w = 1.0
        pos = pose.position 
        pos.x = 0.27
        pos.y = 0.0
        pos.z = 0.14
        quat = pose.orientation
        quat.w = 1.0

        table.primitives.append(box)
        table.primitive_poses.append(pose)

        scene = PlanningScene()
        scene.is_diff = True
        scene.world.collision_objects.append(table)

        request = ApplyPlanningScene.Request()
        request.scene = scene

        future = self.client.call_async(request)
        # if future.done(): # check the result immediately doesn't wait for it. better to be used in a callback
        future.add_done_callback(self.res_complete_callback) # wait for it to be done and call callback

    def res_complete_callback(self, future: Future):
        try:
            response = future.result()
            self.get_logger().info(
                f"Table registered: {response.success}"
            )
        except Exception as exc:
            self.get_logger().error(str(exc))

def main():
    rclpy.init()
    node = CollisionObjPublisher()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()

if __name__ == "__main__":
    main()