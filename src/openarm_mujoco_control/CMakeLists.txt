cmake_minimum_required(VERSION 3.8)
project(openarm_mujoco_control)

find_package(ament_cmake REQUIRED)
find_package(ament_cmake_python REQUIRED)
find_package(rosidl_default_generators REQUIRED)

rosidl_generate_interfaces(${PROJECT_NAME}
  "srv/DetectObj.srv"
)

ament_export_dependencies(rosidl_default_runtime)
ament_python_install_package(affordance_model)

install(DIRECTORY config launch urdf affordance_model
  DESTINATION share/${PROJECT_NAME}
)
install(PROGRAMS 
  scripts/register_collision_obj.py
  scripts/pc_node.py
  scripts/obj_detect_node.py
  scripts/detect_affordance_node.py
  scripts/predict_grasp_node.py
  scripts/predict_graspnet_node.py
  scripts/pub_cam_static_tf.py
  scripts/exec_grasp.py
  scripts/predict_graspnet_node.py
  DESTINATION lib/${PROJECT_NAME}
)

ament_package()
