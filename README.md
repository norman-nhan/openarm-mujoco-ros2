# OpenArm-Mujoco-ROS2 (development)

**Build using docker compose**
```
docker compose up --build -d
```

**Run a simple test**
```
docker compose exec ros2 bash # access container shell
ros2 launch openarm_mujoco_control openarm_mujoco.launch.py # run ros2 node
```
![demo](images/demo.png)
