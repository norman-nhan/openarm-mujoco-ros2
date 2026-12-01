# OpenArm-Mujoco-ROS2 (development)

**Build using docker compose**
```
docker compose up --build -d
```
**Install dependencies**
```
uv pip install -r requirements.txt
```
**Download ycb dataset**
```
python download_ycb.py
```
**Run a simple test**
```
docker compose exec ros2 bash # access container shell
ros2 launch openarm_mujoco_control openarm_mujoco.launch.py # run ros2 node
```
![demo](demo_assets/demo.png)
![tf_tree](demo_assets/tf_tree.jpg)
<div><video controls src=
"https://github.com/user-attachments/assets/0fdafc19-263b-49d5-b699-9c15f4e26f42"
muted="false"></video></div>
