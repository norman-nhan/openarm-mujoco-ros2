# OpenArm-Mujoco-ROS2 (development)
## Install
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
## Run on real OpenArm
1. Access container shell
```
docker compose exec ros2 bash # access container shell
```
2. Launch all necessary nodes
```
ros2 launch openarm_mujoco_control openarm_real.launch.py # run ros2 node
```
3. Call object detection service and grasp object
```
ros2 service call /detect_obj openarm_mujoco_control/srv/DetectObj "caption: knife"
```
- Change `caption` to the object that you want to detect.

<div><video controls src=
"https://github.com/user-attachments/assets/0fdafc19-263b-49d5-b699-9c15f4e26f42"
muted="false"></video></div>

**TF TREE FROM REAL OPENARM DEMO**
![tf_tree_real](demo_assets/tf_tree.jpg)

**ROSGRAP FROM REAL OPENARM DEMO**
![rosgrasph_real](demo_assets/rosgraph.png)

## Run on Mujoco OpenArm
**Run a simple test**
```
docker compose exec ros2 bash # access container shell
ros2 launch openarm_mujoco_control openarm_mujoco.launch.py # run ros2 node
```
![mujoco_demo](demo_assets/demo.png)
