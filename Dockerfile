FROM kakeru58/openarm-ros2:dev-20260309
WORKDIR /ros2_ws
ENV ROS_DISTRO=humble
RUN apt update && add-apt-repository -y ppa:openarm/main
RUN apt update && apt install -y \
    ros-humble-xacro \
    ros-humble-mujoco-ros2-control \
    software-properties-common \
    libopenarm-can-dev \
    openarm-can-utils \
    libcli11-dev \
    ros-humble-realsense2-camera \
    ros-humble-realsense2-camera-msgs \
    ros-humble-realsense2-description \
    ros-humble-librealsense2* \
    sudo apt install libgflags-dev nlohmann-json3-dev \
    ros-$ROS_DISTRO-image-transport ros-${ROS_DISTRO}-image-transport-plugins ros-${ROS_DISTRO}-compressed-image-transport \
    ros-$ROS_DISTRO-image-publisher ros-$ROS_DISTRO-camera-info-manager \
    ros-$ROS_DISTRO-diagnostic-updater ros-$ROS_DISTRO-diagnostic-msgs ros-$ROS_DISTRO-statistics-msgs ros-$ROS_DISTRO-xacro \
    ros-$ROS_DISTRO-backward-ros libdw-dev libssl-dev mesa-utils libgl1 libgoogle-glog-dev \
    ros-${ROS_DISTRO}-orbbec-camera ros-${ROS_DISTRO}-orbbec-description \
    wget usbutils
RUN apt autoremove -y