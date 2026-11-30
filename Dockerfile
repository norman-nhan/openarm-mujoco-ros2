FROM kakeru58/openarm-ros2:dev-20260309

ENV DEBIAN_FRONTEND=noninteractive
ENV ROS_DISTRO=humble

WORKDIR /ros2_ws

# optional to fix cannot use apt update 2026/11/30
RUN sed -i \
    -e 's|http://archive.ubuntu.com/ubuntu|https://ftp.udx.icscoe.jp/Linux/ubuntu|g' \
    -e 's|http://security.ubuntu.com/ubuntu|https://ftp.udx.icscoe.jp/Linux/ubuntu|g' \
    /etc/apt/sources.list

RUN apt update 
RUN apt install -y --no-install-recommends \
    software-properties-common \
    ca-certificates \
    gnupg 
RUN add-apt-repository -y ppa:openarm/main \
    && apt update
RUN apt install -y --no-install-recommends \
    build-essential \
    cmake \
    ninja-build \
    git \
    wget \
    usbutils \
    libopenarm-can-dev \
    libcli11-dev \
    openarm-can-utils \
    libdw-dev \
    libssl-dev \
    libgl1 \
    libgoogle-glog-dev \
    libgflags-dev \
    nlohmann-json3-dev \
    mesa-utils
RUN apt install -y --no-install-recommends \
    ros-${ROS_DISTRO}-xacro \
    ros-${ROS_DISTRO}-moveit \
    ros-${ROS_DISTRO}-mujoco-ros2-control \
    ros-${ROS_DISTRO}-realsense2-camera \
    ros-${ROS_DISTRO}-realsense2-camera-msgs \
    ros-${ROS_DISTRO}-realsense2-description \
    ros-${ROS_DISTRO}-image-transport \
    ros-${ROS_DISTRO}-image-transport-plugins \
    ros-${ROS_DISTRO}-compressed-image-transport \
    ros-${ROS_DISTRO}-image-publisher \
    ros-${ROS_DISTRO}-camera-info-manager \
    ros-${ROS_DISTRO}-diagnostic-updater \
    ros-${ROS_DISTRO}-diagnostic-msgs \
    ros-${ROS_DISTRO}-statistics-msgs \
    ros-${ROS_DISTRO}-backward-ros \
    ros-${ROS_DISTRO}-orbbec-camera \
    ros-${ROS_DISTRO}-orbbec-description
RUN rm -rf /var/lib/apt/lists/*