// Copyright 2025-2026 Enactic, Inc.
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <cmath>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include <kdl/chaindynparam.hpp>
#include <kdl/jntarray.hpp>
#include <kdl/tree.hpp>
#include <kdl_parser/kdl_parser.hpp>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/joint_state.hpp>
#include <std_msgs/msg/float64_multi_array.hpp>
#include <urdf/model.h>

class GravityCompensationNode : public rclcpp::Node {
 public:
  GravityCompensationNode() : Node("gravity_compensation") {
    const auto robot_description =
        declare_parameter<std::string>("robot_description", "");
    const auto root_link =
        declare_parameter<std::string>("root_link", "openarm_body_link0");
    const auto tip_link = declare_parameter<std::string>("tip_link", "");
    command_topic_ = declare_parameter<std::string>(
        "command_topic", "gravity_compensation_controller/commands");
    torque_scale_ = declare_parameter<double>("torque_scale", 1.0);
    max_abs_torque_ = declare_parameter<double>("max_abs_torque", 40.0);
    const auto gravity = declare_parameter<std::vector<double>>(
        "gravity", {0.0, 0.0, -9.81});

    if (robot_description.empty()) {
      throw std::runtime_error("robot_description parameter is empty");
    }
    if (tip_link.empty()) {
      throw std::runtime_error("tip_link parameter is empty");
    }
    if (gravity.size() != 3) {
      throw std::runtime_error("gravity must contain exactly three values");
    }
    if (!std::isfinite(torque_scale_) || torque_scale_ < 0.0) {
      throw std::runtime_error("torque_scale must be finite and non-negative");
    }
    if (!std::isfinite(max_abs_torque_) || max_abs_torque_ <= 0.0) {
      throw std::runtime_error("max_abs_torque must be finite and positive");
    }

    urdf::Model model;
    if (!model.initString(robot_description)) {
      throw std::runtime_error("failed to parse robot_description URDF");
    }
    KDL::Tree tree;
    if (!kdl_parser::treeFromUrdfModel(model, tree)) {
      throw std::runtime_error("failed to construct KDL tree from URDF");
    }
    if (!tree.getChain(root_link, tip_link, chain_)) {
      throw std::runtime_error("no KDL chain from " + root_link + " to " +
                               tip_link);
    }

    for (const auto& segment : chain_.segments) {
      const auto& joint = segment.getJoint();
      if (joint.getType() != KDL::Joint::None) {
        joint_names_.push_back(joint.getName());
      }
    }
    if (joint_names_.empty()) {
      throw std::runtime_error("KDL chain contains no actuated joints");
    }

    dynamics_ = std::make_unique<KDL::ChainDynParam>(
        chain_, KDL::Vector(gravity[0], gravity[1], gravity[2]));
    positions_.resize(chain_.getNrOfJoints());
    gravity_torques_.resize(chain_.getNrOfJoints());

    command_pub_ = create_publisher<std_msgs::msg::Float64MultiArray>(
        command_topic_, rclcpp::SystemDefaultsQoS());
    joint_state_sub_ = create_subscription<sensor_msgs::msg::JointState>(
        "/joint_states", rclcpp::SensorDataQoS(),
        std::bind(&GravityCompensationNode::joint_state_callback, this,
                  std::placeholders::_1));

    RCLCPP_INFO(get_logger(),
                "Gravity feed-forward ready: %s -> %s, %zu joints, topic %s",
                root_link.c_str(), tip_link.c_str(), joint_names_.size(),
                command_topic_.c_str());
  }

 private:
  void joint_state_callback(const sensor_msgs::msg::JointState::SharedPtr msg) {
    std::unordered_map<std::string, double> state;
    const auto count = std::min(msg->name.size(), msg->position.size());
    for (size_t i = 0; i < count; ++i) {
      state.emplace(msg->name[i], msg->position[i]);
    }

    for (size_t i = 0; i < joint_names_.size(); ++i) {
      const auto position = state.find(joint_names_[i]);
      if (position == state.end() || !std::isfinite(position->second)) {
        RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 2000,
                             "Waiting for valid joint state '%s'",
                             joint_names_[i].c_str());
        return;
      }
      positions_(i) = position->second;
    }

    const int result = dynamics_->JntToGravity(positions_, gravity_torques_);
    if (result < 0) {
      RCLCPP_ERROR_THROTTLE(get_logger(), *get_clock(), 2000,
                            "KDL JntToGravity failed with code %d", result);
      return;
    }

    std_msgs::msg::Float64MultiArray command;
    command.data.reserve(joint_names_.size());
    for (size_t i = 0; i < joint_names_.size(); ++i) {
      const double torque = std::clamp(torque_scale_ * gravity_torques_(i),
                                       -max_abs_torque_, max_abs_torque_);
      command.data.push_back(torque);
    }
    command_pub_->publish(std::move(command));
  }

  KDL::Chain chain_;
  std::unique_ptr<KDL::ChainDynParam> dynamics_;
  KDL::JntArray positions_;
  KDL::JntArray gravity_torques_;
  std::vector<std::string> joint_names_;
  std::string command_topic_;
  double torque_scale_{1.0};
  double max_abs_torque_{40.0};
  rclcpp::Publisher<std_msgs::msg::Float64MultiArray>::SharedPtr command_pub_;
  rclcpp::Subscription<sensor_msgs::msg::JointState>::SharedPtr joint_state_sub_;
};

int main(int argc, char** argv) {
  rclcpp::init(argc, argv);
  try {
    rclcpp::spin(std::make_shared<GravityCompensationNode>());
  } catch (const std::exception& error) {
    RCLCPP_FATAL(rclcpp::get_logger("gravity_compensation"), "%s",
                 error.what());
    rclcpp::shutdown();
    return 1;
  }
  rclcpp::shutdown();
  return 0;
}
