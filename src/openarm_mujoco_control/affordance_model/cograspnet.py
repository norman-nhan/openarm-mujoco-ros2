"""PointNet++ multi-proposal grasp network conditioned on human affordance."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from affordance_model.pointnet2_encoder import PointNet2Encoder
from affordance_model.pointnet2_utils import farthest_point_sample, index_points


def _safe_normalize(vector: torch.Tensor, fallback: torch.Tensor) -> torch.Tensor:
    norm = torch.linalg.vector_norm(vector, dim=-1, keepdim=True)
    normalized = vector / norm.clamp_min(1e-8)
    fallback = fallback.to(device=vector.device, dtype=vector.dtype)
    return torch.where((norm > 1e-7).expand_as(vector), normalized, fallback)


def rotation_6d_to_matrix(rotation_6d: torch.Tensor) -> torch.Tensor:
    """Convert the continuous 6D representation to a proper rotation matrix."""
    if rotation_6d.shape[-1] != 6:
        raise ValueError("rotation_6d must end in six values")
    first_raw, second_raw = rotation_6d[..., :3], rotation_6d[..., 3:]
    first = _safe_normalize(first_raw, first_raw.new_tensor([1.0, 0.0, 0.0]))
    second_orthogonal = second_raw - (first * second_raw).sum(-1, keepdim=True) * first
    basis = F.one_hot(first.abs().argmin(dim=-1), num_classes=3).to(first)
    fallback_second = torch.cross(basis, first, dim=-1)
    second = _safe_normalize(second_orthogonal, fallback_second)
    third = _safe_normalize(
        torch.cross(first, second, dim=-1),
        first_raw.new_tensor([0.0, 0.0, 1.0]),
    )
    second = torch.cross(third, first, dim=-1)
    return torch.stack((first, second, third), dim=-1)


class CoGraspNet(nn.Module):
    """Generate parallel-jaw OpenArm TCP poses from XYZ and human affordance.

    XYZ is normalized only inside the encoder. Returned translations and widths
    remain in the input point cloud's metric frame.
    """

    def __init__(
        self,
        num_anchors: int = 64,
        grasps_per_anchor: int = 4,
        proposal_dim: int = 256,
        mode_embedding_dim: int = 32,
        max_offset_scale: float = 2.0,
        gripper_min_width: float = 0.0,
        gripper_max_width: float = 0.0824776,
        pointnet: dict | None = None,
    ) -> None:
        super().__init__()
        if num_anchors < 1 or grasps_per_anchor < 1:
            raise ValueError("num_anchors and grasps_per_anchor must be positive")
        if not 0 <= gripper_min_width < gripper_max_width:
            raise ValueError("invalid gripper width limits")
        self.num_anchors = int(num_anchors)
        self.grasps_per_anchor = int(grasps_per_anchor)
        self.max_offset_scale = float(max_offset_scale)
        self.gripper_min_width = float(gripper_min_width)
        self.gripper_max_width = float(gripper_max_width)
        self.pointnet_config = dict(pointnet or {})
        self.encoder = PointNet2Encoder(
            input_feature_dim=3,
            deterministic_fps=True,
            **self.pointnet_config,
        )
        local_dim = self.encoder.local_feature_dim
        global_dim = self.encoder.global_feature_dim
        fusion_dim = local_dim * 2 + global_dim + 4
        self.anchor_fusion = nn.Sequential(
            nn.Linear(fusion_dim, proposal_dim),
            nn.LayerNorm(proposal_dim),
            nn.SiLU(),
            nn.Linear(proposal_dim, proposal_dim),
            nn.LayerNorm(proposal_dim),
            nn.SiLU(),
        )
        self.mode_embedding = nn.Embedding(grasps_per_anchor, mode_embedding_dim)
        self.proposal_head = nn.Sequential(
            nn.Linear(proposal_dim + mode_embedding_dim, proposal_dim),
            nn.SiLU(),
            nn.Linear(proposal_dim, 10),
        )
        self.model_kwargs = {
            "num_anchors": num_anchors,
            "grasps_per_anchor": grasps_per_anchor,
            "proposal_dim": proposal_dim,
            "mode_embedding_dim": mode_embedding_dim,
            "max_offset_scale": max_offset_scale,
            "gripper_min_width": gripper_min_width,
            "gripper_max_width": gripper_max_width,
            "pointnet": self.pointnet_config,
        }

    @property
    def num_grasps(self) -> int:
        return self.num_anchors * self.grasps_per_anchor

    @staticmethod
    def normalize_points(points: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        center = points.mean(dim=1, keepdim=True)
        scale = torch.linalg.vector_norm(points - center, dim=-1).amax(dim=1, keepdim=True)
        scale = scale.clamp_min(1e-6)
        return (points - center) / scale.unsqueeze(-1), center, scale

    def forward(self, points: torch.Tensor, affordance: torch.Tensor) -> dict[str, torch.Tensor]:
        if points.ndim != 3 or points.shape[-1] != 3:
            raise ValueError("points must have shape [B,N,3]")
        if affordance.ndim == 3 and affordance.shape[-1] == 1:
            affordance = affordance[..., 0]
        if affordance.shape != points.shape[:2]:
            raise ValueError("affordance must have shape [B,N] or [B,N,1]")
        if points.shape[1] < self.num_anchors:
            raise ValueError("point count must be at least num_anchors")

        normalized, center, scale = self.normalize_points(points)
        global_features, local_features = self.encoder(normalized.transpose(1, 2).contiguous())
        local_features = local_features.transpose(1, 2).contiguous()
        anchor_indices = farthest_point_sample(normalized, self.num_anchors, deterministic=True)
        anchor_xyz = index_points(normalized, anchor_indices)
        anchor_local = index_points(local_features, anchor_indices)
        anchor_affordance = torch.gather(affordance, 1, anchor_indices).unsqueeze(-1)

        human_weights = affordance.clamp(0.0, 1.0)
        human_weights = human_weights / human_weights.sum(dim=1, keepdim=True).clamp_min(1e-6)
        human_context = (local_features * human_weights.unsqueeze(-1)).sum(dim=1)
        human_context = human_context.unsqueeze(1).expand(-1, self.num_anchors, -1)
        global_context = global_features.unsqueeze(1).expand(-1, self.num_anchors, -1)
        fused = self.anchor_fusion(torch.cat(
            (anchor_local, global_context, human_context, anchor_affordance, anchor_xyz), dim=-1
        ))

        modes = self.mode_embedding.weight.view(1, 1, self.grasps_per_anchor, -1)
        modes = modes.expand(len(points), self.num_anchors, -1, -1)
        proposals = self.proposal_head(torch.cat(
            (fused.unsqueeze(2).expand(-1, -1, self.grasps_per_anchor, -1), modes), dim=-1
        ))
        offsets = torch.tanh(proposals[..., :3]) * self.max_offset_scale
        translation = (anchor_xyz.unsqueeze(2) + offsets) * scale[:, :, None, None] + center[:, :, None, :]
        rotation = rotation_6d_to_matrix(proposals[..., 3:9])
        width = self.gripper_min_width + (
            self.gripper_max_width - self.gripper_min_width
        ) * torch.sigmoid(proposals[..., 9])

        batch_size = len(points)
        translation = translation.reshape(batch_size, self.num_grasps, 3)
        rotation = rotation.reshape(batch_size, self.num_grasps, 3, 3)
        width = width.reshape(batch_size, self.num_grasps)
        poses = torch.eye(4, device=points.device, dtype=points.dtype).view(1, 1, 4, 4)
        poses = poses.expand(batch_size, self.num_grasps, -1, -1).clone()
        poses[..., :3, :3] = rotation
        poses[..., :3, 3] = translation
        return {
            "grasp_poses": poses,
            "grasp_widths": width,
            "anchor_indices": anchor_indices,
            "cloud_center": center[:, 0],
            "cloud_scale": scale[:, 0],
        }
