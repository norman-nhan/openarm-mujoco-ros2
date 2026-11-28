
import torch
import torch.nn as nn
from .pointnet2_utils import PointNetSetAbstraction, PointNetFeaturePropagation


class PointNet2Encoder(nn.Module):
    def __init__(
        self,
        normal_channel=False,
        input_feature_dim=None,
        deterministic_fps=False,
        sa_npoints=(512, 128),
        sa_radii=(0.2, 0.4),
        sa_nsamples=(32, 64),
        sa_mlps=((64, 64, 128), (128, 128, 256), (256, 512, 1024)),
        fp_mlps=((256, 256), (256, 128), (128, 128, 128)),
    ):
        super().__init__()

        if input_feature_dim is None:
            input_feature_dim = 6 if normal_channel else 3
        if input_feature_dim < 3:
            raise ValueError("input_feature_dim must include at least xyz")
        additional_channel = input_feature_dim - 3
        self.normal_channel = normal_channel
        self.input_feature_dim = input_feature_dim
        self.global_feature_dim = sa_mlps[2][-1]
        self.local_feature_dim = fp_mlps[2][-1]

        # Set Abstraction layers
        self.sa1 = PointNetSetAbstraction(
            npoint=sa_npoints[0], radius=sa_radii[0], nsample=sa_nsamples[0],
            in_channel=3 + input_feature_dim,
            mlp=sa_mlps[0], group_all=False, deterministic_fps=deterministic_fps
        )
        self.sa2 = PointNetSetAbstraction(
            npoint=sa_npoints[1], radius=sa_radii[1], nsample=sa_nsamples[1],
            in_channel=sa_mlps[0][-1] + 3,
            mlp=sa_mlps[1], group_all=False, deterministic_fps=deterministic_fps
        )
        self.sa3 = PointNetSetAbstraction(
            npoint=None, radius=None, nsample=None,
            in_channel=sa_mlps[1][-1] + 3,
            mlp=sa_mlps[2], group_all=True
        )

        # Feature Propagation layers
        self.fp3 = PointNetFeaturePropagation(
            in_channel=sa_mlps[1][-1] + sa_mlps[2][-1], mlp=fp_mlps[0]
        )
        self.fp2 = PointNetFeaturePropagation(
            in_channel=sa_mlps[0][-1] + fp_mlps[0][-1], mlp=fp_mlps[1]
        )
        self.fp1 = PointNetFeaturePropagation(
            in_channel=fp_mlps[1][-1] + 3 + input_feature_dim,
            mlp=fp_mlps[2]
        )

    def forward(self, xyz):
        # Input: [B, C, N], with xyz in the first three channels.
        if xyz.ndim != 3 or xyz.shape[1] != self.input_feature_dim:
            raise ValueError(
                f"Expected [B, {self.input_feature_dim}, N], got {tuple(xyz.shape)}"
            )
        l0_xyz = xyz[:, :3, :]

        l0_points = xyz

        # Set Abstraction
        l1_xyz, l1_points = self.sa1(l0_xyz, l0_points)
        l2_xyz, l2_points = self.sa2(l1_xyz, l1_points)
        l3_xyz, l3_points = self.sa3(l2_xyz, l2_points)

        # Global features: [B, 1024]
        global_features = l3_points.squeeze(-1)

        # Feature Propagation
        l2_points = self.fp3(l2_xyz, l3_xyz, l2_points, l3_points)
        l1_points = self.fp2(l1_xyz, l2_xyz, l1_points, l2_points)
        l0_points = self.fp1(
            l0_xyz, l1_xyz,
            torch.cat([l0_xyz, l0_points], dim=1),
            l1_points
        )

        # Per-point features: [B, 128, N]
        local_features = l0_points

        return global_features, local_features
