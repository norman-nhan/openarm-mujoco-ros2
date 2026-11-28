import warnings
from pathlib import Path

import torch
import torch.nn as nn

from .pointnet2_encoder import PointNet2Encoder
from .utils import resolve_device

def _linear_stack(input_dim, hidden_dims, dropout=0.0):
    layers = []
    current_dim = input_dim
    for hidden_dim in hidden_dims:
        layers.extend((nn.Linear(current_dim, hidden_dim), nn.ReLU(inplace=True)))
        if dropout > 0:
            layers.append(nn.Dropout(dropout))
        current_dim = hidden_dim
    return nn.Sequential(*layers), current_dim


class PointNet2Posterior(nn.Module):
    """Trainable q(z | xyz, affordance) with its own PointNet++ encoder."""

    def __init__(self, latent_dim, hidden_dims, pointnet_kwargs):
        super().__init__()
        self.encoder = PointNet2Encoder(
            normal_channel=False,
            input_feature_dim=4,
            **pointnet_kwargs,
        )
        self.mlp, hidden_dim = _linear_stack(
            self.encoder.global_feature_dim, hidden_dims
        )
        # Separate heads make both requested distribution outputs latent_dim wide.
        self.mu_head = nn.Linear(hidden_dim, latent_dim)
        self.logvar_head = nn.Linear(hidden_dim, latent_dim)

    def forward(self, xyz, affordance):
        posterior_input = torch.cat((xyz, affordance.unsqueeze(-1)), dim=-1)
        global_features, _ = self.encoder(
            posterior_input.transpose(1, 2).contiguous()
        )
        hidden = self.mlp(global_features)
        mu = self.mu_head(hidden)
        logvar = self.logvar_head(hidden).clamp(-20.0, 20.0)
        return mu, logvar, global_features


class RepeatedFeatureDecoder(nn.Module):
    """Decode local, repeated global, and repeated latent features per point."""

    def __init__(
        self,
        local_dim,
        global_dim,
        latent_dim,
        hidden_dims,
        dropout,
    ):
        super().__init__()
        self.input_dim = local_dim + global_dim + latent_dim
        self.point_mlp, feature_dim = _linear_stack(
            self.input_dim, hidden_dims, dropout=dropout
        )
        self.output = nn.Linear(feature_dim, 1)
        self.feature_dim = feature_dim

    def forward(self, local_features, global_features, latent):
        num_points = local_features.shape[1]
        repeated_global = global_features.unsqueeze(1).expand(
            -1, num_points, -1
        )
        repeated_latent = latent.unsqueeze(1).expand(-1, num_points, -1)
        decoder_input = torch.cat(
            (local_features, repeated_global, repeated_latent), dim=-1
        )
        decoder_features = self.point_mlp(decoder_input)
        return self.output(decoder_features), decoder_features


class DualEncoderHumanAffordanceCVAE(nn.Module):
    """Affordance CVAE with independent geometry and posterior PointNet++ encoders."""

    def __init__(
        self,
        latent_dim=128,
        posterior_hidden_dims=(512, 256),
        decoder_hidden_dims=(512, 256, 128),
        dropout=0.2,
        pointnet=None,
    ):
        super().__init__()
        pointnet_kwargs = dict(pointnet or {})
        if "input_feature_dim" in pointnet_kwargs:
            raise ValueError(
                "Do not set pointnet.input_feature_dim: the geometry and posterior "
                "encoders require 3 and 4 channels respectively"
            )

        self.latent_dim = latent_dim
        self.model_kwargs = {
            "latent_dim": latent_dim,
            "posterior_hidden_dims": list(posterior_hidden_dims),
            "decoder_hidden_dims": list(decoder_hidden_dims),
            "dropout": dropout,
            "pointnet": dict(pointnet_kwargs),
        }

        self.geometry_encoder = PointNet2Encoder(
            normal_channel=False,
            input_feature_dim=3,
            **pointnet_kwargs,
        )
        self.posterior = PointNet2Posterior(
            latent_dim,
            posterior_hidden_dims,
            pointnet_kwargs,
        )

        self.local_feature_dim = self.geometry_encoder.local_feature_dim
        self.global_feature_dim = self.geometry_encoder.global_feature_dim
        if self.posterior.encoder.global_feature_dim != self.global_feature_dim:
            raise ValueError("Geometry and posterior global feature sizes must match")

        self.decoder = RepeatedFeatureDecoder(
            self.local_feature_dim,
            self.global_feature_dim,
            latent_dim,
            decoder_hidden_dims,
            dropout,
        )

    @staticmethod
    def reparameterize(mu, logvar):
        std = torch.exp(0.5 * logvar)
        return mu + torch.randn_like(std) * std

    @staticmethod
    def _validate_inputs(xyz, affordance=None):
        if xyz.ndim != 3 or xyz.shape[-1] != 3:
            raise ValueError(f"Expected xyz [B, N, 3], got {tuple(xyz.shape)}")
        if affordance is None:
            return None
        if affordance.ndim == 3 and affordance.shape[-1] == 1:
            affordance = affordance.squeeze(-1)
        if affordance.ndim != 2 or affordance.shape != xyz.shape[:2]:
            raise ValueError(
                "Expected affordance [B, N] aligned with xyz, got "
                f"{tuple(affordance.shape)} for xyz {tuple(xyz.shape)}"
            )
        return affordance

    def encode_geometry(self, xyz):
        global_features, local_features = self.geometry_encoder(
            xyz.transpose(1, 2).contiguous()
        )
        return (
            local_features.transpose(1, 2).contiguous(),
            global_features,
        )

    def decode(self, local_features, global_features, latent):
        return self.decoder(local_features, global_features, latent)

    def forward(
        self,
        xyz,
        affordance=None,
        deterministic=False,
        return_prior_prediction=False,
    ):
        affordance = self._validate_inputs(xyz, affordance)
        local_features, global_features = self.encode_geometry(xyz)

        prior_shape = (xyz.shape[0], self.latent_dim)
        mu_p = xyz.new_zeros(prior_shape)
        logvar_p = xyz.new_zeros(prior_shape)
        result = {
            "local_features": local_features,
            "global_features": global_features,
            "mu_p": mu_p,
            "logvar_p": logvar_p,
        }

        if affordance is not None:
            mu_q, logvar_q, posterior_global = self.posterior(xyz, affordance)
            latent = mu_q if deterministic else self.reparameterize(mu_q, logvar_q)
            result.update(
                {
                    "posterior_global_features": posterior_global,
                    "mu_q": mu_q,
                    "logvar_q": logvar_q,
                }
            )
        else:
            latent = mu_p if deterministic else self.reparameterize(mu_p, logvar_p)

        logits, decoder_features = self.decode(
            local_features, global_features, latent
        )
        result.update(
            {
                "logits": logits,
                "latent": latent,
                "decoder_features": decoder_features,
            }
        )

        if affordance is not None and return_prior_prediction:
            with torch.no_grad():
                prior_logits, _ = self.decode(
                    local_features.detach(),
                    global_features.detach(),
                    mu_p,
                )
            result["prior_logits"] = prior_logits
        return result

    @classmethod
    def from_checkpoint(cls, checkpoint_path, device="cuda"):
        device = resolve_device(device)
        checkpoint = torch.load(
            Path(checkpoint_path), map_location=device, weights_only=False
        )
        model_kwargs = checkpoint.get("model_kwargs")
        if model_kwargs is None:
            model_kwargs = checkpoint["config"]["model"]
        model = cls(**model_kwargs).to(device)
        model.load_state_dict(checkpoint["model"], strict=True)
        model.eval()
        return model

    def predict(self, xyz, deterministic=True, normalize=True):
        xyz_tensor = self._prepare_xyz(xyz, normalize=normalize)
        was_training = self.training
        self.eval()
        with torch.inference_mode():
            logits = self(xyz_tensor, deterministic=deterministic)["logits"]
            affordance = torch.sigmoid(logits[0, :, 0]).cpu().numpy()
        self.train(was_training)
        return affordance

    def sample(self, xyz, num_samples=10, normalize=True):
        if num_samples <= 0:
            raise ValueError("num_samples must be positive")
        xyz_tensor = self._prepare_xyz(xyz, normalize=normalize)
        xyz_tensor = xyz_tensor.expand(num_samples, -1, -1).contiguous()
        was_training = self.training
        self.eval()
        with torch.inference_mode():
            logits = self(xyz_tensor, deterministic=False)["logits"]
            samples = torch.sigmoid(logits[:, :, 0]).cpu().numpy()
        self.train(was_training)
        return samples

    def _prepare_xyz(self, xyz, normalize):
        device = next(self.parameters()).device
        xyz_tensor = torch.as_tensor(xyz, dtype=torch.float32, device=device)
        if xyz_tensor.ndim == 2:
            xyz_tensor = xyz_tensor.unsqueeze(0)
        if xyz_tensor.ndim != 3 or xyz_tensor.shape[-1] != 3:
            raise ValueError(
                f"Expected xyz [N, 3] or [B, N, 3], got {tuple(xyz_tensor.shape)}"
            )
        if xyz_tensor.shape[0] != 1:
            raise ValueError("predict/sample accept one point cloud at a time")
        if normalize:
            center = xyz_tensor.mean(dim=1, keepdim=True)
            xyz_tensor = xyz_tensor - center
            scale = torch.linalg.vector_norm(xyz_tensor, dim=-1).amax(
                dim=1, keepdim=True
            )
            xyz_tensor = xyz_tensor / scale.clamp_min(1e-8).unsqueeze(-1)
        return xyz_tensor
