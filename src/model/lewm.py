"""
BioLeWM: JEPA world model for protein conformational dynamics.

Combines ViT encoder + transformer predictor + SIGReg regularization.
Predicts next-step embeddings in latent space without reconstruction.
"""
import torch
import torch.nn as nn

from src.model.encoder import ViTEncoder
from src.model.predictor import TransformerPredictor
from src.model.sigreg import sigreg


class BioLeWM(nn.Module):
    """Full JEPA world model: encoder + predictor + SIGReg."""

    def __init__(
        self,
        # Encoder config
        input_channels: int = 1,
        image_size: int = 64,
        patch_size: int = 8,
        encoder_dim: int = 192,
        encoder_layers: int = 12,
        encoder_heads: int = 3,
        mlp_ratio: int = 4,
        # Predictor config
        predictor_layers: int = 6,
        predictor_heads: int = 16,
        predictor_dropout: float = 0.1,
        history_length: int = 3,
        action_dim: int = 1,
        # Projector config
        projector_dim: int = 192,
        projector_bn: bool = True,
        # SIGReg config
        sigreg_projections: int = 1024,
        sigreg_knots: int = 17,
        sigreg_knot_range: tuple[float, float] = (0.2, 4.0),
        lambda_sigreg: float = 0.1,
    ):
        super().__init__()
        self.lambda_sigreg = lambda_sigreg
        self.sigreg_projections = sigreg_projections
        self.sigreg_knots = sigreg_knots
        self.sigreg_knot_range = sigreg_knot_range

        self.encoder = ViTEncoder(
            input_channels=input_channels,
            image_size=image_size,
            patch_size=patch_size,
            hidden_dim=encoder_dim,
            num_layers=encoder_layers,
            num_heads=encoder_heads,
            mlp_ratio=mlp_ratio,
            projector_dim=projector_dim,
            projector_bn=projector_bn,
        )

        self.predictor = TransformerPredictor(
            hidden_dim=projector_dim,
            num_layers=predictor_layers,
            num_heads=predictor_heads,
            dropout=predictor_dropout,
            history_length=history_length,
            action_dim=action_dim,
            projector_dim=projector_dim,
            projector_bn=projector_bn,
        )

    def encode(self, obs: torch.Tensor) -> torch.Tensor:
        """Encode observations: (B, T, C, H, W) -> (B, T, D)"""
        B, T = obs.shape[0], obs.shape[1]
        flat = obs.reshape(B * T, *obs.shape[2:])
        emb = self.encoder(flat)
        return emb.reshape(B, T, -1)

    def forward(self, obs: torch.Tensor, actions: torch.Tensor) -> dict[str, torch.Tensor]:
        """Forward pass: compute prediction loss + SIGReg loss.

        Args:
            obs: (B, T, C, H, W)
            actions: (B, T, action_dim)

        Returns:
            dict with pred_loss, sigreg_loss, total_loss
        """
        emb = self.encode(obs)  # (B, T, D)
        B, T, D = emb.shape

        pred_emb = self.predictor(emb, actions)  # (B, T, D)

        # Prediction loss: MSE between predicted and actual next-step embeddings
        pred_loss = (pred_emb[:, :-1] - emb[:, 1:].detach()).square().mean()

        # SIGReg: applied per-timestep then averaged
        sig_losses = []
        for t in range(T):
            sig_losses.append(sigreg(
                emb[:, t, :],
                num_projections=self.sigreg_projections,
                num_knots=self.sigreg_knots,
                knot_min=self.sigreg_knot_range[0],
                knot_max=self.sigreg_knot_range[1],
            ))
        sig_loss = torch.stack(sig_losses).mean()

        total_loss = pred_loss + self.lambda_sigreg * sig_loss

        return {
            "pred_loss": pred_loss,
            "sigreg_loss": sig_loss,
            "total_loss": total_loss,
        }
