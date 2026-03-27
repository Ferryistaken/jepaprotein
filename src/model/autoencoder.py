"""
Autoencoder baseline model for Experiment 4.

Same encoder + predictor architecture as BioLeWM, but with a decoder
and reconstruction loss instead of SIGReg. This is the fairest comparison:
same capacity, same data, different training objective.

L = MSE(z_pred_{t+1}, z_{t+1}) + mu * MSE(decode(z_t), o_t)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.model.encoder import ViTEncoder
from src.model.predictor import TransformerPredictor


class Decoder(nn.Module):
    """Transpose-conv decoder: (B, D) -> (B, 1, H, W) distance map reconstruction."""

    def __init__(self, latent_dim: int = 192, image_size: int = 64):
        super().__init__()
        self.image_size = image_size
        init_size = image_size // 8  # 8
        self.fc = nn.Linear(latent_dim, 128 * init_size * init_size)
        self.init_size = init_size

        # Upsample via linear layers on flattened spatial dims
        self.up1 = nn.Linear(128, 64 * 4)
        self.up2 = nn.Linear(64, 32 * 4)
        self.up3 = nn.Linear(32, 1 * 4)

    def _pixel_shuffle(self, x: torch.Tensor, channels: int, scale: int = 2) -> torch.Tensor:
        """Reshape (B, H, W, C*scale^2) -> (B, H*scale, W*scale, C)"""
        B, H, W, _ = x.shape
        x = x.reshape(B, H, W, channels, scale, scale)
        x = x.permute(0, 1, 4, 2, 5, 3)  # (B, H, scale, W, scale, C)
        return x.reshape(B, H * scale, W * scale, channels)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """z: (B, D) -> (B, 1, H, W)"""
        B = z.shape[0]
        x = self.fc(z).reshape(B, self.init_size, self.init_size, 128)

        x = F.gelu(self.up1(x))
        x = self._pixel_shuffle(x, 64, 2)

        x = F.gelu(self.up2(x))
        x = self._pixel_shuffle(x, 32, 2)

        x = self.up3(x)
        x = self._pixel_shuffle(x, 1, 2)

        return x.permute(0, 3, 1, 2)  # (B, 1, 64, 64)


class AutoencoderWorldModel(nn.Module):
    """Autoencoder baseline: encoder + predictor + decoder with reconstruction loss."""

    def __init__(
        self,
        input_channels: int = 1,
        image_size: int = 64,
        patch_size: int = 8,
        encoder_dim: int = 192,
        encoder_layers: int = 12,
        encoder_heads: int = 3,
        mlp_ratio: int = 4,
        predictor_layers: int = 6,
        predictor_heads: int = 16,
        predictor_dropout: float = 0.1,
        history_length: int = 3,
        action_dim: int = 1,
        projector_dim: int = 192,
        projector_bn: bool = True,
        recon_weight: float = 1.0,
    ):
        super().__init__()
        self.recon_weight = recon_weight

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

        self.decoder = Decoder(latent_dim=projector_dim, image_size=image_size)

    def encode(self, obs: torch.Tensor) -> torch.Tensor:
        B, T = obs.shape[0], obs.shape[1]
        flat = obs.reshape(B * T, *obs.shape[2:])
        emb = self.encoder(flat)
        return emb.reshape(B, T, -1)

    def decode(self, emb: torch.Tensor) -> torch.Tensor:
        """emb: (B, T, D) -> (B, T, 1, H, W)"""
        B, T, D = emb.shape
        flat = emb.reshape(B * T, D)
        recon = self.decoder(flat)
        return recon.reshape(B, T, *recon.shape[1:])

    def forward(self, obs: torch.Tensor, actions: torch.Tensor) -> dict[str, torch.Tensor]:
        emb = self.encode(obs)
        B, T, D = emb.shape

        pred_emb = self.predictor(emb, actions)
        pred_loss = (pred_emb[:, :-1] - emb[:, 1:].detach()).square().mean()

        recon = self.decode(emb)
        recon_loss = (recon - obs).square().mean()

        total_loss = pred_loss + self.recon_weight * recon_loss

        return {
            "pred_loss": pred_loss,
            "recon_loss": recon_loss,
            "total_loss": total_loss,
        }
