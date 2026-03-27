"""Smoke tests for model components."""
from tinygrad import Tensor


def test_sigreg():
    """SIGReg: Gaussian input → low loss, constant input → high loss."""
    from src.model.sigreg import sigreg

    # Gaussian input should have low SIGReg loss
    Z_gauss = Tensor.randn(64, 192)
    loss_gauss = sigreg(Z_gauss, num_projections=256).item()

    # Constant input (collapsed) should have high SIGReg loss
    Z_const = Tensor.ones(64, 192) * 3.0
    loss_const = sigreg(Z_const, num_projections=256).item()

    print(f"  Gaussian loss: {loss_gauss:.6f}")
    print(f"  Constant loss: {loss_const:.6f}")
    assert loss_const > loss_gauss * 5, f"Collapsed should have much higher loss: {loss_const} vs {loss_gauss}"
    print("  PASS: collapsed embeddings produce much higher loss")


def test_encoder():
    """Encoder forward pass: (B, 1, 64, 64) → (B, 192)."""
    from src.model.encoder import ViTEncoder

    enc = ViTEncoder(
        input_channels=1, image_size=64, patch_size=8,
        hidden_dim=192, num_layers=2, num_heads=3,  # Small for testing
        projector_dim=192, projector_bn=True,
    )

    x = Tensor.randn(4, 1, 64, 64)
    with Tensor.train():
        z = enc(x)
    print(f"  Input: {x.shape} → Output: {z.shape}")
    assert z.shape == (4, 192), f"Expected (4, 192), got {z.shape}"

    # Count parameters
    from tinygrad.nn.state import get_parameters
    n_params = sum(p.numel() for p in get_parameters(enc))
    print(f"  Parameters (2-layer): {n_params:,}")
    print("  PASS")


def test_predictor():
    """Predictor forward pass: (B, T, D) + (B, T, 1) → (B, T, D)."""
    from src.model.predictor import TransformerPredictor

    pred = TransformerPredictor(
        hidden_dim=192, num_layers=2, num_heads=16,  # Small for testing
        action_dim=1, projector_dim=192, projector_bn=True,
    )

    emb = Tensor.randn(4, 4, 192)
    actions = Tensor.randn(4, 4, 1)
    with Tensor.train():
        out = pred(emb, actions)
    print(f"  Input: emb={emb.shape}, actions={actions.shape} → Output: {out.shape}")
    assert out.shape == (4, 4, 192), f"Expected (4, 4, 192), got {out.shape}"

    from tinygrad.nn.state import get_parameters
    n_params = sum(p.numel() for p in get_parameters(pred))
    print(f"  Parameters (2-layer): {n_params:,}")
    print("  PASS")


def test_full_model():
    """Full BioLeWM: forward pass + loss computation."""
    from src.model.lewm import BioLeWM

    model = BioLeWM(
        encoder_layers=2, predictor_layers=2,  # Small for testing
        sigreg_projections=128,
    )

    obs = Tensor.randn(4, 4, 1, 64, 64)
    actions = Tensor.randn(4, 4, 1)

    with Tensor.train():
        losses = model(obs, actions)

    for k, v in losses.items():
        print(f"  {k}: {v.item():.6f}")

    assert all(k in losses for k in ["pred_loss", "sigreg_loss", "total_loss"])
    assert losses["total_loss"].item() > 0
    print("  PASS")


def test_training_step():
    """Verify full training step: forward + backward + optimizer step.

    Run as a subprocess to avoid state pollution from earlier tests.
    """
    import subprocess, sys
    result = subprocess.run([
        sys.executable, "-c", """
from tinygrad import Tensor
from tinygrad.nn.optim import AdamW
from src.model.lewm import BioLeWM

model = BioLeWM(encoder_layers=2, predictor_layers=2, sigreg_projections=64)
opt = AdamW(model.parameters(), lr=1e-4)

obs = Tensor.randn(2, 4, 1, 64, 64)
actions = Tensor.randn(2, 4, 1)

Tensor.training = True
losses = model(obs, actions)
opt.zero_grad()
losses['total_loss'].backward()
opt.step()
Tensor.training = False

print(f'total_loss: {losses["total_loss"].item():.6f}')
print(f'trainable: {len(opt.params)}, buffers: {len(opt.buffers)}')
"""
    ], capture_output=True, text=True, env={**__import__("os").environ, "PYTHONPATH": "."})

    print(f"  {result.stdout.strip()}")
    if result.returncode != 0:
        print(f"  STDERR: {result.stderr.strip()}")
        raise AssertionError("Training step failed")
    print("  PASS: optimizer step completed")


if __name__ == "__main__":
    print("test_sigreg:")
    test_sigreg()
    print("\ntest_encoder:")
    test_encoder()
    print("\ntest_predictor:")
    test_predictor()
    print("\ntest_full_model:")
    test_full_model()
    print("\ntest_training_step:")
    test_training_step()
    print("\nAll model tests passed!")
