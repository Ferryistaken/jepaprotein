"""Quick benchmark: tinygrad vs PyTorch step time on MISATO data.

Usage:
    uv run python scripts/benchmark_frameworks.py
"""
import time
import numpy as np


def benchmark_pytorch(obs_np, act_np, n_steps=5):
    import torch
    from src.model_pt.lewm import BioLeWM

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n=== PyTorch on {device} ===")

    model = BioLeWM(input_channels=2, action_dim=3).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.05)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Params: {n_params:,}")

    times = []
    for i in range(n_steps):
        obs = torch.from_numpy(obs_np).to(device)
        actions = torch.from_numpy(act_np).to(device)

        t0 = time.time()
        model.train()
        losses = model(obs, actions)
        optimizer.zero_grad()
        losses["total_loss"].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        # Force sync
        if device.type == "cuda":
            torch.cuda.synchronize()

        dt = time.time() - t0
        times.append(dt)
        print(f"  step {i+1}: {dt:.3f}s  loss={losses['total_loss'].item():.4f}")

    print(f"  Mean (excl warmup): {np.mean(times[1:]):.3f}s/step")
    print(f"  Mean (all): {np.mean(times):.3f}s/step")
    return times


def benchmark_tinygrad(obs_np, act_np, n_steps=5):
    from tinygrad import Tensor
    from tinygrad.nn.optim import AdamW
    from src.model.lewm import BioLeWM

    print(f"\n=== tinygrad ===")

    model = BioLeWM(input_channels=2, action_dim=3)
    optimizer = AdamW(model.parameters(), lr=1e-4, weight_decay=0.05)

    n_params = sum(p.numel() for p in optimizer.params)
    print(f"Params: {n_params:,}")

    times = []
    for i in range(n_steps):
        obs = Tensor(obs_np)
        actions = Tensor(act_np)

        t0 = time.time()
        Tensor.training = True
        losses = model(obs, actions)
        optimizer.zero_grad()
        losses["total_loss"].backward()

        # Grad clip (single .item())
        graded = [p for p in optimizer.params if p.grad is not None]
        total_norm_sq = sum((p.grad * p.grad).sum() for p in graded)
        total_norm = total_norm_sq.sqrt()
        total_norm_val = total_norm.item()
        if total_norm_val > 1.0:
            scale = Tensor([1.0], dtype=total_norm.dtype) / (total_norm + 1e-6)
            for p in graded:
                p.grad = p.grad * scale

        optimizer.step()
        dt = time.time() - t0
        times.append(dt)
        print(f"  step {i+1}: {dt:.3f}s  loss={losses['total_loss'].item():.4f}")

    print(f"  Mean (excl warmup): {np.mean(times[1:]):.3f}s/step")
    print(f"  Mean (all): {np.mean(times):.3f}s/step")
    return times


if __name__ == "__main__":
    # Generate fake data matching MISATO shape
    B = 32  # batch size
    T = 4   # sub-trajectory length
    C = 2   # channels (distance + contact)
    H = W = 64  # map size
    A = 3   # action dim

    np.random.seed(42)
    obs_np = np.random.randn(B, T, C, H, W).astype(np.float32)
    act_np = np.random.randn(B, T, A).astype(np.float32)

    print("Benchmark: tinygrad vs PyTorch")
    print(f"Input: obs ({B}, {T}, {C}, {H}, {W}), actions ({B}, {T}, {A})")

    pt_times = benchmark_pytorch(obs_np, act_np, n_steps=5)
    tg_times = benchmark_tinygrad(obs_np, act_np, n_steps=5)

    print(f"\n=== SUMMARY ===")
    print(f"PyTorch: {np.mean(pt_times[1:]):.3f}s/step (steady state)")
    print(f"tinygrad: {np.mean(tg_times[1:]):.3f}s/step (steady state)")
    print(f"Speedup: {np.mean(tg_times[1:]) / np.mean(pt_times[1:]):.1f}x")
