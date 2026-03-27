"""
SIGReg: SIGmoid REGularization via Epps-Pulley normality test.

Enforces isotropic Gaussian embedding distribution by testing normality
of 1D projections (Cramer-Wold theorem). Prevents representation collapse
without EMA, stop-gradient, or pretrained encoders.

Reference: Balestriero & LeCun, 2025. arXiv:2511.08544
"""
import torch


def sigreg(
    Z: torch.Tensor,
    num_projections: int = 1024,
    num_knots: int = 17,
    knot_min: float = 0.2,
    knot_max: float = 4.0,
) -> torch.Tensor:
    """Compute SIGReg loss on embeddings.

    Args:
        Z: (N, D) embedding matrix
        num_projections: number of random 1D projections (M)
        num_knots: quadrature points for characteristic function comparison
        knot_min/knot_max: knot range

    Returns:
        Scalar loss (mean Epps-Pulley statistic across projections)
    """
    N, D = Z.shape

    # Random unit directions: (D, M)
    U = torch.randn(D, num_projections, device=Z.device, dtype=Z.dtype)
    U = U / U.norm(dim=0, keepdim=True)

    # Project embeddings onto random directions: (N, M)
    H = Z @ U

    # Standardize each projection
    H_mean = H.mean(dim=0, keepdim=True)
    H_std = ((H - H_mean).square().mean(dim=0, keepdim=True) + 1e-8).sqrt()
    H = (H - H_mean) / H_std

    # Quadrature knots: (K,)
    t = torch.linspace(knot_min, knot_max, num_knots, device=Z.device, dtype=Z.dtype)

    # Empirical characteristic function at knots
    phase = H.unsqueeze(2) * t.reshape(1, 1, -1)  # (N, M, K)
    ecf_real = phase.cos().mean(dim=0)  # (M, K)
    ecf_imag = phase.sin().mean(dim=0)  # (M, K)

    # Target: characteristic function of N(0,1) = exp(-t^2/2)
    target = (-0.5 * t * t).exp()  # (K,)

    # Weighted |ECF - target|^2
    diff_sq = (ecf_real - target.unsqueeze(0)).square() + ecf_imag.square()
    w = (-0.5 * t * t).exp()
    dt = (knot_max - knot_min) / (num_knots - 1)

    # Epps-Pulley statistic per projection, then average
    ep_stat = (diff_sq * w.unsqueeze(0)).sum(dim=1) * dt  # (M,)
    return ep_stat.mean()
