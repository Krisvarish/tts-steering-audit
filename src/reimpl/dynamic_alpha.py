"""Recovered multiplicative z-score dynamic-alpha helper.

Matches the compute_dynamic_alphas patch recorded in the project container logs
(alpha_base=0.8, beta=0.3, bounds [0.5, 2.0]).
"""

from typing import Dict, Iterable


def compute_dynamic_alphas(
    layer_mean_cos: Dict[int, float],
    valid_ids: Iterable[int],
    mu: float,
    sigma: float,
    k_sigma: float = 1.0,
    alpha_base: float = 0.8,
    beta: float = 0.3,
    a_min: float = 0.5,
    a_max: float = 2.0,
) -> Dict[int, float]:
    """Compute per-layer steering strengths scaled by standardized cosine deficit."""
    tau = mu + k_sigma * sigma
    alphas: Dict[int, float] = {}
    for li in valid_ids:
        cbar = layer_mean_cos.get(li, mu)
        if sigma <= 1e-8:
            alphas[li] = float(alpha_base)
            continue
        z = (tau - cbar) / sigma
        val = alpha_base * (1.0 + beta * max(z, 0.0))
        alphas[li] = float(min(max(val, a_min), a_max))
    return alphas
