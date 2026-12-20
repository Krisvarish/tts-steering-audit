"""Reference re-implementation of centered cohort SVD subspace steering.

The original standalone Docker scripts (build_libri_subspace.py and
eval_infer_libri_unseen_subspace.py) were not preserved in project archives.
This module re-implements the exact equations described in the paper for
verification and future held-out-speaker experiments.
"""

import numpy as np


def build_centered_svd_basis(speaker_diff_vectors: np.ndarray, rank_k: int) -> np.ndarray:
    """Return orthonormal basis V_K of shape (D, K) from shape (S, D) speaker means.

    Each row is L2-normalized before cohort row-centering, matching the formulation
    that limits matrix rank to at most S - 1.
    """
    if speaker_diff_vectors.ndim != 2:
        raise ValueError(f"Expected 2D array (S, D), got {speaker_diff_vectors.shape}")
    n_spk, dim = speaker_diff_vectors.shape
    if not (1 <= rank_k <= n_spk - 1):
        raise ValueError(f"rank_k must satisfy 1 <= K <= S - 1 ({n_spk - 1}), got {rank_k}")

    norms = np.linalg.norm(speaker_diff_vectors, axis=1, keepdims=True) + 1e-8
    unit = speaker_diff_vectors / norms
    centered = unit - unit.mean(axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    basis = vt[:rank_k].T.copy()
    if basis.shape != (dim, rank_k):
        raise RuntimeError(f"Unexpected basis shape {basis.shape}")
    return basis


def project_out_subspace(y: np.ndarray, basis_vk: np.ndarray, alpha: float) -> np.ndarray:
    """Subtract alpha times the orthogonal projection of y onto span(basis_vk)."""
    proj = (y @ basis_vk) @ basis_vk.T
    return y - alpha * proj
