from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import scipy.sparse as sp


@dataclass
class RWRConfig:
    alpha: float = 0.4
    max_iter: int = 200
    tol: float = 1e-8
    topk: int = 200   #只保留每个节点的 top-k 稳态概率


def row_normalize(mat: sp.spmatrix, eps: float = 1e-12) -> sp.csr_matrix:
    mat = mat.tocsr()
    row_sum = np.asarray(mat.sum(axis=1)).ravel()
    inv = 1.0 / np.maximum(row_sum, eps)
    D_inv = sp.diags(inv.astype(np.float32), format="csr")
    return (D_inv @ mat).tocsr()


def rwr_embeddings(
    adjacency: sp.spmatrix,
    config: RWRConfig,
) -> np.ndarray:
    """
    Random Walk with Restart to obtain node embeddings.

    Returns
    -------
    Z : np.ndarray, shape (n_nodes, n_nodes)
        Sparse-like dense embedding matrix (only top-k entries per row are non-zero).
        This can be further reduced by SVD/PCA.
    """
    if not (0.0 < config.alpha < 1.0):
        raise ValueError("alpha must be in (0, 1)")

    # --- prepare transition matrix ---
    A = adjacency.tocsr().astype(np.float32)
    A = A.maximum(A.T)
    A.setdiag(0.0)
    A.eliminate_zeros()

    P = row_normalize(A)
    n = P.shape[0]

    alpha = float(config.alpha)
    max_iter = int(config.max_iter)
    tol = float(config.tol)
    topk = int(config.topk)

    # embedding matrix (still dense, but very sparse in content)
    Z = np.zeros((n, n), dtype=np.float32)

    # --- RWR per node ---
    for i in range(n):
        r = np.zeros(n, dtype=np.float32)
        r[i] = 1.0
        r0 = r.copy()

        for _ in range(max_iter):
            r_next = (1.0 - alpha) * (P @ r) + alpha * r0
            if np.linalg.norm(r_next - r, ord=1) < tol:
                r = r_next
                break
            r = r_next

        # keep only top-k probabilities
        if topk < n:
            idx = np.argpartition(-r, topk)[:topk]
            Z[i, idx] = r[idx]
        else:
            Z[i, :] = r

        # optional: progress hint for long runs
        if (i + 1) % 500 == 0:
            print(f"[RWR] processed {i + 1}/{n} nodes")

    return Z
