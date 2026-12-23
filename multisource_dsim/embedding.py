from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Optional, Tuple

import numpy as np
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.preprocessing import normalize


Reducer = Literal["svd", "pca"]


@dataclass
class EmbeddingConfig:
    dim: int = 128
    reducer: Reducer = "svd"
    random_state: int = 0


def reduce_embeddings(X: np.ndarray, config: EmbeddingConfig) -> np.ndarray:
    X = np.asarray(X, dtype=np.float32)

    if config.dim <= 0 or config.dim > X.shape[1]:
        raise ValueError(f"dim must be in [1, {X.shape[1]}], got {config.dim}")

    if config.reducer == "svd":
        model = TruncatedSVD(n_components=int(config.dim), random_state=int(config.random_state))
        Z = model.fit_transform(X)
    elif config.reducer == "pca":
        model = PCA(n_components=int(config.dim), random_state=int(config.random_state))
        Z = model.fit_transform(X)
    else:
        raise ValueError(f"Unknown reducer: {config.reducer}")

    return Z.astype(np.float32)


def cosine_similarity_matrix(Z: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    Z = np.asarray(Z, dtype=np.float32)
    Z = normalize(Z, axis=1, norm="l2")
    Z = Z / np.maximum(np.linalg.norm(Z, axis=1, keepdims=True), eps)
    S = Z @ Z.T
    np.fill_diagonal(S, 0.0)
    S[S < 0] = 0.0
    return S.astype(np.float32)


def fuse_similarity_matrices(
    mats: Tuple[np.ndarray, ...],
    weights: Optional[Tuple[float, ...]] = None,
    coverage: Optional[Tuple[np.ndarray, ...]] = None,
) -> np.ndarray:
    """多视图相似度融合。

    两种分母：
      * coverage=None（原有行为）：分母恒为权重和（三视图即常数 3），
        覆盖不足的疾病对会被“不存在的视图”稀释；
      * coverage 给定：分母是“两端都被该视图覆盖”的视图权重之和，即
        S(ij) = Σ_v w_v S_ij^(v) / Σ_v w_v 1[v covers i] 1[v covers j]。
        分母对 (i,j) 与 (j,i) 相同，因此融合结果严格对称。

    覆盖率必须由各视图的关联矩阵给出（该疾病在该视图有 >=1 条注释）。
    不能用相似度矩阵的对角线或行和判断：本代码库的相似度矩阵对角线被显式置零，
    而有注释的疾病也可能因为没有任何正相似邻居而整行为 0。
    """
    if len(mats) == 0:
        raise ValueError("mats must be non-empty")

    if weights is None:
        w = np.ones(len(mats), dtype=np.float32) / float(len(mats))
    else:
        if len(weights) != len(mats):
            raise ValueError("weights length must equal mats length")
        w = np.asarray(weights, dtype=np.float32)
        s = float(w.sum())
        if s <= 0:
            raise ValueError("weights must sum to positive")
        w = w / s

    if coverage is not None and len(coverage) != len(mats):
        raise ValueError("coverage length must equal mats length")

    out = np.zeros(mats[0].shape, dtype=np.float32)
    den = np.zeros(mats[0].shape, dtype=np.float32)
    for i, m in enumerate(mats):
        if coverage is None:
            out += w[i] * np.asarray(m, dtype=np.float32)
            continue
        cov = np.asarray(coverage[i]).astype(np.float32).ravel()
        if cov.shape[0] != out.shape[0]:
            raise ValueError("coverage array length must match matrix size")
        # 分子也必须用成对覆盖掩码过滤：视图 v 只有两端都被覆盖时才能贡献相似度。
        # 否则“未覆盖”疾病行经 RWR/SVD 之后仍会带入非零的数值伪影，使分子大于分母。
        mask = np.outer(cov, cov)
        out += w[i] * (np.asarray(m, dtype=np.float32) * mask)
        den += w[i] * mask

    np.fill_diagonal(out, 0.0)
    if coverage is not None:
        # 两端没有共同覆盖视图的疾病对：分母为 0，结果直接置 0（不放大小量数值噪声）
        np.fill_diagonal(den, 1.0)
        pos = den > 0
        out = np.where(pos, out / np.where(pos, den, 1.0), 0.0).astype(np.float32)
    out[out < 0] = 0.0
    return out
