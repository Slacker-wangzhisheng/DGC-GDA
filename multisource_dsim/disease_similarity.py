from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Optional, Tuple

import numpy as np
import scipy.sparse as sp

from data_loader import MultiSourceData


SimilarityMetric = Literal["cosine", "jaccard"]


def _build_incidence_csr(
    n_rows: int,
    n_cols: int,
    pairs: list[Tuple[int, int]],
    dtype: np.dtype = np.float32,
) -> sp.csr_matrix:
    if len(pairs) == 0:
        return sp.csr_matrix((n_rows, n_cols), dtype=dtype)

    rows = np.fromiter((i for i, _ in pairs), dtype=np.int64, count=len(pairs))
    cols = np.fromiter((j for _, j in pairs), dtype=np.int64, count=len(pairs))
    data = np.ones(len(pairs), dtype=dtype)

    mat = sp.coo_matrix((data, (rows, cols)), shape=(n_rows, n_cols), dtype=dtype)
    mat.sum_duplicates()
    mat.data[:] = 1.0
    return mat.tocsr()


def _cosine_similarity_from_incidence(X: sp.csr_matrix, eps: float = 1e-12) -> sp.csr_matrix:
    sim = (X @ X.T).tocsr()
    norm = np.sqrt(X.multiply(X).sum(axis=1)).A1
    inv_norm = 1.0 / np.maximum(norm, eps)
    D = sp.diags(inv_norm.astype(np.float32), format="csr")
    sim = (D @ sim @ D).tocsr()
    sim.setdiag(0.0)
    sim.eliminate_zeros()
    return sim


def _jaccard_similarity_from_incidence(X: sp.csr_matrix, eps: float = 1e-12) -> sp.csr_matrix:
    inter = (X @ X.T).tocsr()
    row_sum = X.sum(axis=1).A1.astype(np.float32)

    inter_coo = inter.tocoo()
    denom = (row_sum[inter_coo.row] + row_sum[inter_coo.col] - inter_coo.data).astype(np.float32)
    data = inter_coo.data.astype(np.float32) / np.maximum(denom, eps)

    sim = sp.coo_matrix((data, (inter_coo.row, inter_coo.col)), shape=inter.shape, dtype=np.float32).tocsr()
    sim.setdiag(0.0)
    sim.eliminate_zeros()
    return sim


def topk_sparsify_csr(mat: sp.csr_matrix, k: int, keep_self: bool = False) -> sp.csr_matrix:
    if k <= 0:
        raise ValueError("k must be positive")

    mat = mat.tocsr(copy=True)
    n = mat.shape[0]

    indptr = mat.indptr
    indices = mat.indices
    data = mat.data

    new_indptr = np.zeros_like(indptr)
    new_indices_list: list[np.ndarray] = []
    new_data_list: list[np.ndarray] = []

    for i in range(n):
        start, end = indptr[i], indptr[i + 1]
        row_idx = indices[start:end]
        row_data = data[start:end]

        if not keep_self:
            mask = row_idx != i
            row_idx = row_idx[mask]
            row_data = row_data[mask]

        if row_data.size <= k:
            chosen = np.arange(row_data.size)
        else:
            part = np.argpartition(row_data, -k)[-k:]
            chosen = part[np.argsort(row_data[part])[::-1]]

        new_indices_list.append(row_idx[chosen])
        new_data_list.append(row_data[chosen])
        new_indptr[i + 1] = new_indptr[i] + chosen.size

    new_indices = np.concatenate(new_indices_list) if new_indices_list else np.array([], dtype=np.int32)
    new_data = np.concatenate(new_data_list) if new_data_list else np.array([], dtype=np.float32)

    out = sp.csr_matrix((new_data, new_indices, new_indptr), shape=mat.shape, dtype=mat.dtype)
    out.eliminate_zeros()
    return out


@dataclass
class SimilarityGraphs:
    gene_view: sp.csr_matrix
    go_bp_view: sp.csr_matrix
    phenotype_view: sp.csr_matrix
    # 每个视图的疾病覆盖掩码：该疾病在该视图至少有一条注释（用于成对覆盖归一化）
    coverage_gene: Optional[np.ndarray] = None
    coverage_go_bp: Optional[np.ndarray] = None
    coverage_phenotype: Optional[np.ndarray] = None


def build_disease_similarity_graphs(
    data: MultiSourceData,
    metric: SimilarityMetric = "cosine",
    topk: Optional[int] = None,
) -> SimilarityGraphs:
    n_d = len(data.diseases)

    X_dg = _build_incidence_csr(n_d, len(data.genes), data.disease_gene_pairs)
    X_dp = _build_incidence_csr(n_d, len(data.phenotypes), data.disease_phenotype_pairs)

    X_gg = _build_incidence_csr(len(data.genes), len(data.go_terms), data.gene_go_pairs)
    X_dgo = (X_dg @ X_gg).tocsr()
    X_dgo.data[:] = 1.0
    X_dgo.eliminate_zeros()

    if metric == "cosine":
        sim_gene = _cosine_similarity_from_incidence(X_dg)
        sim_go = _cosine_similarity_from_incidence(X_dgo)
        sim_pheno = _cosine_similarity_from_incidence(X_dp)
    elif metric == "jaccard":
        sim_gene = _jaccard_similarity_from_incidence(X_dg)
        sim_go = _jaccard_similarity_from_incidence(X_dgo)
        sim_pheno = _jaccard_similarity_from_incidence(X_dp)
    else:
        raise ValueError(f"Unknown metric: {metric}")

    if topk is not None:
        sim_gene = topk_sparsify_csr(sim_gene, k=topk, keep_self=False)
        sim_go = topk_sparsify_csr(sim_go, k=topk, keep_self=False)
        sim_pheno = topk_sparsify_csr(sim_pheno, k=topk, keep_self=False)

    # 覆盖率取自关联矩阵（该疾病在该视图有 >=1 条注释），而非相似度矩阵的对角线/行和
    coverage_gene = np.asarray(X_dg.sum(axis=1)).ravel() > 0
    coverage_go_bp = np.asarray(X_dgo.sum(axis=1)).ravel() > 0
    coverage_phenotype = np.asarray(X_dp.sum(axis=1)).ravel() > 0

    return SimilarityGraphs(
        gene_view=sim_gene,
        go_bp_view=sim_go,
        phenotype_view=sim_pheno,
        coverage_gene=coverage_gene,
        coverage_go_bp=coverage_go_bp,
        coverage_phenotype=coverage_phenotype,
    )
