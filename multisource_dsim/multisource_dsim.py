from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import scipy.sparse as sp

from data_loader import MultiSourcePaths, load_multisource_data, save_index_mapping
from disease_similarity import build_disease_similarity_graphs
from embedding import EmbeddingConfig, cosine_similarity_matrix, fuse_similarity_matrices, reduce_embeddings
from rwr import RWRConfig, rwr_embeddings

PROJECT_ROOT = Path(__file__).resolve().parents[1]

@dataclass
class MultiSourceDiseaseSimilarityConfig:
    metric: str = "cosine"
    topk: Optional[int] = 200

    rwr_alpha: float = 0.5
    rwr_max_iter: int = 100
    rwr_tol: float = 1e-8

    emb_dim: int = 256
    emb_reducer: str = "svd"
    random_state: int = 0

    fuse_weights: Optional[Tuple[float, float, float]] = None


def _save_sparse_npz(mat: sp.spmatrix, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sp.save_npz(str(out_path), mat.tocsr())


def run_multisource_dsim(
    datasets_dir: Path,
    out_dir: Path,
    cfg: MultiSourceDiseaseSimilarityConfig,
    use_homo_gene_go: bool = True,
    filter_go_bp: bool = True,
) -> None:
    datasets_dir = Path(datasets_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    paths = MultiSourcePaths.from_datasets_dir(datasets_dir)
    data = load_multisource_data(paths, use_homo_gene_go=use_homo_gene_go, filter_go_bp=filter_go_bp)

    graphs = build_disease_similarity_graphs(
        data,
        metric=cfg.metric,  # type: ignore[arg-type]
        topk=cfg.topk,
    )

    rwr_cfg = RWRConfig(alpha=cfg.rwr_alpha, max_iter=cfg.rwr_max_iter, tol=cfg.rwr_tol)

    rwr_cfg = RWRConfig(
        alpha=cfg.rwr_alpha,
        max_iter=cfg.rwr_max_iter,
        tol=cfg.rwr_tol,
        topk=cfg.topk,  # ★ 直接复用 topk
    )

    Z_gene = rwr_embeddings(graphs.gene_view, rwr_cfg)
    Z_go = rwr_embeddings(graphs.go_bp_view, rwr_cfg)
    Z_pheno = rwr_embeddings(graphs.phenotype_view, rwr_cfg)
    emb_cfg = EmbeddingConfig(dim=cfg.emb_dim, reducer=cfg.emb_reducer, random_state=cfg.random_state)  # type: ignore[arg-type]

    Z_gene = reduce_embeddings(Z_gene, emb_cfg)
    Z_go = reduce_embeddings(Z_go, emb_cfg)
    Z_pheno = reduce_embeddings(Z_pheno, emb_cfg)

    S_gene = cosine_similarity_matrix(Z_gene)
    S_go = cosine_similarity_matrix(Z_go)
    S_pheno = cosine_similarity_matrix(Z_pheno)

    coverage = (graphs.coverage_gene, graphs.coverage_go_bp, graphs.coverage_phenotype)
    # 正式版本：成对覆盖归一化（分母 = 两端都被该视图覆盖的视图权重之和）
    S_fused = fuse_similarity_matrices(
        (S_gene, S_go, S_pheno), weights=cfg.fuse_weights, coverage=coverage
    )
    # 消融版本：常数分母（历史行为，等价于除以视图数 3）
    S_fused_fixed = fuse_similarity_matrices(
        (S_gene, S_go, S_pheno), weights=cfg.fuse_weights
    )

    np.save(out_dir / "disease_sim_gene.npy", S_gene)
    np.save(out_dir / "disease_sim_go_bp.npy", S_go)
    np.save(out_dir / "disease_sim_phenotype.npy", S_pheno)
    np.save(out_dir / "disease_sim_fused.npy", S_fused)
    np.save(out_dir / "disease_sim_fused_fixed3.npy", S_fused_fixed)

    fusion_stats = {
        "pairwise_coverage_normalized": {
            "min": float(S_fused.min()),
            "max": float(S_fused.max()),
            "mean": float(S_fused.mean()),
            "nnz": int((S_fused > 0).sum()),
            "symmetric": bool(np.allclose(S_fused, S_fused.T, atol=1e-6)),
        },
        "fixed_div3": {
            "min": float(S_fused_fixed.min()),
            "max": float(S_fused_fixed.max()),
            "mean": float(S_fused_fixed.mean()),
            "nnz": int((S_fused_fixed > 0).sum()),
            "symmetric": bool(np.allclose(S_fused_fixed, S_fused_fixed.T, atol=1e-6)),
        },
        "coverage": {
            "gene": int(coverage[0].sum()),
            "go_bp": int(coverage[1].sum()),
            "phenotype": int(coverage[2].sum()),
            "n_diseases": int(coverage[0].shape[0]),
        },
    }
    del S_fused_fixed

    # 视图覆盖掩码单独存档，供“按覆盖数分桶”的分析使用
    np.savez_compressed(
        out_dir / "disease_view_coverage.npz",
        gene=coverage[0],
        go_bp=coverage[1],
        phenotype=coverage[2],
    )

    _save_sparse_npz(graphs.gene_view, out_dir / "adj_gene_view.npz")
    _save_sparse_npz(graphs.go_bp_view, out_dir / "adj_go_bp_view.npz")
    _save_sparse_npz(graphs.phenotype_view, out_dir / "adj_phenotype_view.npz")

    save_index_mapping(data.disease_to_idx, out_dir / "disease_to_idx.json")

    meta = {
        "n_diseases": len(data.diseases),
        "n_genes": len(data.genes),
        "n_phenotypes": len(data.phenotypes),
        "n_go_terms": len(data.go_terms),
        "config": {
            "metric": cfg.metric,
            "topk": cfg.topk,
            "rwr": {
                "alpha": cfg.rwr_alpha,
                "max_iter": cfg.rwr_max_iter,
                "tol": cfg.rwr_tol,
            },
            "embedding": {
                "dim": cfg.emb_dim,
                "reducer": cfg.emb_reducer,
                "random_state": cfg.random_state,
            },
            "fuse_weights": cfg.fuse_weights,
            "fusion": "pairwise_coverage_normalized (main) + fixed_div3 (ablation file)",
            "use_homo_gene_go": use_homo_gene_go,
            "filter_go_bp": filter_go_bp,
        },
        "fusion_stats": fusion_stats,
        "rgcn_integration": {
            "as_node_features": "Use disease_sim_fused.npy as disease node initial features: X_d = S_fused (N_d x N_d) or its reduced embedding Z (N_d x d).",
            "as_relations": "Create a disease-disease relation type (e.g., 'disease_similarity') with edges (i,j) where S_fused[i,j] > 0 (or top-k), using edge weight as relation weight in R-GCN message passing.",
        },
    }

    with (out_dir / "multisource_dsim_meta.json").open("w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser()
    p.add_argument("--datasets_dir", type=str, default="data/raw")
    p.add_argument("--out_dir", type=str, default="outputs_dsim")

    p.add_argument("--metric", type=str, default="cosine", choices=["cosine", "jaccard"])
    p.add_argument("--topk", type=int, default=200)

    p.add_argument("--rwr_alpha", type=float, default=0.5)
    p.add_argument("--rwr_max_iter", type=int, default=200)
    p.add_argument("--rwr_tol", type=float, default=1e-8)

    p.add_argument("--emb_dim", type=int, default=600)
    p.add_argument("--emb_reducer", type=str, default="svd", choices=["svd", "pca"])
    p.add_argument("--random_state", type=int, default=0)

    p.add_argument("--use_homo_gene_go", action="store_true")
    p.add_argument("--no_filter_go_bp", action="store_true")

    p.add_argument("--fuse_weights", type=str, default="")
    return p


def main() -> None:
    args = build_argparser().parse_args()

    fuse_weights: Optional[Tuple[float, float, float]]
    if args.fuse_weights:
        parts = [float(x) for x in args.fuse_weights.split(",")]
        if len(parts) != 3:
            raise ValueError("--fuse_weights must be 3 comma-separated floats: w_gene,w_go,w_pheno")
        fuse_weights = (parts[0], parts[1], parts[2])
    else:
        fuse_weights = None

    cfg = MultiSourceDiseaseSimilarityConfig(
        metric=args.metric,
        topk=int(args.topk) if args.topk > 0 else None,
        rwr_alpha=float(args.rwr_alpha),
        rwr_max_iter=int(args.rwr_max_iter),
        rwr_tol=float(args.rwr_tol),
        emb_dim=int(args.emb_dim),
        emb_reducer=args.emb_reducer,
        random_state=int(args.random_state),
        fuse_weights=fuse_weights,
    )

    run_multisource_dsim(
        datasets_dir=PROJECT_ROOT / args.datasets_dir,
        out_dir=PROJECT_ROOT / args.out_dir,
        cfg=cfg,
        use_homo_gene_go=bool(args.use_homo_gene_go),
        filter_go_bp=not bool(args.no_filter_go_bp),
    )


if __name__ == "__main__":
    main()
