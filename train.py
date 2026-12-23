from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from matplotlib import pyplot as plt
from torch_geometric.data import HeteroData
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score, precision_score, recall_score
from models.HeteroRGCN import HeteroRGCN
from models.BiGraphCoEvolve import BiGraphCoEvolve
import os
import json
import argparse
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple
from sklearn.metrics import accuracy_score
from collections import defaultdict
from graph_enhancement import (
    build_multi_source_similarity,
    high_order_reconstruction_gene_disease,
    high_order_diffusion_disease_similarity,
)
import time
import random
from typing import Any

# ===================== 数据转换（适配 hetero_graph_builder 输出） =====================
def payload_to_heterodata(payload, device="cuda", feat_dim: int = 128):
    """将 hetero_graph_builder 输出的 payload(dict) 转为 PyG HeteroData。"""
    hetero_data = HeteroData()

    node2id = payload.get("node2id")
    id2node = payload.get("id2node")
    relation2id = payload.get("relation2id")
    edge_list = payload.get("edge_list")
    if not isinstance(node2id, dict) or not isinstance(id2node, dict) or not isinstance(relation2id, dict) or not isinstance(edge_list, list):
        raise ValueError("payload format mismatch: expect node2id/id2node/relation2id/edge_list")

    # 1) 全局 id -> (type, raw_id)
    global_type: Dict[int, str] = {}
    for gid, node_key in id2node.items():
        try:
            gid_int = int(gid)
        except Exception:
            continue
        if isinstance(node_key, str) and ":" in node_key:
            ntype = node_key.split(":", 1)[0]
        else:
            ntype = "unknown"
        global_type[gid_int] = ntype

    # 2) 为 PyG 构建每种节点类型的局部连续 id
    type_to_global_ids: Dict[str, List[int]] = {}
    for gid_int, ntype in global_type.items():
        type_to_global_ids.setdefault(ntype, []).append(gid_int)
    for ntype in type_to_global_ids:
        type_to_global_ids[ntype].sort()

    global_to_local: Dict[int, int] = {}
    for ntype, gids in type_to_global_ids.items():
        for local_id, gid in enumerate(gids):
            global_to_local[gid] = local_id

    # 3) 初始化节点特征
    # 尝试加载 multi-source fused disease similarity 作为 disease 节点特征（SVD 降维）
    project_root = Path(__file__).resolve().parent
    dsim_dir = project_root / "outputs_dsim"
    # 允许通过环境变量切换到消融版本（例如成对覆盖归一化 vs 常数除以 3）
    fused_path = dsim_dir / os.environ.get("DSIM_FUSED_FILE", "disease_sim_fused.npy")
    map_path = dsim_dir / "disease_to_idx.json"

    disease_emb_matrix = None
    if fused_path.exists() and map_path.exists():
        try:
            S = np.load(str(fused_path))
            with open(str(map_path), "r", encoding="utf-8") as f:
                disease_to_idx = json.load(f)
            # 降维：使用 scipy.sparse.linalg.svds 获取 top-k 奇异向量
            k = min(int(feat_dim), max(1, min(S.shape) - 1))
            try:
                from scipy.sparse.linalg import svds

                u, s, vt = svds(S, k=k)
                order = np.argsort(-s)
                u = u[:, order]
                s = s[order]
                disease_emb_matrix = (u * s[np.newaxis, :]).astype(np.float32)
            except Exception:
                # fallback to full SVD
                U, Sigma, VT = np.linalg.svd(S, full_matrices=False)
                take = min(k, U.shape[1])
                disease_emb_matrix = (U[:, :take] * Sigma[:take][np.newaxis, :]).astype(np.float32)

            # 如果降维结果列数少于 feat_dim，右侧填零
            if disease_emb_matrix.shape[1] < feat_dim:
                pad = np.zeros((disease_emb_matrix.shape[0], feat_dim - disease_emb_matrix.shape[1]), dtype=np.float32)
                disease_emb_matrix = np.hstack([disease_emb_matrix, pad])

            # 行归一化
            norms = np.linalg.norm(disease_emb_matrix, axis=1, keepdims=True)
            norms[norms == 0.0] = 1.0
            disease_emb_matrix = (disease_emb_matrix / norms).astype(np.float32)

        except Exception:
            disease_emb_matrix = None

    for ntype, gids in type_to_global_ids.items():
        num_nodes = len(gids)
        if ntype == "disease":
            x = torch.zeros(num_nodes, feat_dim, device=device)
            if disease_emb_matrix is not None:
                # id2node: global_id -> raw_key like 'disease:C0000731'
                for local_idx, gid in enumerate(gids):
                    node_key = id2node.get(gid)
                    if not isinstance(node_key, str):
                        continue
                    if ":" in node_key:
                        raw_id = node_key.split(":", 1)[1]
                    else:
                        raw_id = node_key
                    # disease_to_idx may map raw_id -> idx
                    try:
                        idx = int(disease_to_idx.get(raw_id))
                    except Exception:
                        idx = None
                    if idx is None:
                        continue
                    if 0 <= idx < disease_emb_matrix.shape[0]:
                        x[local_idx] = torch.from_numpy(disease_emb_matrix[idx]).to(device)
        elif ntype == "gene":
            x = torch.zeros(num_nodes, feat_dim, device=device)
        else:
            x = torch.randn(num_nodes, feat_dim, device=device)
        hetero_data[ntype].x = x

    # build local->global mapping per node type for explainability
    local_to_global: Dict[str, Dict[int, int]] = {}
    for ntype, gids in type_to_global_ids.items():
        local_to_global[ntype] = {local_idx: int(gid) for local_idx, gid in enumerate(gids)}

    # 4) relation id -> relation name
    inv_rel: Dict[int, str] = {}
    for rname, rid in relation2id.items():
        if isinstance(rid, int):
            inv_rel[rid] = rname

    # 5) 构建 edge_index（并保留可选的 edge weights 用于 reweight 模式）
    edge_index_dict: Dict[Tuple[str, str, str], List[List[int]]] = {}
    edge_weight_dict: Dict[Tuple[str, str, str], List[float]] = {}
    # 支持从 payload 中读取显式的边权映射：
    # payload['edge_weight_map'] 可以是 dict，键为 (src_gid, dst_gid, rel_id) 三元组（int）或字符串 "s:t:r"，值为 float 权重。
    edge_weight_map = payload.get("edge_weight_map", {}) if isinstance(payload, dict) else {}
    for triple in edge_list:
        if not (isinstance(triple, tuple) or isinstance(triple, list)) or len(triple) != 3:
            continue
        s, t, rid = triple
        if not isinstance(s, int) or not isinstance(t, int) or not isinstance(rid, int):
            continue
        src_type = global_type.get(s)
        dst_type = global_type.get(t)
        rel_name = inv_rel.get(rid)
        if src_type is None or dst_type is None or rel_name is None:
            continue
        src_local = global_to_local.get(s)
        dst_local = global_to_local.get(t)
        if src_local is None or dst_local is None:
            continue

        key = (src_type, rel_name, dst_type)
        if key not in edge_index_dict:
            edge_index_dict[key] = [[], []]
            edge_weight_dict[key] = []
        edge_index_dict[key][0].append(src_local)
        edge_index_dict[key][1].append(dst_local)
        # default weight for original edges = 1.0, but prefer payload-provided mapping when available
        weight = 1.0
        try:
            # try tuple key
            w = None
            if isinstance(edge_weight_map, dict):
                w = edge_weight_map.get((int(s), int(t), int(rid)))
                if w is None:
                    w = edge_weight_map.get(f"{int(s)}:{int(t)}:{int(rid)}")
            if isinstance(w, (int, float)):
                weight = float(w)
        except Exception:
            weight = 1.0
        edge_weight_dict[key].append(weight)

    # HNR logic has been moved to graph_enhancement.high_order_reconstruction_gene_disease
    # and high_order_diffusion_disease_similarity. Perform enhancements at payload level
    # before calling `payload_to_heterodata()` (see train.main()).

    # convert to torch tensors; if weights were computed, attach as edge_attr['weight']
    for key, (src_list, dst_list) in edge_index_dict.items():
        if len(src_list) == 0:
            continue
        edge_index = torch.tensor([src_list, dst_list], dtype=torch.long, device=device)
        hetero_data[key].edge_index = edge_index
        weights = edge_weight_dict.get(key)
        if isinstance(weights, list) and len(weights) == edge_index.size(1):
            try:
                hetero_data[key].edge_attr = {"weight": torch.tensor(weights, dtype=torch.float32, device=device)}
            except Exception:
                pass

    return hetero_data.to(device)

def generate_data_cleanliness_report(payload: dict, similarity_strategy: str, dsim_out_dir: str = "outputs_dsim") -> None:
    """Generate a data cleanliness & leakage report (prints only).

    This function does not modify payload or training logic.
    """
    print("\n===== DATA CLEANLINESS & LEAKAGE REPORT =====\n")

    # basic payload checks
    node2id = payload.get("node2id", {})
    id2node = payload.get("id2node", {})
    relation2id = payload.get("relation2id", {})
    edge_list = payload.get("edge_list", [])

    # build type -> sorted global ids mapping (same logic as payload_to_heterodata)
    global_type = {}
    for gid, node_key in id2node.items():
        try:
            gid_int = int(gid)
        except Exception:
            continue
        if isinstance(node_key, str) and ":" in node_key:
            ntype = node_key.split(":", 1)[0]
        else:
            ntype = "unknown"
        global_type[gid_int] = ntype

    type_to_global_ids = {}
    for gid, t in global_type.items():
        type_to_global_ids.setdefault(t, []).append(gid)
    for t in type_to_global_ids:
        type_to_global_ids[t].sort()

    # local->global maps per node type
    local_to_global = {t: {i: gid for i, gid in enumerate(gids)} for t, gids in type_to_global_ids.items()}

    # build HeteroData on CPU for checks
    try:
        data = payload_to_heterodata(payload, device="cpu")
    except Exception as e:
        print(f"Failed to convert payload to HeteroData for checks: {e}")
        return

    # extract full positive gene-disease edge_index
    try:
        full_pos = data['gene', 'gene_disease', 'disease'].edge_index
    except Exception:
        print("No gene<->disease edges found in payload; aborting some checks.")
        full_pos = torch.empty((2, 0), dtype=torch.long)

    # helper to convert tensor edge_index to set of pairs
    def to_set(eidx: torch.Tensor):
        if eidx is None or eidx.numel() == 0:
            return set()
        return set((int(g), int(d)) for g, d in zip(eidx[0].tolist(), eidx[1].tolist()))

    full_pos_set = to_set(full_pos)

    # Split train/test by node (same as training) for checking only
    torch.manual_seed(42)
    train_pos, test_pos = train_test_split_by_node(full_pos, ratio=0.5)

    # create a small val split (10% of train) for checks (does not affect training)
    train_idx_count = train_pos.size(1)
    val_count = max(0, int(train_idx_count * 0.1))
    train_indices = list(range(train_idx_count))
    random.Random(42).shuffle(train_indices)
    val_indices = set(train_indices[:val_count])
    keep_indices = [i for i in train_indices if i not in val_indices]

    if val_count > 0:
        val_pos = train_pos[:, list(val_indices)] if isinstance(train_pos, torch.Tensor) else torch.empty((2,0), dtype=torch.long)
        train_pos_only = train_pos[:, keep_indices]
    else:
        val_pos = torch.empty((2, 0), dtype=torch.long)
        train_pos_only = train_pos

    # generate negatives for each set (on CPU)
    all_pos_set = _edge_pairs_to_set(full_pos)
    num_genes = int(data['gene'].x.size(0)) if 'gene' in data.node_types else 0

    train_neg = random_negative_sampling(train_pos_only, num_genes, torch.device('cpu'), all_pos_set, neg_ratio=1)
    val_neg = random_negative_sampling(val_pos, num_genes, torch.device('cpu'), all_pos_set, neg_ratio=1)
    test_neg = random_negative_sampling(test_pos, num_genes, torch.device('cpu'), all_pos_set, neg_ratio=1)

    # convert to sets
    train_pos_set = to_set(train_pos_only)
    val_pos_set = to_set(val_pos)
    test_pos_set = to_set(test_pos)
    train_neg_set = to_set(train_neg)
    val_neg_set = to_set(val_neg)
    test_neg_set = to_set(test_neg)

    # Section 1: Data split checks
    print("\n--- Section I: Data Split Checks ---")
    def print_intersection(a_set, b_set, name_a, name_b):
        inter = a_set & b_set
        print(f"{name_a} ∩ {name_b}: {len(inter)}")
        if len(inter) > 0:
            print("WARNING: non-empty intersection detected")

    print_intersection(train_pos_set, test_pos_set, 'train_pos', 'test_pos')
    print_intersection(train_pos_set, val_pos_set, 'train_pos', 'val_pos')
    print_intersection(val_pos_set, test_pos_set, 'val_pos', 'test_pos')
    print_intersection(train_neg_set, test_neg_set, 'train_neg', 'test_neg')
    print_intersection(train_pos_set, test_neg_set, 'train_pos', 'test_neg')

    print(f"Sizes: train_pos={len(train_pos_set)}, val_pos={len(val_pos_set)}, test_pos={len(test_pos_set)}")
    print(f"Neg sizes: train_neg={len(train_neg_set)}, val_neg={len(val_neg_set)}, test_neg={len(test_neg_set)}")

    # Section 2: Similarity construction leakage
    print("\n--- Section II: Similarity Construction Leakage Checks ---")
    strategy = str(similarity_strategy).lower()
    print(f"Similarity strategy used for training: {strategy}")
    if strategy == 'single_gene':
        print("single_gene: disease similarity in training is built from train_pos only (gene->disease edges from training set).")
        print(f"train_pos edges used for similarity: {train_pos_only.size(1)}")
    else:
        # multi-source: inspect outputs_dsim
        dsim_dir = Path(dsim_out_dir)
        map_path = dsim_dir / 'disease_to_idx.json'
        fused_path = dsim_dir / 'disease_sim_fused.npy'
        if not map_path.exists() or not fused_path.exists():
            print(f"Multi-source similarity files missing at {dsim_dir}; cannot fully verify leakage.")
        else:
            try:
                with map_path.open('r', encoding='utf-8') as f:
                    dsim_map = json.load(f)
                dsim_diseases = set(str(k) for k in dsim_map.keys())
                payload_diseases = set(k.split(':',1)[1] for k in node2id.keys() if isinstance(k, str) and k.startswith('disease:'))
                print(f"multisource fused disease count: {len(dsim_diseases)}; payload disease count: {len(payload_diseases)}")
                if not dsim_diseases.issubset(payload_diseases):
                    print("WARNING: fused similarity includes diseases not present in payload. It may have been built from full/raw data.")
                else:
                    print("fused similarity disease set is subset of payload diseases (no immediate mismatch detected).")
                # count non-zero similarity entries
                S = np.load(str(fused_path))
                nonzero = np.count_nonzero(np.isfinite(S) & (S > 0))
                print(f"Fused similarity matrix non-zero entries: {nonzero} (note: matrix is dense NxN)")
            except Exception as e:
                print(f"Failed to inspect fused similarity: {e}")

    # Section 3: Negative sample reasonableness
    print("\n--- Section III: Negative Sample Reasonableness ---")
    total_pos = len(full_pos_set)
    total_neg = len(train_neg_set) + len(val_neg_set) + len(test_neg_set)
    print(f"Total positives (all): {total_pos}")
    print(f"Neg/Pos counts (train/val/test): {len(train_neg_set)}/{len(val_neg_set)}/{len(test_neg_set)}")
    pos_vs_neg_ratio = (len(train_neg_set) / max(1, len(train_pos_set))) if len(train_pos_set) > 0 else float('inf')
    print(f"Train neg/pos ratio (approx): {pos_vs_neg_ratio:.2f}")

    # future positive risk: any negative sampled equals a positive in other splits
    future_risks = []
    if len(train_neg_set & test_pos_set) > 0:
        future_risks.append('train_neg ∩ test_pos')
    if len(train_neg_set & val_pos_set) > 0:
        future_risks.append('train_neg ∩ val_pos')
    if future_risks:
        print("WARNING: Potential future-positive-as-negative detected:", ", ".join(future_risks))
    else:
        print("No obvious future-positive-as-negative detected in sampled negatives.")

    # Section 4: Random label robustness test (3 epochs)
    print("\n--- Section IV: Random Label Robustness Test ---")
    try:
        # prepare a copy of data for the quick test
        data_copy = data
        # in training the model replaces gene-disease edges with train_pos_only
        data_copy['gene', 'gene_disease', 'disease'].edge_index = train_pos_only
        data_copy['disease', 'disease_gene', 'gene'].edge_index = train_pos_only.flip(0)
        data_copy._mp_edge_index_dict = build_message_passing_edge_index_dict(data_copy, include_gene_disease=True)

        in_dims = {ntype: data_copy[ntype].x.size(1) for ntype in data_copy.node_types}
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        rgcn = DSFRGCN(metadata=data_copy.metadata(), in_dims=in_dims).to(device)
        predictor = GeneDiseaseLinkPredictor(emb_dim=128).to(device)
        optim = torch.optim.AdamW(list(rgcn.parameters()) + list(predictor.parameters()), lr=1e-4)

        torch.manual_seed(123)
        random.Random(123).shuffle([])

        epochs_small = 3
        for ep in range(epochs_small):
            rgcn.train()
            optim.zero_grad()
            out = rgcn(data_copy.x_dict, data_copy._mp_edge_index_dict)
            gene_emb = out['gene'].to(device)
            disease_emb = out['disease'].to(device)

            pos_logits = predictor(gene_emb, disease_emb, train_pos_only.to(device))
            neg_logits = predictor(gene_emb, disease_emb, train_neg.to(device))

            # create randomized labels for training (simulate shuffled train labels)
            n_pos = pos_logits.numel()
            n_neg = neg_logits.numel()
            total = n_pos + n_neg
            rand_labels = torch.randint(0, 2, (total,), dtype=torch.float32, device=device)
            logits = torch.cat([pos_logits, neg_logits])
            loss = F.binary_cross_entropy_with_logits(logits, rand_labels)
            loss.backward()
            optim.step()

        # evaluate on true test set
        val_loss, auc_rand, aupr_rand, acc_rand, f1_rand = evaluate(rgcn, predictor, data_copy, test_pos.to(device), device)
        print(f"Random-label test AUC (after {epochs_small} epochs): {auc_rand:.4f}")
        if auc_rand > 0.6:
            print("WARNING: Possible structural leakage (AUC > 0.6 with randomized train labels)")
    except Exception as e:
        print(f"Random-label robustness test failed: {e}")

    # Section 5: Graph structure statistics
    print("\n--- Section V: Graph Structure Statistics ---")
    # node counts
    for ntype in data.node_types:
        try:
            cnt = int(data[ntype].x.size(0))
        except Exception:
            cnt = 0
        print(f"Node type '{ntype}': {cnt}")

    # edge counts per relation
    print_relation_edge_stats(payload, title="Payload relation counts (summary)")

    # degree stats for disease nodes
    # accumulate degree across all edge_index_dict entries
    deg = defaultdict(int)
    for etype, eidx in data.edge_index_dict.items():
        if not isinstance(etype, tuple) or len(etype) != 3:
            continue
        src, rel, dst = etype
        src_ids = eidx[0].tolist() if hasattr(eidx, 'size') and eidx.numel() > 0 else []
        dst_ids = eidx[1].tolist() if hasattr(eidx, 'size') and eidx.numel() > 0 else []
        if dst == 'disease':
            for d in dst_ids:
                deg[int(d)] += 1
        if src == 'disease':
            for s in src_ids:
                deg[int(s)] += 1

    if deg:
        degrees = list(deg.values())
        avg_deg = float(np.mean(degrees))
        max_deg = int(max(degrees))
        sup_threshold = avg_deg * 10.0
        sup_nodes = [nid for nid, d in deg.items() if d > sup_threshold]
        print(f"Disease average degree: {avg_deg:.2f}")
        print(f"Disease max degree: {max_deg}")
        print(f"Super-nodes (degree > 10x avg): {len(sup_nodes)}")
        if sup_nodes:
            print(f"Example super-node local ids: {sup_nodes[:5]}")
    else:
        print("No degree information available for disease nodes.")

    print("\n===== END OF DATA CLEANLINESS REPORT =====\n")


def _filter_edges_by_relation_name(payload: dict, drop_relation_names: set) -> dict:
    relation2id = payload.get("relation2id", {})
    edge_list = payload.get("edge_list", [])
    if not isinstance(relation2id, dict) or not isinstance(edge_list, list):
        return payload

    drop_ids = set()
    for name in drop_relation_names:
        rid = relation2id.get(name)
        if isinstance(rid, int):
            drop_ids.add(rid)

    if not drop_ids:
        return payload

    new_edges = []
    for e in edge_list:
        if not (isinstance(e, tuple) or isinstance(e, list)) or len(e) != 3:
            continue
        if e[2] in drop_ids:
            continue
        new_edges.append((int(e[0]), int(e[1]), int(e[2])))

    new_payload = dict(payload)
    new_payload["edge_list"] = new_edges
    return new_payload


def _build_similarity_edges_from_matrix(
    *,
    payload: dict,
    sim_matrix: np.ndarray,
    disease_to_idx: dict,
    topk: int = 200,
    threshold: float = 0.0,
) -> list[tuple[int, int, int]]:
    node2id = payload.get("node2id", {})
    relation2id = payload.get("relation2id", {})
    if not isinstance(node2id, dict) or not isinstance(relation2id, dict):
        return []

    rel_id = relation2id.get("disease_disease_similarity")
    if not isinstance(rel_id, int):
        return []

    if sim_matrix.ndim != 2 or sim_matrix.shape[0] != sim_matrix.shape[1]:
        return []

    n = int(sim_matrix.shape[0])
    if n == 0:
        return []

    k = int(topk)
    k = max(0, min(k, n - 1))
    thr = float(threshold)

    idx_to_disease: dict[int, str] = {int(v): str(k) for k, v in disease_to_idx.items()}

    edges_set: set[tuple[int, int, int]] = set()
    edges_out: list[tuple[int, int, int]] = []

    for i in range(n):
        row = sim_matrix[i]
        if row.shape[0] != n:
            continue
        row_i = row.copy()
        row_i[i] = -np.inf

        if k > 0:
            idx_part = np.argpartition(row_i, -k)[-k:]
            idx_sorted = idx_part[np.argsort(row_i[idx_part])[::-1]]
            candidates = idx_sorted
        else:
            candidates = np.where(row_i >= thr)[0]

        di = idx_to_disease.get(i)
        if di is None:
            continue
        src_key = f"disease:{di}"
        src_gid = node2id.get(src_key)
        if not isinstance(src_gid, int):
            continue

        for j in candidates:
            j_int = int(j)
            if j_int == i:
                continue
            score = float(row_i[j_int])
            if not np.isfinite(score) or score < thr:
                continue
            dj = idx_to_disease.get(j_int)
            if dj is None:
                continue
            dst_key = f"disease:{dj}"
            dst_gid = node2id.get(dst_key)
            if not isinstance(dst_gid, int):
                continue

            e1 = (int(src_gid), int(dst_gid), int(rel_id))
            e2 = (int(dst_gid), int(src_gid), int(rel_id))
            if e1 not in edges_set:
                edges_set.add(e1)
                edges_out.append(e1)
            if e2 not in edges_set:
                edges_set.add(e2)
                edges_out.append(e2)

    return edges_out


def apply_similarity_mode(
    *,
    payload: dict,
    sim_mode: str,
    dsim_out_dir: str,
    sim_topk: int = 200,
    sim_threshold: float = 0.0,
) -> dict:
    """根据 sim_mode 切换疾病相似性边。

    sim_mode:
    - none: 移除 disease_disease_similarity 边
    - fused: 使用 disease_sim_fused.npy（multi_source_disease_similarity）
    - gene: 使用 disease_sim_gene.npy
    """
    mode = str(sim_mode).lower().strip()

    if mode == "none":
        return _filter_edges_by_relation_name(payload, {"disease_disease_similarity"})

    mat_name_map = {
        "fused": "disease_sim_fused.npy",
        "gene": "disease_sim_gene.npy",
    }
    mat_name = mat_name_map.get(mode)
    if mat_name is None:
        raise ValueError(f"Unknown --sim-mode: {sim_mode}. Choose from none/fused/gene")

    out_dir = Path(dsim_out_dir)
    mat_path = out_dir / mat_name
    map_path = out_dir / "disease_to_idx.json"
    if not mat_path.exists() or not map_path.exists():
        raise FileNotFoundError(f"Missing similarity outputs: {mat_path} or {map_path}")

    with map_path.open("r", encoding="utf-8") as f:
        disease_to_idx = json.load(f)
    if not isinstance(disease_to_idx, dict):
        raise ValueError("disease_to_idx.json format mismatch")

    sim_matrix = np.load(str(mat_path))

    base = _filter_edges_by_relation_name(payload, {"disease_disease_similarity"})
    sim_edges = _build_similarity_edges_from_matrix(
        payload=base,
        sim_matrix=sim_matrix,
        disease_to_idx=disease_to_idx,
        topk=int(sim_topk),
        threshold=float(sim_threshold),
    )

    new_payload = dict(base)
    new_payload["edge_list"] = list(base.get("edge_list", [])) + sim_edges
    return new_payload


def _filter_payload_keep_diseases_from_dsim(payload: dict, disease_raw_id_set: set) -> dict:
    """Return a new payload that only keeps disease nodes whose raw ids are in disease_raw_id_set.

    - Removes `node2id` entries for diseases not in the set.
    - Removes corresponding `id2node` entries.
    - Removes edges in `edge_list` that touch filtered-out disease gids.
    - Filters `edge_weight_map` entries accordingly when present.
    """
    if not isinstance(payload, dict):
        return payload

    node2id = payload.get("node2id", {})
    id2node = payload.get("id2node", {})
    edge_list = payload.get("edge_list", [])

    if not isinstance(node2id, dict) or not isinstance(id2node, dict) or not isinstance(edge_list, list):
        return payload

    # Build new node2id keeping only diseases in disease_raw_id_set and all non-disease nodes
    new_node2id: dict = {}
    allowed_gids: set = set()
    for node_key, gid in node2id.items():
        try:
            gid_int = int(gid)
        except Exception:
            continue
        if isinstance(node_key, str) and node_key.startswith("disease:"):
            raw = node_key.split(":", 1)[1]
            if raw in disease_raw_id_set:
                new_node2id[node_key] = gid_int
                allowed_gids.add(gid_int)
        else:
            new_node2id[node_key] = gid_int
            allowed_gids.add(gid_int)

    # Filter id2node to only allowed gids
    new_id2node = {str(gid): nid for gid, nid in id2node.items() if int(gid) in allowed_gids}

    # Filter edge_list: keep edges whose both endpoints are in allowed_gids
    new_edge_list: list = []
    for e in edge_list:
        if not (isinstance(e, (tuple, list)) and len(e) == 3):
            continue
        s, t, r = e
        try:
            if int(s) in allowed_gids and int(t) in allowed_gids:
                new_edge_list.append((int(s), int(t), int(r)))
        except Exception:
            continue

    new_payload = dict(payload)
    new_payload["node2id"] = new_node2id
    new_payload["id2node"] = new_id2node
    new_payload["edge_list"] = new_edge_list

    # Filter edge_weight_map if present
    wmap = payload.get("edge_weight_map")
    if isinstance(wmap, dict):
        new_wmap = {}
        for k, v in wmap.items():
            try:
                if isinstance(k, tuple) and len(k) == 3:
                    s, t, r = k
                elif isinstance(k, str):
                    parts = k.split(":")
                    s, t, r = int(parts[0]), int(parts[1]), int(parts[2])
                else:
                    continue
                if int(s) in allowed_gids and int(t) in allowed_gids:
                    new_wmap[k] = v
            except Exception:
                continue
        new_payload["edge_weight_map"] = new_wmap

    return new_payload


def _build_disease_similarity_from_gene_edges(
    *,
    gene_disease_edge_index: torch.Tensor,
    num_diseases: int,
    topk: int = 200,
    threshold: float = 0.0,
) -> torch.Tensor:
    """仅基于 gene-disease 关联构建 disease-disease cosine similarity 的 edge_index。

    - disease 的特征向量：其关联的 gene 的 one-hot（稀疏）
    - cosine(d1,d2) = |G1∩G2| / sqrt(|G1||G2|)
    - 只为每个 disease 保留 topk 个最相似邻居（排除 self-loop）
    """
    if gene_disease_edge_index is None or gene_disease_edge_index.numel() == 0:
        return torch.empty((2, 0), dtype=torch.long)

    k = int(topk)
    k = max(0, k)
    thr = float(threshold)

    gene_to_dis = _build_gene_to_diseases(gene_disease_edge_index)
    dis_degree: Dict[int, int] = {}
    for _, dis_set in gene_to_dis.items():
        for d in dis_set:
            dis_degree[d] = dis_degree.get(d, 0) + 1

    pair_intersections: Dict[Tuple[int, int], int] = {}
    for dis_set in gene_to_dis.values():
        dis_list = sorted(dis_set)
        m = len(dis_list)
        if m <= 1:
            continue
        for i in range(m):
            a = dis_list[i]
            for j in range(i + 1, m):
                b = dis_list[j]
                key = (a, b) if a < b else (b, a)
                pair_intersections[key] = pair_intersections.get(key, 0) + 1

    neigh: Dict[int, List[Tuple[int, float]]] = {i: [] for i in range(int(num_diseases))}
    for (a, b), inter in pair_intersections.items():
        da = dis_degree.get(a, 0)
        db = dis_degree.get(b, 0)
        if da == 0 or db == 0:
            continue
        sim = float(inter) / float((da * db) ** 0.5)
        if sim < thr:
            continue
        neigh[a].append((b, sim))
        neigh[b].append((a, sim))

    src: List[int] = []
    dst: List[int] = []
    for d in range(int(num_diseases)):
        items = neigh.get(d, [])
        if not items:
            continue
        items.sort(key=lambda x: x[1], reverse=True)
        keep = items[:k] if k > 0 else items
        for j, _ in keep:
            if j == d:
                continue
            src.append(int(d))
            dst.append(int(j))

    if not src:
        return torch.empty((2, 0), dtype=torch.long)
    return torch.tensor([src, dst], dtype=torch.long)


def print_relation_edge_stats(payload: dict, title: str = "") -> None:
    if title:
        print(f"\n==== {title} ====")

    relation2id = payload.get("relation2id", {})
    edge_list = payload.get("edge_list", [])
    if not isinstance(relation2id, dict) or not isinstance(edge_list, list):
        print("(relation stats) payload format mismatch")
        return

    inv_rel: dict[int, str] = {}
    for name, rid in relation2id.items():
        if isinstance(rid, int):
            inv_rel[rid] = str(name)

    counts: dict[int, int] = {}
    for e in edge_list:
        if not (isinstance(e, tuple) or isinstance(e, list)) or len(e) != 3:
            continue
        r = e[2]
        if not isinstance(r, int):
            continue
        counts[r] = counts.get(r, 0) + 1

    print("Relations:")
    for rid in sorted(inv_rel.keys()):
        name = inv_rel[rid]
        print(f"  {name} (id={rid}): {counts.get(rid, 0)} edges")
    print(f"Total edges: {len(edge_list)}")

# ===================== Link Predictor =====================
class GeneDiseaseLinkPredictor(nn.Module):
    def __init__(self, emb_dim, hidden_dim=128, dropout=0.2, mode="mlp", normalize_gene=False, normalize_disease=False):
        """mode:
            "mlp"       —— 原基线：concat([gene, disease]) -> MLP；
            "bilinear"  —— 双线性打分 <W·g, d> + b，避免疾病只作为常数平移进入打分。
        normalize_gene / normalize_disease: 打分前做 L2 归一化（默认关闭以保持基线/权重兼容）。
        """
        super().__init__()
        self.mode = str(mode).lower()
        self.normalize_gene = bool(normalize_gene)
        self.normalize_disease = bool(normalize_disease)
        if self.mode == "bilinear":
            self.bilinear = nn.Bilinear(emb_dim, emb_dim, 1)
            self.bias = nn.Parameter(torch.zeros(1))
        elif self.mode == "mlp":
            self.mlp = nn.Sequential(
                nn.Linear(emb_dim*2, hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, 1)
            )
        else:
            raise ValueError(f"Unknown predictor mode: {mode}")

    def _prepare(self, gene_emb, disease_emb):
        if self.normalize_gene:
            gene_emb = F.normalize(gene_emb, p=2, dim=1)
        if self.normalize_disease:
            disease_emb = F.normalize(disease_emb, p=2, dim=1)
        return gene_emb, disease_emb

    def forward(self, gene_emb, disease_emb, edge_index):
        gene_emb, disease_emb = self._prepare(gene_emb, disease_emb)
        g = gene_emb[edge_index[0]]
        d = disease_emb[edge_index[1]]
        if self.mode == "bilinear":
            return self.bilinear(g, d).view(-1) + self.bias
        x = torch.cat([g, d], dim=1)
        return self.mlp(x).view(-1)

    def score_all_genes_for_disease(self, gene_emb, disease_emb, disease_id):
        """
        对一个 disease，给所有 gene 打分
        """
        num_genes = gene_emb.size(0)
        gene_ids = torch.arange(num_genes, device=gene_emb.device)
        disease_ids = torch.full((num_genes,), disease_id, device=gene_emb.device)

        edge_index = torch.stack([gene_ids, disease_ids], dim=0)
        return torch.sigmoid(self.forward(gene_emb, disease_emb, edge_index))

# ===================== 数据处理 =====================
def train_test_split_by_node(edge_index, ratio=0.5):
    # 按疾病节点（destination）划分训练/测试集，避免混合基因和疾病的局部 id 空间。
    # edge_index: [2, E] 其中 edge_index[0]=gene_local_id, edge_index[1]=disease_local_id
    unique_diseases = torch.unique(edge_index[1])

    perm = torch.randperm(unique_diseases.size(0))
    split_idx = int(unique_diseases.size(0) * ratio)
    train_diseases = unique_diseases[perm[:split_idx]]
    test_diseases = unique_diseases[perm[split_idx:]]

    train_edges = edge_index[:, torch.isin(edge_index[1], train_diseases)]
    test_edges = edge_index[:, torch.isin(edge_index[1], test_diseases)]

    return train_edges, test_edges

def _edge_pairs_to_set(edge_index: torch.Tensor) -> Set[Tuple[int, int]]:
    if edge_index is None or edge_index.numel() == 0:
        return set()
    src = edge_index[0].tolist()
    dst = edge_index[1].tolist()
    return {(int(g), int(d)) for g, d in zip(src, dst)}

def random_negative_sampling(
    pos_edge_index: torch.Tensor,
    num_genes: int,
    device: torch.device,
    all_pos_set: Set[Tuple[int, int]],
    neg_ratio: int = 1,  # 负样本比例
) -> torch.Tensor:
    num_pos = pos_edge_index.size(1)
    target_neg = int(num_pos * neg_ratio)
    if target_neg <= 0:
        return torch.empty((2, 0), dtype=torch.long, device=device)

    neg_edges = set()

    # 批量生成负样本，直到达到目标数量
    batch_size = max(256, target_neg * 2)
    while len(neg_edges) < target_neg:
        neg_g = torch.randint(0, num_genes, (batch_size,), device=device)
        # 随机从正样本的疾病中采样以保证疾病分布类似
        idx = torch.randint(0, num_pos, (batch_size,), device=device)
        neg_d = pos_edge_index[1][idx]

        for g, d in zip(neg_g.cpu().tolist(), neg_d.cpu().tolist()):
            if (g, d) not in all_pos_set and (g, d) not in neg_edges:
                neg_edges.add((g, d))
            if len(neg_edges) >= target_neg:
                break

    neg_list = list(neg_edges)[:target_neg]
    if not neg_list:
        return torch.empty((2, 0), dtype=torch.long, device=device)
    return torch.tensor(neg_list, dtype=torch.long, device=device).t()

def degree_matched_negative_sampling(
    pos_edge_index: torch.Tensor,
    num_genes: int,
    device: torch.device,
    all_pos_set: Set[Tuple[int, int]],
    gene_degree,
    neg_ratio: int = 1,
    max_tries: int = 20,
) -> torch.Tensor:
    """度数匹配负采样：为每个正样本 (g, d) 采样与 g 度数相同的基因 g'。

    gene_degree 通常是该基因在 gene-disease 图中的已知关联数（“流行度”）。用度数匹配的负样本后，
    模型无法依靠“基因关联越多得分越高”这一捷径获得 AUC 增益。
    """
    if pos_edge_index is None or pos_edge_index.numel() == 0:
        return torch.empty((2, 0), dtype=torch.long, device=device)

    deg = np.asarray(gene_degree, dtype=np.int64)[:num_genes]
    buckets: Dict[int, list] = {}
    for g, dv in enumerate(deg.tolist()):
        buckets.setdefault(int(dv), []).append(g)
    bucket_arr = {k: np.asarray(v, dtype=np.int64) for k, v in buckets.items()}

    src = pos_edge_index[0].cpu().tolist()
    dst = pos_edge_index[1].cpu().tolist()
    target = int(len(src) * neg_ratio)
    neg = []
    for i in range(target):
        g0 = int(src[i % len(src)])
        d = int(dst[i % len(src)])
        cand = bucket_arr[int(deg[g0])]
        for _ in range(max_tries):
            g = int(cand[np.random.randint(cand.size)])
            if (g, d) not in all_pos_set:
                neg.append((g, d))
                break
    if not neg:
        return torch.empty((2, 0), dtype=torch.long, device=device)
    return torch.tensor(neg, dtype=torch.long, device=device).t()


def _build_gene_to_diseases(edge_index: torch.Tensor) -> Dict[int, Set[int]]:
    gene_to_dis: Dict[int, Set[int]] = {}
    if edge_index is None or not hasattr(edge_index, "size") or edge_index.numel() == 0:
        return gene_to_dis
    genes = edge_index[0].tolist()
    diseases = edge_index[1].tolist()
    for g, d in zip(genes, diseases):
        gene_to_dis.setdefault(int(g), set()).add(int(d))
    return gene_to_dis

def build_message_passing_edge_index_dict(data: HeteroData, include_gene_disease: bool = True) -> dict:
    """构造用于 message passing 的子图边：
    - disease-disease similarity 只在 disease 子图中传播（dst=disease）
    - gene-GO、PPI 等只影响 gene embedding（dst=gene）
    - gene<->disease 边默认不参与 message passing（只用于监督 link prediction）
      当 `include_gene_disease=True` 时会把 (gene,disease)/(disease,gene) 边纳入 message passing。
      注意：调用方必须在将训练集边替换到 data['gene','gene_disease','disease'].edge_index 后再构造该字典，
      以避免将测试集边泄露给表示学习过程。
    - go 只允许 gene->gene（PPI)
    """
    mp: dict = {}
    for etype, eidx in data.edge_index_dict.items():
        if not isinstance(etype, tuple) or len(etype) != 3:
            continue
        src, rel, dst = etype

        # 根据参数决定是否包含 gene<->disease 的消息传递
        if not include_gene_disease and ((src == "gene" and dst == "disease") or (src == "disease" and dst == "gene")):
            continue

        # ---------------------- 修改：放宽 disease 子图的边过滤条件 ----------------------
        # disease 子图：保留所有 disease->disease 的边（不限于 similarity）
        if dst == "disease" and src == "disease":
            mp[etype] = eidx
            continue
        # ------------------------------------------------------------------------------

        # gene 子图：保留 gene->gene (PPI) 和 gene->go 等边
        if dst == "gene" or src == "gene":
            mp[etype] = eidx
            continue

        # 其它 dst 类型（例如 phenotype）也保留，避免影响节点嵌入学习
        mp[etype] = eidx

    return mp

@torch.no_grad()
def evaluate(
    rgcn,
    predictor,
    data,
    pos_edge_index,
    device,
    threshold=0.5,
):
    rgcn.eval()
    predictor.eval()
    mp_edge_index_dict = getattr(data, "_mp_edge_index_dict", data.edge_index_dict)
    out = rgcn(data.x_dict, mp_edge_index_dict)
    
    gene_emb = out["gene"]
    disease_emb = out["disease"]

    all_pos_set = _edge_pairs_to_set(getattr(data, "_all_pos_edge_index", pos_edge_index))
    num_genes = int(data["gene"].x.size(0))
    # default neg_ratio for evaluation: 1 (can be changed by caller)
    neg_edge_index = random_negative_sampling(
        pos_edge_index,
        num_genes,
        torch.device(device),
        all_pos_set,
        neg_ratio=1,
    )

    pos_logits = predictor(gene_emb, disease_emb, pos_edge_index)
    neg_logits = predictor(gene_emb, disease_emb, neg_edge_index)

    y = torch.cat([torch.ones_like(pos_logits), torch.zeros_like(neg_logits)])
    logits = torch.cat([pos_logits, neg_logits])

    # use BCEWithLogitsLoss with pos_weight to handle imbalance
    pos_cnt = float(pos_logits.numel()) if pos_logits is not None else 1.0
    neg_cnt = float(neg_logits.numel()) if neg_logits is not None else 1.0
    pos_weight = torch.tensor(max(1.0, neg_cnt / max(1.0, pos_cnt)), device=torch.device(device))
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    try:
        val_loss = float(criterion(logits, y))
    except Exception:
        val_loss = float(F.binary_cross_entropy_with_logits(logits, y))

    pos_score = torch.sigmoid(pos_logits)
    neg_score = torch.sigmoid(neg_logits)

    y_true = np.concatenate([
        np.ones(pos_score.size(0)),
        np.zeros(neg_score.size(0))
    ])
    y_score = np.concatenate([
        pos_score.detach().cpu().numpy(),
        neg_score.detach().cpu().numpy()
    ])

    auc = roc_auc_score(y_true, y_score)
    aupr = average_precision_score(y_true, y_score)
    y_pred = (y_score >= float(threshold)).astype(int)
    acc = accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    return val_loss, auc, aupr, acc, f1

def irm_penalty(logits: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    scale = torch.tensor(1.0, device=logits.device, requires_grad=True)
    loss = F.binary_cross_entropy_with_logits(logits * scale, y)
    g = torch.autograd.grad(loss, [scale], create_graph=True)[0]
    return g.pow(2).sum()

def main(
    data_dict,
    epochs=200,
    lr=1e-3,
    similarity_strategy: str = "single_gene",   
    sim_topk: int = 20,
    sim_threshold: float = 0.0,
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
    neg_ratio: int = 1,
    irm_lambda: float = 0.0,
    external_split=None,
    fold_idx=None
):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    # --- 解耦的预处理：在构建 HeteroData 之前执行高阶重构/扩散（若提供配置） ---
    # 若 payload 中包含 'hnr_config'，在 payload 层执行 gene-disease 的 HNR
    try:
        hnr_cfg = data_dict.pop("hnr_config") if isinstance(data_dict, dict) and "hnr_config" in data_dict else None
    except Exception:
        hnr_cfg = None

    if hnr_cfg:
        print("Applying high-order reconstruction (gene-disease) from payload hnr_config...")
        try:
            data_dict = high_order_reconstruction_gene_disease(data_dict, hnr_cfg)
        except Exception as e:
            print(f"Warning: high_order_reconstruction_gene_disease failed: {e}")

    # 若 payload 中包含 'diffusion_config'，执行 disease-sim 的扩散增强
    try:
        diffusion_cfg = data_dict.pop("diffusion_config") if isinstance(data_dict, dict) and "diffusion_config" in data_dict else None
    except Exception:
        diffusion_cfg = None

    if diffusion_cfg:
        print("Applying disease-sim diffusion augmentation from payload diffusion_config...")
        try:
            beta = float(diffusion_cfg.get("beta", 0.5))
            topk = int(diffusion_cfg.get("topk", 200))
            dsim_out = diffusion_cfg.get("dsim_out_dir", str(Path(__file__).resolve().parent / "outputs_dsim"))
            data_dict = high_order_diffusion_disease_similarity(data_dict, beta=beta, topk=topk, dsim_out_dir=dsim_out)
        except Exception as e:
            print(f"Warning: high_order_diffusion_disease_similarity failed: {e}")

    # 将最终 payload 转为 PyG HeteroData（所有增强必须在此之前完成）
    data = payload_to_heterodata(data_dict, device)

    full_pos_edge_index = data['gene', 'gene_disease', 'disease'].edge_index

    if external_split is not None:
        train_pos, test_pos = external_split
    else:
        # 使用按节点切分的训练和测试集
        train_pos, test_pos = train_test_split_by_node(full_pos_edge_index, ratio=0.5)
    
    train_set = set(zip(train_pos[0].cpu().tolist(), train_pos[1].cpu().tolist()))
    test_set = set(zip(test_pos[0].cpu().tolist(), test_pos[1].cpu().tolist()))

    overlap = train_set & test_set
    if overlap:
        raise ValueError(f"Train and test sets overlap! Overlapping edges: {len(overlap)}")
    else:
        print("Train and test sets are properly separated!")

    # 构建 disease -> positive genes 映射（仅基于 train_pos）
    disease2genes = defaultdict(set)
    for g, d in zip(
        train_pos[0].cpu().tolist(),
        train_pos[1].cpu().tolist()
    ):
        disease2genes[d].add(g)

    # 替换 message passing 用的 gene_disease / disease_gene 边
    data['gene', 'gene_disease', 'disease'].edge_index = train_pos
    data['disease', 'disease_gene', 'gene'].edge_index = train_pos.flip(0)
    data._all_pos_edge_index = full_pos_edge_index

    # 包含 gene<->disease 边用于 message passing（只包含 train_pos 已替换到 data 中，安全）
    data._mp_edge_index_dict = build_message_passing_edge_index_dict(data, include_gene_disease=True)

    strategy = str(similarity_strategy).lower().strip()
    if strategy not in {"multi_source", "single_gene"}:
        raise ValueError("similarity_strategy must be one of: multi_source / single_gene")

    print(f"[Disease Similarity] strategy(in main) = {strategy}")

    if strategy == "single_gene":
        sim_edge_index = _build_disease_similarity_from_gene_edges(
            gene_disease_edge_index=train_pos,
            num_diseases=int(data["disease"].x.size(0)),
            topk=int(sim_topk),
            threshold=float(sim_threshold),
        ).to(device)

        data["disease", "disease_disease_similarity", "disease"].edge_index = sim_edge_index
        data._mp_edge_index_dict = build_message_passing_edge_index_dict(data)

    in_dims = {ntype: data[ntype].x.size(1) for ntype in data.node_types}
    use_coevolve = bool(data_dict.get("co_evolve", False)) if isinstance(data_dict, dict) else False
    use_gating = bool(data_dict.get("use_gating", False)) if isinstance(data_dict, dict) else False
    use_hierarchical_align = bool(data_dict.get("use_hierarchical_align", False)) if isinstance(data_dict, dict) else False
    
    if use_coevolve:
        et = ("disease", "disease_disease_similarity", "disease")
        eidx = data[et].edge_index if et in data.edge_types or hasattr(data, "edge_index_dict") else None
        if eidx is None:
            eidx = data[et].edge_index
        w0 = None
        edge_store = data[et]
        try:
            ea = getattr(edge_store, "edge_attr", None)
            if isinstance(ea, dict) and "weight" in ea:
                w0 = ea["weight"]
            elif torch.is_tensor(ea):
                w0 = ea
        except Exception:
            pass
        if w0 is None:
            try:
                weight_attr = getattr(edge_store, "weight", None)
                if torch.is_tensor(weight_attr):
                    w0 = weight_attr
            except Exception:
                pass
        if w0 is None:
            try:
                edge_label = getattr(edge_store, "edge_label", None)
                if torch.is_tensor(edge_label):
                    w0 = edge_label
            except Exception:
                pass
        if w0 is not None and not torch.is_tensor(w0):
            try:
                w0 = torch.as_tensor(w0, dtype=torch.float32, device=device)
            except Exception:
                w0 = None
        if torch.is_tensor(w0):
            w0 = w0.to(device=device, dtype=torch.float32).view(-1)
            if w0.numel() != eidx.size(1):
                w0 = None
        if w0 is not None:
            finite_mask = torch.isfinite(w0)
            if not bool(finite_mask.all()):
                if bool(finite_mask.any()):
                    fill_value = w0[finite_mask].mean()
                else:
                    fill_value = torch.tensor(0.0, device=device)
                w0 = torch.where(finite_mask, w0, fill_value)
            w0_min = w0.min()
            w0_max = w0.max()
            if torch.isfinite(w0_min) and torch.isfinite(w0_max) and float((w0_max - w0_min).abs().item()) > 1e-12:
                w0 = (w0 - w0_min) / (w0_max - w0_min)
        if w0 is None:
            print("Warning: disease similarity edge weights not found; BiGraphCoEvolve will fall back to topology prior for strong/noise masks.")
        d_in = int(data["disease"].x.size(1))
        rgcn = BiGraphCoEvolve(
            metadata=data.metadata(), 
            in_dims=in_dims, 
            disease_edge_index=eidx, 
            disease_init_weight=w0, 
            d_in_dim=d_in,
            use_gating=use_gating,
            use_hierarchical_align=use_hierarchical_align,
            use_sparsemax=True,
            use_topology_prior=True,
            diversity_weight=0.1,
            lambda_sparse=0.5,
            topology_strength=2.0,
            ranking_weight=0.2,
            ranking_margin=0.05,
            separation_weight=0.5,
            separation_margin=0.05,
            sim_threshold=0.45
        ).to(device)
    else:
        rgcn = HeteroRGCN(metadata=data.metadata(), in_dims=in_dims).to(device)
    predictor = GeneDiseaseLinkPredictor(emb_dim=128).to(device)

    for param in rgcn.parameters():
        param.requires_grad = True

    for param in predictor.parameters():
        param.requires_grad = True

    optimizer = torch.optim.AdamW(
        list(rgcn.parameters()) + list(predictor.parameters()),
        lr=3e-4,  
        weight_decay=5e-5,
        betas=(0.9, 0.999)  # 显式指定AdamW参数，提升稳定性
    )

    # 学习率
    try:
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode='max',
            factor=0.7,
            min_lr=1e-6,
            verbose=True
        )
    except TypeError:
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode='max',
            factor=0.7,
            min_lr=1e-6
        )

    # 早停机制：基于验证集 AUC，耐心等待若干 epoch 的提升后停止训练
    best_auc = -float('inf')
    early_stop_counter = 0
    # early_stop_patience: 如果未通过 main 参数传入，使用默认较大值以允许完整训练
    early_stop_patience = int(data_dict.get('early_stop_patience', 100)) if isinstance(data_dict, dict) else 100

    # 预评估：计算训练/验证损失与分类指标
    val_loss, auc, aupr, acc, f1 = evaluate(
        rgcn, predictor, data, test_pos, device
    )
    print(f"Pre-training Eval | Val Loss: {val_loss:.4f} | AUC: {auc:.4f} | AUPR: {aupr:.4f} | Acc: {acc:.4f} | F1: {f1:.4f}")

    best_metrics = (0.0, 0.0, 0.0) # AUC, AUPR, F1

    for epoch in range(epochs):
        rgcn.train()
        predictor.train()
        optimizer.zero_grad()
        
        # 使用存储好的 mp_edge_index_dict
        mp_edge_index_dict = getattr(data, "_mp_edge_index_dict", data.edge_index_dict)
        out = rgcn(data.x_dict, mp_edge_index_dict)
        
        gene_emb = out["gene"]
        disease_emb = out["disease"]
        
        # 训练集正样本
        pos_logits = predictor(gene_emb, disease_emb, train_pos)
        
        # 训练集负采样（每轮重新采样以增加鲁棒性）
        neg_edge_index = random_negative_sampling(
            train_pos, 
            int(data['gene'].x.size(0)), 
            torch.device(device), 
            all_pos_set,
            neg_ratio=neg_ratio
        )
        neg_logits = predictor(gene_emb, disease_emb, neg_edge_index)
        
        # 组合正负样本
        logits = torch.cat([pos_logits, neg_logits])
        y = torch.cat([torch.ones_like(pos_logits), torch.zeros_like(neg_logits)])
        
        # 基础二元交叉熵损失
        loss = F.binary_cross_entropy_with_logits(logits, y)
        
        # 记录辅助 Loss 用于打印
        aux_loss_dict = {}
        aux_losses_str = ""
        
        # IRM 惩罚项
        if irm_lambda > 0:
            penalty = irm_penalty(logits, y)
            loss = loss + irm_lambda * penalty
            aux_losses_str += f" | IRM: {penalty.item():.4f}"
            
        # BiGraphCoEvolve 特有的辅助 Loss (如果有)
        if hasattr(rgcn, "get_auxiliary_loss") and use_coevolve:
            aux_loss_dict = rgcn.get_auxiliary_loss()
            # 这里的辅助 Loss 已经乘以了各自的系数（在模型内部定义或通过模型参数传入）
            total_aux = sum(aux_loss_dict.values())
            loss = loss + total_aux
            
            # 构建更详细的打印信息
            aux_details = " | ".join([f"{k[:5]}: {v.item():.4f}" for k, v in aux_loss_dict.items()])
            aux_losses_str += f" | {aux_details}"
            
            # 记录权重统计信息
            if hasattr(rgcn, "get_edge_weights"):
                with torch.no_grad():
                    wA, wB = rgcn.get_edge_weights()
                    wA_flat = torch.cat([w.view(-1) for w in wA]) if isinstance(wA, list) else wA.view(-1)
                    w_var = wA_flat.var().item()
                    w_mean = wA_flat.mean().item()
                    sparsity = (wA_flat < 0.1).float().mean().item()
                    aux_losses_str += f" | W-Var: {w_var:.4f} | Sparsity: {sparsity:.4f} | Mean-W: {w_mean:.4f}"
                    
                # 如果有 Gating，记录 Gate 分布
                if hasattr(rgcn, "rgcn") and hasattr(rgcn.rgcn, "gates"):
                    with torch.no_grad():
                        # 取最后一层的 gate 均值作为代表
                        gate_vals = []
                        for gate in rgcn.rgcn.gates:
                            if hasattr(gate, 'last_gate_value'):
                                gate_vals.append(gate.last_gate_value.mean().item())
                        if gate_vals:
                            aux_losses_str += f" | Gate: {np.mean(gate_vals):.4f}"
                
                # 如果有对齐，记录 Gap (A 和 B 的差异)
                if hasattr(rgcn, "last_rank_gap"):
                    aux_losses_str += f" | Rank-Gap: {rgcn.last_rank_gap:.4f}"
                if hasattr(rgcn, "last_gap_A"):
                    aux_losses_str += f" | Gap-A: {rgcn.last_gap_A:.4f}"
                if hasattr(rgcn, "last_gap_B"):
                    aux_losses_str += f" | Gap-B: {rgcn.last_gap_B:.4f}"

        loss.backward()
        optimizer.step()
        
        # 验证步
        val_loss, auc, aupr, acc, f1 = evaluate(
            rgcn, predictor, data, test_pos, device
        )
        
        current_lr = optimizer.param_groups[0]['lr']
        print(f"Epoch {epoch + 1:03d} | LR: {current_lr:.6f} | Train Loss: {loss.item():.4f} | Val Loss: {val_loss:.4f} | AUC: {auc:.4f} | AUPR: {aupr:.4f} | Acc: {acc:.4f} | F1: {f1:.4f}{aux_losses_str}")
        
        scheduler.step(val_loss)
        
        # Early stopping & checkpointing based on AUC (prefer stable generalization)
        if auc > best_auc + 1e-6:
            best_auc = auc
            best_metrics = (auc, aupr, f1)
            early_stop_counter = 0
            
            # 保存最佳模型
            save_name = f"best_model_fold{fold_idx}.pth" if fold_idx is not None else "best_model.pth"
            torch.save({
                'epoch': epoch,
                'rgcn': rgcn.state_dict(),
                'predictor': predictor.state_dict(),
                'optimizer': optimizer.state_dict(),
                'scheduler': scheduler.state_dict(),
                'best_metrics': {'auc': auc, 'aupr': aupr, 'f1': f1, 'val_loss': val_loss}
            }, save_name)
        else:
            early_stop_counter += 1
            if early_stop_counter >= early_stop_patience:
                print(f"Early stopping at epoch {epoch+1} (no AUC improvement for {early_stop_patience} epochs)")
                break

        # step scheduler with current AUC
        try:
            scheduler.step(auc)  # 或者 scheduler.step(val_loss) 取决于你想监控哪个指标
        except Exception:
            pass

        # 输出每个epoch的完整指标
        # get current LR from optimizer (compatible with ReduceLROnPlateau)
        try:
            current_lr = float(optimizer.param_groups[0].get('lr', 0.0))
        except Exception:
            current_lr = 0.0
            
        extra_metrics = ""
        calign_val = cdiversity_val = csparse_val = crank_val = csep_val = 0.0
        weight_var_val = sparsity_val = mean_w_val = mean_gate_val = 0.0
        ranking_gap_val = sim_gap_A_val = sim_gap_B_val = 0.0
        if use_coevolve and aux_loss_dict:
            calign_val = float(aux_loss_dict.get("align", 0.0))
            cdiversity_val = float(aux_loss_dict.get("diversity", 0.0))
            csparse_val = float(aux_loss_dict.get("sparsity", 0.0))
            crank_val = float(aux_loss_dict.get("ranking", 0.0))
            csep_val = float(aux_loss_dict.get("separation", 0.0))
        if hasattr(rgcn, "mean_edge_weight"):
            try:
                weight_var_val = float(rgcn.weight_variance())
                sparsity_val = float(rgcn.weight_sparsity())
                mean_w_val = float(rgcn.mean_edge_weight())
                mean_gate_val = float(rgcn.mean_threshold())
                ranking_gap_val = float(rgcn.ranking_gap())
                sim_gap_A_val = float(rgcn.sim_gap_A())
                sim_gap_B_val = float(rgcn.sim_gap_B())
            except Exception:
                pass
        if calign_val > 0:
            extra_metrics += f" | Align Loss: {calign_val:.4f}"
        if cdiversity_val > 0:
            extra_metrics += f" | Div Loss: {cdiversity_val:.4f}"
        if csparse_val > 0:
            extra_metrics += f" | Sparse Loss: {csparse_val:.4f}"
        if crank_val > 0:
            extra_metrics += f" | Rank Loss: {crank_val:.4f}"
        if csep_val > 0:
            extra_metrics += f" | Sep Loss: {csep_val:.4f}"
        if weight_var_val > 0:
            extra_metrics += f" | W-Var: {weight_var_val:.4f}"
        extra_metrics += f" | Sparsity: {sparsity_val:.4f}"
        extra_metrics += f" | Mean-W: {mean_w_val:.4f}"
        extra_metrics += f" | Gate: {mean_gate_val:.4f}"
        extra_metrics += f" | Rank-Gap: {ranking_gap_val:.4f}"
        extra_metrics += f" | Gap-A: {sim_gap_A_val:.4f}"
        extra_metrics += f" | Gap-B: {sim_gap_B_val:.4f}"
            
        print(
            f"Epoch {epoch + 1:03d} | LR: {current_lr:.6f} | "
            f"Train Loss: {loss.item():.4f} | Val Loss: {val_loss:.4f} | "
            f"AUC: {auc:.4f} | AUPR: {aupr:.4f} | Acc: {acc:.4f} | F1: {f1:.4f}{extra_metrics}"
        )

    # 训练结束后加载最优模型
    checkpoint = torch.load('best_model.pth')
    rgcn.load_state_dict(checkpoint['rgcn'])
    predictor.load_state_dict(checkpoint['predictor'])
    print(f"\nTraining finished! Best model from epoch {checkpoint['epoch']+1}:")
    print(f"Best Val Loss: {checkpoint['best_metrics']['val_loss']:.4f}")
    print(f"Best AUC: {checkpoint['best_metrics']['auc']:.4f}")
    print(f"Best AUPR: {checkpoint['best_metrics']['aupr']:.4f}")
    print(f"Best F1: {checkpoint['best_metrics']['f1']:.4f}")

# ===================== 脚本入口 =====================
if __name__ == "__main__":
    PROJECT_ROOT = Path(os.path.dirname(os.path.abspath(__file__)))

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--graph-version",
        type=str,
        choices=["multi", "single", "no_sim"],
        default="single",
    )
    parser.add_argument(
        "--co_evolve",
        action="store_true",
    )
    parser.add_argument(
        "--use_gating",
        action="store_true",
        help="Use multi-layer gating fusion in CoEvolve model"
    )
    parser.add_argument(
        "--use_hierarchical_align",
        action="store_true",
        help="Use hierarchical layer-wise alignment in CoEvolve model"
    )
    parser.add_argument(
        "--co_align_lambda",
        type=float,
        default=1.0,
    )
    parser.add_argument(
        "--irm_lambda",
        type=float,
        default=0.0,
    )
    parser.add_argument(
        "--n_folds",
        type=int,
        default=1,
        help="Number of folds for cross-validation (default: 1 for single split)"
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=200,
        help="Number of training epochs"
    )
    args = parser.parse_args()
    graph_version = str(args.graph_version)
    irm_lambda_cli = float(args.irm_lambda)

    DSIM_OUT_DIR = str(PROJECT_ROOT / "outputs_dsim")
    SIM_TOPK = 200
    SIM_THRESHOLD = 0.0

    if graph_version == "multi":
        GRAPH_PT = str(PROJECT_ROOT / "processed" / "hetero_multi" / "hetero_graph.pt")
        use_multi_source_similarity = True
        use_single_gene_similarity = False
    elif graph_version == "single":
        GRAPH_PT = str(PROJECT_ROOT / "processed" / "hetero_single" / "hetero_graph.pt")
        use_multi_source_similarity = False
        use_single_gene_similarity = True
    else:
        GRAPH_PT = str(PROJECT_ROOT / "processed" / "hetero_no_sim" / "hetero_graph.pt")
        use_multi_source_similarity = False
        use_single_gene_similarity = False

    EPOCHS = 200

    if bool(use_multi_source_similarity) and bool(use_single_gene_similarity):
        raise ValueError(
            "Similarity switches are mutually exclusive. "
            "Set only one of: use_multi_source_similarity / use_single_gene_similarity"
        )
    if graph_version in {"multi", "single"}:
        if (not bool(use_multi_source_similarity)) and (not bool(use_single_gene_similarity)):
            raise ValueError("You must enable exactly one similarity strategy when using multi/single graph.")

    pt_path = Path(GRAPH_PT)
    if not pt_path.exists():
        raise FileNotFoundError(f"{pt_path} 不存在！")

    data_dict = None
    try:
        data_dict = torch.load(str(pt_path), map_location="cpu", weights_only=False)
        print(f"Loaded payload from: {pt_path}")
    except Exception as e:
        print(f"Failed to load {pt_path}: {e}")
        candidates = []
        alt = pt_path.with_suffix(".pkl")
        if alt.exists():
            candidates.append(alt)
        base = pt_path.parent.parent
        # Remove the wildcard fallback globbing to ensure it loads the exact graph version requested.
        # If it fails to load the .pt, it will only try the .pkl in the same directory.
        tried = [str(pt_path)]
        for c in candidates:
            tried.append(str(c))
            try:
                print(f"Trying fallback payload: {c}")
                data_dict = torch.load(str(c), map_location="cpu", weights_only=False)
                pt_path = Path(c)
                print(f"Loaded payload from: {c}")
                break
            except Exception as e2:
                print(f"Failed to load {c}: {e2}")
        if data_dict is None:
            raise RuntimeError(f"无法加载图数据，尝试过的路径: {tried}")

    # If using multi-source similarity, filter payload to keep only diseases present
    # in outputs_dsim/disease_to_idx.json (precomputed fused similarity).

    # if bool(use_multi_source_similarity):
    #     dsim_map_path = Path(DSIM_OUT_DIR) / "disease_to_idx.json"
    #     if dsim_map_path.exists():
    #         try:
    #             with dsim_map_path.open("r", encoding="utf-8") as f:
    #                 disease_to_idx = json.load(f)
    #             if isinstance(disease_to_idx, dict):
    #                 allowed_raw_ids = set(str(k) for k in disease_to_idx.keys())
    #                 print(f"Filtering payload to diseases present in {dsim_map_path} (keep {len(allowed_raw_ids)} diseases)")
    #                 try:
    #                     data_dict = _filter_payload_keep_diseases_from_dsim(data_dict, allowed_raw_ids)
    #                 except Exception as e:
    #                     print(f"Warning: filtering payload by disease map failed: {e}")
    #             else:
    #                 print(f"Warning: {dsim_map_path} format unexpected, skipping payload filtering")
    #         except Exception as e:
    #             print(f"Warning: failed to read {dsim_map_path}: {e}")
    #     else:
    #         print(f"Warning: {dsim_map_path} not found, cannot filter payload by multi-source similarity")

    print_relation_edge_stats(data_dict, title="Before apply_similarity_mode (graph file)")

    if bool(use_multi_source_similarity):
        print("[Disease Similarity] strategy = multi_source (fused matrix)")
        # multi-source similarity is already encoded in the prebuilt heterogeneous graph
        # (disease_disease_similarity edges). Do not rebuild it here.
        similarity_strategy = "multi_source"
    else:
        print("[Disease Similarity] strategy = single_source (gene-only cosine)")
        similarity_strategy = "single_gene"

    print_relation_edge_stats(data_dict, title="After apply_similarity_mode (graph used for training)")

    data_dict["co_evolve"] = bool(args.co_evolve)
    data_dict["use_gating"] = bool(args.use_gating)
    data_dict["use_hierarchical_align"] = bool(args.use_hierarchical_align)
    
    n_folds = int(args.n_folds)
    if n_folds > 1:
        print(f"Starting {n_folds}-fold cross-validation...")
        all_auc, all_aupr, all_f1 = [], [], []
        
        # 获取所有唯一的疾病节点
        full_data = payload_to_heterodata(data_dict, "cpu")
        full_pos_edge_index = full_data['gene', 'gene_disease', 'disease'].edge_index
        unique_diseases = torch.unique(full_pos_edge_index[1]).tolist()
        np.random.seed(42)
        np.random.shuffle(unique_diseases)
        
        # 划分子集
        fold_size = len(unique_diseases) // n_folds
        for i in range(n_folds):
            print(f"\n{'='*20} Fold {i+1}/{n_folds} {'='*20}")
            test_diseases = set(unique_diseases[i*fold_size : (i+1)*fold_size] if i < n_folds-1 else unique_diseases[i*fold_size:])
            
            # 手动构建 train/test 边索引
            test_mask = torch.tensor([d.item() in test_diseases for d in full_pos_edge_index[1]], dtype=torch.bool)
            train_pos = full_pos_edge_index[:, ~test_mask]
            test_pos = full_pos_edge_index[:, test_mask]
            
            # 运行单次 fold 的训练
            # 注意：这里需要对 main 内部逻辑进行微调，使其支持外部传入 train/test 划分
            auc, aupr, f1 = main(
                data_dict,
                epochs=int(args.epochs),
                similarity_strategy=str(similarity_strategy),
                sim_topk=int(SIM_TOPK),
                sim_threshold=float(SIM_THRESHOLD),
                neg_ratio=1,
                irm_lambda=float(irm_lambda_cli),
                external_split=(train_pos, test_pos),
                fold_idx=i+1
            )
            all_auc.append(auc)
            all_aupr.append(aupr)
            all_f1.append(f1)
            
        print(f"\n{'='*20} Final CV Results {'='*20}")
        print(f"Average AUC: {np.mean(all_auc):.4f} (+/- {np.std(all_auc):.4f})")
        print(f"Average AUPR: {np.mean(all_aupr):.4f} (+/- {np.std(all_aupr):.4f})")
        print(f"Average F1: {np.mean(all_f1):.4f} (+/- {np.std(all_f1):.4f})")
    else:
        main(
            data_dict,
            epochs=int(args.epochs),
            similarity_strategy=str(similarity_strategy),
            sim_topk=int(SIM_TOPK),
            sim_threshold=float(SIM_THRESHOLD),
            neg_ratio=1,
            irm_lambda=float(irm_lambda_cli),
        )
