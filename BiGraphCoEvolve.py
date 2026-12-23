import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import HeteroConv, GraphConv, SAGEConv
from torch_geometric.utils import degree

def sparsemax(logits, dim=-1):
    """Sparsemax activation for sparse attention (replaces softmax)."""
    logits_shifted = logits - logits.max(dim=dim, keepdim=True)[0]
    sorted_logits, _ = torch.sort(logits_shifted, dim=dim, descending=True)
    cumsum = torch.cumsum(sorted_logits, dim=dim)
    k = torch.arange(1, logits.size(dim) + 1, device=logits.device, dtype=logits.dtype)
    if dim == -1:
        k = k.view(1, -1)
    support = (1 + k * sorted_logits) > cumsum
    k_z = support.sum(dim=dim, keepdim=True).float()
    tau = (cumsum.gather(dim, (k_z - 1).long()) - 1) / k_z
    output = torch.clamp(logits_shifted - tau, min=0)
    return output

def compute_common_neighbors(edge_index, num_nodes):
    """Compute common neighbor counts for topology consistency.
    Returns a tensor of shape [num_edges] with common neighbor counts."""
    device = edge_index.device
    src, dst = edge_index[0], edge_index[1]
    
    adj = torch.zeros((num_nodes, num_nodes), device=device, dtype=torch.float32)
    adj[src, dst] = 1.0
    adj[dst, src] = 1.0
    
    common_neighbors = torch.zeros(edge_index.size(1), device=device)
    for i in range(edge_index.size(1)):
        s, d = src[i].item(), dst[i].item()
        common_neighbors[i] = (adj[s] * adj[d]).sum()
    
    return common_neighbors

class GatingUnit(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        self.gate_proj = nn.Linear(hidden_dim * 2, hidden_dim)
        
    def forward(self, h_hetero, h_sim):
        g = torch.sigmoid(self.gate_proj(torch.cat([h_hetero, h_sim], dim=-1)))
        # store last gate for external analysis (eval-only use)
        try:
            # keep as tensor (on same device) for immediate cosine computations
            self._last_g = g
        except Exception:
            self._last_g = None
        return g * h_hetero + (1 - g) * h_sim

class CoEvolveRGCN(nn.Module):
    def __init__(self, metadata, in_dims, hidden_dim=64, out_dim=128, num_layers=2, dropout=0.2, use_gating=False, conv_edge_types=None, use_residual=False, fusion_mode="layerwise"):
        super().__init__()
        self.node_types, self.edge_types = metadata
        self.dropout = dropout
        self.use_gating = use_gating
        # fusion_mode: layerwise = 每层融合后回灌下一层（默认）；terminal = 只在解码前融合
        self.fusion_mode = fusion_mode
        # 可选：只为实际参与消息传递的边类型建卷积，避免未使用边类型的 LazyLinear 参数一直未初始化
        self.conv_edge_types = list(conv_edge_types) if conv_edge_types is not None else list(self.edge_types)
        self.input_proj = nn.ModuleDict({ntype: nn.Linear(in_dims[ntype], hidden_dim) for ntype in self.node_types})
        
        self.convs = nn.ModuleList()
        self.sim_convs = nn.ModuleList() if use_gating else None
        self.gates = nn.ModuleList() if use_gating else None
        
        for _ in range(num_layers):
            conv_dict = {}
            for etype in self.conv_edge_types:
                src, rel, dst = etype
                if src == "disease" and dst == "disease":
                    conv_dict[etype] = GraphConv((-1, -1), hidden_dim, aggr="add")
                else:
                    conv_dict[etype] = GraphConv((-1, -1), hidden_dim, aggr="add")
            self.convs.append(HeteroConv(conv_dict, aggr="sum"))
            
            if use_gating:
                self.sim_convs.append(GraphConv(hidden_dim, hidden_dim, aggr="add"))
                self.gates.append(GatingUnit(hidden_dim))
                
        self.output_proj = nn.ModuleDict({ntype: nn.Linear(hidden_dim, out_dim) for ntype in self.node_types})
        # 残差：把原始输入特征直接投影到输出维度，避免“零输入 → 首层完全同构 → 秩 1 塌缩”
        self.use_residual = use_residual
        if use_residual:
            self.residual_proj = nn.ModuleDict({ntype: nn.Linear(in_dims[ntype], out_dim) for ntype in self.node_types})

    def forward(self, x_dict, edge_index_dict, edge_weight_dict=None, sim_edge_index=None, sim_edge_weights=None):
        x_in = x_dict
        x_dict = {k: self.input_proj[k](v) for k, v in x_dict.items()}
        disease_embs_per_layer = []
        last_fused_disease = None
        # gating analysis cache (list of dicts with numpy arrays), cleared each forward
        self.gating_cache = []
        
        for i, conv in enumerate(self.convs):
            layer_edge_weight_dict = edge_weight_dict[i] if isinstance(edge_weight_dict, list) else edge_weight_dict
            if layer_edge_weight_dict is None:
                h_hetero_dict = conv(x_dict, edge_index_dict)
            else:
                h_hetero_dict = conv(x_dict, edge_index_dict, edge_weight_dict=layer_edge_weight_dict)
            
            if self.use_gating and sim_edge_index is not None and sim_edge_weights is not None:
                # Similarity graph convolution for disease nodes
                h_sim_disease = self.sim_convs[i](x_dict["disease"], sim_edge_index, sim_edge_weights[i])
                
                # Gating Fusion
                h_hetero_disease = h_hetero_dict.get("disease", x_dict["disease"])
                h_final_disease = self.gates[i](h_hetero_disease, h_sim_disease)
                if self.fusion_mode != "terminal":
                    # 逐层反馈：融合结果回灌下一层
                    h_hetero_dict["disease"] = h_final_disease
                last_fused_disease = h_final_disease

                # Eval-time: collect gating analysis for the last layer only
                if not self.training and i == (len(self.convs) - 1):
                    try:
                        g_tensor = getattr(self.gates[i], '_last_g', None)
                        if g_tensor is not None:
                            # compute per-node scalar gate by averaging across feature dim
                            g_val = g_tensor.mean(dim=1)
                        else:
                            g_val = torch.full((h_final_disease.size(0),), 0.0, device=h_final_disease.device)

                        # cosine similarities
                        cos_before = F.cosine_similarity(h_hetero_disease, h_sim_disease, dim=1)
                        cos_after_h = F.cosine_similarity(h_final_disease, h_hetero_disease, dim=1)
                        cos_after_z = F.cosine_similarity(h_final_disease, h_sim_disease, dim=1)

                        # move to cpu numpy for safe accumulation
                        self.gating_cache.append({
                            'g_value': g_val.detach().cpu().numpy(),
                            'cos_before': cos_before.detach().cpu().numpy(),
                            'cos_after_h': cos_after_h.detach().cpu().numpy(),
                            'cos_after_z': cos_after_z.detach().cpu().numpy(),
                        })
                    except Exception:
                        pass

            x_dict = {k: F.relu(v) for k, v in h_hetero_dict.items()}
            x_dict = {k: F.dropout(v, p=self.dropout, training=self.training) for k, v in x_dict.items()}
            
            if "disease" in x_dict:
                if self.fusion_mode == "terminal" and i == (len(self.convs) - 1) and last_fused_disease is not None:
                    disease_embs_per_layer.append(last_fused_disease)
                else:
                    disease_embs_per_layer.append(x_dict["disease"])
                
        out_dict = {k: self.output_proj[k](v) for k, v in x_dict.items()}
        if self.fusion_mode == "terminal" and last_fused_disease is not None:
            out_dict["disease"] = self.output_proj["disease"](last_fused_disease)
        if self.use_residual:
            out_dict = {k: out_dict[k] + self.residual_proj[k](x_in[k]) for k in out_dict}
        return out_dict, disease_embs_per_layer

class BiGraphCoEvolve(nn.Module):
    def __init__(self, metadata, in_dims, disease_edge_index, disease_init_weight=None, d_in_dim=128, rg_hidden=64, rg_out=128, rg_layers=2, sim_hidden=64, sim_out=64, dropout=0.2, use_gating=False, use_hierarchical_align=False, use_sparsemax=True, use_topology_prior=True, diversity_weight=0.1, lambda_sparse=0.5, topology_strength=2.0, ranking_weight=0.2, ranking_margin=0.05, separation_weight=0.5, separation_margin=0.05, sim_threshold=0.45, conv_edge_types=None, use_residual=False, use_disease_id_emb=False, num_diseases=0, flow_mode="both", ablate_sim=False, fusion_mode="layerwise", sparsity_mode="threshold", sparsity_ratio=1.0):
        super().__init__()
        self.disease_etype = ("disease", "disease_disease_similarity", "disease")
        self.use_gating = use_gating
        self.use_hierarchical_align = use_hierarchical_align
        self.use_sparsemax = use_sparsemax
        # 稀疏度控制：threshold = 原可学习标量阈值；quantile = 每层按分位数严格保留 ratio；
        # random = 同比例随机剪枝（对照）。默认 threshold 保持原有行为不变。
        self.sparsity_mode = sparsity_mode
        self.sparsity_ratio = sparsity_ratio
        self.use_topology_prior = use_topology_prior
        self.diversity_weight = diversity_weight
        self.lambda_sparse = lambda_sparse
        self.topology_strength = topology_strength
        self.ranking_weight = ranking_weight
        self.ranking_margin = ranking_margin
        self.separation_weight = separation_weight
        self.separation_margin = separation_margin
        self.sim_threshold = sim_threshold
        self.num_layers = rg_layers
        # 消融开关：flow_mode ∈ {both, topo, sem}；ablate_sim=True 时整条相似度流被关闭
        self.flow_mode = flow_mode
        self.ablate_sim = ablate_sim
        # 疾病 ID 嵌入：疾病输入原本全零，残差项对疾病节点恒为 0；
        # 用可学习 ID 嵌入作为 x_disease，使疾病身份能经残差直连输出、抵抗秩 1 塌缩
        self.disease_id_emb = (
            nn.Embedding(num_diseases, d_in_dim) if use_disease_id_emb else None
        )
        
        self.fusion_mode = fusion_mode
        self.rgcn = CoEvolveRGCN(metadata, in_dims, hidden_dim=rg_hidden, out_dim=rg_out, num_layers=rg_layers, dropout=dropout, use_gating=use_gating, conv_edge_types=conv_edge_types, use_residual=use_residual, fusion_mode=fusion_mode)
        
        self.disease_edge_index = disease_edge_index
        num_diseases = max(disease_edge_index[0].max().item(), disease_edge_index[1].max().item()) + 1
        
        # Precompute topology prior (common neighbors)
        if self.use_topology_prior:
            topology_prior = compute_common_neighbors(disease_edge_index, num_diseases)
            topology_prior = (topology_prior - topology_prior.min()) / (topology_prior.max() - topology_prior.min() + 1e-8)
            # 注册为buffer以便保存到checkpoint
            self.register_buffer('topology_prior', topology_prior)
            high_mask = topology_prior >= torch.quantile(topology_prior, 0.9)
            low_mask = topology_prior <= torch.quantile(topology_prior, 0.1)
            self.register_buffer('ranking_high_mask', high_mask)
            self.register_buffer('ranking_low_mask', low_mask)
        else:
            self.register_buffer('topology_prior', None)
            self.register_buffer('ranking_high_mask', None)
            self.register_buffer('ranking_low_mask', None)

        if disease_init_weight is not None:
            sim_reference = disease_init_weight.float()
        elif self.topology_prior is not None:
            sim_reference = self.topology_prior.float()
        else:
            sim_reference = torch.zeros(disease_edge_index.size(1), device=disease_edge_index.device)
        sim_reference = sim_reference.to(disease_edge_index.device)
        strong_mask = sim_reference >= self.sim_threshold
        noise_mask = sim_reference < self.sim_threshold
        if bool(strong_mask.sum() == 0) or bool(noise_mask.sum() == 0):
            if sim_reference.numel() > 1:
                rank = torch.argsort(sim_reference)
                split = max(1, min(sim_reference.numel() - 1, sim_reference.numel() // 2))
                noise_mask = torch.zeros_like(sim_reference, dtype=torch.bool)
                strong_mask = torch.zeros_like(sim_reference, dtype=torch.bool)
                noise_mask[rank[:split]] = True
                strong_mask[rank[split:]] = True
            else:
                strong_mask = torch.ones_like(sim_reference, dtype=torch.bool)
                noise_mask = torch.zeros_like(sim_reference, dtype=torch.bool)
        self.register_buffer('sim_reference', sim_reference)
        self.register_buffer('strong_mask', strong_mask)
        self.register_buffer('noise_mask', noise_mask)

        if self.use_topology_prior and self.topology_prior is not None:
            init_logits_A = 2.0 * (self.topology_prior - 0.5)
        else:
            init_logits_A = torch.zeros(disease_edge_index.size(1), device=disease_edge_index.device)
        init_logits_B = torch.full((disease_edge_index.size(1),), -0.5, device=disease_edge_index.device)
            
        # Dual-stream: Flow A (hetero-based) and Flow B (similarity-based)
        # Flow A: Layer-wise evolving weights for heterogeneous graph
        self.w_raws_A = nn.ParameterList([
            nn.Parameter(init_logits_A.clone() + torch.randn(disease_edge_index.size(1), device=init_logits_A.device) * 0.1)
            for _ in range(rg_layers)
        ])
        
        # Flow B: Layer-wise evolving weights for similarity graph
        self.w_raws_B = nn.ParameterList([
            nn.Parameter(init_logits_B.clone() + torch.randn(disease_edge_index.size(1), device=init_logits_B.device) * 0.1)
            for _ in range(rg_layers)
        ])
        
        # Threshold gating for sparse attention
        if use_sparsemax:
            self.threshold_gates = nn.ParameterList([
                nn.Parameter(torch.full((1,), -1.0, device=disease_edge_index.device))
                for _ in range(rg_layers)
            ])
        
        self.alpha = 1.0

    def _sparse_gate(self, logits, threshold_param):
        threshold = torch.sigmoid(threshold_param)
        dense_weights = torch.sigmoid(logits)
        gated_weights = torch.relu(dense_weights - threshold)
        gated_weights = gated_weights / (1.0 - threshold + 1e-8)
        return torch.clamp(gated_weights, min=0.0, max=1.0)

    def _quantile_gate(self, logits, ratio):
        """按分位数硬截断：每层严格保留权重最高的 ratio 比例边（mask 常数，梯度经 w 回传）。"""
        w = torch.sigmoid(logits)
        if ratio >= 1.0:
            return w
        k = max(1, int(round(w.numel() * float(ratio))))
        thr = torch.quantile(w.detach(), 1.0 - k / w.numel())
        mask = (w.detach() >= thr).to(w.dtype)
        return w * mask

    def _random_gate(self, logits, ratio, slot=0):
        """随机剪枝对照：保留同比例的随机边（固定随机掩码，训练全程不变）。"""
        w = torch.sigmoid(logits)
        if ratio >= 1.0:
            return w
        cache = getattr(self, "_random_masks", None)
        if cache is None:
            cache = {}
            self._random_masks = cache
        key = (slot, w.numel(), float(ratio), str(w.device))
        if key not in cache:
            g = torch.Generator(device=w.device)
            g.manual_seed(1234 + slot)
            cache[key] = (torch.rand(w.numel(), device=w.device, generator=g) < ratio).to(w.dtype)
        return w * cache[key]

    def get_edge_weights(self):
        """Get edge weights from both flows with optional sparsemax and topology prior."""
        weights_A = []
        weights_B = []
        
        for i in range(self.num_layers):
            # Flow A weights
            logits_A = self.w_raws_A[i]
            if self.use_topology_prior and self.topology_prior is not None:
                logits_A = logits_A + self.topology_strength * self.topology_prior
            
            if self.sparsity_mode == "quantile":
                w_A = self._quantile_gate(logits_A, self.sparsity_ratio)
                w_B = self._quantile_gate(self.w_raws_B[i], self.sparsity_ratio)
                weights_A.append(w_A)
                weights_B.append(w_B)
                continue
            if self.sparsity_mode == "random":
                w_A = self._random_gate(logits_A, self.sparsity_ratio, slot=2 * i)
                w_B = self._random_gate(self.w_raws_B[i], self.sparsity_ratio, slot=2 * i + 1)
                weights_A.append(w_A)
                weights_B.append(w_B)
                continue

            if self.use_sparsemax:
                w_A = self._sparse_gate(logits_A, self.threshold_gates[i])
            else:
                w_A = torch.sigmoid(logits_A)
            
            # Flow B weights
            logits_B = self.w_raws_B[i]
            if self.use_sparsemax:
                # 可选：B 流使用独立阈值（separate_thresholds=True 且已注册 threshold_gates_b）
                if getattr(self, "separate_thresholds", False) and hasattr(self, "threshold_gates_b"):
                    w_B = self._sparse_gate(logits_B, self.threshold_gates_b[i])
                else:
                    w_B = self._sparse_gate(logits_B, self.threshold_gates[i])
            else:
                w_B = torch.sigmoid(logits_B)
            
            weights_A.append(w_A)
            weights_B.append(w_B)
        
        if self.ablate_sim:
            return [torch.zeros_like(w) for w in weights_A], [torch.zeros_like(w) for w in weights_B]
        if self.flow_mode == "topo":
            weights_B = [torch.zeros_like(w) for w in weights_B]
        elif self.flow_mode == "sem":
            weights_A = [torch.zeros_like(w) for w in weights_A]
        return weights_A, weights_B

    def forward(self, x_dict, edge_index_dict):
        weights_A, weights_B = self.get_edge_weights()

        if self.disease_id_emb is not None:
            x_dict = dict(x_dict)
            x_dict["disease"] = self.disease_id_emb.weight
        
        hetero_edge_index_dict = dict(edge_index_dict)
        hetero_edge_weight_dict = [
            {self.disease_etype: weights_A[i]}
            for i in range(self.num_layers)
        ]
        
        out, disease_embs_per_layer = self.rgcn(
            x_dict, 
            hetero_edge_index_dict,
            edge_weight_dict=hetero_edge_weight_dict,
            sim_edge_index=self.disease_edge_index if self.use_gating else None,
            sim_edge_weights=weights_B if self.use_gating else None
        )
        self.disease_embs_per_layer = disease_embs_per_layer
        self.weights_A = weights_A
        self.weights_B = weights_B
        return out

    def align_loss(self, disease_emb=None):
        if self.ablate_sim:
            return torch.zeros((), device=self.disease_edge_index.device)
        weights_A, weights_B = self.weights_A, self.weights_B
        ei = self.disease_edge_index
        loss = 0.0
        use_A = self.flow_mode != "sem"
        use_B = self.flow_mode != "topo"
        
        if self.use_hierarchical_align and hasattr(self, 'disease_embs_per_layer') and len(self.disease_embs_per_layer) > 0:
            # Hierarchical Alignment Loss (Layer-wise)
            for i in range(self.num_layers):
                emb = self.disease_embs_per_layer[i]
                d1 = F.normalize(emb[ei[0]], p=2, dim=1)
                d2 = F.normalize(emb[ei[1]], p=2, dim=1)
                sim = (d1 * d2).sum(dim=1)
                # Align both flows to embedding similarity
                if use_A:
                    loss += F.mse_loss(weights_A[i], (sim + 1.0) * 0.5)
                if use_B:
                    loss += F.mse_loss(weights_B[i], (sim + 1.0) * 0.5)
            loss = loss / (self.num_layers * (int(use_A) + int(use_B)))
        else:
            # Global Alignment Loss (Output layer only)
            if disease_emb is None:
                disease_emb = self.disease_embs_per_layer[-1]
            d1 = F.normalize(disease_emb[ei[0]], p=2, dim=1)
            d2 = F.normalize(disease_emb[ei[1]], p=2, dim=1)
            sim = (d1 * d2).sum(dim=1)
            loss = weights_A.new_zeros(())
            n_terms = 0
            if use_A:
                avg_w_A = sum(weights_A) / len(weights_A)
                loss = loss + F.mse_loss(avg_w_A, (sim + 1.0) * 0.5)
                n_terms += 1
            if use_B:
                avg_w_B = sum(weights_B) / len(weights_B)
                loss = loss + F.mse_loss(avg_w_B, (sim + 1.0) * 0.5)
                n_terms += 1
            loss = loss / max(1, n_terms)
            
        return loss
    
    def diversity_loss(self):
        """Orthogonality constraint to enforce diversity between Flow A and Flow B."""
        if self.ablate_sim or self.flow_mode != "both":
            return torch.zeros((), device=self.disease_edge_index.device)
        if not hasattr(self, 'weights_A') or not hasattr(self, 'weights_B'):
            return torch.tensor(0.0, device=self.disease_edge_index.device)
        
        loss = 0.0
        for w_A, w_B in zip(self.weights_A, self.weights_B):
            # Normalize weights
            w_A_norm = F.normalize(w_A.unsqueeze(0), p=2, dim=1)
            w_B_norm = F.normalize(w_B.unsqueeze(0), p=2, dim=1)
            # Orthogonality: minimize dot product
            dot_product = (w_A_norm * w_B_norm).sum()
            loss += dot_product ** 2
        
        return loss / self.num_layers

    def sparsity_loss(self):
        if not hasattr(self, 'weights_A') or not hasattr(self, 'weights_B'):
            return torch.tensor(0.0, device=self.disease_edge_index.device)
        loss = 0.0
        for w_A, w_B in zip(self.weights_A, self.weights_B):
            loss = loss + (w_A * (1 - w_A)).mean() + (w_B * (1 - w_B)).mean()
        return loss / (self.num_layers * 2)

    def sim_separation_loss(self):
        if not hasattr(self, 'weights_A') or not hasattr(self, 'weights_B'):
            return torch.tensor(0.0, device=self.disease_edge_index.device)
        if self.strong_mask.sum() == 0 or self.noise_mask.sum() == 0:
            return torch.tensor(0.0, device=self.disease_edge_index.device)

        loss = 0.0
        for w_A, w_B in zip(self.weights_A, self.weights_B):
            strong_A = w_A[self.strong_mask].mean()
            noise_A = w_A[self.noise_mask].mean()
            strong_B = w_B[self.strong_mask].mean()
            noise_B = w_B[self.noise_mask].mean()
            loss = loss + F.relu(self.separation_margin - (strong_A - noise_A))
            loss = loss + F.relu(self.separation_margin - (strong_B - noise_B))

        return loss / (self.num_layers * 2)

    def ranking_loss(self):
        if not hasattr(self, 'weights_A') or not hasattr(self, 'weights_B'):
            return torch.tensor(0.0, device=self.disease_edge_index.device)
        if self.ranking_high_mask is None or self.ranking_low_mask is None:
            return torch.tensor(0.0, device=self.disease_edge_index.device)
        if self.ranking_high_mask.sum() == 0 or self.ranking_low_mask.sum() == 0:
            return torch.tensor(0.0, device=self.disease_edge_index.device)

        loss = 0.0
        for w_A, w_B in zip(self.weights_A, self.weights_B):
            high_A = w_A[self.ranking_high_mask].mean()
            low_A = w_A[self.ranking_low_mask].mean()
            high_B = w_B[self.ranking_high_mask].mean()
            low_B = w_B[self.ranking_low_mask].mean()
            loss = loss + F.relu(self.ranking_margin - (high_A - low_A))
            loss = loss + F.relu(self.ranking_margin - (high_B - low_B))
            loss = loss + 0.5 * low_A
            loss = loss + 0.5 * low_B

        return loss / (self.num_layers * 2)

    def get_auxiliary_loss(self):
        """返回已按各自权重缩放的辅助损失字典（供训练脚本统一累加）。

        说明：train.py 中已有 `getattr(rgcn, "get_auxiliary_loss")` 的调用分支，此前该类未提供
        该方法，导致 align / diversity / sparsity / ranking / separation 五项损失从未参与优化。
        这里补上该接口，调用约定与 coevolve_training_step 保持一致。
        """
        if self.ablate_sim or not hasattr(self, "weights_A"):
            device = self.disease_edge_index.device if hasattr(self, "disease_edge_index") else "cpu"
            zero = torch.zeros((), device=device)
            return {
                "align": zero,
                "diversity": zero,
                "sparsity": zero,
                "ranking": zero,
                "separation": zero,
            }
        disease_emb = None
        embs = getattr(self, "disease_embs_per_layer", None)
        if embs:
            disease_emb = embs[-1]
        return {
            "align": self.align_loss(disease_emb),
            "diversity": self.diversity_weight * self.diversity_loss(),
            "sparsity": self.lambda_sparse * self.sparsity_loss(),
            "ranking": self.ranking_weight * self.ranking_loss(),
            "separation": self.separation_weight * self.sim_separation_loss(),
        }

    def weight_variance(self):
        """Calculate the variance of evolving weights across layers to monitor stability."""
        if self.num_layers <= 1:
            return 0.0
        if not hasattr(self, 'weights_A') or not hasattr(self, 'weights_B'):
            return 0.0
        ws_A = torch.stack(self.weights_A)
        ws_B = torch.stack(self.weights_B)
        var_A = torch.var(ws_A, dim=0, unbiased=False).mean().item()
        var_B = torch.var(ws_B, dim=0, unbiased=False).mean().item()
        return (var_A + var_B) / 2
    
    def weight_sparsity(self):
        """Calculate sparsity ratio (percentage of near-zero weights)."""
        if not hasattr(self, 'weights_A') or not hasattr(self, 'weights_B'):
            return 0.0
        threshold = 0.01
        total_sparse = 0
        total_weights = 0
        for w_A, w_B in zip(self.weights_A, self.weights_B):
            total_sparse += (w_A < threshold).sum().item() + (w_B < threshold).sum().item()
            total_weights += w_A.numel() + w_B.numel()
        return total_sparse / total_weights if total_weights > 0 else 0.0

    def mean_edge_weight(self):
        if not hasattr(self, 'weights_A') or not hasattr(self, 'weights_B'):
            return 0.0
        mean_A = torch.stack([w.mean() for w in self.weights_A]).mean().item()
        mean_B = torch.stack([w.mean() for w in self.weights_B]).mean().item()
        return (mean_A + mean_B) / 2

    def mean_threshold(self):
        if not hasattr(self, 'threshold_gates'):
            return 0.0
        return torch.stack([torch.sigmoid(g) for g in self.threshold_gates]).mean().item()

    def ranking_gap(self):
        if not hasattr(self, 'weights_A') or not hasattr(self, 'weights_B'):
            return 0.0
        if self.ranking_high_mask is None or self.ranking_low_mask is None:
            return 0.0
        gap_A = torch.stack([
            w[self.ranking_high_mask].mean() - w[self.ranking_low_mask].mean()
            for w in self.weights_A
        ]).mean().item()
        gap_B = torch.stack([
            w[self.ranking_high_mask].mean() - w[self.ranking_low_mask].mean()
            for w in self.weights_B
        ]).mean().item()
        return (gap_A + gap_B) / 2

    def sim_gap_A(self):
        if not hasattr(self, 'weights_A') or self.strong_mask.sum() == 0 or self.noise_mask.sum() == 0:
            return 0.0
        return torch.stack([
            w[self.strong_mask].mean() - w[self.noise_mask].mean()
            for w in self.weights_A
        ]).mean().item()

    def sim_gap_B(self):
        if not hasattr(self, 'weights_B') or self.strong_mask.sum() == 0 or self.noise_mask.sum() == 0:
            return 0.0
        return torch.stack([
            w[self.strong_mask].mean() - w[self.noise_mask].mean()
            for w in self.weights_B
        ]).mean().item()


def coevolve_training_step(model: BiGraphCoEvolve, predictor, data, pos_edge_index, neg_edge_index):
    out = model(data.x_dict, data._mp_edge_index_dict)
    gene_emb = out["gene"]
    disease_emb = out["disease"]
    pos_logits = predictor(gene_emb, disease_emb, pos_edge_index)
    neg_logits = predictor(gene_emb, disease_emb, neg_edge_index)
    logits = torch.cat([pos_logits, neg_logits])
    y = torch.cat([torch.ones_like(pos_logits), torch.zeros_like(neg_logits)])
    bce = F.binary_cross_entropy_with_logits(logits, y)
    calign = model.align_loss(disease_emb)
    cdiversity = model.diversity_loss()
    csparse = model.sparsity_loss()
    crank = model.ranking_loss()
    csep = model.sim_separation_loss()
    
    total_loss = bce + calign + model.diversity_weight * cdiversity + model.lambda_sparse * csparse + model.ranking_weight * crank + model.separation_weight * csep
    
    metrics = {
        "bce": bce.detach(), 
        "calign": calign.detach(),
        "cdiversity": cdiversity.detach(),
        "csparse": csparse.detach(),
        "crank": crank.detach(),
        "csep": csep.detach(),
        "sparsity": model.weight_sparsity(),
        "mean_w": model.mean_edge_weight(),
        "mean_gate": model.mean_threshold(),
        "ranking_gap": model.ranking_gap(),
        "sim_gap_A": model.sim_gap_A(),
        "sim_gap_B": model.sim_gap_B(),
        "topology_strength": float(model.topology_strength)
    }
    if model.use_hierarchical_align:
        metrics["weight_var"] = model.weight_variance()
        
    return total_loss, metrics

