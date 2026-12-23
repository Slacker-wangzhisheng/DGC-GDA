from __future__ import annotations

import argparse
import csv
import json
import os
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

try:
    import torch
except Exception:
    torch = None

RELATIONS = [
    "gene_disease",
    "disease_gene",
    "gene_protein",
    "protein_gene",
    "protein_protein",
    "disease_disease_similarity",
]

relation2id: Dict[str, int] = {r: i for i, r in enumerate(RELATIONS)}


def _project_root() -> str:
    return os.path.abspath(os.path.dirname(os.path.dirname(__file__)))


@dataclass(frozen=True)
class GraphPaths:
    data_dir: str
    save_dir: str

    @property
    def files(self) -> Dict[str, str]:
        return {
            "gene_disease": os.path.join(self.data_dir, "gene_disease.txt"),
            "gene_protein": os.path.join(self.data_dir, "gene_protein.txt"),
            "ppi": os.path.join(self.data_dir, "ppi.txt"),
            "disease_disease_similarity": os.path.join(self.data_dir, "disease_disease_similarity.txt"),
        }


def _iter_rows(file_path: str) -> Iterable[Sequence[str]]:
    if not os.path.exists(file_path):
        return

    with open(file_path, "r", encoding="utf-8") as f:
        sample = f.read(4096)
        f.seek(0)

        delimiter: Optional[str] = None
        try:
            dialect = csv.Sniffer().sniff(sample, delimiters=["\t", ",", ";"])
            delimiter = dialect.delimiter
        except Exception:
            delimiter = None

        if delimiter is not None:
            reader = csv.reader(f, delimiter=delimiter)
            for row in reader:
                if not row:
                    continue
                row = [c.strip() for c in row if c is not None]
                if not row:
                    continue
                if row[0].startswith("#"):
                    continue
                yield row
        else:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                yield line.split()


def read_edges(file_path: str) -> List[Tuple[str, str, Optional[float]]]:
    if not os.path.exists(file_path):
        print(f"文件不存在 - {file_path}")
        return []

    edges: List[Tuple[str, str, Optional[float]]] = []
    for row in _iter_rows(file_path):
        if len(row) < 2:
            continue

        head_tokens = {"gene", "disease", "score", "similarity"}
        lower = {str(x).strip().lower() for x in row[:3]}
        if lower & head_tokens and len(edges) == 0:
            continue

        s = str(row[0]).strip()
        t = str(row[1]).strip()
        if not s or not t:
            continue

        w: Optional[float] = None
        if len(row) >= 3:
            try:
                w = float(str(row[2]).strip())
            except Exception:
                w = None

        edges.append((s, t, w))

    return edges


def load_data(
    paths: GraphPaths,
    disease_sim_file: Optional[str] = None,
) -> Dict[str, List[Tuple[str, str, Optional[float]]]]:
    files = paths.files
    if disease_sim_file is not None:
        if os.path.isabs(disease_sim_file):
            override = disease_sim_file
        else:
            override = os.path.join(paths.data_dir, disease_sim_file)
        files = dict(files)
        files["disease_disease_similarity"] = override
    print(f"当前工作目录：{os.getcwd()}")
    print(f"数据目录：{paths.data_dir}")
    print("数据文件列表：")
    for k, fp in files.items():
        print(f"- {k}: {fp}")

    return {
        "gene_disease": read_edges(files["gene_disease"]),
        "gene_protein": read_edges(files["gene_protein"]),
        "ppi": read_edges(files["ppi"]),
        "disease_disease_similarity": read_edges(files["disease_disease_similarity"]),
    }


def build_relation_index() -> Dict[str, int]:
    return dict(relation2id)


def _typed_key(node_type: str, raw_id: str) -> str:
    return f"{node_type}:{raw_id}"


def build_node_index(
    raw_edges: Dict[str, List[Tuple[str, str, Optional[float]]]]
) -> Tuple[Dict[str, int], Dict[int, str]]:
    nodes: Set[str] = set()

    for g, d, _ in raw_edges.get("gene_disease", []):
        nodes.add(_typed_key("gene", g))
        nodes.add(_typed_key("disease", d))
    for g, p, _ in raw_edges.get("gene_protein", []):
        nodes.add(_typed_key("gene", g))
        nodes.add(_typed_key("protein", p))
    for p1, p2, _ in raw_edges.get("ppi", []):
        nodes.add(_typed_key("protein", p1))
        nodes.add(_typed_key("protein", p2))
    for d1, d2, _ in raw_edges.get("disease_disease_similarity", []):
        nodes.add(_typed_key("disease", d1))
        nodes.add(_typed_key("disease", d2))

    sorted_nodes = sorted(nodes)
    node2id: Dict[str, int] = {n: i for i, n in enumerate(sorted_nodes)}
    id2node: Dict[int, str] = {i: n for n, i in node2id.items()}
    return node2id, id2node


def build_edges(
    raw_edges: Dict[str, List[Tuple[str, str, Optional[float]]]],
    node2id: Dict[str, int],
    relation2id_local: Dict[str, int],
    *,
    disease_similarity_threshold: float = 0.0,
    deduplicate: bool = True,
) -> List[Tuple[int, int, int]]:
    edges_out: List[Tuple[int, int, int]] = []
    edges_set: Set[Tuple[int, int, int]] = set()

    def _push(src_key: str, dst_key: str, rel_name: str) -> None:
        s = node2id[src_key]
        t = node2id[dst_key]
        r = relation2id_local[rel_name]
        triple = (s, t, r)
        if deduplicate:
            if triple in edges_set:
                return
            edges_set.add(triple)
        edges_out.append(triple)

    for g, d, _ in raw_edges.get("gene_disease", []):
        _push(_typed_key("gene", g), _typed_key("disease", d), "gene_disease")
        _push(_typed_key("disease", d), _typed_key("gene", g), "disease_gene")

    for g, p, _ in raw_edges.get("gene_protein", []):
        _push(_typed_key("gene", g), _typed_key("protein", p), "gene_protein")
        _push(_typed_key("protein", p), _typed_key("gene", g), "protein_gene")

    for p1, p2, _ in raw_edges.get("ppi", []):
        _push(_typed_key("protein", p1), _typed_key("protein", p2), "protein_protein")

    for d1, d2, w in raw_edges.get("disease_disease_similarity", []):
        score = float(w) if w is not None else 0.0
        if score < disease_similarity_threshold:
            continue
        _push(_typed_key("disease", d1), _typed_key("disease", d2), "disease_disease_similarity")
        _push(_typed_key("disease", d2), _typed_key("disease", d1), "disease_disease_similarity")

    return edges_out


def save_graph(
    paths: GraphPaths,
    *,
    node2id: Dict[str, int],
    id2node: Dict[int, str],
    relation2id_local: Dict[str, int],
    edge_list: List[Tuple[int, int, int]],
    save_torch: bool = True,
) -> None:
    save_dir = Path(paths.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    payload = {
        "node2id": node2id,
        "id2node": id2node,
        "relation2id": relation2id_local,
        "edge_list": edge_list,
    }

    with open(str(save_dir / "hetero_graph.pkl"), "wb") as f:
        pickle.dump(payload, f)

    if save_torch and torch is not None:
        with open(str(save_dir / "hetero_graph.pt"), "wb") as f:
            torch.save(payload, f)

    print(f"异构图构建完成 节点数: {len(node2id)} 边数: {len(edge_list)}")
    print("图和映射已保存到", str(save_dir))


def main(argv: Optional[Sequence[str]] = None) -> None:
    repo_root = _project_root()

    parser = argparse.ArgumentParser(description="Build heterogeneous graph with gene/protein/disease.")
    parser.add_argument(
        "--data-dir",
        type=str,
        default=os.path.join(repo_root, "data", "raw"),
        help="Directory containing gene_disease.txt, gene_protein.txt, ppi.txt, disease_disease_similarity.txt",
    )
    parser.add_argument(
        "--disease-sim-file",
        type=str,
        default=None,
        help="Override disease_disease_similarity file path (relative to data-dir or absolute)",
    )
    parser.add_argument(
        "--save-dir",
        type=str,
        default=os.path.join(repo_root, "processed"),
        help="Output directory to save hetero_graph.pkl/.pt",
    )
    parser.add_argument(
        "--disease-sim-threshold",
        type=float,
        default=0.0,
        help="Only keep disease-disease similarity edges with score >= threshold",
    )
    parser.add_argument(
        "--deduplicate",
        action="store_true",
        help="If set, deduplicate identical (src,dst,rel) edges",
    )
    parser.add_argument(
        "--no-torch-save",
        action="store_true",
        help="If set, do not save .pt (still saves .pkl)",
    )
    args = parser.parse_args(argv)

    paths = GraphPaths(
        data_dir=os.path.abspath(args.data_dir),
        save_dir=os.path.abspath(args.save_dir),
    )

    raw_edges = load_data(paths, disease_sim_file=args.disease_sim_file)
    relation2id_local = build_relation_index()
    node2id, id2node = build_node_index(raw_edges)
    edge_list = build_edges(
        raw_edges,
        node2id,
        relation2id_local,
        disease_similarity_threshold=float(args.disease_sim_threshold),
        deduplicate=bool(args.deduplicate),
    )

    save_graph(
        paths,
        node2id=node2id,
        id2node=id2node,
        relation2id_local=relation2id_local,
        edge_list=edge_list,
        save_torch=not bool(args.no_torch_save),
    )

    print("relation2id:")
    print(json.dumps(relation2id_local, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
