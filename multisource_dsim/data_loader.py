import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple


def _read_tsv_pairs(path: Path, expected_cols: int = 2) -> List[Tuple[str, ...]]:
    pairs: List[Tuple[str, ...]] = []
    if not path.exists():
        raise FileNotFoundError(
            f"Input file not found: {path} (cwd={Path.cwd()}). "
            "If you're running on a remote interpreter, ensure the dataset folder exists on the remote machine and the working directory is correct."
        )
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            cols = line.split("\t")
            if len(cols) < expected_cols:
                raise ValueError(f"Invalid line in {path}: expected >= {expected_cols} columns, got {len(cols)}")
            pairs.append(tuple(cols[:expected_cols]))
    return pairs


def parse_go_obo_bp_terms(obo_path: Path) -> Set[str]:
    bp_terms: Set[str] = set()

    cur_id: Optional[str] = None
    cur_namespace: Optional[str] = None

    def flush():
        nonlocal cur_id, cur_namespace
        if cur_id and cur_namespace == "biological_process":
            bp_terms.add(cur_id)
        cur_id = None
        cur_namespace = None

    with obo_path.open("r", encoding="utf-8", errors="ignore") as f:
        for raw in f:
            line = raw.strip()
            if not line:
                continue
            if line == "[Term]":
                flush()
                continue
            if line.startswith("[Typedef]"):
                flush()
                continue
            if line.startswith("id:"):
                cur_id = line.split("id:", 1)[1].strip()
                continue
            if line.startswith("namespace:"):
                cur_namespace = line.split("namespace:", 1)[1].strip()
                continue

    flush()
    return bp_terms


@dataclass(frozen=True)
class MultiSourcePaths:
    datasets_dir: Path
    disease_gene_path: Path
    disease_phenotype_path: Path
    gene_go_path: Optional[Path] = None
    homo_gene_go_path: Optional[Path] = None
    go_obo_path: Optional[Path] = None
    ppi_path: Optional[Path] = None

    @staticmethod
    def from_datasets_dir(datasets_dir: Path) -> "MultiSourcePaths":
        datasets_dir = Path(datasets_dir)
        disease_gene_path = datasets_dir / "gene_disease.txt"
        if not disease_gene_path.exists():
            alt = datasets_dir / "gene-disease.txt"
            if alt.exists():
                disease_gene_path = alt
            else:
                alt = datasets_dir / "disease-gene.txt"
                if alt.exists():
                    disease_gene_path = alt

        disease_phenotype_path = datasets_dir / "disease-phenotype.txt"
        if not disease_phenotype_path.exists():
            alt = datasets_dir / "disease_phenotype.txt"
            if alt.exists():
                disease_phenotype_path = alt
        return MultiSourcePaths(
            datasets_dir=datasets_dir,
            disease_gene_path=disease_gene_path,
            disease_phenotype_path=disease_phenotype_path,
            gene_go_path=None,
            homo_gene_go_path=datasets_dir / "homo_gene_GO.txt",
            go_obo_path=datasets_dir / "gene-ontology.obo",
            ppi_path=datasets_dir / "ppi.txt",
        )


@dataclass
class MultiSourceData:
    diseases: List[str]
    genes: List[str]
    phenotypes: List[str]
    go_terms: List[str]

    disease_to_idx: Dict[str, int]
    gene_to_idx: Dict[str, int]
    phenotype_to_idx: Dict[str, int]
    go_to_idx: Dict[str, int]

    disease_gene_pairs: List[Tuple[int, int]]
    disease_phenotype_pairs: List[Tuple[int, int]]
    gene_go_pairs: List[Tuple[int, int]]


def build_index(items: Iterable[str]) -> Tuple[List[str], Dict[str, int]]:
    uniq = sorted(set(items))
    return uniq, {x: i for i, x in enumerate(uniq)}


def load_multisource_data(
    paths: MultiSourcePaths,
    use_homo_gene_go: bool = True,
    filter_go_bp: bool = True,
) -> MultiSourceData:
    disease_gene_raw = _read_tsv_pairs(paths.disease_gene_path, expected_cols=2)
    disease_pheno_raw = _read_tsv_pairs(paths.disease_phenotype_path, expected_cols=2)

    diseases_set: Set[str] = set(d for _, d in disease_gene_raw)
    diseases_set |= set(d for d, _ in disease_pheno_raw)

    genes_set: Set[str] = set(g for g, _ in disease_gene_raw)

    gene_go_raw: List[Tuple[str, str]] = []
    if paths.gene_go_path is not None and paths.gene_go_path.exists():
        gene_go_raw.extend([(g, go) for g, go in _read_tsv_pairs(paths.gene_go_path, expected_cols=2)])
    if use_homo_gene_go and paths.homo_gene_go_path is not None and paths.homo_gene_go_path.exists():
        gene_go_raw.extend([(g, go) for g, go in _read_tsv_pairs(paths.homo_gene_go_path, expected_cols=2)])

    bp_terms: Optional[Set[str]] = None
    if filter_go_bp:
        if paths.go_obo_path is None or not paths.go_obo_path.exists():
            raise FileNotFoundError("filter_go_bp=True requires go_obo_path pointing to a GO .obo file")
        bp_terms = parse_go_obo_bp_terms(paths.go_obo_path)

    if bp_terms is not None:
        gene_go_raw = [(g, go) for (g, go) in gene_go_raw if go in bp_terms]

    genes_set |= set(g for g, _ in gene_go_raw)

    phenotypes_set: Set[str] = set(p for _, p in disease_pheno_raw)
    go_set: Set[str] = set(go for _, go in gene_go_raw)

    diseases, disease_to_idx = build_index(diseases_set)
    genes, gene_to_idx = build_index(genes_set)
    phenotypes, phenotype_to_idx = build_index(phenotypes_set)
    go_terms, go_to_idx = build_index(go_set)

    disease_gene_pairs: List[Tuple[int, int]] = []
    for g, d in disease_gene_raw:
        disease_gene_pairs.append((disease_to_idx[d], gene_to_idx[g]))

    disease_phenotype_pairs: List[Tuple[int, int]] = []
    for d, p in disease_pheno_raw:
        disease_phenotype_pairs.append((disease_to_idx[d], phenotype_to_idx[p]))

    gene_go_pairs: List[Tuple[int, int]] = []
    for g, go in gene_go_raw:
        if g not in gene_to_idx or go not in go_to_idx:
            continue
        gene_go_pairs.append((gene_to_idx[g], go_to_idx[go]))

    return MultiSourceData(
        diseases=diseases,
        genes=genes,
        phenotypes=phenotypes,
        go_terms=go_terms,
        disease_to_idx=disease_to_idx,
        gene_to_idx=gene_to_idx,
        phenotype_to_idx=phenotype_to_idx,
        go_to_idx=go_to_idx,
        disease_gene_pairs=disease_gene_pairs,
        disease_phenotype_pairs=disease_phenotype_pairs,
        gene_go_pairs=gene_go_pairs,
    )


def save_index_mapping(mapping: Dict[str, int], out_path: Path) -> None:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(mapping, f, ensure_ascii=False, indent=2)
