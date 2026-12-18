# fused-graph-clustering

Code, analysis and manuscript for **"Why fused graphs cluster better: homophily, connectivity, and cluster shape of embeddings on the ogbn-arxiv citation network"**.

We cluster all 169,343 papers of ogbn-arxiv into their 40 subject areas with the embeddings of 15 open-weight models (8 generic decoder LLMs, 7 dedicated embedding models, plus SPECTER2 and TF-IDF/SVD references) and compare three methods: K-Means, spectral clustering on a cosine kNN graph, and spectral clustering on a fused graph (kNN graph + citation graph). Further analyses: homophily, edge overlap, connectivity, ablation (citation weight, number of neighbors, randomized citations), and cluster shape.

> **Results:** `results/study/benchmark/` (one JSON per model, plus `citation.json`) and `results/study/structure/` hold the final results of the study (fixed eigensolver start vector, repaired embeddings, Qwen3-32B-AWQ with the repaired paper). `results/figures/` holds the vector figures of the manuscript.

## Contents

| Folder | Content |
|---|---|
| `code/reproduce.py` | One script for every number in the benchmark table: K-Means (raw/standardized), spectral and fused clustering per model, and the citation-only baseline |
| `code/structure.py`, `code/sizes.py` | Homophily, overlap, connectivity, ablation, k-sweep, cluster shape, cluster sizes (two representative models) |
| `code/figures.py`, `code/chord.py`, `code/size_figure.py`, `code/make_area_table.py` | Figures (vector PDF, written to `results/figures/`) and the area table |
| `code/embedding_generation/` | Scripts that generated the embeddings (`embeddings_ogbn_v2.py`: decoder LLMs, BGE, Nomic; `new_embeddings.py`: SPECTER2, TF-IDF) |
| `code/repair_nonfinite/` | Recomputation of the 35 papers whose embeddings overflowed in float16 and the script that patches them into the embedding files |
| `results/study/` | Small result files of this study |

## Data (not in this repository)

Embeddings (about 23 GB), the paper texts (`nodes.csv`), and the patched embedding files are provided as a separate Zenodo archive, because they are too large for GitHub. The original ogbn-arxiv data is available from [OGB](https://ogb.stanford.edu/docs/nodeprop/#ogbn-arxiv).

Expected layout, relative to the repository root:

```
data/ogbn_arxiv/raw/{edge.csv.gz,node-label.csv.gz}
data/ogbn_arxiv/mapping/{labelidx2arxivcategeory.csv.gz,nodeidx2paperid.csv.gz}
data/embeddings/<model>_title_abstract_embeddings_with_labels_mag_ids.npy
```

Each embedding file has one row per paper in ogbn-arxiv node order: embedding dimensions, then the MAG paper id (stored as float32, so only approximately), then the class index.

## Reproduce

```bash
pip install -r requirements.txt
cd code
# benchmark table (K-Means raw/std, spectral, fused; one JSON per model), about 1 h per model on 16 threads
THREADS=16 python3 reproduce.py ../results/study/benchmark qwen3_0.6b,llama_3.2_1b,bge_base_en_v1.5   # any list of models
python3 reproduce.py ../results/study/benchmark citation                                              # citation-only baseline
# analyses of Section 4 (two models)
python3 structure.py ../results/study/structure llama_3.2_1b std
python3 structure.py ../results/study/structure bge_base_en_v1.5 raw
python3 sizes.py ../results/study/structure llama_3.2_1b std
# figures
python3 chord.py; python3 figures.py; python3 size_figure.py
```

Paths can be changed with `ARXIV_RAW` and `EMB_DIR`. K-Means, the eigensolver start vector, and the shuffle control use fixed seeds. Tested with Python 3.8, scikit-learn 1.3.2, SciPy 1.10.1, PyTorch 2.4.1 on CPU (about 100 GB RAM for the largest models).

## Embedding generation and repair

Embeddings were generated on a GPU server (`code/embedding_generation/`). In float16, 34 papers each overflowed for Qwen3-8B and Qwen3-Embedding-8B (all titles start with "import", e.g. "importance weighted autoencoders") and one paper (node 102053) for Qwen3-32B-AWQ. `code/repair_nonfinite/` recomputes them in float32 (for the 32B model only the last layer, with dequantized weights); `patch_embeddings.py` inserts them into the original files. The Zenodo record contains the patched files.

## Citation

D. Walke, R. Mondal, A. Murali, P. Cato, G. Saake, D. Broneske, R. Heyer: *Why fused graphs cluster better: homophily, connectivity, and cluster shape of embeddings on the ogbn-arxiv citation network* (manuscript in preparation).

## License

Apache License 2.0 (see `LICENSE`), Copyright 2026 Daniel Walke. The embedding models and the ogbn-arxiv data have their own licenses and terms.
