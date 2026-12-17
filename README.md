# Guizhi Tang Heterogeneous Graph Learning - Data and Code



This repository contains the data and analysis code for a benchmarking study of

heterogeneous graph learning on a curated Traditional Chinese Medicine knowledge

graph of Guizhi Tang (Cinnamon Twig Decoction), including a literature benchmark

and an external transfer benchmark on the public Hetionet v1.0 network.



Manuscript: Du, Y.; Luan, F. *Benchmarking heterogeneous graph learning for compound-disease association prediction in Traditional Chinese Medicine: a Guizhi Tang case study*.



## Contents



- `data/raw/` - curated inputs: Guizhi Tang compounds (TCMSP OB/DL), compound-target

  interactions, target-disease associations and known compound-disease links,

  STRING v12.0 protein-protein interactions, curated ChEMBL drug indications, and

  the KEGG human gene-pathway mapping files used for enrichment.

- `data/processed/` - the assembled knowledge graph (189 nodes, 1,322 structural

  edges, 154 labels; deterministic node order, node features, typed edges, graph

  statistics) and the processed Hetionet v1.0 subgraph used for the transfer benchmark.

- `data/docking/` - docking pairs, AutoDock Vina run records, 14 receptor PDB files,

  19 ligand SDF files, and `prep/` with the prepared receptor/ligand PDBQT files and

  Vina logs (exhaustiveness 8, seed 42, 25 A box). MMP2 runs failed receptor

  preparation and are excluded from the analysis, which uses eight receptors.

- `results/` - all computed results: model comparison, cross-validation, baselines,

  permutation, cold start, edge ablations, bootstrap intervals, degree-weighted

  negative sampling, naive-protocol sensitivity check, enrichment, docking,

  ligand-efficiency analysis, final predictions, literature benchmark and Hetionet

  benchmark.

- `figures/` - the eight figures of the study (PNG and SVG).

- `docs/` - data dictionary (`DATA.md`), licence notes (`DATA_LICENCES.md`) and a

  reproduction record (`REPRODUCTION_VERIFICATION.md`).



## Code



- `src/graph_builder.py` - assembles the knowledge graph from `data/raw/`.

- `src/train.py`, `src/model.py` - models and the leakage-free evaluation protocol

  (MLP, GCN, R-GCN, HetGNN; five seeds; validation-selected threshold).

- `src/naive_protocol.py` - protocol-sensitivity check (all label edges in message

  passing and test-set threshold selection; does not alter the main results).

- `src/literature_benchmark.py` - compiles and ranks the literature benchmark

  (16 evidence entries covering 15 distinct associations; 14 ranked).

- `src/hetionet_benchmark.py` - repeats the protocol on Hetionet v1.0 (the raw

  Hetionet file is downloaded automatically, CC0).

- `src/enrichment.py`, `src/docking.py`, `src/ligand_efficiency.py`,

  `src/degree_sensitivity.py`, `src/bootstrap_ci.py` - controls and secondary analyses.

- `src/figures.py` - reproduces all figures.



## Requirements and usage



The analyses were run with Python 3.12.10 (see `requirements.txt` and

`requirements-lock.txt`). Install dependencies with `pip install -r requirements.txt`.



Typical order:



1. `python src/graph_builder.py` - rebuild the graph (seconds).

2. `python src/train.py` - main evaluation: model comparison, cross-validation,

   cold start, ablations, permutation, baselines, shortcut audit, final predictions

   (about 20 min on 16 CPU cores; CPU-only).

3. Secondary analyses: `python src/bootstrap_ci.py` (~12 min),

   `python src/naive_protocol.py` (~8 min), `python src/literature_benchmark.py`,

   `python src/degree_sensitivity.py`, `python src/ligand_efficiency.py`,

   `python src/enrichment.py` (needs internet for Enrichr GO queries; KEGG mapping

   files are cached in `data/raw/`), `python src/figures.py`.

4. `python src/hetionet_benchmark.py` - transfer benchmark (downloads the 16 MB

   Hetionet v1.0 file unless `data/raw/hetionet/hetionet-v1.0.json.bz2` is present).

5. `python src/docking.py` - re-runs AutoDock Vina; requires AutoDock Vina 1.2.7 and

   Open Babel on the PATH (or at the paths configured in the script). Docking inputs

   and outputs are already included in `data/docking/` and `results/`.



## License and citation



- Code and data are released under the MIT License (see LICENSE).

- Data source licences are summarised in `docs/DATA_LICENCES.md`.

- Citation: Du, Y.; Luan, F. Benchmarking heterogeneous graph learning for compound-disease association prediction in Traditional Chinese Medicine: a Guizhi Tang case study. Data and code release. GitHub: https://github.com/Lowryyyy/Guizhi-Tang-Heterogeneous-Graph-Learning.

- Contact: Feng Luan <18699001034@163.com> (ORCID: 0009-0002-5436-4494); Yazhou Du <20217007062@zut.edu.cn> (ORCID: 0009-0002-4398-1289).
