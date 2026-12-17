# Reproduction record

This repository was re-run from a clean copy of the deposited files on 16 December
2026 (CPU-only, 16 cores) to verify that the deposited code regenerates the reported
results. Environment: Python 3.12.10, PyTorch 2.15.0, PyTorch Geometric 2.8.1,
NumPy 2.5.5, pandas 3.0.3, scikit-learn 1.10.0, SciPy 1.18.1, matplotlib 3.11.2,
RDKit 2026.9.3, openpyxl 3.1.5, networkx 3.7.

## Verified by re-execution

- `src/graph_builder.py`: identical graph statistics (189 nodes; edges 86/403/415/58/
  162/198; 154 labels) and identical `graph_data.json` content hash.
- `src/train.py`: model comparison (MLP 0.887/0.680; GCN 0.903/0.654; R-GCN 0.910/
  0.558; HetGNN 0.944/0.773), five-fold CV, cold start, edge ablations, permutation,
  baselines and shortcut audit reproduce to the reported precision (last-digit
  differences only; see below).
- `src/bootstrap_ci.py`: bootstrap CIs and paired differences reproduce within 0.004.
- `src/naive_protocol.py`: results reported in Supplementary Table S10.
- `src/literature_benchmark.py`: distinct-association statistics reproduce exactly
  (14 ranked associations; median rank 9.5; 11/14 top-20; 12/14 top-1%; AUC 0.985;
  permutation P < 0.0005).
- `src/ligand_efficiency.py`: values reproduce exactly.
- `src/enrichment.py`: `enrichment_kegg.json` and `enrichment_go.json` reproduce
  byte-identically.
- `src/figures.py`: all eight figures regenerate from the deposited results.
- `src/hetionet_benchmark.py`: all transfer-benchmark numbers reproduce (MLP 0.537,
  GCN 0.545, R-GCN 0.662, HetGNN 0.524 +/- 0.082; controls and bootstrap CI).

## Not re-executed

- `src/docking.py` (AutoDock Vina/Open Babel not installed in the verification
  environment). The docked poses, Vina logs, raw run records and processed comparison
  are deposited; the ligand-property analysis was re-executed and reproduces exactly.
  The reported docking statistics were re-derived from `data/docking/docking_runs.json`
  and match Table 5 and Supplementary Table S5.
- Hetionet raw data are not redistributed in the deposit; they are downloaded
  automatically (CC0) and were present locally during verification.

## Numerical reproducibility

Training uses fixed seeds; the stack is CPU-only. Re-running on different hardware or
thread counts can change the last reported digit through non-deterministic
floating-point reductions (observed differences: <= 0.002 in AUC/AUPRC, <= 0.004 in
bootstrap CI bounds). All model ranking, significance and qualitative conclusions were
unchanged.
