# Data source licences and terms of use

This repository releases its own code and curated tables under the MIT License (see
`LICENSE`). The following third-party sources were used; users must comply with their
respective terms.

| Source | Use in this repository | Terms |
|--------|------------------------|-------|
| TCMSP (https://tcmsp-e.com/) | Herb-compound OB/DL values and compound-target records, in derived form | Public academic database; cite the TCMSP papers |
| SwissTargetPrediction (http://www.swisstargetprediction.ch/) | Supplementary target predictions for compounds with sparse TCMSP annotation | Free for academic use; cite the method |
| UniProt (https://www.uniprot.org/) | Gene-symbol harmonisation | CC BY 4.0 |
| DisGeNET (https://www.disgenet.org/) | Processed target-disease association counts (GDA score >= 0.1) | Academic use; raw data not redistributed |
| OMIM (https://www.omim.org/) | Curated disease records, in processed form | OMIM terms; raw data not redistributed |
| DrugBank (https://go.drugbank.com/) | Approved-drug IDs and target links, in processed form | DrugBank terms; raw data not redistributed |
| STRING v12.0 (https://string-db.org/) | 198 high-confidence PPI edges within the target set | CC BY 4.0 |
| ChEMBL (https://www.ebi.ac.uk/chembl/) | Approved-drug indications (162 drug-disease edges) | CC BY 4.0 |
| KEGG REST (https://rest.kegg.jp/) | Human gene-pathway mapping and pathway names | KEGG terms; academic use with citation |
| Enrichr (https://maayanlab.cloud/Enrichr/) | GO Biological Process / Molecular Function / Cellular Component enrichment results | Free academic service |
| PubChem (https://pubchem.ncbi.nlm.nih.gov/) | 3D ligand conformers (SDF) | Public domain / free use |
| RCSB PDB (https://www.rcsb.org/) | Receptor structures (PDB IDs listed in docs/DATA.md) | CC0 1.0 |
| Hetionet v1.0 (https://het.io/) | Compound-Gene-Disease subgraph for the transfer benchmark | CC0 1.0 |
| AutoDock Vina 1.2.7 | Molecular docking program (not redistributed) | Apache 2.0; cite Eberhardt et al. 2021 and Trott & Olson 2010 |
| Open Babel | Receptor/ligand preparation (not redistributed) | GPL 2.0; cite O'Boyle et al. 2011 |

Third-party records that cannot be redistributed are represented only by derived,
summary-level tables that are sufficient to reproduce the analyses together with the
original source databases. No individually identifiable human data are included.
