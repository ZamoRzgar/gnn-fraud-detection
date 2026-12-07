# GNN-based Fraud Detection

**Topic:** Graph Neural Networks for Fraud/Anomaly Detection

**Task:** Graph mining — semi-supervised node classification with class imbalance and camouflage

**Datasets:** YelpChi and Amazon fraud benchmarks released with CARE-GNN

**Final report:** Six pages in IEEE ICDM format (`report/main.pdf`)

## Course requirements

| Component | Weight | Due |
|---|---|---|
| Midterm project (survey) | 30% | Oct 29 |
| Final project | 60% | Jan 15 |
| — Presentation, 10 min | | Weeks 6–7 |
| — Report, 6 pages, KDD/ICDM format (LaTeX) | | Weeks 14–15 |
| — Code | | with report |
| Attendance | 10% | — |

The project surveys five papers, identifies class imbalance and camouflage as
central problems, implements a proposed solution, and evaluates it on two
datasets. FRAUDAR (KDD), SemiGNN (ICDM), and the IEEE TKDE graph-anomaly
survey satisfy the three-paper requirement from the specified venues.

## Final approach

Ours-v2 is a multi-relation GNN with:

1. Label-supervised similarity scoring and top-ρ neighbor filtering for
   camouflage resistance.
2. A label-independent degree cap of 32 neighbors to bound computation.
3. Dot-product attention within each relation, residual connections, and
   learned attention across relations.
4. Normalized inverse-frequency class-weighted cross-entropy for imbalance.

The original model also used PC-GNN-style fraud-boosted neighborhood
sampling. Three-seed ablations showed no measurable benefit, so the final
model removes it. Focal loss was also tested and rejected because it did not
improve results consistently.

## Main results

Mean over training seeds 1, 7, and 42 with the same fixed data split:

| Dataset | Model | AUROC | F1-macro |
|---|---|---:|---:|
| YelpChi | GCN | 0.5850 | 0.4434 |
| YelpChi | SemiGNN | 0.8011 | 0.5397 |
| YelpChi | **Ours-v2** | **0.8545** | **0.6956** |
| Amazon | GCN | 0.8547 | 0.6208 |
| Amazon | SemiGNN | **0.9588** | 0.8775 |
| Amazon | Ours-v2 | 0.9443 | **0.9027** |

The results are dataset-dependent: Ours-v2 leads on every reported YelpChi
metric, while SemiGNN retains better Amazon AUROC/AUPRC and Ours-v2 has the
best Amazon F1-macro. This is a research prototype, not a production fraud
detection service.

## Experiments and reproducibility

`code/results/results.csv` contains 52 runs covering the main comparison,
three-seed ablations, a sampling/class-weight interaction study, keep-ratio
sensitivity, and focal loss. See `code/README.md` for setup and commands and
`ARCHITECTURE.md` for implementation details.

```bash
cd code
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python verify_setup.py
python -m src.table --meanstd
```

## Layout

```
papers/        surveyed papers and verified citations
report/        six-page LaTeX report, PDF, references, and report figure
code/          PyTorch/PyG implementation, result log, and figure generation
presentation/  final slide brief and figures generated from the result log
PLANNING.md    original project schedule
ARCHITECTURE.md data flow, models, training, and evaluation design
```
