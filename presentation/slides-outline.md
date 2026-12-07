# Final slide deck brief — Data Mining project (10 minutes)

> Create a ~12-slide academic-tech presentation with a modern dark navy or
> charcoal background, one electric-blue-to-violet accent gradient, simple
> cards, large readable typography, generous whitespace, and data-first
> layouts. Use charts for quantitative claims and a step-by-step reveal for
> the model pipeline. Keep animation subtle and optional. Maximum five short
> bullets per slide.
>
> Audience: data mining professor and classmates.
> Presenter: Zamo Rzgar Ahmed, Software Engineering, Beihang University.
> Course instructor: Prof. Richong Zhang.

## Slide 1 — Title
- Graph Neural Networks for Fraud Detection: A Survey and an Imbalance-Aware Approach
- Data Mining Course Project — Final Presentation
- Name, affiliation, email, and date

## Slide 2 — Why graphs for fraud detection?
- Fake reviews and fraudulent accounts damage revenue and user trust
- Fraudsters act in groups and mimic normal users (“camouflage”)
- Users, reviews, and products form graphs; relationships reveal suspicious behavior
- Visual: review graph with a highlighted fraud ring and camouflage edges

## Slide 3 — Problem definition
- Task: semi-supervised binary node classification — fraud (1) or genuine (0)
- Challenge 1: class imbalance — 14.5% fraud on YelpChi and 9.5% on Amazon
- Challenge 2: camouflage — fraudsters connect to honest entities to look normal
- Visual: `figures/fig3_imbalance_donuts.png`

## Slide 4 — Survey: structure-based methods
- FRAUDAR (KDD 2016): finds dense subgraphs created by lockstep fraud groups
- Camouflage-resistant, near-linear scalability, and provable bounds
- Limitation: ignores node features and available labels
- Visual: adjacency matrix with a highlighted dense block

## Slide 5 — Survey: GNN-based methods
- SemiGNN (ICDM 2019): multi-view attention and semi-supervised graph loss
- CARE-GNN (CIKM 2020): label-aware similarity and RL neighbor selection
- CARE-GNN released the YelpChi and Amazon benchmarks
- Limitation: RL selection adds complexity; imbalance is handled implicitly

## Slide 6 — Survey: imbalance and research gap
- PC-GNN (WWW 2021): label-balanced training and similarity-based neighbor sampling
- Loss-level class weighting is a simpler alternative for imbalance
- Research question: can a fixed supervised filter handle camouflage without RL?
- Second question: are balanced sampling and focal loss actually necessary?

## Slide 7 — Final method: Ours-v2
- Shared feature projection followed by relation-specific processing
- Similarity filter keeps the top ρ = 0.5 of neighbors per relation
- A label-independent cap of 32 neighbors bounds computation
- Relation-wise attention + residual connection + cross-relation attention
- Class-weighted cross-entropy plus label-aware similarity supervision
- Visual: pipeline without a balanced-sampler block; emphasize the simplified design

## Slide 8 — Experimental setup
- YelpChi: 45,954 nodes, 32 features, three relations
- Amazon: 11,944 nodes, 25 features, three relations
- Fixed stratified 40/20/40 train/validation/test split
- Baselines: GCN and SemiGNN; seeds 1, 7, and 42 for main comparisons
- 52 logged runs: main results, ablations, interaction, ρ sensitivity, and focal loss

## Slide 9 — Main results
- YelpChi AUROC: GCN 0.585, SemiGNN 0.801, Ours-v2 **0.855**
- YelpChi F1-macro: SemiGNN 0.540, Ours-v2 **0.696**
- Amazon: SemiGNN leads AUROC (0.959); Ours-v2 leads F1-macro (0.903)
- Takeaway: strong YelpChi gains, but no single model wins every Amazon metric
- Visual: `figures/fig1_main_results.png`

## Slide 10 — Multi-seed ablation
- Removing similarity: YelpChi AUROC 0.854 → 0.815; F1 also falls
- Amazon: removing similarity slightly raises AUROC but cuts F1 0.904 → 0.771
- Removing fraud-boosted sampling changes AUROC by less than 0.001
- Class weighting matters most for YelpChi decisions; its benefit is dataset-dependent
- Visual: `figures/fig2_ablation.png` and optionally `figures/fig4_interaction.png`

## Slide 11 — Reliability studies and conclusion
- YelpChi AUROC remains between 0.853 and 0.858 across tested ρ values
- Amazon shows a ranking-versus-decision trade-off as ρ changes
- Focal loss hurts YelpChi and gives only small Amazon gains → keep weighted CE
- Final model is simpler and matches the original across three seeds
- Limits: two review-fraud datasets, one fixed split, and only two implemented baselines
- Visuals: `figures/fig5_rho_sensitivity.png` and `figures/fig6_loss_comparison.png`

## Slide 12 — Questions
- Code, configurations, and all 52 results: github.com/ZamoRzgar/gnn-fraud-detection
- Six-page IEEE ICDM-format report included in the repository
- Contact email

## Speaker notes
- Timing: approximately 45–50 seconds per slide; spend most time on slides 7, 9, and 10.
- Explain AUROC/AUPRC as ranking metrics and F1-macro as binary decision quality.
- Do not claim the model is universally better or production-ready.
- The negative sampling and focal-loss results apply to this implementation and
  experimental setting, not to those methods in general.
- Backup details: fixed split random state 2; ρ = 0.5; auxiliary weight 0.1;
  hidden dimension 64; Adam learning rate 0.01; 100 epochs; CPU training.
