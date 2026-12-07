# Code — GNN Fraud Detection

PyTorch + PyTorch Geometric implementation of GCN, SemiGNN, and the final
imbalance-aware Ours-v2 model on the YelpChi and Amazon fraud datasets.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Data

The YelpChi/Amazon benchmarks are distributed with CARE-GNN:
https://github.com/YingtongDou/CARE-GNN

This repository tracks the `.mat` files with Git LFS. After cloning, run:

```bash
git lfs pull
```

Alternatively, download `YelpChi.mat` and `Amazon.mat` from the CARE-GNN
release and place them under `data/`. The loaders use a fixed stratified
40/20/40 train/validation/test split; Amazon's unlabeled nodes remain in the
graph but are excluded from all masks.

## Training and evaluation

```bash
# Final model with the report's default configuration:
python -m src.train --dataset yelp --model ours_v2 --rho 0.5 --seed 42 --epochs 100
python -m src.train --dataset amazon --model ours_v2 --rho 0.5 --seed 42 --epochs 100

# Baselines:
python -m src.train --dataset yelp --model gcn --epochs 100
python -m src.train --dataset amazon --model semignn --epochs 100

# Tested alternatives and ablations:
python -m src.train --dataset yelp --model ours_v2 --loss focal --gamma 2.0
python -m src.train --dataset yelp --model ours --epochs 100
python -m src.train --dataset yelp --model ours_nofilter --epochs 100
python -m src.train --dataset yelp --model ours_nosampler --epochs 100
```

Models:

- `ours_v2` — final model: similarity filtering, label-independent degree
  cap, relation attention, and class-weighted CE.
- `ours` — original model with fraud-boosted balanced sampling.
- `ours_nofilter` — removes the similarity MLPs and their auxiliary loss.
- `ours_nosampler` — removes only the sampler's fraud bias.
- `semignn` — multi-view hierarchical attention with auxiliary graph loss.
- `gcn` — two-layer GCN on the flattened union graph.

Useful options include `--rho` for the filter keep-ratio, `--no_cw` to disable
class weights, `--loss {ce,focal}`, `--gamma`, and `--seed`. Every run appends
its full configuration and test metrics to `results/results.csv`.

```bash
python -m src.table           # best test-AUROC run per configuration
python -m src.table --meanstd # mean ± sample std grouped by configuration
python -m src.table --all     # all logged runs
```

## Verification and figures

```bash
python verify_setup.py       # one forward/backward pass per registered model
python make_figures.py       # rebuild presentation figures from results.csv
```

`verify_setup.py` is a shape/gradient smoke test, not a training run. The
figure script reads the saved result log and does not retrain models.

## Layout

- `src/data.py` — dataset loading, fixed masks, union and relation graphs
- `src/models.py` — model definitions and `build_model()` registry
- `src/train.py` — training, validation checkpoint selection, and result logging
- `src/evaluate.py` — AUROC, AUPRC, F1-macro, and Recall@k
- `src/table.py` — grouped result summaries
- `results/results.csv` — 52 completed experiment runs
- `make_figures.py` — final presentation charts
