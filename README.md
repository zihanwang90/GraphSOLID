# GraphSOLID

GraphSOLID is a research codebase for long-tailed node classification with diffusion-based minority node augmentation. The public release focuses on the original benchmark experiment path before the private UpbitHack replacement.

## What Is Included

- GraphSOLID training entry point: `main_te.py`
- Long-tailed GNN baselines and loss baselines
- Diffusion-based feature generation, center-loss guidance, classifier-free guidance, and learned edge completion
- Follow-up experiment runners for component analysis, updated baselines, diffusion-step sensitivity, class-balanced loss, and class-wise analysis
- Cleaned result summaries under `docs/results/`

Private datasets, generated model checkpoints, raw logs, Kaggle tokens, and large experiment outputs are intentionally excluded.

## Environment

The experiments were developed with PyTorch and PyTorch Geometric. A typical setup is:

```bash
conda create -n graphsolid python=3.10 -y
conda activate graphsolid
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
pip install torch-geometric torch-scatter torch-sparse -f https://data.pyg.org/whl/torch-2.5.0+cu121.html
pip install -r requirements.txt
```

If your CUDA/PyTorch version differs, install the matching PyG wheels from the official PyG wheel index.

## Quick Start

Run GraphSOLID on a benchmark long-tailed split:

```bash
python main_te.py \
  --dataset Cora \
  --net SAGE \
  --device cuda:0 \
  --seed 99 \
  --repeatition 5 \
  --epochs 150 \
  --classifier_patience 5 \
  --feat_dim 128 \
  --n_hid 128 \
  --lr 0.003 \
  --weight_decay 0.0001 \
  --pre_epochs 150 \
  --pretrain_patience 5 \
  --teacher_epochs 150 \
  --diff_epochs 6 \
  --diff_patience 5 \
  --dif_lr 0.0001 \
  --T 50 \
  --batch_size 32 \
  --n_channels 32 \
  --class_embedding_channel 128 \
  --time_embedding_channel 128 \
  --hard_factor 0.5 \
  --guidance_drop_prob 0.1 \
  --guidance 0.75 \
  --edge_candidate_factor 2 \
  --no_plot
```

Run the packaged follow-up suite:

```bash
python scripts/run_original_graphsolid_followups.py --suite table4 --dataset Cora --device cuda:0
python scripts/run_original_graphsolid_followups.py --suite updated_baselines --dataset Cora --device cuda:0
python scripts/run_original_graphsolid_followups.py --suite t_sensitivity --dataset Cora --device cuda:0 --t_values 50 100 200 400
```

For queue-style execution on Kaggle or a remote GPU machine, set `GRAPHSOLID_PYTHON` if needed:

```bash
export GRAPHSOLID_PYTHON=python
bash scripts/run_original_graphsolid_next_queue.sh
```

## Results

Selected cleaned result tables are provided in `docs/results/`:

- `cleaned_results_v13.md`: updated baselines, tuned ablations, and quality diagnostics
- `table2_cb_loss_row.md`: Class-Balanced Loss row for Table 2
- `classwise_f1_table5_five_seed.md`: five-seed class-wise F1 table for Table 5

## Datasets

The original benchmark experiments use public citation/co-purchase/coauthor graph datasets supported by PyTorch Geometric. The raw data directory is ignored by git and can be regenerated or downloaded locally when running experiments.

## Notes

This repository is prepared for reproducible research release. It does not include private UpbitHack data or private local experiment artifacts.
