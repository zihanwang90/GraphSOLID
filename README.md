# GraphSOLID

GraphSOLID is a research codebase for imbalanced graph node classification with diffusion-based minority-node augmentation.

## Public source bundle

The complete source snapshot is provided as **[GraphSOLID-HeteroSOLID-public.zip](./GraphSOLID-HeteroSOLID-public.zip)**. Download and extract this archive before running the commands below. The paths in this README are relative to the extracted directory.

The archive contains:

- GraphSOLID training entry points, including `main_te.py`;
- model, diffusion, graph-building, and utility modules under `src/`;
- experiment configuration files under `configs/`;
- follow-up experiment runners under `scripts/`;
- the recorded software environment (`environment.yml`) and package list (`requirements.txt`);
- selected cleaned result summaries under `docs/results/`.

The follow-up runner `scripts/run_original_graphsolid_followups.py` provides the `table4`, `ablation`, `t_sensitivity`, `updated_baselines`, `final_candidates`, and `tuned_ablation` suites. It writes per-run configurations and logs to its output directory when experiments are executed.

## Environment

The project was developed with Python 3.10, PyTorch, and PyTorch Geometric. The archive includes an environment snapshot in `environment.yml` and a compact package list in `requirements.txt`.

CUDA and PyTorch-Geometric wheels are platform-specific. When recreating the environment on a different machine, install the PyTorch and PyG builds that match that machine's CUDA runtime, following the official PyTorch and PyG installation instructions. The environment file is a recorded environment snapshot; its local prefix and platform-specific package builds may need adjustment.

## Quick start

After extracting the archive and activating a compatible environment, a five-run Cora-LT GraphSOLID experiment can be launched with:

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

To inspect the follow-up runner's available options:

```bash
python scripts/run_original_graphsolid_followups.py --help
```

Examples of follow-up runs:

```bash
python scripts/run_original_graphsolid_followups.py --suite table4 --dataset Cora --device cuda:0
python scripts/run_original_graphsolid_followups.py --suite updated_baselines --dataset Cora --device cuda:0
python scripts/run_original_graphsolid_followups.py --suite t_sensitivity --dataset Cora --device cuda:0 --t_values 50 100 200 400
```

## Results and revision-response artifacts

Result summaries and supporting materials are directly browsable under [docs/results/README.md](docs/results/README.md):

- [Cora-LT five-seed class-wise F1 summary](docs/results/classwise_f1_cora_lt_five_seed_summary.md)
- [Cora-LT T=50 paired component-ablation analysis](docs/results/paired_seed_analysis_cora_lt_t50.md)
- [Follow-up artifact index and experiment scope](docs/results/followup_artifact_index.md)
- [Class-Balanced Loss summary](docs/results/table2_cb_loss_row.md)
- [Selected baseline, ablation, and generation-diagnostic summaries](docs/results/cleaned_results_v13.md)

The follow-up runner is directly available at [scripts/run_original_graphsolid_followups.py](scripts/run_original_graphsolid_followups.py). Its run suites write per-run configurations, console logs, per-seed aggregate-metric CSVs, and summary CSVs.

A supplementary Cora-LT run bundle is available at [artifacts/cora_lt_followup_outputs_20260911.zip](artifacts/cora_lt_followup_outputs_20260911.zip). It contains 66 files across updated-baseline, T=50 tuned-ablation, and T=50/T=100 candidate suites. The bundle covers Cora only, with seeds 100–104; it is not the raw six-dataset main-table record. The GraphSANN-style and BAT-style names in the runner identify the included variants and do not imply official-code reproductions.

Reproduce the paired T=50 component-ablation analysis with [scripts/analyze_paired_ablation_seeds.py](scripts/analyze_paired_ablation_seeds.py):

    python scripts/analyze_paired_ablation_seeds.py

## Data and artifact scope

The public bundle and supplementary Cora-LT archive expose the original benchmark code, selected run logs, configurations, and per-seed aggregate-metric CSVs. They do not include private datasets, Kaggle credentials, generated model checkpoints, or large local experiment outputs. Public benchmark datasets are expected to be obtained through their original sources or the supported dataset-loading utilities.

## License

The original GraphSOLID code and project documentation in this repository are licensed under the MIT License. See the [LICENSE](./LICENSE) file for the full license text.

This project-level license applies to original materials authored for GraphSOLID. Third-party components retain their respective licenses and notices; license files in individual third-party subdirectories continue to govern those components. Public benchmark datasets remain subject to the terms of their original sources.