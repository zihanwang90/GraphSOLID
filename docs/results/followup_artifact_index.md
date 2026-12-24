# Supplementary Cora-LT follow-up artifact index

Archive: [cora_lt_followup_outputs_20260911.zip](../../artifacts/cora_lt_followup_outputs_20260911.zip)  
SHA-256: cdcdcdb8f53e545af038e24f74d817eaeda212a43852f23261c6150e42fab2fd  
Archive size: 609,167 bytes  
Contents: 66 files across three follow-up suites; all summary rows identify dataset Cora and seeds 100–104.

## Included experiment suites

| Archive directory | Contents |
|---|---|
| original_graphsolid_followup_updated_baselines_20260911_075737/ | Five-seed Cora runs for reweighting, Class-Balanced Loss, focal loss, Graph-DAO-style, GraphSANN-style, NodeMixup, and BAT-style baselines. |
| original_graphsolid_followup_tuned_ablation_20260911_083319/ | Five-seed Cora T=50 full GraphSOLID and component ablations, with seed CSVs, configuration JSON files, logs, and a summary CSV. |
| original_graphsolid_followup_final_candidates_20260911_075953/ | Five-seed Cora candidate configurations at T=50 and T=100, with seed CSVs, configurations, logs, and summary CSV. |

Each experiment directory includes the available seed CSVs, configuration JSON files, console logs, and summary CSV. Configuration JSON files preserve command-line arguments, seed lists, and the recorded working directory.

## How these materials relate to the manuscript

These are Cora-only supplementary follow-up runs from the original benchmark code path. They expose run-level evidence and execution settings. They must not be conflated with the six-dataset main-table results or represented as raw logs for that main table. The GraphSANN-style and BAT-style entries are the names used by the included runner; they are not claims of faithful reproduction of the official external implementations.

The separate [classwise_f1_cora_lt_five_seed_summary.md](classwise_f1_cora_lt_five_seed_summary.md) reports per-class mean ± standard deviation over five original benchmark runs. It is an aggregate class-wise summary, not a raw per-seed-by-class matrix.

The paired Cora-LT T=50 component-ablation test is documented in [paired_seed_analysis_cora_lt_t50.md](paired_seed_analysis_cora_lt_t50.md) and can be regenerated with [analyze_paired_ablation_seeds.py](../../scripts/analyze_paired_ablation_seeds.py).

The archive contains no private datasets, credentials, or model checkpoints. Benchmark data are expected to be obtained from their public source through the project data loader.