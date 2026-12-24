# Paired seed-level analysis: Cora-LT T=50 component ablations

This report is reproduced from the archived follow-up run bundle, directory original_graphsolid_followup_tuned_ablation_20260911_083319/.

- Dataset/split: Cora-LT (Cora benchmark, long-tailed training split).
- Model: GraphSAGE encoder with the GraphSOLID augmentation pipeline.
- Diffusion steps: T = 50.
- Seeds: 100, 101, 102, 103, 104.
- Metric: test Macro-F1.
- Pairing: the full configuration and each ablation are matched by seed.
- Test: exact two-sided sign-flip permutation test on the mean paired difference. There are 2^5 = 32 sign assignments. No multiplicity correction is applied; results are descriptive.

| Comparison (full minus variant) | Mean paired difference | SD of paired differences | Exact two-sided p |
|---|---:|---:|---:|
| w/o hard-sample selection | -0.000452 | 0.022681 | 1.0000 |
| w/o soft-label guidance | 0.009909 | 0.021085 | 0.3750 |
| w/o center loss | 0.247080 | 0.201674 | 0.0625 |
| w/o classifier-free guidance | 0.005767 | 0.022405 | 0.6875 |
| w/o learned edge predictor | 0.006024 | 0.012298 | 0.3125 |

The analysis supplies paired seed-level evidence for the Cora-LT T=50 component ablations. It is not a statistical comparison of GraphSOLID against BAT or GraphSANN, and it is not a substitute for the revised manuscript's six-dataset main benchmark table. With five pairs, the smallest attainable two-sided exact sign-flip p-value is 0.0625; none of the comparisons reaches the 0.05 threshold.

Reproduce the table with:

    python scripts/analyze_paired_ablation_seeds.py