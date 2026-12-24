# Table 2 Class-Balanced Loss Supplement

All runs use the original benchmark code path, GraphSAGE, seeds 100-104, and GPU device cuda:0.

| Method | Cora-LT Acc | Cora-LT bAcc | Cora-LT Macro-F1 | CiteSeer-LT Acc | CiteSeer-LT bAcc | CiteSeer-LT Macro-F1 | PubMed-LT Acc | PubMed-LT bAcc | PubMed-LT Macro-F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| GraphSAGE + Class-Balanced Loss | 0.8154 ± 0.0040 | 0.7684 ± 0.0121 | 0.7847 ± 0.0079 | 0.6600 ± 0.0250 | 0.6076 ± 0.0229 | 0.6046 ± 0.0249 | 0.6156 ± 0.0403 | 0.5554 ± 0.0879 | 0.5235 ± 0.0964 |

## Full Metrics

| Dataset | Accuracy | Balanced Acc | Macro-F1 | Minority Recall | Time/s | Peak MB |
|---|---:|---:|---:|---:|---:|---:|
| Cora-LT | 0.8154 ± 0.0040 | 0.7684 ± 0.0121 | 0.7847 ± 0.0079 | 0.6756 ± 0.0298 | 1.4 | 130.5 |
| CiteSeer-LT | 0.6600 ± 0.0250 | 0.6076 ± 0.0229 | 0.6046 ± 0.0249 | 0.5136 ± 0.0421 | 1.1 | 310.6 |
| PubMed-LT | 0.6156 ± 0.0403 | 0.5554 ± 0.0879 | 0.5235 ± 0.0964 | 0.5726 ± 0.1792 | 1.9 | 194.5 |