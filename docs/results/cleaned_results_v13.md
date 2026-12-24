> **Scope:** This document summarizes Cora-LT-only follow-up runs from the original benchmark code path (seeds 100–104). These supplementary results are not a replacement for the six-dataset main-table results in the revised manuscript.

# GraphSOLID Follow-up Kaggle Results v13

All runs use the original benchmark code path on Cora-LT, GraphSAGE, seeds 100-104, GPU device cuda:0. Values are mean ± standard deviation over five seeds.

## Updated Baselines on Cora-LT

| Method | Accuracy | Balanced Acc | Macro-F1 | Minority Recall | Time/s | Peak MB |
|---|---:|---:|---:|---:|---:|---:|
| SAGE + Reweight | 0.8126 ± 0.0051 | 0.7627 ± 0.0112 | 0.7793 ± 0.0068 | 0.6634 ± 0.0253 | 1.3 | 130.5 |
| SAGE + Class-Balanced Loss | 0.8154 ± 0.0040 | 0.7684 ± 0.0121 | 0.7847 ± 0.0079 | 0.6756 ± 0.0298 | 1.4 | 130.5 |
| SAGE + Focal Loss | 0.5846 ± 0.3210 | 0.5634 ± 0.3063 | 0.5314 ± 0.3616 | 0.4777 ± 0.3142 | 1.2 | 130.5 |
| Graph-DAO-style | 0.4774 ± 0.1577 | 0.3372 ± 0.1905 | 0.2894 ± 0.2348 | 0.1484 ± 0.2043 | 1.0 | 158.3 |
| GraphSANN-style | 0.4524 ± 0.1925 | 0.3139 ± 0.2355 | 0.2699 ± 0.2764 | 0.1213 ± 0.2712 | 1.3 | 158.3 |
| NodeMixup | 0.6224 ± 0.2361 | 0.5227 ± 0.2641 | 0.5177 ± 0.3122 | 0.3751 ± 0.2855 | 1.6 | 158.3 |
| BAT-style | 0.4682 ± 0.1812 | 0.3108 ± 0.2202 | 0.2674 ± 0.2599 | 0.1092 ± 0.2441 | 1.3 | 222.3 |

## Final Configuration Candidates on Cora-LT

| Candidate | Accuracy | Balanced Acc | Macro-F1 | Minority Recall | Gen Time/s | Total Time/s | Peak MB |
|---|---:|---:|---:|---:|---:|---:|---:|
| candidate_T50_full | 0.8036 ± 0.0186 | 0.7550 ± 0.0306 | 0.7692 ± 0.0261 | 0.6584 ± 0.0499 | 18.2 | 45.7 | 1077.8 |
| candidate_T50_wo_hard | 0.8040 ± 0.0189 | 0.7581 ± 0.0245 | 0.7705 ± 0.0199 | 0.6649 ± 0.0384 | 18.1 | 45.5 | 1077.8 |
| candidate_T50_wo_cfg | 0.8006 ± 0.0110 | 0.7522 ± 0.0184 | 0.7689 ± 0.0156 | 0.6567 ± 0.0297 | 9.2 | 36.6 | 1077.8 |
| candidate_T50_wo_hard_wo_cfg | 0.8024 ± 0.0057 | 0.7560 ± 0.0117 | 0.7721 ± 0.0069 | 0.6615 ± 0.0224 | 9.2 | 36.8 | 1077.8 |
| candidate_T100_full | 0.7896 ± 0.0067 | 0.7375 ± 0.0123 | 0.7547 ± 0.0085 | 0.6358 ± 0.0233 | 36.0 | 63.5 | 1077.8 |
| candidate_T100_wo_hard | 0.7968 ± 0.0100 | 0.7533 ± 0.0134 | 0.7642 ± 0.0110 | 0.6630 ± 0.0226 | 36.0 | 63.4 | 1077.8 |
| candidate_T100_wo_cfg | 0.7928 ± 0.0087 | 0.7417 ± 0.0130 | 0.7602 ± 0.0088 | 0.6429 ± 0.0233 | 18.1 | 45.5 | 1077.8 |
| candidate_T100_wo_hard_wo_cfg | 0.7860 ± 0.0113 | 0.7378 ± 0.0196 | 0.7550 ± 0.0131 | 0.6396 ± 0.0340 | 18.1 | 44.9 | 1077.8 |

## Strict Ablation Under T=50 on Cora-LT

| Variant | Accuracy | Balanced Acc | Macro-F1 | Minority Recall | Gen Time/s | Total Time/s | Peak MB |
|---|---:|---:|---:|---:|---:|---:|---:|
| Full GraphSOLID (T=50) | 0.8050 ± 0.0145 | 0.7630 ± 0.0224 | 0.7740 ± 0.0198 | 0.6754 ± 0.0341 | 18.1 | 45.0 | 1077.8 |
| w/o hard-node selection | 0.8060 ± 0.0124 | 0.7630 ± 0.0213 | 0.7745 ± 0.0169 | 0.6764 ± 0.0392 | 18.1 | 45.0 | 1077.8 |
| w/o soft-label guidance | 0.7962 ± 0.0116 | 0.7517 ± 0.0161 | 0.7641 ± 0.0133 | 0.6602 ± 0.0245 | 18.1 | 45.1 | 1077.8 |
| w/o center loss | 0.6276 ± 0.1368 | 0.5340 ± 0.1647 | 0.5269 ± 0.2017 | 0.3996 ± 0.1845 | 18.2 | 42.7 | 1077.8 |
| w/o classifier-free guidance | 0.7984 ± 0.0059 | 0.7553 ± 0.0081 | 0.7682 ± 0.0078 | 0.6710 ± 0.0166 | 9.2 | 36.2 | 1077.8 |
| w/o learned edge predictor | 0.8058 ± 0.0086 | 0.7544 ± 0.0111 | 0.7680 ± 0.0087 | 0.6496 ± 0.0195 | 18.2 | 45.6 | 1077.8 |

## Generated-Sample Quality Diagnostics

| Setting | Teacher target prob | Teacher match | Guidance entropy | Source L2 | Center L2 | Edge same-label | New edges |
|---|---:|---:|---:|---:|---:|---:|---:|
| candidate_T50_full | 0.0701 | 0.0590 | 1.1673 | 16.2041 | 16.1374 | 0.1278 | 1217.8000 |
| candidate_T50_wo_hard | 0.0713 | 0.0577 | 1.1661 | 16.2031 | 16.1349 | 0.1293 | 1217.8000 |
| candidate_T50_wo_cfg | 0.0796 | 0.0656 | 1.1619 | 16.2447 | 16.1877 | 0.1442 | 1241.6000 |
| candidate_T50_wo_hard_wo_cfg | 0.0774 | 0.0662 | 1.1664 | 16.2449 | 16.1869 | 0.1377 | 1241.6000 |
| Full GraphSOLID (T=50) | 0.0724 | 0.0630 | 1.1634 | 16.2165 | 16.1480 | 0.1311 | 1217.8000 |

## Recommended Frozen Numbers

Use T=50 for the final reported GraphSOLID configuration. Full GraphSOLID and w/o hard-node selection are statistically very close; the safest wording is that hard-node selection is neutral on Cora-LT under this tuned setting, while center loss, soft-label guidance, CFG, and the learned edge predictor provide clearer support. Do not claim every module is strictly positive.