# Five-Seed Class-wise F1 Summary on Cora-LT

Source: original benchmark Table 4 Kaggle logs. All methods use GraphSAGE on the Cora-LT split with seeds 100–104 and GPU device cuda:0. Values are per-class mean ± standard deviation aggregated over five runs. This is a Cora-LT-only supplementary summary; it is separate from the six-dataset baseline comparison reported in the revised manuscript. The table gives five-run class-wise aggregates, not a raw per-seed-by-class matrix.

| Method | Class 0 | Class 1 | Class 2 | Class 3 | Class 4 | Class 5 | Class 6 | Macro-F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| SAGE | 0.1293 ± 0.2891 | 0.1237 ± 0.2767 | 0.4788 ± 0.4389 | 0.5829 ± 0.1286 | 0.3022 ± 0.3326 | 0.1508 ± 0.3372 | 0.0642 ± 0.1436 | 0.2617 ± 0.2459 |
| SAGE + DDPM | 0.4620 ± 0.2014 | 0.5106 ± 0.1730 | 0.7934 ± 0.0687 | 0.7045 ± 0.0807 | 0.1924 ± 0.3475 | 0.3082 ± 0.3676 | 0.3562 ± 0.2316 | 0.4753 ± 0.1602 |
| SAGE + DDPM + Center Loss | 0.6632 ± 0.0511 | 0.7638 ± 0.0286 | 0.9069 ± 0.0122 | 0.8368 ± 0.0455 | 0.7653 ± 0.1915 | 0.7794 ± 0.0357 | 0.6480 ± 0.0487 | 0.7662 ± 0.0520 |
| GraphSOLID | 0.6491 ± 0.0210 | 0.6744 ± 0.0258 | 0.8828 ± 0.0114 | 0.8218 ± 0.0105 | 0.7921 ± 0.0245 | 0.7042 ± 0.0413 | 0.5474 ± 0.0681 | 0.7245 ± 0.0206 |

LaTeX-friendly rows:

```latex
GraphSAGE & 0.1293$\pm$0.2891 & 0.1237$\pm$0.2767 & 0.4788$\pm$0.4389 & 0.5829$\pm$0.1286 & 0.3022$\pm$0.3326 & 0.1508$\pm$0.3372 & 0.0642$\pm$0.1436 & 0.2617$\pm$0.2459 \\
GraphSAGE + DDPM & 0.4620$\pm$0.2014 & 0.5106$\pm$0.1730 & 0.7934$\pm$0.0687 & 0.7045$\pm$0.0807 & 0.1924$\pm$0.3475 & 0.3082$\pm$0.3676 & 0.3562$\pm$0.2316 & 0.4753$\pm$0.1602 \\
GraphSAGE + DDPM + Center Loss & 0.6632$\pm$0.0511 & 0.7638$\pm$0.0286 & 0.9069$\pm$0.0122 & 0.8368$\pm$0.0455 & 0.7653$\pm$0.1915 & 0.7794$\pm$0.0357 & 0.6480$\pm$0.0487 & 0.7662$\pm$0.0520 \\
GraphSOLID & 0.6491$\pm$0.0210 & 0.6744$\pm$0.0258 & 0.8828$\pm$0.0114 & 0.8218$\pm$0.0105 & 0.7921$\pm$0.0245 & 0.7042$\pm$0.0413 & 0.5474$\pm$0.0681 & 0.7245$\pm$0.0206 \\
```