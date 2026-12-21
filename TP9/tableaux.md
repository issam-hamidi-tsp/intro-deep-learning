### Précision (moyenne sur les plis, ± écart-type entre plis)

| Modèle | Plis | MASE | Gain MASE / naïve saisonnière | CRPS (WQL) | Couverture 80 % | Largeur 80 % | Croisements |
|---|---|---|---|---|---|---|---|
| chronos-2-ctx2048 | 3 | 0.759 ± 0.075 | +27.9 % | 0.0494 ± 0.0053 | 76.2 % | 0.160 | 0.15 % |
| chronos-2 | 3 | 0.784 ± 0.069 | +25.4 % | 0.0514 ± 0.0047 | 76.7 % | 0.170 | 0.14 % |
| chronos-2-xl | 3 | 0.823 ± 0.094 | +22.0 % | 0.0529 ± 0.0059 | 79.3 % | 0.191 | 0.10 % |
| chronos-2-small | 3 | 0.839 ± 0.108 | +20.7 % | 0.0550 ± 0.0067 | 74.8 % | 0.174 | 0.11 % |
| patchtst | 3 | 0.881 ± 0.087 | +16.3 % | 0.0580 ± 0.0061 | 77.4 % | 0.201 | 4.24 % |
| chronos-2-synth | 3 | 0.885 ± 0.090 | +16.0 % | 0.0581 ± 0.0052 | 74.4 % | 0.193 | 0.13 % |
| dlinear | 3 | 0.921 ± 0.100 | +12.6 % | 0.0633 ± 0.0068 | 77.2 % | 0.290 | 9.08 % |
| tcn | 3 | 0.966 ± 0.096 | +8.3 % | 0.0646 ± 0.0063 | 78.7 % | 0.248 | 0.96 % |
| lstm | 3 | 1.062 ± 0.089 | -1.1 % | 0.0697 ± 0.0045 | 76.2 % | 0.258 | 2.71 % |
| snaive24 | 3 | 1.059 ± 0.149 | +0.0 % | 0.0707 ± 0.0132 | 78.4 % | 0.233 | 0.00 % |
| snaive168 | 3 | 1.188 ± 0.083 | -14.3 % | 0.0819 ± 0.0061 | 76.3 % | 0.304 | 0.00 % |
| naive | 3 | 3.406 ± 0.280 | -226.7 % | 0.2561 ± 0.0190 | 76.0 % | 0.925 | 0.00 % |

### Coût

| Modèle | Paramètres | Entraînement (s, somme des plis) | Inférence (s / 1 000 fenêtres) | Matériel |
|---|---|---|---|---|
| chronos-2-ctx2048 | 119 477 664 | 0 | 6.2579 | NVIDIA L4 |
| chronos-2 | 119 477 664 | 0 | 1.1885 | NVIDIA L4 |
| chronos-2-small-cpu | 27 934 624 | 0 | 3.5675 | cpu |
| chronos-2-xl | 119 477 664 | 0 | 1.2282 | NVIDIA L4 |
| chronos-2-small | 27 934 624 | 0 | 0.4728 | NVIDIA L4 |
| patchtst | 1 538 650 | 36 | 0.0030 | NVIDIA H100 NVL |
| chronos-2-synth | 118 985 888 | 0 | 1.1885 | NVIDIA L4 |
| dlinear | 145 586 | 13 | 0.0003 | NVIDIA H100 NVL |
| tcn | 175 002 | 45 | 0.0070 | NVIDIA H100 NVL |
| lstm | 385 370 | 75 | 0.0062 | NVIDIA H100 NVL |
| snaive24 | 0 | 0 | 0.0035 | cpu |
| snaive168 | 0 | 0 | 0.0034 | cpu |
| naive | 0 | 0 | 0.0035 | cpu |

### Expérience de fuite (exercice 4)

| Modèle | Pli | MASE | CRPS (WQL) |
|---|---|---|---|
| dlinear-leakscaler | 1 | 0.817 | 0.0604 |
| dlinear-leakwindows | 1 | 0.813 | 0.0607 |
| dlinear-ref | 1 | 0.816 | 0.0603 |
