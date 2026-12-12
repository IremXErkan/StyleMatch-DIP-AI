## Color ablation: which correction keeps the garment color stable?

**Finding.** Computing the white balance on the garment alone removes the garment's own color: the algorithms assume the measured pixels average to gray, so a red or green shirt is pushed toward gray. This also makes the colors look *consistent* across lights (low pairwise ΔE00) while moving them away from the true color (high ΔE00 to the reference, lower name agreement). Where the statistics come from matters more than which white-balance algorithm is used, and without a neutral object in the frame no statistic is reliable: background statistics help on a gray wall but hurt on wood or colored fabric. A sheet of white paper in the frame gives a known neutral reference (reference patch).

### Headline (per-condition masks): mean ΔE00 to the reference color

Lower is better. Without paper, the reference patch finds no sheet and falls back to no white balance.

| Scene | Correction | all | gray | beige | wood | fabric |
|---|---|---:|---:|---:|---:|---:|
| without paper | Baseline (no correction) | 8.87 | 8.85 | 8.87 | 8.86 | 8.89 |
| without paper | Best without reference patch | 8.63<br><sub>No WB + CLAHE</sub> | 6.17<br><sub>Shades of Gray (whole image) + CLAHE</sub> | 7.27<br><sub>White Patch (whole image)</sub> | 7.12<br><sub>No WB + gamma + CLAHE</sub> | 8.85<br><sub>No WB + CLAHE</sub> |
| without paper | Best reference patch | 8.63<br><sub>Reference patch (white paper) + CLAHE</sub> | 8.85<br><sub>Reference patch (white paper)</sub> | 8.87<br><sub>Reference patch (white paper)</sub> | 7.12<br><sub>Reference patch (white paper) + gamma + CLAHE</sub> | 8.85<br><sub>Reference patch (white paper) + CLAHE</sub> |
| with paper | Baseline (no correction) | 8.87 | 8.85 | 8.87 | 8.86 | 8.89 |
| with paper | Best without reference patch | 5.54<br><sub>White Patch (whole image)</sub> | 5.53<br><sub>White Patch (background)</sub> | 5.54<br><sub>White Patch (background)</sub> | 3.59<br><sub>White Patch (background) + gamma + CLAHE</sub> | 5.56<br><sub>White Patch (whole image)</sub> |
| with paper | Best reference patch | 5.09<br><sub>Reference patch (white paper)</sub> | 5.09<br><sub>Reference patch (white paper)</sub> | 5.08<br><sub>Reference patch (white paper)</sub> | 3.51<br><sub>Reference patch (white paper) + gamma + CLAHE</sub> | 5.11<br><sub>Reference patch (white paper)</sub> |

### Mask per condition (headline result: segmentation and color together)

#### Without paper

40 garments; mean ± std across garments; lower ΔE00 is better; ranked by ΔE00 to the uncorrected reference color; improvement is relative to the baseline.

| Rank | Configuration | ΔE00 to reference | Improvement | Pairwise ΔE00 | Name agreement |
|---:|---|---:|---:|---:|---:|
| 1 | No WB + CLAHE | 8.63 ± 2.37 | +2.7% | 14.52 ± 5.50 | 70% ± 27% |
| 2 | Reference patch (white paper) + CLAHE | 8.63 ± 2.37 | +2.7% | 14.52 ± 5.50 | 70% ± 27% |
| 3 | **No correction (baseline)** | 8.87 ± 2.49 | — | 13.76 ± 5.06 | 69% ± 29% |
| 4 | Reference patch (white paper) | 8.87 ± 2.49 | +0.0% | 13.76 ± 5.06 | 69% ± 29% |
| 5 | Shades of Gray (whole image) + CLAHE | 10.36 ± 6.79 | -16.8% | 10.58 ± 4.19 | 63% ± 38% |
| 6 | Shades of Gray (whole image) | 10.75 ± 6.90 | -21.2% | 10.24 ± 3.93 | 66% ± 37% |
| 7 | No WB + gamma + CLAHE | 11.55 ± 5.89 | -30.2% | 10.92 ± 7.96 | 60% ± 39% |
| 8 | Reference patch (white paper) + gamma + CLAHE | 11.55 ± 5.89 | -30.2% | 10.92 ± 7.96 | 60% ± 39% |
| 9 | No WB + gamma | 12.02 ± 6.36 | -35.6% | 10.70 ± 7.76 | 60% ± 39% |
| 10 | Reference patch (white paper) + gamma | 12.02 ± 6.36 | -35.6% | 10.70 ± 7.76 | 60% ± 39% |
| 11 | White Patch (whole image) | 12.82 ± 11.34 | -44.6% | 8.43 ± 4.45 | 63% ± 42% |
| 12 | White Patch (whole image) + CLAHE | 13.28 ± 11.12 | -49.8% | 9.14 ± 5.29 | 60% ± 42% |
| 13 | White Patch (whole image) + gamma + CLAHE | 13.42 ± 11.00 | -51.3% | 7.38 ± 6.33 | 55% ± 42% |
| 14 | White Patch (whole image) + gamma | 13.81 ± 10.87 | -55.7% | 6.95 ± 5.55 | 60% ± 42% |
| 15 | Shades of Gray (whole image) + gamma + CLAHE | 13.82 ± 8.30 | -55.8% | 5.41 ± 3.65 | 54% ± 43% |
| 16 | Shades of Gray (garment) + CLAHE | 14.37 ± 8.57 | -62.1% | 11.01 ± 4.13 | 49% ± 40% |
| 17 | Shades of Gray (whole image) + gamma | 14.44 ± 8.20 | -62.8% | 5.92 ± 4.26 | 52% ± 43% |
| 18 | Shades of Gray (garment) | 14.83 ± 8.88 | -67.2% | 10.53 ± 4.12 | 50% ± 41% |
| 19 | Gray World (whole image) + CLAHE | 15.64 ± 12.48 | -76.3% | 11.56 ± 5.48 | 51% ± 41% |
| 20 | White Patch (background) + gamma + CLAHE | 15.80 ± 12.91 | -78.1% | 7.58 ± 7.11 | 55% ± 42% |
| 21 | Gray World (whole image) | 16.13 ± 12.58 | -81.8% | 10.35 ± 4.18 | 54% ± 42% |
| 22 | White Patch (background) + gamma | 16.46 ± 12.65 | -85.6% | 7.01 ± 6.06 | 58% ± 42% |
| 23 | Shades of Gray (background) + CLAHE | 16.55 ± 14.63 | -86.6% | 10.00 ± 4.78 | 53% ± 41% |
| 24 | White Patch (background) | 16.60 ± 13.79 | -87.2% | 7.67 ± 4.41 | 53% ± 44% |
| 25 | White Patch (background) + CLAHE | 16.83 ± 13.17 | -89.7% | 8.09 ± 4.80 | 50% ± 44% |
| 26 | Shades of Gray (background) | 16.93 ± 14.72 | -90.9% | 9.09 ± 4.20 | 55% ± 42% |
| 27 | Gray World (background) + CLAHE | 17.01 ± 14.82 | -91.8% | 9.56 ± 4.31 | 53% ± 43% |
| 28 | Gray World (garment) + CLAHE | 17.17 ± 10.64 | -93.6% | 12.05 ± 7.35 | 32% ± 40% |
| 29 | Gray World (background) | 17.46 ± 15.05 | -96.8% | 8.73 ± 4.23 | 55% ± 42% |
| 30 | Gray World (garment) | 17.58 ± 10.86 | -98.3% | 10.47 ± 4.86 | 30% ± 38% |
| 31 | Shades of Gray (garment) + gamma + CLAHE | 17.77 ± 9.50 | -100.4% | 6.65 ± 3.73 | 40% ± 43% |
| 32 | Shades of Gray (garment) + gamma | 18.45 ± 9.75 | -108.1% | 6.58 ± 3.73 | 38% ± 43% |
| 33 | Gray World (whole image) + gamma + CLAHE | 18.86 ± 11.65 | -112.6% | 6.21 ± 4.73 | 44% ± 44% |
| 34 | Shades of Gray (background) + gamma + CLAHE | 19.30 ± 13.37 | -117.6% | 5.36 ± 4.15 | 43% ± 45% |
| 35 | Gray World (background) + gamma + CLAHE | 19.58 ± 13.35 | -120.7% | 5.26 ± 3.98 | 42% ± 45% |
| 36 | Gray World (whole image) + gamma | 19.69 ± 11.28 | -122.0% | 5.99 ± 4.44 | 42% ± 44% |
| 37 | Gray World (garment) + gamma + CLAHE | 20.11 ± 11.03 | -126.8% | 5.79 ± 4.94 | 26% ± 41% |
| 38 | Shades of Gray (background) + gamma | 20.26 ± 13.09 | -128.5% | 5.62 ± 4.46 | 40% ± 45% |
| 39 | Gray World (background) + gamma | 20.59 ± 13.14 | -132.2% | 5.41 ± 4.18 | 40% ± 46% |
| 40 | Gray World (garment) + gamma | 20.74 ± 11.30 | -133.9% | 6.18 ± 5.12 | 25% ± 41% |
| 41 | White Patch (garment) + gamma + CLAHE | 35.56 ± 26.65 | -301.0% | 7.34 ± 7.09 | 23% ± 40% |
| 42 | White Patch (garment) + gamma | 35.60 ± 26.69 | -301.4% | 6.56 ± 4.14 | 24% ± 41% |
| 43 | White Patch (garment) | 35.95 ± 28.98 | -305.4% | 4.42 ± 3.35 | 28% ± 44% |
| 44 | White Patch (garment) + CLAHE | 36.13 ± 28.88 | -307.4% | 4.61 ± 3.63 | 28% ± 44% |

Per background type (without paper): mean ΔE00 to reference

| Configuration | gray | beige | wood | fabric |
|---|---:|---:|---:|---:|
| No WB + CLAHE | 8.99 | 8.99 | 7.69 | **8.85** |
| Reference patch (white paper) + CLAHE | 8.99 | 8.99 | 7.69 | 8.85 |
| No correction (baseline) | 8.85 | 8.87 | 8.86 | 8.89 |
| Reference patch (white paper) | 8.85 | 8.87 | 8.86 | 8.89 |
| Shades of Gray (whole image) + CLAHE | **6.17** | 8.45 | 13.47 | 13.34 |
| Shades of Gray (whole image) | 6.25 | 8.75 | 14.40 | 13.58 |
| No WB + gamma + CLAHE | 13.38 | 13.59 | **7.12** | 12.12 |
| Reference patch (white paper) + gamma + CLAHE | 13.38 | 13.59 | 7.12 | 12.12 |
| No WB + gamma | 14.81 | 15.00 | 7.87 | 10.41 |
| Reference patch (white paper) + gamma | 14.81 | 15.00 | 7.87 | 10.41 |
| White Patch (whole image) | 6.58 | **7.27** | 16.89 | 20.54 |
| White Patch (whole image) + CLAHE | 7.88 | 8.38 | 15.68 | 21.19 |
| White Patch (whole image) + gamma + CLAHE | 10.85 | 10.02 | 11.81 | 21.01 |
| White Patch (whole image) + gamma | 11.39 | 10.83 | 12.75 | 20.26 |
| Shades of Gray (whole image) + gamma + CLAHE | 11.86 | 13.44 | 13.96 | 16.01 |
| Shades of Gray (garment) + CLAHE | 12.24 | 12.78 | 16.44 | 16.03 |
| Shades of Gray (whole image) + gamma | 13.63 | 15.14 | 14.40 | 14.57 |
| Shades of Gray (garment) | 12.59 | 13.05 | 17.30 | 16.38 |
| Gray World (whole image) + CLAHE | 7.19 | 9.55 | 17.38 | 28.44 |
| White Patch (background) + gamma + CLAHE | 10.75 | 9.77 | 13.56 | 29.12 |
| Gray World (whole image) | 7.62 | 9.93 | 18.33 | 28.63 |
| White Patch (background) + gamma | 11.24 | 10.61 | 15.12 | 28.87 |
| Shades of Gray (background) + CLAHE | 6.17 | 8.62 | 18.78 | 32.65 |
| White Patch (background) | 6.83 | 7.83 | 21.95 | 29.79 |
| White Patch (background) + CLAHE | 8.25 | 8.96 | 20.00 | 30.10 |
| Shades of Gray (background) | 6.19 | 8.96 | 19.81 | 32.76 |
| Gray World (background) + CLAHE | 6.18 | 8.61 | 18.88 | 34.36 |
| Gray World (garment) + CLAHE | 17.35 | 17.37 | 16.77 | 17.18 |
| Gray World (background) | 6.21 | 8.96 | 19.91 | 34.75 |
| Gray World (garment) | 17.56 | 17.59 | 17.62 | 17.56 |
| Shades of Gray (garment) + gamma + CLAHE | 18.24 | 18.58 | 16.14 | 18.13 |
| Shades of Gray (garment) + gamma | 19.62 | 19.94 | 16.74 | 17.52 |
| Gray World (whole image) + gamma + CLAHE | 13.51 | 15.23 | 17.71 | 28.97 |
| Shades of Gray (background) + gamma + CLAHE | 11.84 | 13.53 | 19.81 | 32.02 |
| Gray World (background) + gamma + CLAHE | 11.87 | 13.51 | 19.91 | 33.01 |
| Gray World (whole image) + gamma | 15.17 | 16.80 | 18.36 | 28.44 |
| Gray World (garment) + gamma + CLAHE | 22.43 | 22.53 | 16.38 | 19.10 |
| Shades of Gray (background) + gamma | 13.59 | 15.31 | 20.35 | 31.79 |
| Gray World (background) + gamma | 13.61 | 15.28 | 20.42 | 33.05 |
| Gray World (garment) + gamma | 23.67 | 23.78 | 16.98 | 18.53 |
| White Patch (garment) + gamma + CLAHE | 36.27 | 36.27 | 33.92 | 35.80 |
| White Patch (garment) + gamma | 36.49 | 36.52 | 34.03 | 35.37 |
| White Patch (garment) | 35.94 | 35.94 | 35.96 | 35.98 |
| White Patch (garment) + CLAHE | 36.23 | 36.23 | 35.79 | 36.26 |

#### With paper

40 garments; mean ± std across garments; lower ΔE00 is better; ranked by ΔE00 to the uncorrected reference color; improvement is relative to the baseline.

| Rank | Configuration | ΔE00 to reference | Improvement | Pairwise ΔE00 | Name agreement |
|---:|---|---:|---:|---:|---:|
| 1 | Reference patch (white paper) | 5.09 ± 1.53 | +42.6% | 9.37 ± 4.51 | 85% ± 12% |
| 2 | Reference patch (white paper) + CLAHE | 5.23 ± 1.98 | +41.0% | 10.10 ± 5.29 | 81% ± 20% |
| 3 | White Patch (whole image) | 5.54 ± 1.50 | +37.5% | 10.17 ± 4.56 | 85% ± 12% |
| 4 | White Patch (background) | 5.55 ± 1.50 | +37.4% | 9.98 ± 4.39 | 86% ± 12% |
| 5 | White Patch (whole image) + CLAHE | 6.12 ± 2.19 | +31.0% | 11.57 ± 6.50 | 82% ± 16% |
| 6 | White Patch (background) + CLAHE | 6.14 ± 2.18 | +30.8% | 11.65 ± 6.45 | 82% ± 16% |
| 7 | Shades of Gray (background) + CLAHE | 6.55 ± 1.77 | +26.2% | 11.23 ± 4.69 | 78% ± 23% |
| 8 | Shades of Gray (whole image) + CLAHE | 6.55 ± 1.90 | +26.2% | 11.19 ± 5.09 | 78% ± 25% |
| 9 | Shades of Gray (background) | 7.00 ± 2.04 | +21.0% | 10.57 ± 4.15 | 81% ± 18% |
| 10 | Shades of Gray (whole image) | 7.12 ± 2.22 | +19.7% | 10.29 ± 4.09 | 81% ± 20% |
| 11 | No WB + CLAHE | 8.63 ± 2.37 | +2.7% | 14.52 ± 5.50 | 70% ± 27% |
| 12 | White Patch (background) + gamma + CLAHE | 8.69 ± 6.25 | +2.0% | 7.54 ± 6.31 | 69% ± 39% |
| 13 | White Patch (whole image) + gamma + CLAHE | 8.69 ± 6.27 | +2.0% | 7.75 ± 6.39 | 69% ± 39% |
| 14 | **No correction (baseline)** | 8.87 ± 2.49 | — | 13.76 ± 5.06 | 69% ± 29% |
| 15 | Reference patch (white paper) + gamma + CLAHE | 8.93 ± 6.61 | -0.7% | 6.60 ± 5.72 | 69% ± 40% |
| 16 | White Patch (whole image) + gamma | 9.02 ± 6.88 | -1.7% | 7.22 ± 5.50 | 70% ± 37% |
| 17 | White Patch (background) + gamma | 9.03 ± 6.85 | -1.8% | 6.99 ± 5.36 | 71% ± 37% |
| 18 | Reference patch (white paper) + gamma | 9.56 ± 7.33 | -7.8% | 5.67 ± 4.46 | 72% ± 38% |
| 19 | Shades of Gray (whole image) + gamma + CLAHE | 9.89 ± 5.97 | -11.5% | 6.53 ± 4.48 | 68% ± 37% |
| 20 | Shades of Gray (background) + gamma + CLAHE | 10.01 ± 5.98 | -12.8% | 7.20 ± 4.76 | 68% ± 38% |
| 21 | Shades of Gray (whole image) + gamma | 10.51 ± 6.94 | -18.5% | 6.49 ± 4.36 | 68% ± 35% |
| 22 | Shades of Gray (background) + gamma | 10.60 ± 6.95 | -19.5% | 6.70 ± 4.46 | 69% ± 37% |
| 23 | No WB + gamma + CLAHE | 11.00 ± 6.21 | -24.0% | 11.10 ± 8.03 | 61% ± 38% |
| 24 | No WB + gamma | 11.55 ± 6.99 | -30.2% | 11.05 ± 7.93 | 61% ± 38% |
| 25 | Gray World (whole image) + CLAHE | 12.62 ± 7.46 | -42.3% | 11.54 ± 4.79 | 57% ± 39% |
| 26 | Gray World (whole image) | 13.15 ± 7.77 | -48.3% | 11.18 ± 4.38 | 61% ± 38% |
| 27 | Gray World (background) + CLAHE | 13.31 ± 9.09 | -50.0% | 12.20 ± 5.57 | 57% ± 40% |
| 28 | Gray World (background) | 13.73 ± 9.34 | -54.8% | 11.05 ± 4.98 | 60% ± 40% |
| 29 | Shades of Gray (garment) + CLAHE | 14.37 ± 8.57 | -62.1% | 11.01 ± 4.13 | 49% ± 40% |
| 30 | Shades of Gray (garment) | 14.83 ± 8.88 | -67.2% | 10.53 ± 4.12 | 50% ± 41% |
| 31 | Gray World (whole image) + gamma + CLAHE | 16.09 ± 7.63 | -81.4% | 7.15 ± 5.41 | 48% ± 41% |
| 32 | Gray World (background) + gamma + CLAHE | 16.49 ± 8.64 | -86.0% | 7.84 ± 5.42 | 49% ± 43% |
| 33 | Gray World (whole image) + gamma | 16.91 ± 7.77 | -90.7% | 7.23 ± 4.88 | 46% ± 42% |
| 34 | Gray World (garment) + CLAHE | 17.17 ± 10.64 | -93.6% | 12.05 ± 7.35 | 32% ± 40% |
| 35 | Gray World (background) + gamma | 17.34 ± 8.53 | -95.5% | 7.42 ± 5.03 | 49% ± 44% |
| 36 | Shades of Gray (garment) + gamma + CLAHE | 17.55 ± 9.76 | -97.8% | 6.32 ± 3.21 | 40% ± 43% |
| 37 | Gray World (garment) | 17.58 ± 10.86 | -98.3% | 10.47 ± 4.86 | 30% ± 38% |
| 38 | Shades of Gray (garment) + gamma | 18.35 ± 10.10 | -106.9% | 6.76 ± 3.82 | 39% ± 42% |
| 39 | Gray World (garment) + gamma + CLAHE | 19.92 ± 11.44 | -124.6% | 5.86 ± 5.11 | 27% ± 41% |
| 40 | Gray World (garment) + gamma | 20.68 ± 11.73 | -133.2% | 6.19 ± 5.15 | 26% ± 40% |
| 41 | White Patch (garment) + gamma + CLAHE | 35.39 ± 26.73 | -299.0% | 7.63 ± 7.09 | 25% ± 42% |
| 42 | White Patch (garment) + gamma | 35.43 ± 26.77 | -299.5% | 6.73 ± 4.17 | 25% ± 42% |
| 43 | White Patch (garment) | 35.95 ± 28.98 | -305.4% | 4.42 ± 3.35 | 28% ± 44% |
| 44 | White Patch (garment) + CLAHE | 36.13 ± 28.88 | -307.4% | 4.61 ± 3.63 | 28% ± 44% |

Per background type (with paper): mean ΔE00 to reference

| Configuration | gray | beige | wood | fabric |
|---|---:|---:|---:|---:|
| Reference patch (white paper) | **5.09** | **5.08** | 5.08 | **5.11** |
| Reference patch (white paper) + CLAHE | 5.60 | 5.59 | 4.24 | 5.49 |
| White Patch (whole image) | 5.54 | 5.55 | 5.52 | 5.56 |
| White Patch (background) | 5.53 | 5.54 | 5.57 | 5.58 |
| White Patch (whole image) + CLAHE | 6.56 | 6.57 | 4.86 | 6.48 |
| White Patch (background) + CLAHE | 6.58 | 6.59 | 4.88 | 6.51 |
| Shades of Gray (background) + CLAHE | 6.07 | 7.65 | 6.11 | 6.35 |
| Shades of Gray (whole image) + CLAHE | 6.09 | 7.69 | 6.28 | 6.13 |
| Shades of Gray (background) | 6.07 | 8.02 | 7.45 | 6.47 |
| Shades of Gray (whole image) | 6.20 | 7.99 | 7.68 | 6.62 |
| No WB + CLAHE | 8.99 | 8.99 | 7.69 | 8.85 |
| White Patch (background) + gamma + CLAHE | 11.61 | 11.89 | 3.59 | 7.67 |
| White Patch (whole image) + gamma + CLAHE | 11.67 | 11.86 | 3.59 | 7.64 |
| No correction (baseline) | 8.85 | 8.87 | 8.86 | 8.89 |
| Reference patch (white paper) + gamma + CLAHE | 12.25 | 12.49 | **3.51** | 7.48 |
| White Patch (whole image) + gamma | 13.01 | 13.24 | 3.91 | 5.93 |
| White Patch (background) + gamma | 13.01 | 13.22 | 3.92 | 5.96 |
| Reference patch (white paper) + gamma | 13.97 | 14.22 | 4.05 | 6.00 |
| Shades of Gray (whole image) + gamma + CLAHE | 12.35 | 13.56 | 5.67 | 7.98 |
| Shades of Gray (background) + gamma + CLAHE | 12.31 | 13.60 | 5.74 | 8.37 |
| Shades of Gray (whole image) + gamma | 14.14 | 15.25 | 6.01 | 6.64 |
| Shades of Gray (background) + gamma | 14.05 | 15.38 | 6.04 | 6.94 |
| No WB + gamma + CLAHE | 13.82 | 14.02 | 6.36 | 9.79 |
| No WB + gamma | 15.28 | 15.46 | 6.99 | 8.45 |
| Gray World (whole image) + CLAHE | 7.16 | 9.14 | 14.80 | 19.40 |
| Gray World (whole image) | 7.52 | 9.58 | 15.73 | 19.76 |
| Gray World (background) + CLAHE | 6.08 | 8.09 | 15.97 | 23.09 |
| Gray World (background) | 6.09 | 8.54 | 16.78 | 23.49 |
| Shades of Gray (garment) + CLAHE | 12.24 | 12.78 | 16.44 | 16.03 |
| Shades of Gray (garment) | 12.59 | 13.05 | 17.30 | 16.38 |
| Gray World (whole image) + gamma + CLAHE | 14.03 | 15.48 | 14.35 | 20.49 |
| Gray World (background) + gamma + CLAHE | 12.33 | 13.83 | 16.14 | 23.68 |
| Gray World (whole image) + gamma | 15.69 | 17.11 | 14.84 | 20.00 |
| Gray World (garment) + CLAHE | 17.35 | 17.37 | 16.77 | 17.18 |
| Gray World (background) + gamma | 14.08 | 15.56 | 16.30 | 23.41 |
| Shades of Gray (garment) + gamma + CLAHE | 18.63 | 18.96 | 15.85 | 16.76 |
| Gray World (garment) | 17.56 | 17.59 | 17.62 | 17.56 |
| Shades of Gray (garment) + gamma | 20.02 | 20.33 | 16.52 | 16.51 |
| Gray World (garment) + gamma + CLAHE | 22.70 | 22.82 | 16.35 | 17.83 |
| Gray World (garment) + gamma | 23.97 | 24.06 | 17.08 | 17.60 |
| White Patch (garment) + gamma + CLAHE | 36.30 | 36.30 | 33.99 | 34.97 |
| White Patch (garment) + gamma | 36.50 | 36.54 | 34.03 | 34.66 |
| White Patch (garment) | 35.94 | 35.94 | 35.96 | 35.98 |
| White Patch (garment) + CLAHE | 36.23 | 36.23 | 35.79 | 36.26 |

### Reference mask (isolates color correction from segmentation errors)

#### Without paper

40 garments; mean ± std across garments; lower ΔE00 is better; ranked by ΔE00 to the uncorrected reference color; improvement is relative to the baseline.

| Rank | Configuration | ΔE00 to reference | Improvement | Pairwise ΔE00 | Name agreement |
|---:|---|---:|---:|---:|---:|
| 1 | No WB + CLAHE | 8.63 ± 2.37 | +2.7% | 14.52 ± 5.50 | 70% ± 27% |
| 2 | Reference patch (white paper) + CLAHE | 8.63 ± 2.37 | +2.7% | 14.52 ± 5.50 | 70% ± 27% |
| 3 | **No correction (baseline)** | 8.87 ± 2.49 | — | 13.74 ± 5.06 | 69% ± 29% |
| 4 | Reference patch (white paper) | 8.87 ± 2.49 | +0.0% | 13.74 ± 5.06 | 69% ± 29% |
| 5 | Shades of Gray (whole image) + CLAHE | 10.36 ± 6.79 | -16.8% | 10.58 ± 4.19 | 63% ± 38% |
| 6 | Shades of Gray (whole image) | 10.75 ± 6.90 | -21.2% | 10.24 ± 3.93 | 66% ± 37% |
| 7 | No WB + gamma + CLAHE | 11.55 ± 5.89 | -30.2% | 10.92 ± 7.96 | 60% ± 39% |
| 8 | Reference patch (white paper) + gamma + CLAHE | 11.55 ± 5.89 | -30.2% | 10.92 ± 7.96 | 60% ± 39% |
| 9 | No WB + gamma | 12.02 ± 6.36 | -35.5% | 10.69 ± 7.76 | 60% ± 39% |
| 10 | Reference patch (white paper) + gamma | 12.02 ± 6.36 | -35.5% | 10.69 ± 7.76 | 60% ± 39% |
| 11 | White Patch (whole image) | 12.82 ± 11.34 | -44.5% | 8.43 ± 4.45 | 63% ± 42% |
| 12 | White Patch (whole image) + CLAHE | 13.28 ± 11.12 | -49.8% | 9.14 ± 5.29 | 60% ± 42% |
| 13 | White Patch (whole image) + gamma + CLAHE | 13.42 ± 11.00 | -51.3% | 7.38 ± 6.33 | 55% ± 42% |
| 14 | White Patch (whole image) + gamma | 13.81 ± 10.87 | -55.7% | 6.96 ± 5.55 | 60% ± 42% |
| 15 | Shades of Gray (whole image) + gamma + CLAHE | 13.82 ± 8.30 | -55.8% | 5.42 ± 3.65 | 54% ± 43% |
| 16 | Shades of Gray (garment) + CLAHE | 14.37 ± 8.57 | -62.1% | 11.00 ± 4.12 | 50% ± 40% |
| 17 | Shades of Gray (whole image) + gamma | 14.44 ± 8.20 | -62.8% | 5.92 ± 4.26 | 52% ± 43% |
| 18 | Shades of Gray (garment) | 14.83 ± 8.88 | -67.2% | 10.53 ± 4.12 | 50% ± 41% |
| 19 | Gray World (whole image) + CLAHE | 15.64 ± 12.48 | -76.3% | 11.56 ± 5.48 | 51% ± 41% |
| 20 | White Patch (background) + gamma + CLAHE | 15.80 ± 12.91 | -78.1% | 7.58 ± 7.11 | 55% ± 42% |
| 21 | Gray World (whole image) | 16.13 ± 12.58 | -81.8% | 10.35 ± 4.18 | 54% ± 42% |
| 22 | White Patch (background) + gamma | 16.46 ± 12.65 | -85.6% | 7.01 ± 6.06 | 58% ± 42% |
| 23 | Shades of Gray (background) + CLAHE | 16.55 ± 14.63 | -86.6% | 10.00 ± 4.78 | 53% ± 41% |
| 24 | White Patch (background) | 16.60 ± 13.79 | -87.1% | 7.67 ± 4.41 | 53% ± 44% |
| 25 | White Patch (background) + CLAHE | 16.83 ± 13.17 | -89.7% | 8.09 ± 4.80 | 50% ± 44% |
| 26 | Shades of Gray (background) | 16.93 ± 14.72 | -90.8% | 9.09 ± 4.20 | 55% ± 42% |
| 27 | Gray World (background) + CLAHE | 17.01 ± 14.82 | -91.8% | 9.56 ± 4.31 | 53% ± 43% |
| 28 | Gray World (garment) + CLAHE | 17.17 ± 10.64 | -93.6% | 12.04 ± 7.35 | 32% ± 40% |
| 29 | Gray World (background) | 17.46 ± 15.05 | -96.8% | 8.73 ± 4.23 | 55% ± 42% |
| 30 | Gray World (garment) | 17.58 ± 10.86 | -98.2% | 10.47 ± 4.86 | 30% ± 38% |
| 31 | Shades of Gray (garment) + gamma + CLAHE | 17.77 ± 9.50 | -100.4% | 6.65 ± 3.73 | 40% ± 43% |
| 32 | Shades of Gray (garment) + gamma | 18.45 ± 9.75 | -108.0% | 6.58 ± 3.73 | 38% ± 43% |
| 33 | Gray World (whole image) + gamma + CLAHE | 18.86 ± 11.65 | -112.6% | 6.21 ± 4.73 | 44% ± 44% |
| 34 | Shades of Gray (background) + gamma + CLAHE | 19.30 ± 13.37 | -117.6% | 5.37 ± 4.15 | 43% ± 45% |
| 35 | Gray World (background) + gamma + CLAHE | 19.58 ± 13.35 | -120.7% | 5.27 ± 3.97 | 42% ± 45% |
| 36 | Gray World (whole image) + gamma | 19.69 ± 11.28 | -122.0% | 6.00 ± 4.44 | 42% ± 44% |
| 37 | Gray World (garment) + gamma + CLAHE | 20.11 ± 11.03 | -126.8% | 5.79 ± 4.94 | 26% ± 41% |
| 38 | Shades of Gray (background) + gamma | 20.26 ± 13.09 | -128.4% | 5.62 ± 4.46 | 40% ± 45% |
| 39 | Gray World (background) + gamma | 20.59 ± 13.14 | -132.1% | 5.41 ± 4.18 | 40% ± 46% |
| 40 | Gray World (garment) + gamma | 20.74 ± 11.30 | -133.9% | 6.17 ± 5.13 | 25% ± 41% |
| 41 | White Patch (garment) + gamma + CLAHE | 35.56 ± 26.65 | -301.0% | 7.34 ± 7.09 | 23% ± 40% |
| 42 | White Patch (garment) + gamma | 35.61 ± 26.68 | -301.5% | 6.56 ± 4.14 | 24% ± 41% |
| 43 | White Patch (garment) | 35.95 ± 28.98 | -305.3% | 4.42 ± 3.35 | 28% ± 44% |
| 44 | White Patch (garment) + CLAHE | 36.13 ± 28.88 | -307.3% | 4.61 ± 3.63 | 28% ± 44% |

Per background type (without paper): mean ΔE00 to reference

| Configuration | gray | beige | wood | fabric |
|---|---:|---:|---:|---:|
| No WB + CLAHE | 8.99 | 8.99 | 7.69 | **8.85** |
| Reference patch (white paper) + CLAHE | 8.99 | 8.99 | 7.69 | 8.85 |
| No correction (baseline) | 8.86 | 8.87 | 8.86 | 8.89 |
| Reference patch (white paper) | 8.86 | 8.87 | 8.86 | 8.89 |
| Shades of Gray (whole image) + CLAHE | **6.17** | 8.45 | 13.47 | 13.34 |
| Shades of Gray (whole image) | 6.25 | 8.75 | 14.40 | 13.58 |
| No WB + gamma + CLAHE | 13.38 | 13.59 | **7.12** | 12.12 |
| Reference patch (white paper) + gamma + CLAHE | 13.38 | 13.59 | 7.12 | 12.12 |
| No WB + gamma | 14.80 | 15.00 | 7.87 | 10.41 |
| Reference patch (white paper) + gamma | 14.80 | 15.00 | 7.87 | 10.41 |
| White Patch (whole image) | 6.58 | **7.27** | 16.89 | 20.54 |
| White Patch (whole image) + CLAHE | 7.88 | 8.38 | 15.68 | 21.19 |
| White Patch (whole image) + gamma + CLAHE | 10.85 | 10.02 | 11.81 | 21.01 |
| White Patch (whole image) + gamma | 11.40 | 10.83 | 12.75 | 20.26 |
| Shades of Gray (whole image) + gamma + CLAHE | 11.86 | 13.44 | 13.96 | 16.01 |
| Shades of Gray (garment) + CLAHE | 12.25 | 12.78 | 16.44 | 16.03 |
| Shades of Gray (whole image) + gamma | 13.63 | 15.14 | 14.40 | 14.57 |
| Shades of Gray (garment) | 12.59 | 13.05 | 17.30 | 16.38 |
| Gray World (whole image) + CLAHE | 7.19 | 9.55 | 17.38 | 28.44 |
| White Patch (background) + gamma + CLAHE | 10.75 | 9.77 | 13.56 | 29.12 |
| Gray World (whole image) | 7.62 | 9.93 | 18.33 | 28.63 |
| White Patch (background) + gamma | 11.24 | 10.61 | 15.12 | 28.87 |
| Shades of Gray (background) + CLAHE | 6.17 | 8.62 | 18.78 | 32.65 |
| White Patch (background) | 6.83 | 7.83 | 21.95 | 29.79 |
| White Patch (background) + CLAHE | 8.25 | 8.96 | 20.00 | 30.10 |
| Shades of Gray (background) | 6.19 | 8.96 | 19.81 | 32.76 |
| Gray World (background) + CLAHE | 6.18 | 8.61 | 18.88 | 34.36 |
| Gray World (garment) + CLAHE | 17.35 | 17.37 | 16.77 | 17.18 |
| Gray World (background) | 6.21 | 8.96 | 19.91 | 34.75 |
| Gray World (garment) | 17.56 | 17.59 | 17.62 | 17.56 |
| Shades of Gray (garment) + gamma + CLAHE | 18.24 | 18.58 | 16.14 | 18.13 |
| Shades of Gray (garment) + gamma | 19.61 | 19.94 | 16.74 | 17.52 |
| Gray World (whole image) + gamma + CLAHE | 13.51 | 15.23 | 17.71 | 28.97 |
| Shades of Gray (background) + gamma + CLAHE | 11.84 | 13.53 | 19.81 | 32.02 |
| Gray World (background) + gamma + CLAHE | 11.87 | 13.51 | 19.91 | 33.01 |
| Gray World (whole image) + gamma | 15.18 | 16.80 | 18.36 | 28.44 |
| Gray World (garment) + gamma + CLAHE | 22.44 | 22.53 | 16.38 | 19.10 |
| Shades of Gray (background) + gamma | 13.59 | 15.31 | 20.35 | 31.79 |
| Gray World (background) + gamma | 13.61 | 15.28 | 20.42 | 33.05 |
| Gray World (garment) + gamma | 23.68 | 23.78 | 16.98 | 18.53 |
| White Patch (garment) + gamma + CLAHE | 36.27 | 36.27 | 33.92 | 35.80 |
| White Patch (garment) + gamma | 36.52 | 36.52 | 34.03 | 35.37 |
| White Patch (garment) | 35.94 | 35.94 | 35.96 | 35.98 |
| White Patch (garment) + CLAHE | 36.23 | 36.23 | 35.79 | 36.26 |

#### With paper

40 garments; mean ± std across garments; lower ΔE00 is better; ranked by ΔE00 to the uncorrected reference color; improvement is relative to the baseline.

| Rank | Configuration | ΔE00 to reference | Improvement | Pairwise ΔE00 | Name agreement |
|---:|---|---:|---:|---:|---:|
| 1 | Reference patch (white paper) | 5.09 ± 1.53 | +42.6% | 9.37 ± 4.51 | 85% ± 12% |
| 2 | Reference patch (white paper) + CLAHE | 5.23 ± 1.98 | +41.0% | 10.10 ± 5.29 | 81% ± 20% |
| 3 | White Patch (whole image) | 5.54 ± 1.50 | +37.5% | 10.17 ± 4.56 | 85% ± 12% |
| 4 | White Patch (background) | 5.55 ± 1.50 | +37.4% | 9.98 ± 4.39 | 86% ± 12% |
| 5 | White Patch (whole image) + CLAHE | 6.12 ± 2.19 | +31.0% | 11.57 ± 6.50 | 82% ± 16% |
| 6 | White Patch (background) + CLAHE | 6.14 ± 2.18 | +30.8% | 11.65 ± 6.45 | 82% ± 16% |
| 7 | Shades of Gray (background) + CLAHE | 6.55 ± 1.77 | +26.2% | 11.23 ± 4.69 | 78% ± 23% |
| 8 | Shades of Gray (whole image) + CLAHE | 6.55 ± 1.90 | +26.2% | 11.19 ± 5.09 | 78% ± 25% |
| 9 | Shades of Gray (background) | 7.00 ± 2.04 | +21.0% | 10.57 ± 4.15 | 81% ± 18% |
| 10 | Shades of Gray (whole image) | 7.12 ± 2.22 | +19.7% | 10.29 ± 4.09 | 81% ± 20% |
| 11 | No WB + CLAHE | 8.63 ± 2.37 | +2.7% | 14.52 ± 5.50 | 70% ± 27% |
| 12 | White Patch (whole image) + gamma + CLAHE | 8.69 ± 6.27 | +2.0% | 7.75 ± 6.39 | 69% ± 39% |
| 13 | White Patch (background) + gamma + CLAHE | 8.69 ± 6.25 | +2.0% | 7.54 ± 6.31 | 69% ± 39% |
| 14 | **No correction (baseline)** | 8.87 ± 2.49 | — | 13.74 ± 5.06 | 69% ± 29% |
| 15 | Reference patch (white paper) + gamma + CLAHE | 8.93 ± 6.61 | -0.7% | 6.60 ± 5.72 | 69% ± 40% |
| 16 | White Patch (whole image) + gamma | 9.02 ± 6.88 | -1.7% | 7.22 ± 5.50 | 70% ± 37% |
| 17 | White Patch (background) + gamma | 9.03 ± 6.85 | -1.8% | 6.99 ± 5.36 | 71% ± 37% |
| 18 | Reference patch (white paper) + gamma | 9.56 ± 7.33 | -7.8% | 5.67 ± 4.46 | 72% ± 38% |
| 19 | Shades of Gray (whole image) + gamma + CLAHE | 9.89 ± 5.97 | -11.5% | 6.53 ± 4.48 | 68% ± 37% |
| 20 | Shades of Gray (background) + gamma + CLAHE | 10.01 ± 5.98 | -12.8% | 7.20 ± 4.76 | 68% ± 38% |
| 21 | Shades of Gray (whole image) + gamma | 10.51 ± 6.94 | -18.5% | 6.49 ± 4.36 | 68% ± 35% |
| 22 | Shades of Gray (background) + gamma | 10.60 ± 6.95 | -19.5% | 6.70 ± 4.46 | 69% ± 37% |
| 23 | No WB + gamma + CLAHE | 11.00 ± 6.21 | -24.0% | 11.10 ± 8.03 | 61% ± 38% |
| 24 | No WB + gamma | 11.55 ± 6.99 | -30.2% | 11.05 ± 7.93 | 61% ± 38% |
| 25 | Gray World (whole image) + CLAHE | 12.62 ± 7.46 | -42.3% | 11.54 ± 4.79 | 57% ± 39% |
| 26 | Gray World (whole image) | 13.15 ± 7.77 | -48.2% | 11.18 ± 4.38 | 61% ± 38% |
| 27 | Gray World (background) + CLAHE | 13.31 ± 9.09 | -50.0% | 12.20 ± 5.57 | 57% ± 40% |
| 28 | Gray World (background) | 13.73 ± 9.34 | -54.7% | 11.05 ± 4.98 | 60% ± 40% |
| 29 | Shades of Gray (garment) + CLAHE | 14.37 ± 8.57 | -62.1% | 11.00 ± 4.12 | 50% ± 40% |
| 30 | Shades of Gray (garment) | 14.83 ± 8.88 | -67.2% | 10.53 ± 4.12 | 50% ± 41% |
| 31 | Gray World (whole image) + gamma + CLAHE | 16.09 ± 7.63 | -81.4% | 7.15 ± 5.41 | 48% ± 41% |
| 32 | Gray World (background) + gamma + CLAHE | 16.49 ± 8.64 | -85.9% | 7.84 ± 5.42 | 49% ± 43% |
| 33 | Gray World (whole image) + gamma | 16.91 ± 7.77 | -90.7% | 7.24 ± 4.88 | 46% ± 42% |
| 34 | Gray World (garment) + CLAHE | 17.17 ± 10.64 | -93.6% | 12.04 ± 7.35 | 32% ± 40% |
| 35 | Gray World (background) + gamma | 17.34 ± 8.53 | -95.4% | 7.42 ± 5.03 | 49% ± 44% |
| 36 | Shades of Gray (garment) + gamma + CLAHE | 17.54 ± 9.76 | -97.8% | 6.32 ± 3.22 | 40% ± 43% |
| 37 | Gray World (garment) | 17.58 ± 10.86 | -98.2% | 10.47 ± 4.86 | 30% ± 38% |
| 38 | Shades of Gray (garment) + gamma | 18.34 ± 10.10 | -106.8% | 6.76 ± 3.82 | 39% ± 42% |
| 39 | Gray World (garment) + gamma + CLAHE | 19.93 ± 11.44 | -124.6% | 5.85 ± 5.12 | 27% ± 41% |
| 40 | Gray World (garment) + gamma | 20.68 ± 11.73 | -133.1% | 6.19 ± 5.15 | 26% ± 40% |
| 41 | White Patch (garment) + gamma + CLAHE | 35.39 ± 26.73 | -299.0% | 7.63 ± 7.09 | 25% ± 42% |
| 42 | White Patch (garment) + gamma | 35.44 ± 26.77 | -299.5% | 6.72 ± 4.17 | 25% ± 42% |
| 43 | White Patch (garment) | 35.95 ± 28.98 | -305.3% | 4.42 ± 3.35 | 28% ± 44% |
| 44 | White Patch (garment) + CLAHE | 36.13 ± 28.88 | -307.3% | 4.61 ± 3.63 | 28% ± 44% |

Per background type (with paper): mean ΔE00 to reference

| Configuration | gray | beige | wood | fabric |
|---|---:|---:|---:|---:|
| Reference patch (white paper) | **5.09** | **5.08** | 5.08 | **5.11** |
| Reference patch (white paper) + CLAHE | 5.60 | 5.59 | 4.24 | 5.49 |
| White Patch (whole image) | 5.54 | 5.55 | 5.52 | 5.56 |
| White Patch (background) | 5.53 | 5.54 | 5.57 | 5.58 |
| White Patch (whole image) + CLAHE | 6.56 | 6.57 | 4.86 | 6.48 |
| White Patch (background) + CLAHE | 6.58 | 6.59 | 4.88 | 6.51 |
| Shades of Gray (background) + CLAHE | 6.07 | 7.65 | 6.11 | 6.35 |
| Shades of Gray (whole image) + CLAHE | 6.09 | 7.69 | 6.28 | 6.13 |
| Shades of Gray (background) | 6.07 | 8.02 | 7.45 | 6.47 |
| Shades of Gray (whole image) | 6.20 | 7.99 | 7.68 | 6.62 |
| No WB + CLAHE | 8.99 | 8.99 | 7.69 | 8.85 |
| White Patch (whole image) + gamma + CLAHE | 11.67 | 11.86 | 3.59 | 7.64 |
| White Patch (background) + gamma + CLAHE | 11.62 | 11.89 | 3.59 | 7.67 |
| No correction (baseline) | 8.86 | 8.87 | 8.86 | 8.89 |
| Reference patch (white paper) + gamma + CLAHE | 12.25 | 12.49 | **3.51** | 7.48 |
| White Patch (whole image) + gamma | 13.01 | 13.24 | 3.91 | 5.93 |
| White Patch (background) + gamma | 13.01 | 13.22 | 3.92 | 5.96 |
| Reference patch (white paper) + gamma | 13.97 | 14.22 | 4.05 | 6.00 |
| Shades of Gray (whole image) + gamma + CLAHE | 12.35 | 13.56 | 5.67 | 7.98 |
| Shades of Gray (background) + gamma + CLAHE | 12.31 | 13.60 | 5.74 | 8.37 |
| Shades of Gray (whole image) + gamma | 14.14 | 15.25 | 6.01 | 6.64 |
| Shades of Gray (background) + gamma | 14.05 | 15.38 | 6.04 | 6.94 |
| No WB + gamma + CLAHE | 13.82 | 14.02 | 6.36 | 9.79 |
| No WB + gamma | 15.28 | 15.46 | 6.99 | 8.45 |
| Gray World (whole image) + CLAHE | 7.16 | 9.14 | 14.80 | 19.40 |
| Gray World (whole image) | 7.52 | 9.58 | 15.73 | 19.76 |
| Gray World (background) + CLAHE | 6.08 | 8.09 | 15.97 | 23.09 |
| Gray World (background) | 6.09 | 8.54 | 16.78 | 23.49 |
| Shades of Gray (garment) + CLAHE | 12.25 | 12.78 | 16.44 | 16.03 |
| Shades of Gray (garment) | 12.59 | 13.05 | 17.30 | 16.38 |
| Gray World (whole image) + gamma + CLAHE | 14.03 | 15.48 | 14.35 | 20.49 |
| Gray World (background) + gamma + CLAHE | 12.33 | 13.83 | 16.14 | 23.68 |
| Gray World (whole image) + gamma | 15.69 | 17.11 | 14.84 | 20.00 |
| Gray World (garment) + CLAHE | 17.35 | 17.37 | 16.77 | 17.18 |
| Gray World (background) + gamma | 14.08 | 15.56 | 16.30 | 23.41 |
| Shades of Gray (garment) + gamma + CLAHE | 18.62 | 18.96 | 15.85 | 16.76 |
| Gray World (garment) | 17.56 | 17.59 | 17.62 | 17.56 |
| Shades of Gray (garment) + gamma | 20.02 | 20.33 | 16.52 | 16.51 |
| Gray World (garment) + gamma + CLAHE | 22.71 | 22.82 | 16.35 | 17.83 |
| Gray World (garment) + gamma | 23.98 | 24.06 | 17.08 | 17.60 |
| White Patch (garment) + gamma + CLAHE | 36.32 | 36.30 | 33.99 | 34.97 |
| White Patch (garment) + gamma | 36.52 | 36.54 | 34.03 | 34.66 |
| White Patch (garment) | 35.94 | 35.94 | 35.96 | 35.98 |
| White Patch (garment) + CLAHE | 36.23 | 36.23 | 35.79 | 36.26 |
