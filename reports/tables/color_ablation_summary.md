## Color ablation: which correction keeps the garment color stable?

**Finding.** Computing the white balance on the garment alone removes the garment's own color: the algorithms assume the measured pixels average to gray, so a red or green shirt is pushed toward gray. This also makes the colors look *consistent* across lights (low pairwise ΔE00) while moving them away from the true color (high ΔE00 to the reference, lower name agreement). Where the statistics come from matters more than which white-balance algorithm is used, and without a neutral object in the frame no statistic is reliable: background statistics help on a gray wall but hurt on wood or colored fabric. A sheet of white paper in the frame gives a known neutral reference (reference patch).

### Headline (per-condition masks): mean ΔE00 to the reference color

Lower is better. Without paper, the reference patch finds no sheet and falls back to no white balance.

| Scene | Correction | all | gray | beige | wood | fabric |
|---|---|---:|---:|---:|---:|---:|
| without paper | Baseline (no correction) | 9.49 | 9.48 | 9.49 | 9.48 | 9.51 |
| without paper | Best without reference patch | 9.08<br><sub>No WB + CLAHE</sub> | 6.72<br><sub>White Patch (whole image)</sub> | 7.27<br><sub>White Patch (whole image)</sub> | 7.34<br><sub>No WB + gamma + CLAHE</sub> | 9.34<br><sub>No WB + CLAHE</sub> |
| without paper | Best reference patch | 9.08<br><sub>Reference patch (white paper) + CLAHE</sub> | 9.47<br><sub>Reference patch (white paper) + CLAHE</sub> | 9.47<br><sub>Reference patch (white paper) + CLAHE</sub> | 7.34<br><sub>Reference patch (white paper) + gamma + CLAHE</sub> | 9.34<br><sub>Reference patch (white paper) + CLAHE</sub> |
| with paper | Baseline (no correction) | 9.49 | 9.48 | 9.49 | 9.48 | 9.51 |
| with paper | Best without reference patch | 5.51<br><sub>White Patch (whole image)</sub> | 5.50<br><sub>White Patch (background)</sub> | 5.51<br><sub>White Patch (background)</sub> | 4.02<br><sub>White Patch (background) + gamma + CLAHE</sub> | 5.53<br><sub>White Patch (whole image)</sub> |
| with paper | Best reference patch | 5.22<br><sub>Reference patch (white paper)</sub> | 5.23<br><sub>Reference patch (white paper)</sub> | 5.22<br><sub>Reference patch (white paper)</sub> | 3.86<br><sub>Reference patch (white paper) + gamma + CLAHE</sub> | 5.24<br><sub>Reference patch (white paper)</sub> |

**Limitation of the synthetic setup.** The `dim` and `bright` conditions change exposure with a power law (gamma) on the sRGB values, which also changes contrast and saturation; a per-channel gain cannot undo it. A real camera under less or more light behaves mostly like a multiplicative gain in linear RGB, with highlights clipping to white. `dim_gain` (x0.4) and `bright_gain` (x1.8) model that and are reported separately below; real photos are the final test.

### By type of lighting change (per-condition masks, without paper): mean ΔE00

| Correction | Color casts | Exposure, gamma model | Exposure, gain model | Shadow |
|---|---:|---:|---:|---:|
| No correction (baseline) | 8.08 | 9.98 | 11.35 | 9.02 |
| Best other method<br><sub>No WB + CLAHE</sub> | 8.08 | 9.71 | 10.44 | 8.15 |
| Best reference patch<br><sub>Reference patch (white paper) + CLAHE</sub> | 8.08 | 9.71 | 10.44 | 8.15 |

### By type of lighting change (per-condition masks, with paper): mean ΔE00

| Correction | Color casts | Exposure, gamma model | Exposure, gain model | Shadow |
|---|---:|---:|---:|---:|
| No correction (baseline) | 8.08 | 9.98 | 11.35 | 9.02 |
| Best other method<br><sub>White Patch (whole image)</sub> | 2.43 | 9.84 | 5.43 | 6.27 |
| Best reference patch<br><sub>Reference patch (white paper)</sub> | 1.72 | 9.42 | 5.62 | 6.55 |

**Overexposed sheet.** A detected sheet is not used when more than 20% of its interior pixels are clipped in all three channels (>= 250): it no longer records the color of the light, so the reference patch falls back to no white balance, as when no sheet is found. Share of scenes with paper per condition:

| Condition | usable | overexposed | not found |
|---|---:|---:|---:|
| original | 100% | 0% | 0% |
| warm | 100% | 0% | 0% |
| fluorescent | 100% | 0% | 0% |
| cool | 100% | 0% | 0% |
| dim | 100% | 0% | 0% |
| bright | 100% | 0% | 0% |
| dim_gain | 100% | 0% | 0% |
| bright_gain | 0% | 50% | 50% |
| shadow | 100% | 0% | 0% |

### Mask per condition (headline result: segmentation and color together)

#### Without paper

40 garments; mean ± std across garments; lower ΔE00 is better; ranked by ΔE00 to the uncorrected reference color; improvement is relative to the baseline.

| Rank | Configuration | ΔE00 to reference | Improvement | Pairwise ΔE00 | Name agreement |
|---:|---|---:|---:|---:|---:|
| 1 | No WB + CLAHE | 9.08 ± 2.79 | +4.3% | 14.78 ± 5.78 | 71% ± 27% |
| 2 | Reference patch (white paper) + CLAHE | 9.08 ± 2.79 | +4.3% | 14.78 ± 5.78 | 71% ± 27% |
| 3 | **No correction (baseline)** | 9.49 ± 3.08 | — | 14.05 ± 5.19 | 68% ± 31% |
| 4 | Reference patch (white paper) | 9.49 ± 3.08 | -0.0% | 14.06 ± 5.19 | 68% ± 31% |
| 5 | Shades of Gray (whole image) + CLAHE | 11.20 ± 6.69 | -18.1% | 12.02 ± 4.60 | 61% ± 38% |
| 6 | Reference patch (white paper) + gamma + CLAHE | 11.39 ± 5.52 | -20.0% | 11.10 ± 7.70 | 62% ± 37% |
| 7 | No WB + gamma + CLAHE | 11.39 ± 5.52 | -20.0% | 11.10 ± 7.70 | 62% ± 37% |
| 8 | Shades of Gray (whole image) | 11.60 ± 6.83 | -22.3% | 11.51 ± 4.11 | 63% ± 36% |
| 9 | Reference patch (white paper) + gamma | 11.88 ± 5.96 | -25.2% | 11.03 ± 7.76 | 61% ± 38% |
| 10 | No WB + gamma | 11.88 ± 5.96 | -25.2% | 11.03 ± 7.76 | 61% ± 38% |
| 11 | White Patch (whole image) | 12.93 ± 11.51 | -36.2% | 7.36 ± 3.81 | 62% ± 43% |
| 12 | White Patch (whole image) + CLAHE | 13.43 ± 11.29 | -41.5% | 8.08 ± 4.77 | 60% ± 43% |
| 13 | White Patch (whole image) + gamma + CLAHE | 13.57 ± 11.10 | -43.0% | 6.65 ± 5.74 | 56% ± 43% |
| 14 | Shades of Gray (whole image) + gamma + CLAHE | 13.82 ± 8.12 | -45.6% | 6.86 ± 4.14 | 54% ± 42% |
| 15 | White Patch (whole image) + gamma | 13.92 ± 10.97 | -46.7% | 6.39 ± 5.28 | 60% ± 42% |
| 16 | Shades of Gray (whole image) + gamma | 14.36 ± 7.94 | -51.4% | 7.30 ± 4.81 | 52% ± 42% |
| 17 | Shades of Gray (garment) + CLAHE | 14.73 ± 8.49 | -55.2% | 12.10 ± 4.76 | 49% ± 40% |
| 18 | Shades of Gray (garment) | 15.24 ± 8.76 | -60.6% | 11.32 ± 4.01 | 50% ± 40% |
| 19 | White Patch (background) + gamma + CLAHE | 15.83 ± 12.92 | -66.8% | 7.05 ± 6.89 | 55% ± 43% |
| 20 | Gray World (whole image) + CLAHE | 16.03 ± 12.24 | -69.0% | 12.51 ± 5.37 | 51% ± 40% |
| 21 | Gray World (whole image) | 16.47 ± 12.37 | -73.6% | 11.45 ± 4.38 | 53% ± 40% |
| 22 | White Patch (background) + gamma | 16.48 ± 12.64 | -73.7% | 6.36 ± 5.67 | 58% ± 43% |
| 23 | White Patch (background) | 16.68 ± 13.84 | -75.7% | 6.65 ± 3.82 | 52% ± 44% |
| 24 | White Patch (background) + CLAHE | 16.95 ± 13.22 | -78.6% | 7.10 ± 4.44 | 49% ± 44% |
| 25 | Shades of Gray (background) + CLAHE | 17.12 ± 14.33 | -80.4% | 11.37 ± 5.53 | 53% ± 41% |
| 26 | Gray World (garment) + CLAHE | 17.47 ± 10.51 | -84.2% | 12.85 ± 7.69 | 31% ± 39% |
| 27 | Shades of Gray (background) | 17.50 ± 14.41 | -84.5% | 10.41 ± 4.84 | 54% ± 41% |
| 28 | Shades of Gray (garment) + gamma + CLAHE | 17.54 ± 9.17 | -84.8% | 7.43 ± 4.13 | 41% ± 42% |
| 29 | Gray World (background) + CLAHE | 17.54 ± 14.50 | -84.9% | 10.77 ± 5.09 | 53% ± 43% |
| 30 | Gray World (garment) | 17.95 ± 10.73 | -89.2% | 11.21 ± 4.64 | 30% ± 38% |
| 31 | Gray World (background) | 18.00 ± 14.71 | -89.7% | 10.05 ± 4.94 | 54% ± 42% |
| 32 | Shades of Gray (garment) + gamma | 18.19 ± 9.37 | -91.8% | 7.08 ± 3.71 | 39% ± 42% |
| 33 | Gray World (whole image) + gamma + CLAHE | 18.54 ± 11.60 | -95.4% | 7.50 ± 5.10 | 45% ± 43% |
| 34 | Shades of Gray (background) + gamma + CLAHE | 19.16 ± 13.32 | -102.0% | 6.91 ± 4.97 | 44% ± 44% |
| 35 | Gray World (whole image) + gamma | 19.35 ± 11.16 | -103.9% | 7.23 ± 4.90 | 44% ± 43% |
| 36 | Gray World (background) + gamma + CLAHE | 19.41 ± 13.30 | -104.6% | 6.76 ± 4.90 | 43% ± 44% |
| 37 | Gray World (garment) + gamma + CLAHE | 19.98 ± 10.85 | -110.5% | 6.88 ± 5.69 | 25% ± 40% |
| 38 | Shades of Gray (background) + gamma | 20.05 ± 13.05 | -111.3% | 7.21 ± 5.40 | 41% ± 45% |
| 39 | Gray World (background) + gamma | 20.35 ± 13.11 | -114.5% | 6.95 ± 5.26 | 41% ± 45% |
| 40 | Gray World (garment) + gamma | 20.61 ± 11.10 | -117.2% | 6.60 ± 5.06 | 25% ± 40% |
| 41 | White Patch (garment) | 36.22 ± 29.36 | -281.7% | 3.72 ± 2.99 | 29% ± 45% |
| 42 | White Patch (garment) + gamma + CLAHE | 36.28 ± 27.46 | -282.4% | 6.07 ± 5.94 | 24% ± 40% |
| 43 | White Patch (garment) + gamma | 36.31 ± 27.50 | -282.6% | 5.35 ± 3.17 | 25% ± 41% |
| 44 | White Patch (garment) + CLAHE | 36.41 ± 29.22 | -283.7% | 4.22 ± 4.10 | 29% ± 45% |

Per background type (without paper): mean ΔE00 to reference

| Configuration | gray | beige | wood | fabric |
|---|---:|---:|---:|---:|
| No WB + CLAHE | 9.47 | 9.47 | 8.06 | **9.34** |
| Reference patch (white paper) + CLAHE | 9.47 | 9.47 | 8.06 | 9.34 |
| No correction (baseline) | 9.48 | 9.49 | 9.48 | 9.51 |
| Reference patch (white paper) | 9.48 | 9.49 | 9.48 | 9.51 |
| Shades of Gray (whole image) + CLAHE | 7.37 | 9.24 | 14.02 | 14.19 |
| Reference patch (white paper) + gamma + CLAHE | 12.86 | 13.03 | **7.34** | 12.32 |
| No WB + gamma + CLAHE | 12.86 | 13.03 | 7.34 | 12.32 |
| Shades of Gray (whole image) | 7.49 | 9.48 | 15.04 | 14.40 |
| Reference patch (white paper) + gamma | 14.29 | 14.44 | 8.15 | 10.65 |
| No WB + gamma | 14.29 | 14.44 | 8.15 | 10.65 |
| White Patch (whole image) | **6.72** | **7.27** | 17.00 | 20.71 |
| White Patch (whole image) + CLAHE | 8.05 | 8.47 | 15.78 | 21.43 |
| White Patch (whole image) + gamma + CLAHE | 10.99 | 10.08 | 11.87 | 21.32 |
| Shades of Gray (whole image) + gamma + CLAHE | 11.62 | 12.82 | 14.31 | 16.52 |
| White Patch (whole image) + gamma | 11.51 | 10.83 | 12.84 | 20.52 |
| Shades of Gray (whole image) + gamma | 13.25 | 14.40 | 14.77 | 15.04 |
| Shades of Gray (garment) + CLAHE | 12.56 | 13.04 | 16.92 | 16.39 |
| Shades of Gray (garment) | 12.94 | 13.36 | 17.85 | 16.81 |
| White Patch (background) + gamma + CLAHE | 10.90 | 9.83 | 13.41 | 29.17 |
| Gray World (whole image) + CLAHE | 8.10 | 10.07 | 17.58 | 28.38 |
| Gray World (whole image) | 8.44 | 10.34 | 18.55 | 28.55 |
| White Patch (background) + gamma | 11.37 | 10.61 | 15.08 | 28.87 |
| White Patch (background) | 6.96 | 7.82 | 22.16 | 29.77 |
| White Patch (background) + CLAHE | 8.38 | 9.04 | 20.21 | 30.17 |
| Shades of Gray (background) + CLAHE | 7.34 | 9.40 | 19.03 | 32.71 |
| Gray World (garment) + CLAHE | 17.66 | 17.67 | 17.05 | 17.52 |
| Shades of Gray (background) | 7.45 | 9.71 | 20.06 | 32.80 |
| Shades of Gray (garment) + gamma + CLAHE | 17.63 | 17.94 | 16.36 | 18.23 |
| Gray World (background) + CLAHE | 7.36 | 9.40 | 19.14 | 34.26 |
| Gray World (garment) | 17.93 | 17.95 | 18.00 | 17.93 |
| Gray World (background) | 7.48 | 9.71 | 20.16 | 34.64 |
| Shades of Gray (garment) + gamma | 18.98 | 19.27 | 16.95 | 17.58 |
| Gray World (whole image) + gamma + CLAHE | 12.93 | 14.33 | 17.81 | 29.10 |
| Shades of Gray (background) + gamma + CLAHE | 11.70 | 13.06 | 19.82 | 32.07 |
| Gray World (whole image) + gamma | 14.55 | 15.88 | 18.46 | 28.50 |
| Gray World (background) + gamma + CLAHE | 11.72 | 13.05 | 19.93 | 32.95 |
| Gray World (garment) + gamma + CLAHE | 22.09 | 22.22 | 16.45 | 19.15 |
| Shades of Gray (background) + gamma | 13.35 | 14.66 | 20.33 | 31.85 |
| Gray World (background) + gamma | 13.36 | 14.64 | 20.40 | 33.01 |
| Gray World (garment) + gamma | 23.31 | 23.45 | 17.07 | 18.59 |
| White Patch (garment) | 36.21 | 36.21 | 36.23 | 36.24 |
| White Patch (garment) + gamma + CLAHE | 37.00 | 37.00 | 34.64 | 36.48 |
| White Patch (garment) + gamma | 37.22 | 37.24 | 34.75 | 36.03 |
| White Patch (garment) + CLAHE | 36.53 | 36.53 | 36.05 | 36.54 |

#### With paper

40 garments; mean ± std across garments; lower ΔE00 is better; ranked by ΔE00 to the uncorrected reference color; improvement is relative to the baseline.

| Rank | Configuration | ΔE00 to reference | Improvement | Pairwise ΔE00 | Name agreement |
|---:|---|---:|---:|---:|---:|
| 1 | Reference patch (white paper) | 5.22 ± 1.74 | +44.9% | 9.37 ± 4.29 | 85% ± 14% |
| 2 | Reference patch (white paper) + CLAHE | 5.31 ± 2.13 | +44.0% | 9.89 ± 4.92 | 81% ± 23% |
| 3 | White Patch (whole image) | 5.51 ± 1.64 | +41.9% | 9.63 ± 4.27 | 85% ± 14% |
| 4 | White Patch (background) | 5.52 ± 1.64 | +41.8% | 9.50 ± 4.14 | 86% ± 14% |
| 5 | White Patch (whole image) + CLAHE | 6.16 ± 2.39 | +35.1% | 10.81 ± 5.95 | 82% ± 19% |
| 6 | White Patch (background) + CLAHE | 6.17 ± 2.38 | +34.9% | 10.87 ± 5.91 | 82% ± 19% |
| 7 | Shades of Gray (whole image) + CLAHE | 7.64 ± 2.49 | +19.5% | 12.23 ± 4.99 | 76% ± 26% |
| 8 | Shades of Gray (background) + CLAHE | 7.67 ± 2.39 | +19.2% | 12.48 ± 5.09 | 76% ± 24% |
| 9 | Shades of Gray (background) | 8.20 ± 2.77 | +13.6% | 11.87 ± 4.54 | 78% ± 21% |
| 10 | Shades of Gray (whole image) | 8.21 ± 2.89 | +13.5% | 11.52 ± 4.35 | 78% ± 22% |
| 11 | White Patch (background) + gamma + CLAHE | 8.89 ± 6.09 | +6.3% | 7.95 ± 6.87 | 69% ± 39% |
| 12 | White Patch (whole image) + gamma + CLAHE | 8.89 ± 6.10 | +6.3% | 8.12 ± 6.89 | 69% ± 39% |
| 13 | Reference patch (white paper) + gamma + CLAHE | 9.08 ± 6.38 | +4.3% | 7.53 ± 6.29 | 69% ± 39% |
| 14 | No WB + CLAHE | 9.08 ± 2.79 | +4.3% | 14.78 ± 5.78 | 71% ± 27% |
| 15 | White Patch (whole image) + gamma | 9.15 ± 6.71 | +3.6% | 7.58 ± 5.98 | 70% ± 37% |
| 16 | White Patch (background) + gamma | 9.15 ± 6.68 | +3.5% | 7.42 ± 5.89 | 71% ± 37% |
| 17 | **No correction (baseline)** | 9.49 ± 3.08 | — | 14.05 ± 5.19 | 68% ± 31% |
| 18 | Reference patch (white paper) + gamma | 9.63 ± 7.07 | -1.4% | 6.79 ± 5.35 | 72% ± 38% |
| 19 | Shades of Gray (whole image) + gamma + CLAHE | 10.03 ± 5.46 | -5.7% | 7.97 ± 5.16 | 67% ± 35% |
| 20 | Shades of Gray (background) + gamma + CLAHE | 10.26 ± 5.49 | -8.1% | 8.64 ± 5.21 | 67% ± 36% |
| 21 | Shades of Gray (whole image) + gamma | 10.58 ± 6.38 | -11.5% | 7.86 ± 4.98 | 67% ± 35% |
| 22 | Shades of Gray (background) + gamma | 10.84 ± 6.40 | -14.2% | 8.34 ± 5.23 | 68% ± 36% |
| 23 | No WB + gamma + CLAHE | 10.86 ± 5.75 | -14.5% | 11.42 ± 7.91 | 63% ± 36% |
| 24 | No WB + gamma | 11.42 ± 6.51 | -20.4% | 11.42 ± 7.94 | 62% ± 37% |
| 25 | Gray World (whole image) + CLAHE | 13.10 ± 7.43 | -38.1% | 12.69 ± 4.82 | 57% ± 38% |
| 26 | Gray World (whole image) | 13.60 ± 7.76 | -43.3% | 12.14 ± 4.27 | 59% ± 37% |
| 27 | Gray World (background) + CLAHE | 13.99 ± 8.98 | -47.4% | 13.26 ± 5.55 | 57% ± 40% |
| 28 | Gray World (background) | 14.43 ± 9.24 | -52.0% | 12.24 ± 5.17 | 58% ± 40% |
| 29 | Shades of Gray (garment) + CLAHE | 14.73 ± 8.49 | -55.3% | 12.11 ± 4.76 | 49% ± 40% |
| 30 | Shades of Gray (garment) | 15.24 ± 8.76 | -60.6% | 11.33 ± 4.01 | 50% ± 40% |
| 31 | Gray World (whole image) + gamma + CLAHE | 15.82 ± 7.55 | -66.7% | 8.32 ± 5.51 | 49% ± 41% |
| 32 | Gray World (background) + gamma + CLAHE | 16.46 ± 8.76 | -73.5% | 9.23 ± 5.51 | 48% ± 43% |
| 33 | Gray World (whole image) + gamma | 16.61 ± 7.57 | -75.1% | 8.26 ± 5.04 | 48% ± 41% |
| 34 | Gray World (background) + gamma | 17.26 ± 8.61 | -81.9% | 8.81 ± 5.51 | 49% ± 44% |
| 35 | Shades of Gray (garment) + gamma + CLAHE | 17.30 ± 9.37 | -82.3% | 7.13 ± 3.60 | 41% ± 43% |
| 36 | Gray World (garment) + CLAHE | 17.48 ± 10.51 | -84.2% | 12.85 ± 7.69 | 31% ± 39% |
| 37 | Gray World (garment) | 17.95 ± 10.73 | -89.2% | 11.21 ± 4.64 | 30% ± 38% |
| 38 | Shades of Gray (garment) + gamma | 18.09 ± 9.68 | -90.7% | 7.29 ± 3.88 | 40% ± 42% |
| 39 | Gray World (garment) + gamma + CLAHE | 19.78 ± 11.23 | -108.4% | 6.84 ± 5.73 | 26% ± 40% |
| 40 | Gray World (garment) + gamma | 20.53 ± 11.50 | -116.4% | 6.66 ± 5.19 | 26% ± 39% |
| 41 | White Patch (garment) + gamma + CLAHE | 36.10 ± 27.57 | -280.5% | 6.29 ± 5.93 | 25% ± 42% |
| 42 | White Patch (garment) + gamma | 36.15 ± 27.61 | -280.9% | 5.47 ± 3.20 | 25% ± 42% |
| 43 | White Patch (garment) | 36.22 ± 29.36 | -281.7% | 3.72 ± 2.99 | 29% ± 45% |
| 44 | White Patch (garment) + CLAHE | 36.41 ± 29.22 | -283.7% | 4.22 ± 4.10 | 29% ± 45% |

Per background type (with paper): mean ΔE00 to reference

| Configuration | gray | beige | wood | fabric |
|---|---:|---:|---:|---:|
| Reference patch (white paper) | **5.23** | **5.22** | 5.21 | **5.24** |
| Reference patch (white paper) + CLAHE | 5.68 | 5.67 | 4.26 | 5.62 |
| White Patch (whole image) | 5.51 | 5.52 | 5.49 | 5.53 |
| White Patch (background) | 5.50 | 5.51 | 5.53 | 5.54 |
| White Patch (whole image) + CLAHE | 6.60 | 6.60 | 4.88 | 6.55 |
| White Patch (background) + CLAHE | 6.61 | 6.61 | 4.89 | 6.58 |
| Shades of Gray (whole image) + CLAHE | 7.30 | 8.63 | 7.31 | 7.31 |
| Shades of Gray (background) + CLAHE | 7.27 | 8.63 | 7.27 | 7.51 |
| Shades of Gray (background) | 7.36 | 8.96 | 8.72 | 7.76 |
| Shades of Gray (whole image) | 7.44 | 8.88 | 8.77 | 7.73 |
| White Patch (background) + gamma + CLAHE | 11.66 | 11.89 | 4.02 | 7.99 |
| White Patch (whole image) + gamma + CLAHE | 11.70 | 11.88 | 4.02 | 7.96 |
| Reference patch (white paper) + gamma + CLAHE | 12.22 | 12.45 | **3.86** | 7.80 |
| No WB + CLAHE | 9.47 | 9.47 | 8.06 | 9.34 |
| White Patch (whole image) + gamma | 12.96 | 13.15 | 4.28 | 6.21 |
| White Patch (background) + gamma | 12.96 | 13.14 | 4.29 | 6.23 |
| No correction (baseline) | 9.48 | 9.49 | 9.48 | 9.51 |
| Reference patch (white paper) + gamma | 13.81 | 14.04 | 4.37 | 6.28 |
| Shades of Gray (whole image) + gamma + CLAHE | 12.02 | 12.97 | 6.41 | 8.71 |
| Shades of Gray (background) + gamma + CLAHE | 12.09 | 13.15 | 6.60 | 9.19 |
| Shades of Gray (whole image) + gamma | 13.69 | 14.54 | 6.76 | 7.34 |
| Shades of Gray (background) + gamma | 13.75 | 14.77 | 7.00 | 7.83 |
| No WB + gamma + CLAHE | 13.24 | 13.41 | 6.70 | 10.08 |
| No WB + gamma | 14.70 | 14.85 | 7.35 | 8.80 |
| Gray World (whole image) + CLAHE | 8.07 | 9.72 | 15.13 | 19.50 |
| Gray World (whole image) | 8.36 | 10.04 | 16.13 | 19.86 |
| Gray World (background) + CLAHE | 7.29 | 9.00 | 16.28 | 23.37 |
| Gray World (background) | 7.39 | 9.39 | 17.18 | 23.75 |
| Shades of Gray (garment) + CLAHE | 12.56 | 13.05 | 16.92 | 16.39 |
| Shades of Gray (garment) | 12.94 | 13.36 | 17.85 | 16.81 |
| Gray World (whole image) + gamma + CLAHE | 13.36 | 14.54 | 14.59 | 20.80 |
| Gray World (background) + gamma + CLAHE | 12.11 | 13.33 | 16.28 | 24.12 |
| Gray World (whole image) + gamma | 14.99 | 16.15 | 15.10 | 20.20 |
| Gray World (background) + gamma | 13.77 | 14.91 | 16.52 | 23.82 |
| Shades of Gray (garment) + gamma + CLAHE | 17.96 | 18.28 | 16.11 | 16.86 |
| Gray World (garment) + CLAHE | 17.66 | 17.68 | 17.05 | 17.52 |
| Gray World (garment) | 17.93 | 17.96 | 18.00 | 17.93 |
| Shades of Gray (garment) + gamma | 19.34 | 19.64 | 16.79 | 16.60 |
| Gray World (garment) + gamma + CLAHE | 22.33 | 22.42 | 16.45 | 17.91 |
| Gray World (garment) + gamma | 23.58 | 23.68 | 17.20 | 17.67 |
| White Patch (garment) + gamma + CLAHE | 37.03 | 37.02 | 34.72 | 35.64 |
| White Patch (garment) + gamma | 37.22 | 37.25 | 34.80 | 35.31 |
| White Patch (garment) | 36.21 | 36.21 | 36.23 | 36.24 |
| White Patch (garment) + CLAHE | 36.53 | 36.53 | 36.05 | 36.54 |

### Reference mask (isolates color correction from segmentation errors)

#### Without paper

40 garments; mean ± std across garments; lower ΔE00 is better; ranked by ΔE00 to the uncorrected reference color; improvement is relative to the baseline.

| Rank | Configuration | ΔE00 to reference | Improvement | Pairwise ΔE00 | Name agreement |
|---:|---|---:|---:|---:|---:|
| 1 | No WB + CLAHE | 9.08 ± 2.79 | +4.3% | 14.78 ± 5.78 | 71% ± 27% |
| 2 | Reference patch (white paper) + CLAHE | 9.08 ± 2.79 | +4.3% | 14.78 ± 5.78 | 71% ± 27% |
| 3 | **No correction (baseline)** | 9.49 ± 3.08 | — | 14.05 ± 5.19 | 68% ± 31% |
| 4 | Reference patch (white paper) | 9.49 ± 3.08 | -0.0% | 14.05 ± 5.19 | 68% ± 31% |
| 5 | Shades of Gray (whole image) + CLAHE | 11.20 ± 6.69 | -18.1% | 12.02 ± 4.60 | 61% ± 38% |
| 6 | Reference patch (white paper) + gamma + CLAHE | 11.39 ± 5.52 | -20.0% | 11.10 ± 7.70 | 62% ± 37% |
| 7 | No WB + gamma + CLAHE | 11.39 ± 5.52 | -20.0% | 11.10 ± 7.70 | 62% ± 37% |
| 8 | Shades of Gray (whole image) | 11.60 ± 6.83 | -22.2% | 11.51 ± 4.11 | 63% ± 36% |
| 9 | Reference patch (white paper) + gamma | 11.88 ± 5.95 | -25.2% | 11.03 ± 7.76 | 61% ± 38% |
| 10 | No WB + gamma | 11.88 ± 5.95 | -25.2% | 11.03 ± 7.76 | 61% ± 38% |
| 11 | White Patch (whole image) | 12.92 ± 11.51 | -36.2% | 7.36 ± 3.81 | 62% ± 43% |
| 12 | White Patch (whole image) + CLAHE | 13.43 ± 11.29 | -41.5% | 8.08 ± 4.77 | 60% ± 43% |
| 13 | White Patch (whole image) + gamma + CLAHE | 13.57 ± 11.10 | -42.9% | 6.65 ± 5.74 | 56% ± 43% |
| 14 | Shades of Gray (whole image) + gamma + CLAHE | 13.82 ± 8.12 | -45.6% | 6.86 ± 4.14 | 54% ± 42% |
| 15 | White Patch (whole image) + gamma | 13.93 ± 10.97 | -46.7% | 6.39 ± 5.28 | 60% ± 42% |
| 16 | Shades of Gray (whole image) + gamma | 14.36 ± 7.94 | -51.4% | 7.30 ± 4.81 | 52% ± 42% |
| 17 | Shades of Gray (garment) + CLAHE | 14.73 ± 8.49 | -55.2% | 12.09 ± 4.75 | 50% ± 40% |
| 18 | Shades of Gray (garment) | 15.24 ± 8.76 | -60.6% | 11.32 ± 4.01 | 50% ± 40% |
| 19 | White Patch (background) + gamma + CLAHE | 15.83 ± 12.92 | -66.8% | 7.05 ± 6.89 | 55% ± 43% |
| 20 | Gray World (whole image) + CLAHE | 16.03 ± 12.24 | -69.0% | 12.51 ± 5.37 | 51% ± 40% |
| 21 | Gray World (whole image) | 16.47 ± 12.37 | -73.6% | 11.45 ± 4.38 | 53% ± 40% |
| 22 | White Patch (background) + gamma | 16.48 ± 12.64 | -73.7% | 6.36 ± 5.67 | 58% ± 43% |
| 23 | White Patch (background) | 16.68 ± 13.84 | -75.7% | 6.65 ± 3.82 | 52% ± 44% |
| 24 | White Patch (background) + CLAHE | 16.95 ± 13.22 | -78.6% | 7.10 ± 4.44 | 49% ± 44% |
| 25 | Shades of Gray (background) + CLAHE | 17.12 ± 14.33 | -80.4% | 11.37 ± 5.53 | 53% ± 41% |
| 26 | Gray World (garment) + CLAHE | 17.47 ± 10.51 | -84.1% | 12.84 ± 7.69 | 31% ± 39% |
| 27 | Shades of Gray (background) | 17.50 ± 14.41 | -84.5% | 10.41 ± 4.84 | 54% ± 41% |
| 28 | Shades of Gray (garment) + gamma + CLAHE | 17.54 ± 9.17 | -84.8% | 7.43 ± 4.12 | 41% ± 42% |
| 29 | Gray World (background) + CLAHE | 17.54 ± 14.50 | -84.9% | 10.77 ± 5.09 | 53% ± 43% |
| 30 | Gray World (garment) | 17.95 ± 10.73 | -89.2% | 11.21 ± 4.64 | 30% ± 38% |
| 31 | Gray World (background) | 18.00 ± 14.71 | -89.7% | 10.05 ± 4.94 | 54% ± 42% |
| 32 | Shades of Gray (garment) + gamma | 18.19 ± 9.37 | -91.7% | 7.08 ± 3.71 | 39% ± 42% |
| 33 | Gray World (whole image) + gamma + CLAHE | 18.54 ± 11.60 | -95.4% | 7.50 ± 5.10 | 45% ± 43% |
| 34 | Shades of Gray (background) + gamma + CLAHE | 19.16 ± 13.32 | -101.9% | 6.92 ± 4.97 | 44% ± 44% |
| 35 | Gray World (whole image) + gamma | 19.35 ± 11.16 | -103.9% | 7.24 ± 4.90 | 44% ± 43% |
| 36 | Gray World (background) + gamma + CLAHE | 19.41 ± 13.30 | -104.6% | 6.77 ± 4.90 | 43% ± 44% |
| 37 | Gray World (garment) + gamma + CLAHE | 19.98 ± 10.85 | -110.5% | 6.89 ± 5.69 | 25% ± 40% |
| 38 | Shades of Gray (background) + gamma | 20.05 ± 13.05 | -111.3% | 7.21 ± 5.40 | 41% ± 45% |
| 39 | Gray World (background) + gamma | 20.35 ± 13.11 | -114.5% | 6.95 ± 5.26 | 41% ± 45% |
| 40 | Gray World (garment) + gamma | 20.61 ± 11.10 | -117.2% | 6.60 ± 5.06 | 25% ± 40% |
| 41 | White Patch (garment) | 36.22 ± 29.36 | -281.7% | 3.72 ± 2.99 | 29% ± 45% |
| 42 | White Patch (garment) + gamma + CLAHE | 36.28 ± 27.46 | -282.3% | 6.07 ± 5.94 | 24% ± 40% |
| 43 | White Patch (garment) + gamma | 36.31 ± 27.50 | -282.7% | 5.34 ± 3.17 | 25% ± 41% |
| 44 | White Patch (garment) + CLAHE | 36.41 ± 29.22 | -283.7% | 4.22 ± 4.10 | 29% ± 45% |

Per background type (without paper): mean ΔE00 to reference

| Configuration | gray | beige | wood | fabric |
|---|---:|---:|---:|---:|
| No WB + CLAHE | 9.47 | 9.47 | 8.06 | **9.34** |
| Reference patch (white paper) + CLAHE | 9.47 | 9.47 | 8.06 | 9.34 |
| No correction (baseline) | 9.48 | 9.49 | 9.48 | 9.51 |
| Reference patch (white paper) | 9.48 | 9.49 | 9.48 | 9.51 |
| Shades of Gray (whole image) + CLAHE | 7.37 | 9.24 | 14.02 | 14.19 |
| Reference patch (white paper) + gamma + CLAHE | 12.86 | 13.03 | **7.34** | 12.32 |
| No WB + gamma + CLAHE | 12.86 | 13.03 | 7.34 | 12.32 |
| Shades of Gray (whole image) | 7.49 | 9.48 | 15.04 | 14.40 |
| Reference patch (white paper) + gamma | 14.28 | 14.44 | 8.15 | 10.65 |
| No WB + gamma | 14.28 | 14.44 | 8.15 | 10.65 |
| White Patch (whole image) | **6.72** | **7.27** | 17.00 | 20.71 |
| White Patch (whole image) + CLAHE | 8.05 | 8.47 | 15.78 | 21.43 |
| White Patch (whole image) + gamma + CLAHE | 10.99 | 10.08 | 11.87 | 21.32 |
| Shades of Gray (whole image) + gamma + CLAHE | 11.62 | 12.82 | 14.31 | 16.52 |
| White Patch (whole image) + gamma | 11.51 | 10.83 | 12.84 | 20.52 |
| Shades of Gray (whole image) + gamma | 13.25 | 14.40 | 14.77 | 15.04 |
| Shades of Gray (garment) + CLAHE | 12.56 | 13.04 | 16.92 | 16.39 |
| Shades of Gray (garment) | 12.93 | 13.36 | 17.85 | 16.81 |
| White Patch (background) + gamma + CLAHE | 10.90 | 9.83 | 13.41 | 29.17 |
| Gray World (whole image) + CLAHE | 8.10 | 10.07 | 17.58 | 28.38 |
| Gray World (whole image) | 8.44 | 10.34 | 18.55 | 28.55 |
| White Patch (background) + gamma | 11.37 | 10.61 | 15.08 | 28.87 |
| White Patch (background) | 6.96 | 7.82 | 22.16 | 29.77 |
| White Patch (background) + CLAHE | 8.38 | 9.04 | 20.21 | 30.17 |
| Shades of Gray (background) + CLAHE | 7.34 | 9.40 | 19.03 | 32.71 |
| Gray World (garment) + CLAHE | 17.66 | 17.67 | 17.05 | 17.52 |
| Shades of Gray (background) | 7.45 | 9.71 | 20.06 | 32.80 |
| Shades of Gray (garment) + gamma + CLAHE | 17.63 | 17.94 | 16.36 | 18.23 |
| Gray World (background) + CLAHE | 7.36 | 9.40 | 19.14 | 34.26 |
| Gray World (garment) | 17.93 | 17.95 | 18.00 | 17.93 |
| Gray World (background) | 7.48 | 9.71 | 20.16 | 34.64 |
| Shades of Gray (garment) + gamma | 18.98 | 19.27 | 16.95 | 17.58 |
| Gray World (whole image) + gamma + CLAHE | 12.93 | 14.33 | 17.81 | 29.10 |
| Shades of Gray (background) + gamma + CLAHE | 11.70 | 13.06 | 19.82 | 32.07 |
| Gray World (whole image) + gamma | 14.56 | 15.88 | 18.46 | 28.50 |
| Gray World (background) + gamma + CLAHE | 11.72 | 13.05 | 19.93 | 32.95 |
| Gray World (garment) + gamma + CLAHE | 22.10 | 22.22 | 16.45 | 19.15 |
| Shades of Gray (background) + gamma | 13.35 | 14.66 | 20.33 | 31.85 |
| Gray World (background) + gamma | 13.36 | 14.64 | 20.40 | 33.01 |
| Gray World (garment) + gamma | 23.32 | 23.45 | 17.07 | 18.59 |
| White Patch (garment) | 36.21 | 36.21 | 36.23 | 36.24 |
| White Patch (garment) + gamma + CLAHE | 37.00 | 37.00 | 34.64 | 36.48 |
| White Patch (garment) + gamma | 37.23 | 37.24 | 34.75 | 36.03 |
| White Patch (garment) + CLAHE | 36.53 | 36.53 | 36.05 | 36.54 |

#### With paper

40 garments; mean ± std across garments; lower ΔE00 is better; ranked by ΔE00 to the uncorrected reference color; improvement is relative to the baseline.

| Rank | Configuration | ΔE00 to reference | Improvement | Pairwise ΔE00 | Name agreement |
|---:|---|---:|---:|---:|---:|
| 1 | Reference patch (white paper) | 5.22 ± 1.74 | +45.0% | 9.37 ± 4.29 | 85% ± 14% |
| 2 | Reference patch (white paper) + CLAHE | 5.31 ± 2.13 | +44.1% | 9.89 ± 4.92 | 81% ± 23% |
| 3 | White Patch (whole image) | 5.51 ± 1.64 | +41.9% | 9.63 ± 4.27 | 85% ± 14% |
| 4 | White Patch (background) | 5.52 ± 1.64 | +41.8% | 9.50 ± 4.14 | 86% ± 14% |
| 5 | White Patch (whole image) + CLAHE | 6.16 ± 2.39 | +35.1% | 10.81 ± 5.95 | 82% ± 19% |
| 6 | White Patch (background) + CLAHE | 6.17 ± 2.38 | +34.9% | 10.87 ± 5.91 | 82% ± 19% |
| 7 | Shades of Gray (whole image) + CLAHE | 7.64 ± 2.49 | +19.5% | 12.23 ± 4.99 | 76% ± 26% |
| 8 | Shades of Gray (background) + CLAHE | 7.67 ± 2.38 | +19.2% | 12.48 ± 5.08 | 76% ± 24% |
| 9 | Shades of Gray (background) | 8.20 ± 2.77 | +13.6% | 11.87 ± 4.54 | 78% ± 21% |
| 10 | Shades of Gray (whole image) | 8.21 ± 2.89 | +13.5% | 11.52 ± 4.35 | 78% ± 22% |
| 11 | White Patch (whole image) + gamma + CLAHE | 8.89 ± 6.10 | +6.3% | 8.12 ± 6.89 | 69% ± 39% |
| 12 | White Patch (background) + gamma + CLAHE | 8.89 ± 6.09 | +6.3% | 7.95 ± 6.87 | 69% ± 39% |
| 13 | Reference patch (white paper) + gamma + CLAHE | 9.08 ± 6.38 | +4.3% | 7.53 ± 6.29 | 69% ± 39% |
| 14 | No WB + CLAHE | 9.08 ± 2.79 | +4.3% | 14.78 ± 5.78 | 71% ± 27% |
| 15 | White Patch (whole image) + gamma | 9.15 ± 6.71 | +3.6% | 7.58 ± 5.98 | 70% ± 37% |
| 16 | White Patch (background) + gamma | 9.15 ± 6.68 | +3.5% | 7.42 ± 5.89 | 71% ± 37% |
| 17 | **No correction (baseline)** | 9.49 ± 3.08 | — | 14.05 ± 5.19 | 68% ± 31% |
| 18 | Reference patch (white paper) + gamma | 9.63 ± 7.07 | -1.4% | 6.79 ± 5.35 | 72% ± 38% |
| 19 | Shades of Gray (whole image) + gamma + CLAHE | 10.03 ± 5.46 | -5.7% | 7.97 ± 5.16 | 67% ± 35% |
| 20 | Shades of Gray (background) + gamma + CLAHE | 10.26 ± 5.49 | -8.1% | 8.64 ± 5.21 | 67% ± 36% |
| 21 | Shades of Gray (whole image) + gamma | 10.58 ± 6.38 | -11.5% | 7.86 ± 4.98 | 67% ± 35% |
| 22 | Shades of Gray (background) + gamma | 10.84 ± 6.40 | -14.2% | 8.34 ± 5.23 | 68% ± 36% |
| 23 | No WB + gamma + CLAHE | 10.86 ± 5.75 | -14.4% | 11.42 ± 7.91 | 63% ± 36% |
| 24 | No WB + gamma | 11.42 ± 6.51 | -20.4% | 11.42 ± 7.94 | 62% ± 37% |
| 25 | Gray World (whole image) + CLAHE | 13.10 ± 7.43 | -38.1% | 12.69 ± 4.82 | 57% ± 38% |
| 26 | Gray World (whole image) | 13.60 ± 7.76 | -43.3% | 12.14 ± 4.27 | 59% ± 37% |
| 27 | Gray World (background) + CLAHE | 13.99 ± 8.98 | -47.4% | 13.26 ± 5.55 | 57% ± 40% |
| 28 | Gray World (background) | 14.43 ± 9.24 | -52.0% | 12.24 ± 5.17 | 58% ± 40% |
| 29 | Shades of Gray (garment) + CLAHE | 14.73 ± 8.49 | -55.2% | 12.09 ± 4.75 | 50% ± 40% |
| 30 | Shades of Gray (garment) | 15.24 ± 8.76 | -60.6% | 11.32 ± 4.01 | 50% ± 40% |
| 31 | Gray World (whole image) + gamma + CLAHE | 15.82 ± 7.55 | -66.7% | 8.32 ± 5.51 | 49% ± 41% |
| 32 | Gray World (background) + gamma + CLAHE | 16.46 ± 8.76 | -73.5% | 9.23 ± 5.51 | 48% ± 43% |
| 33 | Gray World (whole image) + gamma | 16.61 ± 7.57 | -75.0% | 8.26 ± 5.04 | 48% ± 41% |
| 34 | Gray World (background) + gamma | 17.26 ± 8.61 | -81.8% | 8.81 ± 5.51 | 49% ± 44% |
| 35 | Shades of Gray (garment) + gamma + CLAHE | 17.30 ± 9.37 | -82.3% | 7.14 ± 3.60 | 41% ± 43% |
| 36 | Gray World (garment) + CLAHE | 17.47 ± 10.51 | -84.1% | 12.84 ± 7.69 | 31% ± 39% |
| 37 | Gray World (garment) | 17.95 ± 10.73 | -89.2% | 11.21 ± 4.64 | 30% ± 38% |
| 38 | Shades of Gray (garment) + gamma | 18.09 ± 9.68 | -90.6% | 7.29 ± 3.88 | 40% ± 42% |
| 39 | Gray World (garment) + gamma + CLAHE | 19.78 ± 11.24 | -108.5% | 6.86 ± 5.73 | 26% ± 40% |
| 40 | Gray World (garment) + gamma | 20.54 ± 11.50 | -116.4% | 6.68 ± 5.19 | 26% ± 39% |
| 41 | White Patch (garment) + gamma + CLAHE | 36.11 ± 27.56 | -280.5% | 6.29 ± 5.93 | 25% ± 42% |
| 42 | White Patch (garment) + gamma | 36.15 ± 27.60 | -280.9% | 5.47 ± 3.19 | 25% ± 42% |
| 43 | White Patch (garment) | 36.22 ± 29.36 | -281.7% | 3.72 ± 2.99 | 29% ± 45% |
| 44 | White Patch (garment) + CLAHE | 36.41 ± 29.22 | -283.7% | 4.22 ± 4.10 | 29% ± 45% |

Per background type (with paper): mean ΔE00 to reference

| Configuration | gray | beige | wood | fabric |
|---|---:|---:|---:|---:|
| Reference patch (white paper) | **5.23** | **5.22** | 5.21 | **5.24** |
| Reference patch (white paper) + CLAHE | 5.68 | 5.67 | 4.26 | 5.62 |
| White Patch (whole image) | 5.51 | 5.52 | 5.49 | 5.53 |
| White Patch (background) | 5.50 | 5.51 | 5.53 | 5.54 |
| White Patch (whole image) + CLAHE | 6.60 | 6.60 | 4.88 | 6.55 |
| White Patch (background) + CLAHE | 6.61 | 6.61 | 4.89 | 6.58 |
| Shades of Gray (whole image) + CLAHE | 7.30 | 8.63 | 7.31 | 7.31 |
| Shades of Gray (background) + CLAHE | 7.27 | 8.63 | 7.27 | 7.51 |
| Shades of Gray (background) | 7.36 | 8.96 | 8.72 | 7.76 |
| Shades of Gray (whole image) | 7.44 | 8.88 | 8.77 | 7.73 |
| White Patch (whole image) + gamma + CLAHE | 11.70 | 11.88 | 4.02 | 7.96 |
| White Patch (background) + gamma + CLAHE | 11.66 | 11.89 | 4.02 | 7.99 |
| Reference patch (white paper) + gamma + CLAHE | 12.22 | 12.45 | **3.86** | 7.80 |
| No WB + CLAHE | 9.47 | 9.47 | 8.06 | 9.34 |
| White Patch (whole image) + gamma | 12.96 | 13.15 | 4.28 | 6.21 |
| White Patch (background) + gamma | 12.96 | 13.14 | 4.29 | 6.23 |
| No correction (baseline) | 9.48 | 9.49 | 9.48 | 9.51 |
| Reference patch (white paper) + gamma | 13.81 | 14.04 | 4.37 | 6.28 |
| Shades of Gray (whole image) + gamma + CLAHE | 12.02 | 12.97 | 6.41 | 8.71 |
| Shades of Gray (background) + gamma + CLAHE | 12.09 | 13.15 | 6.60 | 9.19 |
| Shades of Gray (whole image) + gamma | 13.69 | 14.54 | 6.76 | 7.34 |
| Shades of Gray (background) + gamma | 13.75 | 14.77 | 7.00 | 7.83 |
| No WB + gamma + CLAHE | 13.24 | 13.41 | 6.70 | 10.08 |
| No WB + gamma | 14.70 | 14.85 | 7.35 | 8.80 |
| Gray World (whole image) + CLAHE | 8.07 | 9.72 | 15.13 | 19.50 |
| Gray World (whole image) | 8.36 | 10.04 | 16.13 | 19.86 |
| Gray World (background) + CLAHE | 7.29 | 9.00 | 16.28 | 23.37 |
| Gray World (background) | 7.39 | 9.39 | 17.18 | 23.75 |
| Shades of Gray (garment) + CLAHE | 12.56 | 13.04 | 16.92 | 16.39 |
| Shades of Gray (garment) | 12.93 | 13.36 | 17.85 | 16.81 |
| Gray World (whole image) + gamma + CLAHE | 13.36 | 14.54 | 14.59 | 20.80 |
| Gray World (background) + gamma + CLAHE | 12.11 | 13.33 | 16.28 | 24.12 |
| Gray World (whole image) + gamma | 14.99 | 16.15 | 15.10 | 20.20 |
| Gray World (background) + gamma | 13.77 | 14.91 | 16.52 | 23.82 |
| Shades of Gray (garment) + gamma + CLAHE | 17.95 | 18.28 | 16.11 | 16.86 |
| Gray World (garment) + CLAHE | 17.66 | 17.67 | 17.05 | 17.52 |
| Gray World (garment) | 17.93 | 17.95 | 18.00 | 17.93 |
| Shades of Gray (garment) + gamma | 19.34 | 19.64 | 16.79 | 16.60 |
| Gray World (garment) + gamma + CLAHE | 22.34 | 22.43 | 16.45 | 17.91 |
| Gray World (garment) + gamma | 23.59 | 23.69 | 17.20 | 17.67 |
| White Patch (garment) + gamma + CLAHE | 37.04 | 37.02 | 34.72 | 35.64 |
| White Patch (garment) + gamma | 37.24 | 37.25 | 34.80 | 35.31 |
| White Patch (garment) | 36.21 | 36.21 | 36.23 | 36.24 |
| White Patch (garment) + CLAHE | 36.53 | 36.53 | 36.05 | 36.54 |
