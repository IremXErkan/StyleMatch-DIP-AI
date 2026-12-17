## Color ablation: which correction keeps the garment color stable?

**Finding.** Computing the white balance on the garment alone removes the garment's own color: the algorithms assume the measured pixels average to gray, so a red or green shirt is pushed toward gray. This also makes the colors look *consistent* across lights (low pairwise ΔE00) while moving them away from the true color (high ΔE00 to the reference, lower name agreement). Where the statistics come from matters more than which white-balance algorithm is used, and without a neutral object in the frame no statistic is reliable: background statistics help on a gray wall but hurt on wood or colored fabric. A sheet of white paper in the frame gives a known neutral reference (reference patch).

### Headline (per-condition masks): mean ΔE00 to the reference color

Lower is better. Without paper, the reference patch finds no sheet and falls back to no white balance.

| Scene | Correction | all | unknown |
|---|---|---:|---:|
| without paper | Baseline (no correction) | 4.78 | 4.78 |
| without paper | Best without reference patch | 3.07<br><sub>Shades of Gray (garment) + gamma + CLAHE</sub> | 3.07<br><sub>Shades of Gray (garment) + gamma + CLAHE</sub> |
| without paper | Best reference patch | 3.92<br><sub>Reference patch (white paper) + gamma</sub> | 3.92<br><sub>Reference patch (white paper) + gamma</sub> |
| with paper | Baseline (no correction) | 7.34 | 7.34 |
| with paper | Best without reference patch | 4.43<br><sub>White Patch (whole image)</sub> | 4.43<br><sub>White Patch (whole image)</sub> |
| with paper | Best reference patch | 4.76<br><sub>Reference patch (white paper)</sub> | 4.76<br><sub>Reference patch (white paper)</sub> |

**Limitation of the synthetic setup.** The `dim` and `bright` conditions change exposure with a power law (gamma) on the sRGB values, which also changes contrast and saturation; a per-channel gain cannot undo it. A real camera under less or more light behaves mostly like a multiplicative gain in linear RGB, with highlights clipping to white. `dim_gain` (x0.4) and `bright_gain` (x1.8) model that and are reported separately below; real photos are the final test.

### By type of lighting change (per-condition masks, without paper): mean ΔE00

| Correction | Color casts | Exposure, gamma model | Exposure, gain model | Shadow |
|---|---:|---:|---:|---:|
| No correction (baseline) | 5.86 | 6.40 | 2.61 | 2.67 |
| Best other method<br><sub>Shades of Gray (garment) + gamma + CLAHE</sub> | 2.45 | 3.70 | 3.91 | 2.01 |
| Best reference patch<br><sub>Reference patch (white paper) + gamma</sub> | 4.72 | 3.97 | 2.68 | 3.92 |

### By type of lighting change (per-condition masks, with paper): mean ΔE00

| Correction | Color casts | Exposure, gamma model | Exposure, gain model | Shadow |
|---|---:|---:|---:|---:|
| No correction (baseline) | 9.17 | 6.24 | 6.92 | 4.87 |
| Best other method<br><sub>White Patch (whole image)</sub> | 3.17 | 7.13 | 4.05 | 3.59 |
| Best reference patch<br><sub>Reference patch (white paper)</sub> | 3.56 | 6.98 | 4.58 | 4.29 |

**Overexposed sheet.** A detected sheet is not used when more than 20% of its interior pixels are clipped in all three channels (>= 250): it no longer records the color of the light, so the reference patch falls back to no white balance, as when no sheet is found. Share of scenes with paper per condition:

| Condition | usable | overexposed | not found |
|---|---:|---:|---:|
| original | 100% | 0% | 0% |
| warm | 89% | 0% | 11% |
| fluorescent | 100% | 0% | 0% |
| cool | 100% | 0% | 0% |
| dim | 94% | 0% | 6% |
| bright | 94% | 0% | 6% |
| dim_gain | 100% | 0% | 0% |
| bright_gain | 17% | 83% | 0% |
| shadow | 94% | 0% | 6% |

### Mask per condition (headline result: segmentation and color together)

#### Without paper

2 garments; mean ± std across garments; lower ΔE00 is better; ranked by ΔE00 to the uncorrected reference color; improvement is relative to the baseline.

| Rank | Configuration | ΔE00 to reference | Improvement | Pairwise ΔE00 | Name agreement |
|---:|---|---:|---:|---:|---:|
| 1 | Shades of Gray (garment) + gamma + CLAHE | 3.07 ± 0.05 | +35.7% | 6.93 ± 3.81 | 100% ± 0% |
| 2 | Shades of Gray (whole image) + gamma + CLAHE | 3.15 ± 0.24 | +34.1% | 6.99 ± 3.85 | 88% ± 18% |
| 3 | Gray World (whole image) + gamma + CLAHE | 3.30 ± 0.04 | +31.0% | 6.72 ± 3.62 | 88% ± 18% |
| 4 | Shades of Gray (background) + gamma + CLAHE | 3.44 ± 0.10 | +28.2% | 11.30 ± 9.81 | 88% ± 18% |
| 5 | Shades of Gray (garment) + gamma | 3.56 ± 0.70 | +25.7% | 5.16 ± 2.10 | 94% ± 9% |
| 6 | White Patch (garment) + CLAHE | 3.74 ± 1.50 | +21.8% | 8.74 ± 0.01 | 75% ± 18% |
| 7 | White Patch (whole image) + gamma | 3.75 ± 1.20 | +21.7% | 4.94 ± 1.59 | 100% ± 0% |
| 8 | White Patch (whole image) + CLAHE | 3.84 ± 1.58 | +19.7% | 9.32 ± 0.74 | 81% ± 9% |
| 9 | White Patch (background) + CLAHE | 3.87 ± 1.33 | +19.1% | 13.00 ± 6.35 | 75% ± 18% |
| 10 | White Patch (whole image) + gamma + CLAHE | 3.89 ± 0.50 | +18.8% | 5.11 ± 1.01 | 100% ± 0% |
| 11 | Shades of Gray (whole image) + gamma | 3.92 ± 0.46 | +18.1% | 5.49 ± 1.53 | 100% ± 0% |
| 12 | Reference patch (white paper) + gamma | 3.92 ± 1.97 | +18.1% | 6.41 ± 2.64 | 88% ± 18% |
| 13 | Reference patch (white paper) + CLAHE | 4.00 ± 2.02 | +16.3% | 18.40 ± 9.40 | 62% ± 18% |
| 14 | Gray World (background) + gamma + CLAHE | 4.05 ± 0.66 | +15.3% | 14.23 ± 14.31 | 88% ± 18% |
| 15 | Shades of Gray (background) + gamma | 4.12 ± 0.03 | +13.9% | 5.10 ± 1.98 | 100% ± 0% |
| 16 | Shades of Gray (whole image) + CLAHE | 4.13 ± 0.99 | +13.7% | 13.95 ± 4.40 | 69% ± 9% |
| 17 | Shades of Gray (whole image) | 4.13 ± 0.70 | +13.6% | 10.34 ± 0.10 | 62% ± 35% |
| 18 | White Patch (background) + gamma + CLAHE | 4.14 ± 0.43 | +13.4% | 4.96 ± 1.25 | 100% ± 0% |
| 19 | Gray World (whole image) + gamma | 4.16 ± 0.51 | +12.9% | 4.95 ± 1.85 | 94% ± 9% |
| 20 | White Patch (background) + gamma | 4.18 ± 0.53 | +12.7% | 3.47 ± 1.55 | 100% ± 0% |
| 21 | White Patch (background) | 4.22 ± 0.20 | +11.8% | 16.25 ± 8.11 | 81% ± 9% |
| 22 | Shades of Gray (background) + CLAHE | 4.24 ± 0.59 | +11.3% | 17.40 ± 10.60 | 69% ± 9% |
| 23 | Shades of Gray (garment) + CLAHE | 4.25 ± 1.61 | +11.1% | 17.64 ± 11.31 | 81% ± 9% |
| 24 | White Patch (garment) + gamma + CLAHE | 4.26 ± 0.04 | +10.8% | 6.59 ± 1.12 | 94% ± 9% |
| 25 | White Patch (garment) + gamma | 4.27 ± 2.10 | +10.8% | 5.99 ± 4.96 | 81% ± 27% |
| 26 | No WB + gamma | 4.33 ± 1.18 | +9.5% | 7.55 ± 0.05 | 81% ± 9% |
| 27 | No WB + gamma + CLAHE | 4.34 ± 1.34 | +9.3% | 8.87 ± 2.99 | 81% ± 9% |
| 28 | White Patch (whole image) | 4.38 ± 0.91 | +8.5% | 10.83 ± 1.39 | 88% ± 0% |
| 29 | Shades of Gray (garment) | 4.40 ± 1.11 | +8.1% | 11.10 ± 0.56 | 62% ± 35% |
| 30 | Reference patch (white paper) | 4.49 ± 1.44 | +6.1% | 11.93 ± 0.87 | 56% ± 44% |
| 31 | Gray World (whole image) + CLAHE | 4.51 ± 1.24 | +5.7% | 17.10 ± 11.61 | 56% ± 9% |
| 32 | Gray World (garment) + gamma + CLAHE | 4.52 ± 1.39 | +5.5% | 15.35 ± 15.19 | 69% ± 44% |
| 33 | Shades of Gray (background) | 4.59 ± 0.46 | +4.1% | 10.34 ± 0.55 | 69% ± 9% |
| 34 | Gray World (whole image) | 4.61 ± 1.04 | +3.6% | 10.02 ± 0.23 | 50% ± 53% |
| 35 | No WB + CLAHE | 4.69 ± 1.15 | +2.0% | 19.06 ± 10.54 | 56% ± 9% |
| 36 | Gray World (background) + gamma | 4.76 ± 0.47 | +0.5% | 5.18 ± 1.86 | 81% ± 27% |
| 37 | **No correction (baseline)** | 4.78 ± 0.79 | — | 12.25 ± 0.40 | 50% ± 35% |
| 38 | Reference patch (white paper) + gamma + CLAHE | 4.84 ± 0.67 | -1.1% | 8.90 ± 2.14 | 88% ± 0% |
| 39 | Gray World (garment) | 4.90 ± 1.39 | -2.4% | 10.84 ± 0.95 | 62% ± 0% |
| 40 | Gray World (garment) + CLAHE | 5.12 ± 0.36 | -7.1% | 17.43 ± 11.47 | 56% ± 27% |
| 41 | White Patch (garment) | 5.12 ± 1.45 | -7.1% | 13.61 ± 4.15 | 75% ± 18% |
| 42 | Gray World (background) + CLAHE | 5.15 ± 0.87 | -7.6% | 13.81 ± 6.41 | 44% ± 27% |
| 43 | Gray World (garment) + gamma | 5.24 ± 1.20 | -9.6% | 4.70 ± 1.83 | 94% ± 9% |
| 44 | Gray World (background) | 5.97 ± 0.89 | -24.8% | 10.80 ± 1.33 | 44% ± 44% |

#### With paper

18 garments; mean ± std across garments; lower ΔE00 is better; ranked by ΔE00 to the uncorrected reference color; improvement is relative to the baseline.

| Rank | Configuration | ΔE00 to reference | Improvement | Pairwise ΔE00 | Name agreement |
|---:|---|---:|---:|---:|---:|
| 1 | White Patch (whole image) | 4.43 ± 2.00 | +39.6% | 7.42 ± 3.34 | 58% ± 34% |
| 2 | White Patch (whole image) + CLAHE | 4.49 ± 1.89 | +38.8% | 8.15 ± 6.51 | 50% ± 40% |
| 3 | Reference patch (white paper) | 4.76 ± 3.10 | +35.2% | 7.73 ± 3.59 | 58% ± 37% |
| 4 | White Patch (background) | 4.88 ± 3.29 | +33.5% | 7.59 ± 3.18 | 56% ± 35% |
| 5 | Reference patch (white paper) + CLAHE | 4.93 ± 2.93 | +32.8% | 8.78 ± 6.63 | 49% ± 40% |
| 6 | White Patch (background) + CLAHE | 4.99 ± 3.13 | +32.0% | 7.18 ± 3.29 | 53% ± 40% |
| 7 | White Patch (whole image) + gamma + CLAHE | 5.25 ± 2.75 | +28.4% | 4.74 ± 4.25 | 40% ± 42% |
| 8 | Reference patch (white paper) + gamma + CLAHE | 5.45 ± 3.31 | +25.7% | 5.17 ± 4.77 | 39% ± 43% |
| 9 | Gray World (whole image) + CLAHE | 5.61 ± 3.08 | +23.5% | 9.20 ± 3.75 | 40% ± 33% |
| 10 | White Patch (background) + gamma + CLAHE | 5.64 ± 3.62 | +23.1% | 4.21 ± 2.70 | 42% ± 44% |
| 11 | Shades of Gray (whole image) + CLAHE | 5.65 ± 3.11 | +23.0% | 9.37 ± 4.42 | 40% ± 42% |
| 12 | Shades of Gray (background) + CLAHE | 5.71 ± 4.94 | +22.2% | 9.45 ± 3.78 | 45% ± 42% |
| 13 | Gray World (whole image) + gamma + CLAHE | 6.19 ± 3.54 | +15.6% | 4.42 ± 2.30 | 43% ± 40% |
| 14 | No WB + CLAHE | 6.30 ± 2.89 | +14.2% | 12.68 ± 5.63 | 42% ± 27% |
| 15 | Shades of Gray (whole image) | 6.42 ± 3.48 | +12.5% | 9.89 ± 3.94 | 46% ± 40% |
| 16 | White Patch (whole image) + gamma | 6.45 ± 4.14 | +12.2% | 3.47 ± 1.88 | 47% ± 45% |
| 17 | Shades of Gray (background) + gamma + CLAHE | 6.55 ± 4.49 | +10.7% | 4.14 ± 1.88 | 36% ± 45% |
| 18 | Shades of Gray (whole image) + gamma + CLAHE | 6.57 ± 3.12 | +10.5% | 4.06 ± 1.98 | 31% ± 45% |
| 19 | Reference patch (white paper) + gamma | 6.59 ± 4.34 | +10.1% | 4.05 ± 2.48 | 47% ± 43% |
| 20 | Shades of Gray (background) | 6.60 ± 5.28 | +10.1% | 10.15 ± 3.98 | 49% ± 38% |
| 21 | Gray World (whole image) | 6.61 ± 3.46 | +9.9% | 9.98 ± 3.75 | 40% ± 32% |
| 22 | No WB + gamma + CLAHE | 6.77 ± 2.85 | +7.8% | 7.95 ± 3.15 | 38% ± 35% |
| 23 | White Patch (garment) + gamma + CLAHE | 6.85 ± 2.99 | +6.6% | 5.14 ± 5.14 | 33% ± 42% |
| 24 | White Patch (background) + gamma | 6.91 ± 4.66 | +5.9% | 3.59 ± 1.95 | 47% ± 46% |
| 25 | Gray World (background) + CLAHE | 6.93 ± 3.69 | +5.6% | 9.10 ± 3.45 | 32% ± 31% |
| 26 | Shades of Gray (garment) + CLAHE | 6.97 ± 3.43 | +5.0% | 8.66 ± 3.71 | 39% ± 44% |
| 27 | **No correction (baseline)** | 7.34 ± 3.71 | — | 13.02 ± 5.64 | 42% ± 23% |
| 28 | Gray World (whole image) + gamma | 7.45 ± 4.85 | -1.6% | 4.40 ± 2.09 | 44% ± 37% |
| 29 | Gray World (background) + gamma + CLAHE | 7.46 ± 3.40 | -1.6% | 4.96 ± 2.75 | 31% ± 43% |
| 30 | Shades of Gray (garment) | 7.52 ± 4.00 | -2.4% | 9.77 ± 3.90 | 40% ± 43% |
| 31 | Shades of Gray (whole image) + gamma | 7.62 ± 4.44 | -3.9% | 4.45 ± 1.75 | 34% ± 44% |
| 32 | Shades of Gray (garment) + gamma + CLAHE | 7.72 ± 3.16 | -5.2% | 3.94 ± 1.95 | 30% ± 45% |
| 33 | Shades of Gray (background) + gamma | 7.73 ± 5.44 | -5.4% | 4.84 ± 2.19 | 37% ± 45% |
| 34 | Gray World (background) | 7.74 ± 4.11 | -5.4% | 10.23 ± 3.80 | 33% ± 33% |
| 35 | Gray World (garment) + CLAHE | 7.83 ± 3.66 | -6.7% | 9.25 ± 5.05 | 35% ± 43% |
| 36 | No WB + gamma | 8.07 ± 4.28 | -10.0% | 8.35 ± 3.70 | 39% ± 35% |
| 37 | Gray World (garment) + gamma + CLAHE | 8.14 ± 3.30 | -10.9% | 5.59 ± 6.80 | 23% ± 39% |
| 38 | Shades of Gray (garment) + gamma | 8.40 ± 4.75 | -14.5% | 4.30 ± 1.90 | 33% ± 45% |
| 39 | Gray World (garment) | 8.51 ± 4.03 | -16.0% | 9.66 ± 4.19 | 35% ± 42% |
| 40 | Gray World (background) + gamma | 8.54 ± 4.74 | -16.3% | 5.59 ± 4.33 | 31% ± 41% |
| 41 | White Patch (garment) + gamma | 8.71 ± 5.66 | -18.7% | 4.33 ± 4.03 | 33% ± 41% |
| 42 | Gray World (garment) + gamma | 8.86 ± 4.56 | -20.7% | 4.04 ± 1.97 | 26% ± 42% |
| 43 | White Patch (garment) + CLAHE | 8.98 ± 8.02 | -22.4% | 7.77 ± 7.11 | 31% ± 36% |
| 44 | White Patch (garment) | 11.74 ± 11.54 | -60.0% | 6.93 ± 3.68 | 27% ± 35% |

### Reference mask (isolates color correction from segmentation errors)

#### Without paper

2 garments; mean ± std across garments; lower ΔE00 is better; ranked by ΔE00 to the uncorrected reference color; improvement is relative to the baseline.

| Rank | Configuration | ΔE00 to reference | Improvement | Pairwise ΔE00 | Name agreement |
|---:|---|---:|---:|---:|---:|
| 1 | Shades of Gray (garment) + gamma + CLAHE | 2.59 ± 0.87 | +50.2% | 17.80 ± 20.89 | 75% ± 35% |
| 2 | Shades of Gray (whole image) + gamma + CLAHE | 3.08 ± 0.57 | +40.7% | 16.69 ± 20.10 | 62% ± 53% |
| 3 | Gray World (garment) + gamma + CLAHE | 3.23 ± 0.75 | +37.8% | 18.13 ± 22.19 | 75% ± 35% |
| 4 | Gray World (whole image) + gamma + CLAHE | 3.31 ± 0.40 | +36.3% | 17.02 ± 20.82 | 62% ± 53% |
| 5 | White Patch (garment) + gamma + CLAHE | 3.66 ± 0.64 | +29.6% | 2.49 ± 1.06 | 100% ± 0% |
| 6 | White Patch (whole image) + gamma + CLAHE | 3.69 ± 0.52 | +29.1% | 2.63 ± 0.74 | 100% ± 0% |
| 7 | Shades of Gray (background) + gamma + CLAHE | 3.77 ± 0.38 | +27.5% | 16.22 ± 19.71 | 62% ± 53% |
| 8 | Gray World (garment) + CLAHE | 3.83 ± 0.59 | +26.3% | 23.28 ± 17.98 | 50% ± 18% |
| 9 | Gray World (garment) | 3.85 ± 0.13 | +26.0% | 22.09 ± 15.15 | 50% ± 35% |
| 10 | Shades of Gray (whole image) + CLAHE | 4.03 ± 0.59 | +22.6% | 20.87 ± 16.12 | 50% ± 35% |
| 11 | Gray World (background) + gamma + CLAHE | 4.07 ± 0.85 | +21.7% | 15.12 ± 17.79 | 56% ± 44% |
| 12 | Shades of Gray (garment) + CLAHE | 4.13 ± 1.12 | +20.6% | 21.60 ± 16.91 | 56% ± 27% |
| 13 | White Patch (garment) + CLAHE | 4.14 ± 1.09 | +20.4% | 19.36 ± 16.33 | 69% ± 27% |
| 14 | White Patch (background) + gamma + CLAHE | 4.20 ± 0.01 | +19.3% | 2.53 ± 0.50 | 100% ± 0% |
| 15 | Shades of Gray (garment) | 4.20 ± 1.14 | +19.3% | 21.43 ± 15.42 | 50% ± 35% |
| 16 | No WB + gamma + CLAHE | 4.23 ± 1.68 | +18.7% | 20.97 ± 21.43 | 69% ± 27% |
| 17 | Reference patch (white paper) + gamma + CLAHE | 4.23 ± 1.68 | +18.7% | 20.97 ± 21.43 | 69% ± 27% |
| 18 | Shades of Gray (garment) + gamma | 4.23 ± 1.71 | +18.6% | 13.36 ± 12.34 | 88% ± 18% |
| 19 | White Patch (whole image) | 4.27 ± 0.98 | +17.9% | 21.54 ± 14.20 | 69% ± 9% |
| 20 | White Patch (whole image) + CLAHE | 4.32 ± 1.18 | +16.9% | 22.49 ± 20.96 | 62% ± 35% |
| 21 | Gray World (whole image) + CLAHE | 4.36 ± 0.89 | +16.1% | 19.66 ± 14.48 | 38% ± 18% |
| 22 | Shades of Gray (whole image) | 4.38 ± 0.76 | +15.8% | 22.14 ± 14.08 | 56% ± 27% |
| 23 | Shades of Gray (background) + CLAHE | 4.39 ± 0.11 | +15.7% | 20.43 ± 13.91 | 44% ± 27% |
| 24 | White Patch (garment) | 4.43 ± 1.23 | +14.9% | 21.02 ± 14.60 | 62% ± 18% |
| 25 | White Patch (background) | 4.49 ± 0.37 | +13.6% | 25.50 ± 20.25 | 75% ± 18% |
| 26 | Shades of Gray (whole image) + gamma | 4.54 ± 1.41 | +12.7% | 9.65 ± 5.27 | 94% ± 9% |
| 27 | White Patch (background) + CLAHE | 4.56 ± 0.50 | +12.4% | 17.43 ± 14.20 | 56% ± 44% |
| 28 | Gray World (garment) + gamma | 4.58 ± 1.55 | +12.0% | 13.40 ± 12.65 | 88% ± 18% |
| 29 | No WB + CLAHE | 4.62 ± 0.66 | +11.2% | 24.60 ± 16.97 | 31% ± 9% |
| 30 | Reference patch (white paper) + CLAHE | 4.62 ± 0.66 | +11.2% | 24.60 ± 16.97 | 31% ± 9% |
| 31 | Gray World (whole image) + gamma | 4.63 ± 1.52 | +10.9% | 8.81 ± 6.21 | 88% ± 0% |
| 32 | Gray World (whole image) | 4.67 ± 1.10 | +10.2% | 21.82 ± 14.73 | 44% ± 44% |
| 33 | Shades of Gray (background) | 4.80 ± 0.05 | +7.7% | 21.22 ± 15.16 | 44% ± 44% |
| 34 | No WB + gamma | 5.00 ± 1.93 | +3.9% | 16.60 ± 10.98 | 75% ± 0% |
| 35 | Reference patch (white paper) + gamma | 5.00 ± 1.93 | +3.9% | 16.60 ± 10.98 | 75% ± 0% |
| 36 | Shades of Gray (background) + gamma | 5.12 ± 0.69 | +1.6% | 8.72 ± 5.79 | 88% ± 0% |
| 37 | Gray World (background) + CLAHE | 5.17 ± 0.41 | +0.6% | 21.12 ± 16.45 | 19% ± 9% |
| 38 | **No correction (baseline)** | 5.20 ± 0.90 | — | 26.36 ± 19.00 | 44% ± 27% |
| 39 | Reference patch (white paper) | 5.20 ± 0.90 | +0.0% | 26.36 ± 19.00 | 44% ± 27% |
| 40 | White Patch (whole image) + gamma | 5.25 ± 1.01 | -0.9% | 5.12 ± 3.98 | 94% ± 9% |
| 41 | Gray World (background) + gamma | 5.45 ± 0.26 | -4.9% | 8.77 ± 5.88 | 88% ± 0% |
| 42 | White Patch (garment) + gamma | 5.46 ± 0.85 | -4.9% | 4.52 ± 3.63 | 94% ± 9% |
| 43 | Gray World (background) | 5.66 ± 0.07 | -8.9% | 22.09 ± 13.90 | 44% ± 44% |
| 44 | White Patch (background) + gamma | 5.70 ± 0.32 | -9.7% | 4.42 ± 3.34 | 100% ± 0% |

#### With paper

18 garments; mean ± std across garments; lower ΔE00 is better; ranked by ΔE00 to the uncorrected reference color; improvement is relative to the baseline.

| Rank | Configuration | ΔE00 to reference | Improvement | Pairwise ΔE00 | Name agreement |
|---:|---|---:|---:|---:|---:|
| 1 | White Patch (whole image) + CLAHE | 4.35 ± 1.79 | +41.7% | 6.97 ± 3.07 | 47% ± 39% |
| 2 | White Patch (whole image) | 4.40 ± 1.91 | +41.0% | 7.24 ± 2.82 | 59% ± 33% |
| 3 | Reference patch (white paper) | 4.66 ± 3.04 | +37.5% | 7.56 ± 3.12 | 56% ± 37% |
| 4 | White Patch (background) | 4.79 ± 3.23 | +35.7% | 7.31 ± 2.68 | 57% ± 35% |
| 5 | Reference patch (white paper) + CLAHE | 4.86 ± 2.91 | +34.8% | 7.90 ± 4.85 | 46% ± 41% |
| 6 | White Patch (background) + CLAHE | 4.89 ± 3.11 | +34.4% | 7.90 ± 4.64 | 49% ± 40% |
| 7 | White Patch (whole image) + gamma + CLAHE | 5.08 ± 2.69 | +31.9% | 3.57 ± 2.40 | 39% ± 44% |
| 8 | Reference patch (white paper) + gamma + CLAHE | 5.38 ± 3.32 | +27.7% | 5.24 ± 6.61 | 37% ± 43% |
| 9 | White Patch (background) + gamma + CLAHE | 5.53 ± 3.59 | +25.8% | 4.57 ± 4.31 | 39% ± 44% |
| 10 | Shades of Gray (whole image) + CLAHE | 5.58 ± 3.05 | +25.1% | 8.66 ± 3.36 | 39% ± 44% |
| 11 | Gray World (whole image) + CLAHE | 5.59 ± 3.06 | +25.0% | 9.38 ± 4.34 | 38% ± 33% |
| 12 | Shades of Gray (background) + CLAHE | 5.64 ± 4.92 | +24.3% | 8.99 ± 3.46 | 43% ± 44% |
| 13 | No WB + CLAHE | 6.19 ± 2.84 | +17.0% | 12.19 ± 5.21 | 44% ± 29% |
| 14 | Gray World (whole image) + gamma + CLAHE | 6.21 ± 3.50 | +16.7% | 4.43 ± 2.66 | 43% ± 41% |
| 15 | White Patch (whole image) + gamma | 6.43 ± 4.12 | +13.7% | 3.70 ± 2.80 | 46% ± 46% |
| 16 | Reference patch (white paper) + gamma | 6.46 ± 4.32 | +13.3% | 4.34 ± 3.16 | 46% ± 45% |
| 17 | Shades of Gray (whole image) + gamma + CLAHE | 6.49 ± 3.21 | +12.9% | 4.74 ± 3.79 | 29% ± 44% |
| 18 | Shades of Gray (background) + gamma + CLAHE | 6.50 ± 4.53 | +12.8% | 4.17 ± 1.97 | 35% ± 44% |
| 19 | Shades of Gray (whole image) | 6.57 ± 3.56 | +11.8% | 9.79 ± 3.71 | 46% ± 41% |
| 20 | No WB + gamma + CLAHE | 6.69 ± 2.79 | +10.3% | 8.74 ± 5.23 | 36% ± 36% |
| 21 | Gray World (whole image) | 6.69 ± 3.53 | +10.2% | 10.02 ± 3.63 | 38% ± 32% |
| 22 | Shades of Gray (background) | 6.71 ± 5.37 | +9.9% | 10.03 ± 3.88 | 49% ± 38% |
| 23 | White Patch (garment) + gamma + CLAHE | 6.76 ± 2.98 | +9.3% | 4.66 ± 4.97 | 31% ± 43% |
| 24 | Shades of Gray (garment) + CLAHE | 6.79 ± 3.46 | +8.8% | 8.38 ± 3.53 | 36% ± 45% |
| 25 | White Patch (background) + gamma | 6.81 ± 4.62 | +8.6% | 3.89 ± 2.81 | 45% ± 47% |
| 26 | Gray World (background) + CLAHE | 6.83 ± 3.73 | +8.3% | 9.79 ± 4.27 | 31% ± 32% |
| 27 | Gray World (whole image) + gamma | 7.45 ± 4.84 | +0.0% | 4.26 ± 1.96 | 44% ± 40% |
| 28 | **No correction (baseline)** | 7.45 ± 3.81 | — | 13.00 ± 5.55 | 44% ± 24% |
| 29 | Gray World (background) + gamma + CLAHE | 7.47 ± 3.38 | -0.2% | 4.84 ± 3.27 | 29% ± 44% |
| 30 | Shades of Gray (garment) + gamma + CLAHE | 7.53 ± 3.21 | -1.0% | 3.56 ± 1.68 | 29% ± 46% |
| 31 | Shades of Gray (garment) | 7.67 ± 4.03 | -2.9% | 9.56 ± 3.77 | 38% ± 44% |
| 32 | Shades of Gray (whole image) + gamma | 7.68 ± 4.49 | -3.1% | 3.98 ± 1.55 | 31% ± 45% |
| 33 | Gray World (garment) + CLAHE | 7.77 ± 3.69 | -4.3% | 8.45 ± 3.47 | 34% ± 44% |
| 34 | Shades of Gray (background) + gamma | 7.79 ± 5.44 | -4.6% | 4.25 ± 1.69 | 37% ± 45% |
| 35 | Gray World (background) | 7.86 ± 4.13 | -5.5% | 10.77 ± 4.48 | 32% ± 33% |
| 36 | No WB + gamma | 7.98 ± 4.27 | -7.0% | 8.16 ± 3.73 | 38% ± 35% |
| 37 | Gray World (garment) + gamma + CLAHE | 8.14 ± 3.22 | -9.2% | 5.34 ± 8.14 | 24% ± 39% |
| 38 | Shades of Gray (garment) + gamma | 8.45 ± 4.90 | -13.5% | 3.83 ± 1.36 | 31% ± 45% |
| 39 | White Patch (garment) + gamma | 8.56 ± 5.31 | -14.9% | 3.72 ± 3.31 | 33% ± 41% |
| 40 | Gray World (background) + gamma | 8.60 ± 4.84 | -15.5% | 4.88 ± 2.97 | 28% ± 43% |
| 41 | Gray World (garment) | 8.62 ± 4.00 | -15.7% | 9.41 ± 3.80 | 32% ± 43% |
| 42 | Gray World (garment) + gamma | 8.86 ± 4.54 | -18.9% | 3.67 ± 1.55 | 25% ± 42% |
| 43 | White Patch (garment) + CLAHE | 8.87 ± 7.72 | -19.0% | 6.45 ± 3.47 | 31% ± 39% |
| 44 | White Patch (garment) | 11.72 ± 11.17 | -57.3% | 6.30 ± 2.78 | 26% ± 36% |
