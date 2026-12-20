# Lighting classification: raw vs DIP preprocessing

Accuracy is the mean over all nine lighting conditions. The 95% confidence interval bootstraps images (2,000 repetitions); macro F1 is the mean of the nine condition-level macro F1 scores. A change is called higher or lower only when its interval does not overlap the raw interval.

| Task / model | Source | Preprocessing | n | Accuracy (95% CI) | Macro F1 | vs raw | Worst condition (accuracy) |
|---|---|---|---:|---:|---:|---|---|
| Category CNN v2 | all | Raw | 608 | 86.0% (83.5%–88.4%) | 0.859 | baseline | dim (84.5%) |
| Category CNN v2 | fashionpedia | Raw | 320 | 78.5% (74.4%–82.5%) | 0.783 | baseline | dim (75.6%) |
| Category CNN v2 | products | Raw | 288 | 94.2% (91.6%–96.7%) | 0.939 | baseline | cool (93.4%) |
| Category CNN v1 | fashionpedia | Raw | 320 | 76.3% (72.4%–80.2%) | 0.761 | baseline | dim (72.2%) |
| Category SVM | fashionpedia | Raw | 320 | 55.3% (50.6%–60.1%) | 0.548 | baseline | bright_gain (50.0%) |
| Category CNN v2 | all | White Patch (whole image) | 608 | 87.2% (84.6%–89.5%) | 0.871 | overlapping 95% CIs | dim (84.0%) |
| Category CNN v2 | fashionpedia | White Patch (whole image) | 320 | 80.8% (76.8%–84.7%) | 0.806 | overlapping 95% CIs | dim (74.7%) |
| Category CNN v2 | products | White Patch (whole image) | 288 | 94.4% (91.9%–96.6%) | 0.940 | overlapping 95% CIs | dim_gain (94.1%) |
| Category CNN v1 | fashionpedia | White Patch (whole image) | 320 | 77.4% (73.0%–81.7%) | 0.774 | overlapping 95% CIs | bright_gain (74.7%) |
| Category SVM | fashionpedia | White Patch (whole image) | 320 | 56.1% (51.3%–60.9%) | 0.558 | overlapping 95% CIs | bright_gain (50.0%) |
| Category CNN v2 | all | Reference sheet | 608 | 87.0% (84.6%–89.4%) | 0.869 | overlapping 95% CIs | dim (84.7%) |
| Category CNN v2 | fashionpedia | Reference sheet | 320 | 80.3% (76.2%–84.2%) | 0.801 | overlapping 95% CIs | dim (75.9%) |
| Category CNN v2 | products | Reference sheet | 288 | 94.4% (91.8%–96.8%) | 0.941 | overlapping 95% CIs | bright (93.8%) |
| Category CNN v1 | fashionpedia | Reference sheet | 320 | 77.0% (72.8%–81.1%) | 0.769 | overlapping 95% CIs | dim (72.5%) |
| Category SVM | fashionpedia | Reference sheet | 320 | 55.1% (50.0%–59.9%) | 0.547 | overlapping 95% CIs | bright_gain (50.0%) |
| Category CNN v2 | all | Reference sheet + GrabCut (subset) | 160 | 75.8% (70.0%–81.8%) | 0.763 | lower (non-overlapping 95% CIs) | bright_gain (70.0%) |
| Category CNN v2 | fashionpedia | Reference sheet + GrabCut (subset) | 80 | 61.8% (52.5%–71.4%) | 0.614 | lower (non-overlapping 95% CIs) | dim (57.5%) |
| Category CNN v2 | products | Reference sheet + GrabCut (subset) | 80 | 89.9% (84.0%–94.4%) | 0.902 | overlapping 95% CIs | bright_gain (77.5%) |
| Category CNN v1 | fashionpedia | Reference sheet + GrabCut (subset) | 80 | 45.3% (35.6%–55.0%) | 0.411 | lower (non-overlapping 95% CIs) | dim (42.5%) |
| Category SVM | fashionpedia | Reference sheet + GrabCut (subset) | 80 | 31.5% (22.4%–40.7%) | 0.304 | lower (non-overlapping 95% CIs) | bright_gain (27.5%) |
| Pattern CNN | fashionpedia | Raw | 240 | 74.5% (69.4%–79.5%) | 0.748 | baseline | bright_gain (72.1%) |
| Pattern SVM | fashionpedia | Raw | 240 | 58.0% (52.5%–63.5%) | 0.579 | baseline | bright_gain (52.9%) |
| Pattern CNN | fashionpedia | White Patch (whole image) | 240 | 75.0% (70.1%–80.1%) | 0.752 | overlapping 95% CIs | bright_gain (71.7%) |
| Pattern SVM | fashionpedia | White Patch (whole image) | 240 | 56.8% (51.2%–62.3%) | 0.567 | overlapping 95% CIs | bright_gain (52.9%) |
| Pattern CNN | fashionpedia | Reference sheet | 240 | 75.0% (69.5%–80.2%) | 0.751 | overlapping 95% CIs | bright_gain (72.1%) |
| Pattern SVM | fashionpedia | Reference sheet | 240 | 57.7% (52.1%–63.5%) | 0.576 | overlapping 95% CIs | bright_gain (52.9%) |
| Pattern CNN | fashionpedia | Reference sheet + GrabCut (subset) | 60 | 68.1% (58.1%–79.1%) | 0.675 | overlapping 95% CIs | bright_gain (60.0%) |
| Pattern SVM | fashionpedia | Reference sheet + GrabCut (subset) | 60 | 42.4% (32.0%–53.3%) | 0.407 | overlapping 95% CIs | dim_gain (38.3%) |
| Category CNN v2 | all | Raw (GrabCut subset) | 160 | 87.5% (82.8%–91.7%) | 0.875 | baseline | bright_gain (85.6%) |
| Category CNN v2 | fashionpedia | Raw (GrabCut subset) | 80 | 80.1% (72.2%–87.6%) | 0.795 | baseline | dim_gain (76.2%) |
| Category CNN v2 | products | Raw (GrabCut subset) | 80 | 94.9% (90.1%–98.6%) | 0.949 | baseline | bright_gain (92.5%) |
| Category CNN v1 | fashionpedia | Raw (GrabCut subset) | 80 | 79.7% (72.4%–86.2%) | 0.795 | baseline | dim (75.0%) |
| Category SVM | fashionpedia | Raw (GrabCut subset) | 80 | 60.0% (49.9%–69.6%) | 0.583 | baseline | bright (57.5%) |
| Pattern CNN | fashionpedia | Raw (GrabCut subset) | 60 | 72.6% (62.2%–82.0%) | 0.726 | baseline | warm (65.0%) |
| Pattern SVM | fashionpedia | Raw (GrabCut subset) | 60 | 50.4% (38.5%–62.2%) | 0.504 | baseline | bright_gain (48.3%) |

### Rebuilt SVM clean-test check

The earlier classifier comparison table is read-only; it was not overwritten.

| Task | n | Rebuilt accuracy | Earlier | Difference | Rebuilt macro F1 | Earlier | Difference |
|---|---:|---:|---:|---:|---:|---:|---:|
| category | 1196 | 0.5569 | 0.5570 | -0.0001 | 0.5560 | 0.5560 | +0.0000 |
| pattern | 898 | 0.5390 | 0.5400 | -0.0010 | 0.5393 | 0.5400 | -0.0007 |

### Evaluation sample

Seed 42, unique test images only. Category counts:

| Source | Class | n |
|---|---|---:|
| fashionpedia | dress | 40 |
| fashionpedia | jacket | 40 |
| fashionpedia | pants | 40 |
| fashionpedia | shirt | 40 |
| fashionpedia | shorts | 40 |
| fashionpedia | skirt | 40 |
| fashionpedia | sweater | 40 |
| fashionpedia | t-shirt | 40 |
| products | dress | 40 |
| products | jacket | 40 |
| products | pants | 40 |
| products | shirt | 40 |
| products | shorts | 40 |
| products | skirt | 20 |
| products | sweater | 28 |
| products | t-shirt | 40 |

Category total: **608**. The product test split has only **20 skirts** and **28 sweaters**, so these strata fall short of 40 and no images are duplicated.

Pattern counts (Fashionpedia only):

| Class | n |
|---|---:|
| checked | 40 |
| dotted | 40 |
| floral | 40 |
| printed | 40 |
| solid | 40 |
| striped | 40 |

Pattern total: **240**.

The expensive reference-sheet + GrabCut variant uses a second seed-42 stratified cohort: **160 category images** (10 per class per source) and **60 pattern images** (10 per class). Its raw baseline is recomputed on the same files; a–c retain the 608/240 cohorts.

### Notes and limitations

- White Patch on the whole image is the selected no-sheet comparison. In the color ablation, no correction was the best no-sheet option overall across all conditions; White Patch was useful for specific color casts/backgrounds.
- The light changes are synthetic. They isolate robustness but do not replace photos captured under several real lamps.
- The CNNs were trained on raw crops and were not retrained for corrected or background-removed images, so preprocessing moves them away from their training distribution.
- Fashionpedia garments are usually worn by people; the product photos and our own photos are closer to the flat/hanging app use case.
- The real-photo set contains only 20 garments (19 with a pattern label); its results are reported as counts and are indicative only.

### Real photos: counts under simulated light

| Model | Condition | Raw | Reference sheet |
|---|---|---:|---:|
| Category CNN v2 | original | 13/20 | 14/20 |
| Category CNN v2 | warm | 11/20 | 13/20 |
| Category CNN v2 | fluorescent | 14/20 | 14/20 |
| Category CNN v2 | cool | 13/20 | 13/20 |
| Category CNN v2 | dim | 13/20 | 15/20 |
| Category CNN v2 | bright | 12/20 | 11/20 |
| Category CNN v2 | dim_gain | 13/20 | 13/20 |
| Category CNN v2 | bright_gain | 13/20 | 13/20 |
| Category CNN v2 | shadow | 13/20 | 15/20 |
| Category CNN v1 | original | 10/20 | 11/20 |
| Category CNN v1 | warm | 10/20 | 11/20 |
| Category CNN v1 | fluorescent | 12/20 | 11/20 |
| Category CNN v1 | cool | 11/20 | 11/20 |
| Category CNN v1 | dim | 10/20 | 10/20 |
| Category CNN v1 | bright | 13/20 | 12/20 |
| Category CNN v1 | dim_gain | 12/20 | 12/20 |
| Category CNN v1 | bright_gain | 11/20 | 11/20 |
| Category CNN v1 | shadow | 10/20 | 11/20 |
| Pattern CNN | original | 17/19 | 15/19 |
| Pattern CNN | warm | 16/19 | 13/19 |
| Pattern CNN | fluorescent | 15/19 | 14/19 |
| Pattern CNN | cool | 16/19 | 15/19 |
| Pattern CNN | dim | 17/19 | 15/19 |
| Pattern CNN | bright | 13/19 | 12/19 |
| Pattern CNN | dim_gain | 16/19 | 14/19 |
| Pattern CNN | bright_gain | 11/19 | 11/19 |
| Pattern CNN | shadow | 16/19 | 15/19 |
