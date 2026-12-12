# Data

Images in this folder are not tracked by git (see `.gitignore`).

- `raw/` downloaded datasets (DeepFashion, Fashionpedia, Kaggle Fashion Product Images)
- `processed/` images after segmentation and illumination correction
- `test_conditions/` our own photos

## test_conditions naming convention

`<item_id>_<lighting>_<background>.jpg`

- lighting: `daylight`, `warm`, `fluorescent`, `dim`
- background: `plain`, `patterned`, `cluttered`

Example: `i012_warm_patterned.jpg`
