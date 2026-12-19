# Data

Images in this folder are not tracked by git (see `.gitignore`).

- `raw/` downloaded datasets (DeepFashion, Fashionpedia, Kaggle Fashion Product Images)
  - `raw/fashionpedia/` for the segmentation comparison: `instances_attributes_val2020.json`
    (https://s3.amazonaws.com/ifashionist-dataset/annotations/instances_attributes_val2020.json, 15 MB)
    and `val_test2020.zip` (https://s3.amazonaws.com/ifashionist-dataset/images/val_test2020.zip,
    237 MB, read without unzipping)
- `processed/` images after segmentation and illumination correction
- `test_conditions/` our own photos

## test_conditions naming convention

`<item_id>_<lighting>_<background>.jpg`

- lighting: `daylight`, `warm`, `fluorescent`, `dim`
- background: `plain`, `patterned`, `cluttered`

Example: `i012_warm_patterned.jpg`
