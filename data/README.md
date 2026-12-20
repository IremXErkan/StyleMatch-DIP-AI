# Data

Images in this folder are not tracked by git (see `.gitignore`).

- `raw/` downloaded datasets
  - `raw/fashionpedia/` for the segmentation comparison: `instances_attributes_val2020.json`
    (https://s3.amazonaws.com/ifashionist-dataset/annotations/instances_attributes_val2020.json, 15 MB)
    and `val_test2020.zip` (https://s3.amazonaws.com/ifashionist-dataset/images/val_test2020.zip,
    237 MB, read without unzipping). Fashionpedia annotations and ontology are licensed
    [CC BY 4.0](https://fashionpedia.github.io/home/data_license.html).
  - [Fashion Product Images (Small)](https://www.kaggle.com/datasets/paramaggarwal/fashion-product-images-small)
    product photos with clean backgrounds (loaded through its Hugging Face mirror by the
    training notebook)
- `processed/` images after segmentation and illumination correction
- `test_conditions/` our own photos

## test_conditions naming convention

`<item_id>_<lighting>_<background>.jpg`

- lighting: `daylight`, `warm`, `fluorescent`, `dim`
- background: `plain`, `patterned`, `cluttered`

Example: `i012_warm_patterned.jpg`
