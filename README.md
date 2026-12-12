# StyleMatch: Intelligent Fashion Analysis Using DIP and AI

A digital wardrobe system that analyzes clothing images to identify **garment categories**, **dominant colors** and **patterns**, organizes items into a digital wardrobe, and suggests **outfit combinations based on color harmony**.

Final project for the Digital Image Processing course.

## Goal

Combine classical digital image processing (DIP) techniques with AI-based classification, and compare the following **before and after preprocessing** under different **lighting** and **background** conditions:

- classification accuracy (accuracy, macro F1)
- color consistency (CIEDE2000 ΔE)
- segmentation quality (IoU)

## Pipeline

```
Input image
  → Background segmentation   (GrabCut / Otsu + morphology / U²-Net)
  → Illumination correction   (Gray World, White Patch, CLAHE on LAB-L, Retinex)
  → Color analysis            (HSV/LAB, color histograms, K-means in LAB)
  → Texture extraction        (LBP, GLCM, Gabor, FFT)
  → Classification            (CNN transfer learning + handcrafted features with SVM/RF)
  → Digital wardrobe          (SQLite/JSON)
  → Outfit recommendation     (color wheel harmony + pattern/category rules)
```

## Project structure

```
stylematch/
  preprocessing/   segmentation and illumination correction
  analysis/        color and texture analysis
  classification/  category and pattern classifiers
  wardrobe/        wardrobe database and outfit engine
app/               Streamlit interface
experiments/       before/after experiment scripts
notebooks/         exploration and visualization
data/              datasets (not tracked by git)
models/            trained models (not tracked by git)
reports/           report, tables, figures
tests/             unit tests
```

## Installation

```bash
git clone https://github.com/IremXErkan/StyleMatch-DIP-AI.git
cd StyleMatch-DIP-AI
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Experiments

### Color ablation: which correction keeps the garment color stable?

```bash
python src/experiments/color_ablation.py                       # synthetic set (about 20 min on 4 cores)
python src/experiments/color_ablation.py --real-sets data/test_conditions/
python src/experiments/color_ablation.py --figures-only        # redraw from the saved CSV
```

Compares 44 illumination-correction settings (white balance algorithm x where its
statistics come from x gamma x CLAHE, plus a white-paper reference patch) by the
CIEDE2000 distance between the detected main color and the reference color. Results go
to `reports/tables/color_ablation_*` and `reports/figures/color_ablation_*.png`.

**Photo protocol:** put a sheet of white A4 paper flat in a corner of every photo, not
touching the garment. It is detected automatically
(`stylematch.preprocessing.reference_patch`) and used as a known white reference.

## Datasets

- DeepFashion / DeepFashion2: categories and attributes
- Fashionpedia: pattern and attribute labels
- Fashion Product Images (Kaggle): product photos with clean backgrounds
- Our own photos: varied lighting and background conditions (`data/test_conditions/`)

Data files are not included in the repository due to their size; see `data/README.md`.

## Team

| Name | Responsibility |
|------|----------------|
|      |                |
|      |                |

## Roadmap

- [ ] Data collection and capturing our own photos
- [ ] Segmentation module
- [ ] Illumination correction module
- [ ] Color analysis (dominant colors, color naming)
- [ ] Texture features (LBP, GLCM, Gabor, FFT)
- [ ] Category and pattern classifiers
- [ ] Wardrobe and outfit engine
- [ ] Streamlit interface
- [ ] Before/after experiments and result tables
- [ ] Report and presentation
