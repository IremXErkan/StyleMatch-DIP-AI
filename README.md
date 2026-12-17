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

## Run the app

```bash
streamlit run src/app/Home.py
```

Opens at http://localhost:8501. Five screens: **Home**, **Analyze** (upload, camera or one
of the bundled samples; every pipeline step is shown, including the detected white
sheet), **Wardrobe**, **Outfits** and **Lighting Lab** (the garment under nine simulated
lights, color shift with and without correction). By default the white balance comes
from a white A4 sheet in the photo; without a sheet no white balance is applied and the
app suggests adding one. The other methods are under *Settings → Advanced*.

![Analyze screen](reports/figures/app_analyze.png)

![Lighting Lab](reports/figures/app_lighting_lab.png)

The sample photos in `src/app/assets/samples/` are synthetic
(`python src/app/assets/make_samples.py`); replace them with real photos and edit
`samples.json`. To check the layout headless at 1280x720 and 1920x1080:

```bash
pip install -r requirements-dev.txt
python -m playwright install chromium
python tools/screenshots.py          # writes to .screenshots/ (not tracked)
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
Keep the sheet from turning pure white: if more than 20% of it is clipped, it is
reported as overexposed and not used. Lower the exposure (or tap-to-expose on the
sheet) in bright light.

### Real photo check: does the app pipeline work on our own photos?

```bash
python src/experiments/real_photo_check.py
```

Runs the Analyze pipeline (default settings) on every photo in `data/test_conditions/`
and writes, for each, the photo with the garment outline (green) and the detected
sheet (red) next to the corrected image to `data/processed/real_photo_check/` (not
tracked), plus a table of sheet status, garment share and main color. With
`--failure-cases reports/figures/failure_cases` it also saves the known failure cases
(enlarged crops, explained in `reports/figures/failure_cases/README.md`).

### Texture features: what does each pattern look like to LBP, GLCM, Gabor and FFT?

```bash
python src/experiments/texture_figures.py
```

`stylematch.analysis.texture.texture_features(image, mask)` returns a fixed-length
vector (LBP, GLCM, Gabor and FFT features, computed only inside the garment mask) for
any image size. The script draws, for the six synthetic pattern classes of
`stylematch.synthetic.synthetic_patterns` (solid, striped, checked, dotted, floral,
printed), the power spectra, the Gabor responses and the mean LBP histograms to
`reports/figures/texture_*.png`.

## Models

The category and pattern classifiers are ResNet18 CNNs (ImageNet weights, fine-tuned
on garment crops from Fashionpedia in Colab). The model files are not in git
(`*.pt` is ignored); copy them from the team's Google Drive folder
(`StyleMatch/`) into `models/`:

```
models/category_resnet18.pt   dress, jacket, pants, shirt, shorts, skirt, sweater, t-shirt
models/pattern_resnet18.pt    checked, dotted, floral, printed, solid, striped
```

Without them the app still runs and shows "model coming soon". Test-set results
(Fashionpedia crops): category accuracy 0.753 / macro F1 0.755, pattern accuracy
0.741 / macro F1 0.741.

### Classical vs deep: SVM / Random Forest compared with the CNN

```bash
# unzip stylematch_data.zip (team Drive, StyleMatch/) into data/processed/stylematch_data/
python src/experiments/classic_classifiers.py
```

`stylematch.classification.handcrafted.handcrafted_features(image, mask)` gives a
430-value vector: the 105 texture features (LBP, GLCM, Gabor, FFT), a 324-value HOG of
the garment box (shape) and its log aspect ratio. An RBF SVM and a Random Forest are
trained on it for both tasks (hyperparameters chosen on the validation split), on the
same crops and split as the CNNs, and compared with the CNNs on the test split. About
7 minutes on 2 CPU cores (features are cached). Writes
`reports/tables/classifier_comparison.{csv,md}`,
`reports/figures/confusion_<task>_<svm|rf|cnn>.png` and `models/<task>_{svm,rf}.joblib`.

| Task | Model | Accuracy | Macro F1 |
|---|---|---:|---:|
| category | SVM (handcrafted) | 0.557 | 0.556 |
| category | Random Forest (handcrafted) | 0.494 | 0.486 |
| category | CNN (ResNet18) | 0.753 | 0.755 |
| pattern | SVM (handcrafted) | 0.540 | 0.540 |
| pattern | Random Forest (handcrafted) | 0.516 | 0.513 |
| pattern | CNN (ResNet18) | 0.741 | 0.741 |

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
