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

### Prerequisites

- Git
- Python 3.12 (tested with Python 3.12.10 on macOS ARM64)
- Internet connection for dependencies, models and datasets

### Clone the repository

~~~bash
git clone https://github.com/IremXErkan/StyleMatch-DIP-AI.git
cd StyleMatch-DIP-AI
~~~

### macOS / Linux

~~~bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
~~~

### Windows

Create the virtual environment:

~~~powershell
py -3.12 -m venv .venv
~~~

Activate it in PowerShell:

~~~powershell
.\.venv\Scripts\Activate.ps1
~~~

Or in Command Prompt:

~~~cmd
.venv\Scripts\activate.bat
~~~

Then install dependencies:

~~~bash
pip install -r requirements.txt
~~~

### Download the trained models

Download the following three files from the
[v1.0 release](https://github.com/IremXErkan/StyleMatch-DIP-AI/releases/tag/v1.0)
and place them inside `models/` without renaming them:

- `category_resnet18.pt`
- `category_resnet18_v2.pt`
- `pattern_resnet18.pt`

The U2-Net model is downloaded automatically when required.

### Prepare experiment datasets

The application can be launched without the full experiment datasets.
To reproduce all experiments, prepare the following files:

| Data | Destination |
|---|---|
| Fashionpedia annotations and image ZIP | `data/raw/fashionpedia/` |
| Extracted `stylematch_data.zip` | `data/processed/stylematch_data/` |
| Extracted `stylematch_data_v2.zip` | `data/processed/stylematch_data_v2/` |
| Original labelled garment photos | `data/raw/real_photos/` |
| Test-condition photos | `data/test_conditions/` |

Fashionpedia download links are provided in
[data/README.md](data/README.md). Do not extract `val_test2020.zip`.

The two StyleMatch dataset archives (`stylematch_data.zip`,
`stylematch_data_v2.zip`) and the 20 original labelled photos
(`real_photos/` folder; place it as `data/raw/real_photos/`) are available in the project's
[Google Drive folder](https://drive.google.com/drive/folders/1Pv1qbyvDBx6SzHZKSKIQmoL3YPDgyeLW).
`stylematch_data_v2.zip` already contains every image of `stylematch_data.zip`
(its `source == fashionpedia` rows), so downloading v2 alone is enough for most
experiments.

Each extracted StyleMatch dataset directory must contain
`labels.csv` and the `crops/` folder directly inside it.

The filenames in `data/raw/real_photos/` must match the entries
in `data/real_photos_labels.csv`. Make sure all 20 original photos
are available before running the full lighting classification
experiment. Missing files may cause the experiment to fail.

Some experiments are skipped when their required data is missing.

### Installation preflight check

Before launching the application, check its prerequisites:

~~~bash
python src/check_installation.py
~~~

To check the additional datasets and labelled photos required
for the experiments:

~~~bash
python src/check_installation.py --full
~~~

The checker reports missing files and dependencies before
running expensive experiments. The full check returns a
non-zero exit status when prerequisites are missing.

### Run experiments and tests

~~~bash
python src/experiments/run_all.py --dry-run
python src/experiments/run_all.py
python -m pytest -q src/tests
~~~

The dry run checks experiment availability but does not guarantee
that all individual input files are present.

On the first Streamlit launch, the optional email prompt can be
left blank by pressing Enter.

See [clean installation check](docs/clean_install_check.md)
for the recorded macOS test results.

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

The wardrobe is saved in `data/wardrobe.db` (SQLite, not tracked by git), so garments
are still there after restarting the app; delete the file to start empty. Set
`STYLEMATCH_DB` to use another file.

![Analyze screen](reports/figures/app_analyze.png)

![Lighting Lab](reports/figures/app_lighting_lab.png)

The 21 sample photos in `src/app/assets/samples/` are resized copies of our 20 real-photo
test images plus one copy of the navy sweater with the white sheet cropped out
(`sura_2_no_sheet`), which shows how the app works without a reference (listed in
`samples.json`). The Analyze gallery can filter them by category or
pattern. Synthetic test scenes are in `samples/synthetic/`
(`python src/app/assets/make_samples.py`).

Both wardrobe buttons store the **true** garment type and pattern from the photo's label
(the colors are still measured by the app). Before, the model's guesses were stored, and
a wrong guess (a shirt taken for a jacket, a tank top taken for pants) produced outfits
with two tops and no bottom. Garments added from the Analyze page still use the model.

`src/app/assets/example_wardrobe/` holds 23 garment photos (10 women, 8 men,
5 unisex). Thirteen are from Pexels and Unsplash; ten are restored from the original
Fashion Product Images test-split examples for this academic demo. Category,
pattern, gender and label provenance are recorded in `items.json`; source and
license information is in `CREDITS.md`. The rights of individual restored
dataset photos have not been independently verified. The original 21 sample
photos remain separate.
The new example photos do not contain a white reference sheet, so their colors
are measured without one. Use **Clear wardrobe** and confirm to remove all saved
garments before adding the new examples, if you no longer need the saved items.

**Design.** "Swatch book": the app measures true color, so the interface is a neutral
swatch book and the garments' own colors are the only strong colors on screen.

* **Swatch band.** A thin strip along the top edge of the window always shows the colors
  of the current page: the analyzed garment, the whole wardrobe, the suggested outfits,
  the garment under the nine simulated lights. Without a garment it is a gray scale, like
  a calibration target.
* **Paint chips.** A measured color is a big swatch with its name, hex code and L\*a\*b\*
  values; on Home the measured colors are fanned out like a paint-chip deck. Wardrobe,
  outfit and Lighting Lab cards open with an edge in their garments' colors.
* **Before and after slider** on Home and Analyze: drag the handle over the photo to
  compare it as photographed with the corrected version.
* **Type.** Titles, color names and big numbers (scores, ΔE) are in Archivo, wide cut
  (bundled in `src/app/static/fonts/`, SIL Open Font License); text is the system font.
* **Light and dark.** The app follows the computer's setting; the app menu (top right)
  switches between System, Light and Dark.

Tokens and CSS: `.streamlit/config.toml` and `src/app/theme.py`.

![Home screen](reports/figures/app_home.png)

To check the layout headless at 1280x720 and 1920x1080:

```bash
pip install -r requirements-dev.txt
python -m playwright install chromium
python tools/screenshots.py          # writes to .screenshots/ (not tracked)
```

## Experiments

### Run everything with one command

```bash
python src/experiments/run_all.py           # all experiments (color ablation ~20 min)
python src/experiments/run_all.py --quick   # a few minutes: color ablation figures only
python src/experiments/run_all.py --dry-run # only show what would run
```

Each experiment runs in its own process and the script ends with a summary (done,
skipped or failed, with the time). An experiment whose inputs are missing is skipped
with the reason, e.g. the classifier comparison without `data/processed/stylematch_data/`
or the real photo check without photos in `data/test_conditions/`.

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

### Color ablation on our real photos (simulated lights)

```bash
python src/experiments/color_ablation.py --images data/raw/real_photos \
    --out reports/color_ablation_real/ --extra-swatch-items     # about 12 minutes
```

The same 44 corrections on our 20 real garment photos instead of synthetic shirts: each
photo is put under the eight simulated lights of the Lighting Lab and compared with the
original. The garments and backgrounds are real, the light changes are simulated (we did
not photograph each garment under several lamps). Results in `reports/color_ablation_real/`:

| Scenes with paper (18) | ΔE00 to the original color |
|---|---:|
| No correction | 7.34 |
| Reference patch (white paper, the app default) | 4.76 |
| White Patch (whole image), best | 4.43 |
| White Patch (garment only), worst | 11.7 |

For color casts alone (warm, fluorescent, cool light) the paper takes the error from
9.17 to 3.56. White Patch on the whole image does slightly better because in these
photos the brightest object usually *is* the white sheet. Correcting on the garment's
own pixels is the worst choice, as in the synthetic experiment. Under the bright
(gain) light the sheet is overexposed in 83% of the scenes and cannot be used.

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

### Segmentation comparison: how close are our masks to masks drawn by people?

```bash
# Fashionpedia validation files into data/raw/fashionpedia/ (about 250 MB, links in data/README.md)
python src/experiments/fashionpedia_masks.py          # 152 crops + reference masks (seed 42)
python src/experiments/segmentation_comparison.py     # about 10 minutes of segmentation on a laptop CPU
```

`fashionpedia_masks.py` draws a fixed sample of 152 Fashionpedia validation garments, 19
for each of our 8 categories (same class mapping as the CNN notebook, at most one garment
per photo), crops each around its box with a 15% margin and saves the human-made mask
(to `data/processed/fashionpedia_seg/`, not tracked). The comparison runs Otsu, GrabCut,
the app's GrabCut for real photos and U²-Net (rembg, `u2net` model) on every crop and
scores IoU, boundary F-score (3 px tolerance) and runtime. Results in
`reports/tables/segmentation_comparison.{csv,md}` (also per category) and
`reports/figures/segmentation_{iou_bars,examples,own_photos}.png`:

| Method | IoU | Boundary F | Runtime (ms) |
|---|---:|---:|---:|
| Otsu | 0.366 ± 0.278 | 0.339 ± 0.195 | 9 ± 5 |
| GrabCut | 0.684 ± 0.247 | 0.575 ± 0.214 | 992 ± 935 |
| GrabCut, real photos | 0.654 ± 0.248 | 0.566 ± 0.211 | 1681 ± 1689 |
| U²-Net (rembg) | 0.549 ± 0.278 | 0.505 ± 0.222 | 1123 ± 238 |

Mean ± std over 152 crops; runtime on an Intel Core i3-1005G1 (4 logical cores). Read
these numbers with care: **Fashionpedia garments are worn by people**, while our photos
show garments lying flat or on a hanger. The reference mask is one garment only, so the
person's skin and the other garments count as background. U²-Net outlines the whole
salient object (often the person), and Otsu assumes a uniform border color. The crop
also comes from the annotated garment box, so GrabCut's starting rectangle almost matches
the garment, which helps GrabCut. On our own photos (`segmentation_own_photos.png`, no
reference masks, qualitative only) all four methods find the garment; the original GrabCut
joins the white sheet to one garment, which the app's version avoids by fixing the sheet as
background.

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

## Outfit engine

`stylematch.wardrobe.outfits.recommend(items, top_k)` pairs every top (t-shirt, shirt,
sweater) with every bottom (pants, shorts, skirt) and scores the pair by the color
harmony of their main colors on the hue wheel: **neutral** (black, white, gray, beige,
cream, navy, brown or very low chroma go with everything), **analogous** (hues within
45 degrees) or **complementary** (hues about 180 degrees apart); other pairs clash and
score low. Two patterned pieces together and a sweater with shorts lower the score. A
jacket is added when it goes with both pieces. Dresses and garments without a category
are not used yet. Each suggestion has a one-sentence explanation shown in the app.
A jacket appears in at most two suggestions, like every other garment.

`recommend(items, top_k, anchor=item)` builds the outfits around one chosen garment:
a top is paired with every bottom, a bottom with every top, and a jacket is worn over
every pair (the score is then limited by how well it goes with both pieces). In the app
each wardrobe card has an outfits button, and the Outfits page has a "Build around a
garment" box.

## Models

The category and pattern classifiers are ResNet18 CNNs (ImageNet weights, fine-tuned in
Colab, see [Training the CNNs](#training-the-cnns)). The model files are not in git
(`*.pt` is ignored). Download the three `.pt` files from the
[v1.0 release](https://github.com/IremXErkan/StyleMatch-DIP-AI/releases/tag/v1.0) and put
them into `models/` without renaming them. The app picks:
```
category  models/category_resnet18_v2.pt  (else category_resnet18.pt)
          dress, jacket, pants, shirt, shorts, skirt, sweater, t-shirt
pattern   models/pattern_resnet18.pt
          checked, dotted, floral, printed, solid, striped
```

| Model | Trained on | Fashionpedia test | Product photo test | Our 20 photos |
|---|---|---:|---:|---:|
| category v1 | Fashionpedia | 0.753 | - | 11/20 |
| **category v2** (used) | Fashionpedia + product photos | 0.752 | 0.956 | **14/20** |
| **pattern v1** (used) | Fashionpedia | 0.741 | - | **15/19** |
| pattern v2 | Fashionpedia + product photos | 0.709 | 0.896 | 15/19 |

Version 2 adds 6,951 product photos on plain backgrounds (Fashion Product Images) and
augmentation for rotated garments and other lights, which fixed most errors on our own
photos (trousers lying flat, tops). For the pattern the two versions are equal on our
photos and v1 is better on Fashionpedia, so v1 is kept. Our photo test set is small
(20 photos), so these numbers are indicative. Without model files the app still runs
and shows "model coming soon".

Per-class precision, recall, F1 and support for the two models used by the app are in
[`app_model_classification_report.md`](reports/tables/app_model_classification_report.md).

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
| category | CNN (ResNet18, v2) | 0.752 | 0.754 |
| pattern | SVM (handcrafted) | 0.540 | 0.540 |
| pattern | Random Forest (handcrafted) | 0.516 | 0.513 |
| pattern | CNN (ResNet18, v1) | 0.741 | 0.741 |

### Classification under changing light: does DIP preprocessing help?

```bash
python src/experiments/lighting_classification.py   # checkpointed; about 1–2 hours on CPU
```

This experiment keeps the trained CNNs and SVMs fixed and applies the nine simulated
lights from `all_lighting_conditions` to a seed-42 stratified sample of the untouched
test split. It compares raw crops with (1) White Patch on the whole image, selected as a
no-sheet comparison, (2) the app's reference-sheet correction and (3) reference-sheet
correction followed by GrabCut and a neutral-gray background. The synthetic sheet is
attached outside the crop, receives the same simulated light and is removed before
classification. The CNNs are **not retrained** on corrected images.

Unique category test images per source and class:

| Class | Fashionpedia | Products |
|---|---:|---:|
| dress | 40 | 40 |
| jacket | 40 | 40 |
| pants | 40 | 40 |
| shirt | 40 | 40 |
| shorts | 40 | 40 |
| skirt | 40 | **20** |
| sweater | 40 | **28** |
| t-shirt | 40 | 40 |
| **Total** | **320** | **288** |

The product test split contains only 20 skirts and 28 sweaters, so all available images
are used without duplication and the category total is **608**, not 640. Product results
therefore report macro F1 as well as accuracy. The pattern sample is Fashionpedia only:
40 each for checked, dotted, floral, printed, solid and striped (**240 total**).

A timing run made full-sample GrabCut exceed two hours. That variant therefore uses a
second fixed sample: 10 category images per class per source (**160**) and 10 pattern
images per class (**60**). Its raw baseline uses exactly the same files. The other three
variants retain the 608/240 samples.

Mean over the nine conditions (95% accuracy CIs bootstrap images 2,000 times):

| Model / source | Raw | White Patch | Reference sheet | Main result |
|---|---:|---:|---:|---|
| Category CNN v2, all | 86.0% | 87.2% | 87.0% | all CIs overlap |
| Category CNN v2, products | 94.2%, F1 0.939 | 94.4%, F1 0.940 | 94.4%, F1 0.941 | all CIs overlap |
| Category CNN v1, Fashionpedia | 76.3% | 77.4% | 77.0% | all CIs overlap |
| Category SVM, Fashionpedia | 55.3% | 56.1% | 55.1% | all CIs overlap |
| Pattern CNN, Fashionpedia | 74.5% | 75.0% | 75.0% | all CIs overlap |
| Pattern SVM, Fashionpedia | 58.0% | 56.8% | 57.7% | all CIs overlap |

So color correction did **not** produce a statistically clear classification gain: the
small changes all have overlapping 95% CIs. This is plausible because the CNNs were
trained on raw images and are already fairly robust to the simulated casts. Background
removal was harmful on its smaller matched sample: category CNN v2 fell from 87.5% raw
to 75.8%, with non-overlapping CIs. It moves the input farther from the raw training
distribution and GrabCut can remove garment pixels. Pattern CNN changed from 72.6% to
68.1%, but those wider CIs overlap.

On the 20 real photos, category CNN v2 averages 63.9% raw versus 67.2% after the app's
reference-sheet correction; pattern CNN averages 80.1% versus 72.5%. Both comparisons
have overlapping CIs, and the set is too small for a strong claim. Counts for every
condition are in [`lighting_classification.md`](reports/tables/lighting_classification.md).

The rebuilt SVMs reproduce the clean-test table within rounding: category accuracy
0.5569 versus 0.5570, pattern 0.5390 versus 0.5400. The earlier classifier table is not
overwritten. Full condition metrics, macro F1, CIs and sample notes are in
`reports/tables/lighting_classification.{csv,md}`.

![Accuracy by lighting condition](reports/figures/lighting_classification_accuracy.png)

![Raw and corrected prediction examples](reports/figures/lighting_classification_examples.png)

Limitations: all light changes in this experiment are synthetic; the CNNs were not
retrained for corrected inputs; Fashionpedia usually shows garments worn by people;
and the real-photo set has only 20 garments (19 with a pattern label). White Patch is a
selected comparison, not the overall best no-sheet color method—the color ablation found
that no correction was best overall without a neutral reference.

### Real photo test: do the classifiers work on our own photos?

```bash
# photos from the team Drive (StyleMatch/fotograflar) into data/raw/real_photos/
python src/experiments/real_photo_eval.py                    # the models the app uses
python src/experiments/real_photo_eval.py --models models/v1 --models models/v2   # compare folders
```

20 photos of our own garments (lying flat on a blanket or sofa, or on a hanger, with the
white A4 sheet), labelled in `data/real_photos_labels.csv`, used only for testing. The
script runs the full Analyze pipeline and writes `reports/tables/real_photo_eval.{csv,md}`.
Segmentation and the sheet worked on all 20. The version 1 category CNN (Fashionpedia
only) was right for 11/20: Fashionpedia shows garments worn by people, our photos show
them flat or hanging (trousers were called shorts, tops jacket or sweater). Version 2
(with product photos) gets 14/20; jeans on a hanger are still called shorts.

### Explaining the predictions (Grad-CAM)

```bash
python src/experiments/gradcam_figures.py    # about a minute; needs the real photos and both CNNs
```

Grad-CAM (Selvaraju et al., 2017) shows which parts of the garment crop drove a CNN
prediction: the activation maps of the last convolutional block (`layer4`) are weighted
by the gradient of the class score, and the positive part is drawn as a heat map (red =
drove the prediction most, blue = ignored). It is written by hand with PyTorch hooks in
`src/stylematch/classification/gradcam.py`, on exactly the input `predict` uses. The
Analyze page shows it for both models under "Where the model looked", computed only when
that section is opened.

The script runs the Analyze pipeline on the 20 real photos and writes
[`reports/tables/gradcam_attention.md`](reports/tables/gradcam_attention.md) (and `.csv`):
for each photo the share of each heat map that falls inside the garment mask, and the
mean for photos whose category was predicted right or wrong. The figure shows three photos
with a wrong category (`sura_4`, `extra_1`, `sura_1`) and five with the right one.

![Grad-CAM on our real photos](reports/figures/gradcam_real_photos.png)

Selvaraju, R. R., Cogswell, M., Das, A., Vedantam, R., Parikh, D., & Batra, D. (2017).
Grad-CAM: Visual explanations from deep networks via gradient-based localization.
ICCV, 618–626.

## Training the CNNs

All Colab steps (dataset building from Fashionpedia and Fashion Product Images, training,
confusion matrices) are in [`notebooks/train_cnn_colab.ipynb`](notebooks/train_cnn_colab.ipynb);
open it in Google Colab with a T4 GPU and run the cells in order.

## Datasets

- [Fashionpedia](https://fashionpedia.github.io/home/): category, pattern and attribute
  labels plus segmentation masks; annotations and ontology are licensed
  [CC BY 4.0](https://fashionpedia.github.io/home/data_license.html)
- [Fashion Product Images (Small)](https://www.kaggle.com/datasets/paramaggarwal/fashion-product-images-small):
  Kaggle product photos with clean backgrounds
- Our own photos: varied lighting and background conditions (`data/test_conditions/`)

Data files are not included in the repository due to their size; see `data/README.md`.

## Team

| Name | GitHub |
|---|---|
| Aslı Nur Coşgun | [aslinurcosgun](https://github.com/aslinurcosgun) |
| Melis Türer | [melisturer](https://github.com/melisturer) |
| Ekin Demirkaya | [ekindmrky](https://github.com/ekindmrky) |
| İrem Şura Erkan | [IremXErkan](https://github.com/IremXErkan) |

## Roadmap

- [x] Data collection and capturing our own photos
- [x] Segmentation module
- [x] Illumination correction module
- [x] Color analysis (dominant colors, color naming)
- [x] Texture features (LBP, GLCM, Gabor, FFT)
- [x] Category and pattern classifiers
- [x] Wardrobe and outfit engine
- [x] Streamlit interface
- [x] Before/after experiments and result tables
- [ ] Report and presentation
