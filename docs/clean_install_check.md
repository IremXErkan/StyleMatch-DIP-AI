# Clean Installation Check

## Test Environment

- Date: December 22, 2026
- Tested by: Melis Turer
- Device: MacBook Air
- Operating system: macOS 27.0 (Build 26A428)
- Architecture: ARM64 (Apple Silicon)
- Python: 3.12.10
- Windows compatibility was not tested.

## Installation Results

The repository was cloned into a new, empty directory.
An existing project copy was not used.

| Step | Duration | Result |
|---|---:|---|
| Clone repository | Not recorded | Passed |
| Create virtual environment | 1.534 s | Passed |
| Activate virtual environment | Not recorded | Passed |
| Install requirements | 54.482 s | Passed |
| Download three CNN models | Approx. 10 s | Passed |
| Download Fashionpedia annotations | 2.066 s | Passed |
| Download Fashionpedia image ZIP | 15.263 s | Passed |
| Extract stylematch_data | 1.687 s | Passed |
| Extract stylematch_data_v2 | 2.498 s | Passed |
| Extract five real photos | 0.071 s | Passed |
| First experiment run | 7 min 22.14 s | Partial |
| Second experiment run | 23 min 47.36 s | Partial |
| Pytest | 48.246 s | Passed |
| Streamlit launch | Not recorded | Passed |

## Experiment Results

The first experiment run completed four steps and skipped six
because of missing datasets.

After downloading additional datasets, the second run completed
seven steps, skipped one and failed one. Fashionpedia reference
masks had already been generated during the first run.

| Experiment | Result | Duration |
|---|---|---:|
| Color ablation | Passed | 191 s |
| Texture figures | Passed | 2 s |
| Classic classifiers vs CNN | Passed | 89 s |
| Real photo check | Skipped | - |
| Real photo test | Passed (5 photos) | 4 s |
| Color ablation, real photos | Passed (5 photos) | 41 s |
| Fashionpedia reference masks | Passed in first run | 0 s |
| Segmentation comparison | Passed | 217 s |
| Lighting classification | Failed | 880 s |
| Grad-CAM | Passed (5 photos) | 4 s |

Only five of the twenty labelled original photos were available.
Results obtained with this subset do not represent the complete
real-photo dataset.

## Unit Tests

Command: python -m pytest -q src/tests

- Passed: 228
- Failed: 0
- Warnings: 1 (Pandas float_precision deprecation)
- Pytest execution time: 47.47 seconds
- Total elapsed time: 48.246 seconds

## Application Check

The Streamlit application launched successfully at localhost:8501.

- Home: Passed
- Analyze: Passed
- Wardrobe: Page opened
- Outfits: Page opened
- Lighting Lab: Page opened

An uploaded garment image was processed successfully.
Background removal, color analysis and CNN predictions worked.

The jeans were incorrectly classified as shorts, and the white
reference sheet was not detected. These were algorithm limitations,
not installation failures.

## Issues and Fixes

1. The python command was not recognized on macOS.
   Using python3 resolved the issue. README instructions were updated.

2. Dataset installation instructions were scattered throughout the
   README. Required models, datasets and destinations were added
   to the installation section.

3. Some shared Drive photo shortcuts pointed to files in the trash.
   Only five original photos could be obtained. The remaining
   fifteen photos still need to be restored or supplied.

4. Real photo check was skipped because data/test_conditions was empty.

5. Lighting classification failed because asli_1.png was missing.
   The complete labelled photo dataset is required for reproduction.

6. Streamlit displayed theme configuration warnings. The application
   still launched successfully. Its optional email prompt was skipped.

7. Font and Pandas warnings were non-blocking.

## Conclusion

The clean macOS installation was successful and all 228 unit tests
passed. All five application pages opened successfully.

Full experiment reproduction remains incomplete because some original
test photos were unavailable. Team Drive access and the missing
photos must be provided before claiming complete reproducibility.

The README was updated to clarify installation and experiment
requirements. Windows instructions were not independently verified.
