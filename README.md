# Devanagari Handwritten Character Recognition

A CNN-based image classifier for handwritten Devanagari script — 36 consonants and 10 numerals (46 classes) — trained on the UCI/Kaggle Devanagari Handwritten Character Dataset (DHCD), with evaluation tooling and a live Streamlit drawing demo.

## Overview

- **Task**: 46-class image classification (OCR-style) on isolated handwritten Devanagari characters.
- **Dataset**: [DHCD](https://archive.ics.uci.edu/dataset/389/devanagari+handwritten+character+dataset) — 92,000 grayscale 32×32 images, 36 consonants + 10 digits, 2,000 images/class, pre-split 85% train / 15% test.
- **Approach**: Keras CNN (3× Conv2D + MaxPooling blocks → Dense → Dropout → Softmax), trained with augmentation and early stopping; compared against a dense-only baseline to isolate the benefit of convolutional feature learning.
- **Deliverables**: training/evaluation scripts, confusion matrix + per-class precision/recall/F1, misclassified-example inspection, and a Streamlit canvas demo for live prediction.

## Project Structure

```
devanagari-character-recognition/
├── train.py                   # CLI training entry point (CNN or dense baseline)
├── evaluate.py                 # CLI evaluation: metrics, confusion matrix, misclassified grid
├── src/
│   ├── config.py                # paths, hyperparameters
│   ├── data_loader.py           # tf.data pipeline from the Train/Test folder layout
│   ├── preprocessing.py         # normalization + augmentation
│   ├── model.py                 # CNN and dense baseline architectures
│   ├── labels.py                # folder name -> transliteration / Devanagari glyph
│   └── utils.py                 # seeding, history I/O, plotting
├── scripts/
│   ├── explore_data.py           # class balance + sample grid (Step 1 EDA)
│   └── csv_to_image_folders.py  # converts a flat pixel-CSV export into the expected folder layout
├── app/
│   └── streamlit_app.py         # draw-and-predict demo
├── tests/
│   └── smoke_test.py            # synthetic-data pipeline check (no dataset required)
├── data/raw/                    # place the extracted dataset here (gitignored)
├── models/                      # saved .keras models + class_names.json (gitignored)
└── reports/figures/              # confusion matrix, training curves, etc. (gitignored)
```

## Setup

```bash
git clone <your-repo-url>
cd devanagari-character-recognition
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### Getting the dataset

```bash
kaggle datasets download -d rishianand/devanagari-character-set -p data/raw --unzip
```

or download directly from the [UCI page](https://archive.ics.uci.edu/dataset/389/devanagari+handwritten+character+dataset) and extract into `data/raw/`.

After extraction you should have:

```
data/raw/DevanagariHandwrittenCharacterDataset/Train/character_1_ka/...png
data/raw/DevanagariHandwrittenCharacterDataset/Test/character_1_ka/...png
```

If your mirror's top-level folder is named differently, update `TRAIN_DIR` / `TEST_DIR` in `src/config.py` to match. If you end up with a single CSV of pixel values instead of image folders, convert it first:

```bash
python scripts/csv_to_image_folders.py data/raw/data.csv data/raw/DevanagariHandwrittenCharacterDataset/Train --label-column character
```

## Usage

```bash
python tests/smoke_test.py          # sanity-check the pipeline with synthetic data, no dataset needed

python scripts/explore_data.py      # class balance bar chart + one sample image per class

python train.py                     # train the CNN
python train.py --baseline          # train the dense-only baseline for comparison
python train.py --epochs 25 --no-augment

python evaluate.py                  # evaluate the CNN on the held-out test set
python evaluate.py --baseline       # evaluate the baseline

streamlit run app/streamlit_app.py  # draw a character, get live predictions
```

`evaluate.py` writes `reports/classification_report.json` and the figures in `reports/figures/` (confusion matrix heatmap, training curves, a grid of misclassified examples), and prints test accuracy / macro-F1 / weighted-F1 to stdout.

## Model

```
Input(32, 32, 1)
Conv2D(32, 3x3) -> MaxPool
Conv2D(64, 3x3) -> MaxPool
Conv2D(128, 3x3) -> MaxPool
Flatten -> Dense(256) -> Dropout(0.3) -> Dense(46, softmax)
```

Adam optimizer, sparse categorical cross-entropy, `EarlyStopping` + `ReduceLROnPlateau` on validation loss, `ModelCheckpoint` keeping the best `val_accuracy` epoch. Augmentation is light (±6% rotation/translation, ±8% zoom) since handwriting variation in this dataset is already substantial — heavier augmentation risks conflating visually similar characters further.

The dense baseline (no convolutions) is included specifically to demonstrate, quantitatively, why spatial feature learning matters for this task rather than asserting it.

## Results

Not pre-filled — this environment has no access to the dataset, so nothing here has actually been trained. Run `train.py` then `evaluate.py` yourself and drop the real numbers in:

| Metric | CNN | Dense Baseline |
|---|---|---|
| Test Accuracy | — | — |
| Macro F1 | — | — |
| Weighted F1 | — | — |

Also pull in for the write-up / CV:
- `reports/figures/confusion_matrix.png` — look for confusions between visually similar consonants (e.g. ट/ठ, द/ध, similarly-stroked pairs)
- `reports/figures/misclassified.png` — a sample of actual errors
- `reports/figures/training_curves.png` — train vs. val curves for over/underfitting diagnosis

## Benchmark context

For sanity-checking your own numbers against prior published work on this exact dataset (not this project's results): the original dataset paper (Acharya, Pant & Gyawali, SKIMA 2015) reports ~98.5% test accuracy with a CNN + dropout; deeper architectures in later work (e.g. an 85-layer ResNet) have reported up to ~99.7%. A 2-3 block CNN like this one landing a couple of points below that range would be expected and reasonable, not a red flag.

## Limitations / Future Work

- No test-time augmentation or ensembling.
- The `INVERT_DEMO_INPUT` flag in `src/config.py` may need flipping depending on the pixel polarity (ink-on-light vs. light-on-dark) of your specific dataset copy — check a few samples in `data/raw` before relying on the live demo.
- Matplotlib's default font can't render Devanagari glyphs, so figure titles in `scripts/explore_data.py` use plain transliteration; the Streamlit demo shows the actual glyph since browsers handle Unicode fallback fonts properly.
- Conjunct consonants (क्ष, त्र, ज्ञ) and visually similar pairs are the likely error concentration; a hierarchical or attention-based head could target these specifically.
- Could extend to full-word segmentation + recognition rather than isolated characters.

## Citation

```
S. Acharya, A.K. Pant and P.K. Gyawali, "Deep Learning Based Large Scale Handwritten
Devanagari Character Recognition," 9th International Conference on Software, Knowledge,
Information Management and Applications (SKIMA), 2015, pp. 121-126.
```

## License

MIT — see `LICENSE`.
