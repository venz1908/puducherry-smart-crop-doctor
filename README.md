# Puducherry Smart Crop Doctor

**English / தமிழ் · Streamlit · OpenCV · TensorFlow**

Explore 500 crop records across 5 regions of Puducherry. Select a crop and region to inspect local records, then upload a leaf photo to explore colour-based severity estimation.

> **Prototype status** — The dashboard works with the bundled CSV. Disease classification requires a separately trained MobileNetV2 model and class labels. No trained weights or verified accuracy scores are included.

## Try it locally

After setup, select **Bahour** and **Rice** to explore the available records. Switch the interface language and compare the filtered CSV with the original dataset. The remedy entries are reference data and require expert review.

## Features
- Streamlit dashboard and dataset exploration
- English/Tamil UI labels
- Crop and Puducherry region selection
- Image upload
- MobileNetV2 inference interface
- Experimental HSV colour-based severity estimate
- Crop-specific, cautious management guidance
- CSV filtering and download

## 1. Setup

Use Python 3.10 or 3.11 in a virtual environment.

### Windows PowerShell
```powershell
py -3.10 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### macOS/Linux
```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 2. Run the app
```bash
streamlit run app.py
```

The supplied CSV is already placed at `data/puducherry_agriculture.csv`.

## 3. Train the image classifier

The CSV is NOT an image-label dataset. Obtain correctly labelled crop images from the referenced open datasets, check their licence and class definitions, then organize them like this:

```text
data/images/
  Rice___Rice_Blast/
    image1.jpg
  Rice___Healthy/
    image2.jpg
  Tomato___Early_Blight/
    image3.jpg
```

Then run:
```bash
python training/train_model.py --data_dir data/images --epochs 25
```

The script creates:
- `models/mobilenetv2_crop_model.keras`
- `models/class_names.json`

Restart Streamlit after training.

## 4. Important scientific limitations
- No validation accuracy has been established for this release.
- This starter app does not ship with a trained model. It will explicitly say so rather than fabricate predictions.
- The supplied regional CSV has 500 rows and 10 columns, but some crop/disease combinations appear inconsistent. It is used for descriptive regional context, not image-model labels or disease prevalence claims.
- HSV thresholds are experimental and are not a validated lesion segmentation method. Yellowing, shadows, leaf age, nutrient deficiency and background can affect the result.
- Model confidence is not the same as clinical/agronomic certainty.
- Do not apply pesticide based only on an app prediction. Confirm with an agricultural extension officer and current local product label.
- For a credible evaluation, use a stratified, held-out test set, avoid duplicate images across splits, report per-class precision/recall/F1 and test on real Puducherry field images.

## 5. Dataset sources from the project report
- PlantVillage: https://www.kaggle.com/datasets/emmarex/plantdisease
- Rice Leaf Diseases: https://www.kaggle.com/datasets/vbookshelf/rice-leaf-diseases

Check current dataset licences and label suitability before use.

## 6. Suggested development sequence
1. Run the UI and confirm CSV loading.
2. Audit the CSV for crop/disease mismatches.
3. Obtain and curate correctly labelled image data.
4. Train and evaluate MobileNetV2.
5. Improve severity segmentation using annotated lesion masks.
6. Validate Tamil agricultural terminology with a native agricultural specialist.
7. Pilot with local farmers and extension officers.

## Tests

Run `python -m pytest -q` from the repository root. The tests cover summary statistics, regional context and crop–disease plausibility rules.
