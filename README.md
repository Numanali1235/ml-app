# 🏥 Patient Status Predictor

A small Streamlit web app that predicts a patient's **status** (Admitted / Under Treatment / Discharged)
from age, gender, department, diagnosis, treatment, length of stay, admission month and bill amount.

**Live app:** _add your Streamlit link here after deploying (Step 10)_

## Dataset
`healthcare_data.csv` (17,498 patient records, 14 columns), a Kaggle healthcare dataset.
_Add the exact Kaggle dataset name / link you downloaded it from._
Cleaning (`prepare_data.py`): removed ID, name, phone and e-mail columns, created `length_of_stay` and
`admission_month` from the dates, and converted the text columns (gender, department, diagnosis, treatment)
to numbers. The result is `data.csv`; the number-to-name mapping is saved in `encoders.json`.

## Model
Random Forest (100 trees, max depth 8) inside a pipeline with StandardScaler, trained on an 80/20
stratified split (`random_state=42`).

**Test accuracy: about 33%.**

## Limitation
The three status classes are balanced (about one third each), so 33% is the same as random guessing.
The columns in this dataset (which looks synthetic) carry almost no information about `status`,
so the predictions and the confidence values should NOT be trusted for real decisions.
The app is a demonstration of the deployment workflow, not a medical tool.

## How to run
```
pip install -r requirements.txt
python prepare_data.py   # optional: rebuilds data.csv from raw_healthcare_data.csv
python train.py
streamlit run app.py
```

## Project structure
```
app.py                    Streamlit page
train.py                  trains and saves the model
prepare_data.py           cleans the raw data into data.csv
src/predict_pipeline.py   one function that turns inputs into a prediction
models/                   model.joblib and meta.json
requirements.txt          libraries (scikit-learn version pinned)
```
