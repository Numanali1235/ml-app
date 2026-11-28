import json
from functools import lru_cache
from pathlib import Path

import joblib
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / 'models' / 'model.joblib'
META_PATH = BASE_DIR / 'models' / 'meta.json'


@lru_cache(maxsize=1)
def load_bundle():
    model = joblib.load(MODEL_PATH)
    meta = json.loads(META_PATH.read_text())
    return model, meta


def predict_one(values: dict) -> dict:
    # values = {'feature name': number, ...}
    model, meta = load_bundle()
    row = pd.DataFrame([values], columns=meta['feature_names'])
    probabilities = model.predict_proba(row)[0]
    best = int(probabilities.argmax())
    return {
        'prediction': meta['class_names'][best],
        'confidence': float(probabilities[best]),
        'probabilities': {n: float(p) for n, p in zip(meta['class_names'], probabilities)},
    }
