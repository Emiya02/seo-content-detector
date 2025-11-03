"""Scoring and model utilities for the Streamlit app."""
from typing import Optional, List, Dict
import pandas as pd
import numpy as np
import os


def synthetic_quality_label_row(wc: int, fre: float | None) -> str:
    """Return synthetic label for a single row based on rules."""
    try:
        fre_val = float(fre) if fre is not None and not (isinstance(fre, float) and np.isnan(fre)) else None
    except Exception:
        fre_val = None
    if (isinstance(wc, (int, float)) and wc > 1500) and (fre_val is not None and 50 <= fre_val <= 70):
        return 'High'
    if (isinstance(wc, (int, float)) and wc < 500) or (fre_val is not None and fre_val < 30):
        return 'Low'
    return 'Medium'


def load_model(path: str = 'models/quality_model.pkl'):
    """Load a joblib model if present, otherwise return None."""
    try:
        import joblib
        if os.path.exists(path):
            return joblib.load(path)
    except Exception:
        pass
    return None


def predict_quality(clf, wc: int, sentence_count: int, fre: float | None) -> str:
    """Predict quality using clf or synthetic rule fallback."""
    if clf is None:
        return synthetic_quality_label_row(wc, fre)
    X = pd.DataFrame([{'word_count': wc, 'sentence_count': sentence_count, 'flesch_reading_ease': (fre if fre is not None else 0)}])
    try:
        return clf.predict(X)[0]
    except Exception:
        return synthetic_quality_label_row(wc, fre)
