"""Feature extraction helpers for the Streamlit app."""
from typing import List, Tuple
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
import json
import nltk
import textstat


def compute_basic_text_features(text: str) -> dict:
    """Return basic features: word_count, sentence_count, flesch_reading_ease."""
    if not isinstance(text, str) or not text.strip():
        return {'word_count': 0, 'sentence_count': 0, 'flesch_reading_ease': None}
    wc = len(text.split())
    try:
        sc = len(nltk.sent_tokenize(text))
    except Exception:
        sc = 0
    try:
        fre = textstat.flesch_reading_ease(text)
    except Exception:
        fre = None
    return {'word_count': wc, 'sentence_count': sc, 'flesch_reading_ease': fre}


def build_tfidf(corpus: List[str], max_features: int = 100) -> Tuple[TfidfVectorizer, np.ndarray]:
    """Train a TF-IDF vectorizer on the given corpus and return vectorizer and matrix."""
    vect = TfidfVectorizer(max_features=max_features, stop_words='english')
    mat = vect.fit_transform(corpus)
    return vect, mat


def parse_embeddings_column(df: pd.DataFrame) -> np.ndarray | None:
    """Parse embeddings stored as JSON strings in a DataFrame column named 'embeddings'."""
    if 'embeddings' not in df.columns or not df['embeddings'].notna().any():
        return None
    emb_list = df['embeddings'].fillna('[]').apply(lambda s: json.loads(s) if isinstance(s, str) and s.strip() else []).tolist()
    max_len = max((len(e) for e in emb_list), default=0)
    if max_len == 0:
        return None
    return np.array([np.array(e + [0]*(max_len - len(e))) for e in emb_list])
