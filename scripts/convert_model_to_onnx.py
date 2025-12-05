# scripts/convert_model_to_onnx.py
"""
Train a tiny TF-IDF + LogisticRegression classifier on data/ingredients_master.csv
and export it to ONNX format at models/ingredient_classifier.onnx.

This is a demo pipeline (toy) to show how to convert a scikit-learn pipeline to ONNX.
The classifier predicts ingredient_id from the canonical name strings.
"""

import os
from pathlib import Path
import csv

import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

# skl2onnx
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import StringTensorType

ROOT = Path(__file__).resolve().parents[1]
DATA_FILE = ROOT / "data" / "ingredients_master.csv"
OUT_DIR = ROOT / "models"
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_PATH = OUT_DIR / "ingredient_classifier.onnx"

def load_master(path):
    names = []
    labels = []
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for r in reader:
            names.append(r["name"])
            labels.append(int(r["ingredient_id"]))
    return names, labels

def train_and_export():
    X, y = load_master(DATA_FILE)
    # Very small dataset: use a simple TF-IDF + LogisticRegression pipeline
    pipe = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1,2), min_df=1)),
        ("clf", LogisticRegression(max_iter=1000, solver="liblinear", multi_class="auto"))
    ])
    pipe.fit(X, y)
    # Convert to ONNX. Specify a string input
    initial_type = [("input", StringTensorType([None, 1]))]
    onnx_model = convert_sklearn(pipe, initial_types=initial_type)
    with open(OUT_PATH, "wb") as f:
        f.write(onnx_model.SerializeToString())
    print(f"Wrote ONNX model to: {OUT_PATH}")

if __name__ == "__main__":
    train_and_export()
