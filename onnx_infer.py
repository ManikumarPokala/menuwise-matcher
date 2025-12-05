# onnx_infer.py
"""
Small script to load models/ingredient_classifier.onnx and run inference using onnxruntime.

Usage examples:
  python onnx_infer.py "Tomato"
  python onnx_infer.py --batch "Tomatoes 1kg, plain flour 1kg, unknown foo 123"
"""

import argparse
from pathlib import Path
import numpy as np
import onnxruntime as ort
import csv
from typing import List

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "ingredient_classifier.onnx"
MASTER_CSV = ROOT / "data" / "ingredients_master.csv"

def load_master_mapping():
    # Map predicted label -> canonical name for human-readable output
    label_to_name = {}
    with open(MASTER_CSV, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for r in reader:
            label_to_name[int(r["ingredient_id"])] = r["name"]
    return label_to_name

def predict_texts(texts: List[str]):
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"ONNX model not found at {MODEL_PATH}. Run scripts/convert_model_to_onnx.py first.")
    sess = ort.InferenceSession(str(MODEL_PATH), providers=["CPUExecutionProvider"])
    input_name = sess.get_inputs()[0].name
    outputs = [o.name for o in sess.get_outputs()]
    # For sklearn converter, usually the first output is label (int), second is probability vector (optional)
    # We'll read the first output (labels). If probability output exists, show it.
    label_out_name = outputs[0]
    prob_out_name = outputs[1] if len(outputs) > 1 else None

    # Prepare input: onnxruntime expects a numpy array of strings
    arr = np.array(texts, dtype=object).reshape(-1, 1)
    fed = {input_name: arr}
    result = sess.run(outputs, fed)
    labels = result[0].flatten().tolist()
    probs = None
    if prob_out_name is not None:
        probs = result[1]  # shape (N, n_classes)

    label_to_name = load_master_mapping()
    out = []
    for i, lbl in enumerate(labels):
        item = {"raw": texts[i], "pred_id": int(lbl)}
        item["pred_name"] = label_to_name.get(int(lbl), "UNKNOWN")
        if probs is not None:
            # best prob for predicted label
            prob_vec = probs[i]
            item["score"] = float(prob_vec[int(lbl)]) if int(lbl) < len(prob_vec) else None
        out.append(item)
    return out

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("text", nargs="?", help="Single text to predict")
    parser.add_argument("--batch", help="Comma-separated list of texts for batch inference")
    args = parser.parse_args()

    if args.batch:
        texts = [t.strip() for t in args.batch.split(",") if t.strip()]
    elif args.text:
        texts = [args.text]
    else:
        parser.print_help()
        return

    preds = predict_texts(texts)
    for p in preds:
        print(p)

if __name__ == "__main__":
    main()
