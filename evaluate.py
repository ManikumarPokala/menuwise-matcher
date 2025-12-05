# evaluate.py
"""
Improved evaluation script for ingredient matching.

Outputs:
 - matches.csv (item_id, ingredient_id, confidence)
 - prints Precision@1 (when ground truth exists or via heuristic)
 - prints Coverage (fraction of items with non-null prediction)

Behavior:
 - Uses same matching backends & policies as app.py if available:
    * ONNX backend (if app exposes onnx_predict_one and MATCH_PREFER_ONNX)
    * fallback to matcher_rapidfuzz.match_one or matcher.match_one
 - Applies NO_MATCH policy (env var MATCH_RETURN_NULL_ON_LOW) and thresholding.
"""

import csv
from pathlib import Path
import os
from typing import Optional

# Paths
MASTER_FILE = "data/ingredients_master.csv"
SUPPLIER_FILE = "data/supplier_items.csv"
OUTPUT_FILE = "matches.csv"

# Try to reuse logic from app.py where possible
try:
    # import symbols from app.py (app.py must be in project root)
    from app import (
        match_one_impl,            # Rapidfuzz/fallback match function
        onnx_predict_one,         # ONNX prediction function (if available)
        MASTER,
        _have_onnx,
        MATCH_PREFER_ONNX,
        MATCH_CONFIDENCE_THRESHOLD,
        MATCH_RETURN_NULL_ON_LOW,
        effective_threshold,
        is_low_confidence_with_threshold,
        apply_no_match_policy_with_threshold,
    )
    HAVE_APP = True
except Exception:
    HAVE_APP = False

# If app.py isn't importable, fallback to local imports
if not HAVE_APP:
    try:
        from matcher_rapidfuzz import match_one as match_one_impl
    except Exception:
        from matcher import match_one as match_one_impl

    # simple local loader for MASTER
    MASTER = {}
    with open(MASTER_FILE, newline='', encoding='utf-8') as f:
        r = csv.DictReader(f)
        for row in r:
            MASTER[int(row['ingredient_id'])] = row['name']

    # define stubs used by the script
    _have_onnx = False
    MATCH_PREFER_ONNX = False
    MATCH_CONFIDENCE_THRESHOLD = float(os.getenv("MATCH_CONF_THRESHOLD", "0.30"))
    MATCH_RETURN_NULL_ON_LOW = os.getenv("MATCH_RETURN_NULL_ON_LOW", "false").lower() in ("1", "true", "yes")

    def effective_threshold(x: Optional[float]) -> float:
        return float(x) if x is not None else float(MATCH_CONFIDENCE_THRESHOLD)

    def is_low_confidence_with_threshold(confidence: float, threshold: float) -> bool:
        try:
            return float(confidence) < float(threshold)
        except Exception:
            return False

    def apply_no_match_policy_with_threshold(ingredient_id: int, confidence: float, threshold: float):
        if MATCH_RETURN_NULL_ON_LOW and is_low_confidence_with_threshold(confidence, threshold):
            return None
        return int(ingredient_id) if ingredient_id is not None else None

# Helper: run a single prediction using app logic (preferring ONNX if configured)
def predict_one(raw: str):
    """
    Returns (final_id_or_None, confidence, backend_used)
    """
    # determine backend to call
    use_onnx = MATCH_PREFER_ONNX and _have_onnx
    threshold = effective_threshold(None)

    if use_onnx:
        try:
            ing_id, conf = onnx_predict_one(raw)
            backend = "onnx"
        except Exception:
            ing_id, conf = match_one_impl(raw, MASTER)
            backend = "rapidfuzz"
    else:
        ing_id, conf = match_one_impl(raw, MASTER)
        backend = "rapidfuzz"

    conf = float(conf)
    final_id = apply_no_match_policy_with_threshold(ing_id, conf, threshold)
    low_flag = is_low_confidence_with_threshold(conf, threshold)
    return final_id, conf, low_flag, backend

def load_suppliers(path):
    rows = []
    with open(path, newline='', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for r in reader:
            item_id = r.get('item_id', '')
            raw = r.get('raw_name', '') or ''
            # optional ground truth column
            true_id = None
            if 'true_ingredient_id' in r and r['true_ingredient_id'].strip():
                try:
                    true_id = int(r['true_ingredient_id'])
                except Exception:
                    true_id = None
            rows.append({"item_id": item_id, "raw_name": raw, "true_id": true_id})
    return rows

def evaluate():
    suppliers = load_suppliers(SUPPLIER_FILE)
    total = len(suppliers)
    if total == 0:
        print("No supplier items found in", SUPPLIER_FILE)
        return

    # Prepare to write matches.csv
    out_path = Path(OUTPUT_FILE)
    with out_path.open("w", newline='', encoding='utf-8') as out_f:
        writer = csv.writer(out_f)
        writer.writerow(["item_id", "ingredient_id", "confidence"])

        correct = 0
        non_null = 0
        detailed = []

        # Build simple name->id map to heuristically infer correctness when no true_id provided
        name_to_id = {name.lower(): iid for iid, name in MASTER.items()}

        for row in suppliers:
            item_id = row["item_id"]
            raw = row["raw_name"]
            true_id = row["true_id"]

            pred_id, conf, low_flag, backend = predict_one(raw)

            # coverage
            if pred_id is not None:
                non_null += 1

            # determine correctness:
            is_correct = False
            if true_id is not None:
                is_correct = (pred_id == true_id)
            else:
                # heuristic: if canonical name substring appears in raw string, consider that correct
                raw_l = raw.lower()
                for cname, cid in name_to_id.items():
                    if cname in raw_l:
                        is_correct = (pred_id == cid)
                        if is_correct:
                            break

            if is_correct:
                correct += 1

            writer.writerow([item_id, "" if pred_id is None else pred_id, f"{conf:.6f}"])

            detailed.append({
                "item_id": item_id,
                "raw_name": raw,
                "predicted_id": pred_id,
                "confidence": conf,
                "true_id": true_id,
                "correct": is_correct,
                "backend": backend,
                "low_confidence": low_flag
            })

    precision_at_1 = correct / total
    coverage = non_null / total

    print("Evaluation finished")
    print(f"Total items: {total}")
    print(f"Precision@1: {precision_at_1:.4f} ({correct}/{total})")
    print(f"Coverage:    {coverage:.4f} ({non_null}/{total})")
    print()
    print("Sample predictions (first 10):")
    for d in detailed[:10]:
        print(d)

    return precision_at_1, coverage, detailed

if __name__ == "__main__":
    evaluate()
