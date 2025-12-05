from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import csv
import os
from typing import Dict, List, Optional, Any
from pathlib import Path

# Config: confidence threshold and NO_MATCH mode toggle
MATCH_CONFIDENCE_THRESHOLD = float(os.getenv("MATCH_CONF_THRESHOLD", "0.30"))
# When true, if confidence < threshold, API will return ingredient_id: null
MATCH_RETURN_NULL_ON_LOW = os.getenv("MATCH_RETURN_NULL_ON_LOW", "false").lower() in ("1", "true", "yes")
# If ONNX is available, this env var decides whether to prefer ONNX by default
MATCH_PREFER_ONNX = os.getenv("MATCH_PREFER_ONNX", "false").lower() in ("1", "true", "yes")
ONNX_MODEL_PATH = os.getenv("MATCH_ONNX_PATH", "models/ingredient_classifier.onnx")

# Attempt to use RapidFuzz matcher by default; fall back to the original matcher
try:
    from matcher_rapidfuzz import match_one as match_one_impl
    MATCHER_NAME = "matcher_rapidfuzz"
except Exception:
    from matcher import match_one as match_one_impl
    MATCHER_NAME = "matcher (fallback)"

# Try to import batch utils (vectorized)
try:
    from batch_utils import batch_match_raws
    HAS_BATCH_UTILS = True
except Exception:
    batch_match_raws = None
    HAS_BATCH_UTILS = False

# Try to load ONNX runtime and model if present
_have_onnx = False
_onnx_sess = None
_onnx_input_name = None
_onnx_outputs = None
if Path(ONNX_MODEL_PATH).exists():
    try:
        import onnxruntime as ort  # local import to avoid hard dependency if not used
        _onnx_sess = ort.InferenceSession(ONNX_MODEL_PATH, providers=["CPUExecutionProvider"])
        _onnx_input_name = _onnx_sess.get_inputs()[0].name
        _onnx_outputs = [o.name for o in _onnx_sess.get_outputs()]
        _have_onnx = True
    except Exception:
        _have_onnx = False

DATA_FILE = "data/ingredients_master.csv"

app = FastAPI(title=f"Ingredient Matcher ({MATCHER_NAME}{' + ONNX' if _have_onnx else ''})")

# ----------------------
# Request/Response Models
# ----------------------

class MatchRequest(BaseModel):
    raw_name: str
    # optional per-request threshold; if provided, it overrides env MATCH_CONFIDENCE_THRESHOLD
    threshold: Optional[float] = None
    # optional backend override: "onnx" or "rapidfuzz"
    backend: Optional[str] = None

class MatchResponse(BaseModel):
    ingredient_id: Optional[int] = None
    confidence: float
    low_confidence: Optional[bool] = False
    backend: Optional[str] = None  # inform which backend produced the prediction

class BatchMatchRequest(BaseModel):
    # Accept a list of items that are either strings (legacy) or objects
    items: List[Any]

class BatchMatchItem(BaseModel):
    raw_name: str
    ingredient_id: Optional[int] = None
    confidence: float
    low_confidence: Optional[bool] = False
    backend: Optional[str] = None

# For explain endpoint
class ExplainRequest(BaseModel):
    raw_name: str
    backend: Optional[str] = "rapidfuzz"
    top_k: Optional[int] = 3

# ----------------------
# Load Master Ingredient List
# ----------------------

def load_master(path: str) -> Dict[int, str]:
    master = {}
    with open(path, newline='', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for r in reader:
            master[int(r['ingredient_id'])] = r['name']
    return master

MASTER = load_master(DATA_FILE)

# ----------------------
# ONNX helper
# ----------------------

def onnx_predict_one(raw_name: str) -> (int, float):
    """
    Run ONNX model to predict ingredient id and confidence.
    Returns (ingredient_id, confidence_in_0_1).
    If ONNX model does not expose probabilities, confidence will be 1.0.
    """
    if not _have_onnx or _onnx_sess is None:
        raise RuntimeError("ONNX backend not available")

    # Prepare input – sklearn->onnx conversion expects a 2D object array of shape (N,1)
    import numpy as np
    arr = np.array([raw_name], dtype=object).reshape(-1, 1)
    fed = {_onnx_input_name: arr}
    result = _onnx_sess.run(_onnx_outputs, fed)

    # Typical skl2onnx conversion outputs: [label_array, prob_array]
    label = None
    prob = None
    if len(result) >= 1:
        # label output, possibly as shape (N,) or (N,1)
        label_arr = result[0]
        try:
            label = int(label_arr.flatten()[0])
        except Exception:
            label = int(label_arr[0])
    if len(result) >= 2:
        prob_arr = result[1]  # shape (N, n_classes)
        pred_idx = int(label)
        try:
            prob = float(prob_arr[0][pred_idx])
        except Exception:
            # fallback: pick max prob
            prob = float(max(prob_arr[0])) if len(prob_arr[0]) > 0 else None

    conf = float(prob) if prob is not None else 1.0
    return int(label), conf

# ----------------------
# Helpers for thresholds & policy (reuse existing logic)
# ----------------------

def effective_threshold(per_request_threshold: Optional[float]) -> float:
    """Return the threshold to use: per-request override if provided, else env default."""
    if per_request_threshold is not None:
        try:
            return float(per_request_threshold)
        except Exception:
            pass
    return float(MATCH_CONFIDENCE_THRESHOLD)


def is_low_confidence_with_threshold(confidence: float, threshold: float) -> bool:
    """Return True if confidence is below given threshold."""
    try:
        return float(confidence) < float(threshold)
    except Exception:
        return False


def apply_no_match_policy_with_threshold(ingredient_id: int, confidence: float, threshold: float) -> Optional[int]:
    """
    Return None if NO_MATCH policy is active and confidence < threshold,
    otherwise return the original ingredient_id.
    """
    if MATCH_RETURN_NULL_ON_LOW and is_low_confidence_with_threshold(confidence, threshold):
        return None
    return int(ingredient_id) if ingredient_id is not None else None


# ----------------------
# Routing: single & batch endpoints
# ----------------------

@app.post("/match", response_model=MatchResponse)
def match_endpoint(req: MatchRequest):
    if not req.raw_name or not req.raw_name.strip():
        raise HTTPException(status_code=400, detail="raw_name must be a non-empty string")

    # determine backend: per-request override > global preference > fallback
    backend = None
    if req.backend:
        backend = req.backend.lower()
    elif MATCH_PREFER_ONNX and _have_onnx:
        backend = "onnx"
    else:
        backend = "rapidfuzz"

    threshold = effective_threshold(req.threshold)

    if backend == "onnx":
        if not _have_onnx:
            raise HTTPException(status_code=503, detail="ONNX backend requested but model/session not available")
        ingredient_id, confidence = onnx_predict_one(req.raw_name)
    else:
        # default rapidfuzz/fallback matcher
        ingredient_id, confidence = match_one_impl(req.raw_name, MASTER)

    conf = float(confidence)
    low_flag = is_low_confidence_with_threshold(conf, threshold)
    returned_id = apply_no_match_policy_with_threshold(ingredient_id, conf, threshold)

    return MatchResponse(ingredient_id=returned_id, confidence=conf, low_confidence=low_flag, backend=backend)


@app.post("/match_batch", response_model=List[BatchMatchItem])
def match_batch(req: BatchMatchRequest):
    if not req.items:
        raise HTTPException(status_code=400, detail="items must be a non-empty list")

    out: List[BatchMatchItem] = []

    # Helper to perform a single prediction by chosen backend and threshold
    def predict_one_with_backend(raw: str, per_threshold: Optional[float], backend_choice: Optional[str]) -> BatchMatchItem:
        # choose backend for this item
        if backend_choice:
            b = backend_choice.lower()
        elif MATCH_PREFER_ONNX and _have_onnx:
            b = "onnx"
        else:
            b = "rapidfuzz"

        threshold = effective_threshold(per_threshold)

        if b == "onnx":
            if not _have_onnx:
                raise HTTPException(status_code=503, detail="ONNX backend requested but model/session not available")
            ing_id, conf = onnx_predict_one(raw)
        else:
            ing_id, conf = match_one_impl(raw, MASTER)

        conf = float(conf)
        low_flag = is_low_confidence_with_threshold(conf, threshold)
        returned_id = apply_no_match_policy_with_threshold(ing_id, conf, threshold)
        return BatchMatchItem(raw_name=raw, ingredient_id=returned_id, confidence=conf, low_confidence=low_flag, backend=b)

    # If batch utils present and input is list of simple strings -> fast path, no per-item thresholds/backends
    if HAS_BATCH_UTILS and batch_match_raws is not None and all(isinstance(it, str) for it in req.items):
        raw_results = batch_match_raws(req.items, MASTER, batch_size=64)
        for r in raw_results:
            raw = r.get("raw_name", "")
            ing = r.get("ingredient_id", None)
            conf = float(r.get("confidence", 0.0))
            threshold = effective_threshold(None)
            low_flag = is_low_confidence_with_threshold(conf, threshold)
            returned_id = apply_no_match_policy_with_threshold(ing, conf, threshold)
            # Note: these results came from batch_utils (rapidfuzz path), so backend is "rapidfuzz"
            out.append(BatchMatchItem(raw_name=raw, ingredient_id=returned_id, confidence=conf, low_confidence=low_flag, backend="rapidfuzz"))
        return out

    # Mixed items path: handle per-item dicts with optional threshold and backend
    # Build raw list for potential batch matching (if we want to use batch_utils)
    # But here we will call predict_one_with_backend per item to respect per-item backend & threshold
    for it in req.items:
        if isinstance(it, str):
            raw = it
            per_threshold = None
            per_backend = None
        elif isinstance(it, dict):
            raw = it.get("raw_name") or ""
            per_threshold = it.get("threshold")
            per_backend = it.get("backend")
        else:
            raw = str(it)
            per_threshold = None
            per_backend = None

        out.append(predict_one_with_backend(raw, per_threshold, per_backend))

    return out

# ----------------------
# Health, Version, Explain endpoints
# ----------------------

# Health endpoint
@app.get("/health")
def health():
    return {"status": "ok", "onnx_available": _have_onnx}

# Version endpoint
@app.get("/version")
def version():
    # Minimal version info — expand as needed
    return {
        "service": "ingredient-matcher",
        "matcher": MATCHER_NAME,
        "onnx": _have_onnx,
        "threshold": MATCH_CONFIDENCE_THRESHOLD
    }

# Explain endpoint: top-K RapidFuzz candidates (fast), simple ONNX explain fallback
@app.post("/explain")
def explain(req: ExplainRequest):
    raw = req.raw_name
    k = int(req.top_k or 3)
    backend = (req.backend or "rapidfuzz").lower()

    # RapidFuzz explanation path
    if backend == "rapidfuzz":
        # Try to import utilities from matcher_rapidfuzz for a fast explanation
        try:
            from matcher_rapidfuzz import normalize, _build_choice_lists, _ensure_block_index, block_candidates
            from rapidfuzz import process as _r_process, fuzz as _r_fuzz
        except Exception:
            # Fallback: try to use global match_one_impl (slower: brute force)
            choices = []
            id_by_choice = {}
            for mid, name in MASTER.items():
                n = name.lower().strip()
                choices.append(n)
                id_by_choice[n] = int(mid)
            try:
                # use rapidfuzz if present
                from rapidfuzz import process as _r_process, fuzz as _r_fuzz
                top = _r_process.extract(raw, choices, scorer=_r_fuzz.token_set_ratio, limit=k)
                results = []
                for choice, score, _ in top:
                    results.append({
                        "ingredient_id": id_by_choice.get(choice),
                        "name": choice,
                        "score": float(score) / 100.0
                    })
                return {"raw_name": raw, "backend": "rapidfuzz", "top_k": results}
            except Exception:
                # As a very last fallback, return single best via match_one_impl
                try:
                    pred_id, conf = match_one_impl(raw, MASTER)
                    return {"raw_name": raw, "backend": "rapidfuzz", "top_k": [{"ingredient_id": pred_id, "score": float(conf)}]}
                except Exception as e:
                    raise HTTPException(status_code=500, detail=f"Explain failed: {e}")

        # Use block candidates to speed up explanation when possible
        block_index = _ensure_block_index(MASTER)
        candidate_ids = block_candidates(raw, MASTER, block_index)
        choices, norm_to_id = _build_choice_lists(MASTER, candidate_ids=set(candidate_ids))
        if not choices:
            choices, norm_to_id = _build_choice_lists(MASTER)

        # Use rapidfuzz's extract (limit=k)
        top = _r_process.extract(raw, choices, scorer=_r_fuzz.token_set_ratio, limit=k, score_cutoff=0)
        results = []
        for choice, score, _ in top:
            results.append({
                "ingredient_id": norm_to_id.get(choice),
                "name": choice,
                "score": float(score) / 100.0
            })
        return {"raw_name": raw, "backend": "rapidfuzz", "top_k": results}

    # ONNX explanation path: produce predicted label and confidence (probabilities not guaranteed)
    elif backend == "onnx":
        if not _have_onnx:
            raise HTTPException(status_code=503, detail="ONNX backend not available")
        try:
            pred_id, conf = onnx_predict_one(raw)
            return {"raw_name": raw, "backend": "onnx", "top_k": [{"ingredient_id": pred_id, "score": float(conf)}]}
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"ONNX explain failed: {e}")

    else:
        raise HTTPException(status_code=400, detail="backend must be 'rapidfuzz' or 'onnx'")

