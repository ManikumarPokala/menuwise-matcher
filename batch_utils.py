# batch_utils.py
"""
Batch utilities for matching supplier items to canonical ingredients.

- Vectorizes normalization using pandas for the input list.
- Reuses RapidFuzz choice lists (if available) to avoid rebuilding per-query.
- Falls back to per-item matching if RapidFuzz isn't available.
"""

from typing import List, Dict, Any, Tuple
import math

# Try to use pandas for faster vectorized text ops; fall back if missing
try:
    import pandas as pd
except Exception:
    pd = None

# Prefer RapidFuzz pipeline if available
try:
    # matcher_rapidfuzz exposes normalize and _build_choice_lists and uses rapidfuzz
    from matcher_rapidfuzz import normalize as rf_normalize, _build_choice_lists
    from rapidfuzz import process, fuzz  # type: ignore
    HAS_RAPIDFUZZ = True
except Exception:
    rf_normalize = None
    _build_choice_lists = None
    process = None
    fuzz = None
    HAS_RAPIDFUZZ = False

# Always import fallback normalize and match_one
from matcher import normalize as base_normalize, match_one as base_match_one


def _normalize_list(raws: List[str]) -> List[str]:
    """Normalize list of strings using pandas (if available) or list comprehension."""
    if pd is not None:
        # vectorize using pandas Series.apply -> uses matcher.normalize which may be pythonic,
        # but pandas gives small overhead advantage for larger batches.
        s = pd.Series(raws, dtype="object").fillna("").astype(str)
        # Use the best available normalize function
        if rf_normalize is not None:
            return s.apply(lambda x: rf_normalize(x)).tolist()
        else:
            return s.apply(lambda x: base_normalize(x)).tolist()
    else:
        # simple list comprehension fallback
        if rf_normalize is not None:
            return [rf_normalize(x) for x in raws]
        else:
            return [base_normalize(x) for x in raws]


def batch_match_raws(raws: List[str], master: Dict[int, str], batch_size: int = 64) -> List[Dict[str, Any]]:
    """
    Match a list of raw strings to canonical ingredient ids in batches.

    Returns list of dicts: {"raw_name": raw, "ingredient_id": int, "confidence": float}

    batch_size controls how many items to process at once (useful to avoid memory spikes).
    """
    # Defensive
    if not raws:
        return []

    results: List[Dict[str, Any]] = []

    # If RapidFuzz is available, build the choice list once and reuse
    if HAS_RAPIDFUZZ and _build_choice_lists is not None:
        choices, norm_to_id = _build_choice_lists(master)

        # Process in chunks
        n = len(raws)
        for i in range(0, n, batch_size):
            chunk = raws[i : i + batch_size]
            norms = _normalize_list(chunk)
            for raw, q in zip(chunk, norms):
                q_query = q if q else (raw or "").lower().strip()
                best = process.extractOne(q_query, choices, scorer=fuzz.token_set_ratio, score_cutoff=0)
                if best is None:
                    # fallback: choose first master id with zero confidence
                    first_id = int(next(iter(master.keys())))
                    results.append({"raw_name": raw, "ingredient_id": first_id, "confidence": 0.0})
                else:
                    best_choice, score, _ = best
                    ingredient_id = norm_to_id.get(best_choice, int(next(iter(master.keys()))))
                    confidence = round(float(score) / 100.0, 3)
                    results.append({"raw_name": raw, "ingredient_id": int(ingredient_id), "confidence": confidence})
        return results

    # Fallback: no RapidFuzz -> use existing base_match_one per item, but still normalize in batches
    # This avoids repeated normalization cost even if matching is per-item.
    norms = _normalize_list(raws)
    # iterate in chunks to control memory
    n = len(raws)
    for i in range(0, n, batch_size):
        chunk_raws = raws[i : i + batch_size]
        chunk_norms = norms[i : i + batch_size]
        for raw, _ in zip(chunk_raws, chunk_norms):
            ing_id, conf = base_match_one(raw, master)
            results.append({"raw_name": raw, "ingredient_id": int(ing_id), "confidence": float(conf)})
    return results
