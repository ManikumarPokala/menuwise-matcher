# matcher_rapidfuzz.py
# RapidFuzz-based matcher with graceful fallback to matcher.py when RapidFuzz not available.

import re
from typing import Tuple, Dict, List, Optional, Set

# Try to import rapidfuzz; if missing, we'll fall back to matcher.match_one at runtime.
try:
    from rapidfuzz import process, fuzz
except Exception:
    process = None
    fuzz = None

# We'll import the baseline matcher (fallback) to delegate if rapidfuzz is missing.
try:
    from matcher import match_one as baseline_match_one
except Exception:
    baseline_match_one = None

_units_re = re.compile(
    r"\b\d+(?:[\,\.]\d+)?\s*(?:x|×)?\s*(?:kg|g|mg|l|ml|litre|liter|pack|packs|pcs|piece|bottle|can|carton|box)\b",
    re.IGNORECASE,
)
_units_cross_re = re.compile(r"\b\d+(?:[\,\.]\d+)?\s*(?:x|×)\s*\d+(?:[\,\.]\d+)?(?:ml|l|g|kg)\b", re.IGNORECASE)
_units_paren_re = re.compile(r"\(.*?\b\d+(?:[\,\.]\d+)?\s*(?:ml|l|g|kg)\b.*?\)", re.IGNORECASE)
_number_re = re.compile(r"\b\d+(?:[\,\.]\d+)?\b")
_punct_re = re.compile(r"[^\w\s]")

SYNONYMS = {
    r'\btomatoes\b': 'tomato',
    r'\bgralic\b': 'garlic',
    r'\bjeera\b': 'cumin seeds',
    r'\bplain flour\b': 'all-purpose flour',
    r'\bwhite sugar\b': 'granulated sugar',
    r'\bbutter unslt\b': 'unsalted butter',
    r'\bunslt\b': 'unsalted',
    r'\bfull cream milk\b': 'whole milk',
    r'\bmilk full cream\b': 'whole milk',
    r'\bextra virgin olive oil\b': 'olive oil',
    r'\brice long grain\b': 'white rice',
}

STOP_WORDS = set(["of", "and", "the", "in", "pack", "packs", "packaging", "bag", "pcs", "piece"])

_BLOCK_INDEX_CACHE: Dict[int, Dict[str, Set[int]]] = {}
_BLOCK_PREFIX_LEN = 3
_BLOCK_MIN_CANDIDATES = 2


def normalize(text: str) -> str:
    if text is None:
        return ""
    s = text.lower()
    s = s.replace('/', ' ').replace('-', ' ')
    s = _units_paren_re.sub(' ', s)
    s = _units_cross_re.sub(' ', s)
    s = _units_re.sub(' ', s)
    s = _punct_re.sub(' ', s)
    s = _number_re.sub(' ', s)
    for pat, repl in SYNONYMS.items():
        s = re.sub(pat, repl, s)
    tokens = [t for t in s.split() if t and t not in STOP_WORDS]
    return ' '.join(tokens).strip()


def _build_choice_lists(
    master: Dict[int, str],
    candidate_ids: Optional[Set[int]] = None
) -> tuple[List[str], Dict[str, int]]:

    choices: List[str] = []
    norm_to_id: Dict[str, int] = {}
    for mid, name in master.items():
        if candidate_ids is not None and mid not in candidate_ids:
            continue
        n = normalize(name)
        if not n:
            n = name.lower().strip()
        if n not in norm_to_id:
            norm_to_id[n] = int(mid)
            choices.append(n)
    return choices, norm_to_id


def build_block_index(master: Dict[int, str]) -> Dict[str, Set[int]]:
    idx: Dict[str, Set[int]] = {}
    for ing_id, name in master.items():
        n = normalize(name)
        if not n:
            continue
        tokens = n.split()
        for tok in tokens:
            if not tok:
                continue
            prefix = tok[:_BLOCK_PREFIX_LEN]
            idx.setdefault(prefix, set()).add(int(ing_id))
    return idx


def block_candidates(raw: str, master: Dict[int, str], block_index: Dict[str, Set[int]]) -> List[int]:
    q = normalize(raw)
    if not q:
        q = (raw or "").lower().strip()
    tokens = q.split()
    candidates: Set[int] = set()
    for tok in tokens:
        if not tok:
            continue
        prefix = tok[:_BLOCK_PREFIX_LEN]
        if prefix in block_index:
            candidates |= block_index[prefix]
    if len(candidates) < _BLOCK_MIN_CANDIDATES:
        return list(master.keys())
    return list(candidates)


def _ensure_block_index(master: Dict[int, str]) -> Dict[str, Set[int]]:
    key = id(master)
    if key not in _BLOCK_INDEX_CACHE:
        _BLOCK_INDEX_CACHE[key] = build_block_index(master)
    return _BLOCK_INDEX_CACHE[key]


def match_one(raw_name: str, master: Dict[int, str]) -> Tuple[int, float]:
    # If rapidfuzz isn't installed, and we have a baseline matcher, delegate to it.
    if process is None or fuzz is None:
        if baseline_match_one is not None:
            return baseline_match_one(raw_name, master)
        else:
            raise RuntimeError("rapidfuzz is not installed and baseline matcher is unavailable.")

    q = normalize(raw_name)
    if not q:
        q = (raw_name or "").lower().strip()

    block_index = _ensure_block_index(master)
    candidate_ids = set(block_candidates(q, master, block_index))

    choices, norm_to_id = _build_choice_lists(master, candidate_ids=candidate_ids)
    if not choices:
        choices, norm_to_id = _build_choice_lists(master)

    best = process.extractOne(
        q,
        choices,
        scorer=fuzz.token_set_ratio,
        score_cutoff=0
    )

    if best is None:
        first_id = int(next(iter(master.keys())))
        return first_id, 0.0

    best_choice, score, _ = best
    ingredient_id = norm_to_id.get(best_choice, int(next(iter(master.keys()))))
    confidence = round(float(score) / 100.0, 3)
    return int(ingredient_id), confidence
