import re
from difflib import SequenceMatcher
from typing import Tuple, Dict

# Improved units/quantity regexes to robustly remove size/pack tokens like:
# "1kg", "500 g", "1.5L", "2x250ml", "500ml(2pack)", "100 g"
_units_re = re.compile(
    r"\b\d+(?:[\,\.]\d+)?\s*(?:x|×)?\s*(?:kg|g|mg|l|ml|litre|liter|pack|packs|pcs|piece|bottle|can|carton|box)\b",
    re.IGNORECASE,
)
# Also remove patterns like "2x250ml" or "250mlx2" and parentheses sizes
_units_cross_re = re.compile(r"\b\d+(?:[\,\.]\d+)?\s*(?:x|×)\s*\d+(?:[\,\.]\d+)?(?:ml|l|g|kg)\b", re.IGNORECASE)
_units_paren_re = re.compile(r"\(.*?\b\d+(?:[\,\.]\d+)?\s*(?:ml|l|g|kg)\b.*?\)", re.IGNORECASE)
# Remove standalone numeric tokens (quantities) after removing flavored unit tokens
_number_re = re.compile(r"\b\d+(?:[\,\.]\d+)?\b")
_punct_re = re.compile(r"[^\w\s]")

# Domain-specific synonym corrections / common misspellings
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


def normalize(text: str) -> str:
    """Lowercase, remove punctuation, strip size/unit info and apply synonyms.

    This function aggressively removes quantity and packaging tokens (e.g. "1kg",
    "500ml", "2x250ml", "(500 g)") and then applies domain synonym replacements.
    It also removes standalone numbers to avoid problems when code treats tokens as
    numeric literals accidentally during later processing.
    """
    if text is None:
        return ""
    s = text.lower()
    # replace common separators with spaces
    s = s.replace('/', ' ').replace('-', ' ')
    # remove parenthesized size info first
    s = _units_paren_re.sub(' ', s)
    # remove cross-products like 2x250ml
    s = _units_cross_re.sub(' ', s)
    # remove unit tokens like "500ml" and "1 kg" etc.
    s = _units_re.sub(' ', s)
    # remove stray punctuation
    s = _punct_re.sub(' ', s)
    # remove standalone numbers
    s = _number_re.sub(' ', s)

    # apply synonyms AFTER removing numbers/units
    for pat, repl in SYNONYMS.items():
        s = re.sub(pat, repl, s)

    # remove extra whitespace and stop words
    tokens = [t for t in s.split() if t and t not in STOP_WORDS]
    return ' '.join(tokens).strip()


def _seq_ratio(a: str, b: str) -> float:
    return SequenceMatcher(None, a, b).ratio() if a and b else 0.0


def _jaccard(a: str, b: str) -> float:
    ta = set(a.split())
    tb = set(b.split())
    if not ta and not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


def match_one(raw_name: str, master: Dict[int, str]) -> Tuple[int, float]:
    """
    Return (best_ingredient_id, confidence) for a single raw_name.
    - master: dict mapping ingredient_id -> canonical name
    - confidence in range [0,1]

    Notes:
    - This always returns exactly one best candidate (requirement).
    - Confidence is a weighted combination of sequence similarity and token overlap.
    """
    n = normalize(raw_name)
    best_id = None
    best_score = -1.0
    for mid, name in master.items():
        n2 = normalize(name)
        seq = _seq_ratio(n, n2)
        jac = _jaccard(n, n2)
        # combine sequential similarity + token overlap
        score = 0.6 * seq + 0.4 * jac
        if score > best_score:
            best_score = score
            best_id = mid
    # safety: clamp
    if best_score < 0:
        best_score = 0.0
    # round to 3 decimals
    return int(best_id), float(round(best_score, 3))
