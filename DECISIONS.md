# DECISIONS.md

## Goal
Map noisy supplier item names to a single canonical ingredient id from a master list,
returning a confidence score in [0,1]. Provide a FastAPI endpoint for single-row inference.

## Approach Summary
1. Normalization: lowercase, remove punctuation, strip size/pack tokens, synonyms.
2. Similarity Scoring: SequenceMatcher ratio + token Jaccard; combined weighted score.
3. Prediction: return top candidate and confidence (rounded to 3 decimals).

## Thresholds / Failure Modes
- We always return exactly one result per item. Low-confidence matches (<0.3) indicate possible NO_MATCH.
- Ambiguities (short names) may require blocklists, synonyms, or embeddings.

## Scaling
- Add blocking (prefix/token-set) or embeddings + ANN (FAISS) for large master lists.
