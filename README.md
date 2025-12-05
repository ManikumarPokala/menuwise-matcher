# Ingredient Matching Service  
Mapping noisy supplier item names to canonical ingredient IDs using FastAPI, RapidFuzz, and optional ONNX-based ML inference.

This project demonstrates practical ML engineering:  
clean data processing, scalable API design, robust text-matching pipelines, and model optimization for production environments.

---

## 1. Overview

Real-world supplier data is noisy (“TOMATOES 1kg pack”, “jeera seeds 50 g”, “butter unslt”).  
This service normalizes, cleans, and matches such inputs to a canonical ingredient dictionary.

The system provides:

- **FastAPI microservice** with `/match` and `/match_batch`
- **Two pluggable backends**  
  - **RapidFuzz fuzzy matcher (default)**  
  - **ONNX Runtime model inference (optional)**
- **Confidence scoring & low-confidence flagging**
- **NO_MATCH mode** for human-review workflows
- **Evaluation script** reporting Precision@1 and Coverage
- **Clean separation of data, logic, tests, and models**

Fully compatible with containerized deployment and scalable for batch pipelines.

---

## 2. Architecture

.
├── app.py # FastAPI service (match + batch match)
├── matcher.py # baseline deterministic matcher
├── matcher_rapidfuzz.py # RapidFuzz implementation
├── batch_utils.py # vectorized text pre-processing
├── evaluate.py # evaluation pipeline
├── onnx_infer.py # ONNX Runtime inference utility
├── scripts/
│ └── convert_model_to_onnx.py # trains + exports demo ONNX model
├── models/
│ └── ingredient_classifier.onnx
├── data/
│ ├── ingredients_master.csv
│ └── supplier_items.csv
├── tests/
│ ├── conftest.py
│ └── test_matcher.py
├── requirements.txt
├── Dockerfile
└── DECISIONS.md

markdown
Copy code

---

## 3. Matching Pipeline

### 3.1 Normalization  
All raw names pass through:

- lowercasing  
- punctuation removal  
- removal of units/packaging (`1kg`, `500ml`, `250 g`)  
- stopwords + domain synonyms (`jeera → cumin`, `unslt → unsalted`)  
- token reordering to ensure matcher stability  

### 3.2 Backends

#### **RapidFuzz (default)**  
- Token-set ratio scoring  
- Deterministic  
- Fast and effective for messy supplier text  

#### **ONNX Runtime (optional)**  
- TF-IDF + Logistic Regression model exported via ONNX  
- Enabled via environment variable or per request  
- Produces probabilistic confidence scores  

Each backend returns:

```json
{
  "ingredient_id": 6,
  "confidence": 0.94,
  "low_confidence": false,
  "backend": "rapidfuzz"
}
4. API Endpoints
POST /match
Single-item matching.

Request

json
Copy code
{
  "raw_name": "TOMATOES 1kg pack",
  "threshold": 0.30,
  "backend": "rapidfuzz"
}
Response

json
Copy code
{
  "ingredient_id": 1,
  "confidence": 1.0,
  "low_confidence": false,
  "backend": "rapidfuzz"
}
POST /match_batch
High-performance vectorized batch inference.

Supports strings or detailed objects:

json
Copy code
{
  "items": [
    "plain flour 1kg",
    {"raw_name":"unknown item xyz", "threshold":0.40, "backend":"rapidfuzz"}
  ]
}
5. Confidence Thresholds
Configurable via environment variables:

Variable	Description
MATCH_CONF_THRESHOLD	confidence cutoff (default: 0.30)
MATCH_RETURN_NULL_ON_LOW	if true, low-confidence → ingredient_id: null
MATCH_PREFER_ONNX	if true, ONNX backend becomes default
MATCH_ONNX_PATH	custom ONNX model path

NO_MATCH mode example:

arduino
Copy code
export MATCH_RETURN_NULL_ON_LOW=true
6. Evaluation
Run:

bash
Copy code
python evaluate.py
Outputs:

matches.csv

precision@1

coverage

backend usage summary

With the sample dataset:

makefile
Copy code
Precision@1: 1.0000  
Coverage:    1.0000  
7. Installation
Virtual environment
bash
Copy code
python3 -m venv venv
source venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
Run tests
bash
Copy code
pytest -q
Start service
bash
Copy code
uvicorn app:app --reload --port 8000
Swagger UI:
http://127.0.0.1:8000/docs

8. ONNX Model (Optional)
Train & export ONNX model:

bash
Copy code
python scripts/convert_model_to_onnx.py
Run inference:

bash
Copy code
python onnx_infer.py "Tomato"
Batch inference:

bash
Copy code
python onnx_infer.py --batch "TOMATOES 1kg pack, plain flour 1kg"
9. Docker
Build:

bash
Copy code
docker build -t ingredient-matcher .
Run:

bash
Copy code
docker run -p 8000:8000 ingredient-matcher
10. Additional Documents
See DECISIONS.md for rationale behind:

matching strategy

normalization choices

thresholds

ONNX optimization

failure modes & operational risks

11. About this Submission
This implementation reflects the expectations of a Python ML Engineer (AI/NLP Pipelines):

clean, maintainable Python

FastAPI microservices

ML inference integration (ONNX Runtime)

robust text preprocessing

fuzzy matching + deterministic fallbacks

batch optimization

dockerization

unit tests

clear documentation