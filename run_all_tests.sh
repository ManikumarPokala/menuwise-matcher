#!/usr/bin/env bash
set -euo pipefail

# ---------------------------------------------------------
# Ingredient Matching Service — Full Test / Build / Deploy
# ---------------------------------------------------------

ROOT="$(pwd)"
IMAGE_NAME="menuwise-matcher"
CONTAINER_NAME="menuwise-run"
ONNX_PATH="models/ingredient_classifier.onnx"

echo
echo "==============================================="
echo " 1) Activate venv (if available) "
echo "==============================================="
echo "If venv is already active, this step is skipped."
echo

if [ -f "./venv/bin/activate" ]; then
  # shellcheck disable=SC1091
  source ./venv/bin/activate
  echo "✔ Virtual environment activated."
else
  echo "⚠ No venv found. Skipping activation."
fi


echo
echo "==============================================="
echo " 2) Run unit tests (pytest)"
echo "==============================================="
pytest -q
echo "✔ Pytest passed."
echo


echo
echo "==============================================="
echo " 3) Run evaluation script (evaluate.py)"
echo "==============================================="
python evaluate.py
echo "✔ Evaluation complete."
echo


echo
echo "==============================================="
echo " 4) ONNX quick-check"
echo "==============================================="
if [ -f "${ONNX_PATH}" ]; then
  echo "✔ ONNX model found at: ${ONNX_PATH}"
  echo "Running onnx_infer smoke test..."
  python onnx_infer.py "Tomato" || true
else
  echo "⚠ No ONNX model found at ${ONNX_PATH}. Skipping ONNX test."
fi
echo


echo
echo "==============================================="
echo " 5) Build Docker image"
echo "==============================================="
docker build -t ${IMAGE_NAME} .
echo "✔ Docker build complete."
echo


echo
echo "==============================================="
echo " 6) Remove old container (if exists)"
echo "==============================================="
docker rm -f ${CONTAINER_NAME} 2>/dev/null || true
echo "✔ Old container removed (if any)."
echo


echo
echo "==============================================="
echo " 7) Run container (detached)"
echo "==============================================="
docker run -d --name ${CONTAINER_NAME} -p 8000:8000 ${IMAGE_NAME}
sleep 1
echo "✔ Container started."
echo
echo "Recent logs:"
docker logs --tail 100 ${CONTAINER_NAME} || true
echo


echo
echo "==============================================="
echo " 8) Smoke Tests (curl)"
echo "==============================================="

echo "→ /health"
curl -s http://127.0.0.1:8000/health || true
echo -e "\n"

echo "→ /version"
curl -s http://127.0.0.1:8000/version || true
echo -e "\n"

echo "→ POST /match"
curl -s -X POST "http://127.0.0.1:8000/match" \
  -H "Content-Type: application/json" \
  -d '{"raw_name":"TOMATOES 1kg pack"}' || true
echo -e "\n"

echo "→ POST /match_batch"
curl -s -X POST "http://127.0.0.1:8000/match_batch" \
  -H "Content-Type: application/json" \
  -d '{"items":["TOMATOES 1kg pack","jeera seeds 50 g"]}' || true
echo -e "\n"

echo "→ POST /explain (top-3)"
curl -s -X POST "http://127.0.0.1:8000/explain" \
  -H "Content-Type: application/json" \
  -d '{"raw_name":"jeera seeds 50 g","backend":"rapidfuzz","top_k":3}' || true
echo -e "\n"


echo
echo "==============================================="
echo " 9) Container logs (last 200 lines)"
echo "==============================================="
docker logs --tail 200 ${CONTAINER_NAME}
echo


echo
echo "==============================================="
echo " ✔ All tasks completed successfully"
echo "==============================================="
echo "If any step failed, scroll above for the error details."
echo
echo "Helpful next steps:"
echo " • If pytest failed → inspect tests/ directory"
echo " • If /match returned 500 → run: docker logs -f ${CONTAINER_NAME}"
echo " • If ONNX errors → ensure numpy==1.24.4 & onnx==1.14.1"
echo
