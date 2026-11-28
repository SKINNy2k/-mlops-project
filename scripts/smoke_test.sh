#!/usr/bin/env bash
# Smoke test for the running container. Exit code 0 = the service works.
#   bash scripts/smoke_test.sh http://localhost:8000
set -euo pipefail

BASE_URL="${1:-http://localhost:8000}"
BASE_URL="${BASE_URL%/}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

echo "Waiting for $BASE_URL/health (up to 60 seconds)..."
for i in $(seq 1 30); do
  if curl -fsS "$BASE_URL/health" -o /tmp/health.json 2>/dev/null; then break; fi
  sleep 2
  if [ "$i" -eq 30 ]; then echo "FAIL: /health did not answer"; exit 1; fi
done
echo "health:  $(cat /tmp/health.json)"

PRED="$(curl -fsS -X POST "$BASE_URL/predict" -H 'Content-Type: application/json' -d @"$HERE/sample_request.json")"
echo "predict: $PRED"

# Invalid input must be rejected with 422 (Pydantic validation)
CODE="$(curl -s -o /dev/null -w '%{http_code}' -X POST "$BASE_URL/predict" \
  -H 'Content-Type: application/json' -d '{"sepal_length": -1}')"
echo "invalid input -> HTTP $CODE"

python3 - "$PRED" "$(cat /tmp/health.json)" "$CODE" <<'PY'
import json, sys
pred, health, code = json.loads(sys.argv[1]), json.loads(sys.argv[2]), sys.argv[3]
assert health.get("status") == "healthy", "health is not healthy"
assert health.get("model_loaded") is True, "model is not loaded"
assert pred["prediction"] == 0 and pred["class_name"] == "setosa", f"unexpected prediction: {pred}"
assert code == "422", f"invalid input should give 422, got {code}"
print("PASS: smoke test ok")
PY
