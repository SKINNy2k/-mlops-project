#!/usr/bin/env bash
# Student 4: reliability checks against the Iris API running in minikube.
#   bash scripts/reliability_test.sh            # Linux: uses http://$(minikube ip):30080
#   bash scripts/reliability_test.sh http://127.0.0.1:30080
# Tests:
#   1. smoke test (health, prediction, invalid input -> 422)
#   2. load: N sequential predictions, 0 failures allowed, p95 latency reported vs. the SLO
#   3. self-healing: delete a pod while traffic flows -> 0 failed requests, pod is replaced
#   4. zero-downtime rolling update: `rollout restart` while traffic flows -> 0 failed requests
#   5. no container restarts / OOM kills
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

NS=mlops
DEPLOY=iris-api
SELECTOR=app.kubernetes.io/name=iris-api
REQUESTS="${REQUESTS:-300}"
SLO_P95_MS="${SLO_P95_MS:-200}"
# Linux: the node IP is reachable directly. Windows/macOS (docker driver): run
#   minikube service iris-api -n mlops --url   in another terminal and pass that URL here.
URL="${1:-http://$(minikube ip):30080}"
URL="${URL%/}"
BODY=scripts/sample_request.json
FAILED_TESTS=0

pass() { echo "  PASS: $*"; }
fail() { echo "  FAIL: $*"; FAILED_TESTS=$((FAILED_TESTS + 1)); }

# Send predictions in the background until the stop file appears; count non-200 answers.
traffic_start() {
  rm -f /tmp/rel_stop /tmp/rel_codes
  ( while [ ! -f /tmp/rel_stop ]; do
      curl -s -o /dev/null -w '%{http_code}\n' --max-time 3 -X POST "$URL/predict" \
        -H 'Content-Type: application/json' -d @"$BODY" >> /tmp/rel_codes
      sleep 0.05
    done ) &
  TRAFFIC_PID=$!
}
traffic_stop() {
  touch /tmp/rel_stop; wait "$TRAFFIC_PID" 2>/dev/null
  TOTAL=$(wc -l < /tmp/rel_codes); BAD=$(grep -vc '^200$' /tmp/rel_codes || true)
}

echo "Target: $URL"
RESTARTS_BEFORE=$(kubectl -n $NS get pods -l $SELECTOR -o jsonpath='{range .items[*]}{.status.containerStatuses[0].restartCount}{"\n"}{end}' | awk '{s+=$1} END {print s+0}')

echo "[1/5] Smoke test"
# Checked in pure bash (no Python needed, so it also runs in Git Bash on Windows)
HEALTH=$(curl -fsS "$URL/health" || true)
PRED=$(curl -fsS -X POST "$URL/predict" -H 'Content-Type: application/json' -d @"$BODY" || true)
CODE=$(curl -s -o /dev/null -w '%{http_code}' -X POST "$URL/predict" \
       -H 'Content-Type: application/json' -d '{"sepal_length": -1}')
echo "  health=$HEALTH"
echo "  predict=$PRED"
echo "  invalid input -> HTTP $CODE"
if echo "$HEALTH" | grep -q '"status":"healthy"' && echo "$HEALTH" | grep -q '"model_loaded":true' \
   && echo "$PRED" | grep -q '"class_name":"setosa"' && [ "$CODE" = "422" ]; then
  pass "smoke test"
else
  fail "smoke test"
fi

echo "[2/5] Load: $REQUESTS predictions"
: > /tmp/rel_times; ERR=0
for _ in $(seq "$REQUESTS"); do
  OUT=$(curl -s -o /dev/null -w '%{http_code} %{time_total}' -X POST "$URL/predict" \
        -H 'Content-Type: application/json' -d @"$BODY")
  [ "${OUT%% *}" = "200" ] || ERR=$((ERR + 1))
  echo "${OUT##* }" >> /tmp/rel_times
done
P95_MS=$(sort -n /tmp/rel_times | awk '{a[NR]=$1} END {i=int(NR*0.95); if(i<1)i=1; printf "%d", a[i]*1000}')
P50_MS=$(sort -n /tmp/rel_times | awk '{a[NR]=$1} END {i=int(NR*0.50); if(i<1)i=1; printf "%d", a[i]*1000}')
echo "  errors=$ERR/$REQUESTS  p50=${P50_MS}ms  p95=${P95_MS}ms  (SLO p95 < ${SLO_P95_MS}ms)"
[ "$ERR" -eq 0 ] && pass "no errors under load" || fail "$ERR errors under load"
[ "$P95_MS" -lt "$SLO_P95_MS" ] && pass "p95 latency inside SLO" || fail "p95 ${P95_MS}ms breaks SLO"

echo "[3/5] Self-healing: delete one pod under traffic"
VICTIM=$(kubectl -n $NS get pods -l $SELECTOR -o jsonpath='{.items[0].metadata.name}')
traffic_start; sleep 2
kubectl -n $NS delete pod "$VICTIM" --wait=false
kubectl -n $NS rollout status deployment/$DEPLOY --timeout=120s >/dev/null
kubectl -n $NS wait --for=condition=Ready pod -l $SELECTOR --timeout=120s >/dev/null
sleep 3; traffic_stop
READY=$(kubectl -n $NS get deploy $DEPLOY -o jsonpath='{.status.readyReplicas}')
echo "  deleted=$VICTIM  requests=$TOTAL  failed=$BAD  readyReplicas=$READY"
[ "$BAD" -eq 0 ] && pass "no failed requests while a pod died" || fail "$BAD failed requests"
[ "$READY" = "2" ] && pass "pod replaced, 2/2 ready" || fail "only $READY ready"

echo "[4/5] Zero-downtime rolling update"
traffic_start; sleep 2
kubectl -n $NS rollout restart deployment/$DEPLOY >/dev/null
kubectl -n $NS rollout status deployment/$DEPLOY --timeout=180s >/dev/null
sleep 3; traffic_stop
echo "  requests=$TOTAL  failed=$BAD"
[ "$BAD" -eq 0 ] && pass "rolling update without downtime" || fail "$BAD failed requests during rollout"

echo "[5/5] Restarts and OOM kills"
RESTARTS_AFTER=$(kubectl -n $NS get pods -l $SELECTOR -o jsonpath='{range .items[*]}{.status.containerStatuses[0].restartCount}{"\n"}{end}' | awk '{s+=$1} END {print s+0}')
OOM=$(kubectl -n $NS get pods -l $SELECTOR -o jsonpath='{range .items[*]}{.status.containerStatuses[0].lastState.terminated.reason}{"\n"}{end}' | grep -c OOMKilled || true)
echo "  container restarts in current pods: ${RESTARTS_AFTER:-0} (before: ${RESTARTS_BEFORE:-0})  OOMKilled: $OOM"
[ "${RESTARTS_AFTER:-0}" -eq 0 ] && [ "$OOM" -eq 0 ] && pass "no crashes" || fail "containers restarted"
kubectl -n $NS top pods 2>/dev/null || echo "  (enable usage numbers with: minikube addons enable metrics-server)"

echo
if [ "$FAILED_TESTS" -eq 0 ]; then echo "RELIABILITY: ALL CHECKS PASSED"; else echo "RELIABILITY: $FAILED_TESTS CHECK(S) FAILED"; fi
exit "$FAILED_TESTS"
