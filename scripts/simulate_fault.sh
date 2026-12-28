#!/usr/bin/env bash
# Role 4: simulate a production failure for the observability demo, then repair it.
#
#   bash scripts/simulate_fault.sh start   # iris-api (the /predict model) goes down
#   bash scripts/simulate_fault.sh stop    # bring it back
#
# While it is down, send traffic (scripts/observability_traffic.sh) and diagnose it in
# Grafana: error ratio up, "Errors by code" = prediction_service_unavailable,
# Dependencies prediction_api = DOWN, alerts PredictionApiDown and AgentErrorBudgetBurnFast.
# Argo CD's selfHeal would undo the scale-down within seconds, so automatic sync of the
# iris-api Application is paused during the fault and turned back on by "stop".
set -euo pipefail

NS=mlops
APP=iris-api
REPLICAS=2   # k8s/deployment.yaml

argo_app() { kubectl get application "$APP" -n argocd >/dev/null 2>&1; }

case "${1:-}" in
  start)
    if argo_app; then
      echo "Pausing Argo CD auto-sync of $APP (otherwise selfHeal repairs it immediately)"
      kubectl patch application "$APP" -n argocd --type merge -p '{"spec":{"syncPolicy":{"automated":null}}}'
    fi
    kubectl scale deployment "$APP" -n "$NS" --replicas=0
    kubectl rollout status deployment "$APP" -n "$NS" --timeout=60s || true
    echo
    echo "FAULT ACTIVE: iris-api has 0 pods. Now send traffic:"
    echo "  bash scripts/observability_traffic.sh <agent-url> 5"
    echo "Alerts fire after about 1-2 minutes (Prometheus -> Alerts, or the Grafana 'Firing alerts' panel)."
    ;;
  stop)
    kubectl scale deployment "$APP" -n "$NS" --replicas="$REPLICAS"
    kubectl rollout status deployment "$APP" -n "$NS" --timeout=180s
    if argo_app; then
      echo "Turning Argo CD auto-sync of $APP back on"
      kubectl patch application "$APP" -n argocd --type merge \
        -p '{"spec":{"syncPolicy":{"automated":{"prune":true,"selfHeal":true}}}}'
    fi
    echo
    echo "REPAIRED: iris-api is back. Send normal traffic; the error ratio falls and the alerts resolve."
    ;;
  *)
    echo "usage: bash scripts/simulate_fault.sh start|stop" >&2
    exit 2
    ;;
esac
