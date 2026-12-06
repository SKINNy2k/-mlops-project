#!/usr/bin/env bash
# Student 4: deploy the Iris API to minikube from the manifests in Git.
#   bash scripts/deploy_minikube.sh                 # Linux
#   bash scripts/deploy_minikube.sh <service-url>   # Windows/macOS, see below
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

if ! minikube status >/dev/null 2>&1; then
  echo "Starting minikube..."
  minikube start --cpus=2 --memory=4096
fi

echo "Image Git asks for: $(grep -m1 'image:' k8s/deployment.yaml | awk '{print $2}')"
kubectl apply -k k8s/
kubectl -n mlops rollout status deployment/iris-api --timeout=180s
kubectl -n mlops get deploy,pods,svc,pdb -o wide

# Linux: the NodePort answers on the minikube IP. On Windows/macOS with the docker driver the node
# is not reachable from the host: run `minikube service iris-api -n mlops --url` in another
# terminal (keep it open) and pass that URL:  bash scripts/deploy_minikube.sh http://127.0.0.1:XXXXX
URL="${1:-http://$(minikube ip):30080}"
echo "Service URL: $URL"
bash scripts/smoke_test.sh "$URL"
