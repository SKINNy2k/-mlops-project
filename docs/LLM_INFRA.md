# Ollama infrastructure

The dedicated `llm-infra` namespace contains one Ollama Deployment, a
ClusterIP Service and a persistent model volume. The Iris API in `mlops`
remains unchanged. Argo CD watches `llm-infra/` on `main` through
`gitops/ollama-application.yaml`. The application becomes available after
the feature is merged and the model is seeded.

## Deployment and model seeding

After team review and approval to deploy, with an existing Minikube cluster
and Argo CD available:

    kubectl apply -f gitops/ollama-application.yaml
    kubectl -n argocd get application ollama-infra
    kubectl -n llm-infra get deploy,pods,svc,pvc

The pod can run before it is Ready. Its readiness probe waits for
`qwen3:1.7b`. Seed only a new, empty model volume from an existing local
Ollama store. Do not copy over an existing store. The following example
uses WSL paths and a WSL `kubectl` configured for the intended cluster.

    python3 scripts/seed_ollama_store.py --source /mnt/c/Users/pc/.ollama/models --destination /tmp/ai381-qwen-seed --model qwen3:1.7b
    kubectl -n llm-infra get pods -l app=ollama
    POD=$(kubectl -n llm-infra get pod -l app=ollama -o jsonpath='{.items[0].metadata.name}')
    kubectl -n llm-infra exec "$POD" -- ls -la /models
    kubectl cp /tmp/ai381-qwen-seed/. "llm-infra/$POD:/models"
    kubectl -n llm-infra rollout status deployment/ollama
    kubectl -n llm-infra exec "$POD" -- /bin/ollama list

Adjust the source path to the existing model store. Confirm the pod is
Running and the volume is empty before copying. The PVC has Argo prune and
delete protection. Preserve the namespace and volume when operating the app.

## Agent connection and verification

Configure the team's agent with `OLLAMA_BASE_URL` and `OLLAMA_MODEL` from
`llm-infra/agent-config.yaml`. If it runs in another namespace, set those
values in its own Deployment through the team's GitOps review. ConfigMaps
cannot be referenced across namespaces. The agent sends `POST /api/chat`
to the Service address. No Iris API changes are needed.

From an existing agent pod with Python available, replace the placeholders:

    kubectl -n <agent-namespace> exec deployment/<agent-deployment> -- python -c 'import os,urllib.request; print(urllib.request.urlopen(os.environ["OLLAMA_BASE_URL"]+"/api/tags",timeout=10).read().decode())'

To verify a real response from that pod, send a synthetic request:

    kubectl -n <agent-namespace> exec deployment/<agent-deployment> -- python -c 'import os,json,urllib.request; data=json.dumps({"model":os.environ["OLLAMA_MODEL"],"messages":[{"role":"user","content":"Reply with OK"}],"stream":False}).encode(); req=urllib.request.Request(os.environ["OLLAMA_BASE_URL"]+"/api/chat",data=data,headers={"Content-Type":"application/json"}); print(urllib.request.urlopen(req,timeout=300).read().decode())'

For a local response check, keep this port-forward open in a second terminal:

    kubectl -n llm-infra port-forward svc/ollama 11435:11434

Then run:

    python -m scripts.llm_compare --url http://127.0.0.1:11435 --models qwen3:1.7b

Use `docs/MODEL_SELECTION.md` for the two-model comparison. No command in
the scripts pulls models. Live connectivity and model responses require an
approved deployment and an existing seeded model.
