# ClusterFlow Kubernetes & Observability (Member 5)

Kubernetes manifests and observability stack for deploying ClusterFlow on **Minikube**, translated from [`docker-compose.yml`](../docker-compose.yml).

## Directory layout

- `k8s/base/`: Core pipeline (`namespace`, `ConfigMap`, `Secret`, `postgres`, `minio` + `minio-init`, `qdrant`, `kafka` + `kafka-init`, `api`, `worker`).
- `k8s/dummy-worker/`: Lightweight Kafka consumer stub exposing `images_processed_total` and `image_latency_seconds` on `:8001/metrics` so M5 can test scraping, Kafka lag, and scaling before M4's real worker image is ready.
- `k8s/monitoring/`: `kafka-exporter`, `prometheus` (pod autodiscovery + cAdvisor), and `grafana` (pre-provisioned Prometheus datasource + ClusterFlow dashboard).

## Quick start on Minikube

1. Start Minikube and enable metrics-server:
   ```powershell
   minikube start --cpus=4 --memory=6144
   minikube addons enable metrics-server
   ```
2. Build the API and dummy worker images into Minikube:
   ```powershell
   minikube image build -t clusterflow-api:dev -f api/Dockerfile .
   minikube image build -t clusterflow-worker:stub -f k8s/dummy-worker/Dockerfile k8s/dummy-worker
   ```
3. Apply the base stack and monitoring stack:
   ```powershell
   kubectl apply -f k8s/base/
   kubectl apply -f k8s/monitoring/
   kubectl -n clusterflow get pods -w
   ```
4. Access the services:
   - **API**: `minikube -n clusterflow service api --url` (NodePort `30800`)
   - **Prometheus**: `minikube -n clusterflow service prometheus --url` (NodePort `30900`)
   - **Grafana**: `minikube -n clusterflow service grafana --url` (NodePort `30300`, login `admin` / `admin`)

## Scaling workers & swapping in Member 4's image

Scale worker replicas for benchmark runs (the `images` topic has 8 partitions):
```powershell
kubectl -n clusterflow scale deployment/worker --replicas=1
kubectl -n clusterflow scale deployment/worker --replicas=2
kubectl -n clusterflow scale deployment/worker --replicas=4
kubectl -n clusterflow scale deployment/worker --replicas=8
```

When Member 4's worker image is ready:
1. Build/load M4's image into Minikube (e.g. `clusterflow-worker:latest`).
2. Update `k8s/base/06-worker.yaml` (or run `kubectl -n clusterflow set image deployment/worker worker=clusterflow-worker:latest`).
3. Increase worker memory `requests`/`limits` (e.g. `1Gi`/`2Gi`) in `k8s/base/06-worker.yaml` if ML model weights are baked into the image.
