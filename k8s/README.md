# ClusterFlow Kubernetes & Observability (Member 5)

Kubernetes manifests and observability stack for deploying ClusterFlow on **Minikube**, translated from [`docker-compose.yml`](../docker-compose.yml).

## Directory layout

- `k8s/base/`: Core pipeline (`namespace`, `ConfigMap`, `Secret`, `postgres`, `minio` + `minio-init`, `qdrant`, `kafka` + PVC + `kafka-init`, `api`, `worker`).
- `k8s/dummy-worker/`: Lightweight Kafka consumer stub exposing `images_processed_total` and `image_latency_seconds` on `:8001/metrics` (used before M4 merged).
- `k8s/monitoring/`: `kafka-exporter`, `prometheus` (pod autodiscovery + cAdvisor), and `grafana` (pre-provisioned Prometheus datasource + ClusterFlow dashboard).

## Quick start on Minikube

1. Start Minikube and enable `metrics-server`:
   ```powershell
   minikube start --driver=docker --cpus=4 --memory=6144
   minikube addons enable metrics-server
   ```
2. Build the API, Streamlit UI, and Member 4 worker images (with baked MobileNetV3-Small weights) and load them into Minikube:
   ```powershell
   docker build -t clusterflow-api:dev -f api/Dockerfile .
   docker build -t clusterflow-ui:dev -f ui/Dockerfile .
   docker build -t clusterflow-worker:latest -f worker/Dockerfile .
   minikube image load clusterflow-api:dev
   minikube image load clusterflow-ui:dev
   minikube image load clusterflow-worker:latest
   ```
3. Apply the base stack and monitoring stack:
   ```powershell
   kubectl apply -f k8s/base/
   kubectl apply -f k8s/monitoring/
   kubectl -n clusterflow get pods -w
   ```
4. Access the services:
   - **Visual Clustering UI (Streamlit)**: `kubectl -n clusterflow port-forward svc/ui 8501:8501` (`http://localhost:8501`, plus port-forward `svc/minio 9000:9000` for image thumbnails)
   - **API**: `minikube -n clusterflow service api --url` (or `kubectl -n clusterflow port-forward svc/api 8000:8000`)
   - **Prometheus**: `minikube -n clusterflow service prometheus --url` (or `kubectl -n clusterflow port-forward svc/prometheus 9090:9090`)
   - **Grafana**: `minikube -n clusterflow service grafana --url` (or `kubectl -n clusterflow port-forward svc/grafana 3300:3000`, login `admin` / `admin`, dashboard **ClusterFlow Observability**)

## Scaling workers & running benchmarks

Scale worker replicas manually (the `images` topic has 8 partitions):
```powershell
kubectl -n clusterflow scale deployment/worker --replicas=1
kubectl -n clusterflow scale deployment/worker --replicas=2
kubectl -n clusterflow scale deployment/worker --replicas=4
kubectl -n clusterflow scale deployment/worker --replicas=8
```

Or run the automated 1/2/4/8-worker scaling benchmark and collect Prometheus metrics:
```powershell
python scripts/benchmark_k8s_scaling.py
```
Results are saved to `reports/member5_scaling_benchmarks.json` and analyzed in `reports/member5_infra_report.md`.
