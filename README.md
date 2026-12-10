# ClusterFlow

Distributed, cloud-native image deduplication, similarity search, and clustering pipeline. Upload an image dataset and ClusterFlow stores normalized JPEGs in MinIO, distributes events over Apache Kafka, extracts 512-dimensional MobileNetV3-Small / CLIP embeddings and perceptual hashes across scalable worker pods, indexes vectors in Qdrant, automatically clusters near-duplicates with DBSCAN, and serves interactive results through FastAPI, Streamlit, Prometheus, and Grafana.

## Architecture

```
                ┌────────────────────── Kubernetes / Docker: clusterflow ──────────────────────┐
                │                                                                              │
  POST /jobs    │  ┌──────────┐   publish   ┌──────────┐   consume   ┌──────────┐              │
  POST /images ─┼─▶│ FastAPI  ├────────────▶│  Kafka   ├────────────▶│ Workers  │ (1..8 pods)  │
                │  │  (8000)  │ images (8p) │  (9092)  │             │  (8001)  │              │
                │  └────┬─────┘             └──────────┘             └────┬─────┘              │
                │       │ store JPEGs / metadata                download  │ embed (MobileNet / │
                │       ▼                                                 │ CLIP) + pHash      │
                │  ┌──────────┐        ┌────────────┐   store vectors     ▼                    │
                │  │  MinIO   │        │ PostgreSQL │◀────────────────────┤                    │
                │  │(9000/9001│        │   (5432)   │  atomic counters    │                    │
                │  └──────────┘        └─────▲──────┘  & cluster_id       │                    │
                │                            │       all images done      │                    │
                │                            │       ┌────────────────────┘                    │
                │                            │       ▼                                         │
                │                            │  ┌──────────┐  DBSCAN   ┌────────────┐          │
                │  GET /jobs/{id}/results ◀──┼──┤  Qdrant  │◀──────────┤ Clustering │          │
                │  Streamlit UI (8501)   ◀───┼──┤  (6333)  │  cosine   │ + Silh.    │          │
                │                            │  └──────────┘           └────────────┘          │
                │  ┌────────────────┐        ┌────────────┐            ┌────────────┐          │
                │  │ Kafka Exporter ├───────▶│ Prometheus ├───────────▶│  Grafana   │          │
                │  │    (9308)      │ scrape │   (9090)   │ datasource │   (3300)   │          │
                │  └────────────────┘        └────────────┘            └────────────┘          │
                └──────────────────────────────────────────────────────────────────────────────┘
```

**End-to-end flow for one job:**

1. `POST /jobs` creates a job row; `POST /jobs/{id}/images` validates JPEG/PNG/WebP uploads (≤ 10 MB), fixes EXIF rotation, normalizes to JPEG into MinIO at `images/{job_id}/{image_id}.jpg`, inserts metadata in PostgreSQL, and publishes one `{job_id, image_id, minio_key}` message per image to Kafka topic `images` (**8 partitions**).
2. Independent worker pods consume from `images` (consumer group `clusterflow-workers`), lock the image row to prevent duplicate processing, download the JPEG from MinIO, extract a 512-d L2-normalized embedding (**MobileNetV3-Small** baked into the worker image by default; **CLIP ViT-B/32** also supported) + 64-bit DCT perceptual hash (`pHash`) + SHA-256, upsert into Qdrant (`embeddings`, cosine distance), and atomically increment `jobs.processed_images` in PostgreSQL.
3. The worker that finishes the final image acquires a row lock on `jobs`, transitions `processing → clustering`, runs **DBSCAN** (`metric="cosine"`, `eps=0.03` for MobileNet / `0.25` for CLIP, `min_samples=2`), computes the **Silhouette Score**, persists `cluster_id` back to both Qdrant and PostgreSQL, and marks the job `completed`.
4. `GET /jobs/{id}/results` returns clusters + presigned MinIO URLs. The **Streamlit UI** renders grouped image grids, outliers (`-1`), Silhouette Score, interactive `eps` tuning, and Qdrant cosine similarity search.

---

## Repository layout

| Path | What it is |
|---|---|
| `api/` | FastAPI backend: uploads, jobs, results, `/health`, `/ready`, `/metrics` (`api/app/`, `api/tests/`) |
| `worker/` | Kafka consumer worker (`worker/main.py`, `worker/Dockerfile` with pre-baked MobileNetV3-Small weights, `:8001` metrics) |
| `contracts/` | Shared interfaces: `ml.py` (preprocess, MobileNet/CLIP `embed`, pHash, SHA-256), `clustering.py` (DBSCAN, Silhouette), `vector_store.py` (Qdrant), `messages.py` (Kafka schema) |
| `ui/` | Streamlit visual clustering & similarity search UI (`ui/app.py`, `ui/data.py`, `ui/Dockerfile`) |
| `k8s/` | Kubernetes (Minikube) manifests: `k8s/base/` (stack + UI), `k8s/monitoring/` (Kafka Exporter, Prometheus, Grafana), `k8s/dummy-worker/` (pre-M4 stub) |
| `scripts/` | `make_sample_images.py`, `benchmark_models.py`, `benchmark_api.py`, `benchmark_k8s_scaling.py`, `smoke_test.sh` |
| `sql/` | PostgreSQL initialization schema (`sql/init.sql`) |
| `tests/` | Unit & contract tests for ML, clustering, cosine similarity, evaluation, Qdrant, and UI helpers |
| `reports/` | Member 1 ML benchmarks (`member1_report.md`), Member 5 Kubernetes scaling & bottleneck analysis (`member5_infra_report.md`, `member5_scaling_benchmarks.json`) |
| `test_smoke.py` | End-to-end Python smoke test (create job → upload 20 images → poll → print clusters) |

---

## Final Project Setup (Kubernetes on Minikube — Recommended)

### Prerequisites
* **Docker Desktop** installed and running (Linux containers enabled).
* **kubectl** installed (bundled with Docker Desktop).
* **Minikube** installed (`v1.35+`). On Windows PowerShell, install directly if missing:
  ```powershell
  New-Item -ItemType Directory -Force -Path "$env:USERPROFILE\bin" | Out-Null
  Invoke-WebRequest -Uri "https://github.com/kubernetes/minikube/releases/latest/download/minikube-windows-amd64.exe" -OutFile "$env:USERPROFILE\bin\minikube.exe"
  $env:Path += ";$env:USERPROFILE\bin"
  ```
* **Python 3.11+** (only needed on host if running `test_smoke.py` or benchmark scripts).

### Step 1: Clone the repository and start Minikube
```powershell
git clone https://github.com/Bibisha06/cc-ml.git
cd cc-ml

minikube start --driver=docker --cpus=4 --memory=6144
minikube addons enable metrics-server
```

### Step 2: Build and load all 3 application images into Minikube
```powershell
docker build -t clusterflow-api:dev -f api/Dockerfile .
docker build -t clusterflow-ui:dev -f ui/Dockerfile .
docker build -t clusterflow-worker:latest -f worker/Dockerfile .

# Load images into Minikube
minikube image load clusterflow-api:dev
minikube image load clusterflow-ui:dev
minikube image load clusterflow-worker:latest
```
*(Tip on Windows: if `minikube image load` is slow for large images, you can stream directly into Minikube's containerd via `cmd /c "docker save clusterflow-worker:latest | docker exec -i minikube ctr -n k8s.io images import -"`.)*

### Step 3: Deploy the ClusterFlow stack and observability stack
```powershell
kubectl apply -f k8s/base/
kubectl apply -f k8s/monitoring/

# Wait until all pods are 1/1 Running (kafka-init and minio-init should be Completed)
kubectl -n clusterflow get pods -w
```

Verify readiness once pods are running:
```powershell
kubectl -n clusterflow exec deployment/api -- python -c "import urllib.request; print(urllib.request.urlopen('http://localhost:8000/ready').read().decode())"
# Expected: {"status":"ok","checks":{"postgres":"ok","minio":"ok","kafka":"ok"}}
```

### Step 4: Expose services locally (port-forwards)
Run each command in its own terminal tab (avoids ports `3000`, `3001`, and `4000`):
```powershell
kubectl -n clusterflow port-forward svc/ui 8501:8501
kubectl -n clusterflow port-forward svc/api 8000:8000
kubectl -n clusterflow port-forward svc/grafana 3300:3000
kubectl -n clusterflow port-forward svc/prometheus 9090:9090
kubectl -n clusterflow port-forward svc/minio 9000:9000 9001:9001
kubectl -n clusterflow port-forward svc/qdrant 6333:6333
```

| Service | Local URL | Credentials / Notes |
|---|---|---|
| **Visual Clustering UI (Streamlit)** | http://localhost:8501 | Grouped image thumbnails, outliers, Silhouette Score, similarity search *(keep MinIO `9000` forwarded for image thumbnails)* |
| **FastAPI / Swagger Docs** | http://localhost:8000/docs | Upload jobs, check status, fetch cluster results |
| **Grafana Dashboard** | http://localhost:3300 | `admin` / `admin` → **Dashboards → ClusterFlow → ClusterFlow Observability** |
| **Prometheus** | http://localhost:9090/targets | Verifies `api`, all `worker` replicas, `kafka-exporter`, and `cAdvisor` are `UP` |
| **MinIO Console** | http://localhost:9001 | `clusterflow` / `clusterflow-dev-secret` (`images` bucket) |
| **Qdrant Dashboard** | http://localhost:6333/dashboard | `embeddings` collection (512-d cosine vectors + payloads) |

### Step 5: Run an end-to-end visual clustering job
```powershell
python scripts/make_sample_images.py
python test_smoke.py
```
`make_sample_images.py` creates 20 images (4 distinct scenes × 3 near-duplicate variants + 8 unique outliers). With the default MobileNetV3-Small + `DBSCAN_EPS=0.03` configuration:
* All 4 scene groups cluster into **4 clusters of 3 images each**,
* All 8 unique images are labeled **outliers (`-1`)**,
* **Silhouette Score ≈ `0.7439`**.

Open **http://localhost:8501** and select the job to inspect the grouped thumbnails visually.

### Step 6: Scale workers & run the 1/2/4/8-worker scaling benchmark
Scale workers manually at any time (Prometheus autodiscovers new pods automatically):
```powershell
kubectl -n clusterflow scale deployment/worker --replicas=4
kubectl -n clusterflow get pods -l app=worker
```
Or run the automated 1, 2, 4, 8-worker Kubernetes scaling benchmark (saves raw metrics to `reports/member5_scaling_benchmarks.json`):
```powershell
python scripts/benchmark_k8s_scaling.py
```
See [reports/member5_infra_report.md](reports/member5_infra_report.md) for the recorded scaling table and bottleneck analysis.

---

## Alternative Setup: Local Docker Compose

For local development without Kubernetes:
```powershell
Copy-Item .env.example .env       # macOS/Linux: cp .env.example .env
docker compose up -d --build
docker compose ps
```
Scale workers in Compose:
```powershell
docker compose up -d --scale worker=4
```
Run the Streamlit UI locally against Compose:
```powershell
pip install -r requirements-clustering.txt
streamlit run ui/app.py
```
**Warning:** `docker compose down` preserves named volumes; `docker compose down --volumes` permanently deletes PostgreSQL, MinIO, and Qdrant data.

---

## API Reference

| Method & path | Description |
|---|---|
| `POST /jobs` | Create a job (`{"name": "..."}`) |
| `GET /jobs` | List jobs (`offset`, `limit`) |
| `GET /jobs/{job_id}` | Job counts, queued images, completion % |
| `POST /jobs/{job_id}/images` | Multipart upload (`files` field); returns `image_ids` + per-file failures |
| `GET /jobs/{job_id}/images` | List images (`offset`, `limit`, `status`) |
| `GET /jobs/{job_id}/results` | Cluster groups + presigned MinIO URLs (`409` until `completed`) |
| `POST /upload` | Single-image upload (`file` field; creates a job if `job_id` omitted) |
| `GET /images/{image_id}` | Image metadata |
| `GET /images/{image_id}/file` | Redirect to presigned MinIO download |
| `GET /health` / `GET /ready` | Liveness & readiness probes (Postgres, MinIO, Kafka) |
| `GET /metrics` | Prometheus API metrics |

---

## Configuration

Kubernetes settings live in `k8s/base/00-namespace-config.yaml` (and local Compose settings in `.env` / `.env.example`):

| Variable | Kubernetes Default | Purpose |
|---|---|---|
| `DATABASE_URL` / `POSTGRES_*` | `clusterflow` asyncpg DSN | PostgreSQL connection |
| `MINIO_ENDPOINT` / `MINIO_BUCKET` | `minio:9000` / `images` | Internal MinIO endpoint & bucket |
| `MINIO_PUBLIC_ENDPOINT` | `http://localhost:9000` | Host-accessible base URL for presigned image links |
| `KAFKA_BOOTSTRAP_SERVERS` / `KAFKA_TOPIC` / `KAFKA_GROUP_ID` | `kafka:9092` / `images` / `clusterflow-workers` | Kafka broker, 8-partition topic, consumer group |
| `QDRANT_URL` / `VECTOR_STORE` | `http://qdrant:6333` / `qdrant` | Qdrant REST URL (`qdrant` or `stub`) |
| `ML_MODEL` | `mobilenet` | `mobilenet` (pre-baked, 4.7× faster) or `clip` |
| `DBSCAN_EPS` / `DBSCAN_MIN_SAMPLES` | `0.03` / `2` | DBSCAN cosine threshold (`0.03` for MobileNet, `0.25` for CLIP) |
| `METRICS_PORT` | `8001` | Worker Prometheus & health probe port |
| `MAX_UPLOAD_SIZE_MB` | `10` | Per-image upload cap |

---

## Running Tests & Benchmarks

```powershell
pip install -r api/requirements.txt -r requirements-clustering.txt
python -m pytest tests api/tests -q

# Model comparison benchmark (CLIP vs MobileNet)
python scripts/benchmark_models.py --scenes 6 --output reports/member1_model_benchmarks.json

# Upload API load benchmark
python scripts/benchmark_api.py --base-url http://localhost:8000 --image-dir sample_images --workers 1 2 4 8 --output reports/api-benchmark.json

# Kubernetes 1/2/4/8-worker end-to-end scaling benchmark
python scripts/benchmark_k8s_scaling.py
```

---

## Team Members

| Member | Area & Deliverable |
|---|---|
| **Member 1 (Abhishree)** | Image Processing & ML: preprocessing, CLIP & MobileNet embeddings (`contracts/ml.py`), perceptual hashing, synthetic duplicate benchmarks, final report |
| **Member 2 (Srusmita)** | Similarity Search & Clustering: cosine similarity, Qdrant store (`contracts/vector_store.py`), DBSCAN & Silhouette Score (`contracts/clustering.py`), Streamlit UI (`ui/`) |
| **Member 3 (Mithali)** | Backend & Storage: FastAPI upload/job/results APIs (`api/`), MinIO storage, PostgreSQL schema (`sql/init.sql`), Kafka producer, `docker-compose.yml` |
| **Member 4 (Tanishq)** | Distributed Processing: Kafka consumer workers (`worker/`), async idempotent processing, DBSCAN trigger, worker Prometheus metrics, worker Dockerfile |
| **Member 5 (Bibisha)** | Infrastructure & Observability: Minikube Kubernetes manifests (`k8s/base/`), multi-replica worker scaling, Prometheus + Kafka Exporter + Grafana (`k8s/monitoring/`), scaling & bottleneck analysis (`reports/member5_infra_report.md`) |
