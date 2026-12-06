# ClusterFlow

Distributed image clustering pipeline. Upload an image dataset, and ClusterFlow
stores it in MinIO, computes CLIP embeddings in a Kafka-driven worker fleet,
indexes vectors in Qdrant, groups near-duplicates with DBSCAN, and serves
results (clusters + similarity search) through a FastAPI backend and a
Streamlit UI.

## Architecture

```
                ┌────────────────────────── Docker network: clusterflow ──────────────────────────┐
                │                                                                                 │
  POST /jobs    │  ┌──────────┐   publish   ┌──────────┐   consume   ┌──────────┐                 │
  POST /upload ─┼─▶│ FastAPI  ├─────────────▶│  Kafka   ├────────────▶│  Worker  │                 │
  images        │  │  (8000)  │  images topic│ (8 part.)│  N workers  │          │                 │
                │  └────┬─────┘              └──────────┘             └────┬─────┘                 │
                │       │                                                  │                       │
                │       │ store/retrieve JPEGs                download     │ embed (CLIP)          │
                │       ▼                                                    │ + perceptual hash     │
                │  ┌──────────┐        ┌────────────┐    store vectors       ▼                       │
                │  │  MinIO   │        │ PostgreSQL │◀──────────────────────┤                       │
                │  │ (9000/9001)       │  (5432)    │   update statuses     │                       │
                │  └──────────┘        └─────▲──────┘                       │                       │
                │                            │        all images done       │                       │
                │                            │        ┌─────────────────────┘                       │
                │                            │        ▼                                             │
                │                            │  ┌──────────┐  DBSCAN   ┌──────────┐                 │
                │  GET /jobs/{id}/results ◀──┼──┤  Qdrant  │◀──────────┤ clustering│                 │
                │  GET  /search (UI)         │  │ (6333)   │  cosine   │ (sklearn) │                 │
                │                            │  └──────────┘           └──────────┘                 │
                │       ┌──────────┐         ┌────────────┐        ┌──────────┐                     │
                │       │ Streamlit│◀────────┤ Prometheus │◀───────│ Grafana  │ (k8s monitoring)    │
                │       │ UI (8501)│  metrics│  (k8s)     │ scrape │  (k8s)   │                     │
                │       └──────────┘         └────────────┘        └──────────┘                     │
                └─────────────────────────────────────────────────────────────────────────────────┘
```

**Pipeline flow for one job:**

1. `POST /jobs` creates a job row; `POST /jobs/{id}/images` accepts JPEG/PNG/WebP
   uploads, re-encodes them as JPEG into MinIO at `images/{job_id}/{image_id}.jpg`,
   records rows in PostgreSQL, and publishes one Kafka message per image to the
   `images` topic (8 partitions).
2. Workers (`docker compose up --scale worker=N`) consume messages, download each
   image from MinIO, compute a normalized 512-dim CLIP embedding plus a 64-bit
   DCT perceptual hash and SHA-256, and upsert the vector into the Qdrant
   `embeddings` collection (cosine distance).
3. After each image, the worker updates PostgreSQL
   (`images.status`, `jobs.processed_images`). When every image reaches a terminal
   state, the worker flips the job to `clustering` and runs DBSCAN
   (`metric="cosine"`, `eps=0.25`, `min_samples=2`) over the job's vectors in
   Qdrant, writing `cluster_id` back to every point and image row, then marks the
   job `completed`.
4. `GET /jobs/{id}/results` returns cluster groups with presigned MinIO URLs
   (409 until the job is `completed`). The Streamlit UI shows the same plus
   cosine similarity search against Qdrant.

## Repository layout

| Path | What it is |
|---|---|
| `api/` | FastAPI backend: uploads, jobs, results, health, Prometheus metrics (`api/app/`, tests in `api/tests/`) |
| `worker/` | Kafka consumer worker: CLIP embeddings, Qdrant upserts, DBSCAN trigger, metrics on `:8001` |
| `contracts/` | Shared ML/vector/message contracts used by api and worker: `ml.py` (embed, hashes), `clustering.py` (DBSCAN + silhouette), `vector_store.py` (Qdrant), `messages.py` (Kafka message) |
| `ui/` | Streamlit results UI (`ui/app.py`) |
| `k8s/` | Member 5: Minikube manifests (`k8s/base/`), monitoring stack (`k8s/monitoring/`: Prometheus + Grafana + kafka-exporter), dummy worker for pre-M4 testing |
| `scripts/` | Sample-image generator, model & API benchmarks, bash smoke test |
| `sql/` | PostgreSQL init schema (`jobs`, `images` tables + indexes) |
| `tests/` | Unit tests for clustering, similarity, vector store, ML contracts |
| `reports/` | Member benchmark reports (JSON + markdown) |
| `sample_images/` | Generated sample JPEGs for smoke tests |
| `test_smoke.py` | Python end-to-end smoke test (job → upload → poll → results) |

## Quick start (Docker Compose)

Requires Docker Desktop. Ports: API `8000`, worker metrics `8001`, Kafka host
listener `29092`, MinIO `9000`/`9001`, Postgres `5432`, Qdrant `6333`/`6334`.

```bash
cp .env.example .env          # demo credentials, fine for local dev
docker compose up -d --build  # builds api + worker, starts all infra
docker compose ps             # wait for postgres/kafka/qdrant/minio healthy
```

Run the end-to-end smoke test (creates a job, uploads ~20 sample images, waits
for the worker, fetches results):

```bash
python scripts/make_sample_images.py   # generates sample JPEGs if missing
python test_smoke.py                   # needs a few minutes: worker loads CLIP on first run
```

Or with curl:

```bash
# 1. create a job
JOB=$(curl -s -X POST http://localhost:8000/jobs -H 'Content-Type: application/json' -d '{"name":"demo"}' | python3 -c 'import sys,json;print(json.load(sys.stdin)["job_id"])')

# 2. upload images
curl -X POST http://localhost:8000/jobs/$JOB/images -F files=@sample_images/sample_00.jpg -F files=@sample_images/sample_01.jpg

# 3. poll until completed, then fetch clusters
curl http://localhost:8000/jobs/$JOB
curl http://localhost:8000/jobs/$JOB/results
```

Scaling workers (topic has 8 partitions; don't add `container_name` to the worker service):

```bash
docker compose up -d --scale worker=4
```

**Warning:** `docker compose down` keeps data volumes; `docker compose down --volumes`
permanently deletes PostgreSQL, MinIO, and Qdrant data.

## Services and ports

| Service | Address | Notes |
|---|---|---|
| FastAPI / OpenAPI docs | http://localhost:8000 / `/docs` | Uploads, jobs, results |
| API health / ready / metrics | `/health` `/ready` `/metrics` | Prometheus metrics |
| Worker metrics / health | http://localhost:8001 `/metrics` `/health` `/ready` | `images_processed_total`, latency, clustering histograms |
| Streamlit UI | `streamlit run ui/app.py` → http://localhost:8501 | Clusters + similarity search |
| Kafka | `localhost:29092` (host) / `kafka:9092` (in-compose) | Single-node KRaft, topic `images` × 8 partitions |
| MinIO API / console | http://localhost:9000 / http://localhost:9001 | S3-compatible, bucket `images` |
| PostgreSQL | `localhost:5432` | DB `clusterflow` |
| Qdrant REST / gRPC | `localhost:6333` / `6334` | Collection `embeddings`, cosine distance |

The compose file pins archived `bitnamilegacy/minio` images (Docker Hub
availability workaround) — for local dev only.

## API reference

| Method & path | Description |
|---|---|
| `POST /jobs` | Create a job (`{"name": "..."}`) |
| `GET /jobs` | List jobs (`offset`, `limit`) |
| `GET /jobs/{job_id}` | Counts, queued images, completion % |
| `POST /jobs/{job_id}/images` | Multipart upload, field `files`; returns `image_ids` + per-file failures (207 on partial failure) |
| `GET /jobs/{job_id}/images` | List images (`offset`, `limit`, `status`) |
| `GET /jobs/{job_id}/results` | Cluster groups + presigned image URLs; `409` until `completed` |
| `POST /upload` | One-image convenience upload; creates a job if `job_id` omitted |
| `GET /images/{image_id}` | Image metadata |
| `GET /images/{image_id}/file` | Redirect to presigned MinIO download |
| `PATCH /internal/images/{image_id}/status` | Worker alternative to direct DB updates (`status`, `phash`, `cluster_id`, `error`) |
| `GET /health` / `GET /ready` | Liveness; readiness checks Postgres, MinIO, Kafka |
| `GET /metrics` | Prometheus API metrics |

Accepted inputs: JPEG, PNG, WebP, ≤ 10 MB each (`MAX_UPLOAD_SIZE_MB`).

## Kafka message contract

Topic `images`, one JSON message per stored image:

```json
{"job_id": "<uuid>", "image_id": "<uuid>", "minio_key": "images/<job_id>/<image_id>.jpg"}
```

Pydantic model: `contracts/messages.py` (`ImageMessage`, `TOPIC`).

## Database schema

`sql/init.sql` + `api/app/models.py`:

- `jobs`: `job_id, name, status, total_images, processed_images, failed_images,
  created_at, updated_at, completed_at`. Status flow: `created → processing →
  clustering → completed` (or `failed`).
- `images`: `image_id, job_id, filename, content_type, size_bytes, minio_key,
  status, phash, cluster_id, error, retries, created_at, processed_at`. Status:
  `uploaded → queued → processing → processed` (or `failed`). Indexed on
  `job_id` and `status`.

## Worker service (Member 4)

`worker/main.py` — an asyncio Kafka consumer (`aiokafka`, consumer group
`clusterflow-workers`, manual offset commit after each batch). Per image:

1. Mark `processing` in PostgreSQL.
2. Download from MinIO (`api/app/storage.ImageStorage.get_image`).
3. `contracts/ml.embed()` → CLIP ViT-B/32 normalized 512-dim vector + 64-bit
   perceptual hash; `ML_MODEL=mobilenet` swaps in MobileNetV3 (pooled to 512).
4. Upsert to Qdrant `embeddings` (point ID = deterministic UUIDv5 of `image_id`).
5. Mark `processed`, increment `jobs.processed_images`; on failure mark `failed`
   with error text and increment `failed_images`.
6. When `processed + failed == total_images`: run
   `QdrantVectorStore.cluster_job()` (DBSCAN, cosine, eps 0.25, min_samples 2;
   silhouette score reported when >1 cluster), persist `cluster_id` payloads,
   mark job `completed`.

Serves `/metrics` (`:8001`): `images_processed_total`, `image_latency_seconds`,
`kafka_consumer_lag`, `clustering_duration_seconds`, `clustering_triggered_total`,
`worker_errors_total{error_type}`.

The Docker image uses CPU-only PyTorch wheels
(`--extra-index-url https://download.pytorch.org/whl/cpu`) — ~1.9 GB vs ~4 GB
with CUDA. First processing run loads CLIP weights (~2–3 min); keep smoke-test
timeouts ≥ 300 s.

## Similarity search, clustering, UI (Member 2)

- `contracts/clustering.py`: `cluster_embeddings` (DBSCAN, cosine), `evaluate_silhouette`
  (excludes noise; `None` when undefined, e.g. single cluster),
  `summarize_clustering`, `group_by_cluster`.
- `contracts/vector_store.py`: `QdrantVectorStore` with `store_embedding`, `search`
  (optional `job_id` filter), `get_job_points` (paginated), `update_cluster_ids`,
  `cluster_job`. `VECTOR_STORE=stub` (in-memory) or `qdrant`.
- `ui/app.py` / `ui/data.py`: Streamlit UI over real API data — job list, cluster
  sizes, outliers, silhouette score, Qdrant cosine search.

```bash
streamlit run ui/app.py    # with the compose stack running
```

## Kubernetes & observability (Member 5)

`k8s/` translates the compose stack to Minikube. See [`k8s/README.md`](k8s/README.md)
for the full walkthrough. Short version:

```bash
minikube start --cpus=4 --memory=6144 && minikube addons enable metrics-server
minikube image build -t clusterflow-api:dev -f api/Dockerfile .
kubectl apply -f k8s/base/ && kubectl apply -f k8s/monitoring/
kubectl -n clusterflow get pods -w
```

NodePorts: API `30800`, Prometheus `30900`, Grafana `30300` (admin/admin).
Grafana ships a pre-provisioned ClusterFlow dashboard; kafka-exporter exposes
lag/consumer metrics. Scale with
`kubectl -n clusterflow scale deployment/worker --replicas=N`.

## Tests & benchmarks

```bash
pip install -r api/requirements.txt -r requirements-clustering.txt
python -m pytest tests api/tests -q        # unit + API tests
python scripts/make_sample_images.py
bash scripts/smoke_test.sh                 # bash e2e alternative (SMOKE_TIMEOUT_SECONDS, API_URL overridable)
python test_smoke.py                       # python e2e against localhost:8000
```

Benchmarks:

```bash
python scripts/benchmark_models.py --scenes 6 --output ml-benchmark.json   # CLIP vs MobileNet, PR/F1 on synthetic duplicates
python scripts/benchmark_api.py --base-url http://localhost:8000 --image-dir sample_images --workers 1 2 4 8 --output upload-benchmark.json
```

Results in `reports/`. Synthetic-set numbers — not production thresholds.

## Configuration

All settings live in `.env` (git-ignored; template in `.env.example`). Key
variables:

| Variable | Default | Purpose |
|---|---|---|
| `POSTGRES_*` / `DATABASE_URL` | `clusterflow` / asyncpg DSN | Postgres connection |
| `MINIO_*` | `minio:9000`, bucket `images` | Object storage; `MINIO_PUBLIC_ENDPOINT=http://localhost:9000` for presigned URLs |
| `KAFKA_BOOTSTRAP_SERVERS` / `KAFKA_TOPIC` / `KAFKA_GROUP_ID` | `kafka:9092` / `images` / `clusterflow-workers` | Kafka |
| `QDRANT_URL` / `VECTOR_STORE` | `http://qdrant:6333` / `qdrant` | Vector store (`stub` = in-memory) |
| `ML_MODEL` | `clip` | `clip` or `mobilenet` |
| `METRICS_PORT` | `8001` | Worker metrics port |
| `API_HOST` / `API_PORT` | `0.0.0.0` / `8000` | API bind |
| `MAX_UPLOAD_SIZE_MB` | `10` | Per-image upload cap |
| `CORS_ORIGINS` | `*` | Browser origins |

Credentials in `.env.example` are demo-only. Change them before sharing the
stack beyond a trusted local machine.

## Team members

| Member | Contribution |
|---|---|
| Member 1 | Backend & storage: FastAPI API, Postgres schema, MinIO storage, Kafka publishing, benchmarks |
| Member 2 | Similarity search & clustering: DBSCAN, silhouette evaluation, Qdrant vector store, Streamlit UI |
| Member 4 | Worker service: Kafka consumer, CLIP embedding pipeline, Qdrant indexing, DBSCAN trigger, worker metrics |
| Member 5 | Kubernetes & observability: Minikube manifests, Prometheus, Grafana dashboard, kafka-exporter |
