# Member 5: Infrastructure & Observability Report

## Status

| Work item | Status |
|---|---|
| Minikube Kubernetes manifests (`k8s/base/`) from M3's `docker-compose.yml` | Complete |
| Multiple worker replicas with CPU/memory requests and limits (`k8s/base/06-worker.yaml`) | Complete |
| Dummy worker stub (`k8s/dummy-worker/`) exposing `images_processed_total` & `image_latency_seconds` | Complete (ready to swap with M4 image) |
| Prometheus scraping for API, worker pods, Kafka Exporter, and cAdvisor | Complete |
| Grafana dashboard for latency, throughput, Kafka lag, and resource utilization | Complete |
| Bottleneck analysis on M1's 1/2/4/8 worker benchmark runs | Pending M4 worker & M1 benchmark execution |

## Architecture & Resource Allocation

- **Backing services** (`k8s/base/`):
  - `postgres` (`postgres:16`): `100m`/`256Mi` requests, `500m`/`512Mi` limits, initialized via `sql/init.sql`.
  - `minio` (`bitnamilegacy/minio`): `100m`/`256Mi` requests, `500m`/`512Mi` limits, `images` bucket created by `minio-init` Job.
  - `qdrant` (`qdrant/qdrant:v1.12.1`): `100m`/`256Mi` requests, `500m`/`512Mi` limits; `VECTOR_STORE=qdrant` configured in `clusterflow-config`.
  - `kafka` (`apache/kafka:3.9.0` KRaft): `250m`/`512Mi` requests, `1`/`1Gi` limits, `images` topic initialized with **8 partitions** (`kafka-init` Job).
- **Application tier**:
  - `api`: `250m`/`256Mi` requests, `500m`/`512Mi` limits, `/health` liveness & `/ready` readiness probes, `/metrics` scraped on `:8000`.
  - `worker`: `250m`/`256Mi` requests, `500m`/`512Mi` limits (bump to `1Gi`/`2Gi` for M4's ML model weights), `/metrics` scraped on `:8001` via Kubernetes pod autodiscovery.

## Bottleneck Analysis (To Be Completed After M1 Benchmarks)

Once Member 4's worker is integrated and Member 1 runs `scripts/benchmark_api.py` at `1, 2, 4, 8` worker replicas, record the observed metrics from Grafana here:

| Worker Replicas | Throughput (images/s) | Worker p95 Latency (s) | Peak Kafka Lag | Peak Worker CPU | Bottleneck Observed |
|---:|---:|---:|---:|---:|---|
| 1 | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ |
| 2 | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ |
| 4 | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ |
| 8 | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ |

### Expected Scaling Limits to Check
1. **CPU Saturation (ML Inference)**: On CPU-only nodes, CLIP/MobileNet inference is compute-bound; scaling beyond available host vCPUs (`minikube --cpus=4`) will cause CPU throttling and higher p95 latency.
2. **Kafka Partition Ceiling**: Topic `images` has `8` partitions, so scaling beyond 8 worker replicas leaves extra replicas idle.
3. **Downstream I/O**: Concurrent MinIO object fetches, PostgreSQL row updates, and Qdrant vector upserts can become the next bottleneck once worker CPU is no longer saturated.
