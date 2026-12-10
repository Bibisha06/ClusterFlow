# Member 5: Infrastructure & Observability Report

## Status

| Work item | Status |
|---|---|
| Minikube Kubernetes manifests (`k8s/base/`) from M3's `docker-compose.yml` | Complete & deployed |
| Multiple worker replicas with CPU/memory requests and limits (`k8s/base/06-worker.yaml`) | Complete (tested at 1, 2, 4, 8 replicas) |
| Real Member 4 worker image (`clusterflow-worker:latest`) with baked MobileNetV3-Small weights | Complete & deployed |
| Prometheus scraping for API, worker pods, Kafka Exporter, and cAdvisor | Complete (all targets `UP`) |
| Grafana dashboard for latency, throughput, Kafka lag, and resource utilization | Complete & provisioned |
| Bottleneck analysis on 1, 2, 4, 8 worker benchmark runs | Complete (`reports/member5_scaling_benchmarks.json`) |

## Architecture & Resource Allocation

Deployed on Minikube (`v1.39.0`, `--driver=docker --cpus=4 --memory=6144`, `metrics-server` enabled) in namespace `clusterflow`:

- **Backing services (`k8s/base/`)**:
  - `postgres` (`postgres:16`): `100m`/`256Mi` requests, `500m`/`512Mi` limits, PVC `2Gi`, schema initialized via `sql/init.sql`.
  - `minio` (`bitnamilegacy/minio`): `100m`/`256Mi` requests, `500m`/`512Mi` limits, PVC `5Gi`, `images` bucket created by `minio-init` Job.
  - `qdrant` (`qdrant/qdrant:v1.12.1`): `100m`/`256Mi` requests, `500m`/`512Mi` limits, PVC `2Gi`; `VECTOR_STORE=qdrant` configured in `clusterflow-config`.
  - `kafka` (`apache/kafka:3.9.0` KRaft): `250m`/`512Mi` requests, `1`/`1536Mi` limits, PVC `2Gi` at `/var/lib/kafka/data`, TCP socket readiness/liveness probes on `:9092`, `images` topic created with **8 partitions** (`kafka-init` Job).
- **Application tier**:
  - `api` (`clusterflow-api:dev`): `250m`/`256Mi` requests, `500m`/`512Mi` limits, `/health` & `/ready` probes, `/metrics` scraped on `:8000`, NodePort `30800`.
  - `worker` (`clusterflow-worker:latest`, `ML_MODEL=mobilenet`, MobileNetV3-Small weights baked into `worker/Dockerfile`): `200m`/`384Mi` requests, `1`/`1Gi` limits, `/health` & `/ready` probes, `/metrics` scraped on `:8001` via Kubernetes pod autodiscovery.
- **Observability tier (`k8s/monitoring/`)**:
  - `kafka-exporter` (`danielqsj/kafka-exporter:v1.8.0`): scrapes Kafka consumer group lag on `:9308/metrics`.
  - `prometheus` (`prom/prometheus:v2.55.1`, NodePort `30900`): pod autodiscovery (`prometheus.io/scrape=true`) for `api`, all `worker` replicas, `kafka-exporter`, plus `kubernetes-cadvisor` for container CPU/memory.
  - `grafana` (`grafana/grafana:11.3.1`, NodePort `30300`): pre-provisioned Prometheus datasource and 10-panel **ClusterFlow Observability** dashboard.

## End-to-End Integration Fixes Applied

During live Kubernetes integration with Member 4's worker, the following issues were identified and resolved:
1. **Kafka probe & persistence (`k8s/base/04-kafka.yaml`)**: Replaced the JVM-spawning `kafka-broker-api-versions.sh` exec probe (which caused timeouts and restarts under load) with a TCP socket probe on `:9092`, and added `kafka-pvc` so the 8-partition `images` topic survives pod/cluster restarts.
2. **Worker readiness & non-blocking ML (`worker/main.py`)**: Connected `/ready` to `_kafka_ready` and offloaded `embed()`, `store_embedding()`, and `cluster_job()` via `asyncio.to_thread(...)` so ML inference and model loading never block `/health`, `/ready`, `/metrics`, or Kafka heartbeats.
3. **Multi-worker concurrency safety (`worker/main.py`)**: Replaced read-modify-write `job.processed_images += 1` with an atomic SQL `UPDATE`, added row locking (`SELECT ... FOR UPDATE`) on `images` and `jobs` so redeliveries don't double-process and DBSCAN triggers exactly once, and persisted `cluster_id` back to PostgreSQL `images`.
4. **Baked model weights (`worker/Dockerfile` & `00-namespace-config.yaml`)**: Pre-baked MobileNetV3-Small weights (`9.83 MB`, M1's benchmark winner: `54.78 img/s`, `F1=0.9254`) into the worker image and set `ML_MODEL=mobilenet`, avoiding multi-minute runtime downloads and enabling 8-replica scaling within Minikube's 6 GB memory budget.

## Scaling Benchmark Results (`1, 2, 4, 8` Workers)

Measured via `python scripts/benchmark_k8s_scaling.py` (40 JPEG images per job uploaded to `api:8000`, processed end-to-end through Kafka, MinIO, MobileNetV3-Small workers, Qdrant, DBSCAN clustering, and PostgreSQL; raw measurements in `reports/member5_scaling_benchmarks.json`):

| Worker Replicas | Images Completed | Upload Time (s) | Processing + Clustering (s) | Throughput (images/s) | Worker p50 / p95 Latency (s) | Peak Kafka Lag | Peak Worker CPU (cores) | Peak Worker Memory (MiB) | Bottleneck Observed |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | 40 / 40 | 1.40 | 4.18 | 9.56 | 0.20 / 0.45 | 3 | 0.079 | 699.4 | Warm single replica; low CPU (`0.08` cores), minimal lag |
| 2 | 40 / 40 | 1.71 | 9.36 | 4.27 | 0.19 / 0.48 | 27 | 0.217 | 921.1 | Fresh pod cold PyTorch/model initialization + Kafka rebalance on a short 40-image batch |
| 4 | 40 / 40 | 2.14 | 6.17 | 6.48 | 0.19 / 1.06 | 15 | 0.388 | 1,394.3 | Faster drain than 2 replicas; p95 latency rises (`1.06 s`) as pods share 4 host vCPUs |
| 8 | 40 / 40 | 12.97 | 54.17 | 0.74 | 0.31 / 5.00 | 29 | 3.428 | 2,753.2 | **Severe host CPU saturation** (`3.43 / 4.00` vCPUs consumed by workers alone) + PyTorch thread oversubscription starving API, Kafka, and Postgres |

## Bottleneck Analysis: Where Scaling Stops and Why

1. **Primary Ceiling — Single-Node CPU Saturation & PyTorch Thread Oversubscription (breaks at 8 replicas)**:
   - Minikube is allocated **4 vCPUs and 6 GB RAM** shared across all 10+ services (`postgres`, `minio`, `qdrant`, `kafka`, `api`, `prometheus`, `grafana`, `kafka-exporter`, plus `N` workers).
   - At **8 worker replicas**, worker CPU usage jumped to **3.43 cores** (`86%` of total cluster CPU) and worker memory hit **2.75 GiB** (`~344 MiB/pod`). Because PyTorch spawns intra-op CPU threads per process by default (`OMP_NUM_THREADS` / `torch.set_num_threads`), 8 concurrent PyTorch workers caused heavy context switching and CPU throttling.
   - This starved co-located infrastructure pods: even **API upload time degraded 9.3×** (from `1.40 s` at 1 replica to `12.97 s` at 8 replicas), worker p95 latency spiked from `0.45 s` to `5.00 s`, and overall throughput collapsed to `0.74 images/s`.
   - **Mitigation**: Set `OMP_NUM_THREADS=1` / `MKL_NUM_THREADS=1` on worker containers, cap replicas to host vCPU count (2–4 workers on a 4-vCPU node), or scale horizontally across multiple Kubernetes worker nodes.

2. **Cold-Start & Rebalance Overhead on Short Batches (visible at 2–4 replicas)**:
   - On a 40-image batch (`~4–9 s`), newly scaled pods incur first-request PyTorch/model load latency and Kafka consumer group rebalancing, temporarily outweighing parallelism compared to an already-warm single replica (`9.56 img/s`). For sustained high-volume ingestion (hundreds to thousands of images with warm workers), 2–4 replicas amortize startup cost cleanly.

3. **Architectural Ceilings Beyond Single-Node Compute**:
   - **Kafka Partition Limit**: Topic `images` has **8 partitions**, imposing a hard Kafka parallelism ceiling of 8 active consumers per consumer group; replicas beyond 8 stay idle.
   - **Single-Job DB Row Contention**: All workers processing images for the same `job_id` atomically update the same `jobs` row (`processed_images = processed_images + 1`), serializing PostgreSQL row locks at high write concurrency.
