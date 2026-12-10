"""ClusterFlow distributed image processing worker.

Consumes image events from Kafka, processes them through ML embedding and perceptual
hashing, stores embeddings in Qdrant, updates PostgreSQL status, and triggers
DBSCAN clustering when all images in a job are processed.
"""
import asyncio
import json
import logging
import os
import signal
import sys
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any
from uuid import UUID

from aiokafka import AIOKafkaConsumer
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest
from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from app.config import get_settings
from app.models import Base, Image, Job
from app.storage import ImageStorage, StorageError, storage
from contracts.messages import ImageMessage
from contracts.ml import embed, perceptual_hash, image_sha256
from contracts.vector_store import QdrantVectorStore, VectorStoreError, resolve_qdrant_url, resolve_vector_store_mode

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)
logger = logging.getLogger("worker")

IMAGES_PROCESSED_TOTAL = Counter(
    "images_processed_total",
    "Total number of images processed by the worker",
)
IMAGE_LATENCY_SECONDS = Histogram(
    "image_latency_seconds",
    "Image processing latency in seconds",
    buckets=(0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0),
)
KAFKA_LAG = Histogram(
    "kafka_consumer_lag",
    "Kafka consumer lag in messages",
    buckets=(0, 1, 5, 10, 50, 100, 500, 1000),
)
CLUSTERING_DURATION = Histogram(
    "clustering_duration_seconds",
    "DBSCAN clustering duration in seconds",
    buckets=(0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0),
)
CLUSTERING_TRIGGERED = Counter(
    "clustering_triggered_total",
    "Total number of clustering runs triggered",
)
WORKER_ERRORS = Counter(
    "worker_errors_total",
    "Total number of worker errors by type",
    ["error_type"],
)

_kafka_ready = False
_shutdown_event: asyncio.Event | None = None


class MetricsHandler:
    """Simple HTTP handler for /metrics, /health, /ready endpoints."""

    def __init__(self, server_ready_ref: list[bool]):
        self._server_ready_ref = server_ready_ref

    async def handle(self, scope: dict, receive: callable, send: callable) -> None:
        path = scope.get("path", "")
        if path == "/metrics":
            payload = generate_latest()
            await send({
                "type": "http.response.start",
                "status": 200,
                "headers": [
                    (b"content-type", CONTENT_TYPE_LATEST.encode()),
                    (b"content-length", str(len(payload)).encode()),
                ],
            })
            await send({"type": "http.response.body", "body": payload})
            return

        if path == "/health":
            payload = b'{"status":"ok"}'
            await send({
                "type": "http.response.start",
                "status": 200,
                "headers": [
                    (b"content-type", b"application/json"),
                    (b"content-length", str(len(payload)).encode()),
                ],
            })
            await send({"type": "http.response.body", "body": payload})
            return

        if path == "/ready":
            ready = _kafka_ready or self._server_ready_ref[0]
            status = 200 if ready else 503
            payload = b'{"status":"ok"}' if ready else b'{"status":"not_ready"}'
            await send({
                "type": "http.response.start",
                "status": status,
                "headers": [
                    (b"content-type", b"application/json"),
                    (b"content-length", str(len(payload)).encode()),
                ],
            })
            await send({"type": "http.response.body", "body": payload})
            return

        await send({"type": "http.response.start", "status": 404, "headers": []})
        await send({"type": "http.response.body", "body": b""})


@dataclass
class ProcessingContext:
    """Shared resources for the worker lifecycle."""
    session_factory: async_sessionmaker[AsyncSession]
    vector_store: QdrantVectorStore
    image_storage: ImageStorage
    model_name: str


async def get_session_factory() -> async_sessionmaker[AsyncSession]:
    settings = get_settings()
    engine = create_async_engine(settings.database_url, echo=False, pool_pre_ping=True)
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    return async_sessionmaker(engine, expire_on_commit=False, class_=AsyncSession)


async def get_vector_store() -> QdrantVectorStore:
    mode = resolve_vector_store_mode()
    if mode == "qdrant":
        return QdrantVectorStore(url=resolve_qdrant_url())
    return QdrantVectorStore(location=":memory:")


async def process_image(
    ctx: ProcessingContext,
    job_id: UUID,
    image_id: UUID,
    minio_key: str,
) -> dict[str, Any]:
    """Process a single image: embed, hash, store embedding, update DB."""
    async with ctx.session_factory() as session:
        # Fetch image record with row lock to prevent concurrent double-processing
        result = await session.execute(
            select(Image).where(Image.image_id == image_id).with_for_update()
        )
        image = result.scalar_one_or_none()
        if image is None:
            raise ValueError(f"Image {image_id} not found in database")
        if image.status == "processed":
            logger.info("Image %s already processed, skipping", image_id)
            return {"skipped": True, "reason": "already_processed"}

        # Update status to processing
        image.status = "processing"
        await session.commit()

    # Download image from MinIO
    try:
        image_bytes = await asyncio.to_thread(ctx.image_storage.get_image, minio_key)
    except StorageError as exc:
        await update_image_failed(ctx, image_id, job_id, f"MinIO download failed: {exc}")
        raise

    # Compute embedding and perceptual hash (offload blocking ML/model-load to thread)
    try:
        embedding, phash = await asyncio.to_thread(embed, image_bytes, ctx.model_name)
    except Exception as exc:
        await update_image_failed(ctx, image_id, job_id, f"ML embedding failed: {exc}")
        raise

    # Compute SHA-256 for exact duplicate detection
    sha256 = image_sha256(image_bytes)

    # Store embedding in Qdrant
    try:
        await asyncio.to_thread(
            ctx.vector_store.store_embedding,
            image_id=str(image_id),
            job_id=str(job_id),
            embedding=embedding,
            minio_key=minio_key,
            cluster_id=None,  # Will be set after clustering
        )
    except VectorStoreError as exc:
        await update_image_failed(ctx, image_id, job_id, f"Qdrant store failed: {exc}")
        raise

    # Update image record with results and atomically increment job counter
    now = datetime.now(timezone.utc)
    async with ctx.session_factory() as session:
        result = await session.execute(
            select(Image).where(Image.image_id == image_id).with_for_update()
        )
        image = result.scalar_one_or_none()
        if image is None:
            raise ValueError(f"Image {image_id} not found after processing")
        if image.status == "processed":
            logger.info("Image %s already marked processed, skipping counter increment", image_id)
            return {"skipped": True, "reason": "already_processed"}
        image.status = "processed"
        image.phash = phash
        image.processed_at = now
        await session.execute(
            update(Job)
            .where(Job.job_id == job_id)
            .values(processed_images=Job.processed_images + 1, updated_at=now)
        )
        await session.commit()

    return {"skipped": False, "embedding": embedding, "phash": phash, "sha256": sha256}


async def update_image_failed(
    ctx: ProcessingContext,
    image_id: UUID,
    job_id: UUID,
    error: str,
) -> None:
    """Mark an image as failed in the database."""
    async with ctx.session_factory() as session:
        image = await session.get(Image, image_id)
        if image:
            image.status = "failed"
            image.error = error
            image.processed_at = datetime.now(timezone.utc)
            job = await session.get(Job, job_id)
            if job:
                job.failed_images += 1
                job.updated_at = datetime.now(timezone.utc)
                terminal_count = job.processed_images + job.failed_images
                if job.total_images > 0 and terminal_count >= job.total_images:
                    job.status = "completed" if job.processed_images else "failed"
                    job.completed_at = datetime.now(timezone.utc)
            await session.commit()
    logger.error("Image %s failed: %s", image_id, error)


async def trigger_clustering(ctx: ProcessingContext, job_id: UUID) -> dict[str, Any]:
    """Run DBSCAN clustering for all embeddings in a job and persist results."""
    start = time.perf_counter()
    default_eps = "0.03" if ctx.model_name == "mobilenet" else "0.25"
    eps = float(os.getenv("DBSCAN_EPS", default_eps))
    min_samples = int(os.getenv("DBSCAN_MIN_SAMPLES", "2"))
    try:
        result = await asyncio.to_thread(
            ctx.vector_store.cluster_job,
            job_id=str(job_id),
            eps=eps,
            min_samples=min_samples,
            metric="cosine",
            persist=True,
        )
        duration = time.perf_counter() - start
        CLUSTERING_DURATION.observe(duration)
        CLUSTERING_TRIGGERED.inc()

        # Persist cluster assignments to PostgreSQL and mark job completed
        now = datetime.now(timezone.utc)
        async with ctx.session_factory() as session:
            for item in result.get("assignments", []):
                await session.execute(
                    update(Image)
                    .where(Image.image_id == UUID(item["image_id"]))
                    .values(cluster_id=item["cluster_id"])
                )
            job = await session.get(Job, job_id)
            if job:
                job.status = "completed"
                job.updated_at = now
                job.completed_at = now
            await session.commit()

        logger.info(
            "Clustering completed for job %s: %d clusters, %d outliers, silhouette=%.4f",
            job_id,
            result["summary"].get("num_clusters", 0),
            result["summary"].get("noise_count", 0),
            result["summary"].get("silhouette_score") or -1,
        )
        return result
    except Exception as exc:
        CLUSTERING_TRIGGERED.inc()
        logger.exception("Clustering failed for job %s", job_id)
        async with ctx.session_factory() as session:
            job = await session.get(Job, job_id)
            if job:
                job.status = "failed"
                await session.commit()
        raise


async def maybe_trigger_clustering(ctx: ProcessingContext, job_id: UUID) -> None:
    """Check if all images in a job are processed and trigger clustering once."""
    should_cluster = False
    async with ctx.session_factory() as session:
        result = await session.execute(
            select(Job).where(Job.job_id == job_id).with_for_update()
        )
        job = result.scalar_one_or_none()
        if not job:
            return
        terminal_count = job.processed_images + job.failed_images
        if job.total_images > 0 and terminal_count >= job.total_images:
            if job.status == "processing":
                logger.info("All images processed for job %s, triggering clustering", job_id)
                job.status = "clustering"
                job.updated_at = datetime.now(timezone.utc)
                await session.commit()
                should_cluster = True

    if should_cluster:
        await trigger_clustering(ctx, job_id)


async def consume_loop(ctx: ProcessingContext, stop_event: asyncio.Event) -> None:
    """Main Kafka consumer loop."""
    global _kafka_ready
    settings = get_settings()
    bootstrap = os.getenv("KAFKA_BOOTSTRAP_SERVERS", "kafka:9092")
    topic = os.getenv("KAFKA_TOPIC", "images")
    group_id = os.getenv("KAFKA_GROUP_ID", "clusterflow-workers")

    while not stop_event.is_set():
        consumer = AIOKafkaConsumer(
            topic,
            bootstrap_servers=bootstrap,
            group_id=group_id,
            auto_offset_reset="earliest",
            enable_auto_commit=False,
        )
        try:
            await consumer.start()
            _kafka_ready = True
            logger.info("Worker connected to Kafka %s topic=%s group=%s", bootstrap, topic, group_id)

            while not stop_event.is_set():
                batch = await consumer.getmany(timeout_ms=1000, max_records=10)
                for tp, messages in batch.items():
                    for msg in messages:
                        started = time.perf_counter()
                        try:
                            payload = json.loads(msg.value.decode("utf-8"))
                            msg_obj = ImageMessage.model_validate(payload)
                            logger.info("Processing image_id=%s job_id=%s", msg_obj.image_id, msg_obj.job_id)

                            job_id = UUID(msg_obj.job_id)
                            image_id = UUID(msg_obj.image_id)

                            await process_image(ctx, job_id, image_id, msg_obj.minio_key)
                            await maybe_trigger_clustering(ctx, job_id)

                            elapsed = time.perf_counter() - started
                            IMAGE_LATENCY_SECONDS.observe(elapsed)
                            IMAGES_PROCESSED_TOTAL.inc()

                        except json.JSONDecodeError:
                            logger.warning("Received non-JSON message on topic %s", topic)
                            WORKER_ERRORS.labels(error_type="json_decode").inc()
                        except Exception as exc:
                            logger.exception("Failed to process message: %s", exc)
                            WORKER_ERRORS.labels(error_type="processing").inc()
                    await consumer.commit()
        except Exception as exc:
            _kafka_ready = False
            logger.warning("Kafka consumer error (%s); retrying in 5s", exc)
            await asyncio.sleep(5)
        finally:
            _kafka_ready = False
            try:
                await consumer.stop()
            except Exception:
                pass


async def run_metrics_server(port: int, ready_ref: list[bool]) -> None:
    """Run a simple ASGI metrics server."""
    from hypercorn.asyncio import serve
    from hypercorn.config import Config

    config = Config()
    config.bind = [f"0.0.0.0:{port}"]
    config.access_log_format = ""
    config.accesslog = None
    config.errorlog = None

    handler = MetricsHandler(ready_ref)

    async def app(scope: dict, receive: callable, send: callable) -> None:
        if scope["type"] == "http":
            await handler.handle(scope, receive, send)

    await serve(app, config)


async def main() -> None:
    """Entry point for the worker service."""
    global _shutdown_event
    settings = get_settings()

    # Initialize shared resources
    session_factory = await get_session_factory()
    vector_store = await get_vector_store()
    model_name = os.getenv("ML_MODEL", "clip")

    ctx = ProcessingContext(
        session_factory=session_factory,
        vector_store=vector_store,
        image_storage=storage,
        model_name=model_name,
    )

    # Ensure vector store collection exists
    vector_store.ensure_collection()

    # Metrics server
    metrics_port = int(os.getenv("METRICS_PORT", "8001"))
    ready_ref = [False]

    _shutdown_event = asyncio.Event()

    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, _shutdown_event.set)
        except NotImplementedError:
            pass

    logger.info("Starting ClusterFlow worker (model=%s)", model_name)

    try:
        await asyncio.gather(
            consume_loop(ctx, _shutdown_event),
            run_metrics_server(metrics_port, ready_ref),
        )
    except asyncio.CancelledError:
        pass
    finally:
        vector_store.close()
        logger.info("Worker stopped")


if __name__ == "__main__":
    asyncio.run(main())