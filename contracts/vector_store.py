"""Qdrant vector-store contract for storing, searching, and clustering image embeddings."""

from __future__ import annotations

import math
import os
import uuid
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

import httpx
from qdrant_client import QdrantClient, models
from qdrant_client.http.exceptions import UnexpectedResponse

COLLECTION_NAME = "embeddings"
VECTOR_SIZE = 512
DEFAULT_HOST_QDRANT_URL = "http://localhost:6333"
DEFAULT_DOCKER_QDRANT_URL = "http://qdrant:6333"
_POINT_ID_NAMESPACE = uuid.uuid5(uuid.NAMESPACE_DNS, "clusterflow.embeddings.image_id")


class VectorStoreError(RuntimeError):
    """Raised when the Qdrant vector store cannot complete an operation."""


def resolve_vector_store_mode() -> str:
    """Return configured vector-store mode ('stub' or 'qdrant')."""
    mode = os.getenv("VECTOR_STORE", "stub").strip().lower()
    if mode not in {"stub", "qdrant"}:
        raise ValueError("VECTOR_STORE must be either 'stub' or 'qdrant'")
    return mode


def resolve_qdrant_url() -> str:
    """Return the explicit Qdrant URL from QDRANT_URL or host default http://localhost:6333."""
    configured = os.getenv("QDRANT_URL", "").strip()
    return configured or DEFAULT_HOST_QDRANT_URL


def to_point_id(image_id: str) -> str:
    """Map an image_id to a valid, deterministic Qdrant UUID point ID.

    Valid UUID strings are preserved in canonical hyphenated UUID form; any other
    non-empty string is mapped deterministically with UUIDv5 while the original
    ``image_id`` remains preserved verbatim in the point payload.
    """
    _validate_non_empty_str(image_id, name="image_id")
    try:
        return str(uuid.UUID(image_id))
    except ValueError:
        return str(uuid.uuid5(_POINT_ID_NAMESPACE, image_id))


def _validate_non_empty_str(value: Any, *, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value


def _validate_cluster_id(cluster_id: Any) -> int | None:
    if cluster_id is None:
        return None
    if isinstance(cluster_id, bool) or not isinstance(cluster_id, int):
        raise ValueError("cluster_id must be an integer or None")
    if cluster_id < -1:
        raise ValueError("cluster_id must be >= -1")
    return int(cluster_id)


def _validate_embedding(embedding: Sequence[float], expected_size: int) -> list[float]:
    if isinstance(embedding, (str, bytes, dict)):
        raise ValueError("embedding must be a sequence of numbers")
    try:
        values = list(embedding)
    except TypeError as exc:
        raise ValueError("embedding must be a sequence of numbers") from exc
    if not values:
        raise ValueError("embedding must not be empty")
    if len(values) != expected_size:
        raise ValueError(
            f"embedding dimension mismatch: expected {expected_size}, got {len(values)}"
        )
    normalized: list[float] = []
    for idx, item in enumerate(values):
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            # Also support numpy scalar numbers without adding a hard numpy import dependency.
            try:
                if isinstance(item, bool):
                    raise TypeError
                num = float(item)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"embedding[{idx}] must be a real finite number"
                ) from exc
        else:
            num = float(item)
        if not math.isfinite(num):
            raise ValueError(f"embedding[{idx}] must be finite (no NaN or Inf)")
        normalized.append(num)
    return normalized


def _validate_positive_int(value: Any, *, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be an integer >= 1")
    return int(value)


def _job_filter(job_id: str) -> models.Filter:
    return models.Filter(
        must=[
            models.FieldCondition(
                key="job_id",
                match=models.MatchValue(value=job_id),
            )
        ]
    )


class QdrantVectorStore:
    """Explicit, lazy-connecting Qdrant wrapper preserving ClusterFlow payload contracts."""

    def __init__(
        self,
        *,
        url: str | None = None,
        location: str | None = None,
        collection_name: str = COLLECTION_NAME,
        vector_size: int = VECTOR_SIZE,
        timeout: float = 10.0,
        client: QdrantClient | None = None,
    ) -> None:
        if url is not None and location is not None:
            raise ValueError("Specify either 'url' or 'location', not both")
        _validate_non_empty_str(collection_name, name="collection_name")
        _validate_positive_int(vector_size, name="vector_size")
        self.url = url
        self.location = location if (url is None and location is not None) else None
        if url is None and location is None and client is None:
            self.location = ":memory:"
        self.collection_name = collection_name
        self.vector_size = vector_size
        self.timeout = timeout
        self._client = client
        self._collection_ready = False

    @classmethod
    def from_env(cls, **kwargs: Any) -> "QdrantVectorStore":
        """Create a store from VECTOR_STORE ('stub' or 'qdrant') and QDRANT_URL."""
        mode = resolve_vector_store_mode()
        if mode == "qdrant":
            return cls(url=resolve_qdrant_url(), **kwargs)
        return cls(location=":memory:", **kwargs)

    @property
    def client(self) -> QdrantClient:
        """Lazily initialize the underlying QdrantClient without connecting at import time."""
        if self._client is None:
            if self.url is not None:
                self._client = QdrantClient(url=self.url, timeout=self.timeout)
            else:
                self._client = QdrantClient(location=self.location or ":memory:")
        return self._client

    def ensure_collection(self) -> None:
        """Safely create the embeddings collection if absent without destructive recreation."""
        if self._collection_ready:
            return
        try:
            exists = self.client.collection_exists(self.collection_name)
            if not exists:
                try:
                    self.client.create_collection(
                        collection_name=self.collection_name,
                        vectors_config=models.VectorParams(
                            size=self.vector_size,
                            distance=models.Distance.COSINE,
                        ),
                    )
                except UnexpectedResponse as exc:
                    if exc.status_code != 409:
                        raise
                if self.url is not None:
                    try:
                        self.client.create_payload_index(
                            collection_name=self.collection_name,
                            field_name="job_id",
                            field_schema=models.PayloadSchemaType.KEYWORD,
                        )
                    except (UnexpectedResponse, ValueError):
                        pass
            self._collection_ready = True
        except (UnexpectedResponse, httpx.HTTPError, OSError) as exc:
            raise VectorStoreError(f"Qdrant collection initialization failed: {exc}") from exc

    def store_embedding(
        self,
        image_id: str,
        job_id: str,
        embedding: Sequence[float],
        minio_key: str,
        cluster_id: int | None = None,
    ) -> str:
        """Validate and upsert a single image embedding, returning its Qdrant point ID."""
        _validate_non_empty_str(image_id, name="image_id")
        _validate_non_empty_str(job_id, name="job_id")
        _validate_non_empty_str(minio_key, name="minio_key")
        validated_cluster_id = _validate_cluster_id(cluster_id)
        vector = _validate_embedding(embedding, self.vector_size)
        point_id = to_point_id(image_id)

        self.ensure_collection()
        try:
            self.client.upsert(
                collection_name=self.collection_name,
                points=[
                    models.PointStruct(
                        id=point_id,
                        vector=vector,
                        payload={
                            "image_id": image_id,
                            "job_id": job_id,
                            "cluster_id": validated_cluster_id,
                            "minio_key": minio_key,
                        },
                    )
                ],
            )
        except (UnexpectedResponse, httpx.HTTPError, OSError) as exc:
            raise VectorStoreError(f"Qdrant upsert failed: {exc}") from exc
        return point_id

    def search(
        self,
        embedding: Sequence[float],
        top_k: int = 5,
        *,
        job_id: str | None = None,
        score_threshold: float | None = None,
    ) -> list[dict[str, object]]:
        """Search for the top-k most similar embeddings, optionally scoped to job_id."""
        vector = _validate_embedding(embedding, self.vector_size)
        limit = _validate_positive_int(top_k, name="top_k")
        query_filter = None
        if job_id is not None:
            _validate_non_empty_str(job_id, name="job_id")
            query_filter = _job_filter(job_id)
        if score_threshold is not None:
            if isinstance(score_threshold, bool) or not isinstance(score_threshold, (int, float)):
                raise ValueError("score_threshold must be a finite float or None")
            if not math.isfinite(score_threshold):
                raise ValueError("score_threshold must be finite")

        self.ensure_collection()
        try:
            response = self.client.query_points(
                collection_name=self.collection_name,
                query=vector,
                query_filter=query_filter,
                limit=limit,
                with_payload=True,
                score_threshold=score_threshold,
            )
        except (UnexpectedResponse, httpx.HTTPError, OSError) as exc:
            raise VectorStoreError(f"Qdrant search failed: {exc}") from exc

        return [
            {"score": float(point.score), **(point.payload or {})}
            for point in response.points
        ]

    def get_job_points(
        self,
        job_id: str,
        *,
        page_size: int = 256,
        with_vectors: bool = False,
    ) -> list[dict[str, object]]:
        """Retrieve all stored points for a job using cursor pagination."""
        _validate_non_empty_str(job_id, name="job_id")
        limit = _validate_positive_int(page_size, name="page_size")

        self.ensure_collection()
        results: list[dict[str, object]] = []
        offset: Any = None
        try:
            while True:
                points, next_offset = self.client.scroll(
                    collection_name=self.collection_name,
                    scroll_filter=_job_filter(job_id),
                    with_payload=True,
                    with_vectors=with_vectors,
                    limit=limit,
                    offset=offset,
                )
                for point in points:
                    record: dict[str, object] = dict(point.payload or {})
                    if with_vectors:
                        record["vector"] = (
                            [float(v) for v in point.vector]
                            if isinstance(point.vector, Sequence)
                            else point.vector
                        )
                    results.append(record)
                if next_offset is None:
                    return results
                offset = next_offset
        except (UnexpectedResponse, httpx.HTTPError, OSError) as exc:
            raise VectorStoreError(f"Qdrant scroll failed: {exc}") from exc

    def update_cluster_ids(
        self,
        assignments: Mapping[str, int] | Iterable[tuple[str, int]],
    ) -> int:
        """Update cluster_id payloads in Qdrant for a sequence of (image_id, cluster_id) pairs."""
        pairs = list(assignments.items()) if isinstance(assignments, Mapping) else list(assignments)
        if not pairs:
            return 0

        self.ensure_collection()
        updated = 0
        try:
            for image_id, cluster_id in pairs:
                validated_cluster = _validate_cluster_id(cluster_id)
                point_id = to_point_id(image_id)
                self.client.set_payload(
                    collection_name=self.collection_name,
                    payload={"cluster_id": validated_cluster},
                    points=[point_id],
                )
                updated += 1
        except (UnexpectedResponse, httpx.HTTPError, OSError) as exc:
            raise VectorStoreError(f"Qdrant payload update failed: {exc}") from exc
        return updated

    def cluster_job(
        self,
        job_id: str,
        *,
        eps: float = 0.25,
        min_samples: int = 2,
        metric: str = "cosine",
        persist: bool = True,
    ) -> dict[str, Any]:
        """Run job-scoped DBSCAN clustering and Silhouette evaluation on Qdrant points."""
        from contracts.clustering import (
            cluster_embeddings,
            group_by_cluster,
            summarize_clustering,
        )

        points = self.get_job_points(job_id, with_vectors=True)
        if not points:
            summary = summarize_clustering([], [], metric=metric, exclude_noise=True)
            return {
                "job_id": job_id,
                "assignments": [],
                "groups": {},
                "outliers": [],
                "summary": summary.to_dict(),
            }

        vectors = [point["vector"] for point in points]
        labels = cluster_embeddings(
            vectors,  # type: ignore[arg-type]
            eps=eps,
            min_samples=min_samples,
            metric=metric,
        )
        summary = summarize_clustering(
            vectors,  # type: ignore[arg-type]
            labels,
            metric=metric,
            exclude_noise=True,
        )

        assignments: list[dict[str, Any]] = []
        updates: list[tuple[str, int]] = []
        items_for_grouping: list[dict[str, Any]] = []
        for point, label in zip(points, labels):
            image_id = str(point["image_id"])
            minio_key = str(point.get("minio_key", ""))
            assignments.append(
                {
                    "image_id": image_id,
                    "job_id": job_id,
                    "minio_key": minio_key,
                    "cluster_id": label,
                }
            )
            items_for_grouping.append(
                {
                    "image_id": image_id,
                    "job_id": job_id,
                    "minio_key": minio_key,
                }
            )
            updates.append((image_id, label))

        if persist:
            self.update_cluster_ids(updates)

        groups, outliers = group_by_cluster(items_for_grouping, labels)
        return {
            "job_id": job_id,
            "assignments": assignments,
            "groups": groups,
            "outliers": outliers,
            "summary": summary.to_dict(),
        }

    def close(self) -> None:
        """Close the underlying QdrantClient if initialized."""
        if self._client is not None:
            self._client.close()
            self._client = None


_default_store: QdrantVectorStore | None = None


def get_default_store() -> QdrantVectorStore:
    """Return the lazily initialized module-level QdrantVectorStore."""
    global _default_store
    if _default_store is None:
        _default_store = QdrantVectorStore.from_env()
    return _default_store


def configure_default_store(store: QdrantVectorStore | None) -> None:
    """Override or reset the module-level default store (useful for workers and tests)."""
    global _default_store
    if _default_store is not None and _default_store is not store:
        _default_store.close()
    _default_store = store


def reset_default_store() -> None:
    """Close and clear the cached module-level default store."""
    configure_default_store(None)


def store_embedding(
    image_id: str,
    job_id: str,
    embedding: Sequence[float],
    minio_key: str,
    cluster_id: int | None = None,
) -> None:
    """Store an embedding in the default vector store preserving the shared contract."""
    get_default_store().store_embedding(
        image_id=image_id,
        job_id=job_id,
        embedding=embedding,
        minio_key=minio_key,
        cluster_id=cluster_id,
    )


def search(
    embedding: Sequence[float],
    top_k: int = 5,
    *,
    job_id: str | None = None,
) -> list[dict[str, object]]:
    """Search the default vector store for the top-k nearest embeddings."""
    return get_default_store().search(
        embedding=embedding,
        top_k=top_k,
        job_id=job_id,
    )


def get_job_points(
    job_id: str,
    *,
    page_size: int = 256,
    with_vectors: bool = False,
) -> list[dict[str, object]]:
    """Return all points belonging to a job from the default vector store."""
    return get_default_store().get_job_points(
        job_id=job_id,
        page_size=page_size,
        with_vectors=with_vectors,
    )
