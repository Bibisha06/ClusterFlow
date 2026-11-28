"""Data-fetching and cluster-evaluation helpers for the ClusterFlow Streamlit UI."""

from __future__ import annotations

import os
from collections import Counter
from typing import Any

import httpx

from contracts.clustering import (
    DEFAULT_EPS,
    DEFAULT_MIN_SAMPLES,
    cluster_embeddings,
    cosine_similarity,
    summarize_clustering,
)
from contracts.vector_store import QdrantVectorStore, VectorStoreError, resolve_qdrant_url

DEFAULT_API_URL = "http://localhost:8000"


def resolve_api_url() -> str:
    """Return configured API URL or host default http://localhost:8000."""
    configured = os.getenv("API_URL", "").strip()
    return (configured or DEFAULT_API_URL).rstrip("/")


def resolve_ui_qdrant_url() -> str:
    """Return configured Qdrant URL or host default http://localhost:6333."""
    return resolve_qdrant_url().rstrip("/")


def fetch_jobs(api_url: str, *, limit: int = 100, timeout: float = 5.0) -> list[dict[str, Any]]:
    """Fetch recent jobs from the FastAPI backend."""
    base = api_url.rstrip("/")
    with httpx.Client(timeout=timeout) as client:
        response = client.get(f"{base}/jobs", params={"offset": 0, "limit": limit})
        response.raise_for_status()
        return list(response.json())


def fetch_job_detail(api_url: str, job_id: str, *, timeout: float = 5.0) -> dict[str, Any]:
    """Fetch detailed status and counts for a single job."""
    base = api_url.rstrip("/")
    with httpx.Client(timeout=timeout) as client:
        response = client.get(f"{base}/jobs/{job_id}")
        response.raise_for_status()
        return dict(response.json())


def fetch_all_job_images(api_url: str, job_id: str, *, timeout: float = 5.0) -> list[dict[str, Any]]:
    """Fetch all image summaries for a job using offset/limit pagination."""
    base = api_url.rstrip("/")
    images: list[dict[str, Any]] = []
    offset = 0
    page_limit = 200
    with httpx.Client(timeout=timeout) as client:
        while True:
            response = client.get(
                f"{base}/jobs/{job_id}/images",
                params={"offset": offset, "limit": page_limit},
            )
            response.raise_for_status()
            batch = list(response.json())
            images.extend(batch)
            if len(batch) < page_limit:
                return images
            offset += page_limit


def fetch_job_results(
    api_url: str, job_id: str, *, timeout: float = 5.0
) -> tuple[dict[str, Any] | None, str | None]:
    """Fetch completed cluster results from the API.

    Returns ``(results_payload, status_note)`` where ``status_note`` explains 409/503 states.
    """
    base = api_url.rstrip("/")
    with httpx.Client(timeout=timeout) as client:
        response = client.get(f"{base}/jobs/{job_id}/results")
        if response.status_code == 409:
            detail = response.json().get("detail", {})
            msg = detail.get("message", "Job is not completed yet") if isinstance(detail, dict) else str(detail)
            return None, msg
        if response.status_code == 503:
            detail = response.json().get("detail", "Results backend unavailable")
            return None, str(detail)
        response.raise_for_status()
        return dict(response.json()), None


def build_image_url_map(
    api_url: str,
    api_images: list[dict[str, Any]],
    api_results: dict[str, Any] | None,
) -> dict[str, str]:
    """Map image_id -> displayable URL (presigned MinIO URL or API redirect endpoint)."""
    base = api_url.rstrip("/")
    urls: dict[str, str] = {}
    if api_results:
        for group in api_results.get("groups", []):
            for item in group.get("images", []):
                image_id = str(item.get("image_id", ""))
                url = item.get("url")
                if image_id and isinstance(url, str):
                    urls[image_id] = url
    for img in api_images:
        image_id = str(img.get("image_id", ""))
        if image_id and image_id not in urls:
            urls[image_id] = f"{base}/images/{image_id}/file"
    return urls


def load_qdrant_job_points(
    qdrant_url: str,
    job_id: str,
    *,
    with_vectors: bool = True,
) -> tuple[list[dict[str, Any]], str | None]:
    """Fetch stored Qdrant points for a job without failing the whole UI on connection errors."""
    store = QdrantVectorStore(url=qdrant_url)
    try:
        if not store.client.collection_exists(store.collection_name):
            return [], f"Qdrant collection '{store.collection_name}' does not exist yet."
        points = store.get_job_points(job_id, with_vectors=with_vectors)
        return points, None
    except (VectorStoreError, httpx.HTTPError, OSError, Exception) as exc:
        return [], f"Could not load vectors from Qdrant ({qdrant_url}): {exc}"
    finally:
        store.close()


def evaluate_job_clusters(
    api_images: list[dict[str, Any]],
    qdrant_points: list[dict[str, Any]],
) -> dict[str, Any]:
    """Combine API image metadata and Qdrant vectors to compute real cluster metrics.

    Never fabricates a Silhouette Score when vectors are missing or the score is undefined.
    """
    points_by_id = {
        str(pt.get("image_id")): pt
        for pt in qdrant_points
        if pt.get("image_id") is not None
    }

    # Build aligned vectors + labels when vectors exist in Qdrant.
    vectors: list[list[float]] = []
    aligned_labels: list[int] = []
    all_labels: list[int] = []

    api_by_id = {str(img.get("image_id")): img for img in api_images if img.get("image_id")}
    source_ids = list(api_by_id.keys()) or list(points_by_id.keys())

    for image_id in source_ids:
        api_item = api_by_id.get(image_id, {})
        q_item = points_by_id.get(image_id, {})
        label = api_item.get("cluster_id")
        if label is None:
            label = q_item.get("cluster_id")
        if isinstance(label, int) and not isinstance(label, bool):
            all_labels.append(label)
            vec = q_item.get("vector")
            if isinstance(vec, list) and vec:
                vectors.append(vec)
                aligned_labels.append(label)

    if vectors and len(vectors) == len(aligned_labels):
        summary = summarize_clustering(vectors, aligned_labels, metric="cosine", exclude_noise=True).to_dict()
        # If API had images without Qdrant vectors, keep total_images accurate to all labeled images.
        counts = Counter(all_labels)
        noise_count = counts.pop(-1, 0)
        summary["total_images"] = len(all_labels)
        summary["noise_count"] = noise_count
        summary["cluster_sizes"] = {cid: counts[cid] for cid in sorted(counts)}
        summary["num_clusters"] = len(summary["cluster_sizes"])
        return summary

    counts = Counter(all_labels)
    noise_count = counts.pop(-1, 0)
    cluster_sizes = {cid: counts[cid] for cid in sorted(counts)}
    return {
        "total_images": len(all_labels),
        "evaluated_images": 0,
        "num_clusters": len(cluster_sizes),
        "cluster_sizes": cluster_sizes,
        "noise_count": noise_count,
        "silhouette_score": None,
        "silhouette_note": (
            "Undefined: no embedding vectors found in Qdrant for this job"
            if all_labels
            else "Undefined: no cluster assignments available yet"
        ),
    }


def preview_dbscan_on_points(
    qdrant_points: list[dict[str, Any]],
    *,
    eps: float = DEFAULT_EPS,
    min_samples: int = DEFAULT_MIN_SAMPLES,
) -> dict[str, Any]:
    """Run an interactive, non-destructive DBSCAN preview on existing Qdrant vectors."""
    valid_points = [
        pt for pt in qdrant_points if isinstance(pt.get("vector"), list) and pt.get("vector")
    ]
    if not valid_points:
        return {
            "labels": [],
            "points": [],
            "summary": summarize_clustering([], [], metric="cosine").to_dict(),
        }
    vectors = [pt["vector"] for pt in valid_points]
    labels = cluster_embeddings(vectors, eps=eps, min_samples=min_samples, metric="cosine")
    summary = summarize_clustering(vectors, labels, metric="cosine", exclude_noise=True).to_dict()
    return {
        "labels": labels,
        "points": valid_points,
        "summary": summary,
    }


def search_similar_by_image(
    qdrant_url: str,
    query_vector: list[float],
    *,
    top_k: int = 5,
    job_id: str | None = None,
) -> list[dict[str, object]]:
    """Run cosine similarity search against Qdrant for a stored image vector."""
    store = QdrantVectorStore(url=qdrant_url)
    try:
        return store.search(query_vector, top_k=top_k, job_id=job_id)
    finally:
        store.close()


def pair_cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    """Compute cosine similarity between two image vectors for the UI comparison view."""
    return cosine_similarity(vec_a, vec_b)
