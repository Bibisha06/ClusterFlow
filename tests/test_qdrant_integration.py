import os
import uuid

import httpx
import pytest

from contracts.vector_store import QdrantVectorStore, resolve_qdrant_url


def _qdrant_reachable(url: str) -> bool:
    try:
        resp = httpx.get(f"{url.rstrip('/')}/healthz", timeout=2.0)
        return resp.status_code == 200
    except httpx.HTTPError:
        return False


def test_live_qdrant_insert_search_filter_and_cluster_isolated():
    qdrant_url = resolve_qdrant_url()
    if not _qdrant_reachable(qdrant_url):
        pytest.skip(f"Qdrant is not reachable from current environment at {qdrant_url}")

    temp_collection = f"test_m2_{uuid.uuid4().hex[:12]}"
    store = QdrantVectorStore(url=qdrant_url, collection_name=temp_collection, vector_size=4)
    try:
        store.ensure_collection()
        store.store_embedding("img-1", "job-a", [1.0, 0.0, 0.0, 0.0], "images/job-a/img-1.jpg")
        store.store_embedding("img-2", "job-a", [0.99, 0.02, 0.0, 0.0], "images/job-a/img-2.jpg")
        store.store_embedding("img-3", "job-a", [0.0, 1.0, 0.0, 0.0], "images/job-a/img-3.jpg")
        store.store_embedding("img-4", "job-a", [0.02, 0.99, 0.0, 0.0], "images/job-a/img-4.jpg")
        store.store_embedding("img-5", "job-b", [1.0, 0.0, 0.0, 0.0], "images/job-b/img-5.jpg")

        hits = store.search([1.0, 0.0, 0.0, 0.0], top_k=3, job_id="job-a")
        assert len(hits) == 3
        assert all(hit["job_id"] == "job-a" for hit in hits)
        assert hits[0]["image_id"] == "img-1"
        assert hits[0]["score"] == pytest.approx(1.0, abs=1e-4)

        clustered = store.cluster_job("job-a", eps=0.2, min_samples=2, persist=True)
        assert clustered["summary"]["num_clusters"] == 2
        assert clustered["summary"]["noise_count"] == 0
        assert clustered["summary"]["silhouette_score"] > 0.9

        job_b_points = store.get_job_points("job-b")
        assert len(job_b_points) == 1
        assert job_b_points[0]["cluster_id"] is None
    finally:
        try:
            if store.client.collection_exists(temp_collection):
                store.client.delete_collection(temp_collection)
        finally:
            store.close()
