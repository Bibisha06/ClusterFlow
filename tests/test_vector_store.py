import importlib
import math
import uuid

import pytest

import contracts.vector_store as vector_store_module
from contracts.vector_store import (
    COLLECTION_NAME,
    VECTOR_SIZE,
    QdrantVectorStore,
    configure_default_store,
    get_job_points,
    reset_default_store,
    search,
    store_embedding,
    to_point_id,
)


def _basis(index: int, size: int = VECTOR_SIZE) -> list[float]:
    vec = [0.0] * size
    vec[index % size] = 1.0
    return vec


def test_import_does_not_connect_to_server(monkeypatch):
    def fail_init(*args, **kwargs):
        raise AssertionError("QdrantClient should not be instantiated at module import time")

    monkeypatch.setattr("qdrant_client.QdrantClient.__init__", fail_init)
    importlib.reload(vector_store_module)
    # Restore real class via reload after monkeypatch exits.


def test_point_id_mapping_is_valid_and_deterministic():
    raw_uuid = str(uuid.uuid4())
    assert to_point_id(raw_uuid) == raw_uuid
    mapped_a = to_point_id("non-uuid-image-1")
    mapped_b = to_point_id("non-uuid-image-1")
    mapped_c = to_point_id("non-uuid-image-2")
    assert uuid.UUID(mapped_a)
    assert mapped_a == mapped_b
    assert mapped_a != mapped_c


def test_store_search_filter_and_idempotent_upsert():
    store = QdrantVectorStore(location=":memory:")
    try:
        # Empty search before any inserts
        assert store.search(_basis(0), top_k=5) == []

        store.store_embedding("img-a", "job-1", _basis(0), "images/job-1/img-a.jpg", cluster_id=0)
        store.store_embedding("img-b", "job-1", _basis(1), "images/job-1/img-b.jpg", cluster_id=1)
        store.store_embedding("img-c", "job-2", _basis(0), "images/job-2/img-c.jpg", cluster_id=0)

        # Repeated upsert overwrites instead of duplicating
        store.store_embedding("img-a", "job-1", _basis(0), "images/job-1/img-a.jpg", cluster_id=2)

        job1_points = store.get_job_points("job-1")
        assert len(job1_points) == 2
        by_id = {pt["image_id"]: pt for pt in job1_points}
        assert by_id["img-a"]["cluster_id"] == 2
        assert by_id["img-a"]["minio_key"] == "images/job-1/img-a.jpg"
        assert by_id["img-a"]["job_id"] == "job-1"

        all_results = store.search(_basis(0), top_k=5)
        assert len(all_results) == 3
        assert all_results[0]["score"] == pytest.approx(1.0)
        assert {r["image_id"] for r in all_results[:2]} == {"img-a", "img-c"}

        job1_results = store.search(_basis(0), top_k=5, job_id="job-1")
        assert [r["image_id"] for r in job1_results] == ["img-a", "img-b"]
        assert all(r["job_id"] == "job-1" for r in job1_results)

        assert store.get_job_points("missing-job") == []
    finally:
        store.close()


def test_get_job_points_paginates_past_1000_records():
    store = QdrantVectorStore(location=":memory:", vector_size=4)
    try:
        total = 1250
        for idx in range(total):
            vec = [1.0, float(idx % 5) * 0.01, 0.0, 0.0]
            store.store_embedding(
                f"img-{idx}",
                "big-job",
                vec,
                f"images/big-job/img-{idx}.jpg",
            )
        store.store_embedding("other-img", "other-job", [0.0, 1.0, 0.0, 0.0], "images/other.jpg")

        points = store.get_job_points("big-job", page_size=256)
        assert len(points) == total
        assert {pt["image_id"] for pt in points} == {f"img-{idx}" for idx in range(total)}
    finally:
        store.close()


def test_ensure_collection_is_non_destructive():
    store = QdrantVectorStore(location=":memory:", vector_size=4)
    try:
        store.store_embedding("img-1", "job-1", [1.0, 0.0, 0.0, 0.0], "k1")
        store._collection_ready = False
        store.ensure_collection()
        assert len(store.get_job_points("job-1")) == 1
    finally:
        store.close()


def test_cluster_job_is_scoped_and_updates_payloads():
    store = QdrantVectorStore(location=":memory:", vector_size=4)
    try:
        store.store_embedding("j1-a", "job-1", [1.0, 0.0, 0.0, 0.0], "k1")
        store.store_embedding("j1-b", "job-1", [0.99, 0.02, 0.0, 0.0], "k2")
        store.store_embedding("j1-c", "job-1", [0.0, 1.0, 0.0, 0.0], "k3")
        store.store_embedding("j1-d", "job-1", [0.02, 0.99, 0.0, 0.0], "k4")
        store.store_embedding("j1-noise", "job-1", [0.0, 0.0, 1.0, 0.0], "k5")

        # Unrelated job with identical vector to j1-noise must NOT merge with job-1!
        store.store_embedding("j2-other", "job-2", [0.0, 0.0, 1.0, 0.0], "k6")

        result = store.cluster_job("job-1", eps=0.2, min_samples=2, persist=True)
        assert result["summary"]["num_clusters"] == 2
        assert result["summary"]["noise_count"] == 1
        assert result["summary"]["silhouette_score"] is not None
        assert len(result["outliers"]) == 1
        assert result["outliers"][0]["image_id"] == "j1-noise"

        # Job 2 stays untouched
        j2_points = store.get_job_points("job-2")
        assert j2_points[0]["cluster_id"] is None
    finally:
        store.close()


@pytest.mark.parametrize(
    ("fn", "args", "kwargs", "match"),
    [
        ("store_embedding", ("", "job", [1.0, 0.0, 0.0, 0.0], "k"), {}, "image_id"),
        ("store_embedding", ("img", "", [1.0, 0.0, 0.0, 0.0], "k"), {}, "job_id"),
        ("store_embedding", ("img", "job", [1.0, 0.0, 0.0, 0.0], ""), {}, "minio_key"),
        ("store_embedding", ("img", "job", [1.0, 0.0], "k"), {}, "dimension mismatch"),
        ("store_embedding", ("img", "job", [1.0, math.nan, 0.0, 0.0], "k"), {}, "finite"),
        ("store_embedding", ("img", "job", [1.0, math.inf, 0.0, 0.0], "k"), {}, "finite"),
        ("store_embedding", ("img", "job", [True, 0.0, 0.0, 0.0], "k"), {}, "real finite"),
        ("store_embedding", ("img", "job", [1.0, 0.0, 0.0, 0.0], "k"), {"cluster_id": -2}, ">="),
        ("store_embedding", ("img", "job", [1.0, 0.0, 0.0, 0.0], "k"), {"cluster_id": True}, "integer"),
        ("search", ([1.0, 0.0],), {"top_k": 5}, "dimension mismatch"),
        ("search", ([1.0, 0.0, 0.0, 0.0],), {"top_k": 0}, "top_k"),
        ("search", ([1.0, 0.0, 0.0, 0.0],), {"top_k": True}, "top_k"),
        ("get_job_points", ("",), {}, "job_id"),
        ("get_job_points", ("job",), {"page_size": 0}, "page_size"),
    ],
)
def test_vector_store_validates_inputs(fn, args, kwargs, match):
    store = QdrantVectorStore(location=":memory:", vector_size=4)
    try:
        with pytest.raises(ValueError, match=match):
            getattr(store, fn)(*args, **kwargs)
    finally:
        store.close()


def test_module_level_contract_functions_work_with_default_store():
    reset_default_store()
    store = QdrantVectorStore(location=":memory:")
    configure_default_store(store)
    try:
        assert COLLECTION_NAME == "embeddings"
        store_embedding("m-1", "job-m", _basis(0), "images/job-m/m-1.jpg", cluster_id=0)
        hits = search(_basis(0), top_k=3, job_id="job-m")
        assert len(hits) == 1
        assert hits[0]["image_id"] == "m-1"
        points = get_job_points("job-m")
        assert len(points) == 1
        assert points[0]["minio_key"] == "images/job-m/m-1.jpg"
    finally:
        reset_default_store()
