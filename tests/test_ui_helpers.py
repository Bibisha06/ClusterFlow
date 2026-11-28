import pytest

from ui.data import (
    build_image_url_map,
    evaluate_job_clusters,
    pair_cosine_similarity,
    preview_dbscan_on_points,
)


def test_build_image_url_map_prefers_presigned_urls_with_api_fallback():
    api_images = [
        {"image_id": "img-1", "filename": "a.jpg", "cluster_id": 0},
        {"image_id": "img-2", "filename": "b.jpg", "cluster_id": -1},
    ]
    api_results = {
        "groups": [
            {
                "cluster_id": 0,
                "images": [{"image_id": "img-1", "filename": "a.jpg", "url": "http://minio/presigned/1"}],
            }
        ]
    }
    urls = build_image_url_map("http://localhost:8000/", api_images, api_results)
    assert urls == {
        "img-1": "http://minio/presigned/1",
        "img-2": "http://localhost:8000/images/img-2/file",
    }


def test_evaluate_job_clusters_computes_real_silhouette_and_counts():
    api_images = [
        {"image_id": "1", "cluster_id": 0},
        {"image_id": "2", "cluster_id": 0},
        {"image_id": "3", "cluster_id": 1},
        {"image_id": "4", "cluster_id": 1},
        {"image_id": "5", "cluster_id": -1},
    ]
    qdrant_points = [
        {"image_id": "1", "cluster_id": 0, "vector": [1.0, 0.0, 0.0]},
        {"image_id": "2", "cluster_id": 0, "vector": [0.99, 0.02, 0.0]},
        {"image_id": "3", "cluster_id": 1, "vector": [0.0, 1.0, 0.0]},
        {"image_id": "4", "cluster_id": 1, "vector": [0.02, 0.99, 0.0]},
        {"image_id": "5", "cluster_id": -1, "vector": [0.0, 0.0, 1.0]},
    ]
    summary = evaluate_job_clusters(api_images, qdrant_points)
    assert summary["total_images"] == 5
    assert summary["num_clusters"] == 2
    assert summary["cluster_sizes"] == {0: 2, 1: 2}
    assert summary["noise_count"] == 1
    assert summary["silhouette_score"] is not None
    assert summary["silhouette_score"] > 0.9


def test_evaluate_job_clusters_handles_missing_qdrant_vectors_without_fake_score():
    api_images = [
        {"image_id": "1", "cluster_id": 0},
        {"image_id": "2", "cluster_id": 1},
    ]
    summary = evaluate_job_clusters(api_images, qdrant_points=[])
    assert summary["num_clusters"] == 2
    assert summary["silhouette_score"] is None
    assert "no embedding vectors" in summary["silhouette_note"].lower()


def test_preview_dbscan_and_pairwise_cosine():
    points = [
        {"image_id": "1", "vector": [1.0, 0.0, 0.0]},
        {"image_id": "2", "vector": [0.99, 0.01, 0.0]},
        {"image_id": "3", "vector": [0.0, 1.0, 0.0]},
        {"image_id": "4", "vector": [0.01, 0.99, 0.0]},
    ]
    preview = preview_dbscan_on_points(points, eps=0.2, min_samples=2)
    assert preview["summary"]["num_clusters"] == 2
    assert preview["summary"]["silhouette_score"] > 0.9
    assert pair_cosine_similarity([1.0, 0.0], [1.0, 0.0]) == pytest.approx(1.0)


def test_streamlit_app_renders_with_mocked_backends(monkeypatch):
    from streamlit.testing.v1 import AppTest
    import ui.data as ui_data

    monkeypatch.setattr(
        ui_data,
        "fetch_jobs",
        lambda *args, **kwargs: [
            {
                "job_id": "11111111-1111-1111-1111-111111111111",
                "name": "demo-job",
                "status": "completed",
                "total_images": 4,
                "processed_images": 4,
                "failed_images": 0,
            }
        ],
    )
    monkeypatch.setattr(
        ui_data,
        "fetch_job_detail",
        lambda *args, **kwargs: {
            "job_id": "11111111-1111-1111-1111-111111111111",
            "status": "completed",
            "total_images": 4,
            "percent_complete": 100.0,
        },
    )
    monkeypatch.setattr(
        ui_data,
        "fetch_all_job_images",
        lambda *args, **kwargs: [
            {"image_id": "a", "filename": "a.jpg", "status": "processed", "cluster_id": 0},
            {"image_id": "b", "filename": "b.jpg", "status": "processed", "cluster_id": 0},
            {"image_id": "c", "filename": "c.jpg", "status": "processed", "cluster_id": 1},
            {"image_id": "d", "filename": "d.jpg", "status": "processed", "cluster_id": 1},
        ],
    )
    monkeypatch.setattr(ui_data, "fetch_job_results", lambda *args, **kwargs: (None, None))
    monkeypatch.setattr(
        ui_data,
        "load_qdrant_job_points",
        lambda *args, **kwargs: (
            [
                {"image_id": "a", "job_id": "11111111-1111-1111-1111-111111111111", "cluster_id": 0, "minio_key": "k/a.jpg", "vector": [1.0, 0.0, 0.0]},
                {"image_id": "b", "job_id": "11111111-1111-1111-1111-111111111111", "cluster_id": 0, "minio_key": "k/b.jpg", "vector": [0.99, 0.01, 0.0]},
                {"image_id": "c", "job_id": "11111111-1111-1111-1111-111111111111", "cluster_id": 1, "minio_key": "k/c.jpg", "vector": [0.0, 1.0, 0.0]},
                {"image_id": "d", "job_id": "11111111-1111-1111-1111-111111111111", "cluster_id": 1, "minio_key": "k/d.jpg", "vector": [0.01, 0.99, 0.0]},
            ],
            None,
        ),
    )
    monkeypatch.setattr(
        ui_data,
        "search_similar_by_image",
        lambda *args, **kwargs: [
            {"score": 1.0, "image_id": "a", "job_id": "11111111-1111-1111-1111-111111111111", "cluster_id": 0, "minio_key": "k/a.jpg"}
        ],
    )

    at = AppTest.from_file("ui/app.py")
    at.run(timeout=15)
    assert not at.exception
    assert len(at.metric) >= 5
