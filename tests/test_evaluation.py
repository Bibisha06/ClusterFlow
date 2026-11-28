import pytest

from contracts.clustering import evaluate_silhouette, group_by_cluster, summarize_clustering
from contracts.ml import evaluate_silhouette as ml_evaluate_silhouette
from contracts.ml import summarize_clustering as ml_summarize_clustering


def test_silhouette_score_valid_with_noise_excluded():
    vectors = [
        [1.0, 0.0, 0.0],
        [0.99, 0.02, 0.0],
        [0.98, -0.02, 0.0],
        [0.0, 1.0, 0.0],
        [0.02, 0.99, 0.0],
        [-0.02, 0.98, 0.0],
        [0.0, 0.0, 1.0],
    ]
    labels = [0, 0, 0, 1, 1, 1, -1]

    score = evaluate_silhouette(vectors, labels, metric="cosine", exclude_noise=True)
    assert score is not None
    assert 0.9 < score <= 1.0
    assert ml_evaluate_silhouette(vectors, labels) == pytest.approx(score)

    summary = summarize_clustering(vectors, labels)
    assert summary.total_images == 7
    assert summary.evaluated_images == 6
    assert summary.num_clusters == 2
    assert summary.cluster_sizes == {0: 3, 1: 3}
    assert summary.noise_count == 1
    assert summary.silhouette_score == pytest.approx(score)
    assert summary.silhouette_note is None

    summary_dict = ml_summarize_clustering(vectors, labels)
    assert summary_dict["num_clusters"] == 2
    assert summary_dict["noise_count"] == 1


def test_silhouette_include_noise_option_changes_evaluated_count():
    vectors = [
        [1.0, 0.0, 0.0],
        [0.99, 0.01, 0.0],
        [0.0, 1.0, 0.0],
        [0.01, 0.99, 0.0],
        [0.0, 0.0, 1.0],
    ]
    labels = [0, 0, 1, 1, -1]
    summary = summarize_clustering(vectors, labels, exclude_noise=False)
    assert summary.evaluated_images == 5
    assert summary.silhouette_score is not None


@pytest.mark.parametrize(
    ("vectors", "labels"),
    [
        ([], []),
        ([[1.0, 0.0]], [0]),
        ([[1.0, 0.0], [0.99, 0.01], [0.98, 0.02]], [0, 0, 0]),  # single cluster
        ([[1.0, 0.0], [0.0, 1.0], [0.5, 0.5]], [-1, -1, -1]),  # all noise
        ([[1.0, 0.0], [0.99, 0.01], [0.0, 1.0]], [0, 0, -1]),  # 1 cluster + noise
        ([[1.0, 0.0], [0.0, 1.0]], [0, 1]),  # every non-noise sample is a singleton
    ],
)
def test_silhouette_returns_none_when_undefined(vectors, labels):
    assert evaluate_silhouette(vectors, labels) is None
    summary = summarize_clustering(vectors, labels)
    assert summary.silhouette_score is None
    assert summary.silhouette_note is not None


@pytest.mark.parametrize(
    ("vectors", "labels", "match"),
    [
        ([[1.0, 0.0], [0.0, 1.0]], [0], "length mismatch"),
        ([[1.0, 0.0], [0.0, 1.0]], [0, -2], ">= -1"),
        ([[1.0, 0.0], [0.0, 1.0]], [0, True], "integer"),
        ([[1.0, 0.0], [0.0, 1.0]], [0, "1"], "integer"),
    ],
)
def test_silhouette_rejects_invalid_labels(vectors, labels, match):
    with pytest.raises(ValueError, match=match):
        evaluate_silhouette(vectors, labels)


def test_group_by_cluster_separates_outliers():
    items = [
        {"image_id": "a"},
        {"image_id": "b"},
        {"image_id": "c"},
    ]
    groups, outliers = group_by_cluster(items, [0, -1, 0])
    assert list(groups.keys()) == [0]
    assert [x["image_id"] for x in groups[0]] == ["a", "c"]
    assert [x["image_id"] for x in outliers] == ["b"]
