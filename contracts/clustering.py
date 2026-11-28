"""Similarity search helpers, DBSCAN clustering, and cluster evaluation for ClusterFlow."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from sklearn.cluster import DBSCAN
from sklearn.metrics import silhouette_score as sklearn_silhouette_score

DEFAULT_EPS: float = 0.25
DEFAULT_MIN_SAMPLES: int = 2
DEFAULT_METRIC: str = "cosine"
SUPPORTED_METRICS: frozenset[str] = frozenset({"cosine", "euclidean"})


@dataclass(frozen=True, slots=True)
class ClusteringSummary:
    """Summary metrics for a clustering run on a single job or dataset."""

    total_images: int
    evaluated_images: int
    num_clusters: int
    cluster_sizes: dict[int, int]
    noise_count: int
    silhouette_score: float | None
    silhouette_note: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _ensure_real_number(value: Any, *, name: str = "value") -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.number)):
        raise ValueError(f"{name} must contain only real numeric values")
    numeric = float(value)
    if not math.isfinite(numeric):
        raise ValueError(f"{name} must contain only finite numeric values")
    return numeric


def validate_vector(
    vector: Sequence[float] | np.ndarray,
    *,
    expected_dim: int | None = None,
    require_nonzero: bool = False,
    name: str = "vector",
) -> np.ndarray:
    """Validate a 1-D vector and return an immutable-to-caller float64 copy."""
    if isinstance(vector, (str, bytes, dict)):
        raise ValueError(f"{name} must be a 1-D sequence of numbers")
    if isinstance(vector, np.ndarray):
        if vector.ndim != 1:
            raise ValueError(f"{name} must be 1-D, got {vector.ndim}-D")
        if vector.dtype == np.bool_ or not np.issubdtype(vector.dtype, np.number):
            raise ValueError(f"{name} must contain only real numeric values")
        if np.issubdtype(vector.dtype, np.complexfloating):
            raise ValueError(f"{name} must contain only real numeric values")
        arr = np.array(vector, dtype=np.float64, copy=True)
    else:
        try:
            items = list(vector)
        except TypeError as exc:
            raise ValueError(f"{name} must be a 1-D sequence of numbers") from exc
        arr = np.array(
            [_ensure_real_number(item, name=name) for item in items],
            dtype=np.float64,
        )

    if arr.size == 0:
        raise ValueError(f"{name} must not be empty")
    if expected_dim is not None and arr.shape[0] != expected_dim:
        raise ValueError(f"{name} dimension mismatch: expected {expected_dim}, got {arr.shape[0]}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must contain only finite numeric values")
    if require_nonzero and float(np.linalg.norm(arr)) == 0.0:
        raise ValueError(f"{name} must have non-zero magnitude")
    return arr


def validate_vectors(
    vectors: Sequence[Sequence[float]] | np.ndarray,
    *,
    allow_empty_dataset: bool = True,
    require_nonzero: bool = False,
    expected_dim: int | None = None,
) -> np.ndarray:
    """Validate a 2-D collection of vectors and return a float64 copy."""
    if isinstance(vectors, (str, bytes, dict)):
        raise ValueError("vectors must be a sequence of 1-D numeric vectors")

    if isinstance(vectors, np.ndarray):
        if vectors.size == 0 and vectors.ndim <= 2 and vectors.shape[0] == 0:
            if not allow_empty_dataset:
                raise ValueError("vectors must not be empty")
            return np.empty((0, expected_dim or 0), dtype=np.float64)
        if vectors.ndim != 2:
            raise ValueError(f"vectors must be a 2-D collection, got {vectors.ndim}-D")
        rows = [vectors[idx] for idx in range(vectors.shape[0])]
    else:
        try:
            rows = list(vectors)
        except TypeError as exc:
            raise ValueError("vectors must be a sequence of 1-D numeric vectors") from exc

    if not rows:
        if not allow_empty_dataset:
            raise ValueError("vectors must not be empty")
        return np.empty((0, expected_dim or 0), dtype=np.float64)

    first = validate_vector(
        rows[0],
        expected_dim=expected_dim,
        require_nonzero=require_nonzero,
        name="vectors[0]",
    )
    dim = first.shape[0]
    validated = [first]
    for idx, row in enumerate(rows[1:], start=1):
        validated.append(
            validate_vector(
                row,
                expected_dim=dim,
                require_nonzero=require_nonzero,
                name=f"vectors[{idx}]",
            )
        )
    return np.vstack(validated)


def cosine_similarity(
    vec_a: Sequence[float] | np.ndarray,
    vec_b: Sequence[float] | np.ndarray,
) -> float:
    """Compute cosine similarity between two non-empty, non-zero finite vectors.

    Returns a float in [-1.0, 1.0]. Raises ValueError for empty, mismatched,
    non-finite (NaN/Inf), or zero-magnitude vectors.
    """
    a = validate_vector(vec_a, require_nonzero=True, name="vec_a")
    b = validate_vector(vec_b, expected_dim=a.shape[0], require_nonzero=True, name="vec_b")
    norm_a = float(np.linalg.norm(a))
    norm_b = float(np.linalg.norm(b))
    denominator = norm_a * norm_b
    if denominator == 0.0 or not math.isfinite(denominator):
        raise ValueError("Cosine similarity is undefined for zero-norm or overflowing vectors")
    similarity = float(np.dot(a, b) / denominator)
    if not math.isfinite(similarity):
        raise ValueError("Cosine similarity resulted in a non-finite value")
    return max(-1.0, min(1.0, similarity))


def cosine_distance(
    vec_a: Sequence[float] | np.ndarray,
    vec_b: Sequence[float] | np.ndarray,
) -> float:
    """Compute cosine distance (1 - cosine_similarity) in [0.0, 2.0]."""
    return max(0.0, min(2.0, 1.0 - cosine_similarity(vec_a, vec_b)))


def _validate_dbscan_params(eps: float, min_samples: int, metric: str) -> None:
    if isinstance(eps, bool) or not isinstance(eps, (int, float)) or not math.isfinite(eps) or eps <= 0:
        raise ValueError("eps must be a positive finite number")
    if isinstance(min_samples, bool) or not isinstance(min_samples, int) or min_samples < 1:
        raise ValueError("min_samples must be an integer >= 1")
    if metric not in SUPPORTED_METRICS:
        raise ValueError(f"metric must be one of {sorted(SUPPORTED_METRICS)}")


def cluster_embeddings(
    vectors: Sequence[Sequence[float]] | np.ndarray,
    *,
    eps: float = DEFAULT_EPS,
    min_samples: int = DEFAULT_MIN_SAMPLES,
    metric: str = DEFAULT_METRIC,
) -> list[int]:
    """Cluster embedding vectors using scikit-learn DBSCAN.

    Defaults:
        - ``metric="cosine"`` to align with L2-normalized image embeddings and Qdrant's
          cosine distance metric.
        - ``eps=0.25`` (cosine distance <= 0.25, i.e., cosine similarity >= 0.75).
        - ``min_samples=2`` so pairs of similar/near-duplicate images form clusters
          while isolated singletons are marked as noise/outliers (``-1``).

    Returns one Python ``int`` label per input vector, preserving ``-1`` for noise.
    Does not mutate caller-provided vectors. An empty dataset ``[]`` returns ``[]``.
    """
    _validate_dbscan_params(eps=eps, min_samples=min_samples, metric=metric)
    matrix = validate_vectors(
        vectors,
        allow_empty_dataset=True,
        require_nonzero=(metric == "cosine"),
    )
    if matrix.shape[0] == 0:
        return []

    model = DBSCAN(eps=float(eps), min_samples=min_samples, metric=metric)
    labels = model.fit_predict(matrix)
    return [int(label) for label in labels]


def _validate_labels(labels: Sequence[int], expected_count: int) -> list[int]:
    if isinstance(labels, (str, bytes, dict)):
        raise ValueError("labels must be a sequence of integers")
    try:
        raw_labels = list(labels)
    except TypeError as exc:
        raise ValueError("labels must be a sequence of integers") from exc
    if len(raw_labels) != expected_count:
        raise ValueError(
            f"labels length mismatch: expected {expected_count}, got {len(raw_labels)}"
        )
    validated: list[int] = []
    for idx, label in enumerate(raw_labels):
        if isinstance(label, bool) or not isinstance(label, (int, np.integer)):
            raise ValueError(f"labels[{idx}] must be an integer, got {type(label).__name__}")
        int_label = int(label)
        if int_label < -1:
            raise ValueError(f"labels[{idx}] must be >= -1 (DBSCAN noise label), got {int_label}")
        validated.append(int_label)
    return validated


def evaluate_silhouette(
    vectors: Sequence[Sequence[float]] | np.ndarray,
    labels: Sequence[int],
    *,
    metric: str = DEFAULT_METRIC,
    exclude_noise: bool = True,
) -> float | None:
    """Compute scikit-learn Silhouette Score for clustered embeddings.

    Noise handling:
        When ``exclude_noise=True`` (default), points labeled ``-1`` (DBSCAN outliers)
        are excluded from both ``vectors`` and ``labels`` before computing the score,
        because noise points do not form a coherent cluster.

    Returns ``None`` when the score is undefined (empty dataset, fewer than 2
    evaluated samples, fewer than 2 distinct clusters, all noise, or every sample
    in its own singleton cluster). Never returns ``0.0`` for an undefined score.
    """
    if metric not in SUPPORTED_METRICS:
        raise ValueError(f"metric must be one of {sorted(SUPPORTED_METRICS)}")

    matrix = validate_vectors(
        vectors,
        allow_empty_dataset=True,
        require_nonzero=(metric == "cosine"),
    )
    validated_labels = _validate_labels(labels, expected_count=matrix.shape[0])

    if matrix.shape[0] == 0:
        return None

    if exclude_noise:
        keep_indices = [idx for idx, label in enumerate(validated_labels) if label != -1]
        if not keep_indices:
            return None
        eval_matrix = matrix[keep_indices]
        eval_labels = [validated_labels[idx] for idx in keep_indices]
    else:
        eval_matrix = matrix
        eval_labels = validated_labels

    n_samples = len(eval_labels)
    n_clusters = len(set(eval_labels))
    if n_samples < 2 or n_clusters < 2 or n_clusters >= n_samples:
        return None

    score = float(sklearn_silhouette_score(eval_matrix, eval_labels, metric=metric))
    return max(-1.0, min(1.0, score))


def summarize_clustering(
    vectors: Sequence[Sequence[float]] | np.ndarray,
    labels: Sequence[int],
    *,
    metric: str = DEFAULT_METRIC,
    exclude_noise: bool = True,
) -> ClusteringSummary:
    """Compute cluster counts, sizes, outlier counts, and Silhouette Score."""
    matrix = validate_vectors(
        vectors,
        allow_empty_dataset=True,
        require_nonzero=(metric == "cosine"),
    )
    validated_labels = _validate_labels(labels, expected_count=matrix.shape[0])

    counts = Counter(validated_labels)
    noise_count = counts.pop(-1, 0)
    cluster_sizes = {cluster_id: counts[cluster_id] for cluster_id in sorted(counts)}
    evaluated_images = (
        len(validated_labels) - noise_count if exclude_noise else len(validated_labels)
    )
    score = evaluate_silhouette(
        matrix,
        validated_labels,
        metric=metric,
        exclude_noise=exclude_noise,
    )

    note: str | None = None
    if score is None:
        if len(validated_labels) == 0:
            note = "Undefined: dataset is empty"
        elif evaluated_images == 0:
            note = "Undefined: all images were labeled as outliers (-1)"
        elif evaluated_images < 2 or len(cluster_sizes) < 2:
            note = "Undefined: requires at least 2 clusters (excluding outliers)"
        else:
            note = "Undefined: every non-outlier image is in a single-image cluster"

    return ClusteringSummary(
        total_images=len(validated_labels),
        evaluated_images=evaluated_images,
        num_clusters=len(cluster_sizes),
        cluster_sizes=cluster_sizes,
        noise_count=noise_count,
        silhouette_score=score,
        silhouette_note=note,
    )


def group_by_cluster(
    items: Sequence[dict[str, Any]],
    labels: Sequence[int],
) -> tuple[dict[int, list[dict[str, Any]]], list[dict[str, Any]]]:
    """Group item metadata dicts into ``(clusters_by_id, outliers)``."""
    if len(items) != len(labels):
        raise ValueError("items and labels must have the same length")
    validated_labels = _validate_labels(labels, expected_count=len(items))
    clusters: dict[int, list[dict[str, Any]]] = {}
    outliers: list[dict[str, Any]] = []
    for item, label in zip(items, validated_labels):
        entry = {**item, "cluster_id": label}
        if label == -1:
            outliers.append(entry)
        else:
            clusters.setdefault(label, []).append(entry)
    return dict(sorted(clusters.items())), outliers
