import hashlib
import random


def embed(image_bytes: bytes) -> tuple[list[float], str]:
    """Return a deterministic placeholder embedding and perceptual-hash stand-in."""
    digest = hashlib.sha256(image_bytes).hexdigest()
    rng = random.Random(digest)
    return [rng.random() for _ in range(512)], digest[:16]


def cluster(
    vectors: list[list[float]],
    eps: float = 0.25,
    min_samples: int = 2,
    metric: str = "cosine",
) -> list[int]:
    """Cluster embedding vectors using scikit-learn DBSCAN (delegates to contracts.clustering)."""
    from contracts.clustering import cluster_embeddings

    return cluster_embeddings(
        vectors,
        eps=eps,
        min_samples=min_samples,
        metric=metric,
    )


def cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    """Compute cosine similarity between two embedding vectors."""
    from contracts.clustering import cosine_similarity as _cosine_similarity

    return _cosine_similarity(vec_a, vec_b)


def evaluate_silhouette(
    vectors: list[list[float]],
    labels: list[int],
    *,
    metric: str = "cosine",
    exclude_noise: bool = True,
) -> float | None:
    """Compute Silhouette Score for clustered embeddings, returning None if undefined."""
    from contracts.clustering import evaluate_silhouette as _evaluate_silhouette

    return _evaluate_silhouette(
        vectors,
        labels,
        metric=metric,
        exclude_noise=exclude_noise,
    )


def summarize_clustering(
    vectors: list[list[float]],
    labels: list[int],
    *,
    metric: str = "cosine",
    exclude_noise: bool = True,
) -> dict[str, object]:
    """Return clustering counts, sizes, outlier count, and Silhouette Score."""
    from contracts.clustering import summarize_clustering as _summarize_clustering

    return _summarize_clustering(
        vectors,
        labels,
        metric=metric,
        exclude_noise=exclude_noise,
    ).to_dict()
