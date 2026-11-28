import hashlib
import math
import os
from functools import lru_cache
from io import BytesIO

from PIL import Image, ImageOps

EMBEDDING_SIZE = 512
DEFAULT_IMAGE_SIZE = 512
_PHASH_SIZE = 32
_PHASH_LOW_FREQUENCIES = 8
_COSINE_BASIS = tuple(
    tuple(
        (1 / math.sqrt(2) if frequency == 0 else 1)
        * math.cos((2 * position + 1) * frequency * math.pi / (2 * _PHASH_SIZE))
        for position in range(_PHASH_SIZE)
    )
    for frequency in range(_PHASH_SIZE)
)


def preprocess_image(image_bytes: bytes, max_size: int = DEFAULT_IMAGE_SIZE) -> Image.Image:
    """Decode, orient, convert, and bound an image without changing its aspect ratio."""
    if max_size < 1:
        raise ValueError("max_size must be positive")
    with Image.open(BytesIO(image_bytes)) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
        image.thumbnail((max_size, max_size), Image.Resampling.LANCZOS)
        return image.copy()


def perceptual_hash(image: Image.Image | bytes) -> str:
    """Return a 64-bit DCT perceptual hash as 16 lowercase hexadecimal characters."""
    if isinstance(image, bytes):
        image = preprocess_image(image)

    pixels = image.convert("L").resize(
        (_PHASH_SIZE, _PHASH_SIZE), Image.Resampling.LANCZOS
    )
    values = list(pixels.getdata())
    rows = [values[row * _PHASH_SIZE : (row + 1) * _PHASH_SIZE] for row in range(_PHASH_SIZE)]

    row_transform = [
        [
            sum(_COSINE_BASIS[frequency][position] * row[position] for position in range(_PHASH_SIZE))
            for frequency in range(_PHASH_SIZE)
        ]
        for row in rows
    ]
    coefficients = [
        [
            sum(
                _COSINE_BASIS[frequency][position] * row_transform[position][column]
                for position in range(_PHASH_SIZE)
            )
            for column in range(_PHASH_SIZE)
        ]
        for frequency in range(_PHASH_SIZE)
    ]
    low_frequencies = [
        coefficients[row][column]
        for row in range(_PHASH_LOW_FREQUENCIES)
        for column in range(_PHASH_LOW_FREQUENCIES)
        if row or column
    ]
    median = sorted(low_frequencies)[len(low_frequencies) // 2]
    bits = [coefficients[row][column] > median for row in range(8) for column in range(8)]
    return f"{sum(int(bit) << index for index, bit in enumerate(bits)):016x}"


def hash_distance(first: str, second: str) -> int:
    """Return the Hamming distance between two hexadecimal perceptual hashes."""
    if len(first) != 16 or len(second) != 16 or any(
        character not in "0123456789abcdefABCDEF" for character in first + second
    ):
        raise ValueError("Hashes must each contain 16 hexadecimal characters")
    try:
        first_value, second_value = int(first, 16), int(second, 16)
    except ValueError as exc:
        raise ValueError("Hashes must be hexadecimal strings") from exc
    return (first_value ^ second_value).bit_count()


def is_near_duplicate(first: str, second: str, max_distance: int = 8) -> bool:
    if max_distance < 0:
        raise ValueError("max_distance must be non-negative")
    return hash_distance(first, second) <= max_distance


def image_sha256(image_bytes: bytes) -> str:
    """Return the SHA-256 digest of the original image bytes."""
    return hashlib.sha256(image_bytes).hexdigest()


def is_exact_duplicate(first_image: bytes, second_image: bytes) -> bool:
    """Return whether two original image byte streams are identical."""
    return image_sha256(first_image) == image_sha256(second_image)


@lru_cache(maxsize=2)
def _load_model(model_name: str):
    if model_name == "clip":
        try:
            import open_clip
            import torch
        except ImportError as exc:
            raise RuntimeError(
                "CLIP support requires the optional ML dependencies; "
                "install them with `python -m pip install -r requirements-ml.txt`"
            ) from exc

        model, _, transform = open_clip.create_model_and_transforms(
            "ViT-B-32", pretrained="laion2b_s34b_b79k"
        )
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return model.eval().to(device), transform, device

    if model_name == "mobilenet":
        try:
            import torch
            from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small
        except ImportError as exc:
            raise RuntimeError(
                "MobileNet support requires the optional ML dependencies; "
                "install them with `python -m pip install -r requirements-ml.txt`"
            ) from exc

        weights = MobileNet_V3_Small_Weights.DEFAULT
        model = mobilenet_v3_small(weights=weights)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return model.features.eval().to(device), weights.transforms(), device

    raise ValueError("model_name must be either 'clip' or 'mobilenet'")


def embed(image_bytes: bytes, model_name: str | None = None) -> tuple[list[float], str]:
    """Return a normalized 512-dimensional pretrained embedding and pHash."""
    selected_model = (model_name or os.getenv("ML_MODEL", "clip")).lower()
    model, transform, device = _load_model(selected_model)
    import torch
    import torch.nn.functional as functional

    image = preprocess_image(image_bytes)
    tensor = transform(image).unsqueeze(0).to(device)

    with torch.inference_mode():
        if selected_model == "clip":
            embedding = model.encode_image(tensor)
        else:
            features = model(tensor)
            embedding = functional.adaptive_avg_pool2d(features, 1).flatten(1)
            embedding = functional.adaptive_avg_pool1d(
                embedding.unsqueeze(1), EMBEDDING_SIZE
            ).squeeze(1)
        embedding = functional.normalize(embedding.float(), p=2, dim=1)

    if embedding.shape != (1, EMBEDDING_SIZE):
        raise RuntimeError(
            f"{selected_model} returned shape {tuple(embedding.shape)}, "
            f"expected (1, {EMBEDDING_SIZE})"
        )
    if not torch.isfinite(embedding).all():
        raise RuntimeError(f"{selected_model} returned non-finite embedding values")

    return embedding[0].cpu().tolist(), perceptual_hash(image)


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
