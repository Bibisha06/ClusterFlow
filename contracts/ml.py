import hashlib
import random


def embed(image_bytes: bytes) -> tuple[list[float], str]:
    """Return a deterministic placeholder embedding and perceptual-hash stand-in."""
    digest = hashlib.sha256(image_bytes).hexdigest()
    rng = random.Random(digest)
    return [rng.random() for _ in range(512)], digest[:16]


def cluster(vectors: list[list[float]]) -> list[int]:
    """Return placeholder labels for the shared clustering contract."""
    return [index % 3 for index, _ in enumerate(vectors)]
