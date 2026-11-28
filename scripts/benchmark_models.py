import argparse
import json
import math
import platform
import statistics
import sys
import time
from collections.abc import Callable
from io import BytesIO
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from contracts.ml import embed, hash_distance


def make_dataset(scene_count: int) -> list[tuple[int, bytes]]:
    from scripts.make_sample_images import make_scene

    dataset: list[tuple[int, bytes]] = []
    for scene_id in range(scene_count):
        image = make_scene(scene_id)
        variants = (
            image,
            image.resize((192, 192)).resize((256, 256)),
            image.crop((12, 8, 244, 240)).resize((256, 256)),
            Image.open(BytesIO(_jpeg_bytes(image, quality=48))).convert("RGB"),
        )
        for variant in variants:
            dataset.append((scene_id, _jpeg_bytes(variant)))
    return dataset


def _jpeg_bytes(image: Image.Image, quality: int = 88) -> bytes:
    output = BytesIO()
    image.convert("RGB").save(output, format="JPEG", quality=quality, optimize=True)
    return output.getvalue()


def _pair_scores(
    labels: list[int], vectors: list[list[float]], hashes: list[str]
) -> tuple[list[tuple[float, bool]], list[tuple[int, bool]]]:
    cosine_scores: list[tuple[float, bool]] = []
    hash_scores: list[tuple[int, bool]] = []
    for left in range(len(labels)):
        for right in range(left + 1, len(labels)):
            positive = labels[left] == labels[right]
            dot = sum(a * b for a, b in zip(vectors[left], vectors[right]))
            cosine_scores.append((dot, positive))
            hash_scores.append((hash_distance(hashes[left], hashes[right]), positive))
    return cosine_scores, hash_scores


def _metrics(
    scores: list[tuple[float, bool]], thresholds: list[float], *, lower_is_positive: bool
) -> dict[str, float | int]:
    best: tuple[float, float, float, float] | None = None
    for threshold in thresholds:
        counts = {"tp": 0, "fp": 0, "fn": 0, "tn": 0}
        for score, expected in scores:
            predicted = score <= threshold if lower_is_positive else score >= threshold
            counts["tp" if predicted and expected else
                   "fp" if predicted else
                   "fn" if expected else "tn"] += 1
        precision = counts["tp"] / max(1, counts["tp"] + counts["fp"])
        recall = counts["tp"] / max(1, counts["tp"] + counts["fn"])
        f1 = 2 * precision * recall / max(1e-12, precision + recall)
        accuracy = (counts["tp"] + counts["tn"]) / max(1, len(scores))
        candidate = (f1, threshold, precision, recall)
        if best is None or candidate[0] > best[0]:
            best = candidate
            best_accuracy = accuracy
    assert best is not None
    return {
        "threshold": best[1],
        "precision": best[2],
        "recall": best[3],
        "f1": best[0],
        "accuracy": best_accuracy,
    }


def benchmark_model(
    model_name: str,
    dataset: list[tuple[int, bytes]],
    embed_image: Callable[[bytes, str], tuple[list[float], str]] = embed,
) -> dict[str, object]:
    warmup_started = time.perf_counter()
    embed_image(dataset[0][1], model_name)
    warmup_seconds = time.perf_counter() - warmup_started

    vectors: list[list[float]] = []
    hashes: list[str] = []
    durations: list[float] = []
    norms: list[float] = []
    sample_timings: list[dict[str, float | int]] = []
    for scene_id, image_bytes in dataset:
        started = time.perf_counter()
        vector, image_hash = embed_image(image_bytes, model_name)
        duration = time.perf_counter() - started
        durations.append(duration)
        if model_name in {"clip", "mobilenet"} and len(vector) != 512:
            raise RuntimeError(
                f"{model_name} returned {len(vector)} dimensions; expected 512"
            )
        norm = math.sqrt(sum(value * value for value in vector))
        if not math.isfinite(norm) or abs(norm - 1.0) > 1e-4:
            raise RuntimeError(f"{model_name} returned a non-unit embedding (norm={norm})")
        norms.append(norm)
        sample_timings.append({"scene_id": scene_id, "pipeline_seconds": duration})
        vectors.append(vector)
        hashes.append(image_hash)

    labels = [scene_id for scene_id, _ in dataset]
    cosine_scores, hash_scores = _pair_scores(labels, vectors, hashes)
    minimum = min(score for score, _ in cosine_scores)
    maximum = max(score for score, _ in cosine_scores)
    cosine_thresholds = [
        minimum + (maximum - minimum) * step / 100 for step in range(101)
    ]
    hash_thresholds = list(range(65))
    return {
        "model": model_name,
        "image_count": len(dataset),
        "embedding_dimension": len(vectors[0]),
        "model_load_and_warmup_seconds": warmup_seconds,
        "embedding_norm_min": min(norms),
        "embedding_norm_max": max(norms),
        "mean_seconds_per_image": statistics.mean(durations),
        "images_per_second": len(durations) / sum(durations),
        "sample_timings": sample_timings,
        "cosine_duplicate_quality": _metrics(
            cosine_scores, cosine_thresholds, lower_is_positive=False
        ),
        "phash_duplicate_quality": _metrics(
            hash_scores, hash_thresholds, lower_is_positive=True
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare pretrained CLIP and MobileNet on synthetic image variants"
    )
    parser.add_argument("--scenes", type=int, default=6)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.scenes < 2:
        parser.error("--scenes must be at least 2")

    dataset = make_dataset(args.scenes)
    import open_clip
    import torch
    import torchvision

    results = {
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "torchvision": torchvision.__version__,
            "open_clip": open_clip.__version__,
            "device": "cuda" if torch.cuda.is_available() else "cpu",
            "processor": platform.processor(),
        },
        "dataset": {
            "scene_count": args.scenes,
            "images_per_scene": 4,
            "variants": ["original", "resize", "crop", "jpeg-compression"],
        },
        "models": [
            benchmark_model(model, dataset)
            for model in ("clip", "mobilenet")
        ],
    }
    rendered = json.dumps(results, indent=2)
    if args.output:
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
