from io import BytesIO

import pytest
from PIL import Image, ImageDraw

from scripts.benchmark_models import benchmark_model
from contracts.ml import (
    hash_distance,
    image_sha256,
    is_exact_duplicate,
    is_near_duplicate,
    perceptual_hash,
    preprocess_image,
)


def image_bytes(image: Image.Image, format: str = "JPEG", quality: int = 90) -> bytes:
    output = BytesIO()
    image.save(output, format=format, quality=quality)
    return output.getvalue()


def scene() -> Image.Image:
    image = Image.new("RGB", (240, 180), "white")
    draw = ImageDraw.Draw(image)
    draw.rectangle((18, 22, 100, 145), fill="red")
    draw.ellipse((118, 25, 218, 125), fill="blue")
    draw.line((0, 170, 239, 140), fill="black", width=5)
    return image


def test_preprocess_image_converts_and_bounds():
    source = Image.new("RGBA", (800, 400), (20, 40, 60, 128))

    result = preprocess_image(image_bytes(source, format="PNG"), max_size=256)

    assert result.mode == "RGB"
    assert result.size == (256, 128)


def test_preprocess_image_applies_exif_orientation():
    source = Image.new("RGB", (800, 400), "white")
    exif = source.getexif()
    exif[274] = 6
    output = BytesIO()
    source.save(output, format="JPEG", exif=exif)

    result = preprocess_image(output.getvalue(), max_size=256)

    assert result.size == (128, 256)


def test_preprocess_image_rejects_invalid_size_and_bytes():
    with pytest.raises(ValueError, match="positive"):
        preprocess_image(b"not an image", max_size=0)
    with pytest.raises(OSError):
        preprocess_image(b"not an image")


@pytest.mark.parametrize(
    "variant",
    [
        lambda base: base.resize((160, 120), Image.Resampling.LANCZOS).resize((240, 180)),
        lambda base: base.crop((12, 8, 228, 172)).resize((240, 180)),
        lambda base: Image.open(BytesIO(image_bytes(base, quality=45))).convert("RGB"),
    ],
    ids=["resized", "cropped", "jpeg-compressed"],
)
def test_perceptual_hash_matches_near_duplicates(variant):
    original_hash = perceptual_hash(scene())
    variant_hash = perceptual_hash(variant(scene()))

    assert len(original_hash) == 16
    assert is_near_duplicate(original_hash, variant_hash, max_distance=12)


def test_hash_distance_validates_inputs_and_compares_bits():
    assert hash_distance("0000000000000000", "000000000000000f") == 4
    assert image_sha256(b"abc") == (
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    )
    assert is_exact_duplicate(b"same bytes", b"same bytes")
    assert not is_exact_duplicate(b"same pixels", b"same pixel")
    assert is_exact_duplicate(b"", b"")
    assert is_near_duplicate("0000000000000000", "0000000000000008", max_distance=1)
    with pytest.raises(ValueError, match="16 hexadecimal"):
        hash_distance("abc", "0000000000000000")
    with pytest.raises(ValueError, match="16 hexadecimal"):
        hash_distance("+00000000000000", "0000000000000000")
    with pytest.raises(ValueError, match="non-negative"):
        is_near_duplicate("0000000000000000", "0000000000000000", max_distance=-1)


def test_model_benchmark_scores_embeddings_and_phashes():
    features = {
        b"a": ([1.0, 0.0], "0000000000000000"),
        b"b": ([1.0, 0.0], "0000000000000000"),
        b"c": ([0.0, 1.0], "ffffffffffffffff"),
        b"d": ([0.0, 1.0], "ffffffffffffffff"),
    }

    def fake_embed(image_bytes: bytes, _: str):
        return features[image_bytes]

    result = benchmark_model(
        "fake", [(1, b"a"), (1, b"b"), (2, b"c"), (2, b"d")], fake_embed
    )

    assert result["embedding_dimension"] == 2
    assert result["cosine_duplicate_quality"]["f1"] == 1
    assert result["phash_duplicate_quality"]["f1"] == 1
