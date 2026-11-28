import copy
import math

import pytest

from contracts.clustering import cluster_embeddings
from contracts.ml import cluster, embed


def test_cluster_separates_distinct_groups_and_detects_noise():
    vectors = [
        [1.0, 0.0, 0.0],
        [0.99, 0.05, 0.0],
        [0.98, -0.04, 0.0],
        [0.0, 1.0, 0.0],
        [0.04, 0.99, 0.0],
        [-0.03, 0.98, 0.0],
        [0.0, 0.0, 1.0],  # singleton outlier
    ]

    labels = cluster(vectors, eps=0.2, min_samples=2)

    assert len(labels) == len(vectors)
    assert all(isinstance(label, int) and not isinstance(label, bool) for label in labels)
    assert labels[0] == labels[1] == labels[2] >= 0
    assert labels[3] == labels[4] == labels[5] >= 0
    assert labels[0] != labels[3]
    assert labels[6] == -1


def test_cluster_handles_empty_and_small_datasets():
    assert cluster([]) == []
    assert cluster([[1.0, 0.0, 0.0]]) == [-1]
    assert cluster([[1.0, 0.0, 0.0]], min_samples=1) == [0]


def test_cluster_is_deterministic_and_does_not_mutate_inputs():
    vectors = [
        [1.0, 0.0],
        [0.99, 0.02],
        [0.0, 1.0],
        [0.02, 0.99],
    ]
    snapshot = copy.deepcopy(vectors)

    first = cluster_embeddings(vectors, eps=0.2, min_samples=2)
    second = cluster_embeddings(vectors, eps=0.2, min_samples=2)

    assert first == second
    assert vectors == snapshot


@pytest.mark.parametrize(
    ("vectors", "kwargs", "match"),
    [
        ([[]], {}, "must not be empty"),
        ([[1.0, 0.0], [1.0, 0.0, 0.0]], {}, "dimension mismatch"),
        ([[1.0, math.nan], [1.0, 0.0]], {}, "finite"),
        ([[1.0, math.inf], [1.0, 0.0]], {}, "finite"),
        ([[0.0, 0.0], [1.0, 0.0]], {"metric": "cosine"}, "non-zero magnitude"),
        ([[1.0, 0.0]], {"eps": 0}, "eps"),
        ([[1.0, 0.0]], {"eps": -0.1}, "eps"),
        ([[1.0, 0.0]], {"eps": True}, "eps"),
        ([[1.0, 0.0]], {"min_samples": 0}, "min_samples"),
        ([[1.0, 0.0]], {"min_samples": True}, "min_samples"),
        ([[1.0, 0.0]], {"metric": "manhattan"}, "metric"),
    ],
)
def test_cluster_rejects_invalid_inputs_and_params(vectors, kwargs, match):
    with pytest.raises(ValueError, match=match):
        cluster_embeddings(vectors, **kwargs)


def test_embed_contract_remains_preserved():
    import inspect
    from io import BytesIO

    from PIL import Image

    sig = inspect.signature(embed)
    assert list(sig.parameters.keys())[:1] == ["image_bytes"]

    buf = BytesIO()
    Image.new("RGB", (32, 32), "blue").save(buf, format="JPEG")
    try:
        vector, phash = embed(buf.getvalue())
    except RuntimeError as exc:
        if "optional ML dependencies" in str(exc):
            pytest.skip("Optional ML dependencies (open_clip/torch) not installed")
        raise
    assert len(vector) == 512
    assert isinstance(phash, str) and len(phash) == 16
