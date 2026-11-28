import math

import numpy as np
import pytest

from contracts.clustering import cosine_distance, cosine_similarity
from contracts.ml import cosine_similarity as ml_cosine_similarity


def test_cosine_similarity_valid_cases():
    assert cosine_similarity([1.0, 0.0, 0.0], [1.0, 0.0, 0.0]) == pytest.approx(1.0)
    assert cosine_similarity([1.0, 0.0], [0.0, 1.0]) == pytest.approx(0.0)
    assert cosine_similarity([1.0, -2.0, 3.0], [-1.0, 2.0, -3.0]) == pytest.approx(-1.0)
    assert cosine_similarity([2.0, 4.0], [10.0, 20.0]) == pytest.approx(1.0)
    assert cosine_similarity(np.array([3, 4]), [6, 8]) == pytest.approx(1.0)
    assert ml_cosine_similarity([1.0, 2.0], [1.0, 2.0]) == pytest.approx(1.0)


def test_cosine_distance_matches_complement():
    assert cosine_distance([1.0, 0.0], [1.0, 0.0]) == pytest.approx(0.0)
    assert cosine_distance([1.0, 0.0], [0.0, 1.0]) == pytest.approx(1.0)
    assert cosine_distance([1.0, 0.0], [-1.0, 0.0]) == pytest.approx(2.0)


@pytest.mark.parametrize(
    ("vec_a", "vec_b", "match"),
    [
        ([], [1.0], "must not be empty"),
        ([1.0], [], "must not be empty"),
        ([1.0, 2.0], [1.0, 2.0, 3.0], "dimension mismatch"),
        ([0.0, 0.0], [1.0, 0.0], "non-zero magnitude"),
        ([1.0, 0.0], [0.0, 0.0], "non-zero magnitude"),
        ([math.nan, 1.0], [1.0, 1.0], "finite"),
        ([1.0, 1.0], [1.0, math.inf], "finite"),
        ([1.0, -math.inf], [1.0, 1.0], "finite"),
        ([True, 1.0], [1.0, 1.0], "real numeric"),
        ([[1.0, 0.0]], [[1.0, 0.0]], "real numeric"),
        (np.array([[1.0, 0.0]]), np.array([[1.0, 0.0]]), "1-D"),
        ("123", [1.0, 2.0, 3.0], "1-D sequence"),
    ],
)
def test_cosine_similarity_rejects_invalid_inputs(vec_a, vec_b, match):
    with pytest.raises(ValueError, match=match):
        cosine_similarity(vec_a, vec_b)
