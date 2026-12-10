"""Unit tests for src/search.py on a tiny hand-made catalogue. Run with: pytest -q"""

import numpy as np
import pytest
from scipy import sparse

from src.features import FeatureStore
from src.search import ProductNotFoundError, SimilaritySearch


@pytest.fixture
def search():
    # p0 query; p1 near-identical; p2 same item, other listing (same ASIN);
    # p3 different category; p4 same as p1 but lower rating (tie-break check)
    text = np.array([[1, 0], [1, 0], [1, 0], [0, 1], [1, 0]], np.float32)
    colours = sparse.csr_matrix(np.array([[1, 0], [1, 0], [1, 0], [0, 1], [1, 0]], np.float32))
    store = FeatureStore(
        ids=np.array(["p0", "p1", "p2", "p3", "p4"]),
        asin=np.array([0, 1, 0, 2, 3], np.int32),
        text_emb=text,
        category=np.array([0, 0, 0, 1, 0], np.int32),
        brand=np.array([0, 0, 0, -1, 0], np.int32),
        colours=colours,
        colour_count=np.ones(5, np.float32),
        log_price=np.log1p(np.array([500, 500, 500, 2000, 500], np.float32)),
        price_missing=np.zeros(5, bool),
        rating=np.array([4.0, 4.5, 4.0, 1.0, 4.0], np.float32),
        log_weight=np.full(5, np.nan, np.float32),
        n_reviews=np.zeros(5, np.float32),
        text_backend="test",
    )
    return SimilaritySearch(store)


def test_returns_requested_number(search):
    assert len(search.find_similar("p0", 2)) == 2


def test_excludes_itself_and_same_asin(search):
    result = search.find_similar("p0", 10)
    assert "p0" not in result and "p2" not in result


def test_most_similar_first_and_ties_broken_by_rating(search):
    # p1 and p4 match p0 on every known block except rating; p4's rating is equal to p0's
    assert search.find_similar("p0", 3) == ["p4", "p1", "p3"]


def test_deterministic(search):
    assert search.find_similar("p0", 3) == search.find_similar("p0", 3)


def test_custom_weights_change_ranking(search):
    # with rating ignored, p1 and p4 tie on score; p1 wins the tie on its higher rating
    assert search.find_similar("p0", 1, weights={"text": 1.0}) == ["p1"]


def test_unknown_product_and_bad_inputs(search):
    with pytest.raises(ProductNotFoundError):
        search.find_similar("nope", 3)
    with pytest.raises(ValueError):
        search.find_similar("p0", 0)
    with pytest.raises(ValueError):
        search.find_similar("p0", 3, weights={"colour_typo": 1.0})


def test_explain_skips_unknown_blocks(search):
    out = search.explain("p0", "p3")
    assert out["brand"] is None and out["weight"] is None and out["category"] == 0.0
