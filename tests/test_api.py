"""API tests on the tiny catalogue from test_search.py. Run with: pytest -q"""

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app import SimilarityService, app
from tests.test_search import search  # noqa: F401  (pytest fixture)


@pytest.fixture
def client(search):  # noqa: F811
    catalogue = pd.DataFrame({
        "uniq_id": ["p0", "p1", "p2", "p3", "p4"],
        "product_name": ["Blue Kurta", "Blue Kurta B", "Blue Kurta (relisted)", "Red Saree", "Blue Kurta C"],
        "brand": ["biba", "biba", "biba", None, "biba"],
        "category": ["Kurtas", "Kurtas", "Kurtas", "Sarees", "Kurtas"],
        "sales_price": [500.0, 500.0, 500.0, 2000.0, 500.0],
        "rating": [4.0, 4.5, 4.0, 1.0, 4.0],
        "image_url": ["http://x/0.jpg", None, None, None, None],
    })
    app.state.service = SimilarityService(search, catalogue)  # no lifespan: inject the tiny service
    yield TestClient(app)
    app.state.service = None


def test_find_similar_products(client):
    r = client.get("/find_similar_products", params={"product_id": "p0", "num_similar": 2})
    assert r.status_code == 200
    assert r.json() == ["p4", "p1"]


def test_unknown_product_is_404(client):
    r = client.get("/find_similar_products", params={"product_id": "nope", "num_similar": 2})
    assert r.status_code == 404


@pytest.mark.parametrize("params", [
    {"product_id": "p0", "num_similar": 0},
    {"product_id": "p0", "num_similar": 101},
    {"product_id": "p0", "num_similar": "abc"},
    {"product_id": "p0"},
])
def test_bad_input_is_422(client, params):
    assert client.get("/find_similar_products", params=params).status_code == 422


def test_details_with_explain(client):
    r = client.get("/find_similar_products/details",
                   params={"product_id": "p0", "num_similar": 2, "explain": True})
    body = r.json()
    assert r.status_code == 200
    assert body["query"]["product_name"] == "Blue Kurta"
    assert [x["product_id"] for x in body["results"]] == ["p4", "p1"]
    assert body["results"][0]["rank"] == 1 and "text" in body["results"][0]["attribute_scores"]


def test_details_without_explain_hides_attribute_scores(client):
    r = client.get("/find_similar_products/details", params={"product_id": "p0", "num_similar": 1})
    assert r.json()["results"][0]["attribute_scores"] is None


def test_health(client):
    body = client.get("/health").json()
    assert body["status"] == "ok" and body["products"] == 5


def test_repeat_queries_hit_the_cache(client):
    service = app.state.service
    for _ in range(3):
        client.get("/find_similar_products", params={"product_id": "p0", "num_similar": 2})
    assert service._cached.cache_info().hits >= 2
