"""Product similarity microservice (Part 2).

    uvicorn app:app --reload          # local; open http://localhost:8000/docs

Endpoints
    GET /find_similar_products            required: list of similar product IDs
    GET /find_similar_products/details    same, plus name, brand, price, image and scores
    GET /health                           readiness / liveness check for Kubernetes

Settings (environment variables)
    FEATURES_PATH        path to features.npz          (default artifacts/features.npz)
    CATALOGUE_PATH       path to catalogue.parquet     (default artifacts/catalogue.parquet)
    SIMILARITY_WEIGHTS   JSON, e.g. '{"text": 0.5, "category": 0.3, "price": 0.2}'
    CACHE_SIZE           number of recent queries kept in memory (default 4096)
"""

from __future__ import annotations

import json
import math
import os
from contextlib import asynccontextmanager
from functools import lru_cache
from typing import Dict, List, Optional

import pandas as pd
from fastapi import Depends, FastAPI, HTTPException, Query, Request
from pydantic import BaseModel

from src.features import ARTIFACTS_DIR, FEATURES_PATH, FeatureStore
from src.search import DEFAULT_WEIGHTS, ProductNotFoundError, SimilaritySearch

MAX_SIMILAR = 100


# ---------------------------------------------------------------- the service object
class SimilarityService:
    """Search + product details + a cache of recent results, loaded once at startup."""

    def __init__(self, search: SimilaritySearch, catalogue: pd.DataFrame, cache_size: int = 4096):
        self.search = search
        self.catalogue = catalogue.set_index("uniq_id")
        # Cache keyed by (product_id, num_similar): repeat queries skip the scoring entirely.
        self._cached = lru_cache(maxsize=cache_size)(self._find)

    def _find(self, product_id: str, num_similar: int) -> tuple:
        return tuple(self.search.find_similar(product_id, num_similar))

    def similar(self, product_id: str, num_similar: int) -> List[str]:
        return list(self._cached(product_id, num_similar))

    def product(self, product_id: str) -> "Product":
        row = self.catalogue.loc[product_id]
        clean = lambda v: None if v is None or (isinstance(v, float) and math.isnan(v)) else v  # noqa: E731
        return Product(
            product_id=product_id, product_name=row.product_name, brand=clean(row.brand),
            category=row.category, price=clean(row.sales_price), rating=clean(row.rating),
            image_url=clean(row.image_url),
        )

    @classmethod
    def from_env(cls) -> "SimilarityService":
        weights = json.loads(os.environ["SIMILARITY_WEIGHTS"]) if os.getenv("SIMILARITY_WEIGHTS") else None
        store = FeatureStore.load(os.getenv("FEATURES_PATH", FEATURES_PATH))
        catalogue = pd.read_parquet(os.getenv("CATALOGUE_PATH", ARTIFACTS_DIR / "catalogue.parquet"))
        return cls(SimilaritySearch(store, weights), catalogue, int(os.getenv("CACHE_SIZE", "4096")))


# ---------------------------------------------------------------- response models (shown in /docs)
class Product(BaseModel):
    product_id: str
    product_name: str
    brand: Optional[str] = None
    category: str
    price: Optional[float] = None
    rating: Optional[float] = None
    image_url: Optional[str] = None


class SimilarProduct(Product):
    rank: int
    score: float
    attribute_scores: Optional[Dict[str, Optional[float]]] = None


class SimilarProductsResponse(BaseModel):
    query: Product
    results: List[SimilarProduct]


class Health(BaseModel):
    status: str
    products: int
    text_backend: str
    weights: Dict[str, float]


# ---------------------------------------------------------------- app
@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.service = SimilarityService.from_env()  # load features once, not per request
    yield


app = FastAPI(
    title="Product Similarity Service",
    description="Find similar Amazon fashion products by text, category, brand, colour, price, "
                "rating and weight. Try it below with product_id `410c62298852e68f34c35560f2311e5a`.",
    version="1.0.0",
    lifespan=lifespan,
)


def get_service(request: Request) -> SimilarityService:
    service = getattr(request.app.state, "service", None)
    if service is None:
        raise HTTPException(status_code=503, detail="Service is still loading")
    return service


ProductIdParam = Query(..., min_length=1, description="uniq_id of the product",
                       examples=["410c62298852e68f34c35560f2311e5a"])
NumSimilarParam = Query(..., ge=1, le=MAX_SIMILAR, description=f"How many results (1-{MAX_SIMILAR})")


@app.get("/find_similar_products", response_model=List[str], tags=["similarity"])
def find_similar_products(product_id: str = ProductIdParam, num_similar: int = NumSimilarParam,
                          service: SimilarityService = Depends(get_service)) -> List[str]:
    """IDs of the `num_similar` most similar products, most similar first."""
    try:
        return service.similar(product_id, num_similar)
    except ProductNotFoundError:
        raise HTTPException(status_code=404, detail=f"Product '{product_id}' not found") from None


@app.get("/find_similar_products/details", response_model=SimilarProductsResponse, tags=["similarity"])
def find_similar_products_details(
    product_id: str = ProductIdParam, num_similar: int = NumSimilarParam,
    explain: bool = Query(False, description="Include the score for each attribute"),
    service: SimilarityService = Depends(get_service),
) -> SimilarProductsResponse:
    """Same results with product details and scores for demos."""
    try:
        ids = service.similar(product_id, num_similar)
    except ProductNotFoundError:
        raise HTTPException(status_code=404, detail=f"Product '{product_id}' not found") from None

    results = []
    for rank, pid in enumerate(ids, start=1):
        parts = service.search.explain(product_id, pid)
        score = parts.pop("score")
        results.append(SimilarProduct(**service.product(pid).model_dump(), rank=rank, score=score,
                                      attribute_scores=parts if explain else None))
    return SimilarProductsResponse(query=service.product(product_id), results=results)


@app.get("/health", response_model=Health, tags=["ops"])
def health(service: SimilarityService = Depends(get_service)) -> Health:
    return Health(status="ok", products=len(service.search.store),
                  text_backend=service.search.store.text_backend, weights=service.search.weights)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
