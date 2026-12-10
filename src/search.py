"""Product similarity search (Part 1 of the assessment).

Similarity between the query product q and a candidate p is a weighted average
of attribute similarities, each between 0 and 1:

    text      cosine(text_emb[q], text_emb[p])            name + brand + colour + category meaning
    category  1 if same category else 0
    brand     1 if same brand else 0
    colour    Jaccard overlap of their colour sets         |A ∩ B| / |A ∪ B|
    price     exp(-|log_price[q] - log_price[p]| / s)      s = std of log price; ratio-based
    rating    exp(-|rating[q] - rating[p]| / s) 
    weight    exp(-|log_weight[q] - log_weight[p]| / s)

    score(q, p) = Σ w_b · sim_b · known_b  /  Σ w_b · known_b

known_b is 1 only when BOTH products have that attribute. A missing attribute is
skipped and its weight shared by the others, instead of counting as a mismatch.

The score is computed for all 30k products at once with NumPy.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Dict, List, Optional

import numpy as np

from src.features import FeatureStore

DEFAULT_WEIGHTS: Dict[str, float] = {
    "text": 0.35,
    "category": 0.25,
    "price": 0.15,
    "brand": 0.10,
    "colour": 0.08,
    "rating": 0.04,
    "weight": 0.03,
}


class ProductNotFoundError(KeyError):
    """Raised when the product_id is not in the catalogue."""


class SimilaritySearch:
    def __init__(self, store: FeatureStore, weights: Optional[Dict[str, float]] = None):
        self.store = store
        self.weights = self._check_weights(weights or DEFAULT_WEIGHTS)
        self.id_to_idx = {pid: i for i, pid in enumerate(store.ids)}
        # Scales for the numeric similarities: one standard deviation apart -> similarity 0.37.
        self.price_scale = self._scale(store.log_price[~store.price_missing])
        self.rating_scale = self._scale(store.rating)
        self.weight_scale = self._scale(store.log_weight)

    # ------------------------------------------------------------ helpers
    @staticmethod
    def _scale(values: np.ndarray) -> float:
        """Standard deviation of the known values; 1.0 if there are too few to measure."""
        known = values[~np.isnan(values)]
        std = float(np.std(known)) if len(known) > 1 else 0.0
        return std if std > 0 else 1.0

    @staticmethod
    def _check_weights(weights: Dict[str, float]) -> Dict[str, float]:
        unknown = set(weights) - set(DEFAULT_WEIGHTS)
        if unknown:
            raise ValueError(f"Unknown weight(s): {sorted(unknown)}; allowed: {sorted(DEFAULT_WEIGHTS)}")
        if any(w < 0 for w in weights.values()) or sum(weights.values()) <= 0:
            raise ValueError("Weights must be >= 0 and not all zero")
        return {name: float(weights.get(name, 0.0)) for name in DEFAULT_WEIGHTS}

    def index_of(self, product_id: str) -> int:
        try:
            return self.id_to_idx[product_id]
        except KeyError:
            raise ProductNotFoundError(product_id) from None

    # ------------------------------------------------------------ per-attribute similarities
    def block_similarities(self, q: int, candidates: Optional[np.ndarray] = None) -> Dict[str, tuple]:
        """{block: (similarity, known)} for query row q against candidate rows (default: all)."""
        s = self.store
        c = np.arange(len(s)) if candidates is None else candidates
        blocks = {}

        blocks["text"] = (s.text_emb[c] @ s.text_emb[q], np.ones(len(c), bool))

        if s.category[q] >= 0:
            blocks["category"] = (s.category[c] == s.category[q], s.category[c] >= 0)
        if s.brand[q] >= 0:
            blocks["brand"] = (s.brand[c] == s.brand[q], s.brand[c] >= 0)
        if s.colour_count[q] > 0:
            overlap = (s.colours[c] @ s.colours[q].T).toarray().ravel()
            union = s.colour_count[c] + s.colour_count[q] - overlap
            blocks["colour"] = (overlap / np.maximum(union, 1), s.colour_count[c] > 0)
        if not s.price_missing[q]:
            diff = np.abs(s.log_price[c] - s.log_price[q])
            blocks["price"] = (np.exp(-diff / self.price_scale), ~s.price_missing[c])

        diff = np.abs(s.rating[c] - s.rating[q])
        blocks["rating"] = (np.exp(-diff / self.rating_scale), np.ones(len(c), bool))

        if not np.isnan(s.log_weight[q]):
            diff = np.abs(s.log_weight[c] - s.log_weight[q])
            blocks["weight"] = (np.exp(-np.nan_to_num(diff) / self.weight_scale), ~np.isnan(s.log_weight[c]))
        return blocks

    def scores(self, q: int, weights: Optional[Dict[str, float]] = None,
               candidates: Optional[np.ndarray] = None) -> np.ndarray:
        """Weighted similarity of row q to every candidate row (default: all rows)."""
        weights = self.weights if weights is None else self._check_weights(weights)
        n = len(self.store) if candidates is None else len(candidates)
        num, den = np.zeros(n, np.float32), np.zeros(n, np.float32)
        for name, (sim, known) in self.block_similarities(q, candidates).items():
            w = weights[name]
            if w > 0:
                num += w * sim * known
                den += w * known
        return np.divide(num, den, out=np.zeros(n, np.float32), where=den > 0)

    # ------------------------------------------------------------ ranking
    def rank(self, q: int, scores: np.ndarray, rows: np.ndarray, k: int) -> List[str]:
        """Top-k rows by score; ties broken by rating, then review count, then id (deterministic)."""
        s = self.store
        keep = (rows != q) & (s.asin[rows] != s.asin[q])  # not itself, not another listing of it
        rows, scores = rows[keep], np.round(scores[keep], 6)
        k = min(k, len(rows))
        if k == 0:
            return []
        kth = np.partition(scores, -k)[-k]
        top = np.flatnonzero(scores >= kth)  # everything tied with the k-th score stays in
        order = np.lexsort((s.ids[rows[top]], -s.n_reviews[rows[top]], -s.rating[rows[top]], -scores[top]))
        return s.ids[rows[top[order[:k]]]].tolist()

    def find_similar(self, product_id: str, num_similar: int,
                     weights: Optional[Dict[str, float]] = None) -> List[str]:
        if num_similar < 1:
            raise ValueError("num_similar must be at least 1")
        q = self.index_of(product_id)
        return self.rank(q, self.scores(q, weights), np.arange(len(self.store)), num_similar)

    def explain(self, product_id: str, other_id: str) -> Dict[str, Optional[float]]:
        """Per-attribute similarity between two products (None = not known for both)."""
        q, p = self.index_of(product_id), self.index_of(other_id)
        blocks = self.block_similarities(q, np.array([p]))
        out = {name: (round(float(sim[0]), 3) if known[0] else None)
               for name, (sim, known) in blocks.items()}
        out = {name: out.get(name) for name in DEFAULT_WEIGHTS}
        out["score"] = round(float(self.scores(q, candidates=np.array([p]))[0]), 3)
        return out


# ---------------------------------------------------------------- function from the README
@lru_cache(maxsize=1)
def get_search() -> SimilaritySearch:
    """Load the features once per process."""
    return SimilaritySearch(FeatureStore.load())


def find_similar_products(product_id: str, num_similar: int) -> List[str]:
    """Return the IDs of the `num_similar` products most similar to `product_id`."""
    return get_search().find_similar(product_id, num_similar)
