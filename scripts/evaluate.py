"""Compare weightings and text backends without hand labels.

    python -m scripts.evaluate artifacts/features.npz [more .npz files ...]

Metrics over 1,000 random query products, using the top 10 results:
  copurchase_hit   share of queries where at least one result appears in the query's
                   own "other items customers buy" list. Independent of created features
  copurchase_prec  average share of the 10 results that appear in that list
  same_category    share of results in the query's category
  price_within_25  share of results priced within 25% of the query
  ms_per_query     average search time
"""

import sys
import time

import numpy as np
import pandas as pd

from src.data import RAW_PATH, load_products
from src.features import FeatureStore
from src.search import DEFAULT_WEIGHTS, SimilaritySearch

CONFIGS = {
    "text only": {"text": 1.0},
    "attributes only": {k: v for k, v in DEFAULT_WEIGHTS.items() if k != "text"},
    "combined (default)": DEFAULT_WEIGHTS,
}


def evaluate(path: str, n_queries: int = 1000, k: int = 10, seed: int = 0) -> pd.DataFrame:
    products = load_products()
    raw = pd.read_json(RAW_PATH, lines=True)[["uniq_id", "other_items_customers_buy"]]
    also = dict(zip(raw["uniq_id"], raw["other_items_customers_buy"]
                    .map(lambda s: {x.strip() for x in s.split("|")} if isinstance(s, str) else set())))
    name = dict(zip(products["uniq_id"], products["product_name"]))
    category = dict(zip(products["uniq_id"], products["category"]))
    price = dict(zip(products["uniq_id"], products["sales_price"]))

    has_list = products["uniq_id"][products["uniq_id"].map(lambda i: len(also[i]) > 0)]
    queries = has_list.sample(n_queries, random_state=seed).tolist()
    search = SimilaritySearch(FeatureStore.load(path))

    rows = []
    for label, weights in CONFIGS.items():
        hit, prec, same_cat, near_price = [], [], [], []
        start = time.perf_counter()
        results = {q: search.find_similar(q, k, weights) for q in queries}
        ms = (time.perf_counter() - start) / len(queries) * 1000
        for q, res in results.items():
            in_list = [name[r] in also[q] for r in res]
            hit.append(any(in_list))
            prec.append(np.mean(in_list))
            same_cat.append(np.mean([category[r] == category[q] for r in res]))
            near_price.append(np.mean([abs(price[r] / price[q] - 1) <= 0.25 for r in res]))
        rows.append({
            "text_backend": search.store.text_backend, "weights": label,
            "copurchase_hit": np.mean(hit), "copurchase_prec": np.mean(prec),
            "same_category": np.mean(same_cat), "price_within_25": np.mean(near_price),
            "ms_per_query": ms,
        })
    return pd.DataFrame(rows)


if __name__ == "__main__":
    paths = sys.argv[1:] or ["artifacts/features.npz"]
    table = pd.concat([evaluate(p) for p in paths], ignore_index=True)
    print(table.round(3).to_string(index=False))
