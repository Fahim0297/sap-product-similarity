"""Build everything the service needs offline.

    python -m scripts.build_index                  # MiniLM text embeddings (default)
    python -m scripts.build_index --backend tfidf  # no PyTorch needed

Writes data/products.parquet, artifacts/features.npz and artifacts/catalogue.parquet
(the display fields the API returns: name, brand, price, image ...).
"""

import argparse
import time

from src.data import load_products, summary
from src.features import ARTIFACTS_DIR, FEATURES_PATH, FeatureStore

CATALOGUE_COLUMNS = ["uniq_id", "product_name", "brand", "category", "sales_price", "rating", "image_url"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", choices=["minilm", "tfidf"], default="minilm")
    parser.add_argument("--out", default=str(FEATURES_PATH))
    args = parser.parse_args()

    start = time.time()
    products = load_products(rebuild=True)
    print("cleaned:", summary(products))

    store = FeatureStore.build(products, text_backend=args.backend)
    store.save(args.out)
    products[CATALOGUE_COLUMNS].to_parquet(ARTIFACTS_DIR / "catalogue.parquet", index=False)
    print(f"saved {args.out}  ({len(store)} products, text dim {store.text_emb.shape[1]}, "
          f"{time.time() - start:.0f}s)")


if __name__ == "__main__":
    main()
