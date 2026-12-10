"""Build everything the service needs offline.

    python -m scripts.build_index                  # MiniLM text embeddings (default)
    python -m scripts.build_index --backend tfidf  # no PyTorch needed

Writes data/products.parquet and artifacts/features.npz.
"""

import argparse
import time

from src.data import load_products, summary
from src.features import FEATURES_PATH, FeatureStore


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
    print(f"saved {args.out}  ({len(store)} products, text dim {store.text_emb.shape[1]}, "
          f"{time.time() - start:.0f}s)")


if __name__ == "__main__":
    main()
