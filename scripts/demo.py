"""Show the similar products for one product, with the score for each attribute.

    python -m scripts.demo                                   # example product
    python -m scripts.demo 410c62298852e68f34c35560f2311e5a -n 10
    python -m scripts.demo --random                          # a random product
"""

import argparse

import pandas as pd

from src.data import load_products
from src.search import get_search

EXAMPLE_ID = "410c62298852e68f34c35560f2311e5a"  # Sf Jeans By Pantaloons Men's Plain Slim fit T-Shirt


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("product_id", nargs="?", default=EXAMPLE_ID)
    parser.add_argument("-n", "--num-similar", type=int, default=5)
    parser.add_argument("--random", action="store_true", help="pick a random product")
    args = parser.parse_args()

    products = load_products().set_index("uniq_id")
    search = get_search()
    product_id = products.sample(1).index[0] if args.random else args.product_id

    q = products.loc[product_id]
    print(f"\nQUERY  {product_id}")
    print(f"  {q.product_name}")
    print(f"  brand={q.brand}  category={q.category}  price=₹{q.sales_price:.0f}  "
          f"rating={q.rating}  colours={q.colours}\n")

    rows = []
    for rank, pid in enumerate(search.find_similar(product_id, args.num_similar), start=1):
        p = products.loc[pid]
        parts = search.explain(product_id, pid)
        rows.append({
            "#": rank,
            "product": p.product_name[:60],
            "brand name": p.brand,
            "₹": f"{p.sales_price:.0f}",
            "score": parts.pop("score"),
            **{k: ("-" if v is None else v) for k, v in parts.items()},  # '-' = not known for both
        })

    pd.set_option("display.width", 250, "display.max_columns", 20)
    print(pd.DataFrame(rows).to_string(index=False))
    print("\nscore = weighted mix of the attribute columns 0-1.")
    print("'-' means the attribute is missing for one of the two products and is skipped.")


if __name__ == "__main__":
    main()
