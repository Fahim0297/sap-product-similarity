"""Show the similar products for one product in a readable table.

    python -m scripts.demo                                    # example product
    python -m scripts.demo 410c62298852e68f34c35560f2311e5a -n 10
    python -m scripts.demo --random                           # a random product
    python -m scripts.demo --explain                          # add the score for each attribute
"""

import argparse
import math

from rich.console import Console
from rich.table import Table

from src.data import load_products
from src.search import DEFAULT_WEIGHTS, get_search

EXAMPLE_ID = "410c62298852e68f34c35560f2311e5a"  # Sf Jeans By Pantaloons Men's Plain Slim fit T-Shirt
console = Console()


def show(value) -> str:
    """Missing values (None / NaN) -> '-'."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "-"
    return str(value)


def coloured(score) -> str:
    """0-1 score as text: green (strong), yellow (medium), red (weak), dim '-' if not known."""
    if score is None:
        return "[dim]-[/dim]"
    colour = "green" if score >= 0.8 else "yellow" if score >= 0.5 else "red"
    return f"[{colour}]{score:.2f}[/{colour}]"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("product_id", nargs="?", default=EXAMPLE_ID)
    parser.add_argument("-n", "--num-similar", type=int, default=5)
    parser.add_argument("--random", action="store_true", help="pick a random product")
    parser.add_argument("--explain", action="store_true", help="show the score for each attribute")
    args = parser.parse_args()

    products = load_products().set_index("uniq_id")
    search = get_search()
    product_id = products.sample(1).index[0] if args.random else args.product_id
    if product_id not in products.index:
        console.print(f"[red]Product {product_id} not found[/red]")
        raise SystemExit(1)

    q = products.loc[product_id]
    console.print(f"\n[bold]QUERY[/bold]  {product_id}\n  [bold]{q.product_name}[/bold]")
    console.print(f"  brand={show(q.brand)}  category={q.category}  price=₹{q.sales_price:.0f}  "
                  f"rating={q.rating}  colours={', '.join(q.colours) or '-'}\n")

    table = Table(header_style="bold")
    table.add_column("#", justify="right")
    table.add_column("product_id", no_wrap=True)
    table.add_column("product", max_width=50)
    table.add_column("brand", max_width=15)
    table.add_column("₹", justify="right")
    table.add_column("score", justify="right")
    if args.explain:
        for name in DEFAULT_WEIGHTS:
            table.add_column(f"{name}\nscore", justify="right", style="italic")

    for rank, pid in enumerate(search.find_similar(product_id, args.num_similar), start=1):
        p = products.loc[pid]
        parts = search.explain(product_id, pid)
        row = [str(rank), pid, p.product_name, show(p.brand), f"{p.sales_price:.0f}", coloured(parts["score"])]
        if args.explain:
            row += [coloured(parts[name]) for name in DEFAULT_WEIGHTS]
        table.add_row(*row)

    console.print(table)
    if args.explain:
        console.print("score = weighted mix of the attribute columns 0-1.")
        console.print("'-' means the attribute is missing for one of the two products and is skipped.")
    else:
        console.print("Add --explain to see why each product scored the way it did.")


if __name__ == "__main__":
    main()
