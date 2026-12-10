"""Data loading and cleaning for the product similarity service.

Turns the raw Amazon fashion dataset into one tidy table with the similarity features needed.

"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------- paths
REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data"
RAW_PATH = DATA_DIR / (
    "marketing_sample_for_amazon_com-amazon_fashion_products__20200201_20200430__30k_data.ldjson"
)
CLEAN_PATH = DATA_DIR / "products.parquet"

# ---------------------------------------------------------------- rules from the EDA
WEIGHT_PLACEHOLDER = "999999999"   # 79% of rows use this instead of a real weight
MAX_WEIGHT_G = 3000                # above this is a data error (e.g. stockings listed at 113 kg)
MIN_COLOUR_COUNT = 30              # a colour must appear this often in the field to enter the vocabulary
NOT_COLOURS = {"2-pack", "multi", "skin", "rama", "rani"}  # not colours, or match unrelated words
NOT_BRANDS = {"generic", "unbranded", "na", "n/a", "none"} 

RAW_COLUMNS = [
    "uniq_id", "asin", "product_name", "brand", "colour", "sales_price", "weight",
    "rating", "no__of_reviews", "sales_rank_in_child_category", "browsenode", "medium",
]


# ---------------------------------------------------------------- loading
def load_raw(path: Path | str = RAW_PATH) -> pd.DataFrame:
    """Read the raw .ldjson file, keeping only the columns used."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run: cd data && unzip archive.zip")
    return pd.read_json(path, lines=True)[RAW_COLUMNS]


# ---------------------------------------------------------------- single-value parsers
def parse_weight_g(value) -> float:
    """'200 g' -> 200.0, '1.2 Kilograms' -> 1200.0; placeholder, junk or > 3 kg -> NaN."""
    text = str(value).strip().lower()
    match = re.match(r"^([\d.,]+)\s*(g|grams?|kg|kilograms?)$", text)
    if not match:
        return np.nan
    grams = float(match.group(1).replace(",", ""))
    if match.group(2).startswith("k"):
        grams *= 1000
    return grams if 0 < grams <= MAX_WEIGHT_G else np.nan


def child_category(value) -> str | None:
    """{'MensT_Shirts': '#12151'} -> 'MensT_Shirts'; anything else -> None."""
    if isinstance(value, dict) and value:
        return next(iter(value))
    return None


def split_colours(value) -> list[str]:
    """'Black|Navy Blue|' -> ['black', 'navy blue']."""
    if not isinstance(value, str):
        return []
    return [c.strip().lower() for c in value.split("|") if c.strip()]


def normalise_brand(value) -> str | None:
    """Lower-case and trim; placeholder brands like 'Generic' -> None."""
    if not isinstance(value, str):
        return None
    brand = value.strip().lower()
    return None if brand in NOT_BRANDS or not brand else brand


def readable_category(category: str) -> str:
    """'WomensKurtasKurtis' -> 'womens kurtas kurtis' (better input for text embeddings)."""
    spaced = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", category.replace("_", " "))
    return re.sub(r"\s+", " ", spaced).strip().lower()


# ---------------------------------------------------------------- colours from names
def build_colour_vocab(colour_field: pd.Series, min_count: int = MIN_COLOUR_COUNT) -> list[str]:
    """Colours that appear at least `min_count` times in the colour field, longest first."""
    counts = colour_field.map(split_colours).explode().dropna().value_counts()
    vocab = [c for c in counts[counts >= min_count].index if c not in NOT_COLOURS]
    return sorted(vocab, key=len, reverse=True)  # so 'navy blue' wins over 'blue'


def extract_colours(names: pd.Series, vocab: list[str]) -> pd.Series:
    """Whole-word colour matches in each name ('printed' does not match 'red')."""
    pattern = re.compile(r"\b(" + "|".join(map(re.escape, vocab)) + r")\b")
    return names.str.lower().map(lambda s: sorted(set(pattern.findall(s))))


# ---------------------------------------------------------------- main cleaning step
def clean(raw: pd.DataFrame) -> pd.DataFrame:
    """Apply every EDA rule and return one row per product with model-ready columns."""
    first_image = raw["medium"].fillna("").astype(str).str.split("|").str[0].str.strip()
    df = pd.DataFrame({
        "uniq_id": raw["uniq_id"].astype(str),
        "asin": raw["asin"].astype(str),
        "product_name": raw["product_name"].fillna("").astype(str).str.strip(),
        "image_url": first_image.where(first_image.str.len() > 0),  # '' -> NaN
    })

    # Brand: normalised for exact matching; placeholders count as missing.
    df["brand"] = raw["brand"].map(normalise_brand)

    # Colour: use the colour field; if it is blank, fall back to colours found in the name.
    vocab = build_colour_vocab(raw["colour"])
    field_colours = raw["colour"].map(split_colours)
    name_colours = extract_colours(df["product_name"], vocab)
    use_field = field_colours.str.len() > 0
    df["colours"] = field_colours.where(use_field, name_colours)
    df["colour_source"] = np.select(
        [use_field, name_colours.str.len() > 0], ["field", "name"], default="none"
    )

    # Category: child category; fall back to browse node; else 'unknown'.
    category = raw["sales_rank_in_child_category"].map(child_category)
    node = raw["browsenode"].map(lambda x: f"node_{int(x)}" if pd.notna(x) else None)
    df["category"] = category.fillna(node).fillna("unknown")
    df["category_source"] = np.select(
        [category.notna(), node.notna()], ["child_category", "browsenode"], default="none"
    )

    # Price: skewed, so log1p. Missing -> category median, then overall median.
    df["price_missing"] = raw["sales_price"].isna()
    price = raw["sales_price"].fillna(raw["sales_price"].groupby(df["category"]).transform("median"))
    df["sales_price"] = price.fillna(raw["sales_price"].median())
    df["log_price"] = np.log1p(df["sales_price"])

    # Rating and reviews: kept as-is; rating is a weak signal (many 5.0s from few reviews).
    df["rating"] = raw["rating"].astype(float)
    df["n_reviews"] = raw["no__of_reviews"]

    # Weight: real values only; placeholder, unparseable and > 3 kg become NaN.
    df["weight_g"] = raw["weight"].map(parse_weight_g)

    # One text field for the embedding: name + brand + colours + readable category.
    # Missing parts are skipped; browse-node ids are left out because they mean nothing as text.
    parts = pd.DataFrame({
        "name": df["product_name"],
        "brand": df["brand"].fillna(""),
        "colours": df["colours"].map(" ".join),
        "category": [
            readable_category(c) if src == "child_category" else ""
            for c, src in zip(df["category"], df["category_source"])
        ],
    })
    df["text"] = parts.apply(lambda row: " | ".join(p for p in row if p), axis=1)

    return df.reset_index(drop=True)


# ---------------------------------------------------------------- cached access
def load_products(rebuild: bool = False) -> pd.DataFrame:
    """Return the cleaned table, building data/products.parquet on first use."""
    if CLEAN_PATH.exists() and not rebuild:
        products = pd.read_parquet(CLEAN_PATH)
        products["colours"] = products["colours"].map(list)  # parquet returns arrays
        return products
    products = clean(load_raw())
    products.to_parquet(CLEAN_PATH, index=False)
    return products


def summary(df: pd.DataFrame) -> dict:
    """Coverage figures to quote in the README."""
    return {
        "rows": len(df),
        "brand_coverage": round(df["brand"].notna().mean(), 3),
        "colour_coverage": round((df["colour_source"] != "none").mean(), 3),
        "colour_from_name": round((df["colour_source"] == "name").mean(), 3),
        "category_from_child": round((df["category_source"] == "child_category").mean(), 3),
        "category_from_node": round((df["category_source"] == "browsenode").mean(), 3),
        "price_imputed": round(df["price_missing"].mean(), 3),
        "weight_coverage": round(df["weight_g"].notna().mean(), 3),
        "image_coverage": round(df["image_url"].notna().mean(), 3),
    }


if __name__ == "__main__":
    products = load_products(rebuild=True)
    for key, value in summary(products).items():
        print(f"{key:>20}: {value}")
    print(f"\nSaved {CLEAN_PATH.relative_to(REPO_ROOT)}")
    print(products.loc[0, "text"])
