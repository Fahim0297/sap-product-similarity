"""Unit tests for src/data.py. Run with: pytest -q"""

import math

import pandas as pd

from src.data import (
    build_colour_vocab, child_category, clean, extract_colours,
    normalise_brand, parse_weight_g, readable_category, split_colours,
)


def test_parse_weight_g():
    assert parse_weight_g("200 g") == 200
    assert parse_weight_g("249 grams") == 249
    assert parse_weight_g("1.2 Kilograms") == 1200
    assert math.isnan(parse_weight_g("999999999"))     # placeholder
    assert math.isnan(parse_weight_g("113 Kilograms"))  # over 3 kg -> data error
    assert math.isnan(parse_weight_g("exercise"))


def test_child_category():
    assert child_category({"MensT_Shirts": "#12151"}) == "MensT_Shirts"
    assert child_category(None) is None
    assert child_category({}) is None


def test_split_colours_and_brand():
    assert split_colours("Black|Navy Blue|") == ["black", "navy blue"]
    assert split_colours(None) == []
    assert normalise_brand("  BIBA ") == "biba"
    assert normalise_brand("Generic") is None


def test_readable_category():
    assert readable_category("WomensKurtasKurtis") == "womens kurtas kurtis"
    assert readable_category("MensT_Shirts") == "mens t shirts"


def test_extract_colours_matches_whole_words_only():
    vocab = ["navy blue", "blue", "red"]
    names = pd.Series(["Printed Navy Blue Kurta", "Tailored shirt"])
    assert extract_colours(names, vocab).tolist() == [["navy blue"], []]


def test_build_colour_vocab_drops_rare_and_non_colours():
    field = pd.Series(["Black"] * 3 + ["2-pack"] * 3 + ["Teal"])
    assert build_colour_vocab(field, min_count=3) == ["black"]


def test_clean_end_to_end():
    raw = pd.DataFrame({
        "uniq_id": ["a", "b", "c"],
        "asin": ["A1", "A2", "A3"],
        "product_name": ["Black Cotton Kurti", "Men's Red T-Shirt", "Plain Shirt"],
        "brand": ["BIBA", None, "Generic"],
        "colour": [None, None, "Blue|White"],
        "sales_price": [500.0, None, 300.0],
        "weight": ["200 g", "999999999", "1 Kilograms"],
        "rating": [5.0, 4.0, 3.5],
        "no__of_reviews": [None, 10.0, None],
        "sales_rank_in_child_category": [{"WomensKurtasKurtis": "#1"}, None, None],
        "browsenode": [1.0, 2.0, None],
        "medium": ["http://x/1.jpg|http://x/2.jpg", "http://y/1.jpg", None],
    })
    vocab_raw = pd.concat([raw] * 30, ignore_index=True)  # repeat so colours pass MIN_COLOUR_COUNT
    vocab_raw["uniq_id"] = [str(i) for i in range(len(vocab_raw))]
    out = clean(vocab_raw).head(3)

    assert out.loc[0, "brand"] == "biba"
    assert pd.isna(out.loc[1, "brand"]) and pd.isna(out.loc[2, "brand"])
    assert out["category"].tolist() == ["WomensKurtasKurtis", "node_2", "unknown"]
    assert out["colour_source"].tolist() == ["none", "none", "field"]
    assert out.loc[2, "colours"] == ["blue", "white"]
    assert bool(out.loc[1, "price_missing"]) and out.loc[1, "sales_price"] > 0
    assert out.loc[0, "weight_g"] == 200 and math.isnan(out.loc[1, "weight_g"])
    assert out.loc[0, "image_url"] == "http://x/1.jpg" and pd.isna(out.loc[2, "image_url"])
    assert out.loc[0, "text"] == "Black Cotton Kurti | biba | womens kurtas kurtis"
    assert out.loc[1, "text"] == "Men's Red T-Shirt"  # no brand, colour or readable category
