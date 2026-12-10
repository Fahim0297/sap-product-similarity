"""Feature building: turns the cleaned product table into arrays the search can score fast.

One FeatureStore holds, for every product (row i):
    text_emb[i]        L2-normalised text embedding (MiniLM or TF-IDF + SVD)
    category[i]        category code (-1 = unknown)
    brand[i]           brand code    (-1 = missing)
    colours[i]         multi-hot colour row (sparse), colour_count[i] = number of colours
    log_price[i]       log1p(sales_price), price_missing[i] = price was imputed
    rating[i]          star rating
    log_weight[i]      log1p(weight_g), NaN when unknown
    n_reviews[i]       review count (0 when unknown), used only to break ties
    asin[i]            ASIN code, used to drop other listings of the same product

Everything is computed offline once (scripts/build_index.py) and saved to
artifacts/features.npz. The API only loads that file, because queries arrive by
product ID and never need new text encoded: no model is needed at serving time.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

from src.data import REPO_ROOT

ARTIFACTS_DIR = REPO_ROOT / "artifacts"
FEATURES_PATH = ARTIFACTS_DIR / "features.npz"
MINILM_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


# ---------------------------------------------------------------- text embeddings
def embed_text_tfidf(texts: list[str], dim: int = 256) -> np.ndarray:
    """TF-IDF on words and word pairs, reduced to `dim` dense dimensions with SVD (LSA)."""
    from sklearn.decomposition import TruncatedSVD
    from sklearn.feature_extraction.text import TfidfVectorizer

    tfidf = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, max_features=50_000)
    matrix = tfidf.fit_transform(texts)
    dense = TruncatedSVD(n_components=dim, random_state=42).fit_transform(matrix)
    return _l2_normalise(dense)


def embed_text_minilm(texts: list[str], batch_size: int = 128) -> np.ndarray:
    """384-dim sentence embeddings from all-MiniLM-L6-v2 (small, fast on CPU)."""
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(MINILM_MODEL, device="cpu")
    emb = model.encode(texts, batch_size=batch_size, normalize_embeddings=True, show_progress_bar=True)
    return emb.astype(np.float32)


def _l2_normalise(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return (x / np.where(norms == 0, 1, norms)).astype(np.float32)


# ---------------------------------------------------------------- helpers
def _codes(values: pd.Series) -> np.ndarray:
    """Category/brand strings -> integer codes, missing -> -1."""
    codes, _ = pd.factorize(values, use_na_sentinel=True)
    return codes.astype(np.int32)


def _colour_matrix(colour_lists: pd.Series) -> sparse.csr_matrix:
    """List of colours per product -> sparse multi-hot matrix (products x colours)."""
    vocab = {c: j for j, c in enumerate(sorted({c for cs in colour_lists for c in cs}))}
    rows, cols = [], []
    for i, cs in enumerate(colour_lists):
        for c in set(cs):
            rows.append(i)
            cols.append(vocab[c])
    data = np.ones(len(rows), dtype=np.float32)
    return sparse.csr_matrix((data, (rows, cols)), shape=(len(colour_lists), len(vocab)))


# ---------------------------------------------------------------- the store
@dataclass
class FeatureStore:
    ids: np.ndarray
    asin: np.ndarray
    text_emb: np.ndarray
    category: np.ndarray
    brand: np.ndarray
    colours: sparse.csr_matrix
    colour_count: np.ndarray
    log_price: np.ndarray
    price_missing: np.ndarray
    rating: np.ndarray
    log_weight: np.ndarray
    n_reviews: np.ndarray
    text_backend: str

    @classmethod
    def build(cls, products: pd.DataFrame, text_backend: str = "minilm") -> "FeatureStore":
        texts = products["text"].tolist()
        if text_backend == "minilm":
            text_emb = embed_text_minilm(texts)
        elif text_backend == "tfidf":
            text_emb = embed_text_tfidf(texts)
        else:
            raise ValueError("text_backend must be 'minilm' or 'tfidf'")

        colours = _colour_matrix(products["colours"])
        category = products["category"].where(products["category"] != "unknown")
        return cls(
            ids=products["uniq_id"].to_numpy(dtype=str),
            asin=_codes(products["asin"]),
            text_emb=text_emb,
            category=_codes(category),
            brand=_codes(products["brand"]),
            colours=colours,
            colour_count=np.asarray(colours.sum(axis=1)).ravel().astype(np.float32),
            log_price=products["log_price"].to_numpy(np.float32),
            price_missing=products["price_missing"].to_numpy(bool),
            rating=products["rating"].to_numpy(np.float32),
            log_weight=np.log1p(products["weight_g"]).to_numpy(np.float32),
            n_reviews=products["n_reviews"].fillna(0).to_numpy(np.float32),
            text_backend=text_backend,
        )

    # ------------------------------------------------------------ save / load
    def save(self, path: Path | str = FEATURES_PATH) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        arrays = {f.name: getattr(self, f.name) for f in fields(self) if f.name not in ("colours", "text_backend")}
        np.savez_compressed(
            path, **arrays, text_backend=np.array(self.text_backend),
            colours_data=self.colours.data, colours_indices=self.colours.indices,
            colours_indptr=self.colours.indptr, colours_shape=np.array(self.colours.shape),
        )

    @classmethod
    def load(cls, path: Path | str = FEATURES_PATH) -> "FeatureStore":
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"{path} not found. Run: python -m scripts.build_index")
        z = np.load(path, allow_pickle=False)
        colours = sparse.csr_matrix(
            (z["colours_data"], z["colours_indices"], z["colours_indptr"]), shape=tuple(z["colours_shape"])
        )
        kwargs = {f.name: z[f.name] for f in fields(cls) if f.name not in ("colours", "text_backend")}
        return cls(**kwargs, colours=colours, text_backend=str(z["text_backend"]))

    def __len__(self) -> int:
        return len(self.ids)
