# Product Similarity Search

A service that takes an Amazon fashion product and returns the products most similar to it. It compares products on their text, category, brand, colour, price, rating and weight, and serves the results through a FastAPI endpoint packaged for Kubernetes.

Built for the SAP Machine Learning Engineer technical exercise ([original brief](https://github.com/punitmishra/sap-cxii-tech-ex-01)).

**Results at a glance**

| Metric | Value |
|---|---|
| Catalogue | 30,000 products (Amazon India fashion, 2020) |
| Search time | about 8 ms per query over all products, about 1.5 ms when cached |
| Results in the right category | 97.9% |
| Results within 25% of the price | 82.3% |
| Queries where a result is a real "customers also bought" item | 53.6% |
| Tests | 24 passing (cleaning, search and API) |

---

## Contents

1. [Quick start](#quick-start)
2. [API](#api)
3. [How it works](#how-it-works)
4. [What the data showed](#what-the-data-showed)
5. [Design decisions and trade offs](#design-decisions-and-trade-offs)
6. [Evaluation](#evaluation)
7. [Scaling beyond 30k products](#scaling-beyond-30k-products)
8. [Project structure](#project-structure)
9. [Limitations and next steps](#limitations-and-next-steps)

---

## Quick start

Requires Python 3.10 or later. Run every command from the repository root.

```bash
# 1. Environment
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-dev.txt

# 2. Data (the raw file is zipped in the repo)
cd data && unzip archive.zip && cd ..

# 3. Build the search index (about 3 minutes on a laptop CPU)
python -m scripts.build_index

# 4. Run the tests
python -m pytest -q

# 5. Try it in the terminal
python -m scripts.demo --explain

# 6. Start the API, then open http://localhost:8000/docs
python -m uvicorn app:app --reload
```

### Docker

The image copies in the index built in step 3, so the index needs to be built first.

```bash
docker build -t sap-product-similarity:latest .
docker run -p 8000:8000 sap-product-similarity:latest
```

### Kubernetes

Manifests for a local cluster (Docker Desktop, kind or minikube) are in `k8s/`.

```bash
kubectl apply -f k8s/
kubectl get pods                                   # wait for 2 pods to be Running
kubectl port-forward service/product-similarity 8000:80
```

---

## API

Interactive documentation is generated at `/docs`. The example product ID below is filled in there by default.

| Endpoint | Purpose |
|---|---|
| `GET /find_similar_products?product_id=...&num_similar=...` | The required endpoint. Returns a list of product IDs, most similar first. |
| `GET /find_similar_products/details?product_id=...&num_similar=...&explain=true` | The same results with name, brand, price, image and score. `explain=true` adds the score for each attribute. |
| `GET /health` | Status, product count, text model and weights. Used by the Kubernetes probes. |

```bash
curl "localhost:8000/find_similar_products?product_id=410c62298852e68f34c35560f2311e5a&num_similar=3"
# ["cefaedf1bd626a045fce2c3478a272e4","941d4e88865d3c59416d48226ff728c6","fd12b9bc28e44f707a118a3a9722f90e"]
```

**Error handling**

| Case | Response |
|---|---|
| Unknown `product_id` | `404 Not Found` |
| `num_similar` missing, below 1, above 100 or not a number | `422 Unprocessable Entity` |
| Index not loaded yet | `503 Service Unavailable` |

**Configuration** is through environment variables, so it can change without a rebuild:

| Variable | Default | Purpose |
|---|---|---|
| `SIMILARITY_WEIGHTS` | see [weights](#the-similarity-score) | JSON of attribute weights, for example `{"text": 0.5, "category": 0.3, "price": 0.2}`. Attributes left out get a weight of 0. |
| `CACHE_SIZE` | `4096` | Number of recent queries kept in memory |
| `FEATURES_PATH`, `CATALOGUE_PATH` | `artifacts/...` | Location of the built index |

---

## How it works

```mermaid
flowchart LR
    A[Raw .ldjson<br/>30k products] --> B[Clean<br/>src/data.py]
    B --> C[Build features<br/>src/features.py]
    C --> D[(artifacts/<br/>features.npz)]
    D --> E[Search<br/>src/search.py]
    E --> F[FastAPI<br/>app.py]
```

The work is split into an **offline** step and an **online** step.

**Offline** (`python -m scripts.build_index`) runs once:

1. **Clean** the raw data and fix the problems listed in [What the data showed](#what-the-data-showed).
2. **Embed** each product's text with the `all-MiniLM-L6-v2` sentence model. The text joins the product name, brand, colours and a readable category, for example `Sf Jeans By Pantaloons Men's Plain Slim fit T-Shirt | mens t shirts`.
3. **Encode** the other attributes as arrays: category and brand codes, a colour matrix, and log price, rating and log weight.
4. **Save** everything to `artifacts/features.npz`.

**Online** (the API) only loads that file. Queries arrive by product ID, so the service never needs to encode new text. This keeps PyTorch out of the Docker image and makes startup fast.

### The similarity score

For a query product *q* and a candidate *p*, each attribute gives a similarity between 0 and 1:

| Attribute | Similarity | Weight |
|---|---|---|
| text | cosine similarity of the two text embeddings | 0.35 |
| category | 1 if the same category, else 0 | 0.25 |
| price | `exp(-abs(log_price_q - log_price_p) / s)` | 0.15 |
| brand | 1 if the same brand, else 0 | 0.10 |
| colour | overlap of the two colour sets (Jaccard) | 0.08 |
| rating | `exp(-abs(rating_q - rating_p) / s)` | 0.04 |
| weight | `exp(-abs(log_weight_q - log_weight_p) / s)` | 0.03 |

Here *s* is the standard deviation of the values being compared (for example, of log price across the catalogue). Two products one standard deviation apart score 0.37.

The final score is the weighted average over the attributes **both products have**:

```
score(q, p) = Σ weight × similarity × known  /  Σ weight × known
```

`known` is 1 only when both products have the attribute. A missing value is skipped and its weight is shared by the others, rather than being counted as a mismatch. This is the fallback mechanism the brief asks for.

### Ranking

The service scores all 30,000 products at once with NumPy, then:

* removes the query product and any other listing with the same ASIN (the same item sold twice),
* returns the top results by score,
* breaks ties by higher rating, then more reviews, then product ID, so results are always the same.

---

## What the data showed

The full exploration is in `notebooks/01_data_exploration.ipynb`. These findings shaped the design:

| Attribute | Finding | Decision |
|---|---|---|
| Weight | 79% of rows hold the placeholder `999999999`. Some real values are errors, such as stockings listed at 113 kg. | Parse real values, drop anything over 3 kg, give weight a low weight. Known for 20.8% of products. |
| Price | Heavily skewed (₹39 to ₹9,988). 10% missing. | Use `log1p`. Fill gaps with the category median, but skip price in scoring for those products so an estimate never drives a match. |
| Rating | 7,450 products show 5.0, and 92% of those have no review count. | Treat rating as a weak signal. |
| Brand | 6,458 brands and 27% missing. When it is filled, the brand also appears in the product name 89% of the time. | Use brand in the text, and as an exact match score. Treat "Generic" as missing. |
| Colour | Only 20% filled. When filled, its colours appear in the product name only 11% of the time. A third of products with a blank field name a colour in the title. | Take colours from the field, else find them in the name with whole word matching. Coverage rises from 20% to 47%. |
| Category | Not in the brief's list, but the clearest signal of what a product is. 83% have a child category. | Use it as a strong attribute, with the browse node as a fallback. Coverage rises to 99.7%. |
| Duplicates | 471 repeated ASINs and 7,576 repeated names. | Exclude other listings of the same ASIN from results. |
| Price fields | The brief lists `price` and `sales_price`, but the data only has `sales_price`. | Treat both as `sales_price`. |

---

## Design decisions and trade offs

**1. Text embedding plus explicit attribute scores, not one or the other.**
A text embedding handles messy data well. It knows that "navy" is close to "blue", and it recovers a brand from the product name when the brand field is empty. On its own, though, it dilutes single words such as a colour, and it cannot explain itself. Explicit scores for category, brand, colour and price make each result explainable and tunable. The evaluation shows the combination gives the best balance: almost the same also bought hit rate as text alone, with far better category and price matches.

**2. MiniLM over `TF-IDF` for the text.**
`all-MiniLM-L6-v2` understands meaning, not just shared words, and it runs on a CPU. With the combined score, it beat a `TF-IDF` model on the also bought hit rate, category match and price match. `TF-IDF` remains available with `--backend tfidf` for environments without PyTorch.

**3. Exact search, not approximate.**
Scoring all 30,000 products takes about 8 ms. At this size an approximate index adds complexity and loses accuracy for no real gain. [Scaling beyond 30k products](#scaling-beyond-30k-products) explains when that changes and how the design adapts.

**4. Missing values are skipped, not penalised.**
Most attributes are sparse. Counting a missing colour as a mismatch would punish products for incomplete listings. The trade off is that a candidate with an unknown brand is not penalised while one with a different brand is. I accepted this because a known mismatch is real evidence and an unknown is not.

**5. Category as a heavily weighted attribute, not a hard filter.**
A filter would guarantee the right category but fail when a category is small or mislabelled. A weight of 0.25 keeps 97.9% of results in the right category while still allowing a strong match from a neighbouring one.

**6. Price compared as a ratio.**
Using log price means ₹300 against ₹600 counts the same as ₹3,000 against ₹6,000. This matches how shoppers think about price.

**7. All heavy work done offline.**
Embeddings are computed once and saved. The service only loads arrays and runs matrix arithmetic. It starts in seconds, uses about 220 MB of memory and needs no GPU.

**8. Dimensionality reduction.**
PCA was not needed, since 384 dimensions is already small enough for fast exact search. `t-SNE` was ruled out for search: it is a visualisation method, it cannot place new points, and it does not preserve the distances similarity depends on.

**9. Caching.**
Results are cached by `(product_id, num_similar)` in an LRU cache. Through the API, a repeated request drops from about 18 ms to 1.5 ms end to end. The cache is per process, which suits a catalogue that only changes when the index is rebuilt.

**10. Production details.**
The Docker image installs dependencies before copying code so rebuilds are fast, runs as a non root user and includes a health check. The Kubernetes deployment runs two replicas, sends traffic only once the index is loaded, restarts unresponsive pods and sets resource limits based on measured memory.

---

## Evaluation

There are no labels for "similar", so I used three checks. The most independent one uses the dataset's own **"other items customers buy"** column. It records what real customers bought, not anything the model saw. 81% of products have such a list.

For 1,000 random products that have such a list, the top 10 results were checked:

| Text model | Weights | Also bought hit | Also bought share | Same category | Price within 25% | ms per query |
|---|---|---|---|---|---|---|
| MiniLM | text only | 0.550 | 0.243 | 0.783 | 0.483 | 7.3 |
| MiniLM | attributes only | 0.225 | 0.039 | 0.918 | 0.823 | 8.5 |
| **MiniLM** | **combined (default)** | **0.536** | **0.198** | **0.979** | **0.823** | **8.5** |
| `TF-IDF` | text only | 0.477 | 0.215 | 0.825 | 0.465 | 5.0 |
| `TF-IDF` | combined | 0.519 | 0.211 | 0.974 | 0.764 | 5.4 |

*Also bought hit* is the share of queries where at least one result was a real "also bought" item. *Also bought share* is the average share of the 10 results that were.

**What this shows**

* Text alone finds slightly more "also bought" items, but 22% of its results are in the wrong category and only half are near the price.
* Attributes alone keep the category and price right, but miss what the product actually is.
* The combined score keeps almost the same hit rate as text alone (0.536 against 0.550) while putting 97.9% of results in the right category and 82.3% near the price. Fewer of its 10 results are "also bought" items (0.198 against 0.243), because it favours close matches over loosely related ones. It is the most balanced and the default.
* "Also bought" is close to, but not the same as, "similar". Customers also buy complementary items, so this metric understates true similarity.
* The category and price checks partly measure what the score is built to reward. They show the results are consistent, while the also bought check is the independent test of quality.

Reproduce the table with `python -m scripts.evaluate`.

---

## Scaling beyond 30k products

Exact search grows linearly with the catalogue. At millions of products it becomes too slow for a live API. The design would move to a two stage **retrieve and rerank** approach:

1. **Retrieve** a few hundred candidates with an approximate nearest neighbour index on the text embeddings. I would use HNSW through FAISS (Malkov and Yashunin, 2018, *Efficient and robust approximate nearest neighbor search using Hierarchical Navigable Small World graphs*). HNSW builds a layered graph where each search hops from coarse to fine neighbours. Search time grows roughly with the logarithm of the catalogue size, and recall typically stays above 95% with standard settings.
2. **Rerank** those candidates with the full weighted score from this project.

`SimilaritySearch.scores` already accepts a candidate list, so the reranking stage needs no changes. The weighted score cannot go inside the index directly, because skipping missing attributes makes it more than a single dot product. Retrieve and rerank keeps both speed and the explainable score.

---

## Project structure

```
app.py                     FastAPI service
src/
  data.py                  loading and cleaning (every rule from the EDA)
  features.py              text embeddings and attribute arrays, saved to artifacts/
  search.py                find_similar_products, scoring, ranking, explain
scripts/
  build_index.py           offline build: clean, embed, save
  evaluate.py              the evaluation table above
  demo.py                  readable results in the terminal (--explain for scores)
tests/                     24 tests: cleaning, search and API
notebooks/
  01_data_exploration.ipynb
k8s/                       Kubernetes deployment and service
Dockerfile, .dockerignore
requirements.txt           API runtime only (no PyTorch)
requirements-dev.txt       notebooks, index building and tests
```

---

## Limitations and next steps

* **Images.** Product images were left out. The links date from 2020 and many may no longer load, and downloading 30,000 images would dominate the build. They would fit in as an eighth attribute, using CLIP image embeddings, with the existing fallback handling products whose image fails.
* **Learned weights.** The weights were set by reasoning and checked with the evaluation. The "also bought" data could be used to learn them directly.
* **Near duplicate names.** Listings with identical names but different ASINs can fill the top results. A small name based deduplication step would increase variety.
* **Image size.** The image layers total about 650 MB, of which PyArrow, SciPy, pandas and NumPy take most. Storing the catalogue in a lighter format would allow dropping PyArrow, the largest at about 150 MB.
* **Kubernetes extras.** A horizontal pod autoscaler and a ConfigMap for the weights would be the next steps for a real deployment.
