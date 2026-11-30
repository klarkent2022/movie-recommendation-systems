# Movie Recommendation Systems

Three classic recommendation and clustering techniques implemented from scratch in Python with NumPy (and PySpark for clustering), applied to a MovieLens-style ratings dataset:

| Script | Technique | What it does |
|--------|-----------|--------------|
| [`collaborative filtering.py`](collaborative%20filtering.py) | User-based and item-based collaborative filtering | Recommends the top 5 movies for a given user |
| [`UV-decomposition.py`](UV-decomposition.py) | Matrix factorization (UV decomposition) | Predicts missing ratings for a test set |
| [`clustering-spark.py`](clustering-spark.py) | K-means style clustering on Spark | Computes the average cluster diameter for a given `k` |

<p align="center">
  <img src="docs/overview.svg" alt="Overview: ratings.txt becomes a utility matrix, then user-based CF, item-based CF and UV decomposition" width="100%">
</p>

---

## Table of contents

- [Repository structure](#repository-structure)
- [Datasets](#datasets)
- [Getting started](#getting-started)
- [1. Collaborative filtering](#1-collaborative-filtering)
- [2. UV decomposition](#2-uv-decomposition)
- [3. Clustering with Spark](#3-clustering-with-spark)
- [Known issues and limitations](#known-issues-and-limitations)
- [Ideas for improvement](#ideas-for-improvement)
- [References](#references)

---

## Repository structure

```
movie-recommendation-systems/
├── collaborative filtering.py   # User-based + item-based CF recommendations
├── UV-decomposition.py          # Rating prediction with UV matrix factorization
├── clustering-spark.py          # PySpark clustering, average cluster diameter
├── ratings.txt                  # Training ratings (89,992 rows)
├── ratings_test.txt             # Test pairs with the rating left blank (10,000 rows)
├── kmeans.txt                   # Points for the clustering script (4,601 x 58)
└── README.md
```

---

## Datasets

### `ratings.txt`

Comma-separated, one rating per line, in the MovieLens format:

```
userId,movieId,rating,timestamp
199,1172,3.5,1068822207
334,6377,4,1441198886
```

- **89,992 ratings**
- **671 users** with IDs `2` to `672` (contiguous)
- **8,753 distinct movies**
- Ratings from `0.5` to `5.0` in steps of `0.5`

The scripts map user and movie IDs to matrix rows and columns with lookup tables, so IDs do not need to be contiguous.

### `ratings_test.txt`

Same format, with the rating field empty. These are the pairs `UV-decomposition.py` predicts:

```
237,1209,,1109970597
204,1617,,1226321441
```

### `kmeans.txt`

4,601 whitespace-separated points with 58 numeric values each (same shape as the UCI Spambase dataset). Used only by `clustering-spark.py`.

---

## Getting started

### Requirements

- Python 3.x
- NumPy
- PySpark (only for `clustering-spark.py`)

```bash
pip install numpy pyspark
```

### Clone

```bash
git clone https://github.com/klarkent2022/movie-recommendation-systems.git
cd movie-recommendation-systems
```

---

## 1. Collaborative filtering

**File:** `collaborative filtering.py`

```bash
python3 "collaborative filtering.py" ratings.txt        # user 600 (default)
python3 "collaborative filtering.py" ratings.txt 42     # any other user
```

It runs in about 13 seconds.

The script builds a **utility matrix** (users x movies, `0` where a rating is missing), then normalizes it by subtracting each user's average rating from their known ratings. This removes the effect of generous vs. strict raters.

It then produces recommendations for **user 600** (or the user ID you pass), among movies with **ID 1000 or lower** that the user **has not rated yet**, in two ways. Users or movies whose normalized vector is all zeros (for example someone who gave every movie the same rating) have no defined cosine similarity and are skipped.

### User-based

1. Compute the **cosine similarity** between user 600's normalized rating vector and every other user's.
2. Take the **10 most similar users**.
3. For each candidate movie (ID up to 1000), predict a score as the **average rating** those 10 users gave it (ignoring users who did not rate it).
4. Print the **top 5** movies.

### Item-based

1. For each candidate movie (ID up to 1000), compute the **cosine similarity** between its normalized rating column and every movie with **ID above 1000**.
2. Take the **10 most similar movies**.
3. Predict a score as the **average rating user 600 gave** to those similar movies.
4. Print the **top 5** movies.

### Output

Ten lines: the first five are the user-based recommendations, the last five are item-based. Each line is a movie ID and its predicted score, separated by a tab:

```
<movieId>	<predicted score>
...
```

Ties are broken by the lower movie ID. For user 600, several movies tie at a predicted 5.0 because only one of the 10 similar users rated each of them, so the top 5 among those ties is decided by ID order. A similarity-weighted average or a minimum number of ratings per movie would separate them.

---

## 2. UV decomposition

**File:** `UV-decomposition.py`

```bash
python3 UV-decomposition.py ratings.txt ratings_test.txt
```

The idea is to approximate the (sparse) utility matrix `M` (users x movies) as the product of two thin matrices:

```
M  ≈  U · V        U: users x d,   V: d x movies,   d = 5
```

Each user and each movie is described by `d = 5` latent factors, and a missing rating is predicted by the dot product of the user's and the movie's factor vectors.

<p align="center">
  <img src="docs/uv-decomposition.svg" alt="Diagram of a sparse ratings matrix M approximated by U times V" width="100%">
</p>

### Steps

1. **Build the utility matrix** with missing entries marked as `inf` (a boolean mask of known ratings is used everywhere after this).
2. **Normalize** by subtracting each user's mean and then each movie's mean, over known ratings only. The removed means are saved in a `diff` matrix so they can be added back later.
3. **Initialize** `U` and `V` with small random values (normal, std 0.5, fixed seed).
4. **Train** for 30 iterations. Each iteration updates every element of `U` and then every element of `V` to the value that minimizes the regularized squared error, holding everything else fixed (closed-form coordinate descent, as in *Mining of Massive Datasets*, Section 9.4, plus L2 regularization):

   ```
   u_rs = Σ_j v_sj (m_rj − Σ_{k≠s} u_rk v_kj)  /  (Σ_j v_sj² + λ)
   ```

   where the sums only run over known ratings `m_rj`. The symmetric formula is used for `v_rs`. All users' `u_rs` for one factor `s` are independent of each other, so they are updated together with NumPy (same for each row of `V`), which makes a full run take about 15 seconds.
5. **Pick the best iteration**: RMSE on the known entries is recorded after every iteration, and the `U·V` with the lowest RMSE is kept.
6. **De-normalize** by adding `diff` back, then **clip** predictions to the valid 0.5 to 5 star range.
7. **Predict** every pair in the test file. Movies never seen in training get the overall average prediction.

### Output

Predictions are written to `output.txt` in the current directory, one CSV line per test pair:

```
userId,movieId,predicted_rating,timestamp
237,1209,4.44...,1109970597
```

### Settings

| Setting | Value | Where |
|---------|-------|-------|
| Latent factors `d` | `5` | `initialize(..., 5)` |
| Iterations | `30` | `train()` |
| Regularization `λ` | `10` | `LAMBDA` at the top of the file |
| Initialization | normal(0, 0.5), seed 0 | `initialize()` |

### How well it works

To check the model, it was trained on the first 81,000 rows of `ratings.txt` and scored on the remaining 8,992 rows:

<p align="center">
  <img src="docs/uv-rmse.svg" alt="Line chart of held-out RMSE for lambda 0.1, 1, 5, 10 and 20, with baselines" width="100%">
</p>

| Model | Held-out RMSE |
|-------|--------------:|
| Predict the overall mean rating | 1.065 |
| User mean + movie mean only (`diff`) | 0.935 |
| UV decomposition, `λ = 10` | **0.924** |

Without regularization the factors overfit movies that have only a handful of ratings and produce extreme predictions, which is why `λ` matters so much here.

---

## 3. Clustering with Spark

**File:** `clustering-spark.py`

```bash
spark-submit clustering-spark.py kmeans.txt <k>
# or
python3 clustering-spark.py kmeans.txt <k>
```

1. Load the points and pick `k` initial centroids with the **farthest-first** heuristic (start with the first point, then repeatedly add the point farthest from its nearest chosen centroid).
2. Broadcast the centroids and, in Spark, assign each point to its closest centroid.
3. Group points by cluster and compute each cluster's **diameter** (the largest distance between two of its points).
4. Print the **average diameter** over all clusters.

Running it for several `k` values (for example 1, 2, 4, 8, 16) shows how quickly clusters get tighter, which helps pick a sensible `k`. This script is the same as the one in the [k-means-clustering-using-spark](https://github.com/klarkent2022/k-means-clustering-using-spark) repository, which has more detail.

---

## Known issues and limitations

These are things worth knowing before reusing the code:

- **Settings in code.** The movie ID cutoff (1000), the 10 neighbours, `d = 5`, `λ = 10` and 30 iterations are set in the scripts.
- **Many ties in collaborative filtering**, as described above.
- **Best iteration is chosen on training RMSE.** A validation split would be a better way to pick the iteration and `λ`.
- **Item-based scoring** uses a plain average of the user's ratings for similar movies instead of a similarity-weighted average.

---

## Ideas for improvement

- Accept `d`, `λ`, the number of neighbours and the movie ID cutoff as command-line arguments.
- Tune `d` and `λ` together on a validation split, or switch to alternating least squares (ALS) or SGD.
- Use similarity-weighted averages in collaborative filtering.
- Evaluate with RMSE on a held-out split of `ratings.txt`.

---

## References

- J. Leskovec, A. Rajaraman, J. D. Ullman, *Mining of Massive Datasets*, Chapter 9: Recommendation Systems, and Chapter 7: Clustering.
- F. M. Harper, J. A. Konstan, "The MovieLens Datasets: History and Context", 2015.
- Y. Koren, R. Bell, C. Volinsky, "Matrix Factorization Techniques for Recommender Systems", 2009.
