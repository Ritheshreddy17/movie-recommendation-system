"""
Movie Recommendation System
Dataset: Real MovieLens ml-latest-small (100,836 ratings, 610 users, 9,724 movies)
Source:  https://github.com/andres-alcala-gtz/movielens (official GroupLens MovieLens data)

Two approaches, evaluated on a real held-out test split:
  1. Collaborative Filtering  -> Matrix Factorization (Truncated SVD on the user-item matrix)
  2. Content-Based Filtering  -> TF-IDF over movie genres + cosine similarity
"""

import json
import time
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity, linear_kernel
from sklearn.metrics import mean_squared_error, mean_absolute_error

np.random.seed(42)

RATINGS_PATH = "data/movielens/ratings.csv"
MOVIES_PATH = "data/movielens/movies.csv"

ratings = pd.read_csv(RATINGS_PATH)
movies = pd.read_csv(MOVIES_PATH)

print(f"Loaded {len(ratings):,} ratings from {ratings['userId'].nunique():,} users "
      f"on {ratings['movieId'].nunique():,} movies")

# ---------------------------------------------------------------------------
# Train / test split (per-user, 80/20) on real rating events
# ---------------------------------------------------------------------------
train_df, test_df = train_test_split(ratings, test_size=0.2, random_state=42, stratify=None)
print(f"Train: {len(train_df):,} ratings | Test: {len(test_df):,} ratings")

# ---------------------------------------------------------------------------
# Build the user-item rating matrix (train only, mean-centered per user)
# ---------------------------------------------------------------------------
user_ids = sorted(ratings["userId"].unique())
movie_ids = sorted(ratings["movieId"].unique())
user_index = {u: i for i, u in enumerate(user_ids)}
movie_index = {m: i for i, m in enumerate(movie_ids)}

n_users, n_movies = len(user_ids), len(movie_ids)
train_matrix = np.zeros((n_users, n_movies))
mask = np.zeros((n_users, n_movies), dtype=bool)

for row in train_df.itertuples():
    u, m, r = user_index[row.userId], movie_index[row.movieId], row.rating
    train_matrix[u, m] = r
    mask[u, m] = True

user_means = np.array([
    train_matrix[u][mask[u]].mean() if mask[u].any() else ratings["rating"].mean()
    for u in range(n_users)
])
global_mean = train_df["rating"].mean()

centered = train_matrix.copy()
for u in range(n_users):
    centered[u][mask[u]] -= user_means[u]

# ---------------------------------------------------------------------------
# 1) Collaborative filtering via Truncated SVD (matrix factorization)
# ---------------------------------------------------------------------------
N_FACTORS = 50
svd = TruncatedSVD(n_components=N_FACTORS, random_state=42)
t0 = time.time()
user_factors = svd.fit_transform(centered)
item_factors = svd.components_.T
svd_time = time.time() - t0
print(f"SVD training time: {svd_time:.2f}s | explained variance: {svd.explained_variance_ratio_.sum():.3f}")

pred_matrix = user_factors @ item_factors.T
for u in range(n_users):
    pred_matrix[u] += user_means[u]
pred_matrix = np.clip(pred_matrix, 0.5, 5.0)

# Evaluate collaborative filtering on the real held-out test ratings
cf_preds, cf_actuals = [], []
for row in test_df.itertuples():
    if row.userId in user_index and row.movieId in movie_index:
        u, m = user_index[row.userId], movie_index[row.movieId]
        cf_preds.append(pred_matrix[u, m])
        cf_actuals.append(row.rating)

cf_rmse = float(np.sqrt(mean_squared_error(cf_actuals, cf_preds)))
cf_mae = float(mean_absolute_error(cf_actuals, cf_preds))
print(f"Collaborative Filtering (SVD)  -> RMSE: {cf_rmse:.4f}  MAE: {cf_mae:.4f}  (n={len(cf_preds):,} test ratings)")

# Baseline: always predict the global mean rating (sanity check / comparison point)
baseline_preds = [global_mean] * len(cf_actuals)
baseline_rmse = float(np.sqrt(mean_squared_error(cf_actuals, baseline_preds)))
baseline_mae = float(mean_absolute_error(cf_actuals, baseline_preds))
print(f"Baseline (global mean)         -> RMSE: {baseline_rmse:.4f}  MAE: {baseline_mae:.4f}")

# Baseline: user's own mean rating
user_mean_preds = [user_means[user_index[uid]] for uid in test_df["userId"] if uid in user_index]
user_mean_actuals = [r for uid, r in zip(test_df["userId"], test_df["rating"]) if uid in user_index]
user_mean_rmse = float(np.sqrt(mean_squared_error(user_mean_actuals, user_mean_preds)))
user_mean_mae = float(mean_absolute_error(user_mean_actuals, user_mean_preds))
print(f"Baseline (user mean)           -> RMSE: {user_mean_rmse:.4f}  MAE: {user_mean_mae:.4f}")

# ---------------------------------------------------------------------------
# 2) Content-based filtering via TF-IDF on genres
# ---------------------------------------------------------------------------
movies_cb = movies.copy()
movies_cb["genres_clean"] = movies_cb["genres"].str.replace("|", " ", regex=False)
movies_cb = movies_cb.reset_index(drop=True)
movie_id_to_row = {mid: i for i, mid in enumerate(movies_cb["movieId"])}

tfidf = TfidfVectorizer(stop_words="english")
tfidf_matrix = tfidf.fit_transform(movies_cb["genres_clean"])
print(f"TF-IDF matrix shape: {tfidf_matrix.shape}")

cosine_sim = linear_kernel(tfidf_matrix, tfidf_matrix)

def content_recommend(title_substring, top_n=10):
    matches = movies_cb[movies_cb["title"].str.contains(title_substring, case=False, na=False, regex=False)]
    if matches.empty:
        return None, []
    idx = matches.index[0]
    sim_scores = list(enumerate(cosine_sim[idx]))
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
    sim_scores = [s for s in sim_scores if s[0] != idx][:top_n]
    recs = movies_cb.iloc[[s[0] for s in sim_scores]][["title", "genres"]].copy()
    recs["similarity"] = [round(s[1], 4) for s in sim_scores]
    return movies_cb.loc[idx, "title"], recs

# ---------------------------------------------------------------------------
# Hybrid: top-N recommendations for a real user using SVD predicted ratings,
# excluding movies they've already rated
# ---------------------------------------------------------------------------
def recommend_for_user(user_id, top_n=10):
    u = user_index[user_id]
    rated_movie_ids = set(ratings[ratings["userId"] == user_id]["movieId"])
    scores = pred_matrix[u].copy()
    for mid in rated_movie_ids:
        if mid in movie_index:
            scores[movie_index[mid]] = -np.inf
    top_idx = np.argsort(scores)[::-1][:top_n]
    rec_movie_ids = [movie_ids[i] for i in top_idx]
    rec_scores = [float(scores[i]) for i in top_idx]
    recs = movies[movies["movieId"].isin(rec_movie_ids)].copy()
    recs["predicted_rating"] = recs["movieId"].map(dict(zip(rec_movie_ids, rec_scores)))
    recs = recs.sort_values("predicted_rating", ascending=False)
    return recs[["title", "genres", "predicted_rating"]]

# ---------------------------------------------------------------------------
# Save results
# ---------------------------------------------------------------------------
example_user = int(user_ids[0])
example_recs = recommend_for_user(example_user, top_n=10)

example_title, content_recs = content_recommend("Toy Story", top_n=10)

results = {
    "dataset": {
        "n_ratings": int(len(ratings)),
        "n_users": int(ratings["userId"].nunique()),
        "n_movies": int(ratings["movieId"].nunique()),
        "n_train": int(len(train_df)),
        "n_test": int(len(test_df)),
    },
    "collaborative_filtering": {
        "method": "Truncated SVD matrix factorization",
        "n_factors": N_FACTORS,
        "training_time_seconds": svd_time,
        "explained_variance_ratio": float(svd.explained_variance_ratio_.sum()),
        "test_rmse": cf_rmse,
        "test_mae": cf_mae,
        "n_test_ratings_evaluated": len(cf_preds),
    },
    "baselines": {
        "global_mean_rmse": baseline_rmse,
        "global_mean_mae": baseline_mae,
        "user_mean_rmse": user_mean_rmse,
        "user_mean_mae": user_mean_mae,
    },
    "content_based": {
        "method": "TF-IDF on genres + cosine similarity",
        "example_query": example_title,
        "example_recommendations": content_recs.to_dict("records"),
    },
    "example_user_recommendations": {
        "user_id": example_user,
        "recommendations": example_recs.to_dict("records"),
    },
}

import os
os.makedirs("model", exist_ok=True)
with open("model/results.json", "w") as f:
    json.dump(results, f, indent=2)

print("\n=== Example: Top 10 recommendations for user", example_user, "===")
print(example_recs.to_string(index=False))

print("\n=== Example: Movies similar to 'Toy Story' (content-based) ===")
print(content_recs.to_string(index=False))

print("\nDone. Results saved to results.json")
