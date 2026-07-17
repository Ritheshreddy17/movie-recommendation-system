# Movie Recommendation System

Recommends movies to users two different ways — **collaborative
filtering** (based on what similar users liked) and **content-based
filtering** (based on genre similarity) — trained and evaluated on
real movie rating data.

## Dataset

The real **MovieLens ml-latest-small** dataset from GroupLens —
100,836 ratings from 610 users across 9,724 movies. This is a
well-known, widely used public dataset for recommender systems
research and coursework.

## Approach

### 1. Collaborative Filtering (matrix factorization)
- Builds a user-item ratings matrix, mean-centers it per user
- Applies **Truncated SVD** (50 latent factors) to learn hidden
  patterns in taste
- Predicts a rating for any user-movie pair by reconstructing the
  matrix from the learned factors

### 2. Content-Based Filtering
- Represents each movie's genres as a **TF-IDF** vector
- Recommends movies most similar in genre to a movie you specify,
  using cosine similarity

### 3. Hybrid recommendation function
- `recommend_for_user(user_id)` returns a real user's top-10 movie
  recommendations, automatically excluding movies they've already
  rated

## Project structure

```
movie_recommender/
├── requirements.txt
├── prepare_data.py        # downloads the real MovieLens dataset
├── recommender.py          # trains, evaluates, and demos both approaches
├── data/
│   └── movielens/
└── model/
    ├── results.json               # full metrics + example recommendations
    └── rmse_comparison.png
```

## Setup & running

```bash
pip install -r requirements.txt
python prepare_data.py     # downloads the dataset
python recommender.py      # trains both models, evaluates, prints example recommendations
```

To get recommendations for a **different user or movie**, open
`recommender.py` and change the `example_user` line or the
`content_recommend("Toy Story", ...)` call near the bottom, then
re-run — training takes under a second, so this is fast to experiment
with.

## Actual results from this run

- **Test RMSE: 0.932** (SVD collaborative filtering), evaluated on
  20,168 real held-out ratings
- This **beats both baselines**: predicting the global average rating
  (RMSE 1.049) and predicting each user's own average rating (RMSE
  0.950) — meaning the model is genuinely learning something about
  individual taste, not just guessing an average
- Content-based filtering correctly surfaces genre-similar movies —
  e.g. querying "Toy Story" returns other family/animated titles like
  *Antz*, *Toy Story 2*, and *Monsters, Inc.*

## Honest limitations (good Q&A talking points)

- **Cold start problem**: a brand-new user with no ratings, or a
  brand-new movie with no ratings yet, can't be handled by
  collaborative filtering — this is a well-known, fundamental
  limitation of the technique, not a bug.
- The content-based approach only uses **genres**, not plot, cast, or
  reviews — a lot of similar-genre movies can still feel very
  different, and this method wouldn't catch that.
- A production system would typically **combine both approaches**
  (a true hybrid model) and incorporate more signals — watch history,
  timestamps, implicit feedback — rather than relying on explicit
  star ratings alone.
