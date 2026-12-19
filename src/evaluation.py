"""Wspólny kod ewaluacji offline na MovieLens (używany w 06_Evaluation i 07_Ranking_Model).

Protokół: oceny każdego użytkownika sortujemy po czasie – pierwsze 80% to historia (profil),
ostatnie 20% to test. Film z testu oceniony na >= 4 jest trafny. Użytkownicy są dzieleni
na dwie rozłączne połowy: walidacyjną (dobór wag / uczenie) i testową (końcowe porównanie).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .recommender import PROJECT_ROOT, MovieRecommender

TEST_FRAC = 0.2
MIN_RATINGS = 20
LIKE_THRESHOLD = 4.0
K = 10


def load_movielens(rec: MovieRecommender, raw_path: Path | str = PROJECT_ROOT / "data" / "raw") -> pd.DataFrame:
    """Oceny MovieLens (ratings_small) połączone z filmami z naszego zbioru (kolumny tmdbId, idx)."""
    raw_path = Path(raw_path)
    ratings = pd.read_csv(raw_path / "ratings_small.csv")
    links = pd.read_csv(raw_path / "links_small.csv").dropna(subset=["tmdbId"])
    links["tmdbId"] = links["tmdbId"].astype("int64")

    ratings = ratings.merge(links[["movieId", "tmdbId"]], on="movieId")
    ratings = ratings[ratings["tmdbId"].isin(list(rec.id_to_idx))].copy()
    ratings["idx"] = ratings["tmdbId"].map(rec.id_to_idx)
    ratings = ratings[rec.valid_mask[ratings["idx"].to_numpy()]]
    return ratings.drop_duplicates(subset=["userId", "idx"])


def split_users(ratings: pd.DataFrame, eval_pool: np.ndarray):
    """Zwraca (users, val_users, test_users).

    users[u] = {"train": [(tmdbId, ocena)], "train_idx": array, "relevant": set(idx),
                "test": DataFrame z ocenami testowymi}
    """
    users = {}
    for user_id, g in ratings.groupby("userId"):
        if len(g) < MIN_RATINGS:
            continue
        g = g.sort_values("timestamp")
        n_test = max(1, int(len(g) * TEST_FRAC))
        train, test = g.iloc[:-n_test], g.iloc[-n_test:]

        relevant = {i for i in test.loc[test["rating"] >= LIKE_THRESHOLD, "idx"] if eval_pool[i]}
        if not relevant:
            continue

        users[user_id] = {
            "train": list(zip(train["tmdbId"], train["rating"])),
            "train_idx": train["idx"].to_numpy(),
            "relevant": relevant,
            "test": test,
        }

    user_ids = sorted(users)
    return users, user_ids[::2], user_ids[1::2]


def top_k(rec: MovieRecommender, scores, exclude_idx, eval_pool, k=K, use_diversify=False):
    """10 filmów do polecenia"""
    scores = np.where(eval_pool, scores, -np.inf).astype(np.float64)
    scores[exclude_idx] = -np.inf
    if use_diversify:
        cand = np.argpartition(-scores, 300)[:300]
        cand = cand[np.argsort(-scores[cand])]
        return np.array(rec.diversify(cand, k, max_per_cluster=rec.config["max_per_cluster"]))
    top = np.argpartition(-scores, k)[:k]
    return top[np.argsort(-scores[top])]


def intra_list_diversity(rec: MovieRecommender, items) -> float:
    """jak różnorodna jest lista"""
    e = rec.text_embeddings[items]
    n = len(items)
    return float(1 - ((e @ e.T).sum() - n) / (n * (n - 1)))


def evaluate(rec: MovieRecommender, score_fn, users: dict, user_list, eval_pool,
             k=K, use_diversify=False) -> pd.Series:
    """Średnie metryki @k dla użytkowników `user_list`. score_fn(train) -> wynik dla każdego filmu."""
    rows, recommended = [], set()

    for u in user_list:
        data = users[u]
        recs = top_k(rec, score_fn(data["train"]), data["train_idx"], eval_pool, k, use_diversify)
        recommended.update(recs.tolist())

        relevant = data["relevant"]
        hit_flags = [i in relevant for i in recs]
        hits = sum(hit_flags)
        dcg = sum(1 / np.log2(r + 2) for r, h in enumerate(hit_flags) if h)
        idcg = sum(1 / np.log2(r + 2) for r in range(min(k, len(relevant))))

        rows.append({
            "precision": hits / k,
            "recall": hits / len(relevant),
            "ndcg": dcg / idcg,
            "hit_rate": float(hits > 0),
            "diversity": intra_list_diversity(rec, recs),
            "n_clusters": len(set(rec.clusters[recs])),
        })

    result = pd.DataFrame(rows).mean()
    result["coverage"] = len(recommended) / eval_pool.sum()
    return result
