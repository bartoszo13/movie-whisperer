"""Moduł rekomendacji Movie Whisperer (SCRUM-30).

Ładuje artefakty z notebooków 02–07 i udostępnia funkcje dla backendu i narzędzia `Recommend` agenta.
- użytkownik z ocenionymi filmami: model rankingowy z 07 (0,75 · model + 0,25 · nastrój),
- zimny start (bez ocen): wagi z 05 (0,6 · nastrój + 0,4 · jakość).
Mapowania kwestionariusza i progi są w models/recommender_config.json (05).

Przykład:
    from src.recommender import MovieRecommender

    rec = MovieRecommender()
    hits = rec.search_movies("interstellar")
    result = rec.recommend(
        answers={"mood": "przygodowy", "company": "znajomi", "time": "standardowo"},
        rated_movies=[(157336, 5), (286217, 5)],   # (id filmu z TMDB, ocena 1–5)
    )
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]

ANSWER_KEYS = {"mood": "mood_genres", "company": "company_rules", "time": "time_max_runtime"}

# cechy modelu rankingowego (07_Ranking_Model) – kolejność kolumn z `ranking_features`
RANKING_FEATURES = [
    "similarity",       # podobieństwo opisu do profilu użytkownika
    "max_similarity",   # podobieństwo do najbardziej podobnego lubianego filmu
    "quality",          # ważona ocena (0–1)
    "popularity",       # log(1 + liczba głosów)
    "cluster_bonus",    # 1, jeśli film jest w klastrze użytkownika
    "genre_match",      # zgodność gatunków z gatunkami lubianych filmów (cosinus)
    "year_diff",        # |rok filmu − średni rok lubianych filmów| / 10
]


@dataclass
class UserProfile:
    """Gust użytkownika z ocenionych filmów (indeksy = numery wierszy w `df`)."""

    seen_idx: list[int] = field(default_factory=list)
    liked_idx: list[int] = field(default_factory=list)
    vector: np.ndarray | None = None
    genre_pref: np.ndarray | None = None
    cluster: int | None = None

    @property
    def is_cold_start(self) -> bool:
        return self.vector is None


class MovieRecommender:
    def __init__(self, root: Path | str = PROJECT_ROOT):
        root = Path(root)
        processed, embeddings, models = root / "data" / "processed", root / "data" / "embeddings", root / "models"

        def read_json(name):
            return json.loads((models / name).read_text(encoding="utf-8"))

        self.df = pd.read_parquet(processed / "movies_processed.parquet").reset_index(drop=True)
        self.text_embeddings = np.load(embeddings / "text_embeddings.npy")
        self.genres_embeddings = np.load(embeddings / "genres_embeddings.npy")
        self.genre_names = np.load(embeddings / "genre_names.npy").tolist()
        self.valid_mask = np.load(embeddings / "valid_mask.npy")
        clusters = pd.read_parquet(processed / "movie_clusters.parquet")

        movie_ids = np.load(embeddings / "movie_ids.npy")
        if not ((self.df["id"].to_numpy() == movie_ids).all() and (clusters["id"].to_numpy() == movie_ids).all()):
            raise RuntimeError("Kolejność filmów nie zgadza się z embeddingami/klastrami – uruchom ponownie 03 i 04.")

        self.kmeans = joblib.load(models / "kmeans.pkl")
        self.kmeans_config = read_json("kmeans_config.json")
        self.cluster_profiles = {int(k): v for k, v in read_json("cluster_profiles.json").items()}
        self.config = read_json("recommender_config.json")

        # model rankingowy z 07 (przy pierwszym uruchomieniu 07 jeszcze go nie ma)
        self.ranker, self.ranker_config = None, None
        if (models / "ranker.pkl").exists():
            self.ranker = joblib.load(models / "ranker.pkl")
            self.ranker_config = read_json("ranker_config.json")

        self.df["cluster"] = clusters["cluster"].to_numpy()
        self.clusters = self.df["cluster"].to_numpy()
        self.id_to_idx = {int(mid): i for i, mid in enumerate(self.df["id"].to_numpy())}
        self.genre_idx = {g: i for i, g in enumerate(self.genre_names)}
        self.recommendable = self.df["is_recommendable"].to_numpy() & self.valid_mask

        # cechy filmów
        q = self.config["quality"]
        v = self.df["vote_count"].fillna(0)
        r = self.df["vote_average"].fillna(q["C"])
        weighted = v / (v + q["m"]) * r + q["m"] / (v + q["m"]) * q["C"]
        self.quality_score = ((weighted - q["lo"]) / (q["hi"] - q["lo"])).clip(0, 1).to_numpy()
        self.popularity = np.log1p(v.to_numpy()).astype(np.float32)
        years = self.df["release_year"].astype("float64")
        self.years = years.fillna(years.median()).to_numpy().astype(np.float32)
        norms = np.linalg.norm(self.genres_embeddings, axis=1, keepdims=True)
        self.genres_normalized = self.genres_embeddings / np.maximum(norms, 1e-9)

    # filmy i kwestionariusz

    def search_movies(self, query: str, limit: int = 10) -> list[dict]:
        """Filmy, których tytuł zawiera `query` (autouzupełnianie), od najpopularniejszych."""
        q = query.lower().strip()
        if not q:
            return []
        hits = self.df[self.df["title"].str.lower().str.contains(q, regex=False, na=False)]
        hits = hits.sort_values("vote_count", ascending=False).head(limit)
        return [{"id": int(row.id), "title": row.display_title} for row in hits.itertuples()]

    def get_movie(self, movie_id: int) -> dict:
        """Szczegóły filmu po id z TMDB."""
        if int(movie_id) not in self.id_to_idx:
            raise KeyError(f"Nie ma filmu o id {movie_id}")
        row = self.df.iloc[self.id_to_idx[int(movie_id)]]

        def opt(value, cast):
            return None if pd.isna(value) else cast(value)

        return {
            "id": int(row["id"]),
            "title": row["title"],
            "display_title": row["display_title"],
            "year": opt(row["release_year"], int),
            "overview": row["overview"],
            "genres": list(row["genres_list"]),
            "keywords": list(row["keywords_list"]),
            "directors": list(row["directors"]),
            "cast": list(row["top_cast"]),
            "runtime": opt(row["runtime"], int),
            "vote_average": opt(row["vote_average"], float),
            "vote_count": opt(row["vote_count"], int),
            "imdb_id": row["imdb_id"],
            "cluster": int(row["cluster"]),
        }

    def questionnaire_options(self) -> dict:
        """Dozwolone odpowiedzi kwestionariusza."""
        return {key: list(self.config[cfg_key]) for key, cfg_key in ANSWER_KEYS.items()}

    def genre_vector(self, genres) -> np.ndarray:
        vec = np.zeros(len(self.genre_names), dtype=np.float32)
        for g in genres:
            vec[self.genre_idx[g]] = 1.0
        return vec

    #profil użytkownika

    def build_user_profile(self, rated_movies) -> UserProfile:
        """rated_movies: lista (id z TMDB, ocena 1–5). Oceny 4–5 przyciągają, 1–2 lekko odpychają."""
        profile = UserProfile()
        vec_idx, weights = [], []

        for mid, rating in rated_movies:
            i = self.id_to_idx.get(int(mid))
            if i is None:
                continue
            profile.seen_idx.append(i)
            if not self.valid_mask[i] or 2 < rating < 4:
                continue
            if rating >= 4:
                profile.liked_idx.append(i)
            vec_idx.append(i)
            weights.append(rating - 3.0 if rating >= 4 else -0.5 * (3.0 - rating))

        if not profile.liked_idx:
            return profile
        vec = (np.array(weights, dtype=np.float32)[:, None] * self.text_embeddings[vec_idx]).sum(axis=0)
        if np.linalg.norm(vec) == 0:
            return profile

        profile.vector = vec / np.linalg.norm(vec)
        profile.genre_pref = self.genres_embeddings[profile.liked_idx].mean(axis=0)

        g = profile.genre_pref / (np.linalg.norm(profile.genre_pref) or 1.0)
        x = np.hstack([profile.vector * self.kmeans_config["text_weight"],
                       g * self.kmeans_config["genres_weight"]]).astype("float32")[None, :]
        profile.cluster = int(self.kmeans.predict(x)[0])
        return profile

    #filtry i scoring

    def candidate_mask(self, answers: dict, exclude_idx=()) -> np.ndarray:
        cfg = self.config
        runtime = self.df["runtime"]
        mask = self.recommendable.copy()
        mask &= runtime.fillna(90).to_numpy() >= cfg["min_runtime"]
        mask &= self.df["vote_average"].fillna(0).to_numpy() >= cfg["min_rating"]

        max_runtime = cfg["time_max_runtime"].get(answers.get("time"))
        if max_runtime:
            mask &= runtime.fillna(0).to_numpy() <= max_runtime

        rules = cfg["company_rules"].get(answers.get("company"), cfg["company_rules"]["sam"])
        if rules["exclude"]:
            mask &= (self.genres_embeddings @ self.genre_vector(rules["exclude"])) == 0
        if rules["require_any"]:
            mask &= (self.genres_embeddings @ self.genre_vector(rules["require_any"])) > 0

        mask[list(exclude_idx)] = False
        return mask

    def ranking_features(self, profile: UserProfile) -> np.ndarray:
        """Macierz cech (filmy × RANKING_FEATURES) dla użytkownika z profilem."""
        similarity = self.text_embeddings @ profile.vector
        max_similarity = (self.text_embeddings @ self.text_embeddings[profile.liked_idx].T).max(axis=1)
        cluster_bonus = (self.clusters == profile.cluster).astype(np.float32)
        genre_match = self.genres_normalized @ (profile.genre_pref / (np.linalg.norm(profile.genre_pref) or 1.0))
        year_diff = np.abs(self.years - self.years[profile.liked_idx].mean()) / 10

        return np.column_stack([similarity, max_similarity, self.quality_score, self.popularity,
                                cluster_bonus, genre_match, year_diff]).astype(np.float32)

    def score_movies(self, profile: UserProfile, answers: dict):
        """Zwraca (wynik łączny, składniki) dla wszystkich filmów."""
        cfg = self.config
        rules = cfg["company_rules"].get(answers.get("company"), cfg["company_rules"]["sam"])
        mood_overlap = self.genres_embeddings @ self.genre_vector(cfg["mood_genres"].get(answers.get("mood"), []))
        boost_overlap = self.genres_embeddings @ self.genre_vector(rules["boost"])
        genre_score = 0.8 * np.minimum(mood_overlap, 2) / 2 + 0.2 * np.minimum(boost_overlap, 1)

        if profile.is_cold_start:
            w = cfg["weights_cold_start"]
            total = w["genre"] * genre_score + w["quality"] * self.quality_score
            return total, {"genre": genre_score, "quality": self.quality_score}

        if self.ranker is None:
            raise RuntimeError("Brak models/ranker.pkl – uruchom 07_Ranking_Model.")
        logits = self.ranker.decision_function(self.ranking_features(profile))
        lo, hi = logits[self.recommendable].min(), logits[self.recommendable].max()
        model_score = np.clip((logits - lo) / (hi - lo), 0, 1)

        w = self.ranker_config
        total = w["model_weight"] * model_score + w["genre_weight"] * genre_score
        return total, {"model": model_score, "genre": genre_score, "quality": self.quality_score}

    def diversify(self, ranked_idx, k: int, max_per_cluster: int) -> list[int]:
        """Najlepsze filmy, ale najwyżej `max_per_cluster` z jednego klastra."""
        picked, counts = [], Counter()
        for i in ranked_idx:
            if counts[self.clusters[i]] < max_per_cluster:
                picked.append(int(i))
                counts[self.clusters[i]] += 1
                if len(picked) == k:
                    return picked
        return picked + [int(i) for i in ranked_idx if i not in picked][:k - len(picked)]

    def explain(self, i: int, profile: UserProfile, answers: dict) -> list[str]:
        reasons = []
        if profile.liked_idx:
            sims = self.text_embeddings[profile.liked_idx] @ self.text_embeddings[i]
            best = int(np.argmax(sims))
            if sims[best] > 0.35:
                reasons.append(f"podobny do „{self.df['display_title'].iat[profile.liked_idx[best]]}”")

        wanted = set(self.config["mood_genres"].get(answers.get("mood"), []))
        matched = [g for g in self.df["genres_list"].iat[i] if g in wanted]
        if matched:
            reasons.append("pasuje do nastroju: " + ", ".join(matched))
        if self.quality_score[i] > 0.7:
            reasons.append(f"wysoko oceniany ({self.df['vote_average'].iat[i]:.1f}/10)")
        if profile.cluster is not None and self.clusters[i] == profile.cluster:
            reasons.append("z Twojej grupy filmów")
        return reasons

    # główne API

    def recommend(self, answers: dict | None = None, rated_movies=(), k: int = 10) -> dict:
        """Rekomendacje gotowe do JSON (backend / narzędzie agenta).

        answers: {"mood": ..., "company": ..., "time": ...} – wartości z questionnaire_options()
        rated_movies: lista (id filmu z TMDB, ocena 1–5)
        """
        answers = answers or {}
        for key, cfg_key in ANSWER_KEYS.items():
            if answers.get(key) is not None and answers[key] not in self.config[cfg_key]:
                raise ValueError(f"Nieznana odpowiedź {key}={answers[key]!r}. "
                                 f"Dozwolone: {', '.join(self.config[cfg_key])}")

        profile = self.build_user_profile(rated_movies)
        mask = self.candidate_mask(answers, exclude_idx=profile.seen_idx)
        n_candidates = int(mask.sum())

        movies = []
        if n_candidates:
            total, components = self.score_movies(profile, answers)
            total = np.where(mask, total, -np.inf)
            pool = min(self.config["pool"], n_candidates)
            top = np.argpartition(-total, pool - 1)[:pool]
            top = top[np.argsort(-total[top])]

            for i in self.diversify(top, k, self.config["max_per_cluster"]):
                movie = self.get_movie(self.df["id"].iat[i])
                movie["score"] = round(float(total[i]), 4)
                movie["score_components"] = {name: round(float(v[i]), 4) for name, v in components.items()}
                movie["reasons"] = self.explain(i, profile, answers)
                movies.append(movie)

        viewer_type = None
        if profile.cluster is not None:
            p = self.cluster_profiles[profile.cluster]
            viewer_type = {"cluster": profile.cluster, "name": p.get("name"),
                           "top_genres": p["top_genres"], "examples": p["examples"]}

        return {"cold_start": profile.is_cold_start, "viewer_type": viewer_type,
                "n_candidates": n_candidates, "movies": movies}
