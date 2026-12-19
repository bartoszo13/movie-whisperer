"""Moduł rekomendacji Movie Whisperer (SCRUM-30).

Ładuje artefakty przygotowane w notebookach 02–07 i udostępnia gotowe funkcje dla backendu
i dla narzędzia `Recommend` agenta. Mapowania kwestionariusza, wagi i progi są czytane
z models/recommender_config.json (05). Jeśli istnieje models/ranker.pkl (07), wynik filmu liczy
wytrenowany model rankingowy (0,75 · model + 0,25 · nastrój); bez niego – ręczne wagi z 05.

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

# cechy modelu rankingowego (07_Ranking_Model) – kolejność kolumn macierzy z `ranking_features`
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
    """Gust użytkownika zbudowany z ocenionych filmów (indeksy to numery wierszy w `df`)."""

    seen_idx: list[int] = field(default_factory=list)
    liked_idx: list[int] = field(default_factory=list)
    vector: np.ndarray | None = None
    genre_pref: np.ndarray | None = None
    cluster: int | None = None

    @property
    def is_cold_start(self) -> bool:
        return self.vector is None


class MovieRecommender:
    """Rekomender hybrydowy: podobieństwo opisów + kwestionariusz + jakość + klastry K-Means."""

    def __init__(self, root: Path | str = PROJECT_ROOT):
        root = Path(root)
        processed = root / "data" / "processed"
        embeddings = root / "data" / "embeddings"
        models = root / "models"

        self.df = pd.read_parquet(processed / "movies_processed.parquet").reset_index(drop=True)
        self.text_embeddings = np.load(embeddings / "text_embeddings.npy")
        self.genres_embeddings = np.load(embeddings / "genres_embeddings.npy")
        self.genre_names = np.load(embeddings / "genre_names.npy").tolist()
        self.valid_mask = np.load(embeddings / "valid_mask.npy")
        movie_ids = np.load(embeddings / "movie_ids.npy")
        clusters = pd.read_parquet(processed / "movie_clusters.parquet")

        if not (self.df["id"].to_numpy() == movie_ids).all():
            raise RuntimeError("Kolejność filmów różni się od embeddingów – uruchom ponownie 03 i 04.")
        if not (clusters["id"].to_numpy() == movie_ids).all():
            raise RuntimeError("Kolejność filmów różni się od klastrów – uruchom ponownie 04.")

        self.kmeans = joblib.load(models / "kmeans.pkl")
        self.kmeans_config = json.loads((models / "kmeans_config.json").read_text(encoding="utf-8"))
        self.cluster_profiles = {
            int(k): v
            for k, v in json.loads((models / "cluster_profiles.json").read_text(encoding="utf-8")).items()
        }
        self.config = json.loads((models / "recommender_config.json").read_text(encoding="utf-8"))

        self.df["cluster"] = clusters["cluster"].to_numpy()
        self.clusters = self.df["cluster"].to_numpy()
        self.id_to_idx = {int(mid): i for i, mid in enumerate(self.df["id"].to_numpy())}
        self.genre_idx = {g: i for i, g in enumerate(self.genre_names)}
        self.recommendable = self.df["is_recommendable"].to_numpy() & self.valid_mask

        q = self.config["quality"]
        v = self.df["vote_count"].fillna(0)
        r = self.df["vote_average"].fillna(q["C"])
        weighted = v / (v + q["m"]) * r + q["m"] / (v + q["m"]) * q["C"]
        self.df["weighted_rating"] = weighted
        self.quality_score = ((weighted - q["lo"]) / (q["hi"] - q["lo"])).clip(0, 1).to_numpy()

        self.popularity = np.log1p(self.df["vote_count"].fillna(0).to_numpy()).astype(np.float32)
        years = self.df["release_year"].astype("float64")
        self.years = years.fillna(years.median()).to_numpy().astype(np.float32)
        self.genres_normalized = self.genres_embeddings / np.maximum(
            np.linalg.norm(self.genres_embeddings, axis=1, keepdims=True), 1e-9)

        # model rankingowy z 07 (opcjonalny – bez niego działają ręczne wagi z 05)
        self.ranker = None
        self.ranker_config = None
        ranker_path, ranker_cfg_path = models / "ranker.pkl", models / "ranker_config.json"
        if ranker_path.exists() and ranker_cfg_path.exists():
            self.ranker_config = json.loads(ranker_cfg_path.read_text(encoding="utf-8"))
            if self.ranker_config["features"] != RANKING_FEATURES:
                raise RuntimeError("Cechy w ranker_config.json różnią się od RANKING_FEATURES – uruchom ponownie 07.")
            self.ranker = joblib.load(ranker_path)

    # ------------------------------------------------------------------ wyszukiwanie

    def search_movies(self, query: str, limit: int = 10) -> list[dict]:
        """Filmy, których tytuł zawiera `query` (do autouzupełniania), od najpopularniejszych."""
        q = query.lower().strip()
        if not q:
            return []
        hits = self.df[self.df["title"].str.lower().str.contains(q, regex=False, na=False)]
        hits = hits.sort_values("vote_count", ascending=False).head(limit)
        return [{"id": int(row.id), "title": row.display_title} for row in hits.itertuples()]

    def get_movie(self, movie_id: int) -> dict:
        """Szczegóły filmu (np. dla agenta, który rozmawia o wybranym filmie)."""
        i = self.id_to_idx.get(int(movie_id))
        if i is None:
            raise KeyError(f"Nie ma filmu o id {movie_id}")
        return self._movie_dict(i)

    def _movie_dict(self, i: int) -> dict:
        row = self.df.iloc[i]
        return {
            "id": int(row["id"]),
            "title": row["title"],
            "display_title": row["display_title"],
            "year": None if pd.isna(row["release_year"]) else int(row["release_year"]),
            "overview": row["overview"],
            "genres": list(row["genres_list"]),
            "keywords": list(row["keywords_list"]),
            "directors": list(row["directors"]),
            "cast": list(row["top_cast"]),
            "runtime": None if pd.isna(row["runtime"]) else int(row["runtime"]),
            "vote_average": None if pd.isna(row["vote_average"]) else float(row["vote_average"]),
            "vote_count": None if pd.isna(row["vote_count"]) else int(row["vote_count"]),
            "imdb_id": row["imdb_id"],
            "cluster": int(row["cluster"]),
        }

    # ------------------------------------------------------------------ kwestionariusz

    def questionnaire_options(self) -> dict:
        """Dozwolone odpowiedzi kwestionariusza (np. do zbudowania formularza)."""
        return {key: list(self.config[cfg_key]) for key, cfg_key in ANSWER_KEYS.items()}

    def _validate_answers(self, answers: dict) -> None:
        for key, cfg_key in ANSWER_KEYS.items():
            value = answers.get(key)
            if value is not None and value not in self.config[cfg_key]:
                allowed = ", ".join(self.config[cfg_key])
                raise ValueError(f"Nieznana odpowiedź {key}={value!r}. Dozwolone: {allowed}")

    def _company_rules(self, answers: dict) -> dict:
        rules = self.config["company_rules"]
        return rules.get(answers.get("company"), rules["sam"])

    def genre_vector(self, genres) -> np.ndarray:
        vec = np.zeros(len(self.genre_names), dtype=np.float32)
        for g in genres:
            vec[self.genre_idx[g]] = 1.0
        return vec

    # ------------------------------------------------------------------ profil użytkownika

    def build_user_profile(self, rated_movies) -> UserProfile:
        """rated_movies: lista (id filmu z TMDB, ocena 1–5). Oceny 4–5 przyciągają, 1–2 lekko odpychają."""
        profile = UserProfile()
        vec_idx, weights = [], []

        for mid, rating in rated_movies:
            i = self.id_to_idx.get(int(mid))
            if i is None:
                continue
            profile.seen_idx.append(i)
            if not self.valid_mask[i]:
                continue

            if rating >= 4:
                w = rating - 3.0
                profile.liked_idx.append(i)
            elif rating <= 2:
                w = -0.5 * (3.0 - rating)
            else:
                continue
            vec_idx.append(i)
            weights.append(w)

        if not profile.liked_idx:
            return profile

        w = np.array(weights, dtype=np.float32)[:, None]
        vec = (w * self.text_embeddings[vec_idx]).sum(axis=0)
        norm = np.linalg.norm(vec)
        if norm == 0:
            return profile
        profile.vector = vec / norm

        genre_pref = self.genres_embeddings[profile.liked_idx].mean(axis=0)
        profile.genre_pref = genre_pref

        g = genre_pref / (np.linalg.norm(genre_pref) or 1.0)
        x = np.hstack([
            profile.vector * self.kmeans_config["text_weight"],
            g * self.kmeans_config["genres_weight"],
        ]).astype("float32")[None, :]
        profile.cluster = int(self.kmeans.predict(x)[0])
        return profile

    # ------------------------------------------------------------------ filtry i scoring

    def candidate_mask(self, answers: dict, exclude_idx=()) -> np.ndarray:
        cfg = self.config
        mask = self.recommendable.copy()
        mask &= self.df["runtime"].fillna(90).to_numpy() >= cfg["min_runtime"]
        mask &= self.df["vote_average"].fillna(0).to_numpy() >= cfg["min_rating"]

        max_runtime = cfg["time_max_runtime"].get(answers.get("time"))
        if max_runtime:
            mask &= self.df["runtime"].fillna(0).to_numpy() <= max_runtime

        rules = self._company_rules(answers)
        if rules["exclude"]:
            mask &= (self.genres_embeddings @ self.genre_vector(rules["exclude"])) == 0
        if rules["require_any"]:
            mask &= (self.genres_embeddings @ self.genre_vector(rules["require_any"])) > 0

        if answers.get("min_year"):
            mask &= self.df["release_year"].fillna(0).to_numpy() >= answers["min_year"]

        mask[list(exclude_idx)] = False
        return mask

    def ranking_features(self, profile: UserProfile) -> np.ndarray:
        """Macierz cech (liczba filmów × len(RANKING_FEATURES)) dla użytkownika z profilem (nie zimny start)."""
        if profile.is_cold_start:
            raise ValueError("Cechy rankingowe wymagają profilu z co najmniej jednym lubianym filmem.")

        similarity = self.text_embeddings @ profile.vector
        max_similarity = (self.text_embeddings @ self.text_embeddings[profile.liked_idx].T).max(axis=1)
        cluster_bonus = (self.clusters == profile.cluster).astype(np.float32)

        pref = profile.genre_pref / (np.linalg.norm(profile.genre_pref) or 1.0)
        genre_match = self.genres_normalized @ pref

        liked_year = self.years[profile.liked_idx].mean()
        year_diff = np.abs(self.years - liked_year) / 10

        return np.column_stack([
            similarity, max_similarity, self.quality_score, self.popularity,
            cluster_bonus, genre_match, year_diff,
        ]).astype(np.float32)

    def score_movies(self, profile: UserProfile, answers: dict, use_ranker: bool | None = None):
        """Zwraca (wynik łączny, składniki) dla wszystkich filmów.

        use_ranker=None: model rankingowy z 07, jeśli jest zapisany; False: ręczne wagi z 05.
        """
        rules = self._company_rules(answers)
        mood_genres = self.config["mood_genres"].get(answers.get("mood"), [])
        mood_overlap = self.genres_embeddings @ self.genre_vector(mood_genres)
        boost_overlap = self.genres_embeddings @ self.genre_vector(rules["boost"])
        genre_score = 0.8 * np.minimum(mood_overlap, 2) / 2 + 0.2 * np.minimum(boost_overlap, 1)

        if use_ranker is None:
            use_ranker = self.ranker is not None
        if use_ranker and self.ranker is None:
            raise RuntimeError("Brak models/ranker.pkl – uruchom 07_Ranking_Model.")

        n = len(self.df)
        if use_ranker and not profile.is_cold_start:
            logits = self.ranker.decision_function(self.ranking_features(profile))
            lo, hi = logits[self.recommendable].min(), logits[self.recommendable].max()
            model_score = np.clip((logits - lo) / (hi - lo), 0, 1)
            w = self.ranker_config
            total = w["model_weight"] * model_score + w["genre_weight"] * genre_score
            cluster_bonus = (self.clusters == profile.cluster).astype(np.float32)
            components = {"model": model_score, "genre": genre_score,
                          "quality": self.quality_score, "cluster_bonus": cluster_bonus}
            return total, components

        if profile.is_cold_start:
            w = self.config["weights_cold_start"]
            similarity = np.zeros(n, dtype=np.float32)
            cluster_bonus = np.zeros(n, dtype=np.float32)
        else:
            w = self.config["weights"]
            similarity = np.clip(self.text_embeddings @ profile.vector, 0, 1)
            cluster_bonus = (self.clusters == profile.cluster).astype(np.float32)

        total = (w["similarity"] * similarity + w["genre"] * genre_score
                 + w["quality"] * self.quality_score + w["cluster"] * cluster_bonus)
        components = {"similarity": similarity, "genre": genre_score,
                      "quality": self.quality_score, "cluster_bonus": cluster_bonus}
        return total, components

    def diversify(self, ranked_idx, k: int, max_per_cluster: int) -> list[int]:
        """Najlepsze filmy, ale najwyżej `max_per_cluster` z jednego klastra."""
        picked, counts = [], Counter()
        for i in ranked_idx:
            c = self.clusters[i]
            if counts[c] >= max_per_cluster:
                continue
            picked.append(int(i))
            counts[c] += 1
            if len(picked) == k:
                break

        if len(picked) < k:
            chosen = set(picked)
            picked += [int(i) for i in ranked_idx if i not in chosen][:k - len(picked)]
        return picked

    def explain(self, i: int, profile: UserProfile, answers: dict, components: dict) -> list[str]:
        reasons = []
        if profile.liked_idx:
            sims = self.text_embeddings[profile.liked_idx] @ self.text_embeddings[i]
            best = int(np.argmax(sims))
            if sims[best] > 0.35:
                title = self.df["display_title"].iat[profile.liked_idx[best]]
                reasons.append(f"podobny do „{title}”")

        wanted = set(self.config["mood_genres"].get(answers.get("mood"), []))
        matched = [g for g in self.df["genres_list"].iat[i] if g in wanted]
        if matched:
            reasons.append("pasuje do nastroju: " + ", ".join(matched))

        if components["quality"][i] > 0.7:
            reasons.append(f"wysoko oceniany ({self.df['vote_average'].iat[i]:.1f}/10)")

        if profile.cluster is not None and self.clusters[i] == profile.cluster:
            reasons.append("z Twojej grupy filmów")
        return reasons

    # ------------------------------------------------------------------ główne API

    def viewer_type(self, profile: UserProfile) -> dict | None:
        if profile.cluster is None:
            return None
        p = self.cluster_profiles[profile.cluster]
        return {"cluster": profile.cluster, "name": p.get("name"),
                "top_genres": p["top_genres"], "examples": p["examples"]}

    def recommend(self, answers: dict | None = None, rated_movies=(), k: int = 10,
                  max_per_cluster: int | None = None) -> dict:
        """Rekomendacje w formie gotowej do JSON (backend / narzędzie agenta).

        answers: {"mood": ..., "company": ..., "time": ..., "min_year": opcjonalnie}
        rated_movies: lista (id filmu z TMDB, ocena 1–5)
        """
        answers = answers or {}
        self._validate_answers(answers)
        max_per_cluster = max_per_cluster or self.config["max_per_cluster"]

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

            for i in self.diversify(top, k, max_per_cluster):
                movie = self._movie_dict(i)
                movie["score"] = round(float(total[i]), 4)
                movie["score_components"] = {name: round(float(v[i]), 4) for name, v in components.items()}
                movie["reasons"] = self.explain(i, profile, answers, components)
                movies.append(movie)

        return {
            "cold_start": profile.is_cold_start,
            "viewer_type": self.viewer_type(profile),
            "n_candidates": n_candidates,
            "movies": movies,
        }

    def recommend_df(self, answers: dict | None = None, rated_movies=(), k: int = 10) -> pd.DataFrame:
        """To samo co `recommend`, ale jako tabela (wygodne w notebookach)."""
        result = self.recommend(answers, rated_movies, k)
        cols = ["id", "display_title", "genres", "runtime", "vote_average", "cluster", "score", "reasons"]
        return pd.DataFrame(result["movies"], columns=cols)
