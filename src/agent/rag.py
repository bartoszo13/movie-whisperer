"""RAG, część wyszukująca (Retrieval): dokumenty o filmach -> fragmenty -> embeddingi -> FAISS.

Budowa indeksu (raz):  python -m src.agent.rag
"""
import json

import faiss
import numpy as np

from .config import EMBEDDING_MODEL, RAG_DIR

CHUNK_WORDS = 150  # all-MiniLM-L6-v2 obcina tekst po 256 tokenach
OVERLAP = 30       # wspólne słowa sąsiednich fragmentów, żeby nie gubić kontekstu
MIN_SCORE = 0.25   # poniżej tego podobieństwa uznajemy, że nic nie znaleźliśmy


def movie_chunks(movie: dict) -> list[str]:
    """Dzieli opis filmu na fragmenty. Każdy zaczyna się od tych samych danych o filmie."""
    header = (f"{movie['title']} ({movie['year'] or 'unknown year'}). Genres: {', '.join(movie['genres'])}. "
              f"Director: {', '.join(movie['directors'])}. Cast: {', '.join(movie['cast'])}. "
              f"Keywords: {', '.join(movie['keywords'][:10])}.")
    words = str(movie["overview"] or "").split()
    starts = range(0, max(len(words) - OVERLAP, 1), CHUNK_WORDS - OVERLAP)
    # streszczenie na początku: przy obcięciu tekstu przepadają najwyżej słowa kluczowe
    return [f"{movie['title']}: {' '.join(words[s:s + CHUNK_WORDS])}\n{header}" for s in starts]


def load_embedder():
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(EMBEDDING_MODEL)
    return lambda texts: model.encode(texts, normalize_embeddings=True,
                                      show_progress_bar=len(texts) > 100)


class MovieKnowledgeBase:
    def __init__(self, index, chunks: list[dict], embed):
        self.index, self.chunks, self.embed = index, chunks, embed

    @classmethod
    def build(cls, recommender, embed):
        chunks = []
        for i in np.flatnonzero(recommender.recommendable):
            movie = recommender.get_movie(recommender.df["id"].iat[i])
            chunks += [{"id": movie["id"], "title": movie["display_title"], "text": t}
                       for t in movie_chunks(movie)]
        vectors = np.asarray(embed([c["text"] for c in chunks]), dtype="float32")
        # wektory są znormalizowane, więc iloczyn skalarny = podobieństwo cosinusowe
        index = faiss.IndexFlatIP(vectors.shape[1])
        index.add(vectors)
        return cls(index, chunks, embed)

    def save(self, path=RAG_DIR):
        path.mkdir(parents=True, exist_ok=True)
        # serialize zamiast write_index: działa też przy polskich znakach w ścieżce
        np.save(path / "index.npy", faiss.serialize_index(self.index))
        (path / "chunks.json").write_text(json.dumps(self.chunks), encoding="utf-8")

    @classmethod
    def load(cls, embed, path=RAG_DIR):
        index = faiss.deserialize_index(np.load(path / "index.npy"))
        chunks = json.loads((path / "chunks.json").read_text(encoding="utf-8"))
        return cls(index, chunks, embed)

    def search(self, query: str, k: int = 5) -> list[dict]:
        """Do k różnych filmów najbardziej pasujących do zapytania (po angielsku)."""
        vector = np.asarray(self.embed([query]), dtype="float32")
        scores, ids = self.index.search(vector, min(k * 4, len(self.chunks)))
        found = {}
        for score, i in zip(scores[0], ids[0]):
            chunk = self.chunks[i]
            if score >= MIN_SCORE and chunk["id"] not in found:
                found[chunk["id"]] = {**chunk, "score": round(float(score), 3)}
        return list(found.values())[:k]


if __name__ == "__main__":
    from src.recommender import MovieRecommender

    kb = MovieKnowledgeBase.build(MovieRecommender(), load_embedder())
    kb.save()
    print(f"Gotowe: {len(kb.chunks)} fragmentów w {RAG_DIR}")
