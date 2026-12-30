"""Testy agenta i RAG (SCRUM-45). Bez klucza API i bez danych z Kaggle:
prawdziwy MovieRecommender i modele z repo, sztuczne filmy, udawany LLM.

    python -m pytest tests
"""
import asyncio
import json
import shutil
import zlib
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from google.adk.models import BaseLlm, LlmResponse
from google.genai import types

from src.agent.agent import MovieChat
from src.agent.group import recommend_for_group
from src.agent.rag import MovieKnowledgeBase, movie_chunks
from src.agent.tools import make_tools
from src.recommender import PROJECT_ROOT, MovieRecommender


def fake_embed(texts):
    """Zamiast MiniLM: liczy słowa. Wystarcza do sprawdzenia FAISS."""
    vectors = np.zeros((len(texts), 384), dtype="float32")
    for row, text in zip(vectors, texts):
        for word in text.lower().split():
            row[zlib.crc32(word.strip(".,:()").encode()) % 384] += 1
        row /= np.linalg.norm(row) or 1
    return vectors


@pytest.fixture(scope="module")
def rec(tmp_path_factory):
    root = tmp_path_factory.mktemp("projekt")
    shutil.copytree(PROJECT_ROOT / "models", root / "models")
    processed, emb = root / "data" / "processed", root / "data" / "embeddings"
    processed.mkdir(parents=True)
    emb.mkdir()
    genres = json.loads((root / "models" / "kmeans_config.json").read_text())["genre_names"]
    n = 60
    movie_genres = [["Comedy", "Family"] if i % 2 else ["Science Fiction", "Adventure"]
                    for i in range(n)]
    overviews = [f"story number {i} about a family holiday" for i in range(n)]
    overviews[0] = "an astronaut stranded alone on mars grows potatoes"
    pd.DataFrame({
        "id": range(1000, 1000 + n), "title": [f"Film {i}" for i in range(n)],
        "display_title": [f"Film {i} (2000)" for i in range(n)], "overview": overviews,
        "genres_list": movie_genres, "keywords_list": [[]] * n, "directors": [["X"]] * n,
        "top_cast": [["Y"]] * n, "release_year": 2000, "runtime": 95.0, "vote_average": 7.0,
        "vote_count": 500, "imdb_id": "tt0", "is_recommendable": True,
    }).to_parquet(processed / "movies_processed.parquet")
    ids = np.arange(1000, 1000 + n)
    np.save(emb / "movie_ids.npy", ids)
    np.save(emb / "text_embeddings.npy", fake_embed(overviews))
    np.save(emb / "genres_embeddings.npy",
            np.array([[g in m for g in genres] for m in movie_genres], dtype="float32"))
    np.save(emb / "genre_names.npy", np.array(genres))
    np.save(emb / "valid_mask.npy", np.ones(n, dtype=bool))
    pd.DataFrame({"id": ids, "cluster": ids % 10}).to_parquet(processed / "movie_clusters.parquet")
    return MovieRecommender(root)


@pytest.fixture(scope="module")
def kb(rec):
    return MovieKnowledgeBase.build(rec, fake_embed)


def tools_for(rec, kb):
    return {f.__name__: f for f in make_tools(rec, kb)}, SimpleNamespace(state={})


def test_long_overview_is_chunked_without_losing_words():
    words = [f"w{i}" for i in range(400)]
    movie = {"title": "T", "year": 2000, "genres": [], "directors": [], "cast": [],
             "keywords": [], "overview": " ".join(words)}
    chunks = movie_chunks(movie)
    assert len(chunks) > 1
    assert set(words) <= set(" ".join(chunks).split())


def test_rag_finds_movie_and_survives_save_load(kb, tmp_path):
    kb.save(tmp_path)
    loaded = MovieKnowledgeBase.load(fake_embed, tmp_path)
    assert loaded.search("astronaut stranded on mars potatoes")[0]["id"] == 1000
    assert loaded.search("zzz qqq") == []


def test_preferences_are_merged_and_validated(rec, kb):
    tools, ctx = tools_for(rec, kb)
    tools["ustaw_preferencje"](ctx, mood="wesoły")
    tools["ustaw_preferencje"](ctx, company="rodzina")
    assert ctx.state["preferences"] == {"mood": "wesoły", "company": "rodzina"}
    assert "error" in tools["ustaw_preferencje"](ctx, mood="głodny")


def test_rating_and_new_recommendations(rec, kb):
    tools, ctx = tools_for(rec, kb)
    assert "error" in tools["ocen_film"](1001, 9, ctx)
    assert "error" in tools["ocen_film"](5, 4, ctx)
    tools["ocen_film"](1001, 5, ctx)
    first = {m["id"] for m in tools["rekomenduj"](ctx)["movies"]}
    second = {m["id"] for m in tools["rekomenduj"](ctx)["movies"]}
    assert len(first) == len(second) == 5
    assert not first & second and 1001 not in first | second


class FakeLlm(BaseLlm):
    """Najpierw prosi o narzędzie, a po otrzymaniu wyniku odpowiada tekstem."""

    async def generate_content_async(self, llm_request, stream=False):
        if llm_request.contents[-1].parts[0].function_response:
            part = types.Part(text="gotowe")
        else:
            part = types.Part.from_function_call(name="ustaw_preferencje", args={"mood": "wesoły"})
        yield LlmResponse(content=types.Content(role="model", parts=[part]))


def test_adk_calls_tool_and_keeps_session_state(rec, kb):
    async def talk():
        chat = MovieChat(rec, kb, model=FakeLlm(model="fake"))
        await chat.send("a", "chcę coś wesołego")
        return await chat.send("a", "jeszcze raz"), await chat.send("b", "cześć")

    second, other = asyncio.run(talk())
    assert second["reply"] == "gotowe" and second["tools"] == ["ustaw_preferencje"]
    assert second["state"]["preferences"] == {"mood": "wesoły"} == other["state"]["preferences"]
def test_details_are_valid_json_when_data_missing(rec, kb):
    rec.df.loc[2, "imdb_id"] = np.nan
    tools, ctx = tools_for(rec, kb)
    json.dumps(tools["szczegoly_filmu"](1002), allow_nan=False)

def test_missing_year():
    m = {"title": "T","year": None,"genres": [],"directors": [],"cast": [],"keywords": [],"overview": "a"}
    assert "None" not in movie_chunks(m)[0]

def test_recommendations_do_not_run_out(rec, kb):
    tools, ctx = tools_for(rec, kb)
    for _ in range(20):
        assert tools["rekomenduj"](ctx)["movies"]

def test_no_platform_tool_without_key(rec, kb, monkeypatch):
    monkeypatch.delenv("TMDB_API_KEY", raising=False)
    assert "gdzie_obejrzec" not in tools_for(rec, kb)[0]

def test_parallel_ratings(rec, kb):
    class Two(BaseLlm):
        async def generate_content_async(self, req, stream=False):
            if req.contents[-1].parts[0].function_response:
                parts=[types.Part(text="ok")]
            else:
                parts=[types.Part.from_function_call(name="ocen_film", args={"movie_id": i, "rating": 5}) for i in (1001,1003)]
            yield LlmResponse(content=types.Content(role="model", parts=parts))
    r = asyncio.run(MovieChat(rec, kb, model=Two(model="x")).send("a","x"))
    assert len(r["state"]["ratings"]) == 2


def test_group_is_fair_and_skips_liked_movies(rec, kb):
    people = {"Ola": {"mood": "wesoły", "liked": [1001]},
              "Jan": {"mood": "przygodowy", "liked": [1002]}}
    movies = recommend_for_group(rec, people)
    assert len(movies) == 5 and not {1001, 1002} & {m["id"] for m in movies}
    scores = [m["group_match"] for m in movies]
    assert scores == sorted(scores, reverse=True)
    for m in movies:
        assert min(m["matches"].values()) <= m["group_match"] <= max(m["matches"].values())


def test_group_needs_two_people_and_valid_mood(rec, kb):
    tools, ctx = tools_for(rec, kb)
    assert "error" in tools["dodaj_osobe"]("Ola", "głodny", [], ctx)
    tools["dodaj_osobe"]("Ola", "wesoły", [], ctx)
    assert "error" in tools["wybierz_dla_grupy"](ctx)
    tools["dodaj_osobe"]("Jan", "straszny", [], ctx)
    assert tools["wybierz_dla_grupy"](ctx)["movies"]


def test_questionnaire_from_ui_reaches_agent(rec, kb):
    async def talk():
        chat = MovieChat(rec, kb, model=FakeLlm(model="fake"))
        await chat.set_profile("u", {"company": "sam"}, [(1001, 4)])
        with pytest.raises(ValueError):
            await chat.set_profile("u", {"company": "kot"})
        return await chat.send("u", "cześć")

    state = asyncio.run(talk())["state"]
    assert state["ratings"] == {"1001": 4} and state["preferences"]["company"] == "sam"


def test_api_failure_gives_message_instead_of_crash(rec, kb):
    class Broken(BaseLlm):
        async def generate_content_async(self, llm_request, stream=False):
            raise ConnectionError("brak sieci")
            yield

    result = asyncio.run(MovieChat(rec, kb, model=Broken(model="x")).send("a", "hej"))
    assert result["error"] and result["reply"]
