"""Narzędzia agenta (Function Calling).

LLM nie zna naszych danych. Widzi tylko nazwy, parametry i opisy (docstringi) tych funkcji
i sam decyduje, którą wywołać. Preferencje i oceny trzymamy w stanie sesji (`tool_context.state`).
"""
import os

import requests
from google.adk.tools import ToolContext

from .group import recommend_for_group

# tylko pola, które zawsze da się zapisać w JSON (np. imdb_id bywa puste = NaN)
DETAILS = ("id", "display_title", "year", "overview", "genres", "directors", "cast",
           "runtime", "vote_average")


def make_tools(recommender, knowledge) -> list:
    def ustaw_preferencje(tool_context: ToolContext, mood: str = "", company: str = "",
                          time: str = "") -> dict:
        """Zapisuje nastrój, towarzystwo i czas użytkownika. Puste pole = bez zmian.

        Args:
            mood: wesoły, romantyczny, trzymający w napięciu, straszny, refleksyjny, przygodowy
            company: sam, partner, znajomi, rodzina
            time: krótko, standardowo, bez limitu
        """
        allowed = recommender.questionnaire_options()
        new = {key: value for key, value in
               (("mood", mood), ("company", company), ("time", time)) if value}
        for key, value in new.items():
            if value not in allowed[key]:
                return {"error": f"Niedozwolone {key}={value}", "dozwolone": allowed[key]}
        preferences = {**tool_context.state.get("preferences", {}), **new}
        tool_context.state["preferences"] = preferences
        return {"preferences": preferences}

    def znajdz_film(title: str) -> dict:
        """Szuka filmu po tytule i zwraca jego id. Tytuły w bazie są angielskie lub oryginalne.

        Args:
            title: tytuł lub jego część, np. "Interstellar"
        """
        return {"movies": recommender.search_movies(title, limit=5)}

    def ocen_film(movie_id: int, rating: int, tool_context: ToolContext) -> dict:
        """Zapisuje ocenę filmu, który użytkownik widział.

        Args:
            movie_id: id z narzędzia znajdz_film
            rating: ocena od 1 (bardzo zły) do 5 (świetny)
        """
        if not 1 <= rating <= 5:
            return {"error": "Ocena musi być od 1 do 5"}
        try:
            title = recommender.get_movie(movie_id)["display_title"]
        except KeyError as e:
            return {"error": str(e)}
        ratings = {**tool_context.state.get("ratings", {}), str(movie_id): rating}
        tool_context.state["ratings"] = ratings
        return {"saved": title, "rating": rating, "rated_count": len(ratings)}

    def rekomenduj(tool_context: ToolContext) -> dict:
        """Zwraca 5 filmów z modelu ML według zapisanych preferencji i ocen.
        Kolejne wywołanie daje inne filmy niż poprzednie."""
        ratings = [(int(i), r) for i, r in tool_context.state.get("ratings", {}).items()]
        shown = tool_context.state.get("shown", [])
        result = recommender.recommend(tool_context.state.get("preferences", {}), ratings,
                                       k=5 + len(shown))
        movies = [m for m in result["movies"] if m["id"] not in shown][:5]
        if not movies and result["movies"]:  # wszystko już pokazane: zaczynamy od nowa
            shown, movies = [], result["movies"][:5]
        tool_context.state["shown"] = shown + [m["id"] for m in movies]
        keys = ("id", "display_title", "genres", "runtime", "vote_average", "overview", "reasons")
        return {"viewer_type": result["viewer_type"],
                "movies": [{key: m[key] for key in keys} for m in movies]}

    def szukaj_w_bazie(query: str) -> dict:
        """RAG: wyszukuje filmy po treści, fabule, temacie, aktorze lub reżyserze.

        Args:
            query: opis tego, czego szukamy, ZAWSZE PO ANGIELSKU, np. "astronaut stranded on Mars"
        """
        return {"results": knowledge.search(query)}

    def szczegoly_filmu(movie_id: int) -> dict:
        """Zwraca pełne dane filmu: opis, obsadę, reżysera, czas trwania, ocenę.

        Args:
            movie_id: id filmu
        """
        try:
            movie = recommender.get_movie(movie_id)
            return {key: movie[key] for key in DETAILS}
        except KeyError as e:
            return {"error": str(e)}

    def gdzie_obejrzec(movie_id: int) -> dict:
        """Sprawdza, na jakich platformach w Polsce można obejrzeć film.

        Args:
            movie_id: id filmu
        """
        key = os.getenv("TMDB_API_KEY")
        if not key:
            return {"error": "Brak klucza TMDB, nie można sprawdzić platform"}
        try:
            response = requests.get(
                f"https://api.themoviedb.org/3/movie/{int(movie_id)}/watch/providers",
                params={"api_key": key}, timeout=10)
            response.raise_for_status()
        except requests.RequestException:
            # bez treści wyjątku: zawiera adres z kluczem API
            return {"error": "Nie udało się połączyć z TMDB"}
        poland = response.json().get("results", {}).get("PL", {})
        names = lambda kind: [p["provider_name"] for p in poland.get(kind, [])]
        return {"abonament": names("flatrate"), "wypozyczenie": names("rent"),
                "zakup": names("buy"), "zrodlo": "JustWatch"}

    def dodaj_osobe(name: str, mood: str, liked_movie_ids: list[int],
                    tool_context: ToolContext) -> dict:
        """Seans grupowy: dodaje osobę do grupy (to samo imię nadpisuje dane).

        Args:
            name: imię osoby
            mood: wesoły, romantyczny, trzymający w napięciu, straszny, refleksyjny, przygodowy
            liked_movie_ids: id filmów, które lubi (ze znajdz_film), może być pusta lista
        """
        allowed = recommender.questionnaire_options()["mood"]
        if mood not in allowed:
            return {"error": f"Niedozwolony nastrój {mood}", "dozwolone": allowed}
        group = {**tool_context.state.get("group", {}),
                 name: {"mood": mood, "liked": [int(i) for i in liked_movie_ids]}}
        tool_context.state["group"] = group
        return {"group": list(group)}

    def wybierz_dla_grupy(tool_context: ToolContext, company: str = "znajomi",
                          time: str = "") -> dict:
        """Seans grupowy: wybiera filmy najlepsze dla wszystkich dodanych osób.

        Args:
            company: znajomi, rodzina, partner
            time: krótko, standardowo, bez limitu (puste = bez limitu)
        """
        group = tool_context.state.get("group", {})
        if len(group) < 2:
            return {"error": "Dodaj najpierw co najmniej 2 osoby (dodaj_osobe)"}
        allowed = recommender.questionnaire_options()
        if company not in allowed["company"] or (time and time not in allowed["time"]):
            return {"error": "Niedozwolona wartość", "dozwolone": allowed}
        return {"movies": recommend_for_group(recommender, group, company, time)}

    def wyczysc_grupe(tool_context: ToolContext) -> dict:
        """Usuwa wszystkie osoby z seansu grupowego."""
        tool_context.state["group"] = {}
        return {"group": []}

    tools = [ustaw_preferencje, znajdz_film, ocen_film, rekomenduj, szukaj_w_bazie,
             szczegoly_filmu, dodaj_osobe, wybierz_dla_grupy, wyczysc_grupe]
    if os.getenv("TMDB_API_KEY"):  # bez klucza agent w ogóle nie dostaje tego narzędzia
        tools.append(gdzie_obejrzec)
    return tools
