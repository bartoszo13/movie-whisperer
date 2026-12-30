"""Rozmowa z agentem w terminalu:  python -m src.agent.cli"""
import asyncio
import os

from src.recommender import MovieRecommender

from .agent import MovieChat
from .rag import MovieKnowledgeBase, load_embedder


async def main():
    if not os.getenv("GOOGLE_API_KEY"):
        raise SystemExit("Brak GOOGLE_API_KEY w pliku .env (patrz .env.example)")
    chat = MovieChat(MovieRecommender(), MovieKnowledgeBase.load(load_embedder()))
    print("Movie Whisperer. Wpisz 'koniec', aby wyjść.")
    while (text := input("\nTy: ").strip()) != "koniec":
        if not text:
            continue
        result = await chat.send("cli", text)
        print(f"[narzędzia: {', '.join(result['tools']) or 'brak'}]")
        print(f"Agent: {result['reply']}")


if __name__ == "__main__":
    asyncio.run(main())
