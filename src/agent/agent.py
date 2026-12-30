"""Agent (Google ADK) i jedyna klasa, której potrzebuje backend: MovieChat."""
import logging

from google.adk.agents import LlmAgent
from google.adk.agents.run_config import RunConfig
from google.adk.events import Event, EventActions
from google.adk.runners import InMemoryRunner
from google.genai import types

from .config import MODEL
from .prompts import SYSTEM_PROMPT
from .tools import make_tools

APP = "movie_whisperer"


class MovieChat:
    def __init__(self, recommender, knowledge, model=MODEL):
        agent = LlmAgent(name="movie_whisperer", model=model, instruction=SYSTEM_PROMPT,
                         tools=make_tools(recommender, knowledge))
        self.recommender = recommender
        self.runner = InMemoryRunner(agent=agent, app_name=APP)

    async def _session(self, session_id: str):
        sessions = self.runner.session_service
        ids = {"app_name": APP, "user_id": session_id, "session_id": session_id}
        return (await sessions.get_session(**ids)) or (await sessions.create_session(**ids))

    async def set_profile(self, session_id: str, preferences: dict, rated_movies=()):
        """Dla backendu: ankieta z interfejsu i oceny [(id, 1-5)] trafiają do agenta."""
        allowed = self.recommender.questionnaire_options()
        for key, value in preferences.items():
            if key not in allowed or value not in allowed[key]:
                raise ValueError(f"Niedozwolone {key}={value}")
        state = {"preferences": dict(preferences),
                 "ratings": {str(int(i)): int(r) for i, r in rated_movies}}
        await self.runner.session_service.append_event(
            await self._session(session_id),
            Event(author="user", actions=EventActions(state_delta=state)))

    async def send(self, session_id: str, text: str) -> dict:
        """Zwraca reply (tekst), movies (lista do wyświetlenia), tools, state i error."""
        await self._session(session_id)
        message = types.Content(role="user", parts=[types.Part(text=text)])
        reply, used, movies, failed = "", [], [], False
        try:
            async for event in self.runner.run_async(
                    user_id=session_id, session_id=session_id, new_message=message,
                    run_config=RunConfig(max_llm_calls=10)):  # bezpiecznik przed pętlą
                used += [call.name for call in event.get_function_calls()]
                for response in event.get_function_responses():
                    if response.name in ("rekomenduj", "wybierz_dla_grupy"):
                        movies = response.response.get("movies", movies)
                if event.is_final_response() and event.content and event.content.parts:
                    reply = "".join(p.text or "" for p in event.content.parts if not p.thought)
        except Exception:  # np. limit darmowego API albo brak sieci
            logging.exception("Błąd agenta")
            failed = True
        if not reply:
            reply, failed = "Nie udało mi się odpowiedzieć. Spróbuj za chwilę.", True

        state = dict((await self._session(session_id)).state)
        return {"reply": reply, "movies": movies, "tools": used, "state": state, "error": failed}
