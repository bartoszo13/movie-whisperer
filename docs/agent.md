# Agent AI i RAG: jak to działa

## Schemat

    Użytkownik ──> MovieChat.send()  (agent.py; to woła backend)
                      │
                      v
                LLM Gemini + prompt (prompts.py)
                      │  wybiera narzędzie (Function Calling, tools.py)
        ┌─────────────┼──────────────────┬───────────────┐
        v             v                  v               v
    rekomenduj    ocen_film /        szukaj_w_bazie   gdzie_obejrzec
    (Wasz model   ustaw_preferencje  (RAG, rag.py)    (API TMDB)
     ML)          (stan sesji)       FAISS
        └─────────────┴──────────────────┴───────────────┘
                      │  wynik wraca do LLM
                      v
                odpowiedź po polsku

LLM niczego sam nie poleca. Rozumie zdanie, wybiera narzędzie i opisuje jego wynik.
Filmy wybiera model ML albo wyszukiwarka RAG.

## RAG w czterech krokach

1. **Dokumenty**: dla każdego filmu z `movies_processed.parquet` powstaje tekst (streszczenie,
   gatunki, reżyser, obsada, słowa kluczowe).
2. **Fragmenty**: długie streszczenia dzielimy po 150 słów z zakładką 30.
3. **Embeddingi i indeks**: MiniLM zamienia fragment na 384 liczby, FAISS je przechowuje.
4. **Zapytanie**: pytanie też staje się wektorem, FAISS zwraca najbliższe fragmenty, a LLM
   odpowiada tylko na ich podstawie (to jest "Generation").

MiniLM i dane są angielskie, dlatego agent tłumaczy zapytanie na angielski przed wyszukaniem.

**Czym RAG różni się od rekomendera?** Rekomender odpowiada na "co mi się spodoba"
(oceny, nastrój). RAG odpowiada na "film o astronaucie na Marsie" (treść).

## Przykład

"Jestem z rodziną, chcę czegoś wesołego" →
`ustaw_preferencje(mood="wesoły", company="rodzina")` → `rekomenduj()` → odpowiedź z uzasadnieniami.

## Seans grupowy ("wow")

"Ja chcę się pośmiać, a Ola się bać" → `dodaj_osobe` dla każdej → `wybierz_dla_grupy`.
Wynik grupy = 0,5 · najsłabsze dopasowanie + 0,5 · średnie (dopasowanie = pozycja w rankingu).
Przykład: film A pasuje 90% i 20% → 0,5·20 + 0,5·55 = 37,5. Film B: 60% i 60% → 60. Wygrywa B.

## Struktura (do dokumentacji architektury)

```mermaid
flowchart LR
  UI[Interfejs] --> API[Backend FastAPI]
  API --> Chat[MovieChat]
  Chat --> LLM[Gemini przez Google ADK]
  Chat --> Tools[Narzędzia]
  Tools --> Rec[MovieRecommender]
  Tools --> Group[recommend_for_group]
  Group --> Rec
  Tools --> KB[MovieKnowledgeBase]
  Rec --> Data[(parquet, npy, pkl)]
  KB --> Index[(indeks FAISS)]
```

| Element | Rola / wzorzec |
|---|---|
| `MovieChat` | fasada: backend nie musi znać ADK |
| `make_tools(recommender, knowledge)` | wstrzykiwanie zależności, dzięki temu testy podstawiają własne obiekty |
| `MovieKnowledgeBase` | hermetyzacja: indeks, fragmenty i wyszukiwanie w jednej klasie |

Struktury danych: stan sesji to słowniki (`preferences`, `ratings`, `group`) i lista `shown`;
embeddingi to macierze NumPy; indeks to `IndexFlatIP`; fragmenty to lista słowników.

## Dla backendu i interfejsu

    chat = MovieChat(MovieRecommender(), MovieKnowledgeBase.load(load_embedder()))
    await chat.set_profile(session_id, {"mood": "wesoły"}, [(157336, 5)])   # po ankiecie
    result = await chat.send(session_id, wiadomosc)

`result`: `reply` (tekst), `movies` (karty filmów; w seansie grupowym z `matches`, można
narysować paski dla każdej osoby), `tools`, `state`, `error`.
`set_profile` zastępuje preferencje i oceny. Jeden obiekt `MovieChat` na aplikację.

## Ograniczenia

- Sesje są w pamięci: po restarcie znikają.
- Wiadomości trafiają do API Google (RODO); w darmowym planie Google może ich używać.
- Darmowe API ma limity zapytań.

## Pytania na obronie

- **Agent a chatbot?** Agent sam wybiera i wywołuje funkcje, a potem używa wyników.
- **Jak ograniczacie zmyślanie?** Prompt każe korzystać tylko z narzędzi. To zmniejsza ryzyko,
  ale go nie usuwa.
- **Dlaczego nie sama średnia w grupie?** Ukrywa osobę, której film zupełnie nie pasuje.
