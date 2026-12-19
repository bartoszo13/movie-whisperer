# movie whisperer

Podpowiadacz filmu: rekomendacje na podstawie preferencji
i aktualnego nastroju użytkownika, z agentem AI wyjaśniającym dopasowanie.

Projekt zespołowy, Inżynieria Oprogramowania 2026/27, Politechnika Śląska.

## Zespół
Robert Adamek, Patrycja Kustra, Albert Nakielski, Bartosz Orawiec

## Status
Część uczenia maszynowego jest gotowa: przygotowanie danych, embeddingi, klasteryzacja,
rekomender hybrydowy, ewaluacja i moduł `src/recommender.py` do integracji z backendem i agentem.
W przygotowaniu: agent AI, baza wiedzy (RAG), backend i interfejs.

## Zasoby projektu
- Repozytorium: (ten link)
- Zarządzanie zadaniami: Jira
- Komunikacja: Discord

## Planowane elementy
- kwestionariusz preferencji i nastroju
- rekomendacje na podstawie danych o filmach
- agent AI uzasadniający dopasowanie i wskazujący platformy

## Część ML

### Uruchomienie
Wymagany Python 3.13 (model K-Means zapisano w scikit-learn 1.9.1).

```powershell
pip install -r requirements.txt
```

Dane nie są w repozytorium. Pobierz [The Movies Dataset](https://www.kaggle.com/datasets/rounakbanik/the-movies-dataset)
z Kaggle i rozpakuj pliki do `data/raw/`:
`movies_metadata.csv`, `keywords.csv`, `credits.csv`, `links_small.csv`, `ratings_small.csv`.

Notebooki uruchamiaj po kolei – każdy zapisuje pliki, z których korzysta następny:

| Notebook | Co robi | Wynik |
|---|---|---|
| `01_EDA` | analiza zbioru | wykresy |
| `02_Preprocessing` | czyszczenie, gatunki, słowa kluczowe, obsada, tekst do embeddingów | `data/processed/movies_processed.parquet` |
| `03_Embeddings` | embeddingi opisów (`all-MiniLM-L6-v2`), gatunki multi-hot (ok. 15 min na CPU) | `data/embeddings/` |
| `04_Clustering` | K-Means (k = 10), analiza i nazwy klastrów („typy widza”) | `models/kmeans.pkl`, `models/cluster_profiles.json` |
| `05_Recommendation` | rekomender: profil, kwestionariusz, scoring, różnicowanie, uzasadnienia | `models/recommender_config.json` |
| `06_Evaluation` | porównanie metod na MovieLens (precision, recall, nDCG, pokrycie) | tabele i wykresy |
| `07_Ranking_Model` | model rankingowy (regresja logistyczna na 7 cechach) zamiast ręcznych wag | `models/ranker.pkl`, `models/ranker_config.json` |

Folder `models/` jest w repozytorium, ale moduł potrzebuje też plików z `data/processed/`
i `data/embeddings/`, więc notebooki 02–04 trzeba uruchomić przynajmniej raz.

### Jak działa rekomender
1. **Profil użytkownika** – z ocenionych filmów: wektor gustu (embeddingi opisów), ulubione gatunki, „typ widza” (klaster K-Means).
2. **Filtry z kwestionariusza** – czas trwania, towarzystwo (np. z rodziną bez horrorów), bez obejrzanych filmów.
3. **Ranking** – model rankingowy z `07` ocenia każdy film (podobieństwo do lubianych filmów, jakość, popularność,
   gatunki, epoka); wynik łączony ze zgodnością z nastrojem: `0,75 · model + 0,25 · nastrój`.
   Bez ocenionych filmów (zimny start): `0,6 · nastrój + 0,4 · jakość`.
4. **Różnicowanie** – najwyżej 3 filmy z jednego klastra.
5. **Uzasadnienia** – dla każdego filmu lista powodów dla agenta.

Wyniki na MovieLens (327 użytkowników testowych, top 10): nDCG@10 = 0,073, hit rate 37%
(popularność: 0,023 / 12%, hybryda z ręcznymi wagami: 0,036 / 24%). Szczegóły w `06` i `07`.

### Użycie w kodzie
```python
from src.recommender import MovieRecommender

rec = MovieRecommender()

rec.search_movies("interstellar")           # autouzupełnianie: [{"id": 157336, "title": "Interstellar (2014)"}, ...]
rec.questionnaire_options()                 # dozwolone odpowiedzi kwestionariusza

result = rec.recommend(
    answers={"mood": "przygodowy", "company": "znajomi", "time": "standardowo"},
    rated_movies=[(157336, 5), (286217, 5)],   # (id filmu z TMDB, ocena 1–5)
    k=10,
)
result["viewer_type"]       # „typ widza” – klaster użytkownika z nazwą i przykładami
result["movies"]            # lista filmów: tytuł, rok, opis, obsada, wynik, powody („reasons”)

rec.get_movie(157336)       # szczegóły filmu dla agenta
```

Bez ocenionych filmów (`rated_movies=()`) rekomender działa w trybie zimnego startu:
liczą się tylko kwestionariusz i jakość filmu.

## Źródła danych i atrybucja
Ten produkt korzysta z API TMDB, ale nie jest przez TMDB popierany
ani certyfikowany. Dane o dostępności na platformach: JustWatch.
Szczegóły w [zrodla.md](zrodla.md).
