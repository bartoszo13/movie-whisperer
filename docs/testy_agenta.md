# Testy agenta i RAG (materiał do raportu, Efekt 3)

Automatyczne: `python -m pytest tests` (14 testów, 27.12.2026: wszystkie przechodzą).
Dane: 60 sztucznych filmów, prawdziwe modele z `models/`, udawany LLM i embeddingi.

| Obszar | Przypadki testowe |
|---|---|
| RAG | dzielenie długiego tekstu, wyszukiwanie i zapis/odczyt indeksu, brak roku |
| Narzędzia | walidacja nastroju i ocen, nowe propozycje, wyczerpanie listy, brak danych, brak klucza TMDB |
| Agent | wywołanie narzędzia i stan sesji, równoległe oceny, ankieta z UI, awaria API |
| Grupa | kolejność i zakres wyników, pomijanie lubianych filmów, min. 2 osoby |

## Błędy znalezione w pierwszej wersji

| Nr | Błąd | Waga | Status |
|---|---|---|---|
| 1 | Pusty `imdb_id` (NaN) w szczegółach filmu dawał niepoprawny JSON | wysoka | poprawiony |
| 2 | Po wielu prośbach lista propozycji mogła być pusta | średnia | poprawiony |
| 3 | Agent miał narzędzie platform mimo braku klucza TMDB | niska | poprawiony |
| 4 | Brak roku trafiał do indeksu jako "None" | niska | poprawiony |

Razem: 4 (wysoka 1, średnia 1, niska 2), poprawione: 4.

## Do wykonania ręcznie (z prawdziwym Gemini i danymi)

| Wiadomość | Oczekiwane | Wynik |
|---|---|---|
| Jestem sam i chcę się pośmiać | ustaw_preferencje, rekomenduj | |
| Widziałem Interstellar, 5/5 | znajdz_film, ocen_film | |
| Film o astronaucie samym na Marsie | szukaj_w_bazie | |
| Daj inne | rekomenduj, inne filmy | |
| Ja chcę komedię, Ola horror | dodaj_osobe x2, wybierz_dla_grupy | |
| Gdzie to obejrzeć? (bez klucza) | informacja, że nie sprawdza | |
| Napisz mi wypracowanie | grzeczna odmowa | |
