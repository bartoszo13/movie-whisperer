"""Element "wow": seans grupowy, jeden film dla kilku osób o różnych gustach.

Korzysta tylko z publicznych metod MovieRecommender, niczego w nim nie zmienia.

1. Każdą osobę ocenia ten sam model ML (jej nastrój i ulubione filmy).
2. Wyniki zamieniamy na pozycję w rankingu (0-100%), bo surowych wyników różnych osób
   nie da się porównać.
3. Wynik grupy = połowa najsłabszego dopasowania + połowa średniej. Dzięki temu nie wygrywa
   film, który jedna osoba uwielbia, a inna ledwo zniesie.
"""
import numpy as np
import pandas as pd


def recommend_for_group(recommender, people: dict, company="znajomi", time="", k=5) -> list[dict]:
    """people: {imię: {"mood": str, "liked": [id filmów]}}"""
    profiles = {name: recommender.build_user_profile([(i, 5) for i in p["liked"]])
                for name, p in people.items()}
    seen = [i for profile in profiles.values() for i in profile.seen_idx]
    answers = {"company": company, "time": time}
    candidates = np.flatnonzero(recommender.candidate_mask(answers, exclude_idx=seen))
    if not len(candidates):
        return []

    matches = {}
    for name, person in people.items():
        total, _ = recommender.score_movies(profiles[name], {**answers, "mood": person["mood"]})
        matches[name] = pd.Series(total[candidates]).rank(pct=True).to_numpy()

    table = np.array(list(matches.values()))  # osoby x filmy
    group = 0.5 * table.min(axis=0) + 0.5 * table.mean(axis=0)
    # przy remisie wygrywa lepiej oceniany film
    order = np.lexsort((-recommender.quality_score[candidates], -group))[:k]

    result = []
    for j in order:
        movie = recommender.get_movie(recommender.df["id"].iat[candidates[j]])
        result.append({
            "id": movie["id"], "display_title": movie["display_title"], "genres": movie["genres"],
            "overview": movie["overview"], "group_match": round(float(group[j]) * 100),
            "matches": {name: round(float(m[j]) * 100) for name, m in matches.items()},
        })
    return result
