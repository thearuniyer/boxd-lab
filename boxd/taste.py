"""Single-user taste profile + content-based recommender.

Idea: describe every film as a weighted bag of features (genre, director, top cast,
keywords, decade, language), weight rare features higher (TF-IDF), then build the
user's profile as the sum of the films they watched, each weighted by how much they
liked it (rating minus their own average, plus a bonus for a Like). A candidate film
is scored by cosine similarity to that profile, so features the user rates low pull
the score down and features they rate high push it up.

This needs no other users, which is exactly why it works on day one. The same
feature vectors later become one half of a hybrid model once there is collaborative data.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import TfidfTransformer

FEATURE_WEIGHTS = {"g": 1.0, "d": 1.5, "c": 0.5, "k": 0.7, "dec": 0.6, "lang": 0.4}


def film_tokens(row) -> dict[str, float]:
    toks: dict[str, float] = {}
    for prefix, col in (("g", "genres"), ("d", "directors"), ("c", "cast"), ("k", "keywords")):
        for value in getattr(row, col, None) or []:
            toks[f"{prefix}:{value}"] = FEATURE_WEIGHTS[prefix]
    year = getattr(row, "year", 0) or 0
    if year:
        toks[f"dec:{int(year) // 10 * 10}s"] = FEATURE_WEIGHTS["dec"]
    lang = getattr(row, "language", "")
    if lang:
        toks[f"lang:{lang}"] = FEATURE_WEIGHTS["lang"]
    return toks


def label(token: str) -> str:
    kind, _, value = token.partition(":")
    return {"d": f"dir. {value}", "c": f"with {value}", "k": f"“{value}”",
            "lang": f"{value}-language"}.get(kind, value)


def interaction_weights(inter: pd.DataFrame) -> dict[str, float]:
    """film_id -> how strongly this film should pull the profile (negative = pushes away)."""
    seen = inter[(inter["watched"] | inter["liked"] | inter["rating"].notna()) & inter["film_id"].notna()]
    mean_rating = seen["rating"].mean() if seen["rating"].notna().any() else 3.0
    weights: dict[str, float] = {}
    for r in seen.itertuples():
        w = (r.rating - mean_rating) if pd.notna(r.rating) else 0.25   # watched-but-unrated: mild +
        w += 1.0 if r.liked else 0.0
        w += 0.5 * (r.rewatch_count or 0)
        weights[r.film_id] = weights.get(r.film_id, 0.0) + w
    return weights


class TasteModel:
    def __init__(self, films: pd.DataFrame):
        self.films = films.drop_duplicates("film_id").reset_index(drop=True)
        self.idx = {fid: i for i, fid in enumerate(self.films["film_id"])}
        self.vec = DictVectorizer(sparse=True)
        counts = self.vec.fit_transform([film_tokens(r) for r in self.films.itertuples()])
        self.X = TfidfTransformer(norm="l2").fit_transform(counts).tocsr()
        self.names = np.array(self.vec.get_feature_names_out())

    # -- profile ------------------------------------------------------------------
    def profile(self, weights: dict[str, float]) -> np.ndarray:
        p = np.zeros(self.X.shape[1])
        for fid, w in weights.items():
            if fid in self.idx:
                p += w * self.X[self.idx[fid]].toarray().ravel()
        return p

    def score(self, profile: np.ndarray) -> np.ndarray:
        norm = np.linalg.norm(profile)
        return np.zeros(self.X.shape[0]) if norm == 0 else (self.X @ profile) / norm

    # -- recommendations ----------------------------------------------------------
    def recommend(self, profile, exclude: set[str], n=15, favourites: dict[str, str] | None = None,
                  watchlist: set[str] = frozenset(), max_per_director=2) -> pd.DataFrame:
        scores = self.score(profile)
        order = np.argsort(-scores)
        favourites = favourites or {}
        fav_idx = [self.idx[f] for f in favourites if f in self.idx]
        rows, per_director = [], {}
        for i in order:
            film = self.films.iloc[i]
            if film["film_id"] in exclude:
                continue
            lead = (film["directors"] or ["?"])[0]
            if per_director.get(lead, 0) >= max_per_director:
                continue
            per_director[lead] = per_director.get(lead, 0) + 1
            rows.append({
                "film_id": film["film_id"], "title": film["title"], "year": film["year"],
                "score": round(float(scores[i]), 3),
                "genres": ", ".join(film["genres"]), "directors": ", ".join(film["directors"]),
                "why": self._why(profile, i),
                "similar_to": self._nearest(i, fav_idx, favourites),
                "on_watchlist": film["film_id"] in watchlist,
            })
            if len(rows) >= n:
                break
        return pd.DataFrame(rows)

    def _why(self, profile, i, k=3) -> str:
        row = self.X[i]
        contrib = row.data * profile[row.indices]
        # language is a weak signal for English-language-heavy catalogs; never cite it as a reason
        order = [j for j in np.argsort(-contrib) if contrib[j] > 0 and not self.names[row.indices[j]].startswith("lang:")]
        return " · ".join(label(self.names[row.indices[j]]) for j in order[:k])

    def _nearest(self, i, fav_idx, favourites) -> str:
        if not fav_idx:
            return ""
        sims = (self.X[fav_idx] @ self.X[i].T).toarray().ravel()
        best = fav_idx[int(np.argmax(sims))]
        return favourites[self.films.iloc[best]["film_id"]]

    # -- evaluation ---------------------------------------------------------------
    def holdout_eval(self, weights, high_ids: list[str], seen_ids: set[str],
                     trials=50, frac=0.3, k=10, seed=0) -> dict:
        """Hide a fraction of the user's loved films, rebuild the profile without them, and check
        whether they surface in the top-k among everything the user hasn't seen. Compare to random."""
        rng = np.random.default_rng(seed)
        high_ids = [h for h in high_ids if h in self.idx]
        if len(high_ids) < 4:
            return {"note": "need >=4 highly rated films to evaluate"}
        hits, pct, base = [], [], []
        for _ in range(trials):
            hidden = set(rng.choice(high_ids, size=max(1, round(frac * len(high_ids))), replace=False))
            w = {f: v for f, v in weights.items() if f not in hidden}
            scores = self.score(self.profile(w))
            pool = [i for fid, i in self.idx.items() if fid not in seen_ids or fid in hidden]
            pool_scores = scores[pool]
            ranks = {fid: int((pool_scores > scores[self.idx[fid]]).sum()) for fid in hidden}
            hits.append(np.mean([r < k for r in ranks.values()]))
            pct.append(np.mean([r / len(pool) for r in ranks.values()]))
            base.append(min(1.0, k / len(pool)))
        return {"hit_at_k": round(float(np.mean(hits)), 3), "random_hit_at_k": round(float(np.mean(base)), 3),
                "mean_rank_percentile": round(float(np.mean(pct)), 3), "k": k, "trials": trials}


def taste_summary(inter: pd.DataFrame, films: pd.DataFrame, weights: dict[str, float]) -> dict:
    """Human-readable profile: favourite/avoided genres, directors, decades + rating distribution."""
    fmap = films.set_index("film_id")
    stats: dict[str, dict[str, list[float]]] = {"genre": {}, "director": {}, "decade": {}}
    for fid, w in weights.items():
        if fid not in fmap.index:
            continue
        f = fmap.loc[fid]
        for g in f["genres"]:
            stats["genre"].setdefault(g, []).append(w)
        for d in f["directors"]:
            stats["director"].setdefault(d, []).append(w)
        if f["year"]:
            stats["decade"].setdefault(f"{int(f['year']) // 10 * 10}s", []).append(w)

    def table(kind, min_n):
        # shrink toward 0 so one-off films do not dominate: sum / (n + 2)
        rows = [{"name": k, "films": len(v), "affinity": round(sum(v) / (len(v) + 2), 2)}
                for k, v in stats[kind].items() if len(v) >= min_n]
        return pd.DataFrame(rows).sort_values("affinity", ascending=False).reset_index(drop=True) if rows \
            else pd.DataFrame(columns=["name", "films", "affinity"])

    rated = inter["rating"].dropna()
    return {
        "genres": table("genre", 2), "directors": table("director", 2), "decades": table("decade", 2),
        "n_watched": int(inter["watched"].sum()), "n_rated": int(rated.size),
        "avg_rating": round(float(rated.mean()), 2) if rated.size else None,
        "rating_hist": rated.value_counts().sort_index(),
    }
