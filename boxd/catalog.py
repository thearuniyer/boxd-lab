"""Film catalogs: where we get genres/directors/cast and a film_id for matching.

Two implementations share one interface so the rest of the code never cares:

    FixtureCatalog   reads data/fixture_catalog.csv (73 films) - offline, for tests/demo
    TmdbCatalog      queries TMDB with your own API key, caching every response in SQLite

    match(name, year) -> film_id | None
    get_films(ids)    -> DataFrame[film_id,title,year,genres,directors,cast,keywords,language]
    candidate_ids(seed_ids) -> ids worth scoring (everything, or TMDB recommendations of seeds)

TMDB terms: free for non-commercial use with attribution, commercial use needs a
written agreement (see README). Keep TMDB behind this interface so it can be swapped.
"""
from __future__ import annotations

import json
import os
import re
import sqlite3
import time
import unicodedata
from abc import ABC, abstractmethod
from pathlib import Path

import pandas as pd

LIST_COLS = ["genres", "directors", "cast", "keywords"]


def normalize_title(title: str) -> str:
    """Lowercase, strip accents/punctuation/leading article: 'Amélie' == 'Amelie', 'WALL·E' == 'WALL-E'."""
    t = unicodedata.normalize("NFKD", str(title))
    t = "".join(c for c in t if not unicodedata.combining(c)).lower()
    t = re.sub(r"[^a-z0-9 ]", " ", t.replace("&", " and "))
    t = re.sub(r"\s+", " ", t).strip()
    return re.sub(r"^(the|a|an) ", "", t)


class Catalog(ABC):
    @abstractmethod
    def match(self, name: str, year: int | None) -> str | None: ...

    @abstractmethod
    def get_films(self, ids: list[str]) -> pd.DataFrame: ...

    @abstractmethod
    def candidate_ids(self, seed_ids: list[str]) -> list[str]: ...


class FixtureCatalog(Catalog):
    def __init__(self, path: str | Path | None = None):
        path = Path(path) if path else Path(__file__).resolve().parent.parent / "data" / "fixture_catalog.csv"
        df = pd.read_csv(path, dtype={"film_id": str}).fillna("")
        for col in LIST_COLS:
            df[col] = df[col].map(lambda s: [x for x in str(s).split("|") if x])
        self.films = df.set_index("film_id", drop=False)
        self._index: dict[str, list[tuple[int, str]]] = {}
        for fid, title, year in zip(df["film_id"], df["title"], df["year"]):
            self._index.setdefault(normalize_title(title), []).append((int(year), fid))

    def match(self, name, year):
        hits = self._index.get(normalize_title(name), [])
        if not hits:
            return None
        if year is None or pd.isna(year):
            return hits[0][1] if len(hits) == 1 else None
        # exact year first, then +/-1 (release-date differences between sources)
        for tolerance in (0, 1):
            close = [fid for y, fid in hits if abs(y - int(year)) <= tolerance]
            if close:
                return close[0]
        return None

    def get_films(self, ids):
        return self.films.loc[[i for i in ids if i in self.films.index]].reset_index(drop=True)

    def candidate_ids(self, seed_ids):
        return list(self.films.index)


class TmdbCatalog(Catalog):
    """TMDB-backed catalog. NOTE: written against TMDB's public v3 API docs but not
    exercised against the live API in the environment this was built in - run
    `python -m boxd.pipeline --catalog tmdb ...` once and expect to fix small things."""

    BASE = "https://api.themoviedb.org/3"

    def __init__(self, api_key: str | None = None, cache_path: str = "data/tmdb_cache.sqlite",
                 per_seed: int = 20, min_interval: float = 0.05):
        import requests  # local import so the fixture path has no network dependency
        self._requests = requests
        self.api_key = api_key or os.environ.get("TMDB_API_KEY")
        if not self.api_key:
            raise RuntimeError("Set TMDB_API_KEY (free key from themoviedb.org, non-commercial use).")
        Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(cache_path)
        self.db.execute("CREATE TABLE IF NOT EXISTS cache (k TEXT PRIMARY KEY, v TEXT, ts REAL)")
        self.per_seed, self.min_interval, self._last = per_seed, min_interval, 0.0

    def _get(self, path: str, **params) -> dict:
        key = path + "?" + "&".join(f"{k}={params[k]}" for k in sorted(params))
        row = self.db.execute("SELECT v, ts FROM cache WHERE k=?", (key,)).fetchone()
        # TMDB's terms ask that cached data not be kept past 6 months
        if row and time.time() - row[1] < 60 * 60 * 24 * 150:
            return json.loads(row[0])
        wait = self.min_interval - (time.time() - self._last)
        if wait > 0:
            time.sleep(wait)
        resp = self._requests.get(self.BASE + path, params={"api_key": self.api_key, **params}, timeout=20)
        self._last = time.time()
        resp.raise_for_status()
        data = resp.json()
        self.db.execute("INSERT OR REPLACE INTO cache VALUES (?,?,?)", (key, json.dumps(data), time.time()))
        self.db.commit()
        return data

    def match(self, name, year):
        results = self._get("/search/movie", query=name, **({"year": int(year)} if year and not pd.isna(year) else {}))["results"]
        target = normalize_title(name)
        for r in results:
            ry = int(r["release_date"][:4]) if r.get("release_date") else None
            if normalize_title(r["title"]) == target and (year is None or pd.isna(year) or ry is None or abs(ry - int(year)) <= 1):
                return str(r["id"])
        return None

    def get_films(self, ids):
        rows = []
        for fid in ids:
            d = self._get(f"/movie/{fid}", append_to_response="credits,keywords")
            crew = d.get("credits", {}).get("crew", [])
            rows.append({
                "film_id": str(fid), "title": d.get("title", ""),
                "year": int(d["release_date"][:4]) if d.get("release_date") else 0,
                "genres": [g["name"] for g in d.get("genres", [])],
                "directors": [c["name"] for c in crew if c.get("job") == "Director"],
                "cast": [c["name"] for c in d.get("credits", {}).get("cast", [])[:5]],
                "keywords": [k["name"] for k in d.get("keywords", {}).get("keywords", [])[:10]],
                "language": d.get("original_language", ""),
            })
        return pd.DataFrame(rows)

    def candidate_ids(self, seed_ids):
        seen: dict[str, int] = {}
        for sid in seed_ids:
            for r in self._get(f"/movie/{sid}/recommendations")["results"][: self.per_seed]:
                seen[str(r["id"])] = seen.get(str(r["id"]), 0) + 1
        return list(seen)
