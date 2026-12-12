"""End-to-end pipeline: export -> silver interactions -> catalog match -> profile -> recommendations.

    python -m boxd.pipeline data/sample_export --catalog fixture
    python -m boxd.pipeline ~/Downloads/letterboxd-export.zip --catalog tmdb   # needs TMDB_API_KEY

Outputs land in --out (default data/out): interactions.parquet, recommendations.parquet,
match_report.json. Re-running on the same export is idempotent (outputs are overwritten).
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from .catalog import Catalog, FixtureCatalog, TmdbCatalog
from .importer import build_interactions, load_export
from .taste import TasteModel, interaction_weights, taste_summary


@dataclass
class Result:
    interactions: pd.DataFrame
    report: dict
    summary: dict
    recs: pd.DataFrame
    model: TasteModel
    weights: dict
    eval: dict


def run(export, catalog: Catalog, n: int = 15, out_dir: str | Path | None = None, evaluate: bool = True) -> Result:
    # 1. bronze -> silver: parse the export into one tidy row per film
    inter = build_interactions(load_export(export))

    # 2. entity resolution: Letterboxd gives (title, year); the catalog gives an id + metadata
    inter["film_id"] = [catalog.match(r.name, r.year) for r in inter.itertuples()]
    unmatched = inter[inter["film_id"].isna()]
    report = {
        "rows": len(inter), "matched": int(inter["film_id"].notna().sum()),
        "match_rate": round(float(inter["film_id"].notna().mean()), 3),
        "unmatched": [f"{r.name} ({r.year})" for r in unmatched.itertuples()],
    }

    # 3. features: watched films + candidates to score
    known = inter[inter["film_id"].notna()]
    weights = interaction_weights(known)
    seeds = [f for f, w in sorted(weights.items(), key=lambda kv: -kv[1])[:20] if w > 0]
    ids = sorted(set(known["film_id"]) | set(catalog.candidate_ids(seeds)))
    films = catalog.get_films(ids)
    model = TasteModel(films)

    # 4. profile + recommendations
    profile = model.profile(weights)
    fmap = films.set_index("film_id")["title"]
    favourites = {f: fmap[f] for f, w in weights.items() if w > 0.5 and f in fmap.index}
    watched = set(known.loc[known["watched"] | known["liked"] | known["rating"].notna(), "film_id"])
    watchlist = set(known.loc[known["on_watchlist"], "film_id"])
    recs = model.recommend(profile, exclude=watched, n=n, favourites=favourites, watchlist=watchlist)
    summary = taste_summary(known, films, weights)

    ev = {}
    if evaluate:
        high = [f for f in known.loc[(known["rating"] >= 4) | known["liked"], "film_id"]]
        ev = model.holdout_eval(weights, high, watched)

    if out_dir:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        inter.to_parquet(out / "interactions.parquet", index=False)
        recs.to_parquet(out / "recommendations.parquet", index=False)
        (out / "match_report.json").write_text(json.dumps({**report, "eval": ev}, indent=2))
    return Result(inter, report, summary, recs, model, weights, ev)


def make_catalog(kind: str) -> Catalog:
    return TmdbCatalog() if kind == "tmdb" else FixtureCatalog()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("export", help="Letterboxd export folder or .zip")
    ap.add_argument("--catalog", choices=["fixture", "tmdb"], default="fixture")
    ap.add_argument("--out", default="data/out")
    ap.add_argument("-n", type=int, default=15)
    a = ap.parse_args()
    res = run(a.export, make_catalog(a.catalog), n=a.n, out_dir=a.out)

    r = res.report
    print(f"\nMatched {r['matched']}/{r['rows']} films ({r['match_rate']:.0%}).")
    if r["unmatched"]:
        print("Unmatched:", "; ".join(r["unmatched"]))
    s = res.summary
    print(f"Watched {s['n_watched']}, rated {s['n_rated']}, average rating {s['avg_rating']}")
    print("\nTop genres:\n", s["genres"].head(5).to_string(index=False))
    print("\nTop directors:\n", s["directors"].head(5).to_string(index=False))
    print("\nRecommendations:")
    print(res.recs[["title", "year", "score", "why", "similar_to"]].to_string(index=False))
    if res.eval:
        print("\nHoldout eval:", res.eval)


if __name__ == "__main__":
    main()
