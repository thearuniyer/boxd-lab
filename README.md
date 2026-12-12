# boxd-lab

Import your Letterboxd export, see a taste profile, get explainable movie recommendations.
Short term: a data-engineering portfolio project. Long term: the logging + taste-matching
foundation of a Letterboxd alternative.

## Run it

```bash
pip install -r requirements.txt
python make_sample.py data/sample_export     # fake export for testing (already included)
python -m pytest                              # 10 tests
python -m boxd.pipeline data/sample_export    # CLI, offline fixture catalog
streamlit run app.py                          # UI
```

### With your own data + TMDB

1. Letterboxd -> Settings -> Data -> *Export your data* (gives a .zip).
2. Free TMDB key: themoviedb.org -> Settings -> API (choose the non-commercial option).
3. `export TMDB_API_KEY=...` (Git Bash: same), then
   `python -m boxd.pipeline path/to/letterboxd-export.zip --catalog tmdb`
   or `streamlit run app.py` and upload the zip.

`TmdbCatalog` is written against TMDB's v3 docs but has **not** been run against the live
API yet (the build environment blocked it). Expect to fix small things on the first run.

## How it works

```
export.zip ──► importer ──► silver interactions ──► catalog.match ──► TasteModel ──► recs
 (CSV files)    one row/film   (flags, rating)       (title+year→id)   (profile)     (+why)
```

| Module | Job |
|---|---|
| `boxd/importer.py` | Parse zip/folder; merge ratings, watched, likes, watchlist, diary into one row per film |
| `boxd/catalog.py` | `match(title, year)` + metadata. `FixtureCatalog` (offline) and `TmdbCatalog` (SQLite-cached) share one interface |
| `boxd/taste.py` | TF-IDF feature vectors; profile = Σ (rating − your mean + like bonus) × film vector; cosine scoring; explanations; hold-out eval |
| `boxd/pipeline.py` | Orchestration + parquet/JSON outputs in `data/out/` |
| `app.py` | Streamlit UI |

Recommendations explain themselves ("dir. Denis Villeneuve · Sci-Fi · Drama", closest favourite)
and cap at 2 films per director to avoid a wall of one filmmaker.

## Known limits

- **Matching** is title + year (±1). Letterboxd's export has no TMDB id. Ambiguous or renamed
  films go to the unmatched list; a "confirm this match" UI is the next improvement.
- **Eval** hides some of your favourites and checks they still rank high vs a random baseline.
  On the 73-film fixture this is only a sanity check; it becomes meaningful with TMDB candidates.
- **Content-based only**: it knows genres/directors/cast, not "vibe". Collaborative signals need many users.

## Data terms

TMDB: free for non-commercial use with attribution; commercial use needs a written agreement.
Cached responses are kept <6 months. TMDB sits behind `Catalog` so it can be swapped.
Display "This product uses the TMDB API but is not endorsed or certified by TMDB."
