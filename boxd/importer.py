"""Parse a Letterboxd data export (a folder or the .zip the site gives you).

Layout of the export, as far as we rely on it:
    ratings.csv        Date, Name, Year, Letterboxd URI, Rating
    watched.csv        Date, Name, Year, Letterboxd URI
    watchlist.csv      Date, Name, Year, Letterboxd URI
    likes/films.csv    Date, Name, Year, Letterboxd URI
    diary.csv          Date, Name, Year, Letterboxd URI, Rating, Rewatch, Tags, Watched Date

Every file is optional except that we need at least one of ratings/watched.
The output is one tidy row per film (the "silver" table) with boolean flags,
so downstream code never has to know about the export's file layout.
"""
from __future__ import annotations

import io
import zipfile
from pathlib import Path

import pandas as pd

KEY = ["Name", "Year"]


def _read(source: Path | zipfile.ZipFile, rel: str) -> pd.DataFrame | None:
    """Read rel (e.g. 'likes/films.csv') from a folder or zip; None if absent."""
    if isinstance(source, zipfile.ZipFile):
        names = {n.lower(): n for n in source.namelist()}
        hit = next((orig for low, orig in names.items() if low.endswith(rel.lower())), None)
        if hit is None:
            return None
        with source.open(hit) as fh:
            return pd.read_csv(io.BytesIO(fh.read()))
    path = source / rel
    return pd.read_csv(path) if path.exists() else None


def load_export(path: str | Path | io.IOBase) -> dict[str, pd.DataFrame]:
    """Return the raw tables found in an export, keyed by short name."""
    if hasattr(path, "read"):                       # uploaded file object (Streamlit)
        source: Path | zipfile.ZipFile = zipfile.ZipFile(path)
    else:
        p = Path(path)
        source = zipfile.ZipFile(p) if p.suffix.lower() == ".zip" else p
    files = {"ratings": "ratings.csv", "watched": "watched.csv", "watchlist": "watchlist.csv",
             "likes": "likes/films.csv", "diary": "diary.csv"}
    tables = {k: df for k, rel in files.items() if (df := _read(source, rel)) is not None}
    if "ratings" not in tables and "watched" not in tables:
        raise ValueError("No ratings.csv or watched.csv found - is this a Letterboxd export?")
    return tables


def build_interactions(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Merge the export files into one row per film with flags.

    Columns: name, year, uri, rating (NaN if unrated), watched, liked,
    on_watchlist, rewatch_count, last_watched.
    """
    frames = []

    def tag(key: str, **flags):
        df = tables.get(key)
        if df is None or df.empty:
            return
        df = df.copy()
        for col, val in flags.items():
            df[col] = val
        frames.append(df)

    tag("ratings", watched=True)
    tag("watched", watched=True)
    tag("likes", liked=True)
    tag("watchlist", on_watchlist=True)
    diary = tables.get("diary")
    if diary is not None and not diary.empty:
        d = diary.copy()
        d["watched"] = True
        d["last_watched"] = pd.to_datetime(d.get("Watched Date", d["Date"]), errors="coerce")
        d["rewatch_count"] = d.get("Rewatch", pd.Series("", index=d.index)).astype(str).str.lower().eq("yes").astype(int)
        frames.append(d)

    allrows = pd.concat(frames, ignore_index=True)
    for col, default in [("watched", False), ("liked", False), ("on_watchlist", False),
                         ("rewatch_count", 0)]:
        if col not in allrows:
            allrows[col] = default
        allrows[col] = allrows[col].fillna(default)
    if "Rating" not in allrows:
        allrows["Rating"] = float("nan")
    if "last_watched" not in allrows:
        allrows["last_watched"] = pd.NaT
    allrows["Date"] = pd.to_datetime(allrows["Date"], errors="coerce")
    allrows["last_watched"] = allrows["last_watched"].fillna(allrows["Date"])

    out = (allrows.groupby(KEY, dropna=False)
           .agg(uri=("Letterboxd URI", "first"),
                rating=("Rating", "max"),
                watched=("watched", "max"),
                liked=("liked", "max"),
                on_watchlist=("on_watchlist", "max"),
                rewatch_count=("rewatch_count", "sum"),
                last_watched=("last_watched", "max"))
           .reset_index()
           .rename(columns={"Name": "name", "Year": "year"}))
    for col in ("watched", "liked", "on_watchlist"):
        out[col] = out[col].astype(bool)
    # a film on the watchlist that was later watched is no longer "to watch"
    out.loc[out["watched"], "on_watchlist"] = False
    out["year"] = pd.to_numeric(out["year"], errors="coerce").astype("Int64")
    return out.sort_values(["watched", "rating"], ascending=False).reset_index(drop=True)
