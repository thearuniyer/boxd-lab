"""Generate a fake Letterboxd export for testing (no real user data).

The persona loves cerebral sci-fi, crime thrillers and Kubrick-style cinema
and is lukewarm on romances and family animation. A few rows deliberately
exercise the matcher: an accented title, a "WALL-E" spelling difference, a
year that is off by one, and a film that exists nowhere in the catalog.

Usage: python make_sample.py [output_dir]
"""
import sys
import zlib
from pathlib import Path

import pandas as pd

RATINGS = {
    ("Inception", 2010): 5, ("Interstellar", 2014): 4.5, ("The Dark Knight", 2008): 5,
    ("Memento", 2000): 4.5, ("Arrival", 2016): 4.5, ("Prisoners", 2013): 4,
    ("Sicario", 2015): 4, ("2001: A Space Odyssey", 1968): 4, ("The Matrix", 1999): 4.5,
    ("Alien", 1979): 4, ("Fargo", 1996): 4, ("No Country for Old Men", 2007): 4.5,
    ("Heat", 1995): 4, ("Goodfellas", 1990): 4, ("Pulp Fiction", 1994): 4,
    ("Parasite", 2019): 4.5, ("Oldboy", 2003): 4, ("Taxi Driver", 1976): 3.5,
    ("The Shining", 1980): 4, ("Get Out", 2017): 3.5, ("Toy Story", 1995): 2.5,
    ("Up", 2009): 3, ("Titanic", 1997): 2.5, ("La La Land", 2016): 2,
    ("Lady Bird", 2017): 2.5, ("Amelie", 2001): 2.5,           # accent dropped on purpose
    ("Frances Ha", 2013): 2,                                   # year off by one on purpose
    ("Moonrise Kingdom", 2012): 2.5, ("Mad Max: Fury Road", 2015): 3.5,
    ("Die Hard", 1988): 3.5, ("Psycho", 1960): 3.5, ("The Terminator", 1984): 4,
    ("WALL-E", 2008): 3.5,                                     # catalog spells it WALL·E
    ("Some Obscure Student Short", 2019): 3,                   # not in any catalog
}
EXTRA_WATCHED = [("Whiplash", 2014), ("Boyhood", 2014)]        # seen, never rated
WATCHLIST = [("Blade Runner 2049", 2017), ("Dune", 2021), ("Vertigo", 1958)]
LIKES = [n for n, r in RATINGS.items() if r >= 4.5]


def uri(name: str) -> str:
    return "https://boxd.it/" + format(zlib.crc32(name.encode()) & 0xFFFFFF, "x")


def main(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    (out / "likes").mkdir(exist_ok=True)
    days = pd.date_range("2024-01-05", periods=len(RATINGS) + len(EXTRA_WATCHED), freq="9D")

    def frame(items, rating=False):
        rows = []
        for i, (name, year) in enumerate(items):
            row = {"Date": days[i % len(days)].date().isoformat(), "Name": name,
                   "Year": year, "Letterboxd URI": uri(name)}
            if rating:
                row["Rating"] = RATINGS[(name, year)]
            rows.append(row)
        return pd.DataFrame(rows)

    frame(list(RATINGS), rating=True).to_csv(out / "ratings.csv", index=False)
    frame(list(RATINGS) + EXTRA_WATCHED).to_csv(out / "watched.csv", index=False)
    frame(WATCHLIST).to_csv(out / "watchlist.csv", index=False)
    frame(LIKES).to_csv(out / "likes" / "films.csv", index=False)
    print(f"wrote sample export to {out}")


if __name__ == "__main__":
    main(Path(sys.argv[1] if len(sys.argv) > 1 else "data/sample_export"))
