import zipfile
from pathlib import Path

import pandas as pd
import pytest

from boxd.catalog import FixtureCatalog, normalize_title
from boxd.importer import build_interactions, load_export
from boxd.pipeline import run

ROOT = Path(__file__).resolve().parent.parent
SAMPLE = ROOT / "data" / "sample_export"


@pytest.fixture(scope="module")
def result():
    return run(SAMPLE, FixtureCatalog(), n=15)


def test_normalize_title():
    assert normalize_title("Amélie") == normalize_title("Amelie")
    assert normalize_title("WALL·E") == normalize_title("WALL-E")
    assert normalize_title("The Matrix") == normalize_title("Matrix")


def test_matcher_year_tolerance_and_miss():
    cat = FixtureCatalog()
    assert cat.match("Frances Ha", 2013) == cat.match("Frances Ha", 2012)   # off by one ok
    assert cat.match("Frances Ha", 2005) is None                            # too far
    assert cat.match("Not A Film", 2000) is None


def test_import_merges_files():
    inter = build_interactions(load_export(SAMPLE))
    row = inter[inter["name"] == "Inception"].iloc[0]
    assert row["watched"] and row["liked"] and row["rating"] == 5
    assert inter[inter["name"] == "Dune"].iloc[0]["on_watchlist"]
    assert pd.isna(inter[inter["name"] == "Whiplash"].iloc[0]["rating"])    # watched, never rated
    assert inter["name"].is_unique


def test_zip_and_folder_agree(tmp_path):
    z = tmp_path / "export.zip"
    with zipfile.ZipFile(z, "w") as zf:
        for f in SAMPLE.rglob("*.csv"):
            zf.write(f, f.relative_to(SAMPLE))
    a = build_interactions(load_export(SAMPLE))
    b = build_interactions(load_export(z))
    pd.testing.assert_frame_equal(a, b)


def test_bad_export_rejected(tmp_path):
    with pytest.raises(ValueError):
        load_export(tmp_path)


def test_match_report(result):
    assert result.report["unmatched"] == ["Some Obscure Student Short (2019)"]
    assert result.report["match_rate"] > 0.95


def test_recs_exclude_seen_and_respect_taste(result):
    seen = set(result.interactions.loc[result.interactions["watched"], "film_id"].dropna())
    assert not set(result.recs["film_id"]) & seen
    titles = list(result.recs["title"])
    # persona loves cerebral sci-fi / Nolan / Villeneuve: these must surface high
    assert {"The Prestige", "Blade Runner 2049"} <= set(titles[:5])
    # persona rates romance and family animation low: none in the top 10
    bad = {"Spirited Away", "My Neighbor Totoro", "Before Sunrise", "Little Women", "Inside Out"}
    assert not bad & set(titles[:10])


def test_director_cap(result):
    assert result.recs["directors"].str.split(", ").str[0].value_counts().max() <= 2


def test_holdout_beats_random(result):
    assert result.eval["hit_at_k"] > result.eval["random_hit_at_k"]


def test_outputs_written(tmp_path):
    run(SAMPLE, FixtureCatalog(), out_dir=tmp_path)
    assert {"interactions.parquet", "recommendations.parquet", "match_report.json"} <= {p.name for p in tmp_path.iterdir()}
