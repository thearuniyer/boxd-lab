"""Streamlit front end:  streamlit run app.py"""
from pathlib import Path

import streamlit as st

from boxd.catalog import FixtureCatalog, TmdbCatalog
from boxd.pipeline import run

SAMPLE = Path(__file__).parent / "data" / "sample_export"

st.set_page_config(page_title="boxd-lab", page_icon="🎞️", layout="wide")
st.title("🎞️ boxd-lab")
st.caption("Import your Letterboxd export, see your taste profile, get recommendations.")

with st.sidebar:
    st.header("1 · Your data")
    upload = st.file_uploader("Letterboxd export (.zip)", type="zip",
                              help="Letterboxd → Settings → Data → Export your data")
    use_sample = st.checkbox("Use the bundled sample export", value=upload is None, disabled=upload is not None)
    st.header("2 · Film catalog")
    has_key = bool(__import__("os").environ.get("TMDB_API_KEY"))
    catalog_kind = st.radio("Source", ["Fixture (73 films, offline)", "TMDB (live)"],
                            index=1 if has_key else 0,
                            help="TMDB needs a TMDB_API_KEY environment variable.")
    n = st.slider("Recommendations", 5, 30, 15)
    go = st.button("Build my profile", type="primary")


@st.cache_data(show_spinner="Importing, matching and scoring…")
def compute(source_key, source_bytes, kind, n):
    catalog = TmdbCatalog() if kind.startswith("TMDB") else FixtureCatalog()
    import io
    source = io.BytesIO(source_bytes) if source_bytes else str(SAMPLE)
    return run(source, catalog, n=n)


if go or "result" in st.session_state:
    if go:
        if upload is not None:
            st.session_state.result = compute(upload.name, upload.getvalue(), catalog_kind, n)
        elif use_sample:
            st.session_state.result = compute("sample", None, catalog_kind, n)
        else:
            st.warning("Upload an export or tick the sample option.")
            st.stop()
    res = st.session_state.result
    s, rep = res.summary, res.report

    tab_profile, tab_recs, tab_import = st.tabs(["Your taste", "Recommendations", "Import report"])

    with tab_profile:
        c1, c2, c3 = st.columns(3)
        c1.metric("Films watched", s["n_watched"])
        c2.metric("Rated", s["n_rated"])
        c3.metric("Average rating", s["avg_rating"])
        left, right = st.columns(2)
        with left:
            st.subheader("What you lean towards")
            st.caption("Affinity = how far above or below your own average you rate films with this trait.")
            if not s["genres"].empty:
                st.bar_chart(s["genres"].set_index("name")["affinity"])
            if not s["directors"].empty:
                st.dataframe(s["directors"].head(8), hide_index=True, width="stretch")
        with right:
            st.subheader("How you rate")
            st.bar_chart(s["rating_hist"])
            if not s["decades"].empty:
                st.dataframe(s["decades"], hide_index=True, width="stretch")

    with tab_recs:
        st.subheader("Because of what you rated")
        st.dataframe(
            res.recs.rename(columns={"similar_to": "closest favourite", "on_watchlist": "on your watchlist"})
            [["title", "year", "score", "why", "closest favourite", "on your watchlist"]],
            hide_index=True, width="stretch")
        if catalog_kind.startswith("TMDB"):
            st.caption("This product uses the TMDB API but is not endorsed or certified by TMDB.")

    with tab_import:
        st.metric("Matched to catalog", f"{rep['matched']} / {rep['rows']}", f"{rep['match_rate']:.0%}")
        if rep["unmatched"]:
            st.write("Couldn't match (add them manually later, or they're missing from the catalog):")
            st.write(rep["unmatched"])
        if res.eval:
            st.subheader("Quick quality check")
            st.write(res.eval)
            st.caption("Hides some of your favourites, rebuilds your profile without them, and checks whether "
                       "they still rank near the top. Compare against 'random' - only meaningful with a large catalog.")
        with st.expander("Cleaned import table"):
            st.dataframe(res.interactions, hide_index=True)
else:
    st.info("Pick your data in the sidebar and press **Build my profile**.")
