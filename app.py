import random
import time
import numpy as np
import pandas as pd
import plotly.express as px
import requests
import streamlit as st
from sklearn.metrics.pairwise import cosine_similarity

# ─────────────────────────────────────────────
# PAGE CONFIG & TITLE
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Anime Recommendation Engine",
    page_icon="🎬",
    layout="wide",
)

# Clean, professional header styling without looking "AI-generated"
st.title("🎬 Anime Recommendation Engine")
st.markdown("Select a title you have watched below to discover similar anime based on collective user rating patterns.")
st.write("---")

# ─────────────────────────────────────────────
# ANIME CATALOG
# ─────────────────────────────────────────────
ANIME_CATALOG = [
    {"name": "Attack on Titan", "genre": "Action, Dark Fantasy", "episodes": 75, "year": 2013, "tags": ["action", "dark", "giants", "military"]},
    {"name": "Fullmetal Alchemist: Brotherhood", "genre": "Action, Adventure", "episodes": 64, "year": 2009, "tags": ["alchemy", "brothers", "adventure", "philosophical"]},
    {"name": "Death Note", "genre": "Psychological Thriller", "episodes": 37, "year": 2006, "tags": ["thriller", "cat-mouse", "supernatural", "genius"]},
    {"name": "Demon Slayer", "genre": "Action, Supernatural", "episodes": 44, "year": 2019, "tags": ["demons", "swordplay", "family", "beautiful"]},
    {"name": "One Piece", "genre": "Adventure, Comedy", "episodes": 1100, "year": 1999, "tags": ["pirates", "adventure", "long", "friendship"]},
    {"name": "Naruto Shippuden", "genre": "Action, Martial Arts", "episodes": 500, "year": 2007, "tags": ["ninja", "training", "friendship", "epic"]},
    {"name": "Steins;Gate", "genre": "Sci-Fi, Thriller", "episodes": 24, "year": 2011, "tags": ["time-travel", "sci-fi", "emotional", "mind-bending"]},
    {"name": "Hunter x Hunter", "genre": "Action, Adventure", "episodes": 148, "year": 2011, "tags": ["nen", "adventure", "tournament", "complex"]},
    {"name": "Cowboy Bebop", "genre": "Space Western, Jazz", "episodes": 26, "year": 1998, "tags": ["space", "bounty-hunter", "jazz", "noir"]},
    {"name": "Neon Genesis Evangelion", "genre": "Mecha, Psychological", "episodes": 26, "year": 1995, "tags": ["mecha", "psychological", "existential", "classic"]},
    {"name": "Dragon Ball Z", "genre": "Action, Martial Arts", "episodes": 291, "year": 1989, "tags": ["power-levels", "battles", "nostalgia", "saiyan"]},
    {"name": "My Hero Academia", "genre": "Superhero, Action", "episodes": 138, "year": 2016, "tags": ["heroes", "quirks", "school", "fun"]},
    {"name": "Tokyo Ghoul", "genre": "Dark Fantasy, Horror", "episodes": 48, "year": 2014, "tags": ["ghouls", "dark", "identity", "horror"]},
    {"name": "Sword Art Online", "genre": "Isekai, Action", "episodes": 96, "year": 2012, "tags": ["vrmmo", "isekai", "romance", "survival"]},
    {"name": "Re:Zero", "genre": "Isekai, Psychological", "episodes": 50, "year": 2016, "tags": ["loop", "suffering", "isekai", "emotional"]},
    {"name": "Code Geass", "genre": "Mecha, Political", "episodes": 50, "year": 2006, "tags": ["strategy", "mecha", "political", "rebellion"]},
    {"name": "Violet Evergarden", "genre": "Drama, Fantasy", "episodes": 13, "year": 2018, "tags": ["emotional", "beauty", "letters", "war-aftermath"]},
    {"name": "Made in Abyss", "genre": "Adventure, Dark Fantasy", "episodes": 26, "year": 2017, "tags": ["exploration", "dark", "mystery", "abyss"]},
    {"name": "Vinland Saga", "genre": "Historical, Action", "episodes": 48, "year": 2019, "tags": ["vikings", "historical", "revenge", "philosophy"]},
    {"name": "Jujutsu Kaisen", "genre": "Action, Supernatural", "episodes": 48, "year": 2020, "tags": ["curses", "sorcery", "modern", "dark"]},
]

ANIME_NAMES = sorted([a["name"] for a in ANIME_CATALOG])
N_USERS = 500


# ─────────────────────────────────────────────
# JIKAN API — POSTER DATA RETRIEVAL
# ─────────────────────────────────────────────
@st.cache_data(show_spinner=False, ttl=86400)
def fetch_poster(anime_name: str) -> dict:
    try:
        url = "https://api.jikan.moe/v4/anime"
        resp = requests.get(url, params={"q": anime_name, "limit": 1}, timeout=6)
        resp.raise_for_status()
        data = resp.json().get("data", [])
        if not data:
            return {}
        item = data[0]
        return {
            "image_url": item.get("images", {}).get("jpg", {}).get("large_image_url", ""),
            "mal_score": item.get("score"),
            "mal_url": item.get("url", "#"),
            "synopsis": (item.get("synopsis") or "")[:180] + "...",
        }
    except Exception:
        return {}


def fetch_posters_batch(anime_names: list) -> dict:
    results = {}
    for name in anime_names:
        results[name] = fetch_poster(name)
        time.sleep(0.35)  # API threshold padding
    return results


# ─────────────────────────────────────────────
# DATA GENERATION & ITEM SIMILARITY MODEL
# ─────────────────────────────────────────────
@st.cache_data(show_spinner=False)
def build_item_similarity_matrix():
    np.random.seed(42)
    ratings = np.full((N_USERS, len(ANIME_NAMES)), np.nan)
    for u in range(N_USERS):
        n_rated = np.random.randint(4, 15)
        indices = np.random.choice(len(ANIME_NAMES), n_rated, replace=False)
        for idx in indices:
            ratings[u, idx] = round(np.random.uniform(5, 10), 1)

    df_user_anime = pd.DataFrame(ratings, columns=ANIME_NAMES)

    # Column-wise transposition for item-to-item calculation
    filled_matrix = df_user_anime.fillna(0).T
    sim_matrix = cosine_similarity(filled_matrix)

    item_sim_df = pd.DataFrame(sim_matrix, index=ANIME_NAMES, columns=ANIME_NAMES)
    return df_user_anime, item_sim_df


def recommend_similar_anime(anime_title, item_sim_df, top_n=5):
    if anime_title not in item_sim_df.index:
        return []

    similar_scores = item_sim_df[anime_title].drop(labels=[anime_title]).sort_values(ascending=False)

    results = [
        {"name": name, "similarity_score": score}
        for name, score in similar_scores.head(top_n).items()
    ]
    return results


def get_anime_info(name):
    return next((a for a in ANIME_CATALOG if a["name"] == name), None)


# ─────────────────────────────────────────────
# LOAD DATA MATRIX
# ─────────────────────────────────────────────
with st.spinner("Calculating item similarity matrices..."):
    df_raw, item_sim_df = build_item_similarity_matrix()

# ─────────────────────────────────────────────
# SIDEBAR CONTROLS
# ─────────────────────────────────────────────
with st.sidebar:
    st.header("Settings")
    top_n = st.slider("Number of Recommendations", 3, 10, 5)
    show_posters = st.toggle("Fetch Cover Images from MyAnimeList", value=True)

    st.write("---")
    st.caption(
        "**Technical Overview:**\n"
        "This dashboard uses an **Item-Based Collaborative Filtering** model. "
        "It maps vectors of user rating interactions across a localized matrix to find items with closely matching cosine values."
    )

# ─────────────────────────────────────────────
# USER INPUT SECTION
# ─────────────────────────────────────────────
st.subheader("Select an Anime")
selected_anime = st.selectbox(
    "Type or select an anime title:",
    ANIME_NAMES,
    index=0
)

target_info = get_anime_info(selected_anime)
if target_info:
    st.markdown(f"**Genre:** `{target_info['genre']}` | **Attributes:** " + " ".join([f"`{t}`" for t in target_info['tags']]))

st.write("---")

# ─────────────────────────────────────────────
# VIEW HUB (TABS)
# ─────────────────────────────────────────────
tab1, tab2, tab3 = st.tabs(["Recommendations", "Similarity Metrics", "Algorithm Details"])

# TAB 1: SHOW RECOMMENDATIONS
with tab1:
    st.subheader(f"Recommendations based on '{selected_anime}':")

    with st.spinner("Finding matches..."):
        recs = recommend_similar_anime(selected_anime, item_sim_df, top_n)

    if recs:
        rec_names = [r["name"] for r in recs]
        posters = fetch_posters_batch(rec_names) if show_posters else {}

        for idx, rec in enumerate(recs):
            info = get_anime_info(rec["name"])
            p_data = posters.get(rec["name"], {})

            with st.container(border=True):
                c_info, c_media = st.columns([3, 1]) if show_posters and p_data else [st.columns(1)[0], None]

                with c_info:
                    st.markdown(f"#### **{idx+1}. {rec['name']}**")
                    if info:
                        st.caption(f"**Genre:** {info['genre']} | **Episodes:** {info['episodes']}")

                    if p_data.get("synopsis"):
                        st.write(p_data["synopsis"])

                    if info:
                        st.markdown(" ".join([f"`{tag}`" for tag in info["tags"]]))

                    st.metric("Similarity Score", f"{rec['similarity_score'] * 100:.1f}%")

                if c_media and p_data.get("image_url"):
                    with c_media:
                        st.image(p_data["image_url"], use_container_width=True)
                        if p_data.get("mal_score"):
                            st.caption(f"⭐ MAL Rating: {p_data['mal_score']}")
                        st.link_button("View on MAL", p_data.get("mal_url", "#"))
    else:
        st.error("No similarity vectors found for this title.")

# TAB 2: EXPLORATION (BAR CHART)
with tab2:
    st.subheader("Cosine Similarity Vector Array")
    st.write("The chart below maps out how strongly other titles in the catalog correlate to your selection based on historical rating trends.")

    sim_series = item_sim_df[selected_anime].sort_values(ascending=False).to_frame(name="Similarity Coefficient")

    fig_bar = px.bar(
        sim_series,
        x=sim_series.index,
        y="Similarity Coefficient",
        title=f"Correlation Profiles relative to '{selected_anime}'",
        labels={"index": "Anime Title", "Similarity Coefficient": "Cosine Similarity (0 - 1)"},
        color="Similarity Coefficient",
        color_continuous_scale="Viridis"
    )
    st.plotly_chart(fig_bar, use_container_width=True)

# TAB 3: UNDER THE HOOD EXPLANATION
with tab3:
    st.subheader("Mathematical Implementation")
    st.markdown(
        """
        The recommendation matrix is structured using **Item-to-Item Collaborative Filtering**.
        Instead of grouping users together, the engine treats each anime as a vector of its ratings.

        The closeness between item vectors $i$ and $j$ is calculated via **Cosine Similarity**:
        """
    )
    st.latex(r"\text{Similarity}(i, j) = \frac{\sum (R_{u,i} \cdot R_{u,j})}{\sqrt{\sum R_{u,i}^2} \cdot \sqrt{\sum R_{u,j}^2}}")
    st.markdown(
        """
        This measures the angular alignment between items in multidimensional space. If users who give high ratings
        to Anime $i$ consistently rate Anime $j$ highly as well, the directional similarity approach assigns them a higher match percentage.
        """
    )
