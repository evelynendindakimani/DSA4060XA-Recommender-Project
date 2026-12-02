import streamlit as st
import pandas as pd
import numpy as np

st.set_page_config(page_title="Mobile App Recommender", layout="wide")
st.title("📱 Mobile App Recommender")
st.caption("DSA 4060XA — Individual Project | MobileRec dataset")

@st.cache_data
def load_data():
    inter = pd.read_csv("data/app_sample_interactions.csv")
    meta  = pd.read_csv("data/app_sample_meta.csv")
    return inter, meta

inter, meta = load_data()

st.sidebar.header("Controls")
users = sorted(inter["uid"].dropna().unique())
user_id = st.sidebar.selectbox("Pick a user", users[:200])
model_choice = st.sidebar.radio("Model", ["Popularity baseline", "Personalized (category-based)"])

hist = inter[inter["uid"] == user_id].merge(meta, on="app_package", how="left")
st.subheader(f"User {user_id} — history ({len(hist)} apps)")
st.dataframe(hist[["app_name", "app_category", "rating"]].head(20), use_container_width=True)

@st.cache_data
def popularity_topk(k=10):
    pop = inter.groupby("app_package").size().sort_values(ascending=False).head(k)
    out = meta[meta["app_package"].isin(pop.index)][["app_package", "app_name", "app_category", "avg_rating"]].copy()
    out["reason"] = "Globally most-reviewed app"
    return out

@st.cache_data
def personalized_topk(user_id, k=10):
    seen = set(inter.loc[inter["uid"] == user_id, "app_package"])
    user_cats = meta[meta["app_package"].isin(seen)]["app_category"].value_counts()
    if user_cats.empty:
        return popularity_topk(k)
    top_cats = user_cats.head(3).index.tolist()
    cand = meta[(~meta["app_package"].isin(seen)) & (meta["app_category"].isin(top_cats))].copy()
    if cand.empty:
        return popularity_topk(k)
    cand = cand.sample(min(k, len(cand)), random_state=42)
    cand["reason"] = "Matches your top category: " + cand["app_category"]
    return cand[["app_package", "app_name", "app_category", "avg_rating", "reason"]]

st.subheader("Top-10 Recommendations")
if model_choice == "Popularity baseline":
    recs = popularity_topk()
else:
    recs = personalized_topk(user_id)

st.dataframe(recs, use_container_width=True)
st.caption("The 'reason' column is the explainability component required by the brief.")
