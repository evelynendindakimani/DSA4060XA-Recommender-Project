import streamlit as st
import pandas as pd
import numpy as np

st.set_page_config(page_title="Mobile App Recommender", layout="wide")
st.title("📱 Mobile App Recommender")
st.caption("DSA 4060XA — Individual Project | MobileRec dataset")

@st.cache_data
def load_data():
    st.info("Downloading sample data... (this takes 10 seconds)")
    from datasets import load_dataset
    
    # Increased to 100k to give SVD more data to learn from
    dataset = load_dataset("recmeapp/mobilerec", data_dir="interactions", split="train[:100000]")
    inter = dataset.to_pandas()
    
    meta_dataset = load_dataset("recmeapp/mobilerec", data_dir="app_meta", split="train")
    meta = meta_dataset.to_pandas()
    return inter, meta

inter, meta = load_data()

st.sidebar.header("Controls")
users = sorted(inter["uid"].dropna().unique())
user_id = st.sidebar.selectbox("Pick a user", users[:200])
model_choice = st.sidebar.radio(
    "Model", 
    ["Popularity baseline", "Content-based (Categories)", "Collaborative Filtering (SVD)"]
)

cat_col = "app_category" if "app_category" in meta.columns else "category"

hist = inter[inter["uid"] == user_id].merge(meta, on="app_package", how="left")
st.subheader(f"User {user_id} — history ({len(hist)} apps)")
display_cols = [c for c in ["app_name", cat_col, "rating"] if c in hist.columns]
st.dataframe(hist[display_cols].head(20), use_container_width=True)

@st.cache_data
def popularity_topk(k=10):
    pop = inter.groupby("app_package").size().sort_values(ascending=False).head(k)
    out = meta[meta["app_package"].isin(pop.index)].copy()
    out["reason"] = "Globally most-reviewed app"
    return out

@st.cache_data
def content_topk(user_id, k=10):
    seen = set(inter.loc[inter["uid"] == user_id, "app_package"])
    user_apps = meta[meta["app_package"].isin(seen)]
    if cat_col not in user_apps.columns or user_apps.empty: return popularity_topk(k)
    top_cats = user_apps[cat_col].value_counts().head(3).index.tolist()
    cand = meta[(~meta["app_package"].isin(seen)) & (meta[cat_col].isin(top_cats))].copy()
    if cand.empty: return popularity_topk(k)
    cand = cand.sample(min(k, len(cand)), random_state=42)
    cand["reason"] = "Matches your top category: " + cand[cat_col].astype(str)
    return cand

@st.cache_resource
def train_svd():
    from surprise import Dataset, Reader, SVD
    # Train on a subset to keep it fast
    train_data = inter[['uid', 'app_package', 'rating']].dropna().sample(n=50000, random_state=42)
    reader = Reader(rating_scale=(1, 5))
    data = Dataset.load_from_df(train_data, reader)
    trainset = data.build_full_trainset()
    algo = SVD(n_factors=50, random_state=42)
    algo.fit(trainset)
    return algo

@st.cache_data
def svd_topk(user_id, k=10):
    algo = train_svd()
    seen = set(inter.loc[inter["uid"] == user_id, "app_package"])
    # Score 500 random unseen apps for speed
    all_apps = meta["app_package"].unique()
    unseen = [a for a in all_apps if a not in seen]
    import random
    random.seed(42)
    candidates = random.sample(unseen, min(500, len(unseen)))
    
    predictions = []
    for app in candidates:
        pred = algo.predict(user_id, app)
        predictions.append((app, pred.est))
        
    predictions.sort(key=lambda x: x[1], reverse=True)
    top_apps = [p[0] for p in predictions[:k]]
    
    out = meta[meta["app_package"].isin(top_apps)].copy()
    out["predicted_rating"] = [p[1] for p in predictions[:k]]
    out["reason"] = "Users with similar taste also liked this"
    return out

st.subheader("Top-10 Recommendations")

if model_choice == "Popularity baseline":
    recs = popularity_topk()
    final_cols = [c for c in ["app_name", cat_col, "avg_rating", "reason"] if c in recs.columns]
    st.dataframe(recs[final_cols], use_container_width=True)

elif model_choice == "Content-based (Categories)":
    recs = content_topk(user_id)
    final_cols = [c for c in ["app_name", cat_col, "avg_rating", "reason"] if c in recs.columns]
    st.dataframe(recs[final_cols], use_container_width=True)

else: # SVD
    with st.spinner("Training Matrix Factorization model (this takes 15 seconds)..."):
        recs = svd_topk(user_id)
    final_cols = [c for c in ["app_name", cat_col, "predicted_rating", "reason"] if c in recs.columns]
    st.dataframe(recs[final_cols], use_container_width=True)




    
   


    

  
