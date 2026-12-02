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
    dataset = load_dataset("recmeapp/mobilerec", data_dir="interactions", split="train[:50000]")
    inter = dataset.to_pandas()
    meta_dataset = load_dataset("recmeapp/mobilerec", data_dir="app_meta", split="train")
    meta = meta_dataset.to_pandas()
    return inter, meta

inter, meta = load_data()

st.sidebar.header("Controls")
users = sorted(inter["uid"].dropna().unique())
user_id = st.sidebar.selectbox("Pick a user", users[:200])
model_choice = st.sidebar.radio("Model", ["Popularity baseline", "Personalized (category-based)"])

# Merge user history
hist = inter[inter["uid"] == user_id].merge(meta, on="app_package", how="left")

# Safely find the category column name (it might be 'app_category' or 'category')
cat_col = "app_category" if "app_category" in hist.columns else "category"

st.subheader(f"User {user_id} — history ({len(hist)} apps)")
# Safely display whatever columns we can find
display_cols = []
if "app_name" in hist.columns: display_cols.append("app_name")
if cat_col in hist.columns: display_cols.append(cat_col)
if "rating" in hist.columns: display_cols.append("rating")

if len(display_cols) > 0:
    st.dataframe(hist[display_cols].head(20), use_container_width=True)
else:
    st.write(hist.head(20))

@st.cache_data
def popularity_topk(k=10):
    pop = inter.groupby("app_package").size().sort_values(ascending=False).head(k)
    out = meta[meta["app_package"].isin(pop.index)].copy()
    out["reason"] = "Globally most-reviewed app"
    return out

@st.cache_data
def personalized_topk(user_id, k=10):
    seen = set(inter.loc[inter["uid"] == user_id, "app_package"])
    
    # Safely find categories
    user_apps = meta[meta["app_package"].isin(seen)]
    if cat_col in user_apps.columns:
        user_cats = user_apps[cat_col].value_counts()
    else:
        return popularity_topk(k) # Fallback if category is missing
        
    if user_cats.empty:
        return popularity_topk(k)
    
    top_cats = user_cats.head(3).index.tolist()
    cand = meta[(~meta["app_package"].isin(seen)) & (meta[cat_col].isin(top_cats))].copy()
    if cand.empty:
        return popularity_topk(k)
        
    cand = cand.sample(min(k, len(cand)), random_state=42)
    cand["reason"] = "Matches your top category: " + cand[cat_col].astype(str)
    return cand

st.subheader("Top-10 Recommendations")
if model_choice == "Popularity baseline":
    recs = popularity_topk()
else:
    recs = personalized_topk(user_id)

# Safely display recommendations
rec_display_cols = []
if "app_name" in recs.columns: rec_display_cols.append("app_name")
if cat_col in recs.columns: rec_display_cols.append(cat_col)
if "rating" in recs.columns: rec_display_cols.append("rating")
if "avg_rating" in recs.columns: rec_display_cols.append("avg_rating")
if "reason" in recs.columns: rec_display_cols.append("reason")

if len(rec_display_cols) > 0:
    st.dataframe(recs[rec_display_cols], use_container_width=True)
else:
    st.write(recs)
    
st.caption("The 'reason' column is the explainability component required by the brief.")
    
   


    

  
