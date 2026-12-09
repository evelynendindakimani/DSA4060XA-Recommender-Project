# Mobile App Recommender System (DSA 4060XA)

**Student Name:** Evelyne Kimani  
**Student ID:** 666813  
**Course:** DSA 4060XA — Recommender Systems  
**Institution:** United States International University - Africa (USIU-Africa)  
**Project Option:** #16 — Mobile App Recommender System  

---

## 1. Project Overview

With millions of mobile applications available on the Google Play Store, users face significant discovery overload beyond top-chart apps. This project designs, implements, evaluates, and demonstrates a personalized **Mobile App Recommender System** that generates ranked Top-N app recommendations (`N = 10`) tailored to individual user preferences.

The system progresses across three modeling tiers:
1. **Popularity Baseline:** Global weighted popularity ranking based on interaction volume and average ratings.
2. **Personalized Model (Content-Based Filtering):** TF-IDF vectorization and cosine similarity over app categories, titles, and text descriptions to construct user taste profiles.
3. **Advanced Model (Matrix Factorization — SVD):** Singular Value Decomposition with user and item biases to uncover latent user-app preference dimensions.

---

## 2. Dataset Description

This project uses the **MobileRec** dataset (`recmeapp/mobilerec`) hosted on Hugging Face, a large-scale mobile application recommendation benchmark built from Google Play user interaction logs.

* **Source:** [Hugging Face — `recmeapp/mobilerec`](https://huggingface.co/datasets/recmeapp/mobilerec)
* **Full Corpus Scale:** 19.3M+ interactions across 0.7M+ users, 10,173 unique apps, and 48 Google Play categories (5-core filtered).
* **Working Files (`data/raw/`):**
  * `app_sample_meta.csv` — Application metadata (`app_package`, `app_name`, `app_category`, `description`, `developer`, `price`, `avg_rating`, `num_reviews`).
  * `app_sample_interactions.csv` — User-item interaction logs (`uid`, `app_package`, `rating`, `review_text`, `formated_date`).
* **Train/Test Split:** Chronological 80% / 20% split ordered by `formated_date` to prevent temporal data leakage.
## 3. live demo
https://dsa4060xa-recommender-project-r4ufmszdl3imjve64bwkhp.streamlit.app/


## 4. Repository Structure

```text
DSA4060XA-Recommender-Project/
├── README.md
├── requirements.txt
├── PROJECT_REPORT.pdf
├── data/
│   ├── raw/
│   │   ├── app_sample_meta.csv
│   │   └── app_sample_interactions.csv
├── notebooks/
│   ├── mobileApp1.ipynb
├── src/
│   └── app.py
├── app/
│   └── app.py
└── images/
