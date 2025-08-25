# reco.py
import pandas as pd
import numpy as np
import pickle
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from pathlib import Path

DATA_PATH = Path("data/items.csv")
MODEL_DIR = Path("models")
MODEL_DIR.mkdir(exist_ok=True)

def load_data():
    df = pd.read_csv(DATA_PATH)
    df["text"] = (
    df["title"].fillna("") + " " +
    df["genres"].fillna("") + " " +
    df["overview"].fillna("") + " " +
    df["tags"].fillna("")
)


    return df

def train_and_save():
    df = load_data()
    vectorizer = TfidfVectorizer(stop_words="english", max_features=3000, ngram_range=(1,2))
    X = vectorizer.fit_transform(df["text"])

    with open(MODEL_DIR / "tfidf.pkl", "wb") as f:
        pickle.dump({"vectorizer": vectorizer, "ids": df["id"].tolist()}, f)

    np.save(MODEL_DIR / "matrix.npy", X.toarray())
    df.to_csv(MODEL_DIR / "items_index.csv", index=False)
    return df

def load_model():
    with open(MODEL_DIR / "tfidf.pkl", "rb") as f:
        meta = pickle.load(f)
    vectorizer = meta["vectorizer"]
    ids = meta["ids"]
    X = np.load(MODEL_DIR / "matrix.npy")
    items_index = pd.read_csv(MODEL_DIR / "items_index.csv")
    return vectorizer, X, ids, items_index

def recommend_by_title(title_query, topk=5):
    _, X, _, items_index = load_model()
    mask = items_index["title"].str.contains(title_query, case=False, na=False)
    if not mask.any():
        return []
    idx = mask[mask].index[0]
    sims = cosine_similarity(X[idx].reshape(1, -1), X)[0]
    sims[idx] = -1
    top_idx = sims.argsort()[::-1][:topk]
    results = items_index.iloc[top_idx][["id","title","type","genres"]].copy()
    results["score"] = sims[top_idx]
    return results.to_dict(orient="records")

def recommend_by_text(free_text, topk=5):
    vectorizer, X, _, items_index = load_model()
    q = vectorizer.transform([free_text]).toarray()
    sims = cosine_similarity(q, X)[0]
    top_idx = sims.argsort()[::-1][:topk]
    results = items_index.iloc[top_idx][["id","title","type","genres"]].copy()
    results["score"] = sims[top_idx]
    return results.to_dict(orient="records")

if __name__ == "__main__":
    train_and_save()
    print("Model hazır ✅")
