import pandas as pd
from pathlib import Path

# Doğru yol: Kaggle'dan indirdiğin movies.csv dosyasının yolu
df = pd.read_csv("movies.csv/movie.csv")

# Bizim app'in beklediği format
converted = pd.DataFrame({
    "id": df["movieId"],
    "title": df["title"],
    "type": "film",
    "genres": df["genres"],
    "overview": "",
    "tags": ""
})

converted.to_csv("data/items.csv", index=False)
print("✅ Dönüştürüldü:", len(converted), "film yazıldı.")
