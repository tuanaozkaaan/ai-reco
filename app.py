from flask import Flask, render_template, request, jsonify
from reco import train_and_save, recommend_by_title, recommend_by_text
from pathlib import Path

app = Flask(__name__)

# Model dosyaları yoksa ilk çalıştırmada eğit
if not Path("models/tfidf.pkl").exists():
    train_and_save()

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/api/reco/title", methods=["GET"])
def api_reco_title():
    q = request.args.get("q", "").strip()
    k = int(request.args.get("k", 5))
    if not q:
        return jsonify([])
    return jsonify(recommend_by_title(q, k))

@app.route("/api/reco/text", methods=["POST"])
def api_reco_text():
    data = request.get_json(force=True) or {}
    q = (data.get("q") or "").strip()
    k = int(data.get("k") or 5)
    if not q:
        return jsonify([])
    return jsonify(recommend_by_text(q, k))

if __name__ == "__main__":
    app.run(debug=True)

