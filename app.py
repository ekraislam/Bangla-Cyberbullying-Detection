"""
CSE 414 NLP Lab Project — Standalone Bangla Cyberbullying Detection Web Application
Launch from terminal:
    python app.py
Opens automatically at http://127.0.0.1:5000 in your web browser.
"""

import argparse
import json
import os
import re
import threading
import time
import unicodedata
import webbrowser
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from flask import Flask, jsonify, render_template, request

BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR / "bangla_online_comments_dataset.xlsx"
SAVE_DIR = BASE_DIR / "saved_models"
DATASET_CACHE_PATH = SAVE_DIR / "dataset_cache.csv.gz"
TFIDF_MODEL_PATH = SAVE_DIR / "bangla_tfidf_svm_model.joblib"
BANGLABERT_DIR = SAVE_DIR / "saved_banglabert_cyberbullying"
ANALYTICS_PATH = SAVE_DIR / "analytics_summary.json"

app = Flask(__name__, template_folder="templates", static_folder="static")
app.config["TEMPLATES_AUTO_RELOAD"] = True
app.config["SEND_FILE_MAX_AGE_DEFAULT"] = 0


@app.after_request
def disable_stale_cache(response):
    response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
    response.headers["Pragma"] = "no-cache"
    response.headers["Expires"] = "0"
    return response

# Category display metadata
CATEGORY_INFO = {
    "not bully": {
        "title": "Safe Comment (Not Bully)",
        "bn_title": "নিরাপদ কমেন্ট (সাইবারবুলিং নয়)",
        "severity": "Safe",
        "is_bully": False,
        "color": "#10b981",
    },
    "troll": {
        "title": "Troll / Mockery",
        "bn_title": "ট্রল / উপহাসমূলক কমেন্ট",
        "severity": "Moderate Risk",
        "is_bully": True,
        "color": "#f59e0b",
    },
    "religious": {
        "title": "Religious Hate Speech",
        "bn_title": "ধর্মীয় বিদ্বেষমূলক কমেন্ট",
        "severity": "High Risk",
        "is_bully": True,
        "color": "#ef4444",
    },
    "sexual": {
        "title": "Sexual Harassment",
        "bn_title": "যৌন হয়রানিমূলক কমেন্ট",
        "severity": "High Risk",
        "is_bully": True,
        "color": "#e11d48",
    },
    "threat": {
        "title": "Violent Threat",
        "bn_title": "হুমকিমূলক কমেন্ট",
        "severity": "Critical Risk",
        "is_bully": True,
        "color": "#b91c1c",
    },
}

# Global runtime state
STATE = {
    "loaded": False,
    "tfidf_bundle": None,
    "bert_model": None,
    "bert_tokenizer": None,
    "bert_device": None,
    "bert_id2label": None,
    "buet_normalizer": None,
    "dataset_df": None,
    "analytics": None,
}


def clean_bangla_light(text: str) -> str:
    text = unicodedata.normalize("NFKC", str(text))
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = re.sub(r"<.*?>", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    if STATE["buet_normalizer"] is not None:
        try:
            text = STATE["buet_normalizer"](text)
        except Exception:
            pass
    return text if text else "খালি"


_LOAD_LOCK = threading.Lock()


def load_resources():
    """Thread-safe loader for model, optional BanglaBERT, analytics, and dataset."""
    if STATE["loaded"]:
        return
    with _LOAD_LOCK:
        if STATE["loaded"]:
            return
        # Optional BUET normalizer
        try:
            from normalizer import normalize as buet_norm
            STATE["buet_normalizer"] = buet_norm
        except Exception:
            STATE["buet_normalizer"] = None

        # 1. Load local TF-IDF + Calibrated LinearSVC model
        if TFIDF_MODEL_PATH.exists():
            STATE["tfidf_bundle"] = joblib.load(TFIDF_MODEL_PATH)
            print(f"[OK] Loaded Local NLP Model: {TFIDF_MODEL_PATH.name}")
        else:
            print(f"[WARN] Local model not found at {TFIDF_MODEL_PATH}. Run 'python train_local_model.py' first.")

        # 2. Auto-detect Fine-Tuned BanglaBERT exported from Google Colab
        if BANGLABERT_DIR.exists() and (BANGLABERT_DIR / "config.json").exists():
            try:
                import torch
                from transformers import AutoModelForSequenceClassification, AutoTokenizer

                device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
                tok = AutoTokenizer.from_pretrained(str(BANGLABERT_DIR))
                mdl = AutoModelForSequenceClassification.from_pretrained(str(BANGLABERT_DIR)).to(device)
                mdl.eval()

                raw_id2label = getattr(mdl.config, "id2label", None) or {}
                id2label = {int(k): str(v).lower() for k, v in raw_id2label.items()}
                if not id2label and STATE["tfidf_bundle"]:
                    id2label = STATE["tfidf_bundle"]["id2label"]

                STATE["bert_tokenizer"] = tok
                STATE["bert_model"] = mdl
                STATE["bert_device"] = device
                STATE["bert_id2label"] = id2label
                print(f"[OK] Loaded Fine-Tuned BanglaBERT from {BANGLABERT_DIR} (Device: {device})")
            except Exception as exc:
                print(f"[WARN] Could not load BanglaBERT from {BANGLABERT_DIR}: {exc}")

        # 3. Load analytics JSON
        if ANALYTICS_PATH.exists():
            STATE["analytics"] = json.loads(ANALYTICS_PATH.read_text(encoding="utf-8"))
            print(f"[OK] Loaded Analytics Summary: {ANALYTICS_PATH.name}")

        # 4. Load raw 44,001-row dataset (prefer fast compressed CSV cache over slow openpyxl)
        df = None
        if DATASET_CACHE_PATH.exists():
            df = pd.read_csv(DATASET_CACHE_PATH)
            print(f"[OK] Loaded Dataset Explorer (fast cache): {len(df):,} rows")
        elif DATASET_PATH.exists():
            df = pd.read_excel(DATASET_PATH, engine="openpyxl")
            print(f"[OK] Loaded Dataset Explorer: {len(df):,} rows from {DATASET_PATH.name}")

        if df is not None:
            df["comment"] = df["comment"].fillna("").astype(str)
            df["label"] = df["label"].fillna("").astype(str).str.strip().str.lower()
            df["Category"] = df["Category"].fillna("Unknown").astype(str)
            df["Gender"] = df["Gender"].fillna("Unknown").astype(str)
            df["comment react number"] = df["comment react number"].fillna(0).astype(int)
            STATE["dataset_df"] = df

        STATE["loaded"] = True


@app.before_request
def ensure_loaded():
    if not STATE["loaded"]:
        load_resources()


# Preload immediately when imported by WSGI servers (e.g. gunicorn --preload)
if __name__ != "__main__":
    load_resources()


def get_available_models():
    models = []
    if STATE["bert_model"] is not None:
        models.append({
            "id": "banglabert",
            "name": "Fine-Tuned BanglaBERT (Colab Transformer)",
            "badge": "Transformer",
            "accuracy": None,
        })
    if STATE["tfidf_bundle"] is not None:
        m = STATE["tfidf_bundle"].get("metrics", {})
        models.append({
            "id": "tfidf_svm",
            "name": "TF-IDF + Calibrated SVM",
            "badge": "Local ML",
            "accuracy": m.get("accuracy"),
            "macro_f1": m.get("macro_f1"),
        })
    return models


def predict_single(comment: str, requested_model: str = "auto"):
    t0 = time.perf_counter()
    norm_text = clean_bangla_light(comment)

    use_bert = (
        (requested_model == "banglabert" and STATE["bert_model"] is not None)
        or (requested_model == "auto" and STATE["bert_model"] is not None)
    )

    if use_bert:
        import torch

        tok = STATE["bert_tokenizer"]
        mdl = STATE["bert_model"]
        dev = STATE["bert_device"]
        id2label = STATE["bert_id2label"]

        inputs = tok(norm_text, return_tensors="pt", truncation=True, max_length=128)
        inputs = {k: v.to(dev) for k, v in inputs.items()}
        with torch.no_grad():
            logits = mdl(**inputs).logits
            probs = torch.softmax(logits, dim=-1).squeeze(0).cpu().numpy()

        model_used_id = "banglabert"
        model_used_name = "Fine-Tuned BanglaBERT (Colab)"
    elif STATE["tfidf_bundle"] is not None:
        bundle = STATE["tfidf_bundle"]
        pipe = bundle["pipeline"]
        id2label = bundle["id2label"]
        probs = pipe.predict_proba([norm_text])[0]
        model_used_id = "tfidf_svm"
        model_used_name = "TF-IDF + Calibrated SVM"
    else:
        raise RuntimeError("No trained model is available. Run 'python train_local_model.py' first.")

    pred_id = int(np.argmax(probs))
    pred_label = id2label[pred_id]
    confidence = float(probs[pred_id])
    info = CATEGORY_INFO.get(
        pred_label,
        {
            "title": pred_label.title(),
            "bn_title": pred_label,
            "severity": "Unknown",
            "is_bully": pred_label != "not bully",
            "color": "#64748b",
        },
    )

    prob_items = sorted(
        [
            {
                "label": id2label[i],
                "title": CATEGORY_INFO.get(id2label[i], {}).get("title", id2label[i]),
                "score": round(float(probs[i]) * 100, 2),
                "color": CATEGORY_INFO.get(id2label[i], {}).get("color", "#64748b"),
            }
            for i in range(len(probs))
        ],
        key=lambda x: x["score"],
        reverse=True,
    )

    elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
    return {
        "comment": comment,
        "normalized_text": norm_text,
        "label": pred_label,
        "title": info["title"],
        "bn_title": info["bn_title"],
        "severity": info["severity"],
        "is_bully": info["is_bully"],
        "color": info["color"],
        "confidence": round(confidence * 100, 2),
        "probabilities": prob_items,
        "model_id": model_used_id,
        "model_name": model_used_name,
        "latency_ms": elapsed_ms,
    }


# ==============================================================================
# WEB & API ROUTES
# ==============================================================================
@app.route("/")
def index():
    return render_template("index.html", v=int(time.time()))


@app.route("/api/status")
def api_status():
    models = get_available_models()
    return jsonify({
        "ok": len(models) > 0,
        "default_model": models[0]["id"] if models else None,
        "banglabert_loaded": STATE["bert_model"] is not None,
        "models": models,
        "dataset_rows": int(len(STATE["dataset_df"])) if STATE["dataset_df"] is not None else 0,
    })


@app.route("/api/predict", methods=["POST"])
def api_predict():
    payload = request.get_json(silent=True) or {}
    comment = str(payload.get("comment", "")).strip()
    model_choice = str(payload.get("model", "auto"))

    if not comment:
        return jsonify({"error": "অনুগ্রহ করে একটি বাংলা কমেন্ট লিখুন।"}), 400

    try:
        result = predict_single(comment, model_choice)
        return jsonify(result)
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


@app.route("/api/batch", methods=["POST"])
def api_batch():
    payload = request.get_json(silent=True) or {}
    raw_comments = payload.get("comments", [])
    model_choice = str(payload.get("model", "auto"))

    if isinstance(raw_comments, str):
        comments = [ln.strip() for ln in raw_comments.splitlines() if ln.strip()]
    elif isinstance(raw_comments, list):
        comments = [str(c).strip() for c in raw_comments if str(c).strip()]
    else:
        comments = []

    if not comments:
        return jsonify({"error": "অন্তত একটি বাংলা কমেন্ট দিন।"}), 400

    comments = comments[:500]  # Safety limit for instant UI responsiveness
    t0 = time.perf_counter()
    results = []
    category_counts = {k: 0 for k in CATEGORY_INFO.keys()}
    bully_count = 0

    for c in comments:
        res = predict_single(c, model_choice)
        results.append(res)
        lbl = res["label"]
        category_counts[lbl] = category_counts.get(lbl, 0) + 1
        if res["is_bully"]:
            bully_count += 1

    total_ms = round((time.perf_counter() - t0) * 1000, 2)
    return jsonify({
        "results": results,
        "summary": {
            "total": len(results),
            "safe": len(results) - bully_count,
            "bully": bully_count,
            "bully_rate": round((bully_count / len(results)) * 100, 1),
            "category_counts": category_counts,
            "model_name": results[0]["model_name"],
            "latency_ms": total_ms,
        },
    })


@app.route("/api/dataset")
def api_dataset():
    df = STATE["dataset_df"]
    if df is None:
        return jsonify({"error": "Dataset file not loaded."}), 404

    q = request.args.get("q", "").strip()
    label = request.args.get("label", "all").strip().lower()
    category = request.args.get("category", "all").strip()
    gender = request.args.get("gender", "all").strip()
    page = max(1, int(request.args.get("page", 1)))
    per_page = min(50, max(5, int(request.args.get("per_page", 15))))

    filtered = df
    if label != "all":
        filtered = filtered[filtered["label"] == label]
    if category != "all":
        filtered = filtered[filtered["Category"] == category]
    if gender != "all":
        filtered = filtered[filtered["Gender"] == gender]
    if q:
        filtered = filtered[filtered["comment"].str.contains(q, case=False, regex=False, na=False)]

    total_filtered = int(len(filtered))
    total_pages = max(1, (total_filtered + per_page - 1) // per_page)
    page = min(page, total_pages)
    start = (page - 1) * per_page
    page_df = filtered.iloc[start : start + per_page]

    rows = [
        {
            "row_id": int(idx) + 1,
            "comment": str(r["comment"]),
            "label": str(r["label"]),
            "category": str(r["Category"]),
            "gender": str(r["Gender"]),
            "reacts": int(r["comment react number"]),
        }
        for idx, r in page_df.iterrows()
    ]

    return jsonify({
        "rows": rows,
        "page": page,
        "per_page": per_page,
        "total_filtered": total_filtered,
        "total_dataset": int(len(df)),
        "total_pages": total_pages,
    })


@app.route("/api/analytics")
def api_analytics():
    if STATE["analytics"] is None:
        return jsonify({"error": "Analytics file not found. Run 'python train_local_model.py'."}), 404
    return jsonify({
        **STATE["analytics"],
        "banglabert_loaded": STATE["bert_model"] is not None,
    })


def open_browser_later(url: str):
    time.sleep(1.2)
    webbrowser.open(url)


if __name__ == "__main__":
    default_port = int(os.environ.get("PORT", 5000))
    default_host = "0.0.0.0" if "PORT" in os.environ else "127.0.0.1"
    parser = argparse.ArgumentParser(description="Bangla Cyberbullying Detection Web App")
    parser.add_argument("--host", default=default_host, help="Host interface")
    parser.add_argument("--port", type=int, default=default_port, help="Port number")
    parser.add_argument("--no-browser", action="store_true", help="Do not auto-open browser")
    args = parser.parse_args()

    print("=" * 68)
    print("  Bangla Cyberbullying Detection System — CSE 414 NLP Lab Project")
    print("=" * 68)
    load_resources()

    url = f"http://{args.host}:{args.port}"
    print("-" * 68)
    print(f"  Web Page Ready -> {url}")
    print("  Press CTRL+C in this terminal to stop the server.")
    print("-" * 68)

    if not args.no_browser and "PORT" not in os.environ:
        threading.Thread(target=open_browser_later, args=(url,), daemon=True).start()

    app.run(host=args.host, port=args.port, debug=False, use_reloader=False)
