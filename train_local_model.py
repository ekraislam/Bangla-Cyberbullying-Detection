"""
CSE 414 NLP Lab Project — Local Model Trainer & Analytics Generator
Trains high-accuracy Bangla Cyberbullying Detection models on the verified
44,001-comment dataset and saves artifacts into ./saved_models/ for the Web App.
"""

import json
import re
import unicodedata
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

SEED = 42
BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR / "bangla_online_comments_dataset.xlsx"
SAVE_DIR = BASE_DIR / "saved_models"
SAVE_DIR.mkdir(exist_ok=True)

BANGLA_STOPWORDS = {
    "অতএব", "অথচ", "অথবা", "অনুযায়ী", "অনেক", "অনেকে", "অনেকেই", "অন্তত", "অন্য", "অবধি",
    "অবশ্য", "অর্থাৎ", "আগে", "আছে", "আজ", "আপনার", "আপনি", "আবার", "আমরা", "আমাকে",
    "আমাদের", "আমার", "আমি", "আর", "আরও", "ইত্যাদি", "উচিত", "উপর", "উপরে", "এ",
    "এই", "একই", "একটি", "একবার", "একে", "এক", "একটা", "এখন", "এখনও", "এখানে",
    "এটা", "এটাই", "এটি", "এত", "এতে", "এদের", "এবং", "এবার", "এমন", "এর",
    "এরা", "এসে", "ও", "ওই", "ওকে", "ওখানে", "ওদের", "ওর", "ওরা", "কখনও",
    "কত", "কবে", "কয়েক", "করছে", "করছেন", "করতে", "করবে", "করবেন", "করলে", "করা",
    "করার", "করি", "করে", "করেছে", "করেছেন", "করেন", "কাছে", "কারণ", "কি", "কিংবা",
    "কিছু", "কিন্তু", "কী", "কে", "কেউ", "কেন", "কোন", "কোনও", "কোনো", "খুব",
    "গিয়ে", "গিয়েছে", "গেছে", "গেল", "চলে", "ছাড়া", "ছিল", "ছিলেন", "জন্য", "জানা",
    "টি", "ঠিক", "তখন", "তবু", "তবে", "তা", "তাকে", "তাতে", "তাদের", "তার",
    "তারপর", "তারা", "তাহলে", "তিনি", "তুমি", "তো", "তোমার", "থাকবে", "থাকা", "থাকে",
    "থেকে", "দিকে", "দিতে", "দিন", "দিয়ে", "দিয়েছে", "দুই", "দেওয়া", "দেওয়া", "দেখা",
    "দেখে", "দ্বারা", "নতুন", "নিজে", "নিজের", "নিয়ে", "নেওয়া", "নেওয়া", "পর", "পরে",
    "পর্যন্ত", "পাওয়া", "পারে", "পেয়ে", "প্রতি", "প্রথম", "প্রায়", "প্রায়", "ফলে", "বরং",
    "বলতে", "বলল", "বলা", "বলে", "বলেন", "বা", "বাদে", "বার", "বিভিন্ন", "বিশেষ",
    "বেশ", "বেশি", "ভাবে", "মতো", "মধ্যে", "মনে", "মাত্র", "যখন", "যত", "যদি",
    "যদিও", "যা", "যাওয়া", "যাকে", "যাচ্ছে", "যাতে", "যাবে", "যায়", "যার", "যারা",
    "যে", "যেখানে", "যেতে", "যেন", "যেমন", "রয়েছে", "রাখা", "রেখে", "শুধু", "শুরু",
    "সঙ্গে", "সব", "সবার", "সমস্ত", "সহ", "সুতরাং", "সে", "সেই", "সেখানে", "সেটা",
    "সেটি", "হওয়া", "হচ্ছে", "হতে", "হবে", "হয়", "হয়তো", "হয়ে", "হয়েছে", "হল",
    "হলে", "হলো", "হয়",
}


def clean_bangla_classical(text: str) -> str:
    """Bangla-safe preprocessing preserving Bangla Unicode & English/Banglish tokens."""
    text = unicodedata.normalize("NFKC", str(text))
    text = re.sub(r"[\u200B-\u200D\uFEFF]", "", text)
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = re.sub(r"\S+@\S+", " ", text)
    text = re.sub(r"<.*?>", " ", text)
    text = re.sub(r"@\w+", " ", text)
    text = re.sub(r"[\u09E6-\u09EF0-9]+", " ", text)
    text = re.sub(r"[^\u0980-\u09FFa-zA-Z\s]", " ", text)
    text = text.lower()
    tokens = [w for w in text.split() if len(w) > 1 and w not in BANGLA_STOPWORDS]
    cleaned = " ".join(tokens)
    return cleaned if cleaned else "খালি"


def clean_bangla_light(text: str) -> str:
    """Light normalization for character n-grams and Transformer models."""
    text = unicodedata.normalize("NFKC", str(text))
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = re.sub(r"<.*?>", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text if text else "খালি"


def evaluate_preds(model_name: str, family: str, y_true, y_pred):
    acc = float(accuracy_score(y_true, y_pred))
    p_mac, r_mac, f1_mac, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    _, _, f1_w, _ = precision_recall_fscore_support(
        y_true, y_pred, average="weighted", zero_division=0
    )
    return {
        "model": model_name,
        "family": family,
        "accuracy": round(acc, 4),
        "macro_precision": round(float(p_mac), 4),
        "macro_recall": round(float(r_mac), 4),
        "macro_f1": round(float(f1_mac), 4),
        "weighted_f1": round(float(f1_w), 4),
    }


def main():
    if not DATASET_PATH.exists():
        raise FileNotFoundError(f"Dataset not found at {DATASET_PATH}")

    print(f"Loading dataset: {DATASET_PATH.name} ...")
    raw_df = pd.read_excel(DATASET_PATH)

    # Dataset statistics (raw)
    total_raw = int(len(raw_df))
    raw_label_counts = {str(k).lower(): int(v) for k, v in raw_df["label"].value_counts().items()}
    domain_counts = {str(k): int(v) for k, v in raw_df["Category"].value_counts().items()}
    gender_counts = {str(k): int(v) for k, v in raw_df["Gender"].value_counts().items()}

    # Cross-tab of label by gender
    gender_label_ct = pd.crosstab(raw_df["label"].str.lower(), raw_df["Gender"])
    gender_by_label = {
        lbl: {g: int(gender_label_ct.loc[lbl, g]) for g in gender_label_ct.columns}
        for lbl in gender_label_ct.index
    }

    # Deduplicate comments to prevent train/test leakage
    df = raw_df.dropna(subset=["comment", "label"]).copy()
    df["comment"] = df["comment"].astype(str).str.strip()
    df["label"] = df["label"].astype(str).str.strip().str.lower()
    df = df.drop_duplicates(subset=["comment"]).reset_index(drop=True)
    total_unique = int(len(df))

    label_names = sorted(df["label"].unique())
    label2id = {lbl: idx for idx, lbl in enumerate(label_names)}
    id2label = {idx: lbl for lbl, idx in label2id.items()}
    df["label_id"] = df["label"].map(label2id)

    print("Preprocessing 43,406 unique Bangla comments...")
    df["clean_text"] = df["comment"].apply(clean_bangla_classical)
    df["light_text"] = df["comment"].apply(clean_bangla_light)

    train_df, temp_df = train_test_split(
        df, test_size=0.20, stratify=df["label_id"], random_state=SEED
    )
    val_df, test_df = train_test_split(
        temp_df, test_size=0.50, stratify=temp_df["label_id"], random_state=SEED
    )

    y_train = train_df["label_id"].values
    y_test = test_df["label_id"].values

    token_pat = r"[\u0980-\u09FFa-zA-Z]{2,}"
    benchmarks = []

    # 1. Word TF-IDF Baselines (matching Colab Section 4)
    print("Training Classical Word TF-IDF Baselines (NB, LogisticRegression, LinearSVC)...")
    word_vec = TfidfVectorizer(
        max_features=25000, ngram_range=(1, 2), min_df=2, sublinear_tf=True, token_pattern=token_pat
    )
    X_tr_w = word_vec.fit_transform(train_df["clean_text"])
    X_te_w = word_vec.transform(test_df["clean_text"])

    for name, clf in [
        ("TF-IDF + MultinomialNB", MultinomialNB(alpha=0.5)),
        ("TF-IDF + LogisticRegression", LogisticRegression(max_iter=1000, C=2.0, class_weight="balanced", random_state=SEED)),
        ("TF-IDF + LinearSVC", LinearSVC(C=0.8, class_weight="balanced", random_state=SEED)),
    ]:
        clf.fit(X_tr_w, y_train)
        preds = clf.predict(X_te_w)
        row = evaluate_preds(name, "Classical ML", y_test, preds)
        benchmarks.append(row)
        print(f"  {name:34s} | Acc: {row['accuracy']:.4f} | Macro F1: {row['macro_f1']:.4f}")

    # 2. Production Local Model: Word + Char_WB TF-IDF Union + Calibrated LinearSVC
    # Character n-grams (3-5) capture rich Bangla suffixes/inflections & Banglish spellings!
    print("Training Production Local Model (Word + Char N-gram TF-IDF + Calibrated LinearSVC)...")
    features = FeatureUnion([
        (
            "word_tfidf",
            TfidfVectorizer(
                ngram_range=(1, 2),
                max_features=40000,
                min_df=2,
                sublinear_tf=True,
                token_pattern=token_pat,
            ),
        ),
        (
            "char_tfidf",
            TfidfVectorizer(
                analyzer="char_wb",
                ngram_range=(3, 5),
                max_features=55000,
                min_df=3,
                sublinear_tf=True,
            ),
        ),
    ])

    calibrated_svm = CalibratedClassifierCV(
        estimator=LinearSVC(C=0.75, class_weight="balanced", random_state=SEED),
        cv=3,
        method="sigmoid",
    )

    prod_pipeline = Pipeline([
        ("features", features),
        ("clf", calibrated_svm),
    ])

    # Fit on light_text (preserves full Bangla morphology for char n-grams + word n-grams)
    prod_pipeline.fit(train_df["light_text"], y_train)
    prod_preds = prod_pipeline.predict(test_df["light_text"])
    prod_row = evaluate_preds(
        "Word+Char TF-IDF + Calibrated SVM (Local Engine)", "Hybrid Classical NLP", y_test, prod_preds
    )
    benchmarks.append(prod_row)
    print(f"  {prod_row['model']} | Acc: {prod_row['accuracy']:.4f} | Macro F1: {prod_row['macro_f1']:.4f}")

    # Detailed per-class report & confusion matrix
    report_dict = classification_report(
        y_test, prod_preds, target_names=label_names, output_dict=True, zero_division=0
    )
    per_class_metrics = [
        {
            "label": lbl,
            "precision": round(float(report_dict[lbl]["precision"]), 4),
            "recall": round(float(report_dict[lbl]["recall"]), 4),
            "f1": round(float(report_dict[lbl]["f1-score"]), 4),
            "support": int(report_dict[lbl]["support"]),
        }
        for lbl in label_names
    ]

    cm_raw = confusion_matrix(y_test, prod_preds).tolist()

    # Save trained pipeline bundle
    model_artifact = {
        "pipeline": prod_pipeline,
        "label_names": label_names,
        "label2id": label2id,
        "id2label": id2label,
        "metrics": prod_row,
    }
    model_file = SAVE_DIR / "bangla_tfidf_svm_model.joblib"
    joblib.dump(model_artifact, model_file, compress=3)
    print(f"\nSaved local model -> {model_file} ({model_file.stat().st_size / (1024*1024):.2f} MB)")

    # Save real analytics JSON for the Web App Dashboard
    analytics = {
        "dataset": {
            "name": "Bengali Cyberbullying Detection Comments Dataset",
            "paper": "Ahmed et al., arXiv:2106.04506 (CC-BY-4.0)",
            "total_raw": total_raw,
            "total_unique": total_unique,
            "duplicates_removed": total_raw - total_unique,
            "train_size": int(len(train_df)),
            "val_size": int(len(val_df)),
            "test_size": int(len(test_df)),
            "label_names": label_names,
            "raw_label_counts": raw_label_counts,
            "domain_counts": domain_counts,
            "gender_counts": gender_counts,
            "gender_by_label": gender_by_label,
        },
        "benchmarks": sorted(benchmarks, key=lambda x: x["macro_f1"], reverse=True),
        "per_class_metrics": per_class_metrics,
        "confusion_matrix": cm_raw,
    }
    analytics_file = SAVE_DIR / "analytics_summary.json"
    analytics_file.write_text(json.dumps(analytics, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved analytics JSON -> {analytics_file}")
    print("\nLocal training completed successfully!")


if __name__ == "__main__":
    main()
