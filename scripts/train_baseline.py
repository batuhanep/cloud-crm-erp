"""Train and evaluate the lightweight TF-IDF + Logistic Regression CRM baseline.

Uses the real Bitext customer support dataset (26,872 rows) with a stratified
80/20 split performed BEFORE vectorization to prevent data leakage.
Saves:
  - models/baseline_model.joblib
  - reports/baseline_metrics.json
  - reports/baseline_metrics_chart.png (if matplotlib is installed)
"""

from __future__ import annotations

import csv
import json
import time
import urllib.request
from pathlib import Path

import joblib
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
MODELS_DIR = ROOT_DIR / "models"
REPORTS_DIR = ROOT_DIR / "reports"

CSV_URL = (
    "https://huggingface.co/datasets/bitext/"
    "Bitext-customer-support-llm-chatbot-training-dataset/resolve/main/"
    "Bitext_Sample_Customer_Support_Training_Dataset_27K_responses-v11.csv"
)
CSV_PATH = DATA_DIR / "bitext_crm.csv"
MODEL_OUT = MODELS_DIR / "baseline_model.joblib"
METRICS_OUT = REPORTS_DIR / "baseline_metrics.json"
CHART_OUT = REPORTS_DIR / "baseline_metrics_chart.png"
RANDOM_STATE = 42


def load_bitext_rows() -> tuple[list[str], list[str], list[str]]:
    """Download/cache Bitext CSV via stdlib, falling back to Hugging Face datasets."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if not CSV_PATH.exists():
        try:
            print(f"Downloading Bitext CRM dataset to {CSV_PATH} ...")
            urllib.request.urlretrieve(CSV_URL, CSV_PATH)
        except Exception as exc:
            print(f"Direct CSV download failed ({exc}), trying datasets library ...")
            from datasets import load_dataset  # type: ignore

            ds = load_dataset(
                "bitext/Bitext-customer-support-llm-chatbot-training-dataset",
                split="train",
            )
            with CSV_PATH.open("w", newline="", encoding="utf-8") as fh:
                writer = csv.DictWriter(fh, fieldnames=["instruction", "category", "intent"])
                writer.writeheader()
                for row in ds:
                    writer.writerow(
                        {
                            "instruction": row["instruction"],
                            "category": row["category"],
                            "intent": row["intent"],
                        }
                    )

    texts: list[str] = []
    categories: list[str] = []
    intents: list[str] = []
    with CSV_PATH.open("r", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            text = (row.get("instruction") or "").strip()
            cat = (row.get("category") or "").strip()
            intent = (row.get("intent") or "").strip()
            if text and cat and intent:
                texts.append(text)
                categories.append(cat)
                intents.append(intent)
    return texts, categories, intents


def eval_predictions(y_true: list[str], y_pred: list[str]) -> dict[str, float]:
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro")), 4),
        "weighted_f1": round(float(f1_score(y_true, y_pred, average="weighted")), 4),
        "macro_precision": round(
            float(precision_score(y_true, y_pred, average="macro", zero_division=0)), 4
        ),
        "macro_recall": round(
            float(recall_score(y_true, y_pred, average="macro", zero_division=0)), 4
        ),
    }


def save_chart(metrics: dict) -> None:
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed; skipping chart export.")
        return

    labels = ["Category Accuracy", "Category Macro-F1", "Intent Accuracy", "Intent Macro-F1"]
    dummy_vals = [
        metrics["dummy_majority"]["category"]["accuracy"] * 100,
        metrics["dummy_majority"]["category"]["macro_f1"] * 100,
        metrics["dummy_majority"]["intent"]["accuracy"] * 100,
        metrics["dummy_majority"]["intent"]["macro_f1"] * 100,
    ]
    tfidf_vals = [
        metrics["tfidf_logreg"]["category"]["accuracy"] * 100,
        metrics["tfidf_logreg"]["category"]["macro_f1"] * 100,
        metrics["tfidf_logreg"]["intent"]["accuracy"] * 100,
        metrics["tfidf_logreg"]["intent"]["macro_f1"] * 100,
    ]

    x = list(range(len(labels)))
    width = 0.36
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    b1 = ax.bar([i - width / 2 for i in x], dummy_vals, width, label="Dummy (Majority)", color="#94a3b8")
    b2 = ax.bar([i + width / 2 for i in x], tfidf_vals, width, label="TF-IDF + LogReg", color="#0284c7")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 112)
    ax.set_ylabel("Score (%)")
    ax.set_title("Bitext CRM Baseline Comparison (Stratified 20% Test Split)")
    ax.grid(axis="y", alpha=0.25)
    ax.legend()

    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            h + 1.5,
            f"{h:.1f}%",
            ha="center",
            va="bottom",
            fontsize=8.5,
        )

    fig.tight_layout()
    fig.savefig(CHART_OUT, dpi=150)
    plt.close(fig)
    print(f"Saved chart to {CHART_OUT}")


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    texts, categories, intents = load_bitext_rows()
    print(
        f"Loaded {len(texts):,} rows | "
        f"{len(set(categories))} categories | {len(set(intents))} intents"
    )

    # Split strictly before any TF-IDF fitting to eliminate data leakage.
    x_train, x_test, y_cat_train, y_cat_test, y_int_train, y_int_test = train_test_split(
        texts,
        categories,
        intents,
        test_size=0.20,
        stratify=intents,
        random_state=RANDOM_STATE,
    )

    # Trivial majority-class reference baseline.
    dummy_cat = DummyClassifier(strategy="most_frequent").fit(x_train, y_cat_train)
    dummy_int = DummyClassifier(strategy="most_frequent").fit(x_train, y_int_train)
    dummy_cat_metrics = eval_predictions(y_cat_test, list(dummy_cat.predict(x_test)))
    dummy_int_metrics = eval_predictions(y_int_test, list(dummy_int.predict(x_test)))

    # Production lightweight baseline pipelines.
    category_pipeline = Pipeline(
        [
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=15000, sublinear_tf=True)),
            ("clf", LogisticRegression(max_iter=1000, C=4.0, random_state=RANDOM_STATE)),
        ]
    )
    intent_pipeline = Pipeline(
        [
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=20000, sublinear_tf=True)),
            ("clf", LogisticRegression(max_iter=1000, C=4.0, random_state=RANDOM_STATE)),
        ]
    )

    t0 = time.perf_counter()
    category_pipeline.fit(x_train, y_cat_train)
    intent_pipeline.fit(x_train, y_int_train)
    train_seconds = round(time.perf_counter() - t0, 2)

    cat_preds = list(category_pipeline.predict(x_test))
    int_preds = list(intent_pipeline.predict(x_test))
    cat_metrics = eval_predictions(y_cat_test, cat_preds)
    int_metrics = eval_predictions(y_int_test, int_preds)

    # Measure average single-ticket inference latency across 200 test samples.
    sample_msgs = x_test[: min(200, len(x_test))]
    t1 = time.perf_counter()
    for msg in sample_msgs:
        category_pipeline.predict([msg])
        intent_pipeline.predict([msg])
    avg_latency_ms = round(((time.perf_counter() - t1) * 1000.0) / len(sample_msgs), 3)

    artifact = {
        "category_pipeline": category_pipeline,
        "intent_pipeline": intent_pipeline,
        "metadata": {
            "dataset": "bitext/Bitext-customer-support-llm-chatbot-training-dataset",
            "total_rows": len(texts),
            "train_rows": len(x_train),
            "test_rows": len(x_test),
            "n_categories": len(set(categories)),
            "n_intents": len(set(intents)),
            "random_state": RANDOM_STATE,
            "train_seconds": train_seconds,
            "avg_single_latency_ms": avg_latency_ms,
        },
    }
    joblib.dump(artifact, MODEL_OUT, compress=3)
    model_size_mb = round(MODEL_OUT.stat().st_size / (1024 * 1024), 2)

    metrics_payload = {
        "metadata": {**artifact["metadata"], "model_size_mb": model_size_mb},
        "dummy_majority": {
            "category": dummy_cat_metrics,
            "intent": dummy_int_metrics,
        },
        "tfidf_logreg": {
            "category": cat_metrics,
            "intent": int_metrics,
        },
    }
    METRICS_OUT.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")

    save_chart(metrics_payload)

    print("\n=== Baseline Training Complete ===")
    print(f"Train time     : {train_seconds:.2f} s | Artifact: {MODEL_OUT} ({model_size_mb:.2f} MB)")
    print(f"Avg latency    : {avg_latency_ms:.3f} ms / ticket")
    print(f"Category Acc   : {cat_metrics['accuracy']*100:.2f}% | Macro-F1: {cat_metrics['macro_f1']*100:.2f}%")
    print(f"Intent Acc     : {int_metrics['accuracy']*100:.2f}% | Macro-F1: {int_metrics['macro_f1']*100:.2f}%")
    print(f"Dummy Cat Acc  : {dummy_cat_metrics['accuracy']*100:.2f}% | Dummy Int Acc: {dummy_int_metrics['accuracy']*100:.2f}%")


if __name__ == "__main__":
    main()
