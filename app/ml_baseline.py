"""Lightweight TF-IDF + Logistic Regression CRM classifier with explainability."""

from __future__ import annotations

import time
from typing import Any

import joblib
import numpy as np

from app.config import BASELINE_MODEL_PATH

HIGH_PRIORITY_CATEGORIES = {"CANCEL", "REFUND", "PAYMENT"}
MEDIUM_PRIORITY_CATEGORIES = {"DELIVERY", "ORDER", "SHIPPING", "INVOICE"}

_KEYWORD_RULES: list[tuple[tuple[str, ...], str, str]] = [
    (("refund", "money back", "reimburse"), "REFUND", "get_refund"),
    (("cancel", "terminate"), "CANCEL", "cancel_order"),
    (("payment", "card", "charge", "pay"), "PAYMENT", "payment_issue"),
    (("invoice", "receipt", "bill"), "INVOICE", "get_invoice"),
    (("delivery", "arrive", "late"), "DELIVERY", "delivery_period"),
    (("shipping", "address", "ship"), "SHIPPING", "change_shipping_address"),
    (("order", "track", "status"), "ORDER", "track_order"),
    (("account", "password", "login"), "ACCOUNT", "edit_account"),
]


def derive_priority(category: str | None) -> str:
    cat = (category or "").upper()
    if cat in HIGH_PRIORITY_CATEGORIES:
        return "High"
    if cat in MEDIUM_PRIORITY_CATEGORIES:
        return "Medium"
    return "Low"


class BaselineClassifierService:
    """Loads models/baseline_model.joblib and extracts top contributing keywords."""

    def __init__(self) -> None:
        self.category_pipeline: Any = None
        self.intent_pipeline: Any = None
        self.metadata: dict[str, Any] = {}
        self.is_trained: bool = False

    def load(self) -> None:
        if not BASELINE_MODEL_PATH.exists():
            self.is_trained = False
            return
        artifact = joblib.load(BASELINE_MODEL_PATH)
        self.category_pipeline = artifact["category_pipeline"]
        self.intent_pipeline = artifact["intent_pipeline"]
        self.metadata = artifact.get("metadata", {})
        self.is_trained = True

    def _top_contributing_keywords(
        self, text: str, predicted_label: str, top_k: int = 5
    ) -> list[str]:
        """Compute token contributions via tfidf_weight * class_coefficient."""
        if not self.is_trained:
            return []
        vec = self.category_pipeline.named_steps["tfidf"]
        clf = self.category_pipeline.named_steps["clf"]
        features = vec.get_feature_names_out()
        row = vec.transform([text])  # shape: (1, n_features)
        if row.nnz == 0:
            return []

        class_idx = int(np.where(clf.classes_ == predicted_label)[0][0])
        coefs = clf.coef_[class_idx]
        scores = []
        for idx, val in zip(row.indices, row.data):
            contrib = float(val * coefs[idx])
            if contrib > 0:
                scores.append((contrib, str(features[idx])))
        scores.sort(key=lambda item: item[0], reverse=True)
        return [tok for _, tok in scores[:top_k]]

    def predict(self, message: str) -> dict[str, Any]:
        t0 = time.perf_counter()
        text = message.strip()

        if self.is_trained:
            cat_pred = str(self.category_pipeline.predict([text])[0])
            int_pred = str(self.intent_pipeline.predict([text])[0])
            cat_proba = self.category_pipeline.predict_proba([text])[0]
            confidence = round(float(np.max(cat_proba)), 4)
            keywords = self._top_contributing_keywords(text, cat_pred, top_k=5)
            model_used = "baseline-tfidf-logreg"
        else:
            lower = text.lower()
            cat_pred, int_pred = "CONTACT", "contact_customer_service"
            keywords = []
            for words, cat, intent in _KEYWORD_RULES:
                matched = [w for w in words if w in lower]
                if matched:
                    cat_pred, int_pred = cat, intent
                    keywords = matched
                    break
            confidence = 0.50
            model_used = "baseline-rule-fallback"

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "model_used": model_used,
            "category": cat_pred,
            "intent": int_pred,
            "priority": derive_priority(cat_pred),
            "confidence": confidence,
            "latency_ms": latency_ms,
            "top_keywords": keywords,
            "reply": (
                "Baseline model classifies and routes tickets quickly on CPU. "
                "Select Qwen2.5-3B to generate a tailored customer reply draft."
            ),
        }


baseline_service = BaselineClassifierService()
