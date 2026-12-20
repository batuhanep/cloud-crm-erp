"""Automated verification tests for CloudCRM-ERP."""

from __future__ import annotations

import importlib
import os
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.llm_qwen import parse_crm_tag


@pytest.fixture()
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    db_file = tmp_path / "test_cloudcrm.db"
    uploads_dir = tmp_path / "uploads"
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{db_file}")
    monkeypatch.setenv("AZURE_STORAGE_CONNECTION_STRING", "")

    import app.config as config_mod
    import app.database as db_mod
    import app.storage as storage_mod
    import app.main as main_mod

    importlib.reload(config_mod)
    importlib.reload(db_mod)
    importlib.reload(storage_mod)
    monkeypatch.setattr(storage_mod, "UPLOADS_DIR", uploads_dir)
    importlib.reload(main_mod)

    with TestClient(main_mod.app) as test_client:
        yield test_client


def test_index_renders_html(client: TestClient):
    response = client.get("/")
    assert response.status_code == 200
    assert "CloudCRM-ERP Platform" in response.text


def test_health_endpoint(client: TestClient):
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert data["database"]["connected"] is True
    assert data["database"]["backend"] == "sqlite"


def test_orders_seeded(client: TestClient):
    response = client.get("/api/orders")
    assert response.status_code == 200
    orders = response.json()
    assert len(orders) == 12
    assert orders[0]["order_code"] == "ORD-1001"


def test_create_ticket_with_baseline_and_attachment(client: TestClient):
    customers = client.get("/api/customers").json()
    orders = client.get("/api/orders").json()

    payload = {
        "customer_id": str(customers[0]["id"]),
        "order_id": str(orders[0]["id"]),
        "message": "how do i inform of troubles with online payment",
        "engine": "baseline",
    }
    files = {"attachment": ("receipt.txt", b"Sample invoice content", "text/plain")}
    response = client.post("/api/tickets", data=payload, files=files)
    assert response.status_code == 200

    body = response.json()
    ticket = body["ticket"]
    assert ticket["predicted_category"] == "PAYMENT"
    assert ticket["priority"] == "High"
    assert ticket["latency_ms"] >= 0
    assert ticket["storage_backend"] == "local_disk"
    assert ticket["attachment_url"].startswith("/uploads/")
    assert body["order"]["order_code"] == orders[0]["order_code"]
    assert len(body["baseline_result"]["top_keywords"]) >= 1

    kpis = client.get("/api/kpis").json()
    assert kpis["total_tickets"] == 5


def test_parse_crm_tag():
    valid = "[CATEGORY: PAYMENT | INTENT: payment_issue]\nWe apologize for the trouble."
    assert parse_crm_tag(valid) == ("PAYMENT", "payment_issue")
    assert parse_crm_tag("No structured header here.") == (None, None)
