"""FastAPI entrypoint for the CloudCRM-ERP application."""

from __future__ import annotations

import time
from contextlib import asynccontextmanager
from typing import Any

from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from sqlalchemy import desc, func, select
from sqlalchemy.orm import Session, joinedload

from app.config import (
    HF_GGUF_FILENAME,
    HF_GGUF_REPO_ID,
    TEMPLATES_DIR,
    UPLOADS_DIR,
)
from app.database import Customer, Order, Ticket, check_db_health, get_db, init_db
from app.llm_qwen import qwen_service
from app.ml_baseline import baseline_service
from app.storage import get_storage_backend_name, upload_attachment

START_TIME = time.time()


@asynccontextmanager
async def lifespan(_: FastAPI):
    UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    init_db()
    baseline_service.load()
    yield


app = FastAPI(
    title="CloudCRM-ERP",
    description="Multi-cloud CRM Support and ERP Order Management Platform with Hybrid AI",
    version="1.0.0",
    lifespan=lifespan,
)

UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/uploads", StaticFiles(directory=str(UPLOADS_DIR)), name="uploads")
templates = Jinja2Templates(directory=str(TEMPLATES_DIR))


def _serialize_order(order: Order) -> dict[str, Any]:
    return {
        "id": order.id,
        "order_code": order.order_code,
        "customer_id": order.customer_id,
        "customer_name": order.customer.full_name if order.customer else None,
        "product_name": order.product_name,
        "quantity": order.quantity,
        "total_amount": float(order.total_amount),
        "status": order.status,
        "stock_remaining": order.stock_remaining,
        "low_stock": order.stock_remaining <= 5,
        "created_at": order.created_at.isoformat() if order.created_at else None,
    }


def _serialize_ticket(ticket: Ticket) -> dict[str, Any]:
    return {
        "id": ticket.id,
        "customer_id": ticket.customer_id,
        "customer_name": ticket.customer.full_name if ticket.customer else "Guest",
        "order_id": ticket.order_id,
        "order_code": ticket.order.order_code if ticket.order else None,
        "order_status": ticket.order.status if ticket.order else None,
        "stock_remaining": ticket.order.stock_remaining if ticket.order else None,
        "message": ticket.message,
        "model_used": ticket.model_used,
        "predicted_category": ticket.predicted_category,
        "predicted_intent": ticket.predicted_intent,
        "priority": ticket.priority,
        "confidence": ticket.confidence,
        "latency_ms": round(float(ticket.latency_ms), 2),
        "ai_reply": ticket.ai_reply,
        "top_keywords": [k.strip() for k in (ticket.top_keywords or "").split(",") if k.strip()],
        "attachment_name": ticket.attachment_name,
        "attachment_url": ticket.attachment_url,
        "storage_backend": ticket.storage_backend,
        "status": ticket.status,
        "created_at": ticket.created_at.isoformat() if ticket.created_at else None,
    }


@app.get("/", response_class=HTMLResponse)
def read_index(request: Request, db: Session = Depends(get_db)):
    customers = db.execute(select(Customer).order_by(Customer.full_name)).scalars().all()
    orders = (
        db.execute(
            select(Order).options(joinedload(Order.customer)).order_by(Order.order_code)
        )
        .scalars()
        .all()
    )
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={
            "customers": customers,
            "orders": orders,
            "hf_repo_id": HF_GGUF_REPO_ID,
            "hf_filename": HF_GGUF_FILENAME,
        },
    )


@app.get("/health")
def health_check():
    db_ok, db_backend = check_db_health()
    return {
        "status": "ok" if db_ok else "degraded",
        "database": {"connected": db_ok, "backend": db_backend},
        "storage_backend": get_storage_backend_name(),
        "baseline_loaded": baseline_service.is_trained,
        "llm_configured": qwen_service.is_configured,
        "llm_loaded": qwen_service.is_loaded,
        "llm_repo": f"{HF_GGUF_REPO_ID}/{HF_GGUF_FILENAME}",
        "uptime_seconds": round(time.time() - START_TIME, 1),
    }


@app.get("/api/customers")
def list_customers(db: Session = Depends(get_db)):
    rows = db.execute(select(Customer).order_by(Customer.full_name)).scalars().all()
    return [
        {"id": c.id, "full_name": c.full_name, "email": c.email, "segment": c.segment}
        for c in rows
    ]


@app.get("/api/orders")
def list_orders(db: Session = Depends(get_db)):
    rows = (
        db.execute(
            select(Order).options(joinedload(Order.customer)).order_by(Order.order_code)
        )
        .scalars()
        .all()
    )
    return [_serialize_order(o) for o in rows]


@app.get("/api/tickets")
def list_tickets(limit: int = 25, db: Session = Depends(get_db)):
    capped = max(1, min(limit, 100))
    rows = (
        db.execute(
            select(Ticket)
            .options(joinedload(Ticket.customer), joinedload(Ticket.order))
            .order_by(desc(Ticket.created_at), desc(Ticket.id))
            .limit(capped)
        )
        .scalars()
        .all()
    )
    return [_serialize_ticket(t) for t in rows]


@app.get("/api/kpis")
def get_kpis(db: Session = Depends(get_db)):
    total_tickets = db.execute(select(func.count(Ticket.id))).scalar() or 0
    open_tickets = (
        db.execute(select(func.count(Ticket.id)).where(Ticket.status == "Open")).scalar() or 0
    )
    high_priority = (
        db.execute(select(func.count(Ticket.id)).where(Ticket.priority == "High")).scalar() or 0
    )
    low_stock_count = (
        db.execute(select(func.count(Order.id)).where(Order.stock_remaining <= 5)).scalar() or 0
    )

    cat_rows = db.execute(
        select(Ticket.predicted_category, func.count(Ticket.id))
        .group_by(Ticket.predicted_category)
        .order_by(desc(func.count(Ticket.id)))
    ).all()

    order_rows = db.execute(
        select(Order.status, func.count(Order.id))
        .group_by(Order.status)
        .order_by(desc(func.count(Order.id)))
    ).all()

    latency_rows = db.execute(
        select(Ticket.model_used, func.avg(Ticket.latency_ms)).group_by(Ticket.model_used)
    ).all()

    return {
        "total_tickets": total_tickets,
        "open_tickets": open_tickets,
        "high_priority_tickets": high_priority,
        "low_stock_alerts": low_stock_count,
        "avg_latency_by_model": {
            model: round(float(avg_ms), 2) for model, avg_ms in latency_rows
        },
        "category_distribution": [
            {"label": cat, "count": count} for cat, count in cat_rows
        ],
        "order_status_distribution": [
            {"label": status, "count": count} for status, count in order_rows
        ],
    }


@app.post("/api/tickets")
async def create_ticket(
    customer_id: int = Form(...),
    message: str = Form(...),
    engine: str = Form("baseline"),
    order_id: int | None = Form(None),
    attachment: UploadFile | None = File(None),
    db: Session = Depends(get_db),
):
    clean_message = message.strip()
    if not clean_message:
        raise HTTPException(status_code=400, detail="Support message cannot be empty.")

    selected_engine = engine.strip().lower()
    if selected_engine not in {"baseline", "qwen", "compare"}:
        raise HTTPException(status_code=400, detail="Invalid engine. Use baseline, qwen, or compare.")

    customer = db.get(Customer, customer_id)
    if customer is None:
        raise HTTPException(status_code=404, detail="Customer not found.")

    order = db.get(Order, order_id) if order_id else None
    if order_id and order is None:
        raise HTTPException(status_code=404, detail="Selected ERP order not found.")

    attachment_name: str | None = None
    attachment_url: str | None = None
    storage_backend = "none"

    if attachment and attachment.filename:
        data = await attachment.read()
        if data:
            try:
                attachment_name, attachment_url, storage_backend = upload_attachment(
                    filename=attachment.filename,
                    content=data,
                    content_type=attachment.content_type,
                )
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc

    baseline_result: dict[str, Any] | None = None
    qwen_result: dict[str, Any] | None = None
    qwen_error: str | None = None

    if selected_engine in {"baseline", "compare"}:
        baseline_result = baseline_service.predict(clean_message)

    if selected_engine in {"qwen", "compare"}:
        try:
            qwen_result = qwen_service.predict(clean_message)
        except RuntimeError as exc:
            qwen_error = str(exc)
            if selected_engine == "qwen":
                raise HTTPException(status_code=503, detail=qwen_error) from exc

    primary = qwen_result if qwen_result is not None else baseline_result
    assert primary is not None

    ticket = Ticket(
        customer_id=customer.id,
        order_id=order.id if order else None,
        message=clean_message,
        model_used=primary["model_used"],
        predicted_category=primary["category"],
        predicted_intent=primary["intent"],
        priority=primary["priority"],
        confidence=primary.get("confidence"),
        latency_ms=primary["latency_ms"],
        ai_reply=primary.get("reply"),
        top_keywords=", ".join(primary.get("top_keywords", [])),
        attachment_name=attachment_name,
        attachment_url=attachment_url,
        storage_backend=storage_backend,
        status="Open",
    )
    db.add(ticket)
    db.commit()
    db.refresh(ticket)

    return {
        "ticket": _serialize_ticket(ticket),
        "order": _serialize_order(order) if order else None,
        "engine_requested": selected_engine,
        "baseline_result": baseline_result,
        "qwen_result": qwen_result,
        "qwen_error": qwen_error,
    }


@app.post("/api/llm/warmup")
def warmup_llm():
    try:
        qwen_service.ensure_loaded()
        return {"status": "loaded", "model_path": qwen_service.model_path}
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
