"""SQLAlchemy ORM models, engine setup, seeding, and health check."""

from __future__ import annotations

from datetime import datetime, timezone
from decimal import Decimal
from typing import Generator

from sqlalchemy import (
    DateTime,
    Float,
    ForeignKey,
    Integer,
    Numeric,
    String,
    Text,
    create_engine,
    select,
    text,
)
from sqlalchemy.orm import (
    DeclarativeBase,
    Mapped,
    Session,
    mapped_column,
    relationship,
    sessionmaker,
)

from app.config import DATABASE_URL


class Base(DeclarativeBase):
    pass


class Customer(Base):
    __tablename__ = "customers"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    full_name: Mapped[str] = mapped_column(String(120), nullable=False)
    email: Mapped[str] = mapped_column(String(150), unique=True, nullable=False)
    segment: Mapped[str] = mapped_column(String(40), nullable=False, default="Standard")
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(timezone.utc)
    )

    orders: Mapped[list["Order"]] = relationship(back_populates="customer")
    tickets: Mapped[list["Ticket"]] = relationship(back_populates="customer")


class Order(Base):
    __tablename__ = "orders"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    order_code: Mapped[str] = mapped_column(String(32), unique=True, nullable=False)
    customer_id: Mapped[int] = mapped_column(
        ForeignKey("customers.id", ondelete="CASCADE"), nullable=False
    )
    product_name: Mapped[str] = mapped_column(String(160), nullable=False)
    quantity: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    total_amount: Mapped[Decimal] = mapped_column(Numeric(10, 2), nullable=False)
    status: Mapped[str] = mapped_column(String(40), nullable=False)
    stock_remaining: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(timezone.utc)
    )

    customer: Mapped["Customer"] = relationship(back_populates="orders")
    tickets: Mapped[list["Ticket"]] = relationship(back_populates="order")


class Ticket(Base):
    __tablename__ = "tickets"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    customer_id: Mapped[int | None] = mapped_column(
        ForeignKey("customers.id", ondelete="SET NULL"), nullable=True
    )
    order_id: Mapped[int | None] = mapped_column(
        ForeignKey("orders.id", ondelete="SET NULL"), nullable=True
    )
    message: Mapped[str] = mapped_column(Text, nullable=False)
    model_used: Mapped[str] = mapped_column(String(40), nullable=False)
    predicted_category: Mapped[str] = mapped_column(String(60), nullable=False)
    predicted_intent: Mapped[str] = mapped_column(String(80), nullable=False)
    priority: Mapped[str] = mapped_column(String(20), nullable=False)
    confidence: Mapped[float | None] = mapped_column(Float, nullable=True)
    latency_ms: Mapped[float] = mapped_column(Float, nullable=False)
    ai_reply: Mapped[str | None] = mapped_column(Text, nullable=True)
    top_keywords: Mapped[str | None] = mapped_column(Text, nullable=True)
    attachment_name: Mapped[str | None] = mapped_column(String(255), nullable=True)
    attachment_url: Mapped[str | None] = mapped_column(Text, nullable=True)
    storage_backend: Mapped[str] = mapped_column(
        String(40), nullable=False, default="none"
    )
    status: Mapped[str] = mapped_column(String(30), nullable=False, default="Open")
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(timezone.utc)
    )

    customer: Mapped["Customer | None"] = relationship(back_populates="tickets")
    order: Mapped["Order | None"] = relationship(back_populates="tickets")


def _build_engine(db_url: str):
    if db_url.startswith("sqlite"):
        return create_engine(
            db_url, connect_args={"check_same_thread": False}, pool_pre_ping=True
        )
    return create_engine(db_url, pool_pre_ping=True)


engine = _build_engine(DATABASE_URL)
SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False)


def get_db() -> Generator[Session, None, None]:
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def get_db_backend() -> str:
    return "sqlite" if DATABASE_URL.startswith("sqlite") else "postgresql"


def check_db_health() -> tuple[bool, str]:
    backend = get_db_backend()
    try:
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        return True, backend
    except Exception:
        return False, backend


def init_db() -> None:
    """Create tables if absent and insert synthetic seed records (no PII) once."""
    Base.metadata.create_all(bind=engine)
    with SessionLocal() as db:
        has_customers = db.execute(select(Customer.id).limit(1)).first()
        if has_customers is not None:
            return

        customers = [
            Customer(full_name="Deniz Aydin", email="deniz.aydin@example.com", segment="Enterprise"),
            Customer(full_name="Mert Kaya", email="mert.kaya@example.com", segment="SMB"),
            Customer(full_name="Selin Demir", email="selin.demir@example.com", segment="Enterprise"),
            Customer(full_name="Emre Yilmaz", email="emre.yilmaz@example.com", segment="Standard"),
            Customer(full_name="Zeynep Sahin", email="zeynep.sahin@example.com", segment="SMB"),
            Customer(full_name="Can Arslan", email="can.arslan@example.com", segment="Standard"),
        ]
        db.add_all(customers)
        db.flush()
        cmap = {c.email: c.id for c in customers}

        orders = [
            Order(order_code="ORD-1001", customer_id=cmap["deniz.aydin@example.com"], product_name="Cloud Server License (Annual)", quantity=2, total_amount=Decimal("2400.00"), status="Delivered", stock_remaining=18),
            Order(order_code="ORD-1002", customer_id=cmap["deniz.aydin@example.com"], product_name="Managed Backup Add-on 1TB", quantity=1, total_amount=Decimal("350.00"), status="Shipped", stock_remaining=4),
            Order(order_code="ORD-1003", customer_id=cmap["mert.kaya@example.com"], product_name="ERP Inventory Module", quantity=1, total_amount=Decimal("1200.00"), status="Processing", stock_remaining=9),
            Order(order_code="ORD-1004", customer_id=cmap["mert.kaya@example.com"], product_name="Barcode Scanner Pro X2", quantity=3, total_amount=Decimal("540.00"), status="Return Requested", stock_remaining=3),
            Order(order_code="ORD-1005", customer_id=cmap["selin.demir@example.com"], product_name="POS Terminal Suite", quantity=4, total_amount=Decimal("3200.00"), status="Delivered", stock_remaining=7),
            Order(order_code="ORD-1006", customer_id=cmap["selin.demir@example.com"], product_name="Thermal Receipt Printer", quantity=2, total_amount=Decimal("420.00"), status="Cancelled", stock_remaining=2),
            Order(order_code="ORD-1007", customer_id=cmap["emre.yilmaz@example.com"], product_name="CRM Analytics Seat Pack", quantity=5, total_amount=Decimal("750.00"), status="Delivered", stock_remaining=25),
            Order(order_code="ORD-1008", customer_id=cmap["emre.yilmaz@example.com"], product_name="Smart Warehouse Sensor Kit", quantity=2, total_amount=Decimal("680.00"), status="Shipped", stock_remaining=5),
            Order(order_code="ORD-1009", customer_id=cmap["zeynep.sahin@example.com"], product_name="SSO Security Gateway", quantity=1, total_amount=Decimal("890.00"), status="Processing", stock_remaining=12),
            Order(order_code="ORD-1010", customer_id=cmap["zeynep.sahin@example.com"], product_name="Desktop Dock Station USB-C", quantity=6, total_amount=Decimal("960.00"), status="Delivered", stock_remaining=14),
            Order(order_code="ORD-1011", customer_id=cmap["can.arslan@example.com"], product_name="VoIP Headset Business", quantity=3, total_amount=Decimal("390.00"), status="Return Requested", stock_remaining=4),
            Order(order_code="ORD-1012", customer_id=cmap["can.arslan@example.com"], product_name="Wi-Fi 6 Enterprise Access Point", quantity=2, total_amount=Decimal("1100.00"), status="Delivered", stock_remaining=11),
        ]
        db.add_all(orders)
        db.flush()
        omap = {o.order_code: o.id for o in orders}

        tickets = [
            Ticket(
                customer_id=cmap["mert.kaya@example.com"],
                order_id=omap["ORD-1004"],
                message="I need help requesting a refund for my damaged barcode scanner order.",
                model_used="baseline-tfidf-logreg",
                predicted_category="REFUND",
                predicted_intent="get_refund",
                priority="High",
                confidence=0.94,
                latency_ms=8.4,
                ai_reply="Baseline model classifies and routes tickets without generating free-form replies.",
                top_keywords="refund, help, order",
                storage_backend="none",
                status="Open",
            ),
            Ticket(
                customer_id=cmap["deniz.aydin@example.com"],
                order_id=omap["ORD-1002"],
                message="Where can I check the delivery status of my backup add-on order?",
                model_used="baseline-tfidf-logreg",
                predicted_category="ORDER",
                predicted_intent="track_order",
                priority="Medium",
                confidence=0.91,
                latency_ms=7.9,
                ai_reply="Baseline model classifies and routes tickets without generating free-form replies.",
                top_keywords="check, status, order",
                storage_backend="none",
                status="Open",
            ),
            Ticket(
                customer_id=cmap["selin.demir@example.com"],
                order_id=omap["ORD-1006"],
                message="I want to cancel order ORD-1006 immediately before shipment.",
                model_used="baseline-tfidf-logreg",
                predicted_category="CANCEL",
                predicted_intent="cancel_order",
                priority="High",
                confidence=0.97,
                latency_ms=6.8,
                ai_reply="Baseline model classifies and routes tickets without generating free-form replies.",
                top_keywords="cancel, order, want",
                storage_backend="none",
                status="In Progress",
            ),
            Ticket(
                customer_id=cmap["emre.yilmaz@example.com"],
                order_id=omap["ORD-1007"],
                message="How can I download the invoice for my CRM analytics seat pack?",
                model_used="baseline-tfidf-logreg",
                predicted_category="INVOICE",
                predicted_intent="get_invoice",
                priority="Medium",
                confidence=0.95,
                latency_ms=7.2,
                ai_reply="Baseline model classifies and routes tickets without generating free-form replies.",
                top_keywords="download, invoice, get",
                storage_backend="none",
                status="Resolved",
            ),
        ]
        db.add_all(tickets)
        db.commit()
