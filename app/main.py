"""Kestrel returns-risk service.  Run:  uvicorn app.main:app --port 8000   then open http://localhost:8000"""
import csv
import random
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict

from app.scorer import ROOT, Scorer

app = FastAPI(title="Kestrel returns risk", version="1.0")
scorer = Scorer()
STATIC = Path(__file__).parent / "static"

DEMO = [  # fallback examples when the data pack is not installed (fictional orders)
    dict(order_id="DEMO-HIGH", order_placed_at="2026-07-12 22:10", customer_id="KC-DEMO-1", sku="KH-RV-03",
         sales_channel="marketplace", payment_mode="cod", discount_pct=27, qty=1, order_value_inr=21679.54,
         promised_delivery_days=9, delivery_pincode="411001", is_gift="Y", customer_prior_orders=3,
         customer_prior_returns=2, delivery_note="Call before delivery", shield_member="Y"),
    dict(order_id="DEMO-LOW", order_placed_at="2026-07-12 10:05", customer_id="KC-DEMO-2", sku="KH-CF-02",
         sales_channel="web", payment_mode="prepaid_upi", discount_pct=5, qty=1, order_value_inr=3324.05,
         promised_delivery_days=3, delivery_pincode="560001", is_gift="N", customer_prior_orders=4,
         customer_prior_returns=0, delivery_note="Ring twice", shield_member="N"),
]


def _samples():
    try:
        with open(ROOT / "data" / "test_unlabelled.csv", newline="") as f:
            return list(csv.DictReader(f))
    except OSError:
        return DEMO


SAMPLES = _samples()


class Order(BaseModel):
    model_config = ConfigDict(extra="allow")
    order_id: Optional[str] = None
    order_placed_at: Optional[str] = None
    customer_id: Optional[str] = None
    sku: str
    sales_channel: str
    payment_mode: str
    discount_pct: float = 0
    qty: int = 1
    order_value_inr: Optional[float] = None
    promised_delivery_days: float
    delivery_pincode: Optional[str] = None
    is_gift: str = "N"
    customer_prior_orders: int = 0
    customer_prior_returns: int = 0
    delivery_note: Optional[str] = None
    shield_member: Optional[str] = None


@app.post("/api/score")
def score(order: Order):
    """Score one order as the warehouse sees it at dispatch."""
    try:
        return scorer.explain(order.model_dump())
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))


@app.get("/api/meta")
def meta():
    return {"skus": [{"sku": p["sku"], "model_name": p["model_name"]} for p in scorer.m["products"]],
            "call_threshold": scorer.costs["CALL_THRESHOLD"], "base_rate": scorer.base}


@app.get("/api/sample")
def sample():
    r = dict(random.choice(SAMPLES))
    for k in ("last_service_event_type", "pickup_scheduled_at", "source"):
        r.pop(k, None)
    return r


@app.get("/health")
def health():
    return {"ok": True}


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")
