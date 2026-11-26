"""Feature building shared by training and the API. Only uses what the warehouse knows at dispatch."""
import re
import numpy as np
import pandas as pd

# Columns we deliberately never use (see README "Decisions"):
#  last_service_event_type, pickup_scheduled_at -> written AFTER a return is raised (export-day snapshot) = leakage
#  source -> duplicate marker from the partner feed, not a property of the order
#  order_value_inr -> Oct-2025 values stored x100 by the new gateway; recomputed from list price instead
LEAKY = ["last_service_event_type", "pickup_scheduled_at", "source"]

# Final, lean feature set. Ablation on the Apr-Jun 2026 holdout (see evidence/EVIDENCE.md): dropping sku, city,
# pincode prefix, delivery-note type, hour/day, tenure, product age, warranty, qty and no-address flag
# each left AUC flat or better; the 11-feature model scored 0.787 vs 0.781 for all 25.
CAT = ["family", "payment_mode", "sales_channel"]
NUM = ["discount_pct", "promised_delivery_days", "is_gift", "customer_prior_returns", "prior_return_rate",
       "has_prior_return", "shield", "net_value"]
TRIED_AND_DROPPED = ["sku", "city", "pin3", "note_type", "qty", "list_price_inr", "customer_prior_orders",
                     "tenure_days", "product_age_days", "warranty_months", "hour", "dow", "no_address",
                     "festive_month"]


def note_type(s):
    if not isinstance(s, str) or not s.strip():
        return "none"
    s = s.strip().lower()
    if s.startswith("landmark"):
        return "landmark"
    if s.startswith("gate code"):
        return "gate_code"
    if s.startswith("deliver to neighbour"):
        return "neighbour"
    return re.sub(r"[^a-z ]", "", s)[:30].strip() or "other"


def clean_orders(df):
    """Dedupe partner-feed re-imports (keep the CRM row)."""
    df = df.copy()
    if "source" in df:
        df["_pri"] = (df["source"] != "crm").astype(int)
        df = df.sort_values(["order_id", "_pri"]).drop_duplicates("order_id", keep="first").drop(columns="_pri")
    return df.reset_index(drop=True)


def build(df, customers, products):
    d = df.copy()
    d["delivery_pincode"] = d["delivery_pincode"].astype(str).str.zfill(6)
    d = d.merge(products, on="sku", how="left").merge(customers, on="customer_id", how="left")
    t = pd.to_datetime(d["order_placed_at"], errors="coerce")
    d["hour"] = t.dt.hour
    d["dow"] = t.dt.dayofweek
    d["festive_month"] = t.dt.month.isin([10, 11]).astype(int)
    d["tenure_days"] = (t - pd.to_datetime(d["signup_date"], errors="coerce")).dt.days.clip(lower=0)
    d["product_age_days"] = (t - pd.to_datetime(d["launch_date"], errors="coerce")).dt.days
    d["net_value"] = d["list_price_inr"] * d["qty"] * (1 - d["discount_pct"] / 100)
    d["is_gift"] = (d["is_gift"].astype(str).str.upper() == "Y").astype(int)
    d["shield"] = (d["shield_member"].astype(str).str.upper() == "Y").astype(int)
    d["no_address"] = (d["delivery_pincode"] == "000000").astype(int)
    d["pin3"] = np.where(d["no_address"] == 1, "none", d["delivery_pincode"].str[:3])
    d["prior_return_rate"] = d["customer_prior_returns"] / d["customer_prior_orders"].clip(lower=1)
    d["has_prior_return"] = (d["customer_prior_returns"] > 0).astype(int)
    d["note_type"] = d["delivery_note"].map(note_type)
    for c in CAT:
        d[c] = d[c].fillna("unknown").astype(str)
    return d
