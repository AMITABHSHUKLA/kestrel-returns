"""Pure-Python scorer: reads model.json, scores one order, explains it in plain English.
No pandas / sklearn needed at serving time."""
import csv
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
IGNORED_FIELDS = {
    "last_service_event_type": "written by the service system after delivery/return, so not known at dispatch",
    "pickup_scheduled_at": "only exists once a return has been approved, so it would give the answer away",
    "source": "marks duplicate partner-feed rows, not a property of the order",
    "order_value_inr": "Oct-2025 values were stored x100 by the new gateway; value is recomputed from list price",
}

FAMILY_SHORT = {"Robot Vacuum": "robot vacuums", "Water Purifier": "water purifiers", "Air Fryer": "air fryers",
                "Room Heater": "room heaters", "Induction Cooktop": "induction cooktops",
                "Mixer Grinder": "mixer-grinders", "Ceiling Fan": "ceiling fans"}
PAY = {"cod": "Cash on delivery", "prepaid_upi": "Paid upfront by UPI", "prepaid_card": "Paid upfront by card",
       "emi": "Bought on EMI"}


def _pct(x):
    return f"{100 * x:.0f}%"


class Scorer:
    def __init__(self, model_path=ROOT / "model" / "artifacts" / "model.json", customers_path=ROOT / "data" / "customers.csv"):
        self.m = json.loads(Path(model_path).read_text())
        self.products = {p["sku"]: p for p in self.m["products"]}
        self.costs = self.m["costs"]
        self.base = self.m["base_rate"]
        self.customers = {}
        try:  # optional: only present where the data pack is installed (never committed)
            with open(customers_path, newline="") as f:
                self.customers = {r["customer_id"]: r for r in csv.DictReader(f)}
        except OSError:
            pass

    # ---------- features (mirrors model/features.py for one record)
    def features(self, r):
        warnings = []
        sku = str(r.get("sku", "")).strip()
        if sku not in self.products:
            raise ValueError(f"Unknown SKU '{sku}'. Known SKUs: {', '.join(sorted(self.products))}")
        p = self.products[sku]
        qty = max(int(r.get("qty") or 1), 1)
        disc = float(r.get("discount_pct") or 0)
        net_value = p["list_price_inr"] * qty * (1 - disc / 100)
        prior_orders = int(r.get("customer_prior_orders") or 0)
        prior_returns = int(r.get("customer_prior_returns") or 0)

        shield = r.get("shield_member")
        cust = self.customers.get(str(r.get("customer_id", "")))
        if shield is None and cust:
            shield = cust.get("shield_member")
        if shield is None:
            shield = "N"
            warnings.append("Shield status unknown for this customer; assumed not a Shield member.")
        shield = 1 if str(shield).upper() == "Y" else 0

        ov = r.get("order_value_inr")
        if ov not in (None, "") and net_value > 0:
            ratio = float(ov) / net_value
            if 90 < ratio < 110:
                warnings.append(f"Order value Rs {float(ov):,.0f} is ~100x the catalogue price - looks like the "
                                f"payment-gateway paise bug (seen on all Oct-2025 orders). Ignored.")
            elif abs(ratio - 1) > 0.05:
                warnings.append(f"Order value Rs {float(ov):,.0f} does not match catalogue price after discount "
                                f"(Rs {net_value:,.0f}). Ignored; catalogue price used.")
        if str(r.get("delivery_pincode", "")).strip().zfill(6) == "000000":
            warnings.append("No delivery address captured (walk-in default pincode 000000).")
        for k, why in IGNORED_FIELDS.items():
            if k != "order_value_inr" and r.get(k) not in (None, "", "NONE", "crm"):
                warnings.append(f"Ignored '{k}': {why}.")

        f = {"family": p["family"], "payment_mode": str(r.get("payment_mode", "")),
             "sales_channel": str(r.get("sales_channel", "")),
             "discount_pct": disc, "promised_delivery_days": float(r.get("promised_delivery_days") or 0),
             "is_gift": 1 if str(r.get("is_gift", "N")).upper() == "Y" else 0,
             "customer_prior_returns": prior_returns,
             "prior_return_rate": prior_returns / max(prior_orders, 1),
             "has_prior_return": 1 if prior_returns > 0 else 0, "shield": shield, "net_value": net_value,
             "_prior_orders": prior_orders, "_model_name": p["model_name"]}
        for c in ("payment_mode", "sales_channel"):
            if f[c] not in self.m["cat"][c]:
                warnings.append(f"Unrecognised {c} '{f[c]}'; treated as average.")
        return f, warnings

    # ---------- model
    def probability(self, feats):
        f = feats[0] if isinstance(feats, tuple) else feats
        z = self.m["intercept"]
        contrib = {}
        for col, table in self.m["cat"].items():
            avg = sum(v["coef"] * v["freq"] for v in table.values())
            c = table.get(f[col], {"coef": 0.0})["coef"]
            z += c
            contrib[col] = c - avg
        for col, s in self.m["num"].items():
            v = s["coef"] * (f[col] - s["mean"]) / s["scale"]
            z += v
            contrib[col] = v
        return 1 / (1 + math.exp(-z)), contrib

    # ---------- explanation
    def _reason(self, col, f, up):
        L = self.m["lookups"]
        rate = lambda table, key: L[table].get(str(key), [None, 0])[0]
        if col == "payment_mode":
            r_ = rate("payment_mode", f["payment_mode"])
            return f"{PAY.get(f['payment_mode'], f['payment_mode'])}: {_pct(r_)} of these orders came back." if r_ is not None else None
        if col == "family":
            r_ = rate("family", f["family"])
            return f"{f['_model_name']}: {_pct(r_)} of {FAMILY_SHORT.get(f['family'], f['family'])} came back." if r_ is not None else None
        if col == "sales_channel":
            r_ = rate("sales_channel", f["sales_channel"])
            return f"Ordered via {f['sales_channel'].replace('_', ' ')}: {_pct(r_)} return rate on this channel." if r_ is not None else None
        if col in ("customer_prior_returns", "prior_return_rate", "has_prior_return"):
            n, o = f["customer_prior_returns"], f["_prior_orders"]
            if n > 0:
                r_ = rate("prior_ret_band", min(n, 3))
                return f"Customer has returned {n} of {o} earlier orders; customers like this return {_pct(r_)} of the time."
            return f"Customer has no earlier returns{f' across {o} orders' if o else ''}." if not up else None
        if col == "shield":
            if f["shield"]:
                return "Kestrel Shield member: returns are free for them, and Shield orders come back about twice as often (19%)."
            return "Not a Shield member: returns cost them effort, so they come back less (9%)." if not up else None
        if col == "promised_delivery_days":
            d = int(f["promised_delivery_days"])
            r_ = rate("promised_delivery_days", d)
            return f"Promised delivery in {d} day{'s' if d != 1 else ''}: {_pct(r_)} of orders with that promise came back." if r_ is not None else None
        if col == "discount_pct":
            band = "0-10" if f["discount_pct"] <= 10 else "11-20" if f["discount_pct"] <= 20 else "21-30" if f["discount_pct"] <= 30 else "31+"
            return f"Discount {f['discount_pct']:.0f}%: {_pct(rate('disc_band', band))} return rate at that discount level."
        if col == "is_gift":
            return f"Marked as a gift: {_pct(rate('is_gift', 1))} of gift orders came back." if f["is_gift"] else None
        if col == "net_value":
            return f"Order value about Rs {f['net_value']:,.0f}."
        return None

    def explain(self, record):
        feats, warnings = self.features(record)
        p, contrib = self.probability(feats)
        # merge the three prior-return columns into one reason
        merged = dict(contrib)
        merged["customer_prior_returns"] = sum(contrib.pop(k, 0) for k in ("customer_prior_returns", "prior_return_rate", "has_prior_return"))
        for k in ("prior_return_rate", "has_prior_return"):
            merged.pop(k, None)
        ranked = sorted(merged.items(), key=lambda kv: -abs(kv[1]))
        up = [self._reason(c, feats, True) for c, v in ranked if v > 0.05]
        down = [self._reason(c, feats, False) for c, v in ranked if v < -0.05]
        up, down = [u for u in up if u][:3], [d for d in down if d][:2]

        c = self.costs
        thr = c["CALL_THRESHOLD"]
        saving = p * c["CALL_PREVENTS"] * c["RETURN_COST"] - c["CALL_COST"]
        action = "CALL" if p >= thr else "SHIP"
        reasons = [f"Raises risk - {u}" for u in up] + [f"Lowers risk - {d}" for d in down]
        if not reasons:
            reasons = ["Nothing unusual about this order compared with a typical one."]
        note = ("Never hold this order: a 24h hold loses ~12% of orders to cancellation and saves less than a call. "
                + ("Shield customer - keep the call friendly (confirm model and address)." if feats["shield"] and action == "CALL" else ""))
        return {
            "order_id": record.get("order_id"),
            "return_probability": round(p, 4),
            "score": round(p, 4),
            "risk_band": "HIGH" if p >= 0.30 else "MEDIUM" if p >= thr else "LOW",
            "action": action,
            "call_threshold": round(thr, 4),
            "expected_call_saving_inr": round(saving, 1),
            "base_rate": round(self.base, 4),
            "reasons": reasons,
            "data_warnings": warnings,
            "note": note.strip(),
            "model": "logistic regression, 11 inputs, trained on Apr-2025..Jun-2026 orders",
        }
