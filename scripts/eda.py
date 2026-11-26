import pandas as pd, numpy as np
pd.set_option("display.width", 200); pd.set_option("display.max_columns", 50)
D = "data/"
tr = pd.read_csv(D+"train.csv", dtype={"delivery_pincode": str})
te = pd.read_csv(D+"test_unlabelled.csv", dtype={"delivery_pincode": str})
cu = pd.read_csv(D+"customers.csv"); pr = pd.read_csv(D+"products.csv")
for n, d in [("train", tr), ("test", te)]:
    print(n, d.shape, d.order_placed_at.min(), d.order_placed_at.max())
    print(" dup order_id:", d.order_id.duplicated().sum(), " source:", d.source.value_counts().to_dict())
    print(" event:", d.last_service_event_type.value_counts().to_dict())
    print(" pickup notnull:", d.pickup_scheduled_at.notna().sum())
print("base rate", tr.returned.mean())
print(tr.groupby("last_service_event_type").returned.agg(["mean", "size"]))
print(tr.groupby(tr.pickup_scheduled_at.notna()).returned.agg(["mean", "size"]))
print(tr.groupby("source").returned.agg(["mean", "size"]))
# duplicates
d = tr[tr.order_id.duplicated(keep=False)].sort_values("order_id")
print("dup rows", len(d)); print(d.head(6).T)
print("dup label disagreement:", d.groupby("order_id").returned.nunique().gt(1).sum())
# order value vs list price
m = tr.merge(pr, on="sku").merge(cu, on="customer_id", how="left")
m["ratio"] = m.order_value_inr / (m.list_price_inr * m.qty * (1 - m.discount_pct/100))
m["month"] = m.order_placed_at.str[:7]
print(m.groupby("month").agg(n=("returned", "size"), rate=("returned", "mean"), ratio_med=("ratio", "median"), ratio_max=("ratio", "max")))
print("ratio quantiles", m.ratio.quantile([0, .01, .5, .99, 1]).to_dict())
for c in ["sales_channel", "payment_mode", "is_gift", "family", "shield_member", "qty", "promised_delivery_days"]:
    print(m.groupby(c).returned.agg(["mean", "size"]))
print(m.groupby(m.delivery_pincode == "000000").returned.agg(["mean", "size"]))
print(m.groupby(pd.cut(m.discount_pct, [-1, 5, 10, 20, 30, 50, 100])).returned.agg(["mean", "size"]))
print(m.groupby(m.customer_prior_returns.clip(0, 3)).returned.agg(["mean", "size"]))
print(m.delivery_note.value_counts().head(40))
nt = m.delivery_note.fillna("").str.lower()
for kw in ["return", "refund", "replace", "gift", "exchange", "wrong", "trial", "cancel", "check", "compare", "urgent"]:
    s = nt.str.contains(kw)
    print(kw, s.sum(), m.returned[s].mean())
# pickup timing vs order
p = m[m.pickup_scheduled_at.notna()].copy()
p["lag_h"] = (pd.to_datetime(p.pickup_scheduled_at) - pd.to_datetime(p.order_placed_at)).dt.total_seconds()/3600
print(p.groupby("returned").lag_h.describe())
print("test merged shield", te.merge(cu, on="customer_id").shield_member.value_counts().to_dict())
tm = te.merge(pr, on="sku"); tm["ratio"] = tm.order_value_inr/(tm.list_price_inr*tm.qty*(1-tm.discount_pct/100))
print("test ratio quantiles", tm.ratio.quantile([0, .01, .5, .99, 1]).to_dict())
print("test months", te.order_placed_at.str[:7].value_counts().sort_index().to_dict())
print("customers missing", (~tr.customer_id.isin(cu.customer_id)).sum(), (~te.customer_id.isin(cu.customer_id)).sum())
