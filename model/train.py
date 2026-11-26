"""Train, validate on a time split, pick the decision rule in rupees, write predictions.csv + evidence.

Run:  python -m model.train
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss, accuracy_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from model.features import CAT, NUM, build, clean_orders

ROOT = Path(__file__).resolve().parents[1]
DATA, ART, EVID = ROOT / "data", ROOT / "model" / "artifacts", ROOT / "evidence"
ART.mkdir(parents=True, exist_ok=True); EVID.mkdir(exist_ok=True)

# Costs from ops-policy v4.1 §4/§7
RETURN_COST, CALL_COST, CALL_PREVENTS, HOLD_CANCEL = 1150, 45, 0.35, 0.12
CALL_THRESHOLD = CALL_COST / (CALL_PREVENTS * RETURN_COST)  # = 0.112: call when p above this


def load():
    tr = pd.read_csv(DATA / "train.csv", dtype={"delivery_pincode": str})
    te = pd.read_csv(DATA / "test_unlabelled.csv", dtype={"delivery_pincode": str})
    cu = pd.read_csv(DATA / "customers.csv")
    pr = pd.read_csv(DATA / "products.csv")
    return tr, te, cu, pr


def make_gbm():
    pre = ColumnTransformer([("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), CAT),
                             ("num", "passthrough", NUM)])
    clf = HistGradientBoostingClassifier(learning_rate=0.04, max_iter=350, max_leaf_nodes=15, min_samples_leaf=40,
                                         l2_regularization=1.0, categorical_features=list(range(len(CAT))),
                                         random_state=0)
    return Pipeline([("pre", pre), ("clf", clf)])


def make_lr():
    pre = ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore"), CAT),
                             ("num", StandardScaler(), NUM)])
    return Pipeline([("pre", pre), ("clf", LogisticRegression(C=0.3, max_iter=2000))])


def rupees(y, p, thr):
    """Net rupees saved vs doing nothing, for (a) Rs45 call above thr, (b) holding above thr."""
    flag = p >= thr
    returns_flagged = y[flag].sum()
    call = CALL_PREVENTS * RETURN_COST * returns_flagged - CALL_COST * flag.sum()
    # hold: ~12% of held orders cancel; a cancelled would-be return saves the return cost,
    # a cancelled good order loses the sale (margin unknown -> reported at Rs 0 margin = best case for holding)
    hold_best_case = HOLD_CANCEL * RETURN_COST * returns_flagged
    hold_lost_orders = HOLD_CANCEL * (flag.sum() - returns_flagged)
    return dict(threshold=round(float(thr), 4), flagged=int(flag.sum()), flagged_pct=round(100 * flag.mean(), 1),
                returns_caught=int(returns_flagged), returns_total=int(y.sum()),
                recall=round(float(returns_flagged / max(y.sum(), 1)), 3),
                precision=round(float(returns_flagged / max(flag.sum(), 1)), 3),
                accuracy=round(float(accuracy_score(y, flag)), 4),
                call_net_saving_inr=round(float(call)), hold_saving_if_zero_margin_inr=round(float(hold_best_case)),
                hold_good_orders_lost=round(float(hold_lost_orders), 1))


def export_logistic(pipe, X, lookups, products):
    """Write the fitted logistic model as plain JSON so the service needs no pickle and no training data."""
    pre, clf = pipe.named_steps["pre"], pipe.named_steps["clf"]
    coef = clf.coef_[0]
    ohe, sc = pre.named_transformers_["cat"], pre.named_transformers_["num"]
    out = {"intercept": float(clf.intercept_[0]), "cat": {}, "num": {}, "lookups": lookups,
           "base_rate": float(X["returned"].mean()), "n_train": int(len(X)),
           "costs": dict(RETURN_COST=RETURN_COST, CALL_COST=CALL_COST, CALL_PREVENTS=CALL_PREVENTS,
                         HOLD_CANCEL=HOLD_CANCEL, CALL_THRESHOLD=CALL_THRESHOLD),
           "products": products.to_dict(orient="records")}
    i = 0
    for col, cats in zip(CAT, ohe.categories_):
        freq = X[col].value_counts(normalize=True)
        out["cat"][col] = {str(c): {"coef": float(coef[i + j]), "freq": float(freq.get(c, 0))} for j, c in enumerate(cats)}
        i += len(cats)
    for j, col in enumerate(NUM):
        out["num"][col] = {"coef": float(coef[i + j]), "mean": float(sc.mean_[j]), "scale": float(sc.scale_[j])}
    return out


def main():
    tr, te, cu, pr = load()
    log = {}
    n0 = len(tr)
    tr = clean_orders(tr)
    log["rows_raw"], log["rows_after_dedupe"] = n0, len(tr)
    log["base_rate"] = round(float(tr.returned.mean()), 4)
    # sanity: show the leak we refused to use
    log["leak_check"] = {
        "return_rate_when_pickup_scheduled": round(float(tr.loc[tr.pickup_scheduled_at.notna(), "returned"].mean()), 3),
        "return_rate_when_event_REVERSE_PICKUP": round(float(tr.loc[tr.last_service_event_type == "REVERSE_PICKUP", "returned"].mean()), 3),
        "test_rows_with_pickup": int(te.pickup_scheduled_at.notna().sum()),
        "test_event_values": te.last_service_event_type.value_counts().to_dict(),
    }

    X = build(tr, cu, pr)
    y = X["returned"].values
    t = pd.to_datetime(X["order_placed_at"])
    cut = pd.Timestamp("2026-04-01")  # validate on the last 3 months, the same shape as the test (next 3 months)
    tri, vai = (t < cut).values, (t >= cut).values
    log["split"] = {"train": f"{t[tri].min():%Y-%m-%d}..{t[tri].max():%Y-%m-%d} ({tri.sum()})",
                    "valid": f"{t[vai].min():%Y-%m-%d}..{t[vai].max():%Y-%m-%d} ({vai.sum()})"}

    res, preds = {}, {}
    for name, mk in [("logistic", make_lr), ("gbm", make_gbm)]:
        m = mk().fit(X[tri], y[tri])
        p = m.predict_proba(X[vai])[:, 1]
        preds[name] = p
        res[name] = dict(auc=round(roc_auc_score(y[vai], p), 4), pr_auc=round(average_precision_score(y[vai], p), 4),
                         brier=round(brier_score_loss(y[vai], p), 4))
    preds["blend"] = 0.5 * preds["logistic"] + 0.5 * preds["gbm"]
    res["blend"] = dict(auc=round(roc_auc_score(y[vai], preds["blend"]), 4),
                        pr_auc=round(average_precision_score(y[vai], preds["blend"]), 4),
                        brier=round(brier_score_loss(y[vai], preds["blend"]), 4))
    # simple rule baselines a manager could run without a model
    base = X[vai]
    rule = (base.customer_prior_returns > 0) | (base.payment_mode == "cod")
    res["rule_prior_return_or_cod"] = dict(auc=round(roc_auc_score(y[vai], rule.astype(float)), 4))
    res["always_ship"] = dict(accuracy=round(float(1 - y[vai].mean()), 4))
    log["validation"] = res

    best = max(["logistic", "gbm", "blend"], key=lambda k: res[k]["auc"])
    log["chosen_model"] = best
    pv = preds[best]
    yv = y[vai]

    # decision table across thresholds (validation, 3 months)
    table = [rupees(yv, pv, th) for th in [0.05, 0.08, CALL_THRESHOLD, 0.15, 0.2, 0.3, 0.5, 0.7]]
    log["decision_table_valid_3m"] = table
    log["best_accuracy_any_threshold"] = round(max(accuracy_score(yv, pv >= th) for th in np.linspace(0, 1, 201)), 4)
    log["call_threshold"] = round(CALL_THRESHOLD, 4)

    # calibration by decile
    dec = pd.DataFrame({"p": pv, "y": yv})
    dec["decile"] = pd.qcut(dec.p.rank(method="first"), 10, labels=False) + 1
    cal = dec.groupby("decile").agg(n=("y", "size"), predicted=("p", "mean"), actual=("y", "mean")).round(3)
    log["calibration_deciles"] = cal.reset_index().to_dict(orient="records")

    # segment error report
    seg = base.assign(p=pv, y=yv)
    seg_rows = []
    for col in ["family", "payment_mode", "sales_channel", "shield"]:
        for k, g in seg.groupby(col):
            if len(g) >= 40 and g.y.nunique() == 2:
                seg_rows.append(dict(segment=f"{col}={k}", n=len(g), actual=round(g.y.mean(), 3),
                                     predicted=round(g.p.mean(), 3), auc=round(roc_auc_score(g.y, g.p), 3)))
    log["segments"] = seg_rows

    # shield split of the call list (Meenal's concern)
    flag = pv >= CALL_THRESHOLD
    log["shield_share_of_call_list"] = round(float(seg.shield[flag].mean()), 3)

    # stability: AUC by month, rolling-origin backtest
    bt = []
    for start in ["2025-10-01", "2026-01-01", "2026-04-01"]:
        s, e = pd.Timestamp(start), pd.Timestamp(start) + pd.DateOffset(months=3)
        a, b = (t < s).values, ((t >= s) & (t < e)).values
        m1, m2 = make_lr().fit(X[a], y[a]), make_gbm().fit(X[a], y[a])
        pp = {"logistic": m1.predict_proba(X[b])[:, 1], "gbm": m2.predict_proba(X[b])[:, 1]}
        pp["blend"] = 0.5 * pp["logistic"] + 0.5 * pp["gbm"]
        bt.append(dict(test_window=f"{start}+3m", n=int(b.sum()), base_rate=round(float(y[b].mean()), 3),
                       auc=round(roc_auc_score(y[b], pp[best]), 4),
                       call_net_saving_inr=rupees(y[b], pp[best], CALL_THRESHOLD)["call_net_saving_inr"]))
    log["backtest"] = bt

    # ---- final fit on everything, score the dispatch snapshot
    final = {"logistic": make_lr().fit(X, y), "gbm": make_gbm().fit(X, y)}
    XT = build(te, cu, pr)

    def score(frame):
        if best == "blend":
            return 0.5 * final["logistic"].predict_proba(frame)[:, 1] + 0.5 * final["gbm"].predict_proba(frame)[:, 1]
        return final[best].predict_proba(frame)[:, 1]

    pt = score(XT)
    sub = pd.read_csv(DATA / "sample_submission.csv")
    out = sub[["order_id"]].merge(pd.DataFrame({"order_id": te.order_id, "score": pt.round(6)}), on="order_id", how="left")
    assert out.score.notna().all() and len(out) == len(sub)
    out.to_csv(ROOT / "predictions.csv", index=False)
    log["test_scored"] = len(out)
    log["test_mean_score"] = round(float(pt.mean()), 4)
    log["test_flagged_for_call"] = int((pt >= CALL_THRESHOLD).sum())
    log["test_expected_returns"] = round(float(pt.sum()), 1)
    log["test_expected_call_net_saving_inr"] = round(float((CALL_PREVENTS * RETURN_COST * pt - CALL_COST)[pt >= CALL_THRESHOLD].sum()))

    # segment lookup tables for plain-English reasons in the API
    lookups = {}
    for col in ["payment_mode", "family", "sales_channel", "promised_delivery_days", "is_gift", "shield",
                "has_prior_return", "no_address", "note_type"]:
        g = X.groupby(col)["returned"].agg(["mean", "size"])
        lookups[col] = {str(k): [round(float(r["mean"]), 4), int(r["size"])] for k, r in g.iterrows()}
    X["disc_band"] = pd.cut(X.discount_pct, [-1, 10, 20, 30, 100], labels=["0-10", "11-20", "21-30", "31+"]).astype(str)
    X["prior_ret_band"] = X.customer_prior_returns.clip(0, 3).astype(str)
    for col in ["disc_band", "prior_ret_band"]:
        g = X.groupby(col)["returned"].agg(["mean", "size"])
        lookups[col] = {str(k): [round(float(r["mean"]), 4), int(r["size"])] for k, r in g.iterrows()}

    export = export_logistic(final["logistic"], X, lookups, pr)
    (ART / "model.json").write_text(json.dumps(export, indent=1))
    # check the JSON scorer reproduces sklearn exactly
    from app.scorer import Scorer
    sc = Scorer(ART / "model.json")
    js = np.array([sc.probability(sc.features(r))[0] for r in te.to_dict(orient="records")[:300]])
    assert np.allclose(js, final["logistic"].predict_proba(XT.iloc[:300])[:, 1], atol=1e-6), "json scorer mismatch"
    log["json_scorer_matches_sklearn"] = True

    (EVID / "metrics.json").write_text(json.dumps(log, indent=2, default=str))
    print(json.dumps({k: log[k] for k in ["rows_after_dedupe", "base_rate", "validation", "chosen_model",
                                          "best_accuracy_any_threshold", "backtest", "test_flagged_for_call",
                                          "test_expected_call_net_saving_inr", "shield_share_of_call_list"]},
                     indent=1, default=str))
    print(pd.DataFrame(table).to_string())
    print(cal.to_string())
    print(pd.DataFrame(seg_rows).to_string())


if __name__ == "__main__":
    main()
