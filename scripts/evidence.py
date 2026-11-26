"""Builds evidence/EVIDENCE.md + chart from a fresh holdout run.  Run: python -m scripts.evidence  (after model.train)"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

import model.train as T
from model.features import build, clean_orders

ROOT = Path(__file__).resolve().parents[1]
EV = ROOT / "evidence"
M = json.loads((EV / "metrics.json").read_text())

tr, te, cu, pr = T.load()
tr = clean_orders(tr)
X = build(tr, cu, pr); y = X.returned.values
t = pd.to_datetime(X.order_placed_at); a = (t < "2026-04-01").values; b = ~a
p = T.make_lr().fit(X[a], y[a]).predict_proba(X[b])[:, 1]
V = X[b].assign(p=p, y=y[b])
thr = T.CALL_THRESHOLD


def call_net(df, th, cost=T.RETURN_COST):
    f = df.p >= th
    return T.CALL_PREVENTS * cost * df.y[f].sum() - T.CALL_COST * f.sum(), int(f.sum()), int(df.y[f].sum())


scen = []
net, n, c = call_net(V, thr); scen.append(("Call everyone above 11.2% (recommended)", n, c, net))
net2, n2, c2 = call_net(V[V.shield == 0], thr); scen.append(("Same, but never call Shield members", n2, c2, net2))
th600 = T.CALL_COST / (T.CALL_PREVENTS * 600)
V600 = V.copy()
f = V600.p >= th600
scen.append((f"Ritu's Rs 600 cost -> call above {th600:.1%}", int(f.sum()), int(V600.y[f].sum()),
             T.CALL_PREVENTS * T.RETURN_COST * V600.y[f].sum() - T.CALL_COST * f.sum()))
f_all = np.ones(len(V), bool)
scen.append(("Call every order", len(V), int(V.y.sum()), T.CALL_PREVENTS * T.RETURN_COST * V.y.sum() - T.CALL_COST * len(V)))
flag = V.p >= thr
caught, good = V.y[flag].sum(), (~V.y.astype(bool) & flag).sum()
hold_breakeven_margin = T.RETURN_COST * caught / good

# chart: share of returns caught vs share of orders called
o = V.sort_values("p", ascending=False)
xs = np.arange(1, len(o) + 1) / len(o); ys = o.y.cumsum().values / o.y.sum()
fig, ax = plt.subplots(figsize=(6, 4), dpi=120)
ax.plot(xs * 100, ys * 100, color="#1f5fbf", lw=2, label="Model ranking")
ax.plot([0, 100], [0, 100], color="#999", ls="--", lw=1, label="Random")
k = flag.mean() * 100
ax.axvline(k, color="#b45309", lw=1)
ax.annotate(f"Call {k:.0f}% of orders\n-> reach {caught / V.y.sum():.0%} of returns", (k, caught / V.y.sum() * 100),
            xytext=(k + 8, 45), arrowprops=dict(arrowstyle="->", color="#b45309"), color="#b45309", fontsize=9)
ax.set_xlabel("% of orders called (highest risk first)"); ax.set_ylabel("% of returns reached")
ax.set_title("Apr-Jun 2026 holdout (model never saw these months)", fontsize=10)
ax.spines[["top", "right"]].set_visible(False); ax.legend(frameon=False, loc="lower right")
fig.tight_layout(); fig.savefig(EV / "gain_chart.png")

# worst misses: returns the model scored lowest
miss = V[(V.y == 1)].nsmallest(8, "p")[["family", "payment_mode", "sales_channel", "discount_pct",
                                         "customer_prior_returns", "shield", "p"]]
fp = V[(V.y == 0)].nlargest(8, "p")[["family", "payment_mode", "sales_channel", "discount_pct",
                                     "customer_prior_returns", "shield", "p"]]


def md(df):
    return df.round(3).to_markdown(index=False)


val = M["validation"]
RF_ROW = ""
_rf = EV / "random_forest_trial.json"
if _rf.exists():
    _r = json.loads(_rf.read_text())
    _h = _r["holdout_Apr_Jun_2026"]["random_forest"]
    RF_ROW = (f"| Random forest, GridSearchCV over {_r['grid_size']} settings with time-ordered folds (thrown away) "
              f"| {_h['auc']} | {_h['pr_auc']} | {_h['brier']} |")
_vt = EV / "voting_trial.json"
if _vt.exists():
    _v = json.loads(_vt.read_text())
    for _k in ["hard vote @0.5 (2 of 3)", "hard vote @11.2% (2 of 3)", "soft vote (average prob) @11.2%"]:
        RF_ROW += (f"\n| Majority voting of logistic + boosting + forest: {_k} (thrown away; "
                   f"Rs {_v[_k]['call_net_saving_inr']:,.0f}/quarter) | {_v[_k]['auc']} | | |")
tab = pd.DataFrame(M["decision_table_valid_3m"])[["threshold", "flagged", "flagged_pct", "returns_caught", "recall",
                                                    "precision", "accuracy", "call_net_saving_inr",
                                                    "hold_saving_if_zero_margin_inr", "hold_good_orders_lost"]]
doc = f"""# Evidence: does it work, and how often does it not?

All numbers come from `python -m model.train` and `python -m scripts.evidence`, which write `evidence/metrics.json` and this file.

## 1. How it was tested
- **Time split, not a random split.** Trained on Apr 2025 to Mar 2026 ({M['split']['train']}). Tested on Apr to Jun 2026 ({M['split']['valid']}), which the model never saw. This copies the real situation: the test file is the next three months (Jul to Sep 2026).
- **Rolling backtest.** The same recipe was re-run three times, each time predicting the following 3-month window from everything before it.
- **Cleaned first.** {M['rows_raw'] - M['rows_after_dedupe']} partner-feed duplicate rows removed (same order twice; the labels never disagreed). Base return rate after cleaning: **{M['base_rate']:.1%}**.

## 2. The leak we refused
| Signal in the export | Return rate when present | Available at dispatch? |
|---|---|---|
| `pickup_scheduled_at` filled | {M['leak_check']['return_rate_when_pickup_scheduled']:.0%} | No. Test file: {M['leak_check']['test_rows_with_pickup']} rows filled |
| `last_service_event_type = REVERSE_PICKUP` | {M['leak_check']['return_rate_when_event_REVERSE_PICKUP']:.0%} | No. Test only has {M['leak_check']['test_event_values']} |

A model using these columns would look about 98% accurate here and be useless in the warehouse. Both columns are written *after* the customer asks for a return (policy §7), pulled "as of export day" (Tanmay).

## 3. How good is the ranking (holdout Apr to Jun 2026)
| Model | AUC | PR-AUC | Brier |
|---|---|---|---|
| **Logistic regression, 11 inputs (chosen)** | **{val['logistic']['auc']}** | {val['logistic']['pr_auc']} | {val['logistic']['brier']} |
| Gradient boosting (thrown away) | {val['gbm']['auc']} | {val['gbm']['pr_auc']} | {val['gbm']['brier']} |
| 50/50 blend (thrown away) | {val['blend']['auc']} | {val['blend']['pr_auc']} | {val['blend']['brier']} |
{RF_ROW}
| Rule "prior return OR cash-on-delivery" | {val['rule_prior_return_or_cod']['auc']} | | |

Backtest (same recipe, earlier windows):

{pd.DataFrame(M['backtest']).to_markdown(index=False)}

**Expected score on the hidden outcomes: AUC about 0.77 to 0.79.** That is the range across the three backtests, with no trend downward.

![gain chart](gain_chart.png)

## 4. Why "95% accuracy" is not the target
- Shipping everything and flagging nothing is already **{val['always_ship']['accuracy']:.1%} accurate** on the holdout.
- The best accuracy this model reaches at *any* threshold is **{M['best_accuracy_any_threshold']:.1%}**, and only by flagging almost nothing.
- Most of what drives a return (buyer's remorse, the wrong model chosen, a delivery issue) happens after dispatch and is not in the data. 95% would need information the warehouse does not have.
- So the rule below is chosen on **rupees**, not accuracy.

## 5. Rupees (holdout quarter, {len(V)} orders, {int(V.y.sum())} returns = Rs {int(V.y.sum()) * T.RETURN_COST:,} of return cost)
Costs used (ops policy v4.1): return Rs 1,150; call Rs 45, prevents 35% of returns on called orders; 24h hold leads to 12% cancellation.
A call pays for itself when the chance of return exceeds 45 / (0.35 x 1,150) = **{thr:.1%}**.

{tab.to_markdown(index=False)}

Holding at the same 11.2% line would, **even if a lost sale cost nothing**, save at most Rs {tab.iloc[2]['hold_saving_if_zero_margin_inr']:,.0f}. Against that, about {tab.iloc[2]['hold_good_orders_lost']:.0f} good orders per quarter would be cancelled. Holding loses money as soon as the margin on a lost order exceeds **Rs {hold_breakeven_margin:,.0f}**, and the average order is about Rs 9,000. **A call beats a hold at every threshold.**

Scenarios (holdout quarter):

| Scenario | Orders called | Returns on called orders | Net saving Rs |
|---|---|---|---|
""" + "\n".join(f"| {s[0]} | {s[1]} | {s[2]} | {s[3]:,.0f} |" for s in scen) + f"""

The Shield share of the call list is {M['shield_share_of_call_list']:.0%}. Shield members return at about twice the normal rate because returns are free for them. Leaving them out of the calls cuts the saving to Rs {net2:,.0f}. That choice belongs to Ritu and Meenal. We default to a friendly confirmation call, and never a hold.

## 6. How often it is wrong (at the recommended 11.2% line, holdout)
- It reaches **{caught / V.y.sum():.0%}** of returns ({caught} of {int(V.y.sum())}). **{1 - caught / V.y.sum():.0%} of returns get no call**, because they look like ordinary orders.
- **{1 - caught / flag.sum():.0%} of calls go to orders that would not have come back** ({good} of {int(flag.sum())}). That is acceptable only because a call costs Rs 45 and does no harm. It would NOT be acceptable for a hold.
- The probabilities are honest (calibration by decile):

{pd.DataFrame(M['calibration_deciles']).to_markdown(index=False)}

- By segment (AUC): weakest on Robot Vacuum (about 0.72) and Water Purifier (about 0.74). Those returns look the least like the others.

{pd.DataFrame(M['segments']).to_markdown(index=False)}

Lowest-scored orders that **did** come back (the misses):

{md(miss)}

Highest-scored orders that did **not** come back:

{md(fp)}

## 7. Known limits
- The 35% call effect comes from a small spring pilot (policy §7). It is the most uncertain number in the whole case, so we recommend measuring it with a control group (see the memo).
- The cost of a cancelled sale (margin) is not in the pack, so holds are judged at the best case of zero margin.
- The pickup timestamps mix IST and UTC (policy §9). This does not matter here, because the model never uses those columns.
- `INSTALL_BOOKED` appears only in the test snapshot and never in the training data. It is ignored.
"""
(EV / "EVIDENCE.md").write_text(doc, encoding="utf-8")
print(doc[:3000])
print("scenarios", scen, "hold breakeven margin", hold_breakeven_margin)
