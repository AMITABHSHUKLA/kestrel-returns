# Kestrel Home: returns risk at dispatch

This scores every order before it ships and says whether a **Rs 45 confirmation call** is worth making. It never says to hold an order.

| Deliverable | Where |
|---|---|
| Predictions for every test order | [`predictions.csv`](predictions.csv) (order_id, score = probability of return) |
| Service: 1 endpoint + 1 screen | [`app/`](app/) — `POST /api/score`, page at `/` |
| Evidence it works, and how often it doesn't | [`evidence/EVIDENCE.md`](evidence/EVIDENCE.md), [`evidence/metrics.json`](evidence/metrics.json) |
| One-page memo to Ritu | [`MEMO.md`](MEMO.md) |
| Submission form (answers to every question) | [`SUBMISSION_FORM.md`](SUBMISSION_FORM.md) |
| Recording walkthrough script | [`RECORDING_SCRIPT.md`](RECORDING_SCRIPT.md) |

---

## 1. Run it on a clean machine (about 1 minute, no API key, no data needed)

Needs Python 3.10 or newer.

```bash
python -m venv .venv
# Windows:  .venv\Scripts\activate      macOS/Linux:  source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --port 8000
```

Open http://localhost:8000. Pick an order, or press **Load a random recent order**, then press **Check this order**.

Endpoint:

```bash
curl -X POST http://localhost:8000/api/score -H "Content-Type: application/json" -d '{
  "order_id":"KO-1","sku":"KH-RV-03","sales_channel":"marketplace","payment_mode":"cod",
  "discount_pct":27,"qty":1,"promised_delivery_days":9,"is_gift":"Y",
  "customer_prior_orders":3,"customer_prior_returns":2,"shield_member":"Y"}'
```

It returns:
- `return_probability`
- `action` (`CALL` / `SHIP`)
- `expected_call_saving_inr`
- plain-English `reasons`, for example "Cash on delivery: 19% of these orders came back."
- `data_warnings`: the order-value paise bug, a missing address, or leaky fields that were ignored

The input is one row of `test_unlabelled.csv` as JSON. `shield_member` is optional; if it's missing, the service looks it up in `data/customers.csv` when that file is present.

The service is pure Python plus FastAPI. The model is a small JSON file of coefficients ([`model/artifacts/model.json`](model/artifacts/model.json)). There is no pickle, no paid model API, and no per-order bill.

## 2. Retrain and rebuild the evidence (needs the data pack)

`data/products.csv` (product catalogue) and `data/sample_submission.csv` (order IDs only) are in the repo. The three files that hold customer and order details (`train.csv`, `test_unlabelled.csv`, `customers.csv`) are **not committed**, because policy §10 forbids publishing them. Copy them from the data pack into `data/` with those names, then run:

```bash
pip install -r requirements-train.txt
python -m model.train               # -> predictions.csv, model/artifacts/model.json, evidence/metrics.json
python -m scripts.evidence          # -> evidence/EVIDENCE.md, evidence/gain_chart.png
python -m scripts.try_random_forest # optional side experiment -> evidence/random_forest_trial.json
python -m scripts.try_voting        # optional side experiment -> evidence/voting_trial.json
```

---

## 3. Step-by-step: how we got here

1. **Read the brief, the email thread and the ops policy, before touching data.** Pulled out the facts that drive the decision:
   - a return costs **Rs 1,150** (policy §4; Ritu's Rs 600 is out of date);
   - a confirmation call costs **Rs 45** and prevents **35%** of returns on called orders;
   - a 24-hour hold gets **12%** of orders cancelled;
   - Shield members get free returns;
   - the data must not be published (§10).
2. **Explored the data** ([`scripts/eda.py`](scripts/eda.py)). Found:
   - an **11.4% return rate**;
   - **two columns that give the answer away**;
   - **651 duplicate partner-feed rows**;
   - **every October 2025 order value stored ×100**;
   - a default pincode `000000` for walk-ins.
3. **Cleaned.**
   - Removed duplicates, keeping the CRM row; the labels never disagreed.
   - Dropped `pickup_scheduled_at`, `last_service_event_type` and `source`.
   - Stopped using `order_value_inr` and recomputed value from list price × qty × (1 − discount).
4. **Set up an honest test.** Trained on Apr 2025 to Mar 2026 and tested on Apr to Jun 2026, which the model never saw. This copies the real job: the test file is the following quarter. Repeated as a rolling backtest on Oct to Dec 2025 and Jan to Mar 2026.
5. **Built features from dispatch-time fields only.** 25 candidates: product, payment, channel, discount, delivery promise, gift, customer's past orders and returns, Shield, city, pincode, note type, hour, day, tenure, product age and others.
6. **Compared models** on the same holdout: logistic regression, gradient boosting, a 50/50 blend, and a simple "past return OR cash on delivery" rule.
7. **Feature ablation.** Removed one input at a time. 14 inputs made the model worse or no better, so the final model keeps **11**.
8. **Turned scores into a decision in rupees.** A call pays for itself when the chance of return is above 45 / (0.35 × 1,150) = **11.2%**. Compared call versus hold at every threshold.
9. **Checked where it fails.** Calibration by decile, accuracy by product, payment, channel and Shield, and the worst misses and false alarms.
10. **Tried heavier models.** Random forest with GridSearchCV, then majority voting across all three models. Both did worse, so both were dropped.
11. **Final fit** on all 15 months, then scored the 2,096 dispatch orders → [`predictions.csv`](predictions.csv).
12. **Shipped it.** Exported the model to JSON, wrote a pure-Python scorer (checked to match scikit-learn exactly), built the FastAPI endpoint and screen, and tested a clean install with no data folder.
13. **Wrote up** the evidence, the memo to Ritu, and the submission form.

## 4. Everything we tried, and what happened

All scores are on the Apr to Jun 2026 holdout (2,126 orders, 245 returns). Net saving is per quarter, calling every order at or above 11.2%.

| # | What we tried | Result | Kept? |
|---|---|---|---|
| 1 | All columns, including `pickup_scheduled_at` / `last_service_event_type` | About 98% "accurate", because these are filled only after a return is raised. Empty in the dispatch file. | **Thrown away** (leakage) |
| 2 | "Always ship" (flag nothing) | 88.5% accurate, Rs 0 saved | Baseline only |
| 3 | Rule: past return OR cash on delivery | AUC 0.655 | Baseline only |
| 4 | Gradient boosting, 25 inputs | AUC 0.748 | Thrown away |
| 5 | Logistic regression, 25 inputs | AUC 0.781 | Improved in #7 |
| 6 | 50/50 blend of logistic regression and gradient boosting | AUC 0.776 | Thrown away |
| 7 | **Logistic regression, 11 inputs (after ablation)** | **AUC 0.787, Rs 37.9k saved** | **Final model** |
| 8 | Random forest + GridSearchCV (36 settings, time-ordered folds) | AUC 0.765, Rs 33.7k | Thrown away |
| 9 | Majority vote (2 of 3) at 0.5 cut-off | AUC 0.585, flags only 39 orders, Rs 8.7k | Thrown away |
| 10 | Majority vote (2 of 3) at 11.2% cut-off | AUC 0.733, Rs 35.8k | Thrown away |
| 11 | Soft vote (average probability of all 3) | AUC 0.776, Rs 35.5k | Thrown away |
| 12 | Hold flagged orders (Ritu's plan) | Best case Rs 23.3k, and about 60 good orders cancelled a quarter. Loses money if the margin on a lost sale is above Rs 388. | **Thrown away**: call instead |
| 13 | Pickled scikit-learn model | Works, but tied to library versions and drags customer data into the artifact | Replaced by a JSON file |
| 14 | An LLM to write the reasons | Adds a per-order bill and a failure mode | Not used; reasons come from the model itself |

Inputs dropped in the ablation (each was flat or worse on unseen months): SKU, city, pincode prefix, delivery-note type, qty, list price, number of prior orders, customer tenure, product age, warranty months, order hour, day of week, no-address flag, festive month.

The backtest shows the final recipe is stable: AUC **0.770** (Oct–Dec 2025), **0.777** (Jan–Mar 2026), **0.787** (Apr–Jun 2026).

## 5. Why logistic regression

1. **It won on months it had never seen.** AUC 0.787, against 0.765 for a tuned random forest, 0.753 for gradient boosting, and 0.776 to 0.781 for every blend or vote.
2. **It made the most money.** Rs 37.9k a quarter, against Rs 33.7k to Rs 35.8k for the alternatives.
3. **The signal fits its shape.** The risk factors add up independently: cash on delivery, past returns, Shield, long delivery promise, deep discount, robot vacuums and water purifiers. A linear model captures that, and the tree models mostly memorised noise. Their cross-validation scores were higher than their holdout scores.
4. **Its probabilities are honest.** Predicted and actual return rates match within about 2 points in every decile (Brier 0.085, the best of all models). The call-or-ship rule needs a true probability, not just a ranking.
5. **It explains itself.** Each input's push up or down can be read straight from the model. That is where the plain-English reasons on the screen come from, with no second "explainer" model.
6. **It's cheap to run anywhere.** It ships as about 20 numbers in a JSON file and runs in pure Python. There is no per-order bill, which was Finance's condition.
7. **It's stable.** The AUC stayed between 0.77 and 0.79 across three consecutive quarters.

## 6. Why AUC (and rupees), not accuracy

- **Accuracy rewards doing nothing.** Only 11.4% of orders come back, so a "model" that predicts "no return" for every order is **88.5% accurate** and saves **Rs 0**.
- **95% accuracy cannot be reached.** The best accuracy any of our models reached, at any cut-off, was **89.6%**, and only by flagging almost nothing. Most returns are caused by things that happen after dispatch (buyer's remorse, the wrong model chosen, delivery issues), and none of that is in the data.
- **Accuracy treats every mistake as equal; Kestrel's costs don't.** A missed return costs Rs 1,150. An unnecessary call costs Rs 45. Accuracy weighs them the same.
- **Accuracy depends on an arbitrary cut-off.** At the 11.2% line that actually makes money, accuracy is only about 73%, yet that line saves the most money. Accuracy would steer us to the wrong setting.
- **AUC measures what the job needs: ranking.** AUC is the chance that a randomly chosen returned order scores higher than a randomly chosen kept order. It doesn't depend on the base rate or the cut-off. Ranking well is what lets us call the riskiest third and reach 69% of returns.
- **Then we judge the decision in rupees**, using the policy costs. AUC picks the best model; rupees pick the cut-off and the action (call, not hold).
- We also report PR-AUC, the Brier score and calibration in [`evidence/EVIDENCE.md`](evidence/EVIDENCE.md), so whichever metric is used to score `predictions.csv`, the expected value is written down.

---

## 7. Decisions, and why (the brief said: decide, write it down, explain)

| Question | Decision | Why |
|---|---|---|
| Target "95% accuracy" | **Not used as the yardstick**: reported, then replaced with AUC and rupees | See section 6 |
| Hold vs call | **Call, never hold** | A hold saves at most Rs 23k a quarter even if a lost sale cost nothing. A call nets about Rs 38k and loses no orders. |
| Cost of a return | **Rs 1,150** (policy §4, Finance) | At Ritu's Rs 600 the call line moves to 21.4% and we would call fewer orders (shown in the evidence) |
| Who to call | Return probability of at least **11.2%** = 45 / (0.35 × 1,150) | Break-even point for a call. That's about a third of orders, reaching about 69% of returns. |
| Shield members | **Included in calls** (friendly confirmation), **never held** | 42% of the call list. Leaving them out cuts the saving from Rs 38k to Rs 15k. Final say: Ritu and Meenal. |
| `pickup_scheduled_at`, `last_service_event_type` | **Dropped** | Written after a return is raised; empty in the dispatch file |
| Partner-feed duplicates | **Deduplicated**, keeping the CRM row (651 rows) | Same order twice, labels never disagree |
| `order_value_inr` | **Not used**; recomputed from list price | All October 2025 values are exactly 100× (paise from the new gateway) |
| Pincode `000000` | Treated as "no address captured" | A walk-in default, not a place. Kept as a warning, not an input. |
| UTC/IST mix (policy §9) | No action needed | Only affects the legacy event columns, which are dropped |
| `INSTALL_BOOKED` in the test file | Ignored | Never appears in training data |
| LLM inside the product | **None** | No per-order bill; the reasons come from the model |
| Client data in the repo | Only `products.csv` and `sample_submission.csv` are committed. `train.csv`, `test_unlabelled.csv` and `customers.csv` are git-ignored. | Policy §10: no customer or operational data in public repositories. The brief only requires `predictions.csv`. |

## 8. Layout

```
app/main.py               FastAPI: POST /api/score, GET /api/meta, GET /api/sample, GET /
app/scorer.py             pure-Python scorer + reasons + data checks (reads model.json)
app/static/index.html     the screen
model/features.py         feature building (dispatch-time fields only)
model/train.py            clean -> time-split validation -> backtest -> rupee table -> final fit -> predictions.csv
scripts/evidence.py       evidence/EVIDENCE.md + gain chart
scripts/try_random_forest.py, scripts/try_voting.py   side experiments (discarded, kept for the record)
scripts/eda.py            first look at the data
```
