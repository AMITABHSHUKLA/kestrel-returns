# Submission form: Kestrel Home Returns Risk (Variant A)

> The data pack did not include a form template, so this answers every question in the brief and in the email thread.

## Submitter
- **Name:** Amitabh Shukla
- **Repository:** https://github.com/AMITABHSHUKLA/kestrel-returns
- **Screen recording (3 min):** _link to be added after upload_ (script: [`RECORDING_SCRIPT.md`](RECORDING_SCRIPT.md))

---

## Part A: questions in the brief

### 1. Predictions: "What do you expect it to score, and why?"
- **File:** `predictions.csv` in the repository root. 2,096 rows, one per `order_id` in `test_unlabelled.csv`, in the same order as `sample_submission.csv`. `score` is the calibrated probability that the order is returned (higher = more likely).
- **Expected AUC: about 0.78 (likely range 0.77–0.79).** The same recipe scored 0.770, 0.777 and 0.787 on three consecutive held-out quarters (Oct–Dec 2025, Jan–Mar 2026, Apr–Jun 2026), each trained only on earlier data. The test file is the next quarter (Jul–Sep 2026), and there was no downward drift.
- **Expected average precision: about 0.40** (base rate about 0.115). **Expected Brier score: about 0.085.** Predicted and actual return rates match within about 2 points in every decile.
- **If scored on accuracy:** about 89–90% at a 0.5 cut-off, against 88.5% for "predict no return for everything". 95% is not reachable with what the warehouse knows at dispatch.
- **Why not higher:** the strongest signals in the export (`pickup_scheduled_at`, `REVERSE_PICKUP`) are recorded after the return happens and are empty at dispatch, so they are excluded. Any score above about 0.85 AUC on this test would surprise me.

### 2. Working service: "One endpoint, the reasons a Kestrel employee would read, one screen, starts from the README without a paid key"
- Start: `pip install -r requirements.txt`, then `uvicorn app.main:app --port 8000`, then open http://localhost:8000.
- **Endpoint:** `POST /api/score` takes one order as JSON. It returns:
  - the return probability;
  - **CALL** or **SHIP**;
  - the expected rupee saving from a call;
  - plain-English reasons, for example "Customer has returned 2 of 3 earlier orders; customers like this return 41% of the time";
  - data warnings (paise bug, missing address, ignored leaky fields).
- **Screen:** served at `/`.
- **No API key, no paid service, no data files needed.** The product uses no model API, so there is nothing to fail without a key.

### 3. "Evidence that it works, and how often it does not"
[`evidence/EVIDENCE.md`](evidence/EVIDENCE.md) covers:
- the time-split holdout and the 3-quarter backtest;
- proof of the leakage;
- a comparison of every model;
- a calibration table and accuracy by segment;
- the worst misses and false alarms;
- a rupee table across thresholds, including call versus hold.

**How often it is wrong, at the recommended threshold:**
- **31% of returns get no call.**
- **75% of calls go to orders that would not have come back.** That's fine for a Rs 45 call, and not acceptable for a hold.
- It is weakest on robot vacuums (AUC about 0.72) and water purifiers (about 0.74).

### 4. Memo to Ritu: "The decision, the number, the rupees, what to do next week"
[`MEMO.md`](MEMO.md):
- **Decision:** call, don't hold.
- **Number:** forget 95% accuracy. Calling the riskiest third of orders reaches 69% of returns.
- **Rupees:** about Rs 38k net per quarter at the export's volume. That's about 13% of return cost, about Rs 18 per order shipped.
- **Next week:**
  1. Start the calls, keeping a random half of flagged orders uncalled as a control.
  2. Agree the Shield script.
  3. Fix 3 data issues.
  4. Change the board metric.

### 5. Screen recording: "What you tried, what you changed, what you threw away"
The script is [`RECORDING_SCRIPT.md`](RECORDING_SCRIPT.md). The full list is in README section 4.

### 6. AI tools: "What you used, what it cost, what you discarded"
- **Used:** an AI coding assistant to help explore the data, write the training, service and evidence code, and draft the documents. Every result was checked against the data, and every decision was made and reviewed by me.
- **Cost:** covered by an existing flat monthly subscription. **No extra or pay-per-use charges for this project (Rs 0 incremental).** No metered API keys were used.
- **Inside the product: none, on purpose.** The product's per-order running cost is **Rs 0** (Farhan's condition). An LLM was considered for writing the reasons and discarded: the reasons come directly from the model and from historical return rates, so they are exact, free and always available.
- **Discarded:**
  - the first all-columns model (leakage);
  - gradient boosting and the blend;
  - a random forest tuned with GridSearchCV over 36 settings (AUC 0.765 against 0.787);
  - majority voting across all three models (hard and soft voting both saved less than logistic regression alone);
  - 14 extra inputs;
  - the "flag and hold" design;
  - a pickled model.

### 7. "If something is unclear: decide, write it down, explain"
See README section 7 ("Decisions, and why"). Summary:
- return cost of **Rs 1,150**;
- a call threshold of **11.2%**;
- **never hold**;
- Shield members are **called, not held**;
- leaky columns, duplicates and corrupted order values removed;
- customer and order data kept out of the repository (policy §10).

---

## Part B: answers to everyone in the email thread

| Who | What they said or asked | Answer |
|---|---|---|
| **Ritu** | "Tells us before we ship which orders will come back, at 95% accuracy" | Not reachable. Flagging nothing is already 88.5% accurate; the best possible is about 89.6%. What it can do is rank: calling the riskiest third of orders reaches 69% of returns. |
| **Ritu** | "We'll hold dispatch on anything it flags" | Don't hold, call. A hold cancels about 12% of held orders, mostly good ones, and saves at most Rs 23k a quarter even if a lost sale cost nothing. A call nets about Rs 38k and loses no orders. |
| **Ritu** | "Each return costs about Rs 600" | We use the policy and Finance figure of **Rs 1,150**. At Rs 600 the business case looks half as big as it is. |
| **Farhan** | "Show what a hold costs against what it saves" | README section 4 row 12, and the evidence section 5 table: holding loses money once a lost sale's margin is above **Rs 388**. |
| **Farhan** | "No model bill that scales per order" | **Rs 0 per order.** The model is a JSON file of coefficients scored in pure Python. No paid API. |
| **Meenal** | "Most returns are Shield customers; don't hold their orders" | Confirmed by the data: Shield members return 19% versus 9%, and are 42% of the call list. We **never hold**. We recommend a friendly confirmation call. Excluding them cuts the saving from Rs 38k to Rs 15k, so Ritu and Meenal should decide. |
| **Meenal** | "The confirmation calls from the spring pilot seemed to work" | That pilot is the basis of the recommendation (35% of returns prevented). Because it was small, next week's rollout keeps a random control half to measure the real effect. |
| **Tanmay** | "Partner orders appear twice" | 651 duplicates removed, keeping the CRM row; the labels never disagreed. |
| **Tanmay** | "October order values went through the new gateway, not checked" | All October 2025 values are exactly 100× (stored in paise). Not used; value is recomputed from list price. The service warns when it sees this. |
| **Tanmay** | "Walk-in orders get the default pincode" | `000000` is treated as "no address captured". It's shown as a warning and is not used as a location. |
| **Tanmay** | "Service and pickup columns are as of export day" | That makes them leakage: filled only after a return is raised, and empty in the dispatch snapshot. Both are dropped. |

---

## Part C: why logistic regression, and why AUC instead of accuracy
These are covered in full in README sections 5 and 6. In short:
- **Logistic regression won on unseen months.** AUC 0.787 against 0.765 for a tuned random forest, 0.753 for gradient boosting, and 0.733–0.781 for blends and votes. It saved the most money (Rs 37.9k against Rs 33.7k–35.8k), had the best-calibrated probabilities, explains each prediction, and costs nothing to run.
- **AUC, not accuracy.** With 11.4% returns, accuracy rewards doing nothing (88.5% for "ship everything", Rs 0 saved). It treats a Rs 1,150 missed return the same as a Rs 45 extra call, and it depends on an arbitrary cut-off. AUC measures how well the model ranks risky orders above safe ones, which is exactly what the call list needs. Rupees then set the cut-off.
