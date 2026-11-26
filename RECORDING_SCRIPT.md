# Screen recording: 3-minute script (no slides; show the screen)

**0:00–0:20 | The ask and the catch.** Open `data/email-thread.txt`. "Ritu wants 95% accuracy and to hold flagged orders. Only 11% of orders come back, so flagging nothing is already 88.5% accurate. Accuracy rewards doing nothing, so I measured in rupees."

**0:20–1:00 | What I tried.** Open `evidence/EVIDENCE.md`, section 2.
- "My first model used every column. It looked about 98% accurate because `pickup_scheduled_at` and `REVERSE_PICKUP` are written *after* a return is raised. The dispatch file has none of them filled. **Threw it away.**"
- "Tried gradient boosting, logistic regression, and a blend, on a time split: train to March, test April to June, plus two earlier backtests."

**1:00–1:40 | What I changed.**
- "Removed 651 partner-feed duplicates. Found that the October order values are 100× (gateway paise), so I recompute value from list price."
- "Ablation: dropping 14 inputs (SKU, city, pincode, delivery note, hour…) *improved* the model. Final: logistic regression with 11 inputs, AUC 0.79. **Threw away** gradient boosting (0.75), the blend, a random forest tuned with GridSearchCV over 36 settings (0.76), and majority voting across all three. Voting saved less than logistic alone."
- Show the gain chart: "Call the top third of orders, reach 69% of returns."

**1:40–2:20 | The decision in rupees.** Section 5 table.
- "A call costs Rs 45 and stops 35% of returns, so it pays above an 11.2% chance. That nets about Rs 38k a quarter. A hold saves at most Rs 23k even if lost sales cost nothing, and goes negative once margin is above Rs 388. **Threw away the hold.**"
- "Shield members are 42% of the call list. Excluding them drops the saving to Rs 15k. That's Ritu's and Meenal's call."

**2:20–2:50 | It runs.** Run `uvicorn app.main:app`, open localhost:8000, press "Load a random recent order", then "Check this order". Show the verdict, the reasons, and the data warnings. Then enter an order value ×100 and show the paise warning.

**2:50–3:00 | Close.** "No paid API, no per-order bill. Next week: start the calls with a random half as a control, to measure the real 35%."
