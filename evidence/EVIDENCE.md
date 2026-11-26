# Evidence: does it work, and how often does it not?

All numbers come from `python -m model.train` and `python -m scripts.evidence`, which write `evidence/metrics.json` and this file.

## 1. How it was tested
- **Time split, not a random split.** Trained on Apr 2025 to Mar 2026 (2025-04-01..2026-03-31 (8378)). Tested on Apr to Jun 2026 (2026-04-01..2026-06-30 (2126)), which the model never saw. This copies the real situation: the test file is the next three months (Jul to Sep 2026).
- **Rolling backtest.** The same recipe was re-run three times, each time predicting the following 3-month window from everything before it.
- **Cleaned first.** 651 partner-feed duplicate rows removed (same order twice; the labels never disagreed). Base return rate after cleaning: **11.4%**.

## 2. The leak we refused
| Signal in the export | Return rate when present | Available at dispatch? |
|---|---|---|
| `pickup_scheduled_at` filled | 92% | No. Test file: 0 rows filled |
| `last_service_event_type = REVERSE_PICKUP` | 100% | No. Test only has {'NONE': 1553, 'INSTALL_BOOKED': 543} |

A model using these columns would look about 98% accurate here and be useless in the warehouse. Both columns are written *after* the customer asks for a return (policy §7), pulled "as of export day" (Tanmay).

## 3. How good is the ranking (holdout Apr to Jun 2026)
| Model | AUC | PR-AUC | Brier |
|---|---|---|---|
| **Logistic regression, 11 inputs (chosen)** | **0.7871** | 0.4183 | 0.0845 |
| Gradient boosting (thrown away) | 0.7528 | 0.3548 | 0.0895 |
| 50/50 blend (thrown away) | 0.7759 | 0.399 | 0.086 |
| Random forest, GridSearchCV over 36 settings with time-ordered folds (thrown away) | 0.7645 | 0.3713 | 0.0881 |
| Majority voting of logistic + boosting + forest: hard vote @0.5 (2 of 3) (thrown away; Rs 8,710/quarter) | 0.5853 | | |
| Majority voting of logistic + boosting + forest: hard vote @11.2% (2 of 3) (thrown away; Rs 35,812/quarter) | 0.7331 | | |
| Majority voting of logistic + boosting + forest: soft vote (average prob) @11.2% (thrown away; Rs 35,498/quarter) | 0.7764 | | |
| Rule "prior return OR cash-on-delivery" | 0.6547 | | |

Backtest (same recipe, earlier windows):

| test_window   |    n |   base_rate |    auc |   call_net_saving_inr |
|:--------------|-----:|------------:|-------:|----------------------:|
| 2025-10-01+3m | 2082 |       0.108 | 0.7697 |                 32918 |
| 2026-01-01+3m | 2126 |       0.116 | 0.7773 |                 36740 |
| 2026-04-01+3m | 2126 |       0.115 | 0.7871 |                 37872 |

**Expected score on the hidden outcomes: AUC about 0.77 to 0.79.** That is the range across the three backtests, with no trend downward.

![gain chart](gain_chart.png)

## 4. Why "95% accuracy" is not the target
- Shipping everything and flagging nothing is already **88.5% accurate** on the holdout.
- The best accuracy this model reaches at *any* threshold is **89.6%**, and only by flagging almost nothing.
- Most of what drives a return (buyer's remorse, the wrong model chosen, a delivery issue) happens after dispatch and is not in the data. 95% would need information the warehouse does not have.
- So the rule below is chosen on **rupees**, not accuracy.

## 5. Rupees (holdout quarter, 2126 orders, 245 returns = Rs 281,750 of return cost)
Costs used (ops policy v4.1): return Rs 1,150; call Rs 45, prevents 35% of returns on called orders; 24h hold leads to 12% cancellation.
A call pays for itself when the chance of return exceeds 45 / (0.35 x 1,150) = **11.2%**.

|   threshold |   flagged |   flagged_pct |   returns_caught |   recall |   precision |   accuracy |   call_net_saving_inr |   hold_saving_if_zero_margin_inr |   hold_good_orders_lost |
|------------:|----------:|--------------:|-----------------:|---------:|------------:|-----------:|----------------------:|---------------------------------:|------------------------:|
|      0.05   |      1342 |          63.1 |              225 |    0.918 |       0.168 |     0.4652 |                 30172 |                            31050 |                   134   |
|      0.08   |       949 |          44.6 |              196 |    0.8   |       0.207 |     0.6228 |                 36185 |                            27048 |                    90.4 |
|      0.1118 |       670 |          31.5 |              169 |    0.69  |       0.252 |     0.7286 |                 37872 |                            23322 |                    60.1 |
|      0.15   |       479 |          22.5 |              142 |    0.58  |       0.296 |     0.793  |                 35600 |                            19596 |                    40.4 |
|      0.2    |       319 |          15   |              112 |    0.457 |       0.351 |     0.8401 |                 30725 |                            15456 |                    24.8 |
|      0.3    |       177 |           8.3 |               84 |    0.343 |       0.475 |     0.8805 |                 25845 |                            11592 |                    11.2 |
|      0.5    |        53 |           2.5 |               35 |    0.143 |       0.66  |     0.8928 |                 11702 |                             4830 |                     2.2 |
|      0.7    |        17 |           0.8 |               15 |    0.061 |       0.882 |     0.8909 |                  5272 |                             2070 |                     0.2 |

Holding at the same 11.2% line would, **even if a lost sale cost nothing**, save at most Rs 23,322. Against that, about 60 good orders per quarter would be cancelled. Holding loses money as soon as the margin on a lost order exceeds **Rs 388**, and the average order is about Rs 9,000. **A call beats a hold at every threshold.**

Scenarios (holdout quarter):

| Scenario | Orders called | Returns on called orders | Net saving Rs |
|---|---|---|---|
| Call everyone above 11.2% (recommended) | 670 | 169 | 37,872 |
| Same, but never call Shield members | 388 | 81 | 15,142 |
| Ritu's Rs 600 cost -> call above 21.4% | 286 | 103 | 28,588 |
| Call every order | 2126 | 245 | 2,942 |

The Shield share of the call list is 42%. Shield members return at about twice the normal rate because returns are free for them. Leaving them out of the calls cuts the saving to Rs 15,142. That choice belongs to Ritu and Meenal. We default to a friendly confirmation call, and never a hold.

## 6. How often it is wrong (at the recommended 11.2% line, holdout)
- It reaches **69%** of returns (169 of 245). **31% of returns get no call**, because they look like ordinary orders.
- **75% of calls go to orders that would not have come back** (501 of 670). That is acceptable only because a call costs Rs 45 and does no harm. It would NOT be acceptable for a hold.
- The probabilities are honest (calibration by decile):

|   decile |   n |   predicted |   actual |
|---------:|----:|------------:|---------:|
|        1 | 213 |       0.015 |    0.009 |
|        2 | 213 |       0.026 |    0.038 |
|        3 | 212 |       0.037 |    0.024 |
|        4 | 213 |       0.048 |    0.042 |
|        5 | 212 |       0.062 |    0.075 |
|        6 | 213 |       0.08  |    0.094 |
|        7 | 212 |       0.103 |    0.094 |
|        8 | 213 |       0.138 |    0.141 |
|        9 | 212 |       0.202 |    0.184 |
|       10 | 213 |       0.427 |    0.451 |

- By segment (AUC): weakest on Robot Vacuum (about 0.72) and Water Purifier (about 0.74). Those returns look the least like the others.

| segment                      |    n |   actual |   predicted |   auc |
|:-----------------------------|-----:|---------:|------------:|------:|
| family=Air Fryer             |  300 |    0.107 |       0.131 | 0.866 |
| family=Ceiling Fan           |  320 |    0.072 |       0.067 | 0.81  |
| family=Induction Cooktop     |  284 |    0.106 |       0.081 | 0.809 |
| family=Mixer Grinder         |  301 |    0.076 |       0.071 | 0.769 |
| family=Robot Vacuum          |  336 |    0.182 |       0.189 | 0.715 |
| family=Room Heater           |  316 |    0.133 |       0.114 | 0.771 |
| family=Water Purifier        |  269 |    0.126 |       0.137 | 0.742 |
| payment_mode=cod             |  655 |    0.198 |       0.186 | 0.762 |
| payment_mode=emi             |  268 |    0.112 |       0.091 | 0.762 |
| payment_mode=prepaid_card    |  442 |    0.081 |       0.086 | 0.762 |
| payment_mode=prepaid_upi     |  761 |    0.064 |       0.076 | 0.748 |
| sales_channel=app            |  706 |    0.12  |       0.108 | 0.758 |
| sales_channel=marketplace    |  569 |    0.128 |       0.137 | 0.792 |
| sales_channel=partner_outlet |  269 |    0.097 |       0.092 | 0.787 |
| sales_channel=web            |  582 |    0.105 |       0.107 | 0.817 |
| shield=0                     | 1648 |    0.089 |       0.093 | 0.765 |
| shield=1                     |  478 |    0.205 |       0.184 | 0.769 |

Lowest-scored orders that **did** come back (the misses):

| family            | payment_mode   | sales_channel   |   discount_pct |   customer_prior_returns |   shield |     p |
|:------------------|:---------------|:----------------|---------------:|-------------------------:|---------:|------:|
| Ceiling Fan       | emi            | web             |              1 |                        0 |        0 | 0.013 |
| Mixer Grinder     | emi            | partner_outlet  |              6 |                        0 |        0 | 0.018 |
| Induction Cooktop | prepaid_card   | app             |             11 |                        0 |        0 | 0.021 |
| Room Heater       | prepaid_upi    | partner_outlet  |             15 |                        0 |        0 | 0.022 |
| Water Purifier    | prepaid_upi    | app             |              5 |                        0 |        0 | 0.022 |
| Induction Cooktop | prepaid_upi    | partner_outlet  |             18 |                        0 |        0 | 0.022 |
| Room Heater       | prepaid_upi    | app             |              9 |                        0 |        0 | 0.027 |
| Induction Cooktop | emi            | app             |             10 |                        0 |        0 | 0.028 |

Highest-scored orders that did **not** come back:

| family         | payment_mode   | sales_channel   |   discount_pct |   customer_prior_returns |   shield |     p |
|:---------------|:---------------|:----------------|---------------:|-------------------------:|---------:|------:|
| Robot Vacuum   | cod            | marketplace     |              8 |                        2 |        0 | 0.707 |
| Air Fryer      | prepaid_upi    | app             |              6 |                        4 |        0 | 0.702 |
| Robot Vacuum   | cod            | marketplace     |             16 |                        1 |        1 | 0.696 |
| Water Purifier | cod            | marketplace     |              5 |                        1 |        1 | 0.663 |
| Air Fryer      | cod            | app             |             21 |                        0 |        1 | 0.62  |
| Robot Vacuum   | prepaid_upi    | marketplace     |             15 |                        2 |        0 | 0.562 |
| Robot Vacuum   | cod            | app             |              9 |                        1 |        0 | 0.554 |
| Water Purifier | prepaid_card   | app             |             10 |                        1 |        0 | 0.55  |

## 7. Known limits
- The 35% call effect comes from a small spring pilot (policy §7). It is the most uncertain number in the whole case, so we recommend measuring it with a control group (see the memo).
- The cost of a cancelled sale (margin) is not in the pack, so holds are judged at the best case of zero margin.
- The pickup timestamps mix IST and UTC (policy §9). This does not matter here, because the model never uses those columns.
- `INSTALL_BOOKED` appears only in the test snapshot and never in the training data. It is ignored.
