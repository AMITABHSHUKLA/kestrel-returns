# Memo: returns before dispatch

**To:** Ritu Deshpande, Head of D2C Operations  
**Cc:** Farhan Sheikh, Meenal Joshi, Tanmay Kulkarni  
**Re:** What to do about returns, starting next week

## The decision
**Call, don't hold.** Every morning the warehouse gets a list of the day's riskiest orders, about 1 in 3. Each one gets a Rs 45 confirmation call before it ships: right model, right address, still wanted. Nothing is held.

Holding looks safer, but it isn't. About 12% of held orders get cancelled, and most of those are good orders. On last quarter's data, holding the same orders would have saved at most Rs 23,000, and only if a lost sale cost us nothing. Once a lost order costs us more than about Rs 390 in margin, holding loses money. A call saves more and loses no sales.

## The number
**95% accuracy is not reachable, and it is the wrong goal.** Only about 11 in 100 orders come back. A system that flags nothing is already 88.5% "accurate" and saves nothing. The best any version of this model reaches is about 90%. Most returns are caused by things that happen after dispatch.

What the model *can* do is rank orders. **Calling the riskiest third of orders reaches 69% of the orders that would come back.** We tested this on three months it had never seen, and checked it on two earlier quarters as well. The results were steady each time.

The number I suggest for the board: **"cost of returns, down X% per quarter"**, measured in rupees.

## The rupees
We use the policy figure of **Rs 1,150 per return**, which is also Farhan's figure. At Rs 600, returns would look half as expensive as they are.

| Per quarter, at the order volume in this export (about 2,100 orders) | |
|---|---|
| Returns today | about 245, costing **Rs 2.8 lakh** |
| Calls made | about 670 (about 8 a day), costing Rs 30,000 |
| Returns prevented (35% of the returns we call) | about 59, saving Rs 68,000 |
| **Net saving** | **about Rs 38,000 a quarter, about 13% of return cost** |
| Holding the same orders instead | at most Rs 23,000, minus about 60 lost good orders |

The saving grows in line with order volume: about **Rs 18 per order shipped**. The system has **no per-order software bill**. It runs on any laptop or server, with no paid AI service.

**Shield members:** they make up 42% of the call list, because returns are free for them and they return twice as often. If we stop calling them, the saving falls from Rs 38,000 to Rs 15,000. My advice is to call them with a friendly "just confirming your order" script and never hold them. This is your call, with Meenal.

## What to do next week
1. **Stop the hold plan.** Start the daily call list using the outsourced calling team (about 8 calls a day at this volume).
2. **Prove it with a fair test.** For four weeks, call a random half of the flagged orders and leave the other half alone. The 35% figure comes from a small spring pilot, and it is the biggest uncertainty in these numbers. After four weeks we will know the real saving.
3. **Agree the Shield script** with Meenal before the first call goes out.
4. **Ask Tanmay to fix three data issues:** October order values stored 100× too high by the new gateway; partner orders appearing twice; and service events being overwritten instead of time-stamped.
5. **Update the board number** from "95% accuracy" to "rupees of return cost saved".
