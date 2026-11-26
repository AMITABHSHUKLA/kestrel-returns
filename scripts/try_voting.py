"""Side experiment: majority voting across logistic, gradient boosting and random forest, same Apr-Jun 2026 holdout.
Run: python -m scripts.try_voting   -> evidence/voting_trial.json"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

import model.train as T
from model.features import CAT, NUM, build, clean_orders

ROOT = Path(__file__).resolve().parents[1]
tr, te, cu, pr = T.load()
tr = clean_orders(tr)
X = build(tr, cu, pr); y = X.returned.values
t = pd.to_datetime(X.order_placed_at); a, b = (t < "2026-04-01").values, (t >= "2026-04-01").values
yb = y[b]

rf = Pipeline([("pre", ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore"), CAT), ("num", "passthrough", NUM)])),
               ("rf", RandomForestClassifier(n_estimators=300, max_depth=6, max_features=0.5, min_samples_leaf=10,
                                             n_jobs=-1, random_state=0))])  # best params from try_random_forest
P = {"logistic": T.make_lr().fit(X[a], y[a]).predict_proba(X[b])[:, 1],
     "gbm": T.make_gbm().fit(X[a], y[a]).predict_proba(X[b])[:, 1],
     "random_forest": rf.fit(X[a], y[a]).predict_proba(X[b])[:, 1]}
thr = T.CALL_THRESHOLD


def summary(score, flag):
    r = T.rupees(yb, flag.astype(float), 0.5)  # flag already decided
    return {"auc": round(roc_auc_score(yb, score), 4) if len(np.unique(score)) > 1 else None,
            "distinct_scores": int(len(np.unique(score))), "orders_flagged": r["flagged"],
            "returns_caught": r["returns_caught"], "accuracy": r["accuracy"], "call_net_saving_inr": r["call_net_saving_inr"]}


res = {}
for k, p in P.items():
    res[f"{k} alone"] = summary(p, p >= thr)
# hard majority vote, each model votes "return" at 0.5 (the default .predict())
v50 = sum((p >= 0.5).astype(int) for p in P.values())
res["hard vote @0.5 (2 of 3)"] = summary(v50 / 3, v50 >= 2)
# hard majority vote, each model votes "return" at the rupee threshold 11.2%
vt = sum((p >= thr).astype(int) for p in P.values())
res["hard vote @11.2% (2 of 3)"] = summary(vt / 3, vt >= 2)
# soft vote = average of probabilities
soft = np.mean(list(P.values()), axis=0)
res["soft vote (average prob) @11.2%"] = summary(soft, soft >= thr)
res["always ship"] = {"accuracy": round(float(1 - yb.mean()), 4)}

(ROOT / "evidence" / "voting_trial.json").write_text(json.dumps(res, indent=2))
print(pd.DataFrame(res).T.to_string())
