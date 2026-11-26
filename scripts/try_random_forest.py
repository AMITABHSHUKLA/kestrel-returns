"""Side experiment: random forest tuned with GridSearchCV (time-ordered folds), same Apr-Jun 2026 holdout.
Run: python -m scripts.try_random_forest   -> evidence/random_forest_trial.json"""
import json
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

import model.train as T
from model.features import CAT, NUM, build, clean_orders

ROOT = Path(__file__).resolve().parents[1]
tr, te, cu, pr = T.load()
tr = clean_orders(tr)
X = build(tr, cu, pr).sort_values("order_placed_at").reset_index(drop=True)
y = X.returned.values
t = pd.to_datetime(X.order_placed_at)
a, b = (t < "2026-04-01").values, (t >= "2026-04-01").values

pipe = Pipeline([("pre", ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore"), CAT),
                                            ("num", "passthrough", NUM)])),
                 ("rf", RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=0))])
grid = {"rf__max_depth": [6, 10, None], "rf__min_samples_leaf": [10, 30, 80],
        "rf__max_features": ["sqrt", 0.5], "rf__class_weight": [None, "balanced_subsample"]}
gs = GridSearchCV(pipe, grid, scoring="roc_auc", cv=TimeSeriesSplit(n_splits=4), n_jobs=1)
gs.fit(X[a], y[a])

p_rf = gs.best_estimator_.predict_proba(X[b])[:, 1]
p_lr = T.make_lr().fit(X[a], y[a]).predict_proba(X[b])[:, 1]
yb = y[b]
res = {
    "grid_size": len(gs.cv_results_["params"]), "cv": "TimeSeriesSplit(4) inside Apr-2025..Mar-2026",
    "best_params": gs.best_params_, "best_cv_auc": round(gs.best_score_, 4),
    "holdout_Apr_Jun_2026": {
        "random_forest": {"auc": round(roc_auc_score(yb, p_rf), 4), "pr_auc": round(average_precision_score(yb, p_rf), 4),
                          "brier": round(brier_score_loss(yb, p_rf), 4)},
        "logistic_chosen": {"auc": round(roc_auc_score(yb, p_lr), 4), "pr_auc": round(average_precision_score(yb, p_lr), 4),
                            "brier": round(brier_score_loss(yb, p_lr), 4)},
        "rf_lr_blend": {"auc": round(roc_auc_score(yb, 0.5 * p_rf + 0.5 * p_lr), 4)},
    },
    "call_net_saving_inr_at_11.2pct": {
        "random_forest": T.rupees(yb, p_rf, T.CALL_THRESHOLD)["call_net_saving_inr"],
        "logistic_chosen": T.rupees(yb, p_lr, T.CALL_THRESHOLD)["call_net_saving_inr"],
    },
}
(ROOT / "evidence" / "random_forest_trial.json").write_text(json.dumps(res, indent=2, default=str))
print(json.dumps(res, indent=2, default=str))
