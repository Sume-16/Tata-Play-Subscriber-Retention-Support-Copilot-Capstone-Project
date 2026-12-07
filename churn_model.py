import json
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_score, recall_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

# Settings
AS_OF = pd.Timestamp("2026-03-31")
MISS_COST = 1200      # missed churner (false negative)
OFFER_COST = 300      # needless offer (false positive)

NUM_COLS = ["tenure_months", "age", "add_on_count", "monthly_recharge_inr",
            "hours_watched_per_week", "hd_hours_per_week", "sports_hours_per_week",
            "channels_watched", "support_calls_90d",
            "n_success_6m", "n_failed_6m", "recency_days"]
CAT_COLS = ["city", "plan_id", "payment_mode", "auto_renew"]
FEATURES = NUM_COLS + CAT_COLS
LEAK_COLS = ["next_cycle_recharge_inr", "closure_request_logged"]  # known only after churn

os.makedirs("outputs", exist_ok=True)
lines = []


def log(text=""):
    """Print a line and keep it for outputs/part_b_output.txt."""
    print(text)
    lines.append(str(text))


def make_preprocessor(num_cols, cat_cols):
    """Numbers: median fill + scale. Categories: most-frequent fill + one-hot."""
    numeric = Pipeline([("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler())])
    categorical = Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                            ("onehot", OneHotEncoder(handle_unknown="ignore"))])
    return ColumnTransformer([("num", numeric, num_cols), ("cat", categorical, cat_cols)])


def make_pipeline(model):
    """Preprocessing + model in one pipeline, so preprocessing only learns from training rows."""
    return Pipeline([("prep", make_preprocessor(NUM_COLS, CAT_COLS)), ("model", model)])


def evaluate(y_true, y_pred):
    """Confusion counts, churn-class metrics and business cost."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {"tn": tn, "fp": fp, "fn": fn, "tp": tp,
            "accuracy": accuracy_score(y_true, y_pred),
            "precision": precision_score(y_true, y_pred, zero_division=0),
            "recall": recall_score(y_true, y_pred, zero_division=0),
            "f1": f1_score(y_true, y_pred, zero_division=0),
            "cost": MISS_COST * fn + OFFER_COST * fp}


# Task 1: class balance
log("TASK 1 - Class balance")
subs = pd.read_csv("data/clean/subscribers.csv")
n_churn = subs["churned"].sum()
log(f"Churned: {n_churn} of {len(subs)} = {n_churn / len(subs):.2%}")

# Task 2a: recharge features
log("\nTASK 2a - Recharge features as of 2026-03-31")
rc = pd.read_csv("data/clean/recharges.csv", parse_dates=["recharge_date"])
rc = rc[rc["recharge_date"] <= AS_OF]
success = rc[rc["status"] == "success"]
failed = rc[rc["status"] == "failed"]

feats = pd.DataFrame({
    "n_success_6m": success.groupby("subscriber_id").size(),
    "n_failed_6m": failed.groupby("subscriber_id").size(),
    "recency_days": (AS_OF - success.groupby("subscriber_id")["recharge_date"].max()).dt.days,
})
data = subs.merge(feats, left_on="subscriber_id", right_index=True, how="left")
data[["n_success_6m", "n_failed_6m"]] = data[["n_success_6m", "n_failed_6m"]].fillna(0).astype(int)

data = data.set_index("subscriber_id")

log(f"Rows: {len(data)}, recency_days missing: {data['recency_days'].isna().sum()}")

# Task 2b: train / validation / test split
log("\nTASK 2b - Split")
y = data["churned"]
rest, test, y_rest, y_test = train_test_split(data, y, test_size=0.2, stratify=y, random_state=42)
train, val, y_train, y_val = train_test_split(rest, y_rest, test_size=0.25, stratify=y_rest, random_state=42)
for name, yy in [("train", y_train), ("validation", y_val), ("test", y_test)]:
    log(f"{name:<11} rows = {len(yy)}, churners = {yy.sum()}")

X_train, X_val, X_test = train[FEATURES], val[FEATURES], test[FEATURES]

# Task 2c: leakage experiment
log("\nTASK 2c - Leakage experiment (random forest, validation)")
leaky = Pipeline([
    ("prep", make_preprocessor(NUM_COLS + ["next_cycle_recharge_inr"],
                               CAT_COLS + ["closure_request_logged"])),
    ("model", RandomForestClassifier(n_estimators=100, random_state=42))])
leaky.fit(train[FEATURES + LEAK_COLS], y_train)
r = evaluate(y_val, leaky.predict(val[FEATURES + LEAK_COLS]))
log(f"With leakage:    accuracy {r['accuracy']:.3f}, F1 {r['f1']:.3f}")

clean = make_pipeline(RandomForestClassifier(n_estimators=100, random_state=42)).fit(X_train, y_train)
r = evaluate(y_val, clean.predict(X_val))
log(f"Without leakage: accuracy {r['accuracy']:.3f}, F1 {r['f1']:.3f}")

# Task 3: preprocessing (fit on train only)
log("\nTASK 3 - Preprocessing")
prep = make_preprocessor(NUM_COLS, CAT_COLS)
Xt_train = prep.fit_transform(X_train)
Xt_val = prep.transform(X_val)
num_steps = prep.named_transformers_["num"].named_steps

log(f"Output columns: {Xt_train.shape[1]}")
log(f"Median age (imputer): {num_steps['imputer'].statistics_[NUM_COLS.index('age')]:.1f}")
log(f"Mean tenure (scaler, train): {num_steps['scaler'].mean_[NUM_COLS.index('tenure_months')]:.2f}")
log(f"Mean tenure (all data): {data['tenure_months'].mean():.2f}")
assert not np.isnan(Xt_train).any() and not np.isnan(Xt_val).any()
log("No missing values after transform: True")

# Task 4: baselines and overfitting
log("\nTASK 4 - Baselines (validation)")
# majority-class baseline: most subscribers stay, so predict 0 ("stays") for everyone
r = evaluate(y_val, np.zeros(len(y_val), dtype=int))
log(f"Majority baseline (always 'stays'): accuracy {r['accuracy']:.3f}, F1 {r['f1']:.3f}")

lr = make_pipeline(LogisticRegression(max_iter=1000)).fit(X_train, y_train)
r = evaluate(y_val, lr.predict(X_val))
log(f"Logistic regression: accuracy {r['accuracy']:.3f}, precision {r['precision']:.3f}, "
    f"recall {r['recall']:.3f}, F1 {r['f1']:.3f}")

for name, model in [("Decision tree", DecisionTreeClassifier(random_state=42)),
                    ("Random forest", RandomForestClassifier(n_estimators=100, random_state=42))]:
    p = make_pipeline(model).fit(X_train, y_train)
    log(f"{name}: train accuracy {accuracy_score(y_train, p.predict(X_train)):.3f}, "
        f"validation F1 {f1_score(y_val, p.predict(X_val)):.3f}")

log("\nmax_depth  train_acc  val_F1")
for depth in range(1, 11):
    p = make_pipeline(DecisionTreeClassifier(max_depth=depth, random_state=42)).fit(X_train, y_train)
    log(f"{depth:>9}  {accuracy_score(y_train, p.predict(X_train)):>9.3f}  "
        f"{f1_score(y_val, p.predict(X_val)):>6.3f}")

# Task 5: grid search with cross-validation
log("\nTASK 5 - Grid search (5-fold CV, training rows only)")
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

lr_search = GridSearchCV(make_pipeline(LogisticRegression(max_iter=1000)),
                         {"model__C": [0.01, 0.1, 1, 10, 100]}, scoring="f1", cv=cv)
lr_search.fit(X_train, y_train)

rf_grid = {"model__n_estimators": [50, 100, 150],
           "model__max_depth": [3, 4, 5, 6, 8],
           "model__max_features": [3, 4, 5]}
rf_search = GridSearchCV(make_pipeline(RandomForestClassifier(random_state=42)),
                         rf_grid, scoring="f1", cv=cv)
rf_search.fit(X_train, y_train)

for name, search in [("Logistic regression", lr_search), ("Random forest", rf_search)]:
    res = search.cv_results_
    n_comb = len(res["params"])
    i = search.best_index_
    log(f"{name}: {n_comb} combinations x 5 folds = {n_comb * 5} fits")
    log(f"  best {search.best_params_}")
    log(f"  CV F1 {search.best_score_:.3f} (std {res['std_test_score'][i]:.3f})")

log("Logistic regression CV F1 per C:")
for params, mean, std in zip(lr_search.cv_results_["params"], lr_search.cv_results_["mean_test_score"],
                             lr_search.cv_results_["std_test_score"]):
    log(f"  C={params['model__C']:<6} {mean:.3f} (std {std:.3f})")

models = {"Random forest": rf_search.best_estimator_,
          "Logistic regression": lr_search.best_estimator_}

# Task 6a: threshold by cost (validation only)
log("\nTASK 6a - Threshold search (validation)")
thresholds = np.round(np.arange(0.10, 0.91, 0.05), 2)
best = {}
for name, model in models.items():
    proba = model.predict_proba(X_val)[:, 1]
    costs = [evaluate(y_val, (proba >= t).astype(int))["cost"] for t in thresholds]
    t_best = thresholds[int(np.argmin(costs))]          # cheapest (lowest t on a tie)
    log(f"{name} costs: " + ", ".join(f"{t:.2f}={c:,}" for t, c in zip(thresholds, costs)))
    r = evaluate(y_val, (proba >= t_best).astype(int))
    log(f"  -> threshold {t_best:.2f}: cost INR {r['cost']:,}, precision {r['precision']:.3f}, "
        f"recall {r['recall']:.3f}, F1 {r['f1']:.3f}")
    best[name] = (t_best, r["cost"])

# choose the model with the lowest VALIDATION cost (before looking at the test set)
chosen = min(best, key=lambda name: best[name][1])
chosen_model, chosen_t = models[chosen], best[chosen][0]
log(f"Selected: {chosen} at threshold {chosen_t:.2f}")

# Task 6b: test set, used once
log("\nTASK 6b - Test set")
no_action = MISS_COST * y_test.sum()
log(f"No action: INR {no_action:,} | Offer everybody: INR {OFFER_COST * (y_test == 0).sum():,}")
for name, model in models.items():
    t = best[name][0]
    r = evaluate(y_test, (model.predict_proba(X_test)[:, 1] >= t).astype(int))
    log(f"{name} @ {t:.2f}: TN {r['tn']} FP {r['fp']} FN {r['fn']} TP {r['tp']} | "
        f"precision {r['precision']:.3f} recall {r['recall']:.3f} F1 {r['f1']:.3f} | "
        f"cost INR {r['cost']:,} ({r['cost'] / no_action:.0%} of no action)")
    if name == chosen:
        result = r

log(f"Bars for {chosen}:")
log(f"  cost <= INR {0.6 * no_action:,.0f}: {'PASS' if result['cost'] <= 0.6 * no_action else 'FAIL'}")
log(f"  recall >= 0.55: {'PASS' if result['recall'] >= 0.55 else 'FAIL'}")
log(f"  F1 >= 0.50: {'PASS' if result['f1'] >= 0.50 else 'FAIL'}")

# Task 7a: explain
log("\nTASK 7a - Explain")
rf = models["Random forest"]
imp = pd.Series(rf.named_steps["model"].feature_importances_,
                index=rf.named_steps["prep"].get_feature_names_out())
log("Random forest top 5:")
for feat, value in imp.sort_values(ascending=False).head(5).items():
    log(f"  {feat:<30} {value:.3f}")

lrm = models["Logistic regression"]
coef = pd.Series(lrm.named_steps["model"].coef_[0], index=lrm.named_steps["prep"].get_feature_names_out())
log("Logistic regression coefficients (numeric features):")
for col in NUM_COLS:
    log(f"  {col:<30} {coef['num__' + col]:+.3f}")

# Task 7b: save and reload
log("\nTASK 7b - Save and reload")
test_proba = chosen_model.predict_proba(X_test)[:, 1]
joblib.dump(chosen_model, "outputs/churn_model.joblib")
with open("outputs/churn_threshold.json", "w") as f:
    json.dump({"model": chosen, "threshold": float(chosen_t), "features": FEATURES}, f, indent=2)

reloaded = joblib.load("outputs/churn_model.joblib")
same = np.array_equal(reloaded.predict_proba(X_test)[:, 1], test_proba)
log(f"Reloaded model gives identical test predictions: {same}")
assert same

# Task 7c: test scores for Part C
log("\nTASK 7c - Test scores")
scores = pd.DataFrame({"subscriber_id": X_test.index,
                       "churn_probability": test_proba,
                       "churned": y_test.values})
scores.to_csv("outputs/test_scores.csv", index=False)
log(f"outputs/test_scores.csv: {len(scores)} rows")

# Task 7d: order of use
log("\nTASK 7d - Order of use: train (fit + CV) -> validation (compare, threshold, choose) -> test (once)")

with open("outputs/part_b_output.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")
print("\nSaved outputs/part_b_output.txt")