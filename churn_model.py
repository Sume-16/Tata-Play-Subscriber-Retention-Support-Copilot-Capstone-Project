# Reads : data/clean/subscribers.csv, data/clean/recharges.csv   (made in Part A)
# Writes: outputs/churn_model.joblib     (selected pipeline, used in Part D)
#         outputs/churn_threshold.json   (alert threshold that goes with the model)
#         outputs/test_scores.csv        (480 test subscribers, used in Part C)
#         outputs/part_b_output.txt      (copy of everything printed below)
import json
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)
from sklearn.model_selection import (GridSearchCV, ParameterGrid,
                                     StratifiedKFold, train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

SUBSCRIBERS_PATH = "data/clean/subscribers.csv"
RECHARGES_PATH = "data/clean/recharges.csv"
OUT_DIR = "outputs"

AS_OF = pd.Timestamp("2026-03-31")   
RANDOM_STATE = 42
COST_MISSED_CHURNER = 1200            
COST_NEEDLESS_OFFER = 300             

TARGET = "churned"
ID_COL = "subscriber_id"
NUM_COLS = ["tenure_months", "age", "add_on_count", "monthly_recharge_inr",
            "hours_watched_per_week", "hd_hours_per_week", "sports_hours_per_week",
            "channels_watched", "support_calls_90d",
            "n_success_6m", "n_failed_6m", "recency_days"]
CAT_COLS = ["city", "plan_id", "payment_mode", "auto_renew"]
LEAK_NUM = ["next_cycle_recharge_inr"]     # only known after the April cycle
LEAK_CAT = ["closure_request_logged"]      # only logged when the subscriber is leaving

THRESHOLDS = np.round(np.arange(0.10, 0.90 + 0.001, 0.05), 2)   # 0.10, 0.15, ..., 0.90

os.makedirs(OUT_DIR, exist_ok=True)
LOG_LINES = []


def log(*parts):
    """Print a line and keep a copy for outputs/part_b_output.txt."""
    line = " ".join(str(p) for p in parts)
    print(line)
    LOG_LINES.append(line)


def heading(title):
    log("")
    log("=" * 72)
    log(title)
    log("=" * 72)


def make_preprocessor(num_cols, cat_cols):
    """Numeric: median impute + scale. Categorical: most-frequent impute + one-hot."""
    numeric = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    return ColumnTransformer(
        [("num", numeric, num_cols), ("cat", categorical, cat_cols)],
        sparse_threshold=0,   # always return a dense array
    )


def churn_metrics(y_true, y_pred):
    """Accuracy plus precision / recall / F1 of the churn class (label 1)."""
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
    }
def cost_of(y_true, y_pred):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return COST_MISSED_CHURNER * fn + COST_NEEDLESS_OFFER * fp, tn, fp, fn, tp


def to_object(df, cols):
    """Make text columns plain object dtype (safe with pandas 3 'str' dtype)."""
    df = df.copy()
    for c in cols:
        df[c] = df[c].astype(object).where(df[c].notna(), np.nan)
    return df


def main():
   
    # TASK 1 - Frame the problem: class balance
   
    heading("TASK 1 - Class balance")
    subs = pd.read_csv(SUBSCRIBERS_PATH)
    n_rows = len(subs)
    n_churn = int(subs[TARGET].sum())
    log(f"Subscribers: {n_rows:,}")
    log(f"Churned (target = 1): {n_churn:,} of {n_rows:,} = {n_churn / n_rows:.2%}")
    log(f"Stayed  (target = 0): {n_rows - n_churn:,} = {(n_rows - n_churn) / n_rows:.2%}")

    
    # TASK 2a - Recharge features as of 2026-03-31
    
    heading("TASK 2a - Recharge features as of 2026-03-31")
    rc = pd.read_csv(RECHARGES_PATH)
    rc["recharge_date"] = pd.to_datetime(rc["recharge_date"], errors="coerce").dt.normalize()
    rc["status"] = rc["status"].astype(str).str.strip().str.lower()
    log(f"Recharge rows in clean file: {len(rc):,}  "
        f"(dates {rc['recharge_date'].min().date()} to {rc['recharge_date'].max().date()})")
    rc = rc[rc["recharge_date"] <= AS_OF]
    log(f"Recharge rows on or before {AS_OF.date()}: {len(rc):,}")

    success = rc[rc["status"] == "success"]
    failed = rc[rc["status"] == "failed"]
    feats = pd.DataFrame({
        "n_success_6m": success.groupby(ID_COL).size(),
        "n_failed_6m": failed.groupby(ID_COL).size(),
        "last_success": success.groupby(ID_COL)["recharge_date"].max(),
    })
    feats["recency_days"] = (AS_OF - feats["last_success"]).dt.days
    feats = feats.drop(columns="last_success").reset_index().rename(columns={"index": ID_COL})

    data = subs.merge(feats, on=ID_COL, how="left")
    data["n_success_6m"] = data["n_success_6m"].fillna(0).astype(int)
    data["n_failed_6m"] = data["n_failed_6m"].fillna(0).astype(int)
    assert len(data) == n_rows, "the join must keep exactly one row per subscriber"
    data = to_object(data, CAT_COLS + LEAK_CAT)
    data = data.set_index(ID_COL)

    log(f"Modelling table: {data.shape[0]:,} rows")
    log(f"recency_days missing (no successful recharge): {data['recency_days'].isna().sum()}")
    log(f"Subscribers with 0 successful recharges: {(data['n_success_6m'] == 0).sum()}")
    log(f"Numeric features ({len(NUM_COLS)}): {NUM_COLS}")
    log(f"Categorical features ({len(CAT_COLS)}): {CAT_COLS}")
    log("Sample rows:")
    log(data[["n_success_6m", "n_failed_6m", "recency_days", TARGET]].head().to_string())

   
    # TASK 2b - Train / validation / test split (60 / 20 / 20)
  
    heading("TASK 2b - Three-way split")
    y = data[TARGET]
    temp, test, y_temp, y_test = train_test_split(
        data, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)
    train, val, y_train, y_val = train_test_split(
        temp, y_temp, test_size=0.25, stratify=y_temp, random_state=RANDOM_STATE)

    for name, part, yy in [("train", train, y_train), ("validation", val, y_val), ("test", test, y_test)]:
        log(f"{name:<11} rows = {len(part):>5,}   churners = {int(yy.sum()):>4}   rate = {yy.mean():.2%}")

    FEATURES = NUM_COLS + CAT_COLS
    X_train, X_val, X_test = train[FEATURES], val[FEATURES], test[FEATURES]

   
    # TASK 2c - Leakage experiment
   
    heading("TASK 2c - Leakage experiment (random forest, validation set)")
    leak_features = NUM_COLS + LEAK_NUM + CAT_COLS + LEAK_CAT
    leaky = Pipeline([
        ("prep", make_preprocessor(NUM_COLS + LEAK_NUM, CAT_COLS + LEAK_CAT)),
        ("model", RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE)),
    ])
    leaky.fit(train[leak_features], y_train)
    m_leak = churn_metrics(y_val, leaky.predict(val[leak_features]))

    clean_rf = Pipeline([
        ("prep", make_preprocessor(NUM_COLS, CAT_COLS)),
        ("model", RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE)),
    ])
    clean_rf.fit(X_train, y_train)
    m_clean = churn_metrics(y_val, clean_rf.predict(X_val))

    log(f"{'Features':<40}{'Accuracy':>10}{'Churn F1':>10}")
    log(f"{'With leakage columns (16 + 2)':<40}{m_leak['accuracy']:>10.3f}{m_leak['f1']:>10.3f}")
    log(f"{'Without leakage columns (16)':<40}{m_clean['accuracy']:>10.3f}{m_clean['f1']:>10.3f}")
    log("Leakage columns are used ONLY in this experiment, never in any later model.")

        # TASK 3 - Preprocess without leakage (fit on training rows only)
  
    heading("TASK 3 - Preprocessing fitted on training rows only")
    preprocessor = make_preprocessor(NUM_COLS, CAT_COLS)
    Xt_train = preprocessor.fit_transform(X_train)
    Xt_val = preprocessor.transform(X_val)

    num_pipe = preprocessor.named_transformers_["num"]
    median_age = num_pipe.named_steps["imputer"].statistics_[NUM_COLS.index("age")]
    scaler_mean_tenure = num_pipe.named_steps["scaler"].mean_[NUM_COLS.index("tenure_months")]
    full_mean_tenure = data["tenure_months"].mean()

    log(f"Output columns after transform: {Xt_train.shape[1]}")
    log(f"Median age learned by the imputer (train only): {median_age:.1f}")
    log(f"Mean tenure_months learned by the scaler (train only): {scaler_mean_tenure:.2f}")
    log(f"Mean tenure_months on the full data (all 2,400):     {full_mean_tenure:.2f}")
    log(f"Missing values left after transform - train: {int(np.isnan(Xt_train).sum())}, "
        f"validation: {int(np.isnan(Xt_val).sum())}")
    assert not np.isnan(Xt_train).any() and not np.isnan(Xt_val).any()
    log("Check passed: no missing value remains after the transform.")
    log("Output column names:")
    log(list(preprocessor.get_feature_names_out()))

    def model_pipe(model):
        """Every model below is a Pipeline containing a fresh copy of the preprocessor."""
        return Pipeline([("prep", clone(preprocessor)), ("model", model)])

    # TASK 4 - Baseline, simple models, overfitting
   
    heading("TASK 4 - Baseline and simple models (validation set)")
    base = model_pipe(DummyClassifier(strategy="most_frequent")).fit(X_train, y_train)
    m_base = churn_metrics(y_val, base.predict(X_val))
    log(f"Majority-class baseline (always 'stays'): accuracy {m_base['accuracy']:.3f}, "
        f"churn F1 {m_base['f1']:.3f}")

    lr = model_pipe(LogisticRegression(max_iter=1000)).fit(X_train, y_train)
    m_lr = churn_metrics(y_val, lr.predict(X_val))
    log(f"Logistic regression: accuracy {m_lr['accuracy']:.3f}, precision {m_lr['precision']:.3f}, "
        f"recall {m_lr['recall']:.3f}, F1 {m_lr['f1']:.3f}")

    log("")
    log(f"{'Model':<32}{'Train accuracy':>16}{'Validation F1':>16}")
    for name, model in [("Decision tree (unrestricted)", DecisionTreeClassifier(random_state=RANDOM_STATE)),
                        ("Random forest (100 trees)", RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE))]:
        p = model_pipe(model).fit(X_train, y_train)
        tr_acc = accuracy_score(y_train, p.predict(X_train))
        v_f1 = f1_score(y_val, p.predict(X_val), zero_division=0)
        log(f"{name:<32}{tr_acc:>16.3f}{v_f1:>16.3f}")

    log("")
    log("Decision tree max_depth sweep")
    log(f"{'max_depth':>10}{'Train accuracy':>16}{'Validation F1':>16}")
    sweep = []
    for depth in range(1, 11):
        p = model_pipe(DecisionTreeClassifier(max_depth=depth, random_state=RANDOM_STATE)).fit(X_train, y_train)
        tr_acc = accuracy_score(y_train, p.predict(X_train))
        v_f1 = f1_score(y_val, p.predict(X_val), zero_division=0)
        sweep.append((depth, tr_acc, v_f1))
        log(f"{depth:>10}{tr_acc:>16.3f}{v_f1:>16.3f}")
    best_depth = max(sweep, key=lambda r: r[2])
    log(f"Best validation F1 at max_depth = {best_depth[0]} (F1 {best_depth[2]:.3f})")

    # TASK 5 - Tune with cross-validation (training rows only)
   
    heading("TASK 5 - Grid search with 5-fold stratified CV (training rows only)")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    lr_grid = {"model__C": [0.01, 0.1, 1, 10, 100]}
    lr_search = GridSearchCV(model_pipe(LogisticRegression(max_iter=1000)),
                             lr_grid, scoring="f1", cv=cv, n_jobs=-1)
    lr_search.fit(X_train, y_train)

    rf_grid = {"model__n_estimators": [50, 100, 150],
               "model__max_depth": [3, 4, 5, 6, 8],
               "model__max_features": [3, 4, 5]}
    rf_search = GridSearchCV(model_pipe(RandomForestClassifier(random_state=RANDOM_STATE)),
                             rf_grid, scoring="f1", cv=cv, n_jobs=-1)
    rf_search.fit(X_train, y_train)

    for name, search, grid in [("Logistic regression", lr_search, lr_grid),
                               ("Random forest", rf_search, rf_grid)]:
        n_comb = len(ParameterGrid(grid))
        i = search.best_index_
        log(f"{name}: {n_comb} combinations x {cv.get_n_splits()} folds = "
            f"{n_comb * cv.get_n_splits()} model fits")
        log(f"  best parameters: {search.best_params_}")
        log(f"  best mean CV F1: {search.cv_results_['mean_test_score'][i]:.3f} "
            f"(std {search.cv_results_['std_test_score'][i]:.3f})")

    log("")
    log("Logistic regression - CV F1 for every C")
    log(f"{'C':>8}{'mean F1':>10}{'std':>8}")
    for c, mean, std in zip(lr_grid["model__C"], lr_search.cv_results_["mean_test_score"],
                            lr_search.cv_results_["std_test_score"]):
        log(f"{c:>8}{mean:>10.3f}{std:>8.3f}")

    best_lr = lr_search.best_estimator_     # refit on all training rows
    best_rf = rf_search.best_estimator_

    # TASK 6 - Choose threshold by cost on VALIDATION, then test once
  
    heading("TASK 6a - Cost-based threshold search (validation set)")
    tuned = {"Random forest": best_rf, "Logistic regression": best_lr}
    chosen = {}
    curves = {}
    for name, model in tuned.items():
        proba = model.predict_proba(X_val)[:, 1]
        rows = []
        for t in THRESHOLDS:
            cost, tn, fp, fn, tp = cost_of(y_val, (proba >= t).astype(int))
            rows.append({"threshold": t, "missed_churners": fn, "needless_offers": fp, "cost_inr": cost})
        curve = pd.DataFrame(rows)
        best_row = curve.loc[curve["cost_inr"].idxmin()]   # ties -> lowest threshold
        chosen[name] = {"threshold": float(best_row["threshold"]), "val_cost": int(best_row["cost_inr"])}
        curves[name] = curve

    log(f"{'threshold':>10}{'RF cost':>12}{'LR cost':>12}")
    for i, t in enumerate(THRESHOLDS):
        log(f"{t:>10.2f}{curves['Random forest'].loc[i, 'cost_inr']:>12,}"
            f"{curves['Logistic regression'].loc[i, 'cost_inr']:>12,}")
    for name in tuned:
        log(f"{name}: cheapest validation threshold = {chosen[name]['threshold']:.2f}, "
            f"validation cost = INR {chosen[name]['val_cost']:,}")

    log("")
    log("Validation metrics at each model's chosen threshold (basis for the model choice)")
    log(f"{'Model':<22}{'thr':>6}{'TN':>6}{'FP':>6}{'FN':>6}{'TP':>6}"
        f"{'Prec':>8}{'Recall':>8}{'F1':>8}{'Cost INR':>11}")
    for name, model in tuned.items():
        t = chosen[name]["threshold"]
        pred = (model.predict_proba(X_val)[:, 1] >= t).astype(int)
        cost, tn, fp, fn, tp = cost_of(y_val, pred)
        m = churn_metrics(y_val, pred)
        log(f"{name:<22}{t:>6.2f}{tn:>6}{fp:>6}{fn:>6}{tp:>6}"
            f"{m['precision']:>8.3f}{m['recall']:>8.3f}{m['f1']:>8.3f}{cost:>11,}")

    # Model choice uses VALIDATION cost only (decided before touching the test set)
    selected_name = min(chosen, key=lambda k: chosen[k]["val_cost"])
    selected_model = tuned[selected_name]
    selected_t = chosen[selected_name]["threshold"]
    log(f"Selected model (lowest validation cost): {selected_name} at threshold {selected_t:.2f}")

    heading("TASK 6b - One evaluation on the TEST set")
    no_action = COST_MISSED_CHURNER * int(y_test.sum())
    offer_all = COST_NEEDLESS_OFFER * int((y_test == 0).sum())
    log(f"Reference policy - no action:       INR {no_action:,}")
    log(f"Reference policy - offer everybody: INR {offer_all:,}")
    log("")
    log(f"{'Model':<22}{'thr':>6}{'TN':>6}{'FP':>6}{'FN':>6}{'TP':>6}"
        f"{'Prec':>8}{'Recall':>8}{'F1':>8}{'Cost INR':>11}{'% no-action':>13}")
    test_results = {}
    for name, model in tuned.items():
        t = chosen[name]["threshold"]
        proba = model.predict_proba(X_test)[:, 1]
        pred = (proba >= t).astype(int)
        cost, tn, fp, fn, tp = cost_of(y_test, pred)
        m = churn_metrics(y_test, pred)
        test_results[name] = {"proba": proba, "pred": pred, "cost": cost, **m}
        log(f"{name:<22}{t:>6.2f}{tn:>6}{fp:>6}{fn:>6}{tp:>6}"
            f"{m['precision']:>8.3f}{m['recall']:>8.3f}{m['f1']:>8.3f}{cost:>11,}{cost / no_action:>13.0%}")

    sel = test_results[selected_name]
    bars = [
        (f"cost <= 60% of no-action (INR {0.6 * no_action:,.0f})", sel["cost"] <= 0.6 * no_action),
        ("recall >= 0.55", sel["recall"] >= 0.55),
        ("F1 >= 0.50", sel["f1"] >= 0.50),
    ]
    log("")
    log(f"Acceptance bars for the selected model ({selected_name}):")
    for text, ok in bars:
        log(f"  {'PASS' if ok else 'FAIL'}  {text}")

    # TASK 7a - Explain
    
    heading("TASK 7a - Feature importance and coefficient signs")
    rf_names = best_rf.named_steps["prep"].get_feature_names_out()
    importances = pd.Series(best_rf.named_steps["model"].feature_importances_, index=rf_names)
    log("Random forest - top 5 feature importances:")
    for feat, val in importances.sort_values(ascending=False).head(5).items():
        log(f"  {feat:<35}{val:.3f}")

    lr_names = best_lr.named_steps["prep"].get_feature_names_out()
    coefs = pd.Series(best_lr.named_steps["model"].coef_[0], index=lr_names)
    log("Logistic regression - coefficients of the numeric features (scaled inputs):")
    for feat in [f"num__{c}" for c in NUM_COLS]:
        sign = "+" if coefs[feat] > 0 else "-"
        log(f"  {feat:<35}{coefs[feat]:>+8.3f}  ({sign})")

    # TASK 7b - Persist and reload
    
    heading("TASK 7b - Save, reload and check the selected pipeline")
    model_path = os.path.join(OUT_DIR, "churn_model.joblib")
    joblib.dump(selected_model, model_path)
    with open(os.path.join(OUT_DIR, "churn_threshold.json"), "w") as f:
        json.dump({"model": selected_name, "threshold": selected_t,
                   "as_of_date": str(AS_OF.date()), "features": FEATURES}, f, indent=2)

    reloaded = joblib.load(model_path)
    re_proba = reloaded.predict_proba(X_test)[:, 1]
    re_pred = (re_proba >= selected_t).astype(int)
    same_pred = bool(np.array_equal(re_pred, sel["pred"]))
    same_proba = bool(np.array_equal(re_proba, sel["proba"]))
    log(f"Saved {model_path}")
    log(f"Reloaded model gives identical test predictions: {same_pred}")
    log(f"Reloaded model gives identical test probabilities: {same_proba}")
    assert same_pred, "reloaded model must reproduce the test predictions exactly"

    # TASK 7c - Test scores for Part C

    heading("TASK 7c - outputs/test_scores.csv")
    scores = pd.DataFrame({
        "subscriber_id": X_test.index,
        "churn_probability": sel["proba"],
        "churned": y_test.values,
    })
    scores_path = os.path.join(OUT_DIR, "test_scores.csv")
    scores.to_csv(scores_path, index=False)
    log(f"Saved {scores_path}: {len(scores)} rows, columns {list(scores.columns)}")
    log(scores.head().to_string(index=False))

    # TASK 7d - Order in which the sets were used
        
    heading("TASK 7d - Order of use")
    log("1. TRAIN      -> fit preprocessing + every model; 5-fold CV grid search runs inside it")
    log("2. VALIDATION -> leakage experiment, model comparison, depth sweep, threshold search, model choice")
    log("3. TEST       -> used once, after model and threshold were fixed (Task 6b onwards)")

    with open(os.path.join(OUT_DIR, "part_b_output.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(LOG_LINES) + "\n")
    print("\nSaved outputs/part_b_output.txt")


if __name__ == "__main__":
    main()
