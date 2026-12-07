import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, silhouette_score
from sklearn.model_selection import GridSearchCV, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

lines = []
def log(text=""):
    """Print a line and keep it for outputs/part_c_output.txt."""
    print(text)
    lines.append(str(text))
subs = pd.read_csv("data/clean/subscribers.csv")

# Task 1: K-means for K = 2 to 8
log("TASK 1 - K-means")
cluster_cols = ["tenure_months", "hours_watched_per_week", "monthly_recharge_inr"]
scaler = StandardScaler()
X_scaled = scaler.fit_transform(subs[cluster_cols])

log("K   inertia   silhouette")
for k in range(2, 9):
    km = KMeans(n_clusters=k, n_init=10, random_state=42).fit(X_scaled)
    log(f"{k}   {km.inertia_:7.1f}   {silhouette_score(X_scaled, km.labels_):.3f}")

K = 4   # chosen from the elbow, the silhouette scores and business meaning
kmeans = KMeans(n_clusters=K, n_init=10, random_state=42).fit(X_scaled)
subs["segment_id"] = kmeans.labels_

# Task 2: profile and name the segments (churned is used only to describe them)
log(f"\nTASK 2 - Segment profiles (K = {K})")
profile = subs.groupby("segment_id").agg(
    size=("subscriber_id", "count"),
    mean_tenure=("tenure_months", "mean"),
    mean_hours=("hours_watched_per_week", "mean"),
    mean_recharge=("monthly_recharge_inr", "mean"),
    churn_rate=("churned", "mean"))

names = {profile["mean_recharge"].idxmax(): "Premium",profile["churn_rate"].idxmax(): "At-Risk"}
others = profile.drop(list(names)).sort_values("mean_recharge")
names[others.index[0]] = "Light Viewers"
names[others.index[1]] = "Loyal Regulars"
profile["segment_name"] = profile.index.map(names)
subs["segment_name"] = subs["segment_id"].map(names)
log(profile.round(2).to_string())

# assign a new subscriber by hand: scale, distance to every centroid, nearest one
new = pd.DataFrame([[4, 15, 520]], columns=cluster_cols)
new_scaled = scaler.transform(new)
distances = np.sqrt(((kmeans.cluster_centers_ - new_scaled) ** 2).sum(axis=1))
nearest = distances.argmin()
log("\nNew subscriber (tenure 4, 15 hours/week, INR 520)")
for seg, d in enumerate(distances):
    log(f"  distance to segment {seg} ({names[seg]}): {d:.2f}")
log(f"Nearest by hand: segment {nearest} ({names[nearest]}) | kmeans.predict: {kmeans.predict(new_scaled)[0]}")

subs[["subscriber_id", "segment_id", "segment_name"]].to_csv("outputs/segments.csv", index=False)
log(f"outputs/segments.csv: {len(subs)} rows")

# Task 3a: correlation between the viewing features
log("\nTASK 3a - Correlation")
view_cols = ["hours_watched_per_week", "hd_hours_per_week", "sports_hours_per_week", "channels_watched"]
corr = subs[view_cols].corr()
log(corr.round(3).to_string())
log("Pairs with |correlation| > 0.9:")
for i in range(len(view_cols)):
    for j in range(i + 1, len(view_cols)):
        if abs(corr.iloc[i, j]) > 0.9:
            log(f"  {view_cols[i]} - {view_cols[j]}: {corr.iloc[i, j]:.3f}")

# Task 3b: spend model on subscribers who stayed
log("\nTASK 3b - Spend model (churned = 0)")
features = ["monthly_recharge_inr", "tenure_months", "hours_watched_per_week", "hd_hours_per_week",
            "sports_hours_per_week", "channels_watched", "support_calls_90d"]
stayed = subs[subs["churned"] == 0]
X_train, X_test, y_train, y_test = train_test_split(
    stayed[features], stayed["next_cycle_recharge_inr"], test_size=0.2, random_state=42)
log(f"Train rows: {len(X_train)}, test rows: {len(X_test)}")

alphas = {"model__alpha": [0.001, 0.01, 0.1, 0.5, 1, 2, 3, 10, 30, 100]}
linear = Pipeline([("scaler", StandardScaler()), ("model", LinearRegression())]).fit(X_train, y_train)
ridge_search = GridSearchCV(Pipeline([("scaler", StandardScaler()), ("model", Ridge())]),
                            alphas, cv=5, scoring="r2").fit(X_train, y_train)
lasso_search = GridSearchCV(Pipeline([("scaler", StandardScaler()), ("model", Lasso(max_iter=10000))]),
                            alphas, cv=5, scoring="r2").fit(X_train, y_train)

models = {"Linear": (linear, "-", cross_val_score(linear, X_train, y_train, cv=5, scoring="r2").mean()),
          "Ridge": (ridge_search.best_estimator_, ridge_search.best_params_["model__alpha"], ridge_search.best_score_),
          "Lasso": (lasso_search.best_estimator_, lasso_search.best_params_["model__alpha"], lasso_search.best_score_)}
log("Model    alpha   CV R2   test R2   MAE     RMSE")
for name, (model, alpha, cv_r2) in models.items():
    pred = model.predict(X_test)
    log(f"{name:<8} {alpha:<7} {cv_r2:.3f}   {r2_score(y_test, pred):.3f}     "
        f"{mean_absolute_error(y_test, pred):.1f}   {np.sqrt(mean_squared_error(y_test, pred)):.1f}")

# Task 3c: features Lasso removes
lasso_coefs = pd.Series(lasso_search.best_estimator_.named_steps["model"].coef_, index=features)
log("\nTASK 3c - Lasso coefficients")
log((lasso_coefs.round(3) + 0).to_string())
log(f"Exactly zero: {list(lasso_coefs[lasso_coefs == 0].index)}")

# Task 3d: stability of the hours_watched_per_week coefficient
log("\nTASK 3d - Stability (5 random 80% subsamples)")
linear_coefs, ridge_coefs = [], []
for k in range(5):
    X_sub = X_train.sample(frac=0.8, random_state=k)
    y_sub = y_train.loc[X_sub.index]
    lin = Pipeline([("scaler", StandardScaler()), ("model", LinearRegression())]).fit(X_sub, y_sub)
    rid = Pipeline([("scaler", StandardScaler()), ("model", Ridge(alpha=30))]).fit(X_sub, y_sub)
    linear_coefs.append(lin.named_steps["model"].coef_[features.index("hours_watched_per_week")])
    ridge_coefs.append(rid.named_steps["model"].coef_[features.index("hours_watched_per_week")])
log(f"Linear coefficients: {np.round(linear_coefs, 2)}")
log(f"Ridge coefficients:  {np.round(ridge_coefs, 2)}")
log(f"Std (np.std, ddof=0): linear {np.std(linear_coefs):.2f} | ridge {np.std(ridge_coefs):.2f}")

# Task 4: revenue at risk for the 480 Part B test subscribers
log("\nTASK 4 - Revenue at risk")
scores = pd.read_csv("outputs/test_scores.csv").drop(columns="churned")
test = scores.merge(subs, on="subscriber_id")
test["predicted_next_recharge_inr"] = ridge_search.best_estimator_.predict(test[features])
test["revenue_at_risk_inr"] = test["churn_probability"] * test["predicted_next_recharge_inr"]

top15 = test.sort_values("revenue_at_risk_inr", ascending=False).head(15)
top15 = top15[["subscriber_id", "churn_probability", "predicted_next_recharge_inr",
               "revenue_at_risk_inr", "segment_name", "churned"]]
top15.to_csv("outputs/retention_priority.csv", index=False)
log(top15.round(2).to_string(index=False))
log(f"Total revenue at risk (top 15): INR {top15['revenue_at_risk_inr'].sum():,.0f}")
log(f"Actually churned: {top15['churned'].sum()} of 15")

with open("outputs/part_c_output.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")
print("\nSaved outputs/part_c_output.txt")