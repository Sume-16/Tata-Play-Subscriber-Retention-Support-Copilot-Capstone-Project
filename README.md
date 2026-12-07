# Tata Play Subscriber Retention & Support Copilot
## Overview

An internal tool for a fictional Tata Play retention and support team, built in four connected Parts:

| Part | What it does | Outputs |
|---|---|---|
| A | Audit, clean and store the raw data; SQL queries | `data/clean/subscribers.csv`, `data/clean/recharges.csv`, `data/clean/plans.csv`, `data/tataplay.db`, `sql/queries.sql` |
| B | Churn prediction | `outputs/churn_model.joblib`, `outputs/churn_threshold.json`, `outputs/test_scores.csv` |
| C | Segments and revenue at risk | `outputs/segments.csv`, `outputs/retention_priority.csv` |
| D | Support copilot | `outputs/ticket_classification.csv`, `outputs/ticket_extractions.jsonl`, `outputs/rag_eval.csv`, `outputs/retention_briefs.jsonl` |

All data is synthetic and created by `generate_data.py`. Language-model calls use the offline `mock_llm.py`. Both supplied files are used unmodified.

**Environment (from `requirements.txt`):**

| Tool | Version |
|---|---|
| Python | 3.11 |
| pandas | 3.1.1 |
| numpy | 2.4.6 |
| scikit-learn | 1.9.1 |
| joblib | 1.6.0 |
| pydantic | 2.14.4 |
| langchain-core | 1.8.4 |
| chromadb | 1.5.9 (embeddings via its built-in `ONNXMiniLM_L6_V2`, so no PyTorch is needed) |
| requests | 2.34.2 |

These match the brief's reference versions. The full list is in `requirements.txt`.

## Reproduce

Run from the repository root:

1. `python -m venv .venv`
2. `.venv\Scripts\activate` (Windows) or `source .venv/bin/activate` (Mac/Linux)
3. `pip install -r requirements.txt`
4. `python generate_data.py`
5. `python subscriber_clean.py`
6. `python recharge_clean.py`
7. `python store_and_query.py`
8. `python churn_model.py`
9. `python segments_and_revenue.py`
## Part A

### 1. Set up and generate

- Virtual environment created and the allowed libraries installed; `requirements.txt` written with `pip freeze`.
- `.gitignore` lists `.env`, `.venv/` and `__pycache__/`.
- `generate_data.py` and `mock_llm.py` are committed unmodified.
- Last line printed by `python generate_data.py`:

```
generated: subscribers=2415 recharges_raw=13055 tickets=150 policy_files=5
```

### 2. Audit the raw tables
**subscribers.csv:** shape (2,415, 17)

| Column | Data type | Missing | Missing % |
|---|---|---:|---:|
| subscriber_id | str | 0 | 0.00 |
| city | str | 0 | 0.00 |
| plan_id | str | 0 | 0.00 |
| tenure_months | int64 | 0 | 0.00 |
| age | float64 | 99 | 4.10 |
| payment_mode | str | 116 | 4.80 |
| auto_renew | str | 0 | 0.00 |
| add_on_count | int64 | 0 | 0.00 |
| monthly_recharge_inr | int64 | 0 | 0.00 |
| hours_watched_per_week | float64 | 0 | 0.00 |
| hd_hours_per_week | float64 | 0 | 0.00 |
| sports_hours_per_week | float64 | 0 | 0.00 |
| channels_watched | int64 | 0 | 0.00 |
| support_calls_90d | int64 | 0 | 0.00 |
| closure_request_logged | str | 0 | 0.00 |
| next_cycle_recharge_inr | float64 | 516 | 21.37 |
| churned | int64 | 0 | 0.00 |

**recharges.csv:** shape (13,055, 6)

| Column | Data type | Missing | Missing % |
|---|---|---:|---:|
| recharge_id | str | 0 | 0.00 |
| subscriber_id | str | 0 | 0.00 |
| recharge_date | str | 0 | 0.00 |
| amount_inr | str | 0 | 0.00 |
| status | str | 0 | 0.00 |
| channel | str | 0 | 0.00 |

**Audit figures**

| subscribers | Value |
|---|---:|
| Rows | 2,415 |
| Exact duplicate rows | 15 |
| Distinct subscriber_id | 2,400 |
| Blank age | 99 |
| Age values outside 10–100 | 6 |
| Blank payment_mode | 116 |
| Distinct raw city spellings | 22 |
| Distinct raw auto_renew spellings | 6 |
| Blank next_cycle_recharge_inr | 516 |

| recharges | Value |
|---|---:|
| Rows | 13,055 |
| Exact duplicate rows | 60 |
| Distinct recharge_id | 12,995 |
| amount_inr values that are not plain numbers | 366 |
| Distinct raw status spellings | 6 |
| Rows whose subscriber_id does not exist in subscribers.csv | 10 |

### 3. Clean subscribers (`subscriber_clean.py`)

| Rule | Rows / values changed |
|---|---|
| Removed exact duplicate rows | **15 rows** removed, 2,400 remain |
| Standardised city: trimmed spaces, ignored case, mapped Bangalore → Bengaluru, Bombay → Mumbai, Madras → Chennai, Calcutta → Kolkata, New Delhi → Delhi, Hyd → Hyderabad | **892 values changed** (22 spellings → 7 cities) |
| Mapped auto_renew to Yes / No | **695 values changed** (6 spellings → 2) |
| Turned every age outside 10–100 into a missing value | **6 values** |

| Result | Value |
|---|---|
| City | Mumbai 524, Delhi 436, Chennai 391, Bengaluru 386, Hyderabad 262, Pune 245, Kolkata 156 |
| auto_renew | No 1,355 / Yes 1,045 |
| Missing values remaining | 104 age, 114 payment_mode |
| Churned subscribers | 514 (21.42%) |

### 4. Clean recharges (`recharge_clean.py`)

| Rule | Rows / values changed |
|---|---|
| Removed exact duplicate rows | **60 rows** removed, 12,995 remain |
| Removed rows whose subscriber does not exist | **10 rows** removed, 12,985 remain |
| Lower-cased status | **5,099 values changed** (6 spellings → 3) |
| Converted amount_inr to numbers; values that could not be converted (e.g. `INR 498`) rebuilt as that subscriber's monthly_recharge_inr | **364 values** rebuilt |
| Parsed recharge_date as a date | **12,985 rows** |
| Copied plans.csv unchanged | **6 rows** |

| Result | Value |
|---|---|
| Status | success 11,442, failed 1,422, pending 121 |
| Total successful recharge amount | INR 6,457,573 |

Clean tables saved as `data/clean/subscribers.csv`, `data/clean/recharges.csv` and `data/clean/plans.csv`.

**No missing value was filled in Part A.** Imputation belongs inside the Part B pipeline, after the train/test split, so that no test row can influence it.

### 5. Store and query (`store_and_query.py`, `sql/queries.sql`)

The three clean tables are written to `data/tataplay.db` with `sqlite3` and `DataFrame.to_sql`. The four queries in `sql/queries.sql` are run from Python and use only successful recharges.

#### Q1 — Revenue by plan

```sql
SELECT
    p.plan_name,
    SUM(rc.amount_inr)                AS total_revenue_inr,
    ROUND(AVG(rc.amount_inr), 2)      AS avg_recharge_inr,
    COUNT(DISTINCT rc.subscriber_id)  AS paying_subscribers
FROM recharges AS rc
INNER JOIN subscribers AS sb ON rc.subscriber_id = sb.subscriber_id
INNER JOIN plans       AS p  ON sb.plan_id       = p.plan_id
WHERE rc.status = 'success'
GROUP BY p.plan_name
ORDER BY total_revenue_inr DESC;
```

| plan_name | SUM (INR) | AVG (INR) | COUNT(DISTINCT subscriber_id) |
|---|---:|---:|---:|
| Premium | 1,471,199 | 860.35 | 339 |
| Standard | 1,323,622 | 492.60 | 559 |
| Standard HD | 1,283,471 | 645.61 | 407 |
| Premium Plus | 1,262,398 | 1,075.30 | 228 |
| Basic | 782,554 | 326.61 | 493 |
| Basic Lite | 334,329 | 224.83 | 298 |

pandas `groupby` check: Premium = 1,471,199 / 860.35 / 339, matching the SQL row.

#### Q2 — Subscribers who never successfully recharged

```sql
SELECT
    sb.subscriber_id,
    sb.city,
    sb.tenure_months
FROM subscribers AS sb
LEFT JOIN recharges AS rc
       ON rc.subscriber_id = sb.subscriber_id
      AND rc.status = 'success'
WHERE rc.recharge_id IS NULL
ORDER BY sb.subscriber_id;
```

Result: **76 subscribers**, of whom **68** have `tenure_months = 0`.
An `INNER JOIN` only returns subscribers who have at least one matching successful recharge, so these 76 would have no matching row and be dropped from the result. No error or warning appears, so the report would look complete while easily missing them.

#### Q3 — Ranking within a city

```sql
WITH totals AS (
    SELECT
        sb.subscriber_id,
        sb.city,
        SUM(rc.amount_inr) AS total
    FROM subscribers AS sb
    INNER JOIN recharges AS rc ON rc.subscriber_id = sb.subscriber_id
    WHERE rc.status = 'success'
    GROUP BY sb.subscriber_id, sb.city
)
SELECT
    city,
    subscriber_id,
    total,
    RANK()       OVER (PARTITION BY city ORDER BY total DESC)                 AS rnk,
    DENSE_RANK() OVER (PARTITION BY city ORDER BY total DESC)                 AS dense_rnk,
    ROW_NUMBER() OVER (PARTITION BY city ORDER BY total DESC, subscriber_id)  AS row_num
FROM totals
ORDER BY city, row_num;
```

Subscribers with rank 1: Bengaluru 10, Chennai 10, Delhi 5, Hyderabad 5, Kolkata 2, Mumbai 6, Pune 4, while `ROW_NUMBER() = 1` is always exactly 1 per city.

Kolkata's first four rows (RANK / DENSE_RANK / ROW_NUMBER): TP00074 (6,876; ranks 1/1/1), TP00917 (6,876; ranks 1/1/2), TP00143 (6,582; ranks 3/2/3), TP01355 (6,582; ranks 3/2/4).

I would use `ROW_NUMBER()` for "the top spender per city" because `ROW_NUMBER() = 1` always gives exactly one subscriber per city (ties are broken by `subscriber_id`), while `RANK() = 1` and `DENSE_RANK() = 1` both return every tied subscriber, so Kolkata would wrongly show two top spenders (TP00074 and TP00917) and Bengaluru ten.

#### Q4 — Running total

```sql
SELECT
    recharge_id,
    recharge_date,
    amount_inr,
    SUM(amount_inr) OVER (ORDER BY recharge_date, recharge_id) AS running_total_inr
FROM recharges
WHERE subscriber_id = 'TP00010'
  AND status = 'success'
ORDER BY recharge_date, recharge_id;
```

| recharge_id | recharge_date | amount_inr | running_total_inr |
|---|---|---:|---:|
| R000053 | 2025-10-15 | 498 | 498 |
| R000055 | 2025-12-15 | 498 | 996 |
| R000056 | 2026-01-15 | 498 | 1,494 |
| R000057 | 2026-02-15 | 498 | 1,992 |
| R000058 | 2026-03-13 | 498 | 2,490 |

Result: 5 rows; the running total ends at **2,490**.

## Part B — Churn Prediction

Predicts which subscribers will cancel in April 2026 so the retention desk can act first. Run `python churn_model.py` (step 8 above).

**Input:** `data/clean/subscribers.csv`, `data/clean/recharges.csv`

**Output:** `outputs/churn_model.joblib` (Part D), `outputs/churn_threshold.json`, `outputs/test_scores.csv` (Part C), `outputs/part_b_output.txt` (full run log)

### 1. Problem framing

| Question | Answer |
|---|---|
| Decision driven | Which subscribers receive a retention offer before the April cycle |
| Who acts | The retention desk calls flagged subscribers with an offer; others get no action |
| Target column | `churned` (1 = cancelled in April 2026, 0 = stayed) |
| Target type | Category (binary classification) |
| Cost of an error | Missed churner: INR 1,200. Needless offer: INR 300 |

Class balance: **514 of 2,400 churned (21.42%)**.

### 2. Features, split and leakage

**Recharge features** (from clean recharges as of 2026-03-31): `n_success_6m`, `n_failed_6m` (0 if no rows) and `recency_days` (days since the last successful recharge). `recency_days` is missing for **76** subscribers.

Model inputs: 12 numeric and 4 categorical features (`city`, `plan_id`, `payment_mode`, `auto_renew`).

| Set | Rows | Churners |
|---|---:|---:|
| Train | 1,440 | 308 |
| Validation | 480 | 103 |
| Test | 480 | 103 |

Training fits the preprocessing and models, validation compares models and sets the threshold, and the test set is used once, after both are fixed.

**Leakage.** By the data dictionary's *Known when* column, `closure_request_logged` and `next_cycle_recharge_inr` are only known after a subscriber leaves, so neither is a feature.

| Random forest (validation) | Accuracy | Churn F1 |
|---|---:|---:|
| With leakage columns | 0.983 | 0.961 |
| Without | 0.823 | 0.514 |

The leaky model is reading the outcome itself: a closure request and a blank next recharge only exist once the subscriber has gone. On 31 March neither column exists, so that score could never be reproduced in use.

### 3. Preprocessing

One `ColumnTransformer`, fitted on training rows only and included in every model pipeline: numeric → median imputer → `StandardScaler`; categorical → most-frequent imputer → `OneHotEncoder(handle_unknown="ignore")`.

| Output columns | Median age (imputer) | Mean tenure (scaler, train) | Mean tenure (all data) | Missing after transform |
|---:|---:|---:|---:|---:|
| 31 | 38.0 | 22.65 | 22.46 | 0 |

The means differ because the scaler learned from the training rows only.

### 4. Baselines and overfitting (validation)

| Model | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Majority class ("stays") | 0.785 | 0.000 | 0.000 | 0.000 |
| Logistic regression | 0.833 | 0.646 | 0.495 | 0.560 |

| Model | Train accuracy | Validation F1 |
|---|---:|---:|
| Decision tree (unrestricted) | 1.000 | 0.459 |
| Random forest (100 trees) | 1.000 | 0.514 |

| max_depth | 1 | 2 | 3 | 4 | 5 | **6** | 7 | 8 | 9 | 10 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Train accuracy | 0.815 | 0.832 | 0.839 | 0.844 | 0.863 | **0.883** | 0.908 | 0.924 | 0.944 | 0.957 |
| Validation F1 | 0.434 | 0.413 | 0.408 | 0.422 | 0.529 | **0.545** | 0.488 | 0.489 | 0.468 | 0.440 |

Training accuracy keeps rising while validation F1 peaks at depth 6 and then falls, so deeper trees are memorising the training rows rather than learning general patterns. A tree greedily takes the best split at each node and keeps splitting until its leaves are pure, so without a depth limit it fits individual training subscribers.

### 5. Cross-validated tuning (training rows only)

`StratifiedKFold(5, shuffle=True, random_state=42)`, `GridSearchCV(scoring="f1")`.

| Model | Combinations | Fits | Best parameters | CV F1 (mean ± std) |
|---|---:|---:|---|---:|
| Logistic regression | 5 | 25 | C = 100 | 0.507 ± 0.035 |
| Random forest | 45 | 225 | max_depth 8, max_features 5, n_estimators 100 | 0.439 ± 0.061 |

Logistic regression is more consistent across folds (lower std), which makes its performance on new subscribers more predictable. Every C ≥ 0.1 scores within 0.01 of the best.

### 6. Threshold and test evaluation

Thresholds 0.10–0.90 (step 0.05) were tried on the **validation set**; cost = 1,200 × missed churners + 300 × needless offers. The cheapest threshold for each model is in bold.

| Threshold | Random forest cost (INR) | Logistic regression cost (INR) |
|---:|---:|---:|
| 0.10 | 76,800 | 65,400 |
| 0.15 | 63,600 | 61,200 |
| 0.20 | 55,800 | **56,400** |
| 0.25 | 54,300 | 60,600 |
| 0.30 | **53,100** | 61,500 |
| 0.35 | 58,800 | 62,400 |
| 0.40 | 58,200 | 63,900 |
| 0.45 | 66,000 | 66,600 |
| 0.50 | 75,600 | 72,300 |
| 0.55 | 89,700 | 75,300 |
| 0.60 | 100,500 | 79,500 |
| 0.65 | 107,100 | 80,400 |
| 0.70 | 109,200 | 85,800 |
| 0.75 | 118,800 | 88,500 |
| 0.80 | 122,400 | 91,800 |
| 0.85 | 122,400 | 98,400 |
| 0.90 | 123,600 | 109,200 |

| Model (validation) | Best threshold | Precision | Recall | F1 | Cost (INR) |
|---|---:|---:|---:|---:|---:|
| **Random forest** | **0.30** | 0.524 | 0.738 | 0.613 | **53,100** |
| Logistic regression | 0.20 | 0.429 | 0.816 | 0.562 | 56,400 |

**Selected: random forest at 0.30.** It has the lower validation cost and higher precision and F1, so fewer calls are wasted on subscribers who would have stayed. Logistic regression catches slightly more churners and is easier to explain, since each coefficient shows a direction, while the forest only ranks features. Both models agree on the main drivers (support calls, recharge recency, tenure), so the desk can pair the forest's score with those plain-language directions. The choice was fixed before the test set was opened and is not revisited.

| Test set (480 rows, 103 churners) | TN | FP | FN | TP | Precision | Recall | F1 | Cost (INR) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Random forest @ 0.30** | 310 | 67 | 29 | 74 | 0.525 | 0.718 | 0.607 | **54,900** |
| Logistic regression @ 0.20 | 275 | 102 | 17 | 86 | 0.457 | 0.835 | 0.591 | 51,000 |
| No action | | | | | | | | 123,600 |
| Offer everybody | | | | | | | | 113,100 |

The selected model passes all three bars: cost INR 54,900 ≤ 74,160 (44% of no action), recall 0.718 ≥ 0.55, F1 0.607 ≥ 0.50. The test counts differ slightly from the brief's reference (forest 310/67/29/74 against 311/66/29/74) and are within its stated tolerance.

### 7. Explanation, persistence and scoring

| Random forest feature | Importance | Business reading |
|---|---:|---|
| `num__support_calls_90d` | 0.196 | Repeated support calls signal a frustrated subscriber |
| `num__recency_days` | 0.091 | A long gap since the last recharge means the subscriber is drifting away |
| `num__tenure_months` | 0.082 | Longer-standing subscribers are more likely to stay |
| `num__n_success_6m` | 0.079 | Regular recharges show an established habit |
| `num__hd_hours_per_week` | 0.067 | HD viewing reflects how much value the pack delivers |

| Logistic regression | Coefficient | Business reading |
|---|---:|---|
| `support_calls_90d` | +1.075 | More support calls raise risk: resolve the issue alongside the offer |
| `tenure_months` | −0.511 | Newer subscribers are at higher risk |
| `n_failed_6m` | +0.211 | Failed payments raise risk: fixing the payment method helps retain them |

- **Saved model:** `outputs/churn_model.joblib` reloaded with `joblib.load` gives identical test predictions and identical probabilities (maximum absolute difference 0.0).
- **Scores:** `outputs/test_scores.csv` has 480 rows with columns `subscriber_id`, `churn_probability`, `churned`.
- **No test leakage:** no imputer, scaler, encoder, grid search or threshold search saw a test row.

**Order of use:** Train (fit preprocessing and models, cross-validation) → Validation (leakage check, model comparison, threshold and model selection) → Test (one final evaluation).
## Part C — Segments and Revenue at Risk

Groups subscribers into segments and ranks the at-risk subscribers by the revenue they could take with them. Run `python segments_and_revenue.py` (step 9 above).
**Input:** `data/clean/subscribers.csv`, `outputs/test_scores.csv` (Part B)

**Output:** `outputs/segments.csv` (Part D), `outputs/retention_priority.csv` (Part D), `outputs/part_c_output.txt` (full run log)

### 1. K-means clustering
Features: `tenure_months`, `hours_watched_per_week`, `monthly_recharge_inr` for all 2,400 subscribers, standardised with `StandardScaler`. `KMeans(n_clusters=K, n_init=10, random_state=42)`.

| K | 2 | 3 | **4** | 5 | 6 | 7 | 8 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Inertia | 3728.2 | 2813.0 | **2193.9** | 1781.1 | 1502.5 | 1292.8 | 1191.4 |
| Silhouette | 0.420 | 0.346 | **0.340** | 0.343 | 0.344 | 0.364 | 0.336 |

**Chosen K = 4.** Inertia falls steeply up to K = 4 (drops of 915 and 619) and more slowly after it (413, then 279), so the elbow is around 4. The silhouette scores for K = 3, 4 and 5 are almost equal (0.340–0.346), so business meaning decides: K = 4 separates a clear At-Risk group and a clear Premium group, while K = 3 merges light viewers with loyal ones and K = 5 splits the new subscribers into two groups that would get the same action.

K = 8 always has lower inertia than K = 2 because more centroids mean every subscriber sits closer to one; inertia keeps falling as K grows. K = 2 has the best silhouette because two broad groups are the most cleanly separated, but two groups are too coarse to act on. Neither fact alone picks K: inertia always favours more clusters and silhouette here favours too few, so both are read together with business usefulness.

### 2. Segment profiles
The `churned` label is used only to describe the segments, never to build them. Segment numbers are only labels and have no order.

| Segment | Name | Size | Mean tenure (months) | Mean hours / week | Mean recharge (INR) | Churn rate | Recommended action |
|---:|---|---:|---:|---:|---:|---:|---|
| 0 | Light Viewers | 593 | 23.6 | 7.1 | 301 | 22% | Content-discovery nudges and value packs to raise viewing |
| 1 | Loyal Regulars | 543 | 34.2 | 22.2 | 560 | 13% | Upsell HD or premium packs and add-ons |
| 2 | **Premium** | 480 | 34.2 | 33.6 | **942** | 11% | Priority service and loyalty rewards to protect high value |
| 3 | **At-Risk** | 784 | 6.3 | 14.9 | 514 | **33%** | Onboarding check-ins and a first-renewal offer |

**New subscriber** (tenure 4 months, 15 hours/week, INR 520): scaled with the fitted scaler, then the Euclidean distance to each centroid was computed by hand.

| Segment | Light Viewers | Loyal Regulars | Premium | **At-Risk** |
|---|---:|---:|---:|---:|
| Distance | 1.71 | 2.09 | 3.12 | **0.15** |

The nearest centroid is At-Risk (segment 3), and `kmeans.predict` gives the same segment.

`outputs/segments.csv`: 2,400 rows with `subscriber_id`, `segment_id`, `segment_name`.

### 3. Collinearity and a spend model
**(a) Correlation matrix** of the four viewing features:

| | hours_watched | hd_hours | sports_hours | channels |
|---|---:|---:|---:|---:|
| hours_watched_per_week | 1.000 | 0.979 | 0.947 | 0.938 |
| hd_hours_per_week | 0.979 | 1.000 | 0.927 | 0.921 |
| sports_hours_per_week | 0.947 | 0.927 | 1.000 | 0.891 |
| channels_watched | 0.938 | 0.921 | 0.891 | 1.000 |

Five pairs have |correlation| above 0.9:

| Pair | Correlation |
|---|---:|
| hours_watched_per_week – hd_hours_per_week | 0.979 |
| hours_watched_per_week – sports_hours_per_week | 0.947 |
| hours_watched_per_week – channels_watched | 0.938 |
| hd_hours_per_week – sports_hours_per_week | 0.927 |
| hd_hours_per_week – channels_watched | 0.921 |

(sports_hours_per_week – channels_watched is 0.891, below the line.)

**(b) Predicting `next_cycle_recharge_inr`** for subscribers with `churned = 0`, from seven features. Split 80/20 (`random_state=42`): 1,508 train and 378 test rows. Each model is a `StandardScaler` + model pipeline; alpha was chosen with `GridSearchCV(cv=5, scoring="r2")` on the training rows.

| Model | Best alpha | CV R² | Test R² | MAE (INR) | RMSE (INR) |
|---|---:|---:|---:|---:|---:|
| Linear regression | – | 0.994 | 0.993 | 20.2 | 24.7 |
| Ridge | 0.01 | 0.994 | 0.993 | 20.2 | 24.7 |
| Lasso | 0.1 | 0.994 | 0.993 | 20.1 | 24.6 |

**(c) Lasso** sets three coefficients exactly to zero: `tenure_months`, `hours_watched_per_week` and `channels_watched`. When features carry almost the same information, such as hours watched and HD hours (0.979), the L1 penalty keeps the one that explains the target most cheaply and drops the others, because removing them barely raises the error. A dropped feature is redundant here, not necessarily unimportant.

**(d) Stability.** Coefficient of `hours_watched_per_week` across five random 80% subsamples of the training rows (standard deviation with `np.std`, ddof = 0):

| Pipeline | Coefficients | Std |
|---|---|---:|
| StandardScaler + LinearRegression | −5.73, −1.71, −4.84, −7.74, −4.73 | 1.95 |
| StandardScaler + Ridge(alpha=30) | 13.26, 15.55, 13.58, 13.02, 13.79 | **0.90** |

With correlated features, linear regression splits credit between them almost arbitrarily, so one coefficient can swing and even take the wrong sign from sample to sample. Individual coefficients should not be trusted in that situation; Ridge shrinks them and keeps them stable.

### 4. Revenue at risk

For all 480 Part B test subscribers, including those who left, the Ridge pipeline (alpha 0.01) predicts the next recharge, and `revenue_at_risk_inr = churn_probability × predicted_next_recharge_inr`. The 15 highest are in `outputs/retention_priority.csv`.

- **Total revenue at risk (top 15):** INR 8,717
- **Actually churned:** 12 of 15 (the base rate is 21%)
- **Segments:** 7 Premium, 6 At-Risk, 2 Loyal Regulars

This list is built from test-set subscribers whose outcome is already known, so it illustrates the method and is not a forward-looking evaluation.
