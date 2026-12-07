# Tata Play Subscriber Retention & Support Copilot
## Overview
An internal tool for a made-up Tata Play retention and support team. It predicts which subscribers may leave, ranks who to call first, and helps the support team sort tickets and answer policy questions.
The project has four parts:

| Part | What it does | Main outputs |
|---|---|---|
| A | Checks, cleans and stores the raw data; runs SQL queries | `data/clean/subscribers.csv`, `data/clean/recharges.csv`, `data/clean/plans.csv`, `data/tataplay.db`, `sql/queries.sql` |
| B | Predicts which subscribers will cancel | `outputs/churn_model.joblib`, `outputs/churn_threshold.json`, `outputs/test_scores.csv` |
| C | Groups subscribers and finds the revenue at risk | `outputs/segments.csv`, `outputs/retention_priority.csv` |
| D | Support copilot (tickets, policy questions, retention briefs) | `outputs/ticket_classification.csv`, `outputs/ticket_extractions.jsonl`, `outputs/rag_eval.csv`, `outputs/retention_briefs.jsonl` |

All data is made up by `generate_data.py`, and every language-model call goes to the offline `mock_llm.py`. Both supplied files are used without any change.

**Environment (from `requirements.txt`):**

| Tool | Version |
|---|---|
| Python | 3.12 (also checked on 3.11) |
| pandas | 3.1.1 |
| numpy | 2.4.6 |
| scikit-learn | 1.9.1 |
| joblib | 1.6.0 |
| pydantic | 2.14.4 |
| langchain-core | 1.8.4 |
| chromadb | 1.5.9 (embeddings via its built-in `ONNXMiniLM_L6_V2`, so no PyTorch is needed) |
| requests | 2.34.2 |

These match the brief's reference versions. I ran the project on Python 3.12 and got the same results on Python 3.11. The full package list is in `requirements.txt`.

## Reproduce

Run from the repository root:

1. `python -m venv .venv`
2. `.venv\Scripts\activate`
3. `pip install -r requirements.txt`
4. `python generate_data.py`
5. `python subscriber_clean.py`
6. `python recharge_clean.py`
7. `python store_and_query.py`
8. `python churn_model.py`
9. `python segments_and_revenue.py`
10. `python client_checks.py`
11. `python classify_tickets.py`
12. `python extract_tickets.py`
13. `python policy_rag.py`
14. `python copilot.py`

**Note:** step 13 downloads the embedding model (about 80 MB) the first time, and ChromaDB needs the **Microsoft Visual C++ Redistributable (x64)** installed.

## Part A

### 1. Set up and generate

- Virtual environment created and the allowed libraries installed; `requirements.txt` written with `pip freeze`.
- `.gitignore` lists `.env`, `.venv/` and `__pycache__/`.
- `generate_data.py` and `mock_llm.py` are committed without changes.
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
| Fixed city names: trimmed spaces, ignored case, mapped Bangalore → Bengaluru, Bombay → Mumbai, Madras → Chennai, Calcutta → Kolkata, New Delhi → Delhi, Hyd → Hyderabad | **892 values changed** (22 spellings → 7 cities) |
| Mapped auto_renew to Yes / No | **695 values changed** (6 spellings → 2) |
| Set every age outside 10–100 to missing | **6 values** |

| Result | Value |
|---|---|
| City | Mumbai 524, Delhi 436, Chennai 391, Bengaluru 386, Hyderabad 262, Pune 245, Kolkata 156 |
| auto_renew | No 1,355 / Yes 1,045 |
| Missing values left | 104 age, 114 payment_mode |
| Churned subscribers | 514 (21.42%) |

### 4. Clean recharges (`recharge_clean.py`)

| Rule | Rows / values changed |
|---|---|
| Removed exact duplicate rows | **60 rows** removed, 12,995 remain |
| Removed rows whose subscriber does not exist | **10 rows** removed, 12,985 remain |
| Lower-cased status | **5,099 values changed** (6 spellings → 3) |
| Converted amount_inr to numbers; values that could not be converted (e.g. `INR 498`) replaced with that subscriber's monthly_recharge_inr | **364 values** replaced |
| Read recharge_date as a date | **12,985 rows** |
| Copied plans.csv unchanged | **6 rows** |

| Result | Value |
|---|---|
| Status | success 11,442, failed 1,422, pending 121 |
| Total successful recharge amount | INR 6,457,573 |

Clean tables saved as `data/clean/subscribers.csv`, `data/clean/recharges.csv` and `data/clean/plans.csv`.

**No missing value was filled in Part A.** Missing values are filled later, inside the Part B pipeline after the train/test split, so test rows cannot affect how they are filled.

### 5. Store and query (`store_and_query.py`, `sql/queries.sql`)

The three clean tables are saved to `data/tataplay.db` with `sqlite3` and `DataFrame.to_sql`. The four queries in `sql/queries.sql` are run from Python and only count successful recharges.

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

pandas `groupby` check: Premium = 1,471,199 / 860.35 / 339, same as the SQL row.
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

An `INNER JOIN` keeps only subscribers who have at least one successful recharge, so these 76 would simply disappear from the result. No error or warning shows up, so the report would look complete even though they are missing.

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

Subscribers with rank 1: Bengaluru 10, Chennai 10, Delhi 5, Hyderabad 5, Kolkata 2, Mumbai 6, Pune 4. `ROW_NUMBER() = 1` is always exactly 1 per city.

Kolkata's first four rows (RANK / DENSE_RANK / ROW_NUMBER): TP00074 (6,876; ranks 1/1/1), TP00917 (6,876; ranks 1/1/2), TP00143 (6,582; ranks 3/2/3), TP01355 (6,582; ranks 3/2/4).

I would use `ROW_NUMBER()` for "the top spender per city" because it always gives exactly one subscriber per city (ties are broken by `subscriber_id`), while `RANK()` and `DENSE_RANK()` give rank 1 to every tied subscriber, so Kolkata would show two top spenders (TP00074 and TP00917) and Bengaluru ten.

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

Predicts which subscribers will cancel in April 2026, so the retention desk can call them first. Run `python churn_model.py` (step 8 above).

**Input:** `data/clean/subscribers.csv`, `data/clean/recharges.csv`

**Output:** `outputs/churn_model.joblib` (used in Part D), `outputs/churn_threshold.json`, `outputs/test_scores.csv` (used in Part C), `outputs/part_b_output.txt` (full run log)

### 1. Problem framing

| Question | Answer |
|---|---|
| Decision driven | Which subscribers get a retention offer before the April cycle |
| Who acts | The retention desk calls flagged subscribers with an offer; others get no action |
| Target column | `churned` (1 = cancelled in April 2026, 0 = stayed) |
| Target type | Category (binary classification) |
| Cost of an error | Missed churner: INR 1,200. Needless offer: INR 300 |

Class balance: **514 of 2,400 churned (21.42%)**.

### 2. Features, split and leakage

**Recharge features** (from clean recharges up to 2026-03-31): `n_success_6m`, `n_failed_6m` (0 if no rows) and `recency_days` (days since the last successful recharge). `recency_days` is missing for **76** subscribers.

Model inputs: 12 numeric and 4 categorical features (`city`, `plan_id`, `payment_mode`, `auto_renew`).

| Set | Rows | Churners |
|---|---:|---:|
| Train | 1,440 | 308 |
| Validation | 480 | 103 |
| Test | 480 | 103 |

The training set is used to fit the preprocessing and the models, the validation set to compare models and pick the threshold, and the test set only once at the end.

**Leakage.** The data dictionary's *Known when* column shows that `closure_request_logged` and `next_cycle_recharge_inr` are only known after a subscriber leaves, so I did not use either as a feature.

| Random forest (validation) | Accuracy | Churn F1 |
|---|---:|---:|
| With leakage columns | 0.983 | 0.961 |
| Without | 0.823 | 0.514 |

These two columns basically give away the answer, because a closure request and a blank next recharge only appear after the subscriber has already left. On 31 March we would not have either column, so this high score could never happen in real use.

### 3. Preprocessing

One `ColumnTransformer` is fitted on the training rows only and is part of every model pipeline: numeric → median imputer → `StandardScaler`; categorical → most-frequent imputer → `OneHotEncoder(handle_unknown="ignore")`.

| Output columns | Median age (imputer) | Mean tenure (scaler, train) | Mean tenure (all data) | Missing after transform |
|---:|---:|---:|---:|---:|
| 31 | 38.0 | 22.65 | 22.46 | 0 |

The two means are different because the scaler only learned from the training rows, not from all the data.

### 4. Baselines and overfitting (validation)

| Model | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Majority class ("stays") | 0.785 | 0.000 | 0.000 | 0.000 |
| Logistic regression | 0.833 | 0.646 | 0.495 | 0.560 |

| Model | Train accuracy | Validation F1 |
|---|---:|---:|
| Decision tree (no depth limit) | 1.000 | 0.459 |
| Random forest (100 trees) | 1.000 | 0.514 |

| max_depth | 1 | 2 | 3 | 4 | 5 | **6** | 7 | 8 | 9 | 10 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Train accuracy | 0.815 | 0.832 | 0.839 | 0.844 | 0.863 | **0.883** | 0.908 | 0.924 | 0.944 | 0.957 |
| Validation F1 | 0.434 | 0.413 | 0.408 | 0.422 | 0.529 | **0.545** | 0.488 | 0.489 | 0.468 | 0.440 |

Training accuracy keeps going up with depth, but validation F1 is best at depth 6 and then drops, so deeper trees are memorising the training rows instead of learning patterns that work on new data. A tree always picks the best split it can find and keeps splitting until every leaf is pure, so with no depth limit it ends up fitting single training subscribers.

### 5. Cross-validated tuning (training rows only)
`StratifiedKFold(5, shuffle=True, random_state=42)`, `GridSearchCV(scoring="f1")`.

| Model | Combinations | Fits | Best parameters | CV F1 (mean ± std) |
|---|---:|---:|---|---:|
| Logistic regression | 5 | 25 | C = 100 | 0.507 ± 0.035 |
| Random forest | 45 | 225 | max_depth 8, max_features 5, n_estimators 100 | 0.439 ± 0.061 |

Logistic regression is more consistent across the five folds (smaller std), so its results on new subscribers are easier to predict. Every C of 0.1 or more scores within 0.01 of the best.

### 6. Threshold and test evaluation

I tried thresholds from 0.10 to 0.90 (step 0.05) on the **validation set**. Cost = 1,200 × missed churners + 300 × needless offers. The lowest cost for each model is in bold.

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

**Chosen model: random forest at 0.30.** It has the lower validation cost and better precision and F1, so fewer calls go to subscribers who would have stayed anyway. Logistic regression catches a few more churners and is easier to explain, because each coefficient shows whether a feature raises or lowers risk, while the forest only ranks features by importance. Both models point to the same main drivers (support calls, days since the last recharge, tenure), so the desk can still explain the forest's score in plain words. I made this choice before opening the test set and did not change it afterwards.

| Test set (480 rows, 103 churners) | TN | FP | FN | TP | Precision | Recall | F1 | Cost (INR) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Random forest @ 0.30** | 310 | 67 | 29 | 74 | 0.525 | 0.718 | 0.607 | **54,900** |
| Logistic regression @ 0.20 | 275 | 102 | 17 | 86 | 0.457 | 0.835 | 0.591 | 51,000 |
| No action | | | | | | | | 123,600 |
| Offer everybody | | | | | | | | 113,100 |

The chosen model passes all three targets: cost INR 54,900 ≤ 74,160 (44% of the no-action cost), recall 0.718 ≥ 0.55 and F1 0.607 ≥ 0.50. My test counts are slightly different from the brief's reference (310/67/29/74 against 311/66/29/74), which is within the allowed tolerance.

### 7. Explanation, saving and scoring

| Random forest feature | Importance | Business meaning |
|---|---:|---|
| `num__support_calls_90d` | 0.196 | Many support calls mean the subscriber is unhappy |
| `num__recency_days` | 0.091 | A long gap since the last recharge means the subscriber is drifting away |
| `num__tenure_months` | 0.082 | Subscribers who have stayed longer are more likely to stay |
| `num__n_success_6m` | 0.079 | Regular recharges show a steady habit |
| `num__hd_hours_per_week` | 0.067 | More HD viewing means the subscriber gets more value from the pack |

| Logistic regression | Coefficient | Business meaning |
|---|---:|---|
| `support_calls_90d` | +1.075 | More support calls mean higher risk: fix the problem along with the offer |
| `tenure_months` | −0.511 | Newer subscribers are more likely to leave |
| `n_failed_6m` | +0.211 | Failed payments mean higher risk: helping fix the payment method can keep them |

- **Saved model:** `outputs/churn_model.joblib` reloaded with `joblib.load` gives the same test predictions and the same probabilities (maximum difference 0.0).
- **Scores:** `outputs/test_scores.csv` has 480 rows with columns `subscriber_id`, `churn_probability`, `churned`.
- **No test leakage:** no imputer, scaler, encoder, grid search or threshold search ever saw a test row.

**Order of use:** Train (fit preprocessing and models, cross-validation) → Validation (leakage check, model comparison, threshold and model choice) → Test (one final evaluation).

## Part C — Segments and Revenue at Risk

Groups subscribers into segments and ranks at-risk subscribers by how much revenue they could take with them. Run `python segments_and_revenue.py` (step 9 above).

**Input:** `data/clean/subscribers.csv`, `outputs/test_scores.csv` (from Part B)

**Output:** `outputs/segments.csv` (used in Part D), `outputs/retention_priority.csv` (used in Part D), `outputs/part_c_output.txt` (full run log)

### 1. K-means clustering

Features: `tenure_months`, `hours_watched_per_week`, `monthly_recharge_inr` for all 2,400 subscribers, scaled with `StandardScaler`. `KMeans(n_clusters=K, n_init=10, random_state=42)`.

| K | 2 | 3 | **4** | 5 | 6 | 7 | 8 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Inertia | 3728.2 | 2813.0 | **2193.9** | 1781.1 | 1502.5 | 1292.8 | 1191.4 |
| Silhouette | 0.420 | 0.346 | **0.340** | 0.343 | 0.344 | 0.364 | 0.336 |

**Chosen K = 4.** Inertia drops a lot up to K = 4 (by 915, then 619) and much less after it (413, then 279), so the elbow is at about 4. Silhouette scores for K = 3, 4 and 5 are almost the same (0.340–0.346), so I picked the one that makes the most business sense: K = 4 gives a clear At-Risk group and a clear Premium group, while K = 3 mixes light viewers with loyal ones and K = 5 splits new subscribers into two groups that would get the same action.

K = 8 always has lower inertia than K = 2 because with more centres every subscriber is closer to one of them, so inertia keeps falling as K grows. K = 2 has the best silhouette because two big groups are the easiest to separate, but two groups are too broad to act on. So neither number picks K on its own: inertia always prefers more clusters, silhouette here prefers too few, and I read both together with what is useful for the business.

### 2. Segment profiles

The `churned` column is only used to describe the segments, never to build them. Segment numbers are just labels and have no order.

| Segment | Name | Size | Mean tenure (months) | Mean hours / week | Mean recharge (INR) | Churn rate | Recommended action |
|---:|---|---:|---:|---:|---:|---:|---|
| 0 | Light Viewers | 593 | 23.6 | 7.1 | 301 | 22% | Content suggestions and value packs to increase viewing |
| 1 | Loyal Regulars | 543 | 34.2 | 22.2 | 560 | 13% | Offer HD or premium packs and add-ons |
| 2 | **Premium** | 480 | 34.2 | 33.6 | **942** | 11% | Priority service and loyalty rewards to keep these high-value subscribers |
| 3 | **At-Risk** | 784 | 6.3 | 14.9 | 514 | **33%** | Welcome check-in calls and a first-renewal offer |

**New subscriber** (tenure 4 months, 15 hours/week, INR 520): scaled with the same fitted scaler, then I worked out the Euclidean distance to each centre by hand.

| Segment | Light Viewers | Loyal Regulars | Premium | **At-Risk** |
|---|---:|---:|---:|---:|
| Distance | 1.71 | 2.09 | 3.12 | **0.15** |

The closest centre is At-Risk (segment 3), and `kmeans.predict` gives the same answer.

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

(sports_hours_per_week – channels_watched is 0.891, just below 0.9.)

**(b) Predicting `next_cycle_recharge_inr`** for subscribers who stayed (`churned = 0`), using seven features. Split 80/20 (`random_state=42`): 1,508 train and 378 test rows. Each model is a `StandardScaler` + model pipeline, and alpha was picked with `GridSearchCV(cv=5, scoring="r2")` on the training rows.

| Model | Best alpha | CV R² | Test R² | MAE (INR) | RMSE (INR) |
|---|---:|---:|---:|---:|---:|
| Linear regression | – | 0.994 | 0.993 | 20.2 | 24.7 |
| Ridge | 0.01 | 0.994 | 0.993 | 20.2 | 24.7 |
| Lasso | 0.1 | 0.994 | 0.993 | 20.1 | 24.6 |

**(c) Lasso** sets three coefficients to exactly zero: `tenure_months`, `hours_watched_per_week` and `channels_watched`. When two features carry almost the same information, like hours watched and HD hours (0.979), Lasso keeps one and drops the other, because dropping it barely increases the error. So a dropped feature here is repeated information, not necessarily an unimportant one.

**(d) Stability.** Coefficient of `hours_watched_per_week` across five random 80% samples of the training rows (standard deviation with `np.std`, ddof = 0):

| Pipeline | Coefficients | Std |
|---|---|---:|
| StandardScaler + LinearRegression | −5.73, −1.71, −4.84, −7.74, −4.73 | 1.95 |
| StandardScaler + Ridge(alpha=30) | 13.26, 15.55, 13.58, 13.02, 13.79 | **0.90** |

When features are strongly correlated, linear regression splits the credit between them almost randomly, so one coefficient can jump around and even get the wrong sign from sample to sample. So single coefficients should not be trusted here; Ridge shrinks them and keeps them steady.

### 4. Revenue at risk

For all 480 Part B test subscribers (including those who already left), the Ridge pipeline (alpha 0.01) predicts the next recharge, and `revenue_at_risk_inr = churn_probability × predicted_next_recharge_inr`. The top 15 are saved in `outputs/retention_priority.csv`.

- **Total revenue at risk (top 15):** INR 8,717
- **Actually churned:** 12 of 15 (the overall rate is 21%)
- **Segments:** 7 Premium, 6 At-Risk, 2 Loyal Regulars

These are test-set subscribers whose outcome we already know, so this list shows how the method works; it is not a test on future churners.

## Part D — Support Copilot

Builds the language-model side of the Copilot using the offline `mock_llm.py`, LangChain prompt templates and parsers, Pydantic checks and a ChromaDB vector store.

| Script | Task | Writes |
|---|---|---|
| `llm_client.py` | 1. Reliable chat client (`call_llm`) | – (used by the other scripts) |
| `client_checks.py` | 1. Client demonstrations | `outputs/client_checks_output.txt` |
| `classify_tickets.py` | 2. Prompt design and few-shot classification | `outputs/ticket_classification.csv`, `outputs/classify_tickets_output.txt` |
| `extract_tickets.py` | 3. Checked extraction with retry | `outputs/ticket_extractions.jsonl`, `outputs/extract_tickets_output.txt` |
| `policy_rag.py` | 4. Policy assistant with retrieval (RAG) | `outputs/rag_eval.csv`, `outputs/policy_rag_output.txt` |
| `copilot.py` | 5. Retention Copilot | `outputs/retention_briefs.jsonl`, `outputs/copilot_output.txt` |
| `features.py` | Shared feature code, used by `churn_model.py` and `copilot.py` | – |

Run in this order (steps 10–14 of Reproduce):

```bash
python client_checks.py
python classify_tickets.py
python extract_tickets.py
python policy_rag.py
python copilot.py
```

### 1. A reliable client for the chat API

`call_llm(messages, temperature=0.0, max_tokens=300)` in `llm_client.py`:

- builds the `Authorization: Bearer …` and `Content-Type: application/json` headers and the payload (`model` = `openai/gpt-4o-mini`, `messages`, `temperature`, `max_tokens`);
- sends it with `mock_llm.post(mock_llm.URL, headers=…, json=…)` and returns the reply text only when the status is 200;
- retries only on **429**, at most 3 times, waiting `BASE_DELAY × 2**n` seconds before retry n (n = 0, 1, 2; `BASE_DELAY = 0.05`);
- stops with a clear error, without retrying, for **400, 401 and 404**;
- prints a note when `finish_reason` is `"length"` (the reply was cut short by `max_tokens`).

Every function has a docstring.


**Switching to a real endpoint.** The client uses the offline mock by default. To use the real OpenRouter API, set two environment variables; the code does not change:

```bash
export LLM_MODE=live
export OPENROUTER_API_KEY=<your key>
```

In live mode, the same `call_llm` sends the request with `requests.post` to `https://openrouter.ai/api/v1/chat/completions` and reads the key from the environment. No key is written in the code, and `.env` is in `.gitignore`. No live call is made in this project.

**Demonstrations** (`python client_checks.py`, with `mock_llm.reset()` before each):

| Check | Result |
|---|---|
| (a) Request with no Authorization header | 401: the client stops with "Unauthorized" and does not retry |
| (a) Request to a wrong URL | 404: the client stops with "Not found" and does not retry |
| (b) `max_tokens=3` | Reply "I am", `finish_reason` = `length` (the client prints a note) |
| (c) "What is my name?" alone | "I do not know your name." |
| (c) Same question after "My name is Asha." and an assistant reply in the same `messages` list | "Your name is Asha." |
| (d) 30 calls in a loop after a reset | 3 rate-limited responses recovered, 33 calls to `post` in total |

The model has no memory: each call is separate, so earlier messages have to be sent again inside `messages`.

### 2. Prompt design and few-shot classification

The classifier is `ChatPromptTemplate.from_messages([("system", …), ("human", "{ticket}")]) | ask_llm | StrOutputParser()`. `ask_llm` is a small function that turns the prompt into chat messages with `.to_messages()` (system / human / ai become system / user / assistant), calls `call_llm` and returns the text.

| Prompt | System message |
|---|---|
| Weak | `TICKET CLASSIFIER. Classify the ticket.` |
| Strong zero-shot | `TICKET CLASSIFIER.` + role (support-desk assistant for Tata Play) + task + the four allowed labels + "Respond with only the label." + "Do not create new labels." |
| Few-shot | The strong prompt + the 13 examples from `few_shot_examples.csv`, each written as `Ticket: <text>` / `Label: <label>` |

Results on the 146 readable tickets (the four `...` tickets removed), with `mock_llm.reset()` before each run:

| Prompt | Valid labels | Correct | Accuracy | Rate limits recovered |
|---|---:|---:|---:|---:|
| Weak | 0 of 146 | 0 | 0.00% | 18 |
| Zero-shot | 146 of 146 | 123 | 84.25% | 18 |
| **Few-shot** | 146 of 146 | **142** | **97.26%** | 18 |

The weak prompt never gives just a label; it answers in a full sentence ("This looks like a cancellation ticket because…"), so none of its answers count as valid. `outputs/ticket_classification.csv` has `ticket_id`, `true_category`, `zero_shot` and `few_shot` for all 146 tickets.

**The four tickets few-shot still gets wrong:**

| Ticket | True | Predicted | Text |
|---|---|---|---|
| T0041 | plan_change | billing | My last recharge went through fine, now I want to move to the Premium plan. |
| T0094 | cancellation | signal | I want to cancel my subscription because the picture keeps freezing. |
| T0110 | signal | cancellation | I do not want to cancel, but there is no signal since last night. |
| T0136 | signal | cancellation | I do not want to cancel, but there is no signal since last night. Please help. |

**What they have in common:** each ticket mentions **two intents**: the customer's real request, plus a second topic that is only background or that the customer even says they don't want ("I do not want to cancel").

**How I would fix them:** I would add a **rule to the prompt**: "pick the label for the customer's **main request**, and ignore anything they say they do not want". I would also add two or three of these **two-intent tickets** with their correct labels to the **few-shot examples**, so the model learns which intent matters.

**When chain-of-thought is worth it:** Chain-of-thought ("think step by step") is worth the extra tokens when the answer needs **several steps of reasoning**, like working out a refund amount or checking a subscriber against several policy rules. It is **not needed here**, because each ticket only needs **one label**, few-shot already gets **97.26%** right, and step-by-step text would cost **many more tokens** and break the "only the label" format.

### 3. Checked structured extraction with retry

```python
class TicketRecord(BaseModel):
    subscriber_id: Optional[str] = None
    category: Literal["billing", "signal", "plan_change", "cancellation", "other"]
    urgency: int = Field(ge=1, le=5)
    wants_refund: bool
```

**What Pydantic does with three hand-made inputs:**

| Input | Result | Field | Error type |
|---|---|---|---|
| `urgency="3"` | Converted to the integer `3` | – | – |
| `urgency=9` | `ValidationError` | `urgency` | `less_than_equal` |
| `category="refund"` | `ValidationError` | `category` | `literal_error` |

**The chain:** `prompt | ask_llm | PydanticOutputParser(pydantic_object=TicketRecord)`.
- **System message:** starts with `TICKET EXTRACTOR` and contains `parser.get_format_instructions()`, added with the prompt's `partial` method.
- **Human message:** only the ticket text, with nothing added.

**Retry and safe failure.** If the parser raises `OutputParserException`, the bad reply is added as an assistant message, followed by a user message `VALIDATION ERROR: <error text>`, and the model is asked again, up to 2 times. If it still fails, the ticket is marked `manual_review` and the run continues.

All 150 tickets, in file order after `mock_llm.reset()`:

| Outcome | Tickets |
|---|---:|
| Valid on the first try | 118 |
| Valid after one retry | 28 |
| `manual_review` (T0018, T0059, T0104, T0141: the four `...` tickets) | 4 |

| First-try failure | Count |
|---|---:|
| Not valid JSON: reply wrapped in extra chat text | 12 |
| Not valid JSON: unreadable `...` ticket | 4 |
| Valid JSON but breaks the schema: urgency 7 (outside 1–5) | 6 |
| Valid JSON but breaks the schema: category not in the allowed list | 10 |
| **Total** | **32** |

- **Rate limits:** 23 rate-limited responses recovered.
- **The 146 valid records:** 31 have `wants_refund` true, and 75 have a null `subscriber_id` (no ID in the ticket).
- **Output:** `outputs/ticket_extractions.jsonl` has one line per ticket with `ticket_id`, `status`, `attempts` and `record` (from `model_dump_json()`, or `null`).

**What happens to `manual_review` tickets in production:** they would go to a human agent's queue along with the ticket text and the last error, so no customer request is lost and the rest of the batch keeps running. Empty tickets like `...` should also get an automatic reply asking the customer to describe the problem, and if the number of `manual_review` tickets starts going up, that is a sign the prompt or the model needs fixing.

### 4. Policy assistant with retrieval (RAG)

`python policy_rag.py` writes `outputs/rag_eval.csv` and `outputs/policy_rag_output.txt`.

**(a) Chunking.** `chunk_text(text, size=400, overlap=60)` starts a new chunk every 340 characters (0, 340, 680, …) and takes `text[start:start+size]`. It only starts a chunk while `start + overlap < len(text)`, so no chunk is made only of text the previous chunk already had.

| Policy file | Chunks |
|---|---:|
| cancellation_policy.txt | 2 |
| plan_change_policy.txt | 3 |
| recharge_and_refund_policy.txt | 3 |
| retention_offers_policy.txt | 3 |
| technical_support_policy.txt | 2 |
| **Total** | **13** |

**(b) Embedding and storage.** `chromadb.Client()` (in memory) holds a collection made with `metadata={"hnsw:space": "cosine"}`. Each chunk has a unique id (`<file>#<n>`) and metadata `{source, chunk}`. Embeddings come from Chroma's built-in **`embedding_functions.ONNXMiniLM_L6_V2()`**, which runs the all-MiniLM-L6-v2 model without PyTorch; it downloads by itself (about 80 MB) on the first run. `retrieve(query, k=3)` returns `source`, `similarity` (= 1 − cosine distance) and `text`.

**(c) Retrieval check** on the 16 questions in `policy_eval.csv` (12 answerable, 4 unanswerable):

| Measure | Result |
|---|---|
| Correct file in the top 3 | 12 of 12 |
| Correct top-1 file | 12 of 12 |
| Top-1 similarity, answerable | 0.334 to 0.637 (mean 0.514) |
| Top-1 similarity, unanswerable | 0.069, −0.047, 0.295, 0.304 |
| Keyword baseline top-1 correct | 9 of 12 |

The keyword baseline lower-cases the text, keeps the words from `re.findall(r"[a-z]+", …)` except those in `mock_llm.STOP`, and picks the file that shares the most words with the question (ties go to the file that comes first alphabetically).

**Why meaning-based search beats keywords, and the closest unanswerable question:** Customers use **different words** from the policy text ("top-up money … get it back" vs "amount is debited … returned", or "picture keeps breaking up" vs "pixelation"), so keyword matching finds few shared words, while **embeddings still match them by meaning**. The unanswerable question closest to looking answerable is **"Is international roaming available on the mobile app?"** (**0.304**, nearest file `plan_change_policy.txt`), because it sounds like a normal question about a service feature even though **no policy talks about roaming**.

**(d) Threshold and grounding.** The cut-off is the midpoint between the lowest answerable score (0.334) and the highest unanswerable score (0.304): **0.319**. **Honest margin:** the gap is only 0.030, so a slightly different embedding setup could push a borderline question (roaming at 0.304 or the picture question at 0.334) to the wrong side. In this run nothing flipped: all 12 answerable questions are above the cut-off and all 4 unanswerable ones are below it.

If the best score is below the cut-off, `answer(question)` returns exactly `I don't have enough information to answer that.` without calling the model. Otherwise it sends two messages:
- **System message:** starts with `POLICY ASSISTANT` and tells the model to answer only from the context below, or say it does not have enough information.
- **User message:** `CONTEXT:`, then the three chunks, each with `[<file name>]` on its own line above it and blank lines between them, then `QUESTION:` and the question.

`answer` returns the reply and its sources.

| Prompt | Result on the 16 questions |
|---|---|
| Grounded, with the cut-off | 12 of 12 answers contain the expected fact; 4 of 4 unanswerable questions get the fallback sentence |
| Ungrounded (`POLICY ASSISTANT. Answer the question.`, no cut-off) | Every question gets the same confident made-up answer: "As of my last update, this is usually processed within 3 working days and the fee is typically INR 500." |

The fact check ignores line breaks, because a chunk can cut a sentence in the middle. `outputs/rag_eval.csv` has `question`, `expected_file`, `top1_source`, `top1_similarity`, `hit_at_3`, `grounded_answer` and `ungrounded_answer`.

**(e) Chunk size matters** (the 12 answerable questions):

| Chunking | Chunks | Expected fact in the top-3 chunks | Grounded answers with the fact |
|---|---:|---:|---:|
| 400 / 60 | 13 | 12 of 12 | 12 of 12 |
| 200 / 30 | 25 | 11 of 12 | 8 of 12 |

**Why smaller chunks lost information:** A **200-character chunk** often **cuts a policy sentence in half**, so the words that match the question and the fact that answers it end up in **different chunks**. The search then returns pieces that look related but **no longer contain the fact**, so the answer misses it (for example "A ree add-on pack for 2 months." instead of the downgrade rule).

### 5. The Retention Copilot

`python copilot.py` runs `build_brief(subscriber_id)` for the 15 subscribers in `outputs/retention_priority.csv` and writes `outputs/retention_briefs.jsonl` and `outputs/copilot_output.txt`.

For each subscriber, `build_brief`:
1. **Reads facts with SQL.** It gets `tenure_months` and the number of failed recharges up to 2026-03-31 from `data/tataplay.db`, using a `LEFT JOIN` with `COALESCE(SUM(…), 0)` so an empty sum counts as 0. It then builds the full feature row with `add_recharge_features` from **`features.py`** (the same function `churn_model.py` uses) and turns SQLite `None` values into `NaN`.
2. **Gets the churn probability** from the priority file, scores the subscriber again with `outputs/churn_model.joblib`, and checks that the two match to 4 decimals (all 15 do). It sets `risk_band`: High if at least 0.40, Medium if at least 0.20, otherwise Low.
3. **Reads the segment** from `outputs/segments.csv`.
4. **Finds the top 3 policy chunks** for `retention offer for a {risk_band} risk subscriber with {tenure_months} months tenure and {n_failed} failed recharges`.
5. **Calls the model.**
   - **System message:** starts with `RETENTION BRIEF` and asks for one JSON object using only the policy context.
   - **User message:** `FACTS:` with `subscriber_id`, `risk_band`, `tenure_months`, `failed_recharges_6m` (both as integers) and `segment`, then a blank line, `POLICY CONTEXT:` and the three chunks, each with `[<file name>]` above it.
6. **Checks the reply** with the Pydantic model `RetentionBrief`, using the same parse-and-retry steps as task 3. It then checks that the returned `subscriber_id` and `risk_band` match the ones sent, and that `policy_source` is a real policy file.

| Result | Count |
|---|---|
| Valid and consistent briefs | 15 of 15 |
| Briefs following the policy rule, all citing `retention_offers_policy.txt` | 15 of 15 |
| Risk band | 14 High, 1 Medium |
| Auto-renew setup call and 7 day grace extension | 4 |
| Loyalty discount of 15 percent | 4 |
| Free add-on pack for 2 months | 6 |
| No retention offer applies | 1 |

TP01015 has a churn probability of 0.4021, just above the 0.40 cut-off, so it counts as High here (14 High / 1 Medium). These counts match this project's own probabilities and the rule below.

**The rule, from `retention_offers_policy.txt`:**

| Condition (checked in this order) | Offer | Subscribers |
|---|---|---:|
| High and 3 or more failed recharges | Auto-renew setup call and 7 day grace extension | 4 |
| High and tenure of 12 months or more | Loyalty discount of 15 percent on the next three recharges | 4 |
| High (otherwise) | Free add-on pack for 2 months | 6 |
| Medium or Low | No retention offer applies | 1 |

| Subscriber | Probability | Band | Tenure | Failed | Segment | Offer |
|---|---:|---|---:|---:|---|---|
| TP00798 | 0.8176 | High | 13 | 3 | Premium | Setup call and grace extension |
| TP02346 | 0.7270 | High | 52 | 4 | Premium | Setup call and grace extension |
| TP02228 | 0.5828 | High | 22 | 1 | Premium | 15 percent discount |
| TP00923 | 0.5319 | High | 46 | 1 | Premium | 15 percent discount |
| TP00986 | 0.7046 | High | 0 | 0 | At-Risk | Free add-on pack |
| TP00453 | 0.5758 | High | 6 | 1 | At-Risk | Free add-on pack |
| TP00061 | 0.6887 | High | 0 | 0 | At-Risk | Free add-on pack |
| TP01620 | 0.6533 | High | 5 | 1 | At-Risk | Free add-on pack |
| TP00188 | 0.6572 | High | 38 | 3 | Loyal Regulars | Setup call and grace extension |
| TP02317 | 0.4429 | High | 34 | 2 | Premium | 15 percent discount |
| TP01548 | 0.3662 | Medium | 34 | 2 | Premium | No offer |
| TP01015 | 0.4021 | High | 16 | 2 | Premium | 15 percent discount |
| TP00834 | 0.6513 | High | 10 | 2 | At-Risk | Free add-on pack |
| TP00447 | 0.4435 | High | 1 | 0 | At-Risk | Free add-on pack |
| TP02113 | 0.7454 | High | 50 | 3 | Loyal Regulars | Setup call and grace extension |

### Written answers (where to find them)

| Brief asks for | Section |
|---|---|
| README note on the `LLM_MODE=live` switch | 1 — Switching to a real endpoint |
| The four client demonstrations | 1 — Demonstrations table |
| What the four few-shot errors have in common, and a fix | 2 — under the error table |
| When chain-of-thought is worth its cost | 2 — When chain-of-thought is worth it |
| Field and error type for the three Pydantic inputs | 3 — first table |
| Outcome counts, kinds of first-try failure, production handling | 3 — tables and the production paragraph |
| Which embedding function was used | 4b |
| Meaning vs keywords, and the closest unanswerable question | 4c |
| Threshold, honest margin, and whether anything flipped | 4d |
| Why smaller chunks lost information | 4e |
| Valid briefs, counts per band and per action, the rule table | 5 |
| At least four limitations | Limitations and Next Steps |

## Limitations and Next Steps

**Limitations**
1. **Made-up data.** Everything comes from `generate_data.py`, so real Tata Play data would be messier and the results would change.
2. **One time period.** The churn model only uses data up to March 2026 and one April outcome; it was never checked on a later month.
3. **Mock model, not a real LLM.** `mock_llm.py` follows fixed rules, so the Part D numbers show that the pipeline works, not how a real model would score.
4. **Priority list from known outcomes.** The 15 briefs use test subscribers whose outcome is already known, so they show the method rather than predict future churners.
5. **Small gap at the RAG cut-off.** Only about 0.03 separates answerable from unanswerable questions, and the cut-off was set on the same 16 questions it is reported on.
6. **Two-intent tickets.** Tickets that mention two topics are still misclassified, and the `other` category is never used.

**Next steps**
1. Switch to a real model with `LLM_MODE=live` and re-run Part D on new tickets and questions.
2. Retrain and re-check the churn model on a later month before using it for real calls.
3. Add more test questions and set the RAG cut-off on a separate set of questions.
4. Add two-intent examples to the few-shot prompt, and send `manual_review` tickets to a human queue.