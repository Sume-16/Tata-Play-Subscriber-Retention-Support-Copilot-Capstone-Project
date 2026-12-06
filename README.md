# Tata Play Subscriber Retention & Support Copilot
## Overview
An internal tool for a fictional Tata Play retention and support team, built in four connected Parts:

| Part | What it does | Outputs |
|---|---|---|
| A | Audit, clean and store the raw data; SQL queries | `data/clean/subscribers.csv`, `data/clean/recharges.csv`, `data/clean/plans.csv`, `data/tataplay.db`, `sql/queries.sql` |
| B | Churn prediction | `outputs/churn_model.joblib`, `outputs/test_scores.csv` |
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
**subscribers.csv:** 
shape (2,415, 17)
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

**recharges.csv:** 
shape (13,055, 6)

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

