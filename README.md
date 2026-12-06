# Tata Play Subscriber Retention & Support Copilot

## Overview
An internal tool for a fictional Tata Play retention and support team, built in four connected Parts:

| Part | What it does | Main output |
|---|---|---|
| A | Audits and cleans the raw exports and stores them in SQLite | `data/clean/*.csv`, `data/tataplay.db` |
| B | Predicts which subscribers will churn next month | `outputs/churn_model.joblib`, `outputs/test_scores.csv` |
| C | Segments subscribers and ranks revenue at risk | `outputs/segments.csv`, `outputs/retention_priority.csv` |
| D | Ticket classifier, ticket extraction, policy Q&A (RAG) and retention briefs | `outputs/ticket_classification.csv`, `outputs/ticket_extractions.jsonl`, `outputs/rag_eval.csv`, `outputs/retention_briefs.jsonl` |

All data is synthetic and fictional, produced by `generate_data.py`. Every language-model call goes through the offline `mock_llm.py` (no API key or network needed). `generate_data.py` and `mock_llm.py` are used **unmodified**. Monetary values are in INR.

**Environment:** Python 3.11 · pandas 3.1.1 · numpy 2.4.6 · scikit-learn 1.9.1 · joblib 1.6.0 · pydantic 2.14.4 · langchain-core 1.8.4 · chromadb 1.5.9
## Reproduce

Run from the repository root:

1. `python -m venv .venv`
2. `.venv\Scripts\activate` (Windows) or `source .venv/bin/activate` (Mac/Linux)
3. `pip install -r requirements.txt`
4. `python generate_data.py`
5. `python subscriber_clean.py`
6. `python recharge_clean.py`
7. `python store_and_query.py`
8. _Part B, C and D commands will be added here_

Step 4 must print exactly: `generated: subscribers=2415 recharges_raw=13055 tickets=150 policy_files=5`

## Part A

**Target:** clean the raw exports and store the three cleaned modelling tables in `data/tataplay.db` for Parts B, C and D.

| File | What it does |
|---|---|
| `subscriber_clean.py` | Audits and cleans `data/raw/subscribers.csv` → `data/clean/subscribers.csv` |
| `recharge_clean.py` | Audits and cleans `data/raw/recharges.csv` → `data/clean/recharges.csv`, and copies `plans.csv` unchanged |
| `store_and_query.py` | Writes the three clean tables (`subscribers`, `recharges`, `plans`) to `data/tataplay.db` and runs `sql/queries.sql` |
| `sql/queries.sql` | The four SQL queries (Q1–Q4) |

### A.1 Before: audit of the raw data

**subscribers.csv:** 2,415 rows × 17 columns

| Column | Type | Missing | % |
|---|---|---:|---:|
| subscriber_id, city, plan_id, auto_renew, closure_request_logged | text | 0 | 0.00 |
| tenure_months, add_on_count, monthly_recharge_inr, channels_watched, support_calls_90d, churned | int64 | 0 | 0.00 |
| hours_watched_per_week, hd_hours_per_week, sports_hours_per_week | float64 | 0 | 0.00 |
| age | float64 | 99 | 4.10 |
| payment_mode | text | 116 | 4.80 |
| next_cycle_recharge_inr | float64 | 516 | 21.37 |

**recharges.csv:** 13,055 rows × 6 columns. All six columns (`recharge_id`, `subscriber_id`, `recharge_date`, `amount_inr`, `status`, `channel`) are text, with 0 missing. `amount_inr` is text because some values look like `INR 299`.

| Problem found | subscribers | recharges |
|---|---:|---:|
| Exact duplicate rows | 15 | 60 |
| Distinct IDs | 2,400 `subscriber_id` | 12,995 `recharge_id` |
| Impossible `age` (outside 10–100) | 6 | – |
| Raw `city` spellings (e.g. Bangalore, Bombay, Hyd, `BENGALURU `) | 22 | – |
| Raw `auto_renew` spellings (Yes, yes, Y, No, no, N) | 6 | – |
| Blank `next_cycle_recharge_inr` | 516 | – |
| `amount_inr` not a plain number | – | 366 |
| Raw `status` spellings (success, Success, SUCCESS, failed, FAILED, pending) | – | 6 |
| `subscriber_id` not found in subscribers | – | 10 |


### A.2 Cleaning: what changed

**subscriber_clean.py**

| Rule | Result |
|---|---|
| Removed exact duplicates | 15 rows removed (2,415 → **2,400**) |
| City: trimmed spaces, ignored case, mapped Bangalore→Bengaluru, Bombay→Mumbai, Madras→Chennai, Calcutta→Kolkata, New Delhi→Delhi, Hyd→Hyderabad | 22 spellings → **7 cities** |
| `auto_renew` mapped to Yes / No | 6 spellings → **2** (Yes / No) |
| `age` outside 10–100 set to missing | 6 values |

**recharge_clean.py**

| Rule | Result |
|---|---|
| Removed exact duplicates | 60 rows removed (13,055 → 12,995) |
| Removed rows with an unknown `subscriber_id` | 10 rows removed (→ **12,985**) |
| Lower-cased `status` | 6 spellings → **3** (success / failed / pending) |
| `amount_inr` converted to numbers; text like `INR 299` rebuilt as the subscriber's `monthly_recharge_inr` | **364** rebuilt (the other 2 of the 366 were in removed duplicates) |
| `recharge_date` parsed as a date | Stored as real dates, so they sort correctly |

---

### A.3 After: the clean data

| City | Mumbai | Delhi | Chennai | Bengaluru | Hyderabad | Pune | Kolkata | **Total** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Subscribers | 524 | 436 | 391 | 386 | 262 | 245 | 156 | **2,400** |

- `auto_renew`: No **1,355** / Yes **1,045**
- Churned: **514 (21.42%)**
- Recharge status: success **11,442** · failed **1,422** · pending **121**
- Total successful recharge amount: **INR 6,457,573**
- Still missing: **104** `age`, **114** `payment_mode`

**No missing values were filled in Part A.** Filling them now would use statistics from the whole dataset, including future test rows, and leak them into training. Imputation happens inside the Part B pipeline, after the train/test split.

**Note:** `next_cycle_recharge_inr` is only known after the next billing cycle, which is why it is blank for subscribers who left. It must never be used as a feature to predict churn.

---

### A.4 Store and query

`store_and_query.py` writes the three clean tables to `data/tataplay.db` with `DataFrame.to_sql` and runs the four queries in `sql/queries.sql`. Only successful recharges are used. All four results match the brief exactly.

Recharges have no `plan_id`, so a recharge reaches its plan through the subscriber: `recharges → subscribers → plans`.

#### Q1 · Revenue by plan (`INNER JOIN`)

| Plan | Revenue (INR) | Avg (INR) | Subscribers |
|---|---:|---:|---:|
| Premium | 1,471,199 | 860.35 | 339 |
| Standard | 1,323,622 | 492.60 | 559 |
| Standard HD | 1,283,471 | 645.61 | 407 |
| Premium Plus | 1,262,398 | 1,075.30 | 228 |
| Basic | 782,554 | 326.61 | 493 |
| Basic Lite | 334,329 | 224.83 | 298 |

A pandas `groupby("plan_name")` in `store_and_query.py` gives the same Premium row (1,471,199 / 860.35 / 339). The six revenues add up to INR 6,457,573, matching the cleaned total.

#### Q2 · Never successfully recharged (`LEFT JOIN … IS NULL`)

**76** subscribers, of whom **68** have `tenure_months = 0`. The `status = 'success'` filter sits in the `ON` clause, so the `LEFT JOIN` keeps every subscriber.

An `INNER JOIN` only returns subscribers who have at least one matching successful recharge, so these 76 would have no matching row and be dropped from the result. No error or warning appears, so the report would look complete while quietly missing them.

#### Q3 · Ranking within a city (window functions)

| City | Bengaluru | Chennai | Delhi | Hyderabad | Kolkata | Mumbai | Pune |
|---|---:|---:|---:|---:|---:|---:|---:|
| `RANK() = 1` | 10 | 10 | 5 | 5 | 2 | 6 | 4 |
| `ROW_NUMBER() = 1` | 1 | 1 | 1 | 1 | 1 | 1 | 1 |

Subscribers with rank 1: Bengaluru 10, Chennai 10, Delhi 5, Hyderabad 5, Kolkata 2, Mumbai 6, Pune 4, while `ROW_NUMBER() = 1` is always exactly 1 per city.

| Kolkata | Total (INR) | RANK | DENSE_RANK | ROW_NUMBER |
|---|---:|---:|---:|---:|
| TP00074 | 6,876 | 1 | 1 | 1 |
| TP00917 | 6,876 | 1 | 1 | 2 |
| TP00143 | 6,582 | 3 | 2 | 3 |
| TP01355 | 6,582 | 3 | 2 | 4 |

I would use `RANK() = 1` for "the top spender per city" because it returns every subscriber tied for the highest total, whereas `ROW_NUMBER()` keeps only one of the tied leaders and silently drops the rest (TP00917 in Kolkata), and `DENSE_RANK()` closes the gaps after ties, so any "top N" list built on it returns more than N people.

#### Q4 · Running total for TP00010 (`SUM() OVER`)

| recharge_id | Date | Amount | Running total |
|---|---|---:|---:|
| R000053 | 2025-10-15 | 498 | 498 |
| R000055 | 2025-12-15 | 498 | 996 |
| R000056 | 2026-01-15 | 498 | 1,494 |
| R000057 | 2026-02-15 | 498 | 1,992 |
| R000058 | 2026-03-13 | 498 | **2,490** |

5 rows ending at **2,490**. November (R000054) is missing because that recharge failed.


