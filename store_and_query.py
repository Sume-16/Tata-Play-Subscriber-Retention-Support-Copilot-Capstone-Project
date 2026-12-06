import sqlite3
import pandas as pd

# 1. Save the three clean tables into data/tataplay.db
con = sqlite3.connect("data/tataplay.db")

subscribers = pd.read_csv("data/clean/subscribers.csv")
recharges = pd.read_csv("data/clean/recharges.csv")
plans = pd.read_csv("data/clean/plans.csv")

subscribers.to_sql("subscribers", con, if_exists="replace", index=False)
recharges.to_sql("recharges", con, if_exists="replace", index=False)
plans.to_sql("plans", con, if_exists="replace", index=False)
print("Saved subscribers, recharges and plans to data/tataplay.db")

# 2. Read the 4 queries from sql/queries.sql
with open("sql/queries.sql", encoding="utf-8") as f:
    sql_text = f.read()

code_lines = [line for line in sql_text.splitlines() if not line.strip().startswith("--")]
sql_code = "\n".join(code_lines)

queries = [q.strip() for q in sql_code.split(";") if q.strip()]
if len(queries) != 4:
    raise ValueError(f"Expected 4 queries in sql/queries.sql but found {len(queries)}")
q1, q2, q3, q4 = queries

# Q1 - revenue by plan
print("\nQ1 - Revenue by plan")
q1_result = pd.read_sql(q1, con)
print(q1_result)

# Check the Premium row with a pandas groupby
success = recharges[recharges["status"] == "success"]
merged = success.merge(subscribers[["subscriber_id", "plan_id"]], on="subscriber_id")
merged = merged.merge(plans[["plan_id", "plan_name"]], on="plan_id")
check = merged.groupby("plan_name")["amount_inr"].agg(["sum", "mean"])
check["subscribers"] = merged.groupby("plan_name")["subscriber_id"].nunique()
print("\npandas check for Premium:")
print(check.loc["Premium"].round(2))

# Q2 - subscribers who never successfully recharged
print("\nQ2 - Never successfully recharged")
q2_result = pd.read_sql(q2, con)
print("Subscribers:", len(q2_result))
print("With tenure_months = 0:", (q2_result["tenure_months"] == 0).sum())

# Q3 - ranking within a city
print("\nQ3 - Ranking within a city")
q3_result = pd.read_sql(q3, con)
rank1 = q3_result[q3_result["rnk"] == 1].groupby("city").size()
rownum1 = q3_result[q3_result["row_num"] == 1].groupby("city").size()
rank1_text = ", ".join(f"{city} {count}" for city, count in rank1.items())
rownum_text = "always exactly 1 per city" if (rownum1 == 1).all() else "NOT 1 in every city"
print(f"subscribers with rank 1 - {rank1_text}, while ROW_NUMBER() = 1 is {rownum_text}.")

kolkata = q3_result[q3_result["city"] == "Kolkata"].head(4)
kolkata_text = ", ".join(
    f"{r.subscriber_id} ({int(r.total):,}; ranks {r.rnk}/{r.dense_rnk}/{r.row_num})"
    for r in kolkata.itertuples()
)
print(f"Kolkata's first four rows: {kolkata_text}.")

# Q4 - running total for TP00010
print("\nQ4 - Running total for TP00010")
q4_result = pd.read_sql(q4, con)
print(q4_result)

con.close()