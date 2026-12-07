# copilot.py - Part D, Task 5: the Retention Copilot
import json
import os
import sqlite3
from typing import Literal
import joblib
import numpy as np
import pandas as pd
from langchain_core.exceptions import OutputParserException
from langchain_core.output_parsers import PydanticOutputParser
from pydantic import BaseModel
import mock_llm
from features import FEATURES, add_recharge_features
from llm_client import call_llm, reset_stats
from policy_rag import POLICY_DIR, retrieve

MAX_RETRIES = 2
POLICY_FILES = set(os.listdir(POLICY_DIR))

con = sqlite3.connect("data/tataplay.db")
model = joblib.load("outputs/churn_model.joblib")
priority = pd.read_csv("outputs/retention_priority.csv").set_index("subscriber_id")
segments = pd.read_csv("outputs/segments.csv").set_index("subscriber_id")

class RetentionBrief(BaseModel):
    """The brief the retention desk receives for one subscriber."""
    subscriber_id: str
    risk_band: Literal["High", "Medium", "Low"]
    recommended_action: str
    policy_source: str

parser = PydanticOutputParser(pydantic_object=RetentionBrief)
SYSTEM = ("RETENTION BRIEF. You write a retention brief for the Tata Play retention desk. "
          "Reply with one JSON object only, and use only the policy context below.\n"
          + parser.get_format_instructions())

FACTS_SQL = """
SELECT s.tenure_months,
       COALESCE(SUM(CASE WHEN r.status = 'failed' THEN 1 ELSE 0 END), 0) AS n_failed
FROM subscribers AS s
LEFT JOIN recharges AS r
       ON r.subscriber_id = s.subscriber_id
      AND r.recharge_date <= '2026-03-31'
WHERE s.subscriber_id = ?
GROUP BY s.subscriber_id
"""

def risk_band(probability):
    """High if the churn probability is at least 0.40, Medium if at least 0.20, otherwise Low."""
    if probability >= 0.40:
        return "High"
    return "Medium" if probability >= 0.20 else "Low"

def feature_row(subscriber_id):
    """Build the subscriber's full feature row from SQLite with the shared Part B feature function."""
    subscriber = pd.read_sql("SELECT * FROM subscribers WHERE subscriber_id = ?", con, params=[subscriber_id])
    recharges = pd.read_sql("SELECT * FROM recharges WHERE subscriber_id = ?", con, params=[subscriber_id])
    return add_recharge_features(subscriber, recharges).replace({None: np.nan})


def check_brief(brief, facts):
    """Consistency checks: same subscriber_id and risk_band as sent, and a real policy file as source."""
    problems = []
    if brief.subscriber_id != facts["subscriber_id"]:
        problems.append("subscriber_id differs")
    if brief.risk_band != facts["risk_band"]:
        problems.append("risk_band differs")
    if brief.policy_source not in POLICY_FILES:
        problems.append(f"unknown policy_source {brief.policy_source}")
    return problems

def build_brief(subscriber_id):
    """Collect the facts for one subscriber, retrieve policy, ask the model and validate the brief."""
    # (i) facts from SQLite, and the full feature row for re-scoring
    tenure, n_failed = pd.read_sql(FACTS_SQL, con, params=[subscriber_id]).iloc[0]
    row = feature_row(subscriber_id)
    assert int(row["n_failed_6m"].iloc[0]) == int(n_failed)

    # (ii) churn probability from the file, checked against the saved model
    probability = priority.loc[subscriber_id, "churn_probability"]
    rescored = model.predict_proba(row[FEATURES])[0, 1]
    assert round(rescored, 4) == round(probability, 4), f"{subscriber_id}: {rescored} vs {probability}"

    # (iii) segment, and the facts sent to the model
    facts = {"subscriber_id": subscriber_id, "risk_band": risk_band(probability),
             "tenure_months": int(tenure), "failed_recharges_6m": int(n_failed),
             "segment": segments.loc[subscriber_id, "segment_name"],
             "churn_probability": round(float(probability), 4)}

    # (iv) retrieve the policy context
    query = (f"retention offer for a {facts['risk_band']} risk subscriber with {facts['tenure_months']} "
             f"months tenure and {facts['failed_recharges_6m']} failed recharges")
    hits = retrieve(query)
    context = "\n\n".join(f"[{hit['source']}]\n{hit['text']}" for hit in hits)

    # (v) call the model
    user = ("FACTS:\n" + "\n".join(f"{key}: {facts[key]}" for key in
            ["subscriber_id", "risk_band", "tenure_months", "failed_recharges_6m", "segment"])
            + "\n\nPOLICY CONTEXT:\n" + context)
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]

    # (vi) validate with Pydantic, retry like task 3, then run the consistency checks
    brief, attempts = None, 0
    while brief is None and attempts <= MAX_RETRIES:
        attempts += 1
        reply = call_llm(messages)
        try:
            brief = parser.parse(reply)
        except OutputParserException as error:
            messages += [{"role": "assistant", "content": reply},
                         {"role": "user", "content": f"VALIDATION ERROR: {error}"}]
    problems = check_brief(brief, facts) if brief else ["not valid after retries"]
    return {"facts": facts, "status": "valid" if not problems else "manual_review", "attempts": attempts,
            "problems": problems, "retrieved_sources": [hit["source"] for hit in hits],
            "brief": json.loads(brief.model_dump_json()) if brief else None}


def expected_action(facts):
    """The offer rule written in the retention policy, used to check every brief."""
    if facts["risk_band"] != "High":
        return "No retention offer applies"
    if facts["failed_recharges_6m"] >= 3:
        return "auto-renew setup call"
    if facts["tenure_months"] >= 12:
        return "loyalty discount of 15 percent"
    return "free add-on pack for 2 months"

if __name__ == "__main__":
    lines = []

    def log(text=""):
        """Print a line and keep it for outputs/copilot_output.txt."""
        print(text)
        lines.append(str(text))

    mock_llm.reset()
    reset_stats()
    results = [build_brief(sid) for sid in priority.index]
    with open("outputs/retention_briefs.jsonl", "w", encoding="utf-8") as f:
        for item in results:
            f.write(json.dumps(item) + "\n")

    log("TASK 5 - Retention briefs (15 subscribers from retention_priority.csv)")
    log("All 15 re-scores agree with the file to 4 decimals")
    log("subscriber  prob    band    tenure  failed  segment         action")
    for item in results:
        facts, brief = item["facts"], item["brief"]
        log(f"{facts['subscriber_id']}  {facts['churn_probability']:.4f}  {facts['risk_band']:<6}  "
            f"{facts['tenure_months']:>6}  {facts['failed_recharges_6m']:>6}  {facts['segment']:<14}  "
            f"{brief['recommended_action'] if brief else '-'}")

    briefs = pd.DataFrame([{**r["facts"], **(r["brief"] or {}), "status": r["status"]} for r in results])
    follows_rule = [expected_action(r["facts"]) in (r["brief"] or {}).get("recommended_action", "") for r in results]
    log(f"\nValid and consistent briefs: {(briefs['status'] == 'valid').sum()} of {len(briefs)}")
    log(f"Briefs that follow the policy rule: {sum(follows_rule)} of {len(briefs)}")
    log(f"Policy sources: {briefs['policy_source'].value_counts().to_dict()}")
    log(f"Per risk band: {briefs['risk_band'].value_counts().to_dict()}")
    log("Per recommended action:")
    for action, count in briefs["recommended_action"].value_counts().items():
        log(f"  {count}  {action}")
    log("outputs/retention_briefs.jsonl: 15 lines")

    with open("outputs/copilot_output.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")