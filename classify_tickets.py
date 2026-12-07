# classify_tickets.py - Part D, Task 2: prompt design and few-shot classification
import pandas as pd
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
import mock_llm
from llm_client import call_llm, reset_stats, stats

LABELS = ["billing", "signal", "plan_change", "cancellation"]
ROLES = {"system": "system", "human": "user", "ai": "assistant"}
lines = []

def log(text=""):
    """Print a line and keep it for outputs/classify_tickets_output.txt."""
    print(text)
    lines.append(str(text))


def ask_llm(prompt_value):
    """Turn the LangChain prompt value into chat messages, call the client and return the reply text."""
    messages = [{"role": ROLES[m.type], "content": m.content} for m in prompt_value.to_messages()]
    return call_llm(messages)

# Prompts
WEAK = "TICKET CLASSIFIER. Classify the ticket."
STRONG = ("TICKET CLASSIFIER. You are a support-desk assistant for Tata Play, a DTH television service. "
          "Classify the customer ticket into exactly one of these labels: billing, signal, plan_change, cancellation. "
          "Respond with only the label. Do not create new labels.")
examples = pd.read_csv("data/raw/few_shot_examples.csv")
FEW_SHOT = STRONG + "\n\nExamples:\n" + "\n".join(
    f"Ticket: {row.text}\nLabel: {row.label}" for row in examples.itertuples())
prompts = {"weak": WEAK, "zero_shot": STRONG, "few_shot": FEW_SHOT}

# Tickets: drop the four unreadable "..." tickets
tickets = pd.read_csv("data/raw/tickets.csv")
tickets = tickets[tickets["text"].str.strip() != "..."].reset_index(drop=True)
log(f"Readable tickets: {len(tickets)} | few-shot examples: {len(examples)}")

# Run every ticket through each prompt
log("\nPrompt      valid labels   correct   accuracy   rate limits recovered")
for name, system_text in prompts.items():
    chain = ChatPromptTemplate.from_messages([("system", system_text), ("human", "{ticket}")]) | ask_llm | StrOutputParser()
    mock_llm.reset()
    reset_stats()
    tickets[name] = [chain.invoke({"ticket": text}).strip() for text in tickets["text"]]
    valid = tickets[name].isin(LABELS).sum()
    correct = (tickets[name] == tickets["true_category"]).sum()
    log(f"{name:<11} {valid:>4} of {len(tickets)}   {correct:>7}   {correct / len(tickets):>8.2%}   {stats['rate_limited']:>10}")

log(f"\nExample weak reply: {tickets.loc[0, 'weak']}")
tickets[["ticket_id", "true_category", "zero_shot", "few_shot"]].to_csv("outputs/ticket_classification.csv", index=False)
log(f"outputs/ticket_classification.csv: {len(tickets)} rows")

# Tickets the few-shot prompt still gets wrong
wrong = tickets[tickets["few_shot"] != tickets["true_category"]]
log(f"\nFew-shot errors: {len(wrong)}")
for row in wrong.itertuples():
    log(f"  {row.ticket_id} | true {row.true_category} | predicted {row.few_shot} | {row.text}")

with open("outputs/classify_tickets_output.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")