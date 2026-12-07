# extract_tickets.py - Part D, Task 3: validated structured extraction with retry
import json
from typing import Literal, Optional
import pandas as pd
from langchain_core.exceptions import OutputParserException
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field, ValidationError
import mock_llm
from llm_client import call_llm, reset_stats, stats

ROLES = {"system": "system", "human": "user", "ai": "assistant"}
MAX_RETRIES = 2
lines = []


def log(text=""):
    """Print a line and keep it for outputs/extract_tickets_output.txt."""
    print(text)
    lines.append(str(text))

class TicketRecord(BaseModel):
    """One support ticket turned into structured fields."""
    subscriber_id: Optional[str] = None
    category: Literal["billing", "signal", "plan_change", "cancellation", "other"]
    urgency: int = Field(ge=1, le=5)
    wants_refund: bool

def to_messages(prompt_value):
    """Turn a LangChain prompt value into a list of chat messages."""
    return [{"role": ROLES[m.type], "content": m.content} for m in prompt_value.to_messages()]

def ask_llm(prompt_value):
    """Call the client with the prompt's messages and return the reply text."""
    return call_llm(to_messages(prompt_value))


def failure_kind(reply, ticket_text):
    """Describe why a reply failed: not valid JSON, or valid JSON that breaks one field of the schema."""
    try:
        data = json.loads(reply)
    except json.JSONDecodeError:
        return "not JSON: unreadable ticket" if ticket_text.strip() == "..." else "not JSON: chatty prose"
    try:
        TicketRecord(**data)
    except ValidationError as error:
        return f"schema: bad {error.errors()[0]['loc'][0]}"
    return "other"

# Task 3a: what Pydantic does with hand-made inputs
log("TASK 3a - Pydantic validation")
record = TicketRecord(subscriber_id="TP00001", category="billing", urgency="3", wants_refund=False)
log(f'urgency="3" -> converted to {record.urgency!r} ({type(record.urgency).__name__})')
for bad in [{"urgency": 9}, {"category": "refund"}]:
    try:
        TicketRecord(**{"category": "billing", "urgency": 2, "wants_refund": False, **bad})
    except ValidationError as error:
        e = error.errors()[0]
        log(f"{bad} -> ValidationError | field: {e['loc'][0]} | type: {e['type']} | {e['msg']}")

# Task 3b: the extraction chain
parser = PydanticOutputParser(pydantic_object=TicketRecord)
prompt = ChatPromptTemplate.from_messages([
    ("system", "TICKET EXTRACTOR. You read one Tata Play support ticket and extract its fields as JSON.\n"
               "{format_instructions}"),
    ("human", "{ticket}"),
]).partial(format_instructions=parser.get_format_instructions())
chain = prompt | ask_llm | parser

# Task 3c: run all 150 tickets with retry and graceful failure
log("\nTASK 3c - Extraction of all tickets")
tickets = pd.read_csv("data/raw/tickets.csv")
mock_llm.reset()
reset_stats()
results, first_failures = [], {}

for row in tickets.itertuples():
    attempts, result = 1, None
    try:
        result = chain.invoke({"ticket": row.text})
    except OutputParserException as error:
        kind = failure_kind(error.llm_output, row.text)
        first_failures[kind] = first_failures.get(kind, 0) + 1
        messages = to_messages(prompt.invoke({"ticket": row.text}))
        while result is None and attempts <= MAX_RETRIES:
            messages += [{"role": "assistant", "content": error.llm_output},
                         {"role": "user", "content": f"VALIDATION ERROR: {error}"}]
            attempts += 1
            reply = call_llm(messages)
            try:
                result = parser.parse(reply)
            except OutputParserException as new_error:
                error = new_error
    status = "valid" if result else "manual_review"
    results.append({"ticket_id": row.ticket_id, "status": status, "attempts": attempts,
                    "record": json.loads(result.model_dump_json()) if result else None})

with open("outputs/ticket_extractions.jsonl", "w", encoding="utf-8") as f:
    for item in results:
        f.write(json.dumps(item) + "\n")

# Report
out = pd.DataFrame(results)
valid = out[out["status"] == "valid"]
records = pd.DataFrame(valid["record"].tolist())
log(f"Valid on first attempt:  {((out['status'] == 'valid') & (out['attempts'] == 1)).sum()}")
log(f"Valid after one retry:   {((out['status'] == 'valid') & (out['attempts'] == 2)).sum()}")
log(f"Valid after two retries: {((out['status'] == 'valid') & (out['attempts'] == 3)).sum()}")
log(f"manual_review:           {(out['status'] == 'manual_review').sum()} -> {list(out.loc[out['status'] == 'manual_review', 'ticket_id'])}")
log(f"\nFirst-attempt failures: {sum(first_failures.values())}")
for kind, count in sorted(first_failures.items()):
    log(f"  {kind}: {count}")
log(f"\nRate-limited responses recovered: {stats['rate_limited']}")
log(f"Among {len(records)} valid records: wants_refund true = {records['wants_refund'].sum()}, "
    f"subscriber_id null = {records['subscriber_id'].isna().sum()}")
log(f"outputs/ticket_extractions.jsonl: {len(out)} lines")

with open("outputs/extract_tickets_output.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")