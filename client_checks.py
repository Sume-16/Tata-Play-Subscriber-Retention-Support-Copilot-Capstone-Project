# client_checks.py - Part D, Task 1: show how the client behaves
# Writes: outputs/client_checks_output.txt
# Run   : python client_checks.py
import mock_llm
from llm_client import MODEL, build_headers, call_llm, check_response, reset_stats, stats

lines = []
def log(text=""):
    """Print a line and keep it for outputs/client_checks_output.txt."""
    print(text)
    lines.append(str(text))
hello = [{"role": "user", "content": "Hello"}]
payload = {"model": MODEL, "messages": hello, "temperature": 0.0, "max_tokens": 300}

# (a) missing Authorization header and wrong URL
log("(a) Error codes")
mock_llm.reset()
no_auth = mock_llm.post(mock_llm.URL, headers={"Content-Type": "application/json"}, json=payload)
log(f"No Authorization header -> status {no_auth.status_code}")
mock_llm.reset()
wrong_url = mock_llm.post(mock_llm.URL + "/wrong", headers=build_headers(), json=payload)
log(f"Wrong URL               -> status {wrong_url.status_code}")
for response in (no_auth, wrong_url):
    try:
        check_response(response)
    except RuntimeError as error:
        log(f"Client raises (no retry): {error}")

# (b) max_tokens=3 cuts the reply
log("\n(b) max_tokens = 3")
mock_llm.reset()
reply = call_llm(hello, max_tokens=3)
log(f"Reply: '{reply}' | truncated replies noted: {stats['truncated']}")
mock_llm.reset()
raw = mock_llm.post(mock_llm.URL, headers=build_headers(), json={**payload, "max_tokens": 3})
log(f"finish_reason: {raw.json()['choices'][0]['finish_reason']}")

# (c) the model has no memory between calls
log("\n(c) No memory")
mock_llm.reset()
log(f"Question alone:     {call_llm([{'role': 'user', 'content': 'What is my name?'}])}")
mock_llm.reset()
history = [{"role": "user", "content": "My name is Asha."},
           {"role": "assistant", "content": "Nice to meet you, Asha."},
           {"role": "user", "content": "What is my name?"}]
log(f"With earlier turns: {call_llm(history)}")

# (d) 30 calls in a loop: rate limits recovered by the retry
log("\n(d) 30 calls after a reset")
mock_llm.reset()
reset_stats()
for i in range(30):
    call_llm(hello)
log(f"Rate-limited responses recovered: {stats['rate_limited']}")
log(f"Total calls to post: {stats['posts']}")

with open("outputs/client_checks_output.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")