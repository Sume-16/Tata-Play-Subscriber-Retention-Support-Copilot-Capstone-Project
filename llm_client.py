# llm_client.py - Part D, Task 1: a reliable client for the chat API


import os
import time

import requests

import mock_llm

LIVE_URL = "https://openrouter.ai/api/v1/chat/completions"
MODEL = "openai/gpt-4o-mini"
BASE_DELAY = 0.05     # seconds
MAX_RETRIES = 3

stats = {"posts": 0, "rate_limited": 0, "truncated": 0}   # counters used for reporting


def reset_stats():
    """Set all client counters back to zero. Use it together with mock_llm.reset()."""
    for key in stats:
        stats[key] = 0


def build_headers():
    """Return the request headers (Authorization and Content-Type).

    In live mode the API key is read from the OPENROUTER_API_KEY environment variable.
    """
    if os.getenv("LLM_MODE") == "live":
        api_key = os.getenv("OPENROUTER_API_KEY")
        if not api_key:
            raise RuntimeError("LLM_MODE=live needs the OPENROUTER_API_KEY environment variable")
    else:
        api_key = "mock-key"    # placeholder text for the offline mock, not a real key
    return {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}


def post_request(headers, payload):
    """Send one POST request and return the response.

    Uses requests.post on the real URL when LLM_MODE=live, otherwise mock_llm.post.
    """
    stats["posts"] += 1
    if os.getenv("LLM_MODE") == "live":
        return requests.post(LIVE_URL, headers=headers, json=payload, timeout=30)
    return mock_llm.post(mock_llm.URL, headers=headers, json=payload)


def check_response(response):
    """Raise a clear error when the status code is not 200 (for example 400, 401 or 404)."""
    errors = {400: "Bad request: the payload is malformed",
              401: "Unauthorized: missing or invalid Authorization header",
              404: "Not found: wrong URL or endpoint"}
    if response.status_code != 200:
        message = errors.get(response.status_code, "Unexpected error")
        raise RuntimeError(f"HTTP {response.status_code} - {message}")


def call_llm(messages, temperature=0.0, max_tokens=300):
    """Send a list of chat messages and return the reply text.

    Retries only on 429 (rate limited), at most 3 times, waiting BASE_DELAY * 2**n seconds
    before retry n. Raises an error straight away for 400, 401 and 404.
    Prints a note when the reply was cut off by max_tokens (finish_reason "length").
    """
    payload = {"model": MODEL, "messages": messages,
               "temperature": temperature, "max_tokens": max_tokens}
    headers = build_headers()

    response = post_request(headers, payload)
    retries = 0
    while response.status_code == 429 and retries < MAX_RETRIES:
        time.sleep(BASE_DELAY * 2 ** retries)     # waits 0.05, 0.1, then 0.2 seconds
        stats["rate_limited"] += 1
        retries += 1
        response = post_request(headers, payload)
    if response.status_code == 429:
        raise RuntimeError("HTTP 429 - still rate limited after 3 retries")
    check_response(response)

    choice = response.json()["choices"][0]
    if choice["finish_reason"] == "length":
        stats["truncated"] += 1
        print(f"Note: reply was cut off by max_tokens={max_tokens} (finish_reason = length)")
    return choice["message"]["content"]