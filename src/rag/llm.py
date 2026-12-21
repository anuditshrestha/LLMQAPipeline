"""The only file that calls Claude. To use a local model instead, replace `complete`."""
from dataclasses import dataclass
from functools import cache

import anthropic
import psycopg

from .config import generation_settings

# US dollars per million tokens (input, output), from platform.claude.com/docs, December 2026.
PRICES = {"claude-haiku-5-5": (0.10, 0.50), "claude-sonnet-5-5": (2.0, 10.0), "claude-opus-5-5": (4.0, 20.0)}
MAX_OUTPUT = 1500          # tokens, including any thinking; caps what one answer can cost
MAX_PROMPT_BYTES = 90_000  # Haiku costs five times as much above 100,000 tokens
RETRIES = 1


class LLMError(RuntimeError):
    pass


class BudgetError(LLMError):
    pass


@dataclass(frozen=True)
class Completion:
    text: str
    cost_usd: float


@cache
def client() -> anthropic.Anthropic:
    """Uses ANTHROPIC_API_KEY if it is set, otherwise the `ant auth login` sign-in."""
    return anthropic.Anthropic(timeout=60, max_retries=RETRIES)


def price(model: str, input_tokens: int, output_tokens: int) -> float:
    try:
        per_input, per_output = PRICES[model]
    except KeyError as e:
        raise LLMError(f"No price is listed for {model!r}, so its cost cannot be limited. Use one of: "
                       + ", ".join(PRICES)) from e
    return (input_tokens * per_input + output_tokens * per_output) / 1_000_000


def spent(con: psycopg.Connection) -> float:
    return float(con.execute("SELECT coalesce(sum(cost_usd), 0) FROM api_calls").fetchone()[0])


def reserve(con: psycopg.Connection, model: str, prompt_bytes: int, budget: float) -> int:
    """Record the most this call could cost, or refuse it. Returns the row to correct afterwards."""
    # A token is at least one byte. 1,000 covers the message wrapper; a timed-out try may be billed too.
    worst = price(model, prompt_bytes + 1000, MAX_OUTPUT) * (1 + RETRIES)
    with con.transaction():
        con.execute("SELECT pg_advisory_xact_lock(727002)")   # two calls must not both take the last cent
        used = spent(con)
        if used + worst > budget:
            raise BudgetError(f"Spending limit: ${used:.4f} of ${budget:.2f} used, and this call could cost up to "
                              f"${worst:.4f}. To allow more, raise RAG_BUDGET_USD in .env.")
        return con.execute("INSERT INTO api_calls (model, cost_usd) VALUES (%s, %s) RETURNING id",
                           (model, worst)).fetchone()[0]


def complete(con: psycopg.Connection, system: str, prompt: str) -> Completion:
    """Ask Claude once. `con` should be in autocommit mode, so the cost is kept even after a crash."""
    model, budget = generation_settings()
    size = len((system + prompt).encode())
    if size > MAX_PROMPT_BYTES:
        raise LLMError("Too much text for one question. Use a smaller k.")
    call_id = reserve(con, model, size, budget)
    try:
        response = client().messages.create(
            model=model, max_tokens=MAX_OUTPUT, system=system, output_config={"effort": "low"},
            messages=[{"role": "user", "content": prompt}])
    except anthropic.APIStatusError as e:   # refused by the API, so not billed
        con.execute("UPDATE api_calls SET cost_usd = 0 WHERE id = %s", (call_id,))
        raise LLMError(explain(e)) from e
    except anthropic.APIConnectionError as e:   # includes timeouts: may have been billed, so keep the worst case
        raise LLMError("Could not reach the Claude API. Check your internet connection.") from e
    except TypeError as e:   # the SDK found neither a key nor a sign-in, so nothing was sent
        con.execute("UPDATE api_calls SET cost_usd = 0 WHERE id = %s", (call_id,))
        if "authentication" not in str(e):
            raise
        raise LLMError("No Claude sign-in found. Run `ant auth login`, or on a server set ANTHROPIC_API_KEY in .env.") from e
    usage = response.usage
    cost = price(model, usage.input_tokens, usage.output_tokens)
    con.execute("UPDATE api_calls SET input_tokens = %s, output_tokens = %s, cost_usd = %s WHERE id = %s",
                (usage.input_tokens, usage.output_tokens, cost, call_id))
    if response.stop_reason == "refusal":
        raise LLMError("Claude declined to answer this question.")
    text = "".join(block.text for block in response.content if block.type == "text").strip()
    if response.stop_reason == "max_tokens":
        text += "\n\n(The answer was cut off at the length limit.)"
    return Completion(text, cost)


def explain(e: anthropic.APIStatusError) -> str:
    if isinstance(e, anthropic.AuthenticationError):
        return "Claude did not accept the sign-in. Run: ant auth login"
    if isinstance(e, anthropic.RateLimitError):
        return "Claude is limiting requests right now. Try again in a minute."
    if e.status_code >= 500:
        return f"Claude is unavailable right now (error {e.status_code}). Try again later."
    return f"Claude API error {e.status_code}: {e.message}"
