"""LLM access for the auxiliary-generation pipelines.

Each class needs one structured answer (a :class:`~pydantic.BaseModel`).
``structured_completion`` dispatches on the model string to one of three backends:

- **A bare model id** (``claude-opus-5``) runs through the local, already-authenticated
  ``claude`` CLI over the Claude Agent SDK: calls bill to the Claude subscription rather
  than a metered API key. The SDK drives the CLI as a subprocess and returns validated
  JSON matching the schema (``output_format`` / ``structured_output``), re-prompting
  itself on schema mismatch. The CLI must be installed and logged in to a Claude account
  (``claude`` then ``/login``); set ``CHEBILP_CLAUDE_CLI`` to point at the binary if it is
  not on ``PATH``.

- **A ``codex/model`` id** (``codex/gpt-6.2-sol``) runs through the local Codex CLI
  with ChatGPT sign-in and uses the plan's Codex allowance.

Both CLI backends pause until the 5-hour usage window resets once it is at
``CHEBILP_SESSION_LIMIT`` (default 0.9) or over, and raise once the weekly window is spent.

- **A ``provider/name`` id** (``openai/gpt-4o``) runs through any OpenAI-compatible HTTP
  endpoint via the ``openai`` SDK, reading ``OPENAI_API_BASE`` and ``OPENAI_API_KEY``.
  This is the path for a self-hosted gateway (e.g. LibreChat). The endpoint need not
  implement strict ``json_schema`` output: the backend asks for a JSON object with the
  schema embedded in the prompt, then validates with Pydantic and reasks on a bad reply.
"""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import subprocess
import threading
import time
from pathlib import Path
from tempfile import TemporaryDirectory

from claude_agent_sdk import (
    ClaudeAgentOptions,
    CLIConnectionError,
    ProcessError,
    RateLimitEvent,
    RateLimitInfo,
    ResultMessage,
    query,
)
from pydantic import BaseModel, ValidationError

# Point the SDK at a specific CLI binary; otherwise it auto-detects ``claude`` on PATH.
_CLI_PATH = os.environ.get("CHEBILP_CLAUDE_CLI")


class LLMCallFailed(RuntimeError):
    """No usable answer from the model, after any retries. The generators abort the run on it."""


class ModelRefusal(LLMCallFailed):
    """The model's safety classifier declined the request (not a malformed reply).

    Surfaced by ``stop_reason == "refusal"`` (CLI) or ``finish_reason == "content_filter"``
    (OpenAI-compatible). Reasking is pointless — the classifier is deterministic per input —
    so this is raised past the retry loop and fails the class.
    """


def _drop_api_key_auth() -> None:
    """Remove API-key auth from the process env so the spawned CLI uses its OAuth login.

    ``generate_auxiliary_*`` calls ``load_dotenv()``, which injects ``ANTHROPIC_API_KEY``
    from ``.env`` into ``os.environ``. The Agent SDK builds the child's environment as
    ``{**os.environ, **options.env}``, so a key present here takes precedence over the
    CLI's logged-in subscription and bills the metered key instead. Passing ``options.env``
    cannot mask it — a merge does not delete an inherited key — so it must be popped here.
    """
    for var in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN"):
        os.environ.pop(var, None)


# Before each CLI query, pause until the 5-hour subscription window resets once the previous
# query reported it at least this full.
_SESSION_LIMIT = float(os.environ.get("CHEBILP_SESSION_LIMIT", "0.9"))
_RESET_MARGIN = 120  # seconds past the reported reset before querying again
_rate_limit: RateLimitInfo | None = None  # from the latest CLI query


def _backoff(attempt: int) -> float:
    """Seconds to wait before retry ``attempt + 1``: ~7.5 min in total over 5 attempts."""
    return min(30 * 2**attempt, 300)


def _pause_until(resets_at: float, used: float, label: str) -> None:
    """Sleep until ``_RESET_MARGIN`` seconds past ``resets_at`` (epoch seconds)."""
    wait = resets_at + _RESET_MARGIN - time.time()
    if wait <= 0:
        return
    resume = time.strftime(
        "%Y-%m-%d %H:%M:%S", time.localtime(resets_at + _RESET_MARGIN)
    )
    print(
        f"  {label} 5-hour window at {used:.0%} (limit {_SESSION_LIMIT:.0%}); pausing until {resume}",
        flush=True,
    )
    time.sleep(wait)


def _wait_for_session_window() -> None:
    """Sleep until the 5-hour window resets if the last query found it at ``_SESSION_LIMIT`` or over."""
    global _rate_limit
    info = _rate_limit
    if info is None:
        return
    window = (info.raw.get("unifiedWindows") or {}).get("five_hour") or {}
    used, resets_at = window.get("utilization"), window.get("resetsAt")
    if info.rate_limit_type == "five_hour":
        resets_at = resets_at or info.resets_at
        used = (
            1.0
            if info.status == "rejected"
            else (used if used is not None else info.utilization)
        )
    if used is None or used < _SESSION_LIMIT or not resets_at:
        return
    _pause_until(resets_at, used, "Claude")
    _rate_limit = None


async def _run_query(
    model: str,
    system: str,
    prompt: str,
    schema: type[BaseModel],
    effort: str | None = None,
) -> ResultMessage | None:
    """Drive one CLI query to completion and return its final ``ResultMessage``.

    Records the query's rate-limit status in ``_rate_limit`` as it arrives.
    """
    global _rate_limit
    _rate_limit = None
    _drop_api_key_auth()
    options = ClaudeAgentOptions(
        model=model,
        system_prompt=system,
        tools=[],
        setting_sources=[],
        output_format={"type": "json_schema", "schema": schema.model_json_schema()},
        effort=effort,
        # Skips the per-session title request the CLI otherwise sends to a Haiku model.
        env={"CLAUDE_CODE_DISABLE_TERMINAL_TITLE": "1"},
        **({"cli_path": _CLI_PATH} if _CLI_PATH else {}),
    )
    result: ResultMessage | None = None
    async for message in query(prompt=prompt, options=options):
        if isinstance(message, RateLimitEvent):
            _rate_limit = message.rate_limit_info
        elif isinstance(message, ResultMessage):
            result = message
    return result


# List prices in $/MTok: (input, output, cache read). Cache writes are priced from input.
# The CLI's own ``total_cost_usd`` bills Sonnet 5.5 and Haiku 5.5 at Opus 5.5 rates.
_PRICES = {
    "claude-fable-5-1": (10.0, 50.0, 0.25),
    "claude-fable-5": (10.0, 50.0, 1.0),
    "claude-opus-5-5": (4.0, 20.0, 0.20),
    "claude-opus-5": (5.0, 25.0, 0.50),
    "claude-opus-4-8": (5.0, 25.0, 0.50),
    "claude-opus-4-7": (5.0, 25.0, 0.50),
    "claude-opus-4-6": (5.0, 25.0, 0.50),
    "claude-sonnet-5-5": (2.0, 10.0, 0.20),
    "claude-sonnet-5": (2.0, 10.0, 0.20),
    "claude-sonnet-4-6": (3.0, 15.0, 0.30),
    "claude-haiku-5-5": (0.10, 0.50, 0.01),
    "claude-haiku-4-5": (1.0, 5.0, 0.10),
}


def _price_key(model: str) -> str | None:
    """Longest ``_PRICES`` key that prefixes ``model`` (tolerates date suffixes and ``[1m]``)."""
    hits = [k for k in _PRICES if model.startswith(k)]
    return max(hits, key=len) if hits else None


def _usage_summary(
    model: str, result: ResultMessage
) -> tuple[dict | None, float | None]:
    """Tokens of ``model`` in one CLI query, and the list-price cost of every model it used.

    The CLI also makes a small side call on another model (e.g. a Haiku session title); it is
    priced but not counted in the tokens. Cost is ``None`` if any model used is unpriced.
    """
    model_usage = result.model_usage or {}
    split = (result.usage or {}).get("cache_creation") or {}
    w1h, w5m = (
        split.get("ephemeral_1h_input_tokens") or 0,
        split.get("ephemeral_5m_input_tokens") or 0,
    )
    write_mult = (2.0 * w1h + 1.25 * w5m) / (w1h + w5m) if (w1h + w5m) else 1.25
    tokens, cost = None, (0.0 if model_usage else None)
    for name, mu in model_usage.items():
        t_in, t_out = mu.get("inputTokens", 0), mu.get("outputTokens", 0)
        t_w, t_r = (
            mu.get("cacheCreationInputTokens", 0),
            mu.get("cacheReadInputTokens", 0),
        )
        key = _price_key(mu.get("canonicalModel") or name)
        if key is not None and key == _price_key(model):
            tokens = {
                "input": t_in,
                "output": t_out,
                "thinking": mu.get("thinkingTokens", 0),
                "cache_write": t_w,
                "cache_read": t_r,
            }
        if key is None or cost is None:
            cost = None
            continue
        p_in, p_out, p_read = _PRICES[key]
        cost += (
            t_in * p_in + t_out * p_out + t_w * p_in * write_mult + t_r * p_read
        ) / 1e6
    return tokens, cost


_CLI_TIMEOUT = float(os.environ.get("CHEBILP_CLAUDE_CLI_TIMEOUT", "1200"))


def structured_completion(
    model: str,
    system: str,
    prompt: str,
    schema: type[BaseModel],
    *,
    max_retries: int = 5,
    effort: str | None = None,
):
    """Ask ``model`` for one structured answer. Returns ``(parsed, raw_json_text, attempts)``.

    ``raw`` is the answer re-serialized as JSON, kept for the exchange log. ``attempts`` is
    one record per query made (each ``{"error", "raw", "cost", "tokens"}``), in order — the final entry
    is the successful call (``error`` is ``None``); earlier entries are retried failures. On
    total failure the collected attempts are attached to the raised exception as
    ``_chebilp_attempts`` so the caller can still log them.

    ``codex/model`` selects the Codex CLI, other ``provider/name`` IDs select an OpenAI-compatible
    endpoint, and bare IDs select the Claude CLI. ``effort`` applies to the two CLIs;
    ``None`` leaves their per-model default.

    Every failure is raised as :class:`LLMCallFailed` (or its subclass :class:`ModelRefusal`).
    """
    try:
        if model.startswith("codex/"):
            return _codex_structured_completion(
                model.removeprefix("codex/"),
                system,
                prompt,
                schema,
                max_retries=max_retries,
                effort=effort,
            )
        if "/" in model:
            return _openai_structured_completion(
                model, system, prompt, schema, max_retries=max_retries
            )
        return _cli_structured_completion(
            model, system, prompt, schema, max_retries=max_retries, effort=effort
        )
    except LLMCallFailed:
        raise
    except Exception as e:
        exc = LLMCallFailed(f"{type(e).__name__}: {e}")
        exc._chebilp_attempts = getattr(e, "_chebilp_attempts", [])
        raise exc from e


def _cli_structured_completion(
    model: str,
    system: str,
    prompt: str,
    schema: type[BaseModel],
    *,
    max_retries: int,
    effort: str | None = None,
):
    """Structured answer over the local ``claude`` CLI (Claude Agent SDK).

    The SDK does its own schema-mismatch re-prompting, so a run that finishes without valid
    structured output is terminal and not retried here. Hitting the 5-hour session limit waits
    for its reset without using up an attempt; hitting a weekly limit raises.
    """
    # The CLI takes a bare model id ("claude-opus-5"); strip any "provider/" prefix.
    cli_model = model.split("/")[-1]
    attempts: list[dict] = []
    last_exc: BaseException | None = None

    attempt = 0
    while attempt < max_retries:
        _wait_for_session_window()
        attempt += 1
        try:
            started = time.monotonic()
            print(
                f"  requesting {cli_model} via CLI (attempt {attempt}/{max_retries}, timeout {_CLI_TIMEOUT:.0f}s)..."
            )
            result = asyncio.run(
                asyncio.wait_for(
                    _run_query(cli_model, system, prompt, schema, effort),
                    timeout=_CLI_TIMEOUT,
                )
            )
            print(f"  response in {time.monotonic() - started:.0f}s")
        except asyncio.TimeoutError:
            last_exc = TimeoutError(f"CLI query timed out after {_CLI_TIMEOUT:.0f}s")
            wait = _backoff(attempt - 1)
            print(
                f"  CLI timeout (attempt {attempt}/{max_retries}), retrying in {wait}s"
            )
            if attempt < max_retries:
                time.sleep(wait)
            continue
        except (CLIConnectionError, ProcessError) as e:
            # A usage-policy block comes back as an API error and repeats for the same prompt.
            if "anthropic.com/legal/aup" in str(e):
                attempts.append({"error": "refusal", "raw": str(e), "cost": None})
                exc = ModelRefusal(
                    f"{cli_model} declined this request (usage policy): {e}"
                )
                exc._chebilp_attempts = attempts
                raise exc from e
            last_exc = e
            wait = _backoff(attempt - 1)
            print(
                f"  CLI error (attempt {attempt}/{max_retries}), retrying in {wait}s: {e}"
            )
            if attempt < max_retries:
                time.sleep(wait)
            continue

        if result is None:
            last_exc = RuntimeError("Agent SDK query produced no result message")
            wait = _backoff(attempt - 1)
            print(f"  No result (attempt {attempt}/{max_retries}), retrying in {wait}s")
            if attempt < max_retries:
                time.sleep(wait)
            continue

        tokens, cost = _usage_summary(cli_model, result)
        info = _rate_limit
        if (
            info is not None
            and info.status == "rejected"
            and not (result.subtype == "success" and result.structured_output)
        ):
            attempts.append(
                {
                    "error": f"rate limit ({info.rate_limit_type})",
                    "raw": result.result,
                    "cost": cost,
                    "tokens": tokens,
                }
            )
            reset_at = info.resets_at or (
                (info.raw.get("unifiedWindows") or {}).get(info.rate_limit_type) or {}
            ).get("resetsAt")
            if (
                info.rate_limit_type == "five_hour"
                and reset_at
                and reset_at > time.time() - _RESET_MARGIN
            ):
                attempt -= 1  # waited out at the top of the loop
                continue
            resets = (
                time.strftime("%Y-%m-%d %H:%M", time.localtime(reset_at))
                if reset_at
                else "unknown"
            )
            exc = LLMCallFailed(
                f"{info.rate_limit_type} usage limit reached (resets {resets})"
            )
            exc._chebilp_attempts = attempts
            raise exc

        if result.stop_reason == "refusal":
            attempts.append(
                {
                    "error": "refusal",
                    "raw": result.result,
                    "cost": cost,
                    "tokens": tokens,
                }
            )
            exc = ModelRefusal(f"{cli_model} declined this request (safety classifier)")
            exc._chebilp_attempts = attempts
            raise exc

        structured = result.structured_output
        if result.subtype == "success" and structured:
            raw = json.dumps(structured, ensure_ascii=False, indent=2)
            parsed = schema.model_validate(structured)
            attempts.append({"error": None, "raw": raw, "cost": cost, "tokens": tokens})
            return parsed, raw, attempts

        # No structured output despite the SDK's own retries — terminal, don't re-ask.
        raw = (
            json.dumps(structured, ensure_ascii=False) if structured else result.result
        )
        detail = f"subtype={result.subtype}, errors={result.errors}"
        attempts.append({"error": detail, "raw": raw, "cost": cost, "tokens": tokens})
        last_exc = RuntimeError(f"no valid structured output ({detail})")
        break

    exc = LLMCallFailed(f"no answer from {model}: {last_exc}")
    exc._chebilp_attempts = attempts
    raise exc from last_exc


_CODEX_SESSION_WINDOW_MINS = 300


def _codex_rate_limits(executable: str, cwd: Path, env: dict) -> dict | None:
    """The account's Codex usage windows, read from ``codex app-server``; None if unavailable.

    ``codex exec --json`` reports no usage, but the app server answers
    ``account/rateLimits/read`` without spending any of it.
    """
    requests = [
        {
            "method": "initialize",
            "id": 1,
            "params": {"clientInfo": {"name": "chebilp", "version": "0"}},
        },
        {"method": "initialized"},
        {"method": "account/rateLimits/read", "id": 2},
    ]
    try:
        proc = subprocess.Popen(
            [executable, "app-server"],
            cwd=cwd,
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            encoding="utf-8",
            errors="replace",
        )
    except OSError:
        return None
    # The server exits on stdin EOF without answering, so stdin stays open until the reply.
    timer = threading.Timer(30, proc.kill)
    timer.start()
    try:
        proc.stdin.write("".join(json.dumps(r) + "\n" for r in requests))
        proc.stdin.flush()
        for line in proc.stdout:
            try:
                message = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(message, dict) and message.get("id") == 2:
                return (message.get("result") or {}).get("rateLimits")
    except OSError:
        pass
    finally:
        timer.cancel()
        proc.kill()
        proc.wait()
    return None


def _wait_for_codex_window(
    executable: str, cwd: Path, env: dict, threshold: float
) -> bool:
    """Pause until the Codex 5-hour window resets if it is at ``threshold`` or over.

    Raises :class:`LLMCallFailed` if a longer (weekly) window is spent. Returns whether it paused.
    """
    limits = _codex_rate_limits(executable, cwd, env)
    if limits is None:
        print("  could not read Codex usage limits; not pausing", flush=True)
        return False
    paused = False
    for key in ("primary", "secondary"):
        window = limits.get(key) or {}
        used, resets_at = window.get("usedPercent"), window.get("resetsAt")
        if used is None:
            continue
        used /= 100
        if (window.get("windowDurationMins") or 0) > _CODEX_SESSION_WINDOW_MINS:
            if used >= 1:
                resets = (
                    time.strftime("%Y-%m-%d %H:%M", time.localtime(resets_at))
                    if resets_at
                    else "unknown"
                )
                raise LLMCallFailed(
                    f"weekly Codex usage limit reached (resets {resets})"
                )
        elif (
            used >= threshold and resets_at and resets_at + _RESET_MARGIN > time.time()
        ):
            _pause_until(resets_at, used, "Codex")
            paused = True
    return paused


def _codex_structured_completion(
    model: str,
    system: str,
    prompt: str,
    schema: type[BaseModel],
    *,
    max_retries: int,
    effort: str | None,
):
    """Run one structured turn at a time with the CLI's ChatGPT sign-in.

    Hitting the 5-hour usage limit waits for its reset without using up an attempt; a spent
    weekly limit raises.
    """
    if not model or model.startswith("-"):
        raise LLMCallFailed("Specify a Codex model as codex/<model>.")
    executable = shutil.which(os.environ.get("CHEBILP_CODEX_CLI") or "codex")
    if executable is None:
        raise LLMCallFailed("Codex CLI not found. Install it or set CHEBILP_CODEX_CLI.")
    executable = os.path.abspath(executable)

    # Keep .env keys and endpoint overrides out of the child without changing other backends.
    api_env = {
        "CODEX_API_KEY",
        "CODEX_ACCESS_TOKEN",
        "OPENAI_API_KEY",
        "OPENAI_API_BASE",
        "OPENAI_BASE_URL",
    }
    env = {
        key: value for key, value in os.environ.items() if key.upper() not in api_env
    }
    timeout = float(os.environ.get("CHEBILP_CODEX_CLI_TIMEOUT", "1200"))
    attempts: list[dict] = []
    last_exc: BaseException | None = None

    with TemporaryDirectory(prefix="chebilp-codex-") as workdir:
        cwd = Path(workdir)
        run_options = dict(
            cwd=cwd, env=env, encoding="utf-8", errors="replace", capture_output=True
        )
        status = subprocess.run(
            [executable, "login", "status"], timeout=30, **run_options
        )
        status_lines = (status.stdout + "\n" + status.stderr).splitlines()
        if status.returncode or "Logged in using ChatGPT" not in status_lines:
            raise LLMCallFailed(
                "The Codex backend requires ChatGPT sign-in. Run codex login "
                "with your ChatGPT account and check codex login status."
            )

        schema_path = cwd / "schema.json"
        schema_path.write_text(json.dumps(schema.model_json_schema()), encoding="utf-8")
        output_path = cwd / "answer.json"
        command = [
            executable,
            "-a",
            "never",
            "exec",
            "--ignore-user-config",
            "--ephemeral",
            "--skip-git-repo-check",
            "--sandbox",
            "read-only",
            "--json",
            "--model",
            model,
            "--output-schema",
            str(schema_path),
            "--output-last-message",
            str(output_path),
            "-c",
            "forced_login_method=chatgpt",
            "-c",
            "model_provider=openai",
            "-c",
            'web_search="disabled"',
            "-c",
            "features.shell_tool=false",
        ]
        if effort is not None:
            command.extend(["-c", f"model_reasoning_effort={json.dumps(effort)}"])
        command.append("-")
        base_prompt = (
            "Follow the instructions below and return only the structured answer. "
            "Work from the supplied text without using tools.\n\n"
            f"Instructions:\n{system}\n\nRequest:\n{prompt}"
        )
        request = base_prompt
        attempt = -1
        while attempt + 1 < max_retries:
            _wait_for_codex_window(executable, cwd, env, _SESSION_LIMIT)
            attempt += 1
            output_path.unlink(missing_ok=True)
            print(
                f"  requesting {model} via Codex (attempt {attempt + 1}/{max_retries}, "
                f"timeout {timeout:.0f}s)...",
                flush=True,
            )
            try:
                result = subprocess.run(
                    command, input=request, timeout=timeout, **run_options
                )
            except subprocess.TimeoutExpired as e:
                last_exc = e
                attempts.append(
                    {
                        "error": f"Codex timed out after {timeout:g}s",
                        "raw": None,
                        "cost": None,
                        "tokens": None,
                    }
                )
                if attempt + 1 < max_retries:
                    time.sleep(_backoff(attempt))
                continue

            tokens, error = _codex_turn_summary(result.stdout)
            raw = (
                output_path.read_text(encoding="utf-8") if output_path.exists() else ""
            )
            if result.returncode or error:
                detail = (
                    error or result.stderr.strip() or f"exit status {result.returncode}"
                )
                attempts.append(
                    {"error": detail, "raw": raw, "cost": None, "tokens": tokens}
                )
                last_exc = RuntimeError(detail)
                # A turn refused by a full 5-hour window is retried after the reset.
                if _wait_for_codex_window(executable, cwd, env, 1.0):
                    attempt -= 1
                    continue
                break
            try:
                parsed = schema.model_validate_json(raw)
            except ValidationError as e:
                attempts.append(
                    {"error": str(e), "raw": raw, "cost": None, "tokens": tokens}
                )
                last_exc = e
                request = (
                    f"{base_prompt}\n\nThe previous response failed schema validation. "
                    "Return a complete JSON object matching the required schema."
                )
                continue
            raw = json.dumps(parsed.model_dump(), ensure_ascii=False, indent=2)
            attempts.append({"error": None, "raw": raw, "cost": None, "tokens": tokens})
            return parsed, raw, attempts

    exc = LLMCallFailed(f"no answer from codex/{model}: {last_exc}")
    exc._chebilp_attempts = attempts
    raise exc from last_exc


def _codex_turn_summary(stdout: str) -> tuple[dict | None, str | None]:
    """Read usage and terminal errors from Codex's JSONL event stream."""
    tokens = error = None
    for line in stdout.splitlines():
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(event, dict):
            continue
        if event.get("type") == "turn.completed" and (usage := event.get("usage")):
            cached = usage.get("cached_input_tokens", 0)
            tokens = {
                "input": usage["input_tokens"] - cached,
                "output": usage["output_tokens"],
                "thinking": usage.get("reasoning_output_tokens", 0),
                "cache_write": 0,
                "cache_read": cached,
            }
        elif event.get("type") == "turn.failed":
            error = (event.get("error") or {}).get("message") or "Codex turn failed."
    return tokens, error


def _extract_json(text: str) -> str:
    """Return the outermost ``{...}`` object in ``text``, tolerating prose or code fences."""
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end < start:
        raise ValueError("no JSON object in reply")
    return text[start : end + 1]


def _openai_structured_completion(
    model: str,
    system: str,
    prompt: str,
    schema: type[BaseModel],
    *,
    max_retries: int,
):
    """Structured answer over an OpenAI-compatible endpoint (``OPENAI_API_BASE``/``OPENAI_API_KEY``).

    The schema is embedded in the prompt and the reply parsed/validated here, so the endpoint
    only needs plain chat completions — strict ``json_schema`` support is not required. A
    malformed or schema-invalid reply is fed back and reasked; transient HTTP errors are
    retried with backoff.
    """
    import openai

    api_base = os.environ.get("OPENAI_API_BASE") or os.environ.get("OPENAI_BASE_URL")
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_base:
        raise RuntimeError(
            "OPENAI_API_BASE is not set (needed for the 'provider/name' backend)"
        )
    if not api_key:
        raise RuntimeError(
            "OPENAI_API_KEY is not set (needed for the 'provider/name' backend)"
        )

    # A hung/slow endpoint must surface as a retryable APITimeoutError, not an invisible
    # block: the SDK default is 600s per request, long enough to look like a wedged run.
    request_timeout = float(os.environ.get("OPENAI_TIMEOUT", "300"))
    client = openai.OpenAI(base_url=api_base, api_key=api_key, timeout=request_timeout)
    api_model = model.split("/", 1)[
        1
    ]  # drop the "provider/" prefix; keep the rest verbatim

    schema_json = json.dumps(schema.model_json_schema(), ensure_ascii=False)
    system_full = (
        f"{system}\n\nRespond with a single JSON object conforming to this JSON Schema:\n"
        f"{schema_json}\nOutput only the JSON object — no prose, no code fences."
    )
    messages = [
        {"role": "system", "content": system_full},
        {"role": "user", "content": prompt},
    ]

    transient = (
        openai.APIConnectionError,
        openai.APITimeoutError,
        openai.RateLimitError,
        openai.InternalServerError,
    )
    attempts: list[dict] = []
    last_exc: BaseException | None = None

    for attempt in range(max_retries):
        try:
            started = time.monotonic()
            print(
                f"  requesting {api_model} (attempt {attempt + 1}/{max_retries}, timeout {request_timeout:.0f}s)..."
            )
            response = client.chat.completions.create(
                model=api_model,
                messages=messages,
                response_format={"type": "json_object"},
            )
            elapsed = time.monotonic() - started
            finish = response.choices[0].finish_reason
            chars = len(response.choices[0].message.content or "")
            print(
                f"  response in {elapsed:.0f}s (finish_reason={finish}, {chars} chars)"
            )
        except transient as e:
            last_exc = e
            wait = _backoff(attempt)
            print(
                f"  API error (attempt {attempt + 1}/{max_retries}), retrying in {wait}s: {e}"
            )
            if attempt + 1 < max_retries:
                time.sleep(wait)
            continue

        choice = response.choices[0]
        content = choice.message.content or ""
        if choice.finish_reason == "content_filter":
            attempts.append({"error": "refusal", "raw": content, "cost": None})
            exc = ModelRefusal(f"{api_model} declined this request (content filter)")
            exc._chebilp_attempts = attempts
            raise exc

        try:
            parsed = schema.model_validate_json(_extract_json(content))
            raw = json.dumps(parsed.model_dump(), ensure_ascii=False, indent=2)
            attempts.append({"error": None, "raw": raw, "cost": None})
            return parsed, raw, attempts
        except (ValueError, ValidationError) as e:
            attempts.append({"error": str(e), "raw": content, "cost": None})
            last_exc = RuntimeError(f"invalid structured output: {e}")
            # Reask: show the model its reply and the validation error.
            messages.append({"role": "assistant", "content": content})
            messages.append(
                {
                    "role": "user",
                    "content": f"That reply was not valid: {e}. Return only the JSON object required by the schema.",
                }
            )

    exc = LLMCallFailed(f"no answer from {model}: {last_exc}")
    exc._chebilp_attempts = attempts
    raise exc from last_exc
