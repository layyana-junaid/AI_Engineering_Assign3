"""
Part D - Iterative ReAct agent over MCP (no agent framework; the loop is here)

    uv run python assignment/part_d_react_agent.py                 # challenge request
    uv run python assignment/part_d_react_agent.py --simple        # one call, then stops
    uv run python assignment/part_d_react_agent.py "your question"
    uv run python assignment/part_d_react_agent.py --selftest      # safeguard demo, no LLM

Where the ReAct pieces live
---------------------------
    REASON / DECIDE   ask_llm()            the LLM sees the history + tool schemas
                                           and returns EITHER tool_calls OR a final
                                           answer (its 'thinking' is the Thought)
    ACT               execute_tool()       the APPLICATION validates the requested
                                           call and runs it via MCP tools/call
    OBSERVE           messages.append(...) the tool result goes back into the
                                           history as a role="tool" message, and
                                           the next iteration reasons over it

    while step < MAX_STEPS:
        decision = ask_llm(messages, tools)
        if decision is final answer:  return it   (after evidence/citation checks)
        for each requested tool call:
            observation = execute_tool(call)       # validated, errors caught
            messages += [tool_call, observation]
    return safe_stop_message
"""

import asyncio
import json
import os
import re
import sys
import time
from pathlib import Path

import ollama

from common import MODEL, mcp_session, result_text, short, to_ollama_format

OUT_DIR = Path(__file__).parent / "outputs"

MAX_STEPS = int(os.environ.get("AGENT_MAX_STEPS", "8"))
MAX_OBSERVATION_CHARS = 2500        # cap context growth per observation
TOOL_TIMEOUT_S = 60
MAX_NUDGES = 2                      # corrective messages before we accept an answer
USE_THINKING = os.environ.get("AGENT_THINK", "1") != "0"

CHALLENGE = (
    "I'm planning to visit the café with my cat. Can I sit outside, what food "
    "options are available, and are there any allergy considerations I should "
    "know about?"
)
SIMPLE = "What time does the café close on Sunday?"

SYSTEM_PROMPT = """You are a careful research agent for The Wandering Kettle café.
You can ONLY know café facts by calling tools. Work in a loop:
1. Think: split the user's request into sub-questions and decide what evidence is still MISSING.
2. Act: call ONE tool with a short, focused query for one missing piece
   (e.g. search "animals pets terrace", then "food menu", then "allergens").
3. Observe the tool result, then decide again: another tool call, or the final answer.
Do not repeat a query you already made. Use get_document(name) if you need a whole file.

When every sub-question has been searched, reply WITHOUT a tool call, in this format:

**Confirmed from the café documents**
- <fact> (source: <file>)
**Not stated in the documents**
- <anything asked that the documents do not cover - say so plainly, do not guess>
**Advice**
- <short practical suggestion, e.g. ask staff>

Rules: never invent policies, menu items, prices or times. A rule about one kind
of animal does NOT automatically apply to another kind - report exactly what the
text says and mark the rest as not stated."""


# =============================================================================
# REASON / DECIDE
# =============================================================================

def ask_llm(messages: list, tools: list[dict]):
    """One reasoning step: the LLM picks a tool call or produces a final answer."""
    kwargs = dict(model=MODEL, messages=messages, tools=tools)
    if USE_THINKING:
        try:
            return ollama.chat(**kwargs, think=True)
        except ollama.ResponseError:
            pass  # model does not support thinking
    return ollama.chat(**kwargs)


# =============================================================================
# ACT  (the application executes - never the LLM)
# =============================================================================

class ToolExecutor:
    def __init__(self, session, mcp_tools):
        self.session = session
        self.schemas = {t.name: t.input_schema for t in mcp_tools}
        self.seen_calls: dict[str, str] = {}
        self.sources: set[str] = set()

    def validate(self, name: str, raw_args) -> tuple[dict | None, str | None]:
        """Return (clean_args, None) or (None, error message for the LLM)."""
        if name not in self.schemas:
            return None, (f"ERROR: unknown tool '{name}'. "
                          f"Available tools: {sorted(self.schemas)}.")
        # malformed arguments: JSON string, None, or not an object
        if raw_args is None:
            raw_args = {}
        if isinstance(raw_args, str):
            try:
                raw_args = json.loads(raw_args) if raw_args.strip() else {}
            except json.JSONDecodeError as e:
                return None, f"ERROR: arguments for '{name}' are not valid JSON ({e})."
        if not isinstance(raw_args, dict):
            return None, f"ERROR: arguments for '{name}' must be a JSON object."

        schema = self.schemas[name]
        props = schema.get("properties", {})
        missing = [k for k in schema.get("required", []) if k not in raw_args]
        if missing:
            return None, (f"ERROR: '{name}' is missing required argument(s) {missing}. "
                          f"Expected schema: {json.dumps(props)}")
        clean = {}
        for key, value in raw_args.items():
            if key not in props:
                continue                       # drop hallucinated extra keys
            typ = props[key].get("type")
            try:
                if typ == "integer":
                    value = int(value)
                elif typ == "string":
                    value = str(value)
            except (TypeError, ValueError):
                return None, f"ERROR: argument '{key}' of '{name}' must be {typ}, got {value!r}."
            clean[key] = value
        return clean, None

    async def execute(self, name: str, raw_args) -> tuple[dict | None, str, str]:
        """Returns (args used, observation text, status)."""
        args, error = self.validate(name, raw_args)
        if error:
            return args, error, "invalid"

        signature = f"{name}:{json.dumps(args, sort_keys=True)}"
        if signature in self.seen_calls:
            return args, ("NOTE: you already made this exact call; its result is above. "
                          "Search for a different missing piece, or give the final answer."), "repeat"

        try:
            result = await asyncio.wait_for(
                self.session.call_tool(name, args), timeout=TOOL_TIMEOUT_S)
        except asyncio.TimeoutError:
            return args, f"TOOL ERROR: '{name}' timed out after {TOOL_TIMEOUT_S}s.", "error"
        except Exception as e:                  # transport / server failures
            return args, f"TOOL ERROR: '{name}' failed: {e}", "error"

        text = result_text(result)
        if result.is_error:
            return args, f"TOOL ERROR from server: {text}", "error"

        self.seen_calls[signature] = text
        self.sources.update(re.findall(r"source: ([\w.]+\.txt)", text))
        if name == "get_document" and "There is no document" not in text:
            self.sources.add(args.get("name", ""))
        if len(text) > MAX_OBSERVATION_CHARS:
            text = text[:MAX_OBSERVATION_CHARS] + "\n...[truncated]"
        return args, text, "ok"


# =============================================================================
# Final-answer checks (stopping safeguards)
# =============================================================================

def check_final_answer(answer: str, executor: ToolExecutor) -> str | None:
    """Return a corrective message if the answer should not be accepted yet."""
    if not executor.seen_calls:
        return ("You have not consulted any tool yet, so you have no evidence. "
                "Call the search tool for each part of the question first.")
    cited = set(re.findall(r"[\w]+\.txt", answer))
    if not cited:
        return ("Your answer cites no sources. Rewrite it in the required format, "
                "citing (source: <file>) for every confirmed fact.")
    invented = cited - executor.sources
    if invented:
        return (f"You cited {sorted(invented)}, which were never retrieved. Only cite "
                f"files you actually retrieved: {sorted(executor.sources)}.")
    return None


# =============================================================================
# The ReAct loop
# =============================================================================

async def run_agent(question: str, session, mcp_tools) -> dict:
    tools = to_ollama_format(mcp_tools)
    executor = ToolExecutor(session, mcp_tools)
    messages: list = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]
    trace = {"question": question, "model": MODEL, "max_steps": MAX_STEPS, "iterations": []}
    nudges = 0
    started = time.time()

    print("=" * 78)
    print(f"USER: {question}")
    print(f"model={MODEL}  max_steps={MAX_STEPS}  tools={[t.name for t in mcp_tools]}")

    for step in range(1, MAX_STEPS + 1):
        print(f"\n{'-' * 30} iteration {step} {'-' * 30}")

        # ---- REASON / DECIDE -------------------------------------------------
        response = ask_llm(messages, tools)
        msg = response.message
        thought = (getattr(msg, "thinking", None) or "").strip()
        it = {"iteration": step, "thought": short(thought, 600)}
        if thought:
            print(f"THOUGHT : {short(thought, 400)}")

        calls = msg.tool_calls or []

        # ---- FINAL ANSWER? ---------------------------------------------------
        if not calls:
            answer = (msg.content or "").strip()
            problem = check_final_answer(answer, executor)
            if problem and nudges < MAX_NUDGES:
                nudges += 1
                it.update(decision="final_answer_rejected", draft=short(answer, 400), feedback=problem)
                print(f"DECISION: final answer -> REJECTED by app check\nFEEDBACK: {problem}")
                messages.append({"role": "assistant", "content": answer})
                messages.append({"role": "user", "content": problem})
                trace["iterations"].append(it)
                continue
            it.update(decision="final_answer")
            trace["iterations"].append(it)
            print("DECISION: final answer (stop)")
            trace.update(final_answer=answer, stopped_by="final_answer",
                         sources_retrieved=sorted(executor.sources))
            break

        # ---- ACT + OBSERVE -------------------------------------------------
        messages.append(msg)                     # the assistant's tool request
        it["decision"] = "tool_call"
        it["actions"] = []
        for call in calls:
            name = call.function.name
            raw_args = call.function.arguments
            print(f"ACTION  : {name}({json.dumps(raw_args, default=str)})")
            args, observation, status = await executor.execute(name, raw_args)
            print(f"OBSERVE : [{status}] {short(observation, 350)}")
            messages.append({"role": "tool", "content": observation, "tool_name": name})
            it["actions"].append({"tool": name, "arguments": raw_args, "validated_arguments": args,
                                  "status": status, "observation": short(observation, 700)})
        trace["iterations"].append(it)
    else:
        # ---- SAFE STOP -----------------------------------------------------
        trace.update(stopped_by="max_steps", sources_retrieved=sorted(executor.sources))
        trace["final_answer"] = (
            f"I stopped after {MAX_STEPS} steps without a complete, verified answer. "
            f"I consulted: {sorted(executor.sources) or 'no documents'}. "
            "Please ask the café staff directly, or rephrase the question.")

    trace["elapsed_s"] = round(time.time() - started, 1)
    trace["tool_calls"] = sum(len(i.get("actions", [])) for i in trace["iterations"])
    print("\n" + "=" * 78)
    print(f"FINAL ANSWER  (stopped_by={trace['stopped_by']}, iterations={len(trace['iterations'])}, "
          f"tool_calls={trace['tool_calls']}, {trace['elapsed_s']}s)")
    print("=" * 78)
    print(trace["final_answer"])
    return trace


# =============================================================================
# Safeguard self-test: feeds bad decisions straight into the executor
# =============================================================================

async def selftest(session, mcp_tools) -> dict:
    ex = ToolExecutor(session, mcp_tools)
    cases = [
        ("valid call", "search", {"query": "terrace", "top_k": 1}),
        ("unknown tool name", "find_menu", {"query": "food"}),
        ("malformed JSON arguments", "search", '{"query": "food", top_k: }'),
        ("missing required argument", "get_document", {}),
        ("wrong type (coerced)", "search", {"query": "cake", "top_k": "2"}),
        ("wrong type (rejected)", "search", {"query": "cake", "top_k": "lots"}),
        ("server-side tool error", "search", {"query": "   "}),
        ("repeated identical call", "search", {"query": "terrace", "top_k": 1}),
        ("non-existent document", "get_document", {"name": "secret_recipes.txt"}),
    ]
    results = []
    for label, name, args in cases:
        _, obs, status = await ex.execute(name, args)
        print(f"{label:28s} -> [{status}] {short(obs, 110)}")
        results.append({"case": label, "tool": name, "arguments": args, "status": status,
                        "observation": short(obs, 300)})
    return {"selftest": results}


async def main() -> None:
    argv = sys.argv[1:]
    words = [a for a in argv if not a.startswith("--")]
    async with mcp_session() as session:
        mcp_tools = (await session.list_tools()).tools
        if "--selftest" in argv:
            data, tag = await selftest(session, mcp_tools), "selftest"
        else:
            question = " ".join(words) if words else (SIMPLE if "--simple" in argv else CHALLENGE)
            tag = "simple" if "--simple" in argv else ("custom" if words else "challenge")
            data = await run_agent(question, session, mcp_tools)

    OUT_DIR.mkdir(exist_ok=True)
    path = OUT_DIR / f"part_d_trace_{tag}.json"
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    print(f"\n[saved] {path}")


if __name__ == "__main__":
    asyncio.run(main())
