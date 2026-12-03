"""
Part C - LLM + RAG over MCP (one-shot tool call)

    uv run python assignment/part_c_llm_rag.py                 # default test set
    uv run python assignment/part_c_llm_rag.py "Do you take reservations?"
    uv run python assignment/part_c_llm_rag.py --no-guard      # starter behaviour, no safeguards

The sequence for every question, printed step by step:

    [1] user question
    [2] LLM tool decision     ollama.chat(question, tools=<from MCP tools/list>)
    [3] MCP tool invocation   session.call_tool(name, args)   <- the APP runs it
    [4] retrieved context     the passages the server returned
    [5] LLM response          ollama.chat(question + context) -> grounded answer

Safeguards against made-up answers (disabled by --no-guard):
    prompt level       system prompt: answer only from context, otherwise say
                       "I could not find that in the café's documents"
    application level  (a) if the LLM skips the tool, the app searches anyway
                       (b) if the best match distance is above a threshold,
                           the app tells the LLM the context is probably
                           irrelevant
"""

import asyncio
import json
import sys
from pathlib import Path

import ollama

from common import MODEL, best_distance, mcp_session, result_text, short, to_ollama_format

OUT = Path(__file__).parent / "outputs" / "part_c_results.json"

# Five different café topics + one question the documents cannot answer.
DEFAULT_QUESTIONS = [
    "What are your opening hours on Saturday?",        # hours
    "How much does a cafe latte cost?",                # drinks menu / prices
    "I'm allergic to eggs. Which food should I avoid?",  # allergens
    "Is there Wi-Fi and can I work on my laptop there?",  # FAQ
    "How do I get to the cafe from the station?",     # access / directions
    "What should staff do when closing the cafe?",    # staff policy
    "Do you offer a student discount?",               # NOT in the documents
]

# e5 distances are compressed into a narrow band; above this the best match
# is usually off-topic. Tune by looking at the printed distances.
DISTANCE_THRESHOLD = 0.22

GROUNDED_SYSTEM_PROMPT = (
    "You are the question-answering assistant for The Wandering Kettle café. "
    "Answer ONLY from the reference passages you are given. "
    "If the passages do not contain the answer, reply exactly: "
    "\"I could not find that in the café's documents.\" and suggest asking the staff. "
    "Never invent prices, policies, menu items or times. "
    "End with the source file(s) you used, e.g. (source: faq.txt)."
)


async def answer(session, ollama_tools, question: str, guard: bool) -> dict:
    record = {"question": question, "guard": guard}
    print("\n" + "=" * 78)
    print(f"[1] USER QUESTION: {question}")

    # [2] LLM decides whether / which tool to call
    decision = ollama.chat(
        model=MODEL,
        messages=[{"role": "user", "content": question}],
        tools=ollama_tools,
    )
    calls = decision.message.tool_calls or []
    if calls:
        name, args = calls[0].function.name, dict(calls[0].function.arguments)
        print(f"[2] LLM TOOL DECISION: {name}({json.dumps(args)})")
    elif guard:
        name, args = "search", {"query": question, "top_k": 3}
        print("[2] LLM TOOL DECISION: (none) -> app-level safeguard forces "
              f"search({json.dumps(args)})")
    else:
        print("[2] LLM TOOL DECISION: (none) - answered from its own knowledge")
        record.update(tool=None, answer=decision.message.content.strip())
        print(f"[5] LLM RESPONSE: {record['answer']}")
        return record
    record.update(tool=name, arguments=args)

    # [3] The application (not the LLM) executes the tool through MCP
    print(f"[3] MCP INVOCATION: session.call_tool('{name}', {args})  -> JSON-RPC tools/call")
    result = await session.call_tool(name, args)
    context = result_text(result)

    # [4] Retrieved context
    dist = best_distance(context)
    print(f"[4] RETRIEVED CONTEXT ({len(context)} chars, best distance={dist}):")
    for line in context.splitlines():
        if line.startswith("["):
            print(f"      {line}")
    record.update(best_distance=dist, context=short(context, 600))

    # [5] Final LLM response from the retrieved context
    if guard:
        note = ""
        if dist is not None and dist > DISTANCE_THRESHOLD:
            note = ("\n[Note from the application] The best match is weak "
                    f"(distance {dist:.2f}); the passages are probably NOT about "
                    "this question.\n")
        messages = [
            {"role": "system", "content": GROUNDED_SYSTEM_PROMPT},
            {"role": "user", "content": f"[Reference]\n{context}\n{note}\n[Question]\n{question}"},
        ]
    else:  # the starter repository's original prompt
        messages = [{"role": "user", "content": (
            "Answer the question using only the reference material below.\n\n"
            f"[Reference]\n{context}\n\n[Question]\n{question}\n\n[Answer]")}]

    reply = ollama.chat(model=MODEL, messages=messages, think=False)
    record["answer"] = reply.message.content.strip()
    print(f"[5] LLM RESPONSE:\n{record['answer']}")
    return record


async def main() -> None:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    guard = "--no-guard" not in sys.argv
    questions = args or DEFAULT_QUESTIONS
    print(f"model={MODEL}  safeguards={'ON' if guard else 'OFF'}")

    async with mcp_session() as session:
        tools = (await session.list_tools()).tools
        ollama_tools = to_ollama_format(tools)
        print(f"tools from MCP tools/list: {[t.name for t in tools]}")
        records = [await answer(session, ollama_tools, q, guard) for q in questions]

    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[saved] {OUT}")


if __name__ == "__main__":
    asyncio.run(main())
