# SPDX-License-Identifier: Apache-2.0
"""Talk to a running SGLang server of Metis-1.7 Logos Research Preview through the OpenAI client.

Start the server first::

    python -m sglang.launch_server --model-path Lernex/Metis-1.7-Logos-Research-Preview-NVFP4 \
        --reasoning-parser metis --tool-call-parser metis

then run ``python scripts/serve_smoke17.py``. It checks, each once whole and once streamed:

* a thinking-mode chat: reasoning separated from the answer;
* a direct-mode chat (``enable_thinking: false``): no reasoning at all;
* a tool call in each mode: a parsed, schema-typed ``get_weather`` call;
* the tool's result sent back: a final answer that uses it;
* several of these at once, to exercise batching.

Greedy decoding is not bit-reproducible from run to run here (the quantized repositories' MoE
kernels can return last-bit differences between identical calls, and the model carries them
forward), so a streamed request may generate different text from its whole twin. When the texts are the same,
the streamed deltas must add up to the whole answer exactly; when they differ, both must still
have the same structure: reasoning or none, an answer or none, the same calls with the same
argument types. Only a structural difference fails.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import sys

from openai import OpenAI

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Current weather for a city.",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string", "description": "City name"},
                    "days": {"type": "integer", "description": "Forecast length in days"},
                },
                "required": ["city"],
            },
        },
    }
]
DIRECT = {"chat_template_kwargs": {"enable_thinking": False}}


def whole(client, model, **kwargs):
    choice = client.chat.completions.create(model=model, **kwargs).choices[0]
    message = choice.message
    calls = [(c.function.name, json.loads(c.function.arguments)) for c in message.tool_calls or []]
    ids = [c.id for c in message.tool_calls or []]
    reasoning = getattr(message, "reasoning", None) or getattr(message, "reasoning_content", None)
    return reasoning, message.content, calls, ids, choice.finish_reason


def streamed(client, model, **kwargs):
    reasoning, content, calls = [], [], {}
    for chunk in client.chat.completions.create(model=model, stream=True, **kwargs):
        if not chunk.choices:
            continue
        delta = chunk.choices[0].delta
        thought = getattr(delta, "reasoning", None) or getattr(delta, "reasoning_content", None)
        if thought:
            reasoning.append(thought)
        if delta.content:
            content.append(delta.content)
        for call in delta.tool_calls or []:
            slot = calls.setdefault(call.index, {"name": "", "arguments": ""})
            if call.function and call.function.name:
                slot["name"] += call.function.name
            if call.function and call.function.arguments:
                slot["arguments"] += call.function.arguments
    return (
        "".join(reasoning) or None,
        "".join(content) or None,
        [(c["name"], json.loads(c["arguments"] or "{}")) for _, c in sorted(calls.items())],
    )


def same_text(a, b) -> bool:
    return (a[0] or "").strip() == (b[0] or "").strip() and (a[1] or "").strip() == (b[1] or "").strip() and a[2] == b[2]


def structure(a):
    """Reasoning or none, an answer or none, and each call's name and argument types."""
    calls = [(name, sorted((k, type(v).__name__) for k, v in args.items())) for name, args in a[2]]
    return bool((a[0] or "").strip()), bool((a[1] or "").strip()), calls


def compare(a, b) -> tuple[bool, str]:
    if same_text(a, b):
        return True, "streamed adds up to whole"
    if structure(a) == structure(b):
        return True, "generation diverged, same structure"
    return False, f"FAIL: streamed structure {structure(b)} differs from whole {structure(a)}"


def uses_result(text: str | None) -> bool:
    return bool(text) and any(w in text.lower() for w in ("sunny", "21", "rain", "cloud"))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--base-url", default="http://localhost:30000/v1")
    ap.add_argument("--model", default=None, help="served model name (default: the first)")
    ap.add_argument("--max-tokens", type=int, default=1024)
    args = ap.parse_args()
    client = OpenAI(base_url=args.base_url, api_key="EMPTY")
    model = args.model or client.models.list().data[0].id
    weather_q = [{"role": "user", "content": "What's the weather in Lisbon for the next 3 days?"}]
    requests = {
        "thinking chat": dict(messages=[{"role": "user", "content": "What is 17 x 23? Answer briefly."}]),
        "direct chat": dict(messages=[{"role": "user", "content": "Name three primary colours."}], extra_body=DIRECT),
        "thinking tool call": dict(messages=weather_q, tools=TOOLS),
        "direct tool call": dict(messages=weather_q, tools=TOOLS, extra_body=DIRECT),
    }
    failures = 0
    answers = {}
    for name, req in requests.items():
        req = dict(req, max_tokens=args.max_tokens, temperature=0)
        a = whole(client, model, **req)
        b = streamed(client, model, **req)
        answers[name] = a
        ok, how = compare(a, b)
        print(f"== {name}: {how}  (finish: {a[4]})")
        print(f"   reasoning: {a[0]!r:.240}")
        print(f"   content:   {a[1]!r:.240}")
        print(f"   calls:     {a[2]}")
        failures += not ok
        if name.startswith("direct") and a[0]:
            print("   FAIL: direct mode reported reasoning")
            failures += 1
        if name.startswith("thinking") and not a[0]:
            print("   FAIL: thinking mode reported no reasoning")
            failures += 1
        if name == "thinking chat" and not (a[1] or "").strip():
            print("   FAIL: thinking mode gave no answer after its reasoning")
            failures += 1
        if "tool" in name:
            good = len(a[2]) >= 1 and a[2][0][0] == "get_weather" and isinstance(a[2][0][1].get("city"), str)
            if "days" in a[2][0][1] if a[2] else False:
                good = good and isinstance(a[2][0][1]["days"], int)
            print(f"   parsed, typed get_weather call: {good}")
            failures += not good

    # the tool's result goes back and the model answers with it
    for mode, extra in (("direct", DIRECT), ("thinking", {})):
        r, c, calls, ids, _ = answers[f"{mode} tool call"]
        if not calls:
            continue
        messages = weather_q + [
            {"role": "assistant", "content": c or "", "reasoning": r, "reasoning_content": r,
             "tool_calls": [{"id": ids[0], "type": "function",
                             "function": {"name": calls[0][0], "arguments": json.dumps(calls[0][1])}}]},
            {"role": "tool", "tool_call_id": ids[0],
             "content": json.dumps({"city": "Lisbon", "forecast": ["sunny, 21 C", "cloudy, 18 C", "rain, 15 C"]})},
        ]
        req = dict(messages=messages, tools=TOOLS, max_tokens=args.max_tokens, temperature=0, extra_body=extra)
        a = whole(client, model, **req)
        b = streamed(client, model, **req)
        ok, how = compare(a, b)
        if uses_result(a[1]):
            where = "in the answer"
        elif mode == "thinking" and uses_result(a[0]):
            # The Preview often answers a tool result without closing its reasoning; the parser
            # then reports the whole turn as reasoning, as the reference parser does.
            where = "in the reasoning (the turn never closed it)"
        else:
            where = None
        print(f"== {mode} tool result: {how}, uses the result: {where or 'FAIL: nowhere'}")
        print(f"   content:   {a[1]!r:.300}")
        if not a[1]:
            print(f"   reasoning: {a[0]!r:.300}")
        failures += (not ok) + (where is None)

    # concurrency: the same requests at once must keep their structure
    jobs = [dict(v, max_tokens=args.max_tokens, temperature=0) for v in requests.values()] * 4
    with cf.ThreadPoolExecutor(len(jobs)) as pool:
        got = list(pool.map(lambda r: whole(client, model, **r), jobs))
    names = list(requests) * 4
    texts = sum(same_text(g, answers[n]) for g, n in zip(got, names))
    shapes = sum(structure(g) == structure(answers[n]) for g, n in zip(got, names))
    print(f"== {len(jobs)} concurrent requests: {shapes}/{len(jobs)} keep their structure, "
          f"{texts}/{len(jobs)} the very same text as alone")
    failures += shapes < len(jobs)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
