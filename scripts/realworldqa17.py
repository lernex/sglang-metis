# SPDX-License-Identifier: Apache-2.0
"""A slice of RealWorldQA through a running ``sglang.launch_server`` for Metis-1.7.

    python scripts/realworldqa17.py --url http://127.0.0.1:30000 --model <served name> \\
        --data-dir <folder with data/test-*.parquet> --limit 100 --concurrency 4 --out result.json

RealWorldQA (xai-org) has 765 photos from vehicles and the world, each with one question and an
easily verified answer, mostly a letter, a number or yes/no. The first ``--limit`` rows are asked in
thinking mode (the paper's ``think`` mode for this benchmark), and the answer is the reply's
content after the reasoning. A reply scores when its first word, lower-cased and stripped of
punctuation, equals the gold answer; this matches the answers in the set, which are single tokens.

Needs pyarrow (for the parquet files) and the standard library otherwise.
"""

from __future__ import annotations

import argparse
import base64
import concurrent.futures
import glob
import json
import re
import time
import urllib.request
from pathlib import Path


def post(url: str, body: dict, timeout: float = 1800.0) -> dict:
    request = urllib.request.Request(
        url + "/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read())


def image_url(raw: bytes) -> str:
    mime = "image/jpeg" if raw[:3] == b"\xff\xd8\xff" else "image/png"
    return f"data:{mime};base64," + base64.b64encode(raw).decode()


def first_word(text: str) -> str:
    words = re.findall(r"[A-Za-z0-9.+\-]+", text or "")
    return words[0].lower().strip(".") if words else ""


def load_rows(data_dir: Path) -> list[dict]:
    import pyarrow.parquet as pq

    rows: list[dict] = []
    for path in sorted(glob.glob(str(data_dir / "data" / "test-*.parquet"))):
        rows.extend(pq.read_table(path).to_pylist())
    return rows


def ask(url: str, model: str, row: dict, max_tokens: int) -> dict:
    raw = row["image"]["bytes"]
    body = {
        "model": model,
        "temperature": 0,
        "max_tokens": max_tokens,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": image_url(raw)}},
                    {"type": "text", "text": row["question"]},
                ],
            }
        ],
    }
    started = time.time()
    reply = post(url, body)
    choice = reply["choices"][0]
    answer = choice["message"].get("content") or ""
    gold = str(row["answer"]).strip()
    reasoning = choice["message"].get("reasoning_content") or ""
    return {
        "gold": gold,
        "reply": answer,
        # An empty reply keeps its reasoning, so the cause is visible in the result file.
        "reasoning": reasoning[-1500:] if not answer.strip() else None,
        "correct": first_word(answer) == first_word(gold),
        "finish": choice.get("finish_reason"),
        "completion_tokens": reply["usage"]["completion_tokens"],
        "prompt_tokens": reply["usage"]["prompt_tokens"],
        "seconds": round(time.time() - started, 2),
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--url", default="http://127.0.0.1:30000")
    p.add_argument("--model", required=True)
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--limit", type=int, default=100)
    p.add_argument("--concurrency", type=int, default=4)
    p.add_argument("--max-tokens", type=int, default=4096)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()

    rows = load_rows(args.data_dir)[: args.limit]
    started = time.time()
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        results = list(pool.map(lambda r: ask(args.url, args.model, r, args.max_tokens), rows))
    wall = time.time() - started
    correct = sum(r["correct"] for r in results)
    completion = sum(r["completion_tokens"] for r in results)
    summary = {
        "benchmark": "RealWorldQA (first %d of 765)" % len(rows),
        "mode": "think",
        "model": args.model,
        "accuracy": round(100.0 * correct / len(results), 2),
        "correct": correct,
        "total": len(results),
        "truncated": sum(r["finish"] == "length" for r in results),
        "wall_seconds": round(wall, 1),
        "completion_tokens_per_second": round(completion / wall, 2),
        "concurrency": args.concurrency,
        "paper_full_set_think": 54.90,
        "results": results,
    }
    args.out.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({k: summary[k] for k in summary if k != "results"}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
