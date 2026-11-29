# SPDX-License-Identifier: Apache-2.0
"""Drive a running ``sglang.launch_server`` for Metis-1.7 with images, through the OpenAI API.

    python scripts/serve_vision17.py --url http://127.0.0.1:30000 --model <served name> \\
        --images path/to/images --out result.json --concurrency 8

Checks, in order:

* text only: a short greeting answers;
* each image (every PNG, JPEG or WebP in ``--images``): a one-sentence description at temperature 0,
  and the first output token's top-5 logprobs (``max_tokens=1``), which the reference comparison
  reads;
* determinism: the first image's first-token logprobs, asked cold twice (cache flushed) and warm
  once; cold-vs-cold must match, and the warm gap shows the prefix cache's own effect;
* throughput: ``--concurrency`` image requests at once, each asking for ``--tokens`` tokens, with
  the prompt and completion tokens per second.

Writes one JSON file with every answer and number. Needs only the standard library.
"""

from __future__ import annotations

import argparse
import base64
import concurrent.futures
import json
import mimetypes
import statistics
import time
import urllib.request
from pathlib import Path

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp"}
DESCRIBE = "Describe this image in one sentence."


def post(url: str, body: dict, timeout: float = 900.0) -> dict:
    request = urllib.request.Request(
        url + "/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read())


def data_url(path: Path) -> str:
    mime = mimetypes.guess_type(path.name)[0] or "image/png"
    return f"data:{mime};base64," + base64.b64encode(path.read_bytes()).decode()


def user_turn(image: Path | None, text: str) -> list[dict]:
    parts: list[dict] = []
    if image is not None:
        parts.append({"type": "image_url", "image_url": {"url": data_url(image)}})
    parts.append({"type": "text", "text": text})
    return [{"role": "user", "content": parts}]


def flush(url: str) -> None:
    urllib.request.urlopen(urllib.request.Request(url + "/flush_cache", method="POST"), timeout=60).read()


def chat(url: str, model: str, messages: list[dict], **kw) -> dict:
    # Direct answers: thinking off, so the answer itself is what the budget buys.
    body = {
        "model": model,
        "messages": messages,
        "temperature": 0,
        "chat_template_kwargs": {"enable_thinking": False},
        **kw,
    }
    started = time.time()
    reply = post(url, body)
    reply["_seconds"] = time.time() - started
    return reply


def first_token_top(reply: dict) -> list[tuple[str, float]]:
    content = reply["choices"][0]["logprobs"]["content"][0]
    return [(t["token"], round(t["logprob"], 5)) for t in content["top_logprobs"]]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--url", default="http://127.0.0.1:30000")
    p.add_argument("--model", required=True)
    p.add_argument("--images", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--concurrency", type=int, default=8)
    p.add_argument("--tokens", type=int, default=128)
    args = p.parse_args()

    images = sorted(f for f in args.images.iterdir() if f.suffix.lower() in IMAGE_SUFFIXES)
    result: dict = {"model": args.model, "images": [f.name for f in images]}

    text = chat(args.url, args.model, [{"role": "user", "content": "Say hello in five words."}], max_tokens=24)
    result["text_only"] = text["choices"][0]["message"]["content"]

    result["per_image"] = {}
    for image in images:
        described = chat(args.url, args.model, user_turn(image, DESCRIBE), max_tokens=64)
        first = chat(
            args.url,
            args.model,
            user_turn(image, DESCRIBE),
            max_tokens=1,
            logprobs=True,
            top_logprobs=5,
        )
        result["per_image"][image.name] = {
            "description": described["choices"][0]["message"]["content"],
            "prompt_tokens": described["usage"]["prompt_tokens"],
            "first_token_top5": first_token_top(first),
        }

    again = chat(
        args.url,
        args.model,
        user_turn(images[0], DESCRIBE),
        max_tokens=1,
        logprobs=True,
        top_logprobs=5,
    )
    def gap(a, b):
        common = {t: lp for t, lp in a}
        gaps = [abs(lp - common[t]) for t, lp in b if t in common]
        return round(max(gaps), 5) if gaps else None

    # The same request asked cold (the radix cache flushed first) twice, and warm (cache kept).
    # A cold-vs-cold gap of zero means the image path is deterministic; a warm-vs-cold gap is
    # the prefix cache's own effect, which the text path has too.
    probe = user_turn(images[0], DESCRIBE)
    cold = []
    for _ in range(2):
        flush(args.url)
        cold.append(first_token_top(chat(args.url, args.model, probe, max_tokens=1, logprobs=True, top_logprobs=5)))
    warm = first_token_top(chat(args.url, args.model, probe, max_tokens=1, logprobs=True, top_logprobs=5))
    result["first_token_cold_vs_cold_max_logprob_gap"] = gap(cold[0], cold[1])
    result["first_token_cold_vs_warm_max_logprob_gap"] = gap(cold[0], warm)
    result["first_token_cold_top5"] = cold
    result["first_token_warm_top5"] = warm

    # The same probe on text alone: the control for the image path's own variation.
    text_probe = [{"role": "user", "content": "The capital of France is?"}]
    text_cold = []
    for _ in range(2):
        flush(args.url)
        text_cold.append(first_token_top(chat(args.url, args.model, text_probe, max_tokens=1, logprobs=True,
                                              top_logprobs=5)))
    result["text_first_token_cold_vs_cold_max_logprob_gap"] = gap(text_cold[0], text_cold[1])
    result["text_first_token_cold_top5"] = text_cold

    jobs = [images[i % len(images)] for i in range(args.concurrency)]
    started = time.time()
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        replies = list(
            pool.map(
                lambda img: chat(args.url, args.model, user_turn(img, DESCRIBE), max_tokens=args.tokens,
                                 ignore_eos=True),
                jobs,
            )
        )
    wall = time.time() - started
    completion = sum(r["usage"]["completion_tokens"] for r in replies)
    prompt = sum(r["usage"]["prompt_tokens"] for r in replies)
    result["throughput"] = {
        "concurrency": args.concurrency,
        "requests": len(replies),
        "wall_seconds": round(wall, 2),
        "completion_tokens": completion,
        "prompt_tokens": prompt,
        "completion_tokens_per_second": round(completion / wall, 2),
        "total_tokens_per_second": round((completion + prompt) / wall, 2),
        "median_request_seconds": round(statistics.median(r["_seconds"] for r in replies), 2),
    }

    args.out.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({k: result[k] for k in ("text_only", "first_token_cold_vs_cold_max_logprob_gap",
                                             "first_token_cold_vs_warm_max_logprob_gap",
                                             "text_first_token_cold_vs_cold_max_logprob_gap", "throughput")},
                     indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
