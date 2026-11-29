# SPDX-License-Identifier: Apache-2.0
"""Offline throughput of Metis-1.7 Logos Research Preview in SGLang at a few stream counts.

Each round runs N requests at once, each a fixed prompt of ``--input`` tokens generating exactly
``--output`` tokens (EOS ignored). Reports the aggregate rate (output tokens per second of the whole
round), the decode rate (the round minus the time a one-token round of the same requests takes)
and that prefill time.

    python scripts/bench17.py --model Lernex/Metis-1.7-Logos-Research-Preview-NVFP4 --streams 1,8,32
"""

from __future__ import annotations

import argparse
import json
import time


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", required=True)
    ap.add_argument("--streams", default="1,8,32")
    ap.add_argument("--input", type=int, default=128)
    ap.add_argument("--output", type=int, default=256)
    ap.add_argument("--context-length", type=int, default=4096)
    ap.add_argument("--mem-fraction-static", type=float, default=0.88)
    ap.add_argument("--cpu-offload-gb", type=float, default=0)
    ap.add_argument("--eager", action="store_true", help="no CUDA graphs")
    ap.add_argument("--json")
    args = ap.parse_args()

    import sglang as sgl
    from transformers import PreTrainedTokenizerFast

    streams = [int(s) for s in args.streams.split(",")]
    kw = dict(model_path=args.model, context_length=args.context_length, max_running_requests=max(streams),
              mem_fraction_static=args.mem_fraction_static, disable_radix_cache=True,
              cuda_graph_max_bs_decode=max(streams), log_level="warning")
    if args.eager:
        kw["disable_cuda_graph"] = True
    if args.cpu_offload_gb:
        kw["cpu_offload_gb"] = args.cpu_offload_gb
    engine = sgl.Engine(**kw)
    tok = PreTrainedTokenizerFast(tokenizer_file=f"{args.model}/tokenizer.json")
    text = "The Industrial Revolution transformed manufacturing, transport and daily life. " * 64
    base = tok.encode(text, add_special_tokens=False)[: args.input]
    results = []
    for n in streams:
        # vary the first token so no two requests are identical
        prompts = [[base[(i * 7) % len(base)]] + base[1:] for i in range(n)]
        engine.generate(input_ids=prompts[: min(n, 2)],
                        sampling_params={"max_new_tokens": 8, "ignore_eos": True})
        t0 = time.perf_counter()
        engine.generate(input_ids=prompts, sampling_params={"max_new_tokens": 1, "temperature": 0.0,
                                                            "ignore_eos": True})
        ttft = time.perf_counter() - t0
        t0 = time.perf_counter()
        outs = engine.generate(input_ids=prompts, sampling_params={"max_new_tokens": args.output,
                                                                   "temperature": 0.0, "ignore_eos": True})
        dt = time.perf_counter() - t0
        tokens = sum(o["meta_info"]["completion_tokens"] for o in outs)
        decode = tokens / max(dt - ttft, 1e-9)
        r = {"streams": n, "output_tokens": tokens, "seconds": dt, "tok_s": tokens / dt,
             "decode_tok_s": decode, "prefill_s": ttft}
        results.append(r)
        print(f"streams {n:3d}: {tokens / dt:8.1f} tok/s overall, {decode:8.1f} tok/s decode, "
              f"prefill of the round {ttft * 1000:.0f} ms", flush=True)
    engine.shutdown()
    if args.json:
        with open(args.json, "w") as f:
            json.dump(results, f, indent=1)


if __name__ == "__main__":
    main()
