# SPDX-License-Identifier: Apache-2.0
"""Metis-1.7 Logos Research Preview in SGLang against the native model's logits.

Scores SGLang's top-20 prompt logprobs on the three reference prompts against the reference logits
(``prompts.json`` and ``native_logits.pt``): mean top-20 KL(native || SGLang) renormalized on
SGLang's top 20, its max over positions, and top-1 agreement, the metric the references' README
defines. Every reference row is scored: row t is the prediction after token t, which SGLang reports
as the input logprobs of token t + 1, and for the last row as the first output token's.

Modes, each a different path through the engine:

* ``whole``   each prompt alone, one prefill;
* ``batch``   all three prompts in one call (batch independence);
* ``chunked`` prefill in chunks of ``--chunk`` tokens (state carried between chunks);
* ``decode``  each prompt's 48 greedy tokens, scored once as SGLang decoded them (decode path,
              CUDA graphs) and once as one prefill of prompt + output: the two must agree;
* ``cached``  a second turn resumed from the first turn's cached state: turn A (the prose prompt
              twice, 600 tokens) answers 24 tokens, then turn B (A, its answer and the thinking
              prompt) runs once cold and once after A with prefix caching on; the warm run must
              reuse A's state and give the cold run's 24 greedy tokens and first-token logprobs.

    python scripts/kl17.py --model Lernex/Metis-1.7-Logos-Research-Preview-NVFP4 --modes whole,batch
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time

import torch

TOP = 20


def kl_top(top, ref_row: torch.Tensor) -> tuple[float, bool]:
    """KL(ref || SGLang) on SGLang's reported tokens, both renormalized there; top-1 agreement."""
    top = sorted(top, key=lambda x: -x[0])[:TOP]
    ids = torch.tensor([t for _, t, *_ in top])
    v = torch.tensor([lp for lp, *_ in top], dtype=torch.float64)
    r = torch.log_softmax(ref_row.double(), -1)[ids]
    v = v - torch.logsumexp(v, 0)
    r = r - torch.logsumexp(r, 0)
    kl = float((r.exp() * (r - v)).sum())
    return kl, int(ids[0]) == int(torch.argmax(ref_row))


def rows(out) -> list:
    """Per reference row t (the prediction after token t): SGLang's top-20 logprobs."""
    meta = out["meta_info"]
    got = list(meta["input_top_logprobs"][1:])
    got.append(meta["output_top_logprobs"][0])
    return got


def score(name, got, ref) -> dict:
    kls, agree = zip(*(kl_top(e, ref[t]) for t, e in enumerate(got)))
    return {"prompt": name, "top20_kl": sum(kls) / len(kls), "top20_kl_max": max(kls),
            "top1_agree": sum(agree) / len(agree), "positions": len(kls)}


def make_engine(args, **over):
    import sglang as sgl

    kw = dict(
        model_path=args.model,
        context_length=args.context_length,
        mem_fraction_static=args.mem_fraction_static,
        max_running_requests=8,
        disable_radix_cache=True,
        log_level=os.environ.get("KL17_LOG_LEVEL", "warning"),
    )
    if args.eager:
        kw["disable_cuda_graph"] = True
    if args.cpu_offload_gb:
        kw["cpu_offload_gb"] = args.cpu_offload_gb
    kw.update(over)
    return sgl.Engine(**kw)


def run(engine, ids_list, max_new_tokens=1):
    return engine.generate(
        input_ids=ids_list,
        sampling_params={"max_new_tokens": max_new_tokens, "temperature": 0.0},
        return_logprob=True,
        logprob_start_len=0,
        top_logprobs_num=TOP,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", required=True)
    ap.add_argument("--refs", required=True, help="folder with prompts.json and native_logits.pt")
    ap.add_argument("--modes", default="whole,batch")
    ap.add_argument("--only", default="")
    ap.add_argument("--chunk", type=int, default=64)
    ap.add_argument("--context-length", type=int, default=8192)
    ap.add_argument("--mem-fraction-static", type=float, default=0.85)
    ap.add_argument("--cpu-offload-gb", type=float, default=0)
    ap.add_argument("--eager", action="store_true", help="no CUDA graphs")
    ap.add_argument("--json")
    args = ap.parse_args()

    prompts = json.load(open(os.path.join(args.refs, "prompts.json")))
    native = torch.load(os.path.join(args.refs, "native_logits.pt"))
    names = [n for n in prompts if not args.only or n in args.only.split(",")]
    results = []

    def report(mode, outs):
        for n in names:
            s = score(n, rows(outs[n]), native[n].float())
            s["mode"] = mode
            results.append(s)
            print(f"{mode:8s} {n:18s} top20 KL {s['top20_kl']:.5f} (max {s['top20_kl_max']:.4f}) "
                  f"top-1 {s['top1_agree']:.4f}", flush=True)

    modes = args.modes.split(",")
    base = [m for m in modes if m in ("whole", "batch", "decode")]
    if base:
        t0 = time.time()
        engine = make_engine(args)
        print(f"   (engine up in {time.time() - t0:.0f}s)", flush=True)
        if "whole" in base:
            t0 = time.time()
            report("whole", {n: run(engine, prompts[n]) for n in names})
            print(f"   ({time.time() - t0:.1f}s)", flush=True)
        if "batch" in base:
            outs = run(engine, [prompts[n] for n in names])
            report("batch", dict(zip(names, outs)))
        if "decode" in base:
            for n in names:
                gen = run(engine, prompts[n], max_new_tokens=48)
                out_ids = [t for _, t, *_ in gen["meta_info"]["output_token_logprobs"]]
                dec = gen["meta_info"]["output_top_logprobs"]
                full = run(engine, prompts[n] + out_ids)
                pre = full["meta_info"]["input_top_logprobs"]
                L = len(prompts[n])
                kls = []
                for j in range(1, len(out_ids)):
                    # decode row j predicts output token j (row 0 came from the prefill itself);
                    # the one-prefill run scores that token at position L + j
                    a = {t: lp for lp, t, *_ in dec[j]}
                    b = {t: lp for lp, t, *_ in pre[L + j]}
                    common = sorted(set(a) & set(b), key=lambda t: -b[t])[:TOP]
                    pa = torch.tensor([a[t] for t in common], dtype=torch.float64)
                    pb = torch.tensor([b[t] for t in common], dtype=torch.float64)
                    pa, pb = pa - torch.logsumexp(pa, 0), pb - torch.logsumexp(pb, 0)
                    kls.append(float((pb.exp() * (pb - pa)).sum()))
                r = {"mode": "decode", "prompt": n, "decode_vs_prefill_kl": sum(kls) / len(kls),
                     "decode_vs_prefill_kl_max": max(kls), "tokens": len(out_ids)}
                results.append(r)
                print(f"decode   {n:18s} decode vs prefill KL {r['decode_vs_prefill_kl']:.6f} "
                      f"(max {r['decode_vs_prefill_kl_max']:.5f}) over {len(kls)} generated tokens", flush=True)
        engine.shutdown()
        _free()
    if "chunked" in modes:
        engine = make_engine(args, chunked_prefill_size=args.chunk, max_running_requests=1)
        report(f"chunk{args.chunk}", {n: run(engine, prompts[n]) for n in names})
        engine.shutdown()
        _free()
    if "cached" in modes:
        engine = make_engine(args, disable_radix_cache=False)
        sp = {"max_new_tokens": 24, "temperature": 0.0}
        gen = lambda ids: engine.generate(input_ids=ids, sampling_params=sp, return_logprob=True,
                                          top_logprobs_num=TOP)
        toks = lambda o: [t for _, t, *_ in o["meta_info"]["output_token_logprobs"]]
        turn_a = prompts["prose"] + prompts["prose"]
        a = gen(turn_a)
        turn_b = turn_a + toks(a) + prompts["chat_think"]
        engine.flush_cache()
        cold = gen(turn_b)
        engine.flush_cache()
        gen(turn_a)
        warm = gen(turn_b)
        first = lambda o: {t: lp for lp, t, *_ in o["meta_info"]["output_top_logprobs"][0]}
        results.append(_continuation(first(cold), first(warm), toks(cold), toks(warm),
                                     warm["meta_info"].get("cached_tokens"), len(turn_b), len(turn_a)))
        engine.shutdown()
        _free()
    if args.json:
        with open(args.json, "w") as f:
            json.dump(results, f, indent=1)


def _logprob_map(entry) -> dict:
    """{token id: logprob} from a vLLM logprobs entry or a plain dict."""
    return {int(k): float(getattr(v, "logprob", v)) for k, v in entry.items()}


def _continuation(cold, warm, cold_ids, warm_ids, cached, total, turn_a) -> dict:
    """The warm turn against the cold one: first-token KL on the common top tokens, greedy match."""
    a, b = _logprob_map(cold), _logprob_map(warm)
    common = sorted(set(a) & set(b), key=lambda t: -a[t])[:TOP]
    pa = torch.tensor([a[t] for t in common], dtype=torch.float64)
    pb = torch.tensor([b[t] for t in common], dtype=torch.float64)
    pa, pb = pa - torch.logsumexp(pa, 0), pb - torch.logsumexp(pb, 0)
    kl = float((pa.exp() * (pa - pb)).sum())
    r = {"mode": "cached", "turn_b_tokens": total, "turn_a_tokens": turn_a, "cached_tokens": cached,
         "first_token_kl_cold_vs_warm": kl, "same_24_tokens": cold_ids == warm_ids}
    print(f"cached   turn B of {total} tokens: {cached} served from turn A's cached state; "
          f"cold vs warm first-token KL {kl:.6f}, same 24 greedy tokens: {cold_ids == warm_ids}", flush=True)
    return r


def _free():
    import gc

    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
