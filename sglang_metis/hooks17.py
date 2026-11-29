# SPDX-License-Identifier: Apache-2.0
"""Two hooks that feed Metis-1.7's host n-gram memory in SGLang.

* When the scheduler hands a batch to the worker, the token ids it feeds and the few before them
  are already on the host (every request keeps its prompt and output ids): start the gather on a
  thread right then, so it runs while SGLang builds the forward batch and its metadata.
* Before a decode step, finish it and copy the rows in, since a replayed CUDA graph cannot stop
  for the host. Prefill steps finish it lazily, right before the first injection layer.

Both hooks do nothing for any other model. They need the scheduler to run without overlap, which
the plugin sets for this architecture (the ids of a decode step must have been sampled already).
"""

from __future__ import annotations

import numpy as np

_INSTALLED = False


def _metis_model(model_runner):
    model = getattr(model_runner, "_metis17_model", None)
    if model is None:
        raw = getattr(model_runner, "model", None)
        model = raw if hasattr(raw, "ngram_begin") else False
        if raw is not None:
            model_runner._metis17_model = model
    return model or None


IMAGE_PAD_TOKEN_ID = 36


def _token(req, i: int, n_prompt: int) -> int:
    return int(req.origin_input_ids[i]) if i < n_prompt else int(req.output_ids[i - n_prompt])


def host_inputs(batch, depth: int, vocab: int):
    """(token ids [T], per-request starts [R], lookback ids [R, depth] oldest first, -1 for none).

    An image's pad tokens reach the scheduler as per-image pad values (at or above the vocabulary);
    the n-gram memory hashes the image pad token they stand for, as training did.
    """
    reqs = batch.reqs
    decode = batch.forward_mode.is_decode()
    ids: list[int] = []
    starts = np.zeros(len(reqs), dtype=np.int64)
    look = np.full((len(reqs), depth), -1, dtype=np.int64)
    for r, req in enumerate(reqs):
        n_prompt = len(req.origin_input_ids)
        total = n_prompt + len(req.output_ids)
        if decode:
            first, count = total - 1, 1
        else:
            first, count = int(batch.prefix_lens[r]), int(batch.extend_lens[r])
        starts[r] = len(ids)
        end = first + count
        if end <= n_prompt:
            ids.extend(int(t) for t in req.origin_input_ids[first:end])
        else:
            ids.extend(_token(req, i, n_prompt) for i in range(first, end))
        for j in range(depth):
            i = first - depth + j
            if i >= 0:
                look[r, j] = _token(req, i, n_prompt)
    tokens = np.asarray(ids, dtype=np.int64)
    tokens[tokens >= vocab] = IMAGE_PAD_TOKEN_ID
    look[look >= vocab] = IMAGE_PAD_TOKEN_ID
    return tokens, starts, look


def install() -> None:
    global _INSTALLED
    if _INSTALLED:
        return
    from sglang.srt.managers.tp_worker import TpModelWorker
    from sglang.srt.model_executor.model_runner import ModelRunner

    generate = TpModelWorker.forward_batch_generation
    forward_raw = ModelRunner._forward_raw

    def forward_batch_generation(self, batch=None, *args, **kwargs):
        if batch is not None:
            model = _metis_model(self.model_runner)
            if model is not None and not batch.forward_mode.is_idle() and batch.reqs:
                ids, starts, look = host_inputs(
                    batch, model.ngram.host.max_order - 1, model.config.vocab_size
                )
                model.ngram_begin(ids, starts, look)
        return generate(self, batch, *args, **kwargs)

    def _forward_raw(self, forward_batch, *args, **kwargs):
        model = _metis_model(self)
        if model is not None and forward_batch.forward_mode.is_decode():
            model.ngram.deliver(int(forward_batch.batch_size))
        return forward_raw(self, forward_batch, *args, **kwargs)

    TpModelWorker.forward_batch_generation = forward_batch_generation
    ModelRunner._forward_raw = _forward_raw
    _INSTALLED = True
