# Changelog

## 0.3.1 (2026-11-29)

Metis repositories can ship Transformers processor files and still serve at the default trust.

- SGLang never calls `AutoProcessor` for a Metis-1.6 or Metis-1.7 repository. Its processor
  call, which reads a repository's `auto_map` as custom code unless `--trust-remote-code` is set,
  now loads the tokenizer for these repositories instead, the object it already gets for a
  repository with no processor files. The plugin's own image processor and vision tower are used
  as before. Other models take SGLang's original path.
- The loader is installed at the call sites SGLang binds `get_processor` in, so a replacement
  in one module does not leave another on the original.
- Checked on an RTX 5070 Ti (16 GB): a copy of the NVFP4 repository with the Transformers
  processor files and their `auto_map` added serves at the default trust. A one-image request (a solid red square) answers
  "Red", and a text request gives the same greedy tokens as 0.3.0 (`Paris.`), with first-token
  logprobs within 0.25 of the 0.3.0 run.

## 0.3.0 (2026-11-29)

Images for Metis-1.7 Logos Research Preview.

- **Image input for Metis-1.7** through the OpenAI `image_url` content part, with the same serve
  command: the plugin's own SigLIP2 vision tower and projector, a processor that resizes each
  image to whole 32-pixel cells within 1,048,576 pixels, and the image positions routed with the
  vision biases of the MoE. FP8 needs `--mem-fraction-static 0.88 --context-length 16384` on a
  16 GB card, and NVFP4 takes `--max-prefill-tokens 4096` for concurrent image requests. Images
  are verified end to end on FP8 and NVFP4. BF16 shares the vision path and is checked at the
  component level only; it needs a 32 GB card to serve. The README's Images section has the
  examples and the measurements.

## 0.2.0 (2026-11-28)

Metis-1.7 Logos Research Preview, from the first day.

- **Serve Metis-1.7 Logos Research Preview** in BF16, FP8 and NVFP4: `Lernex/Metis-1.7-Logos-Research-Preview`,
  `Lernex/Metis-1.7-Logos-Research-Preview-FP8` and `Lernex/Metis-1.7-Logos-Research-Preview-NVFP4`, with the same
  `--reasoning-parser metis --tool-call-parser metis` flags as 1.6. No `--trust-remote-code`.
- **The n-gram memory stays off the GPU**: the 11.6 GB ternary tables are memory-mapped and
  gathered on a host thread while SGLang builds each step, and only the rows the step needs
  reach the GPU.
- **Radix caching for 1.7**: a request's whole state is one page in SGLang's Mamba pool, so a
  conversation's next turn resumes from the exact state the previous turn ended in.
- **One parser name for both chat formats**: `metis` reads metis-chat/v1 (1.6) and v2 (1.7)
  from the tokenizer, whole and streamed.
- The plugin sets what Metis-1.7 needs: no overlap scheduling, eager prefill with decode CUDA
  graphs, a 65,536-token default context, the Mamba pool sized to the memory an unused token KV
  cache would take, the NVFP4 experts on the W4A16 Marlin MoE, and BF16 activations for the FP8
  dense layers and the NVFP4 experts (`SGLANG_METIS_FP8_ACTIVATIONS=fp8` and
  `SGLANG_METIS_NVFP4_ACTIVATIONS=fp4` quantize them too).
- `--cpu-offload-gb` serves the BF16 repository on a 16 GB card, with its MoE layers on the host.
- The mHC's Sinkhorn balancing runs as one Triton kernel per call instead of a loop of PyTorch
  operations.
- The package now ships a NOTICE for the Mamba-3 kernels it carries from `mamba_ssm`.

Metis-1.6 serves as it did in 0.1.0.

## 0.1.0

Metis-1.6 Logos and Praxis, BF16 and FP8, with the `metis` reasoning and tool-call parsers.
