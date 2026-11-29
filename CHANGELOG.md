# Changelog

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
