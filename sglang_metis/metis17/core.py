# SPDX-License-Identifier: Apache-2.0
"""Metis-1.7 numerics that do not depend on the serving engine.

The engine glue (vLLM or SGLang) owns the weights, the projections and the cache pages; this file
owns everything between them: the hyper-connection reads and writes, the routers, the Mamba-3
scan and step over the state slots, the compressed attention with its blocks and indexer, and
the rotary tables. Semantics follow the reference's cached path (one step feeds new tokens to
per-sequence state), with BF16 activations rounded where the native model rounds them.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F

from .kernels.angle_dt import angle_dt_fwd
from .kernels.mamba3_siso_fwd import mamba3_siso_fwd
from .kernels.mamba3_step import mamba3_step_slots
from .kernels.sinkhorn import fused_sinkhorn

BF16 = torch.bfloat16


def rms(x: torch.Tensor, weight: torch.Tensor | None, eps: float) -> torch.Tensor:
    """RMSNorm in FP32, weight applied before the caller casts back."""
    xf = x.float()
    y = xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + eps)
    return y if weight is None else y * weight.float()


# ------------------------------------------------------------------ the step's structure


@dataclass
class StepMeta:
    """What one forward step feeds each sequence.

    Tokens [0, num_decodes) are decode tokens, one sequence each. The rest are prefill chunks,
    one per entry of ``prefills`` as (first token, end token, first position, slot), with host
    ints, since a chunk's attention is laid out on the host.
    """

    positions: torch.Tensor  # [T] int64
    num_decodes: int
    decode_slots: torch.Tensor | None  # [num_decodes] int64
    prefills: list[tuple[int, int, int, int]] = field(default_factory=list)
    prefill_cu: torch.Tensor | None = None  # [P + 1] int32, token offsets within the prefill part
    prefill_slots: torch.Tensor | None = None  # [P] int64
    prefill_has_init: torch.Tensor | None = None  # [P] bool
    decode_max_pos: int | None = None  # host bound on decode positions, None when unknown
    _cache: dict = field(default_factory=dict)

    @property
    def num_tokens(self) -> int:
        return int(self.positions.shape[0])

    @property
    def num_prefill_tokens(self) -> int:
        return sum(t1 - t0 for t0, t1, _, _ in self.prefills)


# ------------------------------------------------------------------ hyper-connections


def mhc_coefficients(streams: torch.Tensor, ctrl_w, ctrl_b, base_logits, gate_scalars, iterations: int):
    """Per token: the Sinkhorn-balanced stream mix [T, n, n], read weights [T, n], write weights [T, n]."""
    T, n, D = streams.shape
    x = streams.reshape(T, n * D).float()
    rinv = torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6)
    proj = (x @ ctrl_w.float().t()) * rinv
    a = gate_scalars.float()
    scale = torch.cat((a[0].expand(n * n), a[1].expand(n), a[2].expand(n)))
    raw = base_logits.float() + ctrl_b.float() + scale * proj
    log_m = raw[:, : n * n].view(T, n, n) + 2.0 * torch.eye(n, device=streams.device)
    read = torch.softmax(raw[:, n * n : n * n + n], -1)
    write = torch.softmax(raw[:, n * n + n :], -1)
    if log_m.is_cuda and n & (n - 1) == 0:
        return fused_sinkhorn(log_m, iterations), read, write
    return sinkhorn_reference(log_m, iterations), read, write


def sinkhorn_reference(log_m: torch.Tensor, iterations: int) -> torch.Tensor:
    """The Sinkhorn sweeps in PyTorch, as ``fused_sinkhorn`` runs them: off-GPU, and to check it."""
    for _ in range(iterations):
        log_m = log_m - torch.logsumexp(log_m, dim=-1, keepdim=True)
        log_m = log_m - torch.logsumexp(log_m, dim=-2, keepdim=True)
    return log_m.exp()


def mhc_read(streams, conn, norm_w, iterations: int, eps: float = 1e-6):
    """(mixer input [T, D] bf16, mixed streams [T, n, D] bf16, write weights [T, n] fp32)."""
    M, r, w = mhc_coefficients(streams, conn["controller.weight"], conn["controller.bias"],
                               conn["base_logits"], conn["gate_scalars"], iterations)
    sf = streams.float()
    mixed = torch.einsum("toi,tid->tod", M, sf).to(streams.dtype)
    src = torch.einsum("ti,tid->td", r, sf)
    return rms(src, norm_w, eps).to(streams.dtype), mixed, w


def mhc_write(mixed: torch.Tensor, write: torch.Tensor, update: torch.Tensor, residual_scale: float):
    return (mixed.float() + residual_scale * write[:, :, None] * update.float()[:, None, :]).to(mixed.dtype)


# ------------------------------------------------------------------ routers


def route_pass0(logits: torch.Tensor, selection_bias: torch.Tensor, k: int):
    """``selection_bias`` is [E], or [T, E] when tokens select with different biases (images)."""
    E = selection_bias.shape[-1]
    sig = torch.sigmoid(logits[:, :E])
    sel = torch.topk(sig + selection_bias.float(), k, dim=-1).indices
    chosen = sig.gather(1, sel)
    gates = chosen / chosen.sum(-1, keepdim=True).clamp_min(1e-9)
    return sel, gates


def route_pass1(logits: torch.Tensor, selection_bias: torch.Tensor, null_bias: torch.Tensor, slots: int):
    """``slots`` slots by sigmoid plus bias; a slot whose margin over the null logit is at most
    ``null_bias`` computes nothing and its share of the gate mass goes to no expert.
    ``selection_bias`` is [E] or [T, E], as in route_pass0."""
    E = selection_bias.shape[-1]
    sig = torch.sigmoid(logits[:, :E])
    top = torch.topk(sig + selection_bias.float(), slots, dim=-1)
    sel = top.indices
    null_sig = torch.sigmoid(logits[:, E])
    real = (top.values - null_sig[:, None]) > null_bias.float()
    chosen = sig.gather(1, sel) * real
    mass = chosen.sum(-1) + (slots - real.sum(-1)) * null_sig
    gates = chosen / mass.clamp_min(1e-9)[:, None]
    return sel, gates


# ------------------------------------------------------------------ Mamba-3


class Mamba3Dims:
    def __init__(self, config) -> None:
        self.H = config.hidden_size * config.mamba_expand // config.mamba_head_dim
        self.P = config.mamba_head_dim
        self.N = config.mamba_d_state
        self.R = int(config.mamba_d_state * config.mamba_rope_fraction) // 2
        self.eps = float(config.mamba_norm_eps)
        self.chunk = int(getattr(config, "mamba_chunk_size", 64) or 64)


def _mamba3_recurrent(Cn, Bn, xv, ADT, DT, trap, ang, q_bias, k_bias, Dskip, angle0, ssm0, k0, v0):
    """The reference recurrence for one sequence (FP32): used off-GPU and to check the kernels."""
    T, H, P = xv.shape
    R = ang.shape[-1]
    th, st, kp, vp = angle0.clone(), ssm0.clone(), k0.clone(), v0.float().clone()
    q = Cn.float()[:, None, :] + q_bias[None]
    k = Bn.float()[:, None, :] + k_bias[None]
    sig = torch.sigmoid(trap.float())
    ys = []
    for t in range(T):
        th = th + torch.tanh(ang[t].float())[None, :] * math.pi * DT[t][:, None]
        th = th - 2 * math.pi * torch.floor(th / (2 * math.pi))
        c, s = torch.cos(th), torch.sin(th)

        def rot(u):
            u0, u1 = u[:, 0 : 2 * R : 2], u[:, 1 : 2 * R : 2]
            r = torch.stack((u0 * c - u1 * s, u0 * s + u1 * c), dim=-1).reshape(H, 2 * R)
            return torch.cat((r, u[:, 2 * R :]), dim=-1)

        qr, kr = rot(q[t]), rot(k[t])
        a = torch.exp(ADT[t])[:, None, None]
        beta = (torch.exp(ADT[t]) * DT[t] * (1 - sig[t]))[:, None, None]
        gamma = (sig[t] * DT[t])[:, None, None]
        v = xv[t].float()
        st = a * st + beta * vp[:, :, None] * kp[:, None, :] + gamma * v[:, :, None] * kr[:, None, :]
        kp, vp = kr, v
        ys.append(torch.einsum("hpn,hn->hp", st, qr) + Dskip[:, None] * v)
    return torch.stack(ys), th, st, kp, vp


def mamba3_scan(zx: torch.Tensor, ctrl: torch.Tensor, w: dict, dims: Mamba3Dims, slot: int, meta: StepMeta, bank):
    """The Mamba-3 SISO mixer between its projections: returns the gated output [T, H * P] (bf16)
    that ``out_proj`` takes, and advances every sequence's state in ``bank`` for this slot."""
    H, P, N, R, eps = dims.H, dims.P, dims.N, dims.R, dims.eps
    T = zx.shape[0]
    z = zx[:, : H * P]
    xv = zx[:, H * P :].reshape(T, H, P)
    Bc, Cc = ctrl[:, :N], ctrl[:, N : 2 * N]
    dd_dt = ctrl[:, 2 * N : 2 * N + H]
    dd_a = ctrl[:, 2 * N + H : 2 * N + 2 * H]
    trap = ctrl[:, 2 * N + 2 * H : 2 * N + 3 * H]
    ang = ctrl[:, 2 * N + 3 * H : 2 * N + 3 * H + R]
    Bn = rms(Bc, w["B_norm.weight"], eps).to(BF16)
    Cn = rms(Cc, w["C_norm.weight"], eps).to(BF16)
    DT = F.softplus(dd_dt.float() + w["dt_bias"].float())
    da = dd_a.float()
    A = -(da.clamp_min(0.0) + 1.0 / (1.0 - da.clamp_max(0.0))).clamp_min(1e-4)
    ADT = A * DT
    q_bias, k_bias, Dskip = w["C_bias"].float(), w["B_bias"].float(), w["D"].float()

    ssm, angle_st, k_st, v_st = bank.m_ssm[:, slot], bank.m_angle[:, slot], bank.m_k[:, slot], bank.m_v[:, slot]
    y = torch.empty((T, H, P), device=zx.device, dtype=torch.float32)
    nd = meta.num_decodes
    covered = nd + meta.num_prefill_tokens
    if covered < T:
        y[covered:] = 0  # padding past the step's sequences
    if not zx.is_cuda:
        seqs = [(i, i + 1, int(meta.positions[i]), meta.decode_slots[i]) for i in range(nd)] + list(meta.prefills)
        for t0, t1, start, sl in seqs:
            sl = int(sl)
            fresh = start == 0
            z0 = lambda t: torch.zeros_like(t) if fresh else t
            out = _mamba3_recurrent(Cn[t0:t1], Bn[t0:t1], xv[t0:t1], ADT[t0:t1], DT[t0:t1], trap[t0:t1], ang[t0:t1],
                                    q_bias, k_bias, Dskip, z0(angle_st[sl]), z0(ssm[sl]), z0(k_st[sl]), z0(v_st[sl].float()))
            y[t0:t1] = out[0]
            angle_st[sl], ssm[sl], k_st[sl] = out[1], out[2], out[3]
            v_st[sl] = out[4].to(v_st.dtype)
        yn = rms(y, None, eps).reshape(T, H * P) * w["gate_norm.weight"].float()
        return (yn * F.silu(z.float())).to(BF16)
    if nd:
        y[:nd] = mamba3_step_slots(
            Cn[:nd], Bn[:nd], xv[:nd], ADT[:nd], DT[:nd], trap[:nd], q_bias, k_bias,
            ang[:nd, None, :].expand(nd, H, R), Dskip, meta.decode_slots, meta.positions[:nd],
            angle_st, ssm, k_st, v_st,
        )
    if meta.prefills:
        lo = nd
        Tp = T - nd
        slots = meta.prefill_slots
        init = meta.prefill_has_init
        keep = init.float()
        ssm0 = ssm[slots] * keep[:, None, None, None]
        ang0 = angle_st[slots] * keep[:, None, None]
        k0 = k_st[slots] * keep[:, None, None]
        v0 = (v_st[slots].float() * keep[:, None, None]).to(BF16)
        Q = Cn[lo:][None, :, None, :]
        K = Bn[lo:][None, :, None, :]
        V = xv[lo:][None].to(BF16).contiguous()
        ADT_t = ADT[lo:].t()[None].contiguous()
        DT_t = DT[lo:].t()[None].contiguous()
        Trap_t = trap[lo:].t()[None].to(BF16).contiguous()
        Ang = ang[lo:].to(BF16)[None, :, None, :].expand(1, Tp, H, R).contiguous()
        cu = meta.prefill_cu
        ang_cs, ang_final = angle_dt_fwd(Ang, DT_t, init_state=ang0, chunk_size=dims.chunk,
                                         return_output_state=True, cu_seqlens=cu)
        outs = mamba3_siso_fwd(Q, K, V, ADT_t, DT_t, Trap_t, q_bias, k_bias, ang_cs, Dskip, None,
                               Initial_States=(ssm0, k0, v0), chunk_size=dims.chunk,
                               return_final_states=True, cu_seqlens=cu)
        y[lo:] = outs[0][0].float()
        f_ssm, f_k, f_v = outs[-1]
        ssm[slots] = f_ssm
        k_st[slots] = f_k.float()
        v_st[slots] = f_v.to(v_st.dtype)
        angle_st[slots] = ang_final.float()
    yn = rms(y, None, eps).reshape(T, H * P) * w["gate_norm.weight"].float()
    return (yn * F.silu(z.float())).to(BF16)


# ------------------------------------------------------------------ rotary tables


class Rope:
    """Partial rotate-halves RoPE on the trailing dims, YaRN past the base context.

    A step's tables are those of a sequence ``length`` long (the step's end): within the base
    context plain RoPE, past it YaRN frequencies and magnitude."""

    def __init__(self, rope_dims: int, theta: float, base: int, device) -> None:
        self.rope_dims = rope_dims
        self.base = base
        self.inv = 1.0 / (theta ** (torch.arange(0, rope_dims, 2, device=device, dtype=torch.float32) / rope_dims))
        self.ramp = ((base / (2 * math.pi / self.inv)) - 1.0).div(31.0).clamp(0.0, 1.0)

    def freqs(self, length: torch.Tensor):
        """inv [S, half], mscale [S] for lengths [S] (float)."""
        length = length.float()
        scale = (length / self.base).clamp_min(1.0)
        yarn = (1.0 - self.ramp) * (self.inv / scale[:, None]) + self.ramp * self.inv
        far = length > self.base
        inv = torch.where(far[:, None], yarn, self.inv.expand_as(yarn))
        mscale = torch.where(far, 0.1 * torch.log(scale) + 1.0, torch.ones_like(scale))
        return inv, mscale

    def cos_sin(self, pos: torch.Tensor, inv: torch.Tensor, mscale: torch.Tensor):
        """pos [..., K] with inv [..., half] broadcastable: cos, sin [..., K, half] (fp32, scaled)."""
        ang = pos.float()[..., None] * inv[..., None, :]
        return ang.cos() * mscale[..., None, None], ang.sin() * mscale[..., None, None]


def rope_tail(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, rope_dims: int) -> torch.Tensor:
    """Rotate the trailing rope_dims of x [..., D] (fp32 math); cos/sin broadcast to [..., half]."""
    half = rope_dims // 2
    d = x.shape[-1]
    xf = x.float()
    body, x1, x2 = xf[..., : d - rope_dims], xf[..., d - rope_dims : d - half], xf[..., d - half :]
    return torch.cat((body, x1 * cos - x2 * sin, x2 * cos + x1 * sin), dim=-1)


def rope_full_bf16(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """The indexer's rope over all dims, in BF16 arithmetic (every product and sum rounded)."""
    half = x.shape[-1] // 2
    xb = x.to(BF16)
    c, s = cos.to(BF16), sin.to(BF16)
    x1, x2 = xb[..., :half], xb[..., half:]
    return torch.cat((x1 * c - x2 * s, x2 * c + x1 * s), dim=-1)


# ------------------------------------------------------------------ compressed attention


class AttnDims:
    def __init__(self, config) -> None:
        self.NH = config.num_attention_heads
        self.Dh = config.head_dim
        self.rd = config.attention_rope_dims
        self.theta = float(config.rope_theta)
        self.base = int(config.rope_base_context)
        self.W = int(config.attention_window)
        self.hca = int(config.hca_ratio)
        self.csa = int(config.csa_ratio)
        self.top_k = int(config.csa_top_k)
        self.stride = int(config.csa_select_stride)
        self.horizon = int(config.csa_compressed_horizon)
        self.ih = int(config.indexer_heads)
        self.idim = int(config.indexer_head_dim)
        self.scale = self.Dh ** -0.5


def _pool(rows: torch.Tensor, bias: torch.Tensor, d: int) -> torch.Tensor:
    """Softmax pooling over positions: rows [..., m, 2d] = (score | value), bias [m, d]."""
    s, v = rows[..., :d].float(), rows[..., d : 2 * d].float()
    wts = torch.softmax(s + bias.float(), dim=-2)
    return (wts * v).sum(-2)


def _csa_pool(ext: torch.Tensor, pb: torch.Tensor, d: int, off: int, nblocks: int) -> torch.Tensor:
    """CSA's two overlapping series. ``ext`` [L, 4d (+...)] holds positions base0.., where series 1
    of the first new block starts at row 0 and series 0 at row ratio/2 (``off``)."""
    m = pb.shape[1]
    s0 = ext[off : off + m * nblocks, : 2 * d].reshape(nblocks, m, 2 * d)
    s1 = ext[: m * nblocks, 2 * d : 4 * d].reshape(nblocks, m, 2 * d)
    return 0.5 * (_pool(s0, pb[0, :m], d) + _pool(s1, pb[1, :m], d))


def _attend(q: torch.Tensor, keys: torch.Tensor, mask: torch.Tensor, sink: torch.Tensor, scale: float):
    """MQA where keys are the values: q [G, L, NH, D], keys [G, K, D], mask [G, L, K] -> [G, L, NH, D].

    Scores and probabilities are rounded to BF16 around the two GEMMs, as the native model's bmm
    path does; the softmax itself is FP32 with the sink logit in the denominator."""
    G, L, NH, D = q.shape
    qb = q.to(BF16).reshape(G, L * NH, D)
    kb = keys.to(BF16)
    scores = torch.bmm(qb, kb.transpose(1, 2)).view(G, L, NH, -1).float() * scale
    scores = scores.masked_fill(~mask[:, :, None, :], float("-inf"))
    sink_col = sink.float().view(1, 1, NH, 1).expand(G, L, NH, 1)
    probs = torch.softmax(torch.cat((scores, sink_col), dim=-1), dim=-1)[..., :-1]
    out = torch.bmm(probs.reshape(G, L * NH, -1).to(BF16), kb).view(G, L, NH, D)
    return out


def _top_blocks(scores: torch.Tensor, k: int) -> torch.Tensor:
    """The k highest scores; equal scores go to the later block (scores are never negative)."""
    n = scores.shape[-1]
    bits = (scores.float() + 0.0).contiguous().view(torch.int32).to(torch.int64)
    key = (bits << 20) | torch.arange(n, device=scores.device)
    return torch.topk(key, k=k, dim=-1).indices


class CompressedAttention:
    """HCA and CSA over the per-sequence state in a ``StateBank``.

    Slots in the bank: ``a_win[:, ai]`` the window ring of normalized unroped keys,
    ``h_raw/c_raw[:, ci]`` the compressor's raw rows, ``h_blk/c_blk[:, ci]`` the completed blocks
    (CSA: 256 key + 64 index columns), ``c_entry[:, ci]`` the last selection group's indexer
    query and head weights.
    """

    def __init__(self, dims: AttnDims, device) -> None:
        self.d = dims
        self.rope = Rope(dims.rd, dims.theta, dims.base, device)
        self.irope = Rope(dims.idim, dims.theta, dims.base, device)

    # -- blocks --------------------------------------------------------------------------
    def _hca_blocks(self, raw, w):
        d = self.d
        n = raw.shape[0] // d.hca
        rows = raw[: n * d.hca].reshape(n, d.hca, 2 * d.Dh)
        pooled = _pool(rows, w["compress_pos_bias"][: d.hca], d.Dh)
        return rms(pooled, w["kv_norm.weight"], 1e-6).to(BF16)

    def _csa_blocks(self, ext, w, nblocks):
        """ext [4 * nblocks + 2, 1280]: positions from 4 * b0 - 2."""
        d = self.d
        half = d.csa // 2
        key = _csa_pool(ext[:, : 4 * d.Dh], w["compress_pos_bias"], d.Dh, half, nblocks)
        idx = _csa_pool(ext[:, 4 * d.Dh :], w["indexer_pos_bias"], d.idim, half, nblocks)
        key = rms(key, w["kv_norm.weight"], 1e-6).to(BF16)
        idx = rms(idx, w["indexer_norm.weight"], 1e-6).to(BF16)
        return torch.cat((key, idx), dim=-1)

    # -- one call ------------------------------------------------------------------------
    def __call__(self, kind, q, kv, comp, ix, iq, iw, w, ai, ci, meta: StepMeta, bank):
        """q [T, NH, Dh] (head-normed, unroped), kv [T, Dh] (normed), comp [T, C], CSA: ix [T, 256],
        iq [T, ih, idim], iw [T, ih] fp32. Returns attention output [T, NH, Dh] (bf16)."""
        T = q.shape[0]
        out = torch.empty((T, self.d.NH, self.d.Dh), device=q.device, dtype=BF16)
        nd = meta.num_decodes
        covered = nd + meta.num_prefill_tokens
        if covered < T:
            out[covered:] = 0  # padding past the step's sequences
        if nd:
            out[:nd] = self._decode(kind, q[:nd], kv[:nd], comp[:nd],
                                    None if ix is None else ix[:nd], None if iq is None else iq[:nd],
                                    None if iw is None else iw[:nd], w, ai, ci, meta, bank)
        for (t0, t1, start, slot) in meta.prefills:
            out[t0:t1] = self._prefill(kind, q[t0:t1], kv[t0:t1], comp[t0:t1],
                                       None if ix is None else ix[t0:t1], None if iq is None else iq[t0:t1],
                                       None if iw is None else iw[t0:t1], w, ai, ci, start, slot, bank)
        return out

    # -- prefill chunk of one sequence -----------------------------------------------------
    def _prefill(self, kind, q, kv, comp, ix, iq, iw, w, ai, ci, s, slot, bank):
        d = self.d
        dev = q.device
        T = q.shape[0]
        e = s + T
        W = d.W
        ratio = d.hca if kind == "hca" else d.csa
        win = bank.a_win[slot, ai]
        # window keys of earlier steps, then this chunk's
        w0 = max(0, s - (W - 1))
        if s > w0:
            old = win[torch.arange(w0, s, device=dev) % W]
            keys_ext = torch.cat((old, kv), 0)
        else:
            keys_ext = kv
        # complete every block this chunk closes
        if kind == "hca":
            braw, bblk = bank.h_raw[slot, ci], bank.h_blk[slot, ci]
            r0 = (s // ratio) * ratio
            if s > r0:
                raw_ext = torch.cat((braw[torch.arange(r0, s, device=dev) % ratio], comp), 0)
            else:
                raw_ext = comp
            b0, b1 = s // ratio, e // ratio
            if b1 > b0:
                bblk[b0:b1] = self._hca_blocks(raw_ext[: (b1 - b0) * ratio], w)
            keep = min(T, ratio)
            ppos = torch.arange(e - keep, e, device=dev)
            braw[ppos % ratio] = comp[T - keep :]
        else:
            braw, bblk = bank.c_raw[slot, ci], bank.c_blk[slot, ci]
            ring = braw.shape[0] - 1
            raw_new = torch.cat((comp, ix), dim=-1)
            b0, b1 = s // ratio, e // ratio
            base0 = b0 * ratio - ratio // 2
            pos_old = torch.arange(max(base0, 0), s, device=dev)
            parts = []
            if base0 < 0:
                parts.append(raw_new.new_zeros((-base0, raw_new.shape[1])))
            if pos_old.numel():
                parts.append(braw[pos_old % ring])
            parts.append(raw_new)
            ext = torch.cat(parts, 0) if len(parts) > 1 else raw_new
            if b1 > b0:
                bblk[b0:b1] = self._csa_blocks(ext[: (b1 - b0) * ratio + ratio // 2], w, b1 - b0)
            keep = min(T, ring)
            ppos = torch.arange(e - keep, e, device=dev)
            braw[ppos % ring] = raw_new[T - keep :]
            # the indexer query of the group the next step's first token belongs to
            entry = (e // d.stride) * d.stride
            if s <= entry < e:
                j = entry - s
                bank.c_entry[slot, ci] = torch.cat((iq[j].float().reshape(-1), iw[j].float()))
        nb = e // ratio
        # rope: queries and window keys at their positions with the step's tables
        length = torch.tensor([float(e)], device=dev)
        inv, ms = self.rope.freqs(length)
        qpos = torch.arange(s, e, device=dev)
        c, sn = self.rope.cos_sin(qpos, inv[0], ms[0])
        qr = rope_tail(q, c[:, None, :], sn[:, None, :], d.rd).to(BF16)
        kpos = torch.arange(w0, e, device=dev)
        c, sn = self.rope.cos_sin(kpos, inv[0], ms[0])
        kr = rope_tail(keys_ext, c, sn, d.rd).to(BF16)
        blen = torch.tensor([float(-(-e // ratio))], device=dev)
        binv, bms = self.rope.freqs(blen)
        select = kind == "csa" and e > d.base
        blocks_all = bblk[:nb, : d.Dh]
        if nb:
            c, sn = self.rope.cos_sin(torch.arange(nb, device=dev), binv[0], bms[0])
            br = rope_tail(blocks_all, c, sn, d.rd).to(BF16)
        else:
            br = kr.new_zeros((0, d.Dh))
        # selection groups of `stride` positions, aligned to absolute positions
        G0 = s // d.stride
        G1 = -(-e // d.stride)
        G = G1 - G0
        L = d.stride
        gpos = (torch.arange(G0, G1, device=dev)[:, None] * L + torch.arange(L, device=dev)[None, :])  # [G, L]
        qvalid = (gpos >= s) & (gpos < e)
        qidx = (gpos - s).clamp(0, T - 1)
        qg = qr[qidx.reshape(-1)].view(G, L, d.NH, d.Dh)
        # window part: positions g0 - (W - 1) .. g0 + L - 1 for each group
        wn = W - 1 + L
        wpos = gpos[:, :1] - (W - 1) + torch.arange(wn, device=dev)[None, :]  # [G, wn]
        wvalid = (wpos >= w0) & (wpos < e)
        wk = kr[(wpos - w0).clamp(0, kr.shape[0] - 1)]  # [G, wn, Dh]
        diff = gpos[:, :, None] - wpos[:, None, :]
        wmask = (diff >= 0) & (diff < W) & wvalid[:, None, :] & qvalid[:, :, None]
        # block part
        if select:
            entries = gpos[:, 0]
            n_avail = torch.clamp(entries // ratio, max=nb)
            if nb > d.top_k:
                di = d.idim
                ikeys = bblk[:nb, d.Dh :]
                # the indexer's own tables (its width can differ from the attention rope's)
                iinv, ims = self.irope.freqs(length)
                ibinv, ibms = self.irope.freqs(blen)
                ic, isn = self.irope.cos_sin(torch.arange(nb, device=dev), ibinv[0], ibms[0])
                ik = rope_full_bf16(ikeys, ic, isn)
                # entry queries: this chunk's rows, or the stored entry before the chunk
                iq_e, iw_e = [], []
                ent = bank.c_entry[slot, ci]
                for g in range(G):
                    ep = int(entries[g])
                    if ep >= s:
                        iq_e.append(iq[ep - s].float())
                        iw_e.append(iw[ep - s].float())
                    else:
                        iq_e.append(ent[: d.ih * di].view(d.ih, di))
                        iw_e.append(ent[d.ih * di :])
                iq_e = torch.stack(iq_e)
                iw_e = torch.stack(iw_e)
                ec, esn = self.irope.cos_sin(entries, iinv[0], ims[0])
                qe = rope_full_bf16(iq_e, ec[:, None, :], esn[:, None, :])  # [G, ih, di]
                sc = torch.einsum("ghd,bd->ghb", qe.float(), ik.float())
                sc = torch.relu(sc.to(BF16).float() * (iw_e[:, :, None] / math.sqrt(di))).sum(1)  # [G, nb]
                bidx = torch.arange(nb, device=dev)
                sc = torch.where(bidx[None, :] < n_avail[:, None], sc, torch.full_like(sc, -1.0))
                kk = min(d.top_k, nb)
                chosen = _top_blocks(sc.clamp_min(-1.0), kk)  # [G, kk]
                cvalid = chosen < n_avail[:, None]
                # groups with at most top_k blocks see all of them
                small = n_avail <= d.top_k
                allb = torch.arange(kk, device=dev)[None, :].expand(G, kk)
                chosen = torch.where(small[:, None], allb, chosen)
                cvalid = torch.where(small[:, None], allb < n_avail[:, None], cvalid)
            else:
                kk = max(nb, 1)
                chosen = torch.arange(kk, device=dev)[None, :].expand(G, kk)
                cvalid = chosen < n_avail[:, None]
            bk = br[chosen.clamp(0, max(nb - 1, 0))] if nb else wk.new_zeros((G, kk, d.Dh))
            bmask = cvalid[:, None, :].expand(G, L, kk) & qvalid[:, :, None]
        else:
            if kind == "csa":
                lo = torch.clamp((gpos[:, :1] // W + 1) * (W // ratio) - d.horizon, min=0)  # [G, 1]
                nk = d.horizon + L // ratio + 1
            else:
                lo = torch.zeros((G, 1), dtype=torch.long, device=dev)
                nk = max(nb, 1)
            bpos = lo + torch.arange(nk, device=dev)[None, :]  # [G, nk]
            bk = br[bpos.clamp(0, max(nb - 1, 0))] if nb else wk.new_zeros((G, nk, d.Dh))
            bmask = (bpos[:, None, :] < (gpos[:, :, None] // ratio)) & (bpos[:, None, :] < nb) & qvalid[:, :, None]
            if kind == "csa":
                # CSA's horizon starts at the window of each query
                qlo = torch.clamp((gpos // W + 1) * (W // ratio) - d.horizon, min=0)
                bmask = bmask & (bpos[:, None, :] >= qlo[:, :, None])
        keys = torch.cat((wk, bk), 1)
        mask = torch.cat((wmask, bmask), 2)
        att = _attend(qg, keys, mask, w["sink"], d.scale)  # [G, L, NH, Dh]
        flat = att.reshape(G * L, d.NH, d.Dh)
        keep_rows = qvalid.reshape(-1)
        res = flat[keep_rows]
        # write this chunk's window keys into the ring
        keepw = min(T, W)
        wposn = torch.arange(e - keepw, e, device=dev)
        win[wposn % W] = kv[T - keepw :]
        return res

    # -- decode tokens, one sequence each ---------------------------------------------------
    def _decode(self, kind, q, kv, comp, ix, iq, iw, w, ai, ci, meta: StepMeta, bank):
        d = self.d
        dev = q.device
        B = q.shape[0]
        pos = meta.positions[: B].long()
        slots = meta.decode_slots.long()
        W = d.W
        ratio = d.hca if kind == "hca" else d.csa
        live = slots >= 0
        sl = torch.where(live, slots, torch.zeros_like(slots))
        bank.a_win[sl, ai, torch.where(live, pos % W, W)] = kv
        if kind == "hca":
            braw, bblk = bank.h_raw[:, ci], bank.h_blk[:, ci]
            nblk = bblk.shape[1] - 1
            braw[sl, torch.where(live, pos % ratio, ratio)] = comp
            complete = live & ((pos % ratio) == ratio - 1)
            rows = braw[sl, :ratio]  # [B, ratio, 512]: ring index = offset in the block
            pooled = _pool(rows, w["compress_pos_bias"][:ratio], d.Dh)
            blk = rms(pooled, w["kv_norm.weight"], 1e-6).to(BF16)
            bblk[sl, torch.where(complete, (pos // ratio).clamp(max=nblk - 1), nblk)] = blk
        else:
            braw, bblk = bank.c_raw[:, ci], bank.c_blk[:, ci]
            ring = braw.shape[1] - 1
            nblk = bblk.shape[1] - 1
            raw_new = torch.cat((comp, ix), dim=-1)
            braw[sl, torch.where(live, pos % ring, ring)] = raw_new
            complete = live & ((pos % ratio) == ratio - 1)
            b = pos // ratio
            rel = b[:, None] * ratio - ratio // 2 + torch.arange(ratio + ratio // 2, device=dev)[None, :]  # [B, 6]
            rows = braw[sl[:, None], rel % ring]
            rows = torch.where((rel >= 0)[:, :, None], rows, torch.zeros_like(rows))
            half = ratio // 2
            pb, ib = w["compress_pos_bias"], w["indexer_pos_bias"]
            s0 = rows[:, half : half + ratio]
            s1 = rows[:, :ratio]
            key = 0.5 * (_pool(s0[..., : 2 * d.Dh], pb[0, :ratio], d.Dh) + _pool(s1[..., 2 * d.Dh : 4 * d.Dh], pb[1, :ratio], d.Dh))
            o = 4 * d.Dh
            idx = 0.5 * (_pool(s0[..., o : o + 2 * d.idim], ib[0, :ratio], d.idim)
                         + _pool(s1[..., o + 2 * d.idim : o + 4 * d.idim], ib[1, :ratio], d.idim))
            blk = torch.cat((rms(key, w["kv_norm.weight"], 1e-6).to(BF16), rms(idx, w["indexer_norm.weight"], 1e-6).to(BF16)), -1)
            bblk[sl, torch.where(complete, b.clamp(max=nblk - 1), nblk)] = blk
            is_entry = live & ((pos % d.stride) == 0)
            spare_ci = bank.c_entry.shape[1] - 1
            ent_new = torch.cat((iq.float().reshape(B, -1), iw.float()), -1)
            bank.c_entry[sl, torch.where(is_entry, torch.full_like(pos, ci), torch.full_like(pos, spare_ci))] = ent_new
        end = pos + 1
        inv, ms = self.rope.freqs(end.float())  # [B, half], [B]
        c, sn = self.rope.cos_sin(pos[:, None], inv, ms)  # [B, 1, half]
        qr = rope_tail(q[:, None], c[:, :, None, :], sn[:, :, None, :], d.rd).to(BF16)  # [B, 1, NH, Dh]
        # window: ring slot j holds position p - ((p - j) mod W)
        j = torch.arange(W, device=dev)[None, :]
        wpos = pos[:, None] - ((pos[:, None] - j) % W)
        wvalid = wpos >= 0
        c, sn = self.rope.cos_sin(wpos, inv, ms)
        wk = rope_tail(bank.a_win[sl, ai, :W], c, sn, d.rd).to(BF16)  # [B, W, Dh]
        blen = (-(-end // ratio)).float()
        binv, bms = self.rope.freqs(blen)
        nb_done = end // ratio
        if kind == "hca":
            nbmax = (bblk.shape[1] - 1) if meta.decode_max_pos is None else max(1, (meta.decode_max_pos + 1) // ratio)
            bpos = torch.arange(nbmax, device=dev)[None, :].expand(B, nbmax)
            bmask = bpos < (pos[:, None] // ratio)
        else:
            far = end > d.base
            lo = torch.clamp((pos // W + 1) * (W // ratio) - d.horizon, min=0)
            near_pos = lo[:, None] + torch.arange(d.horizon, device=dev)[None, :]
            near_mask = near_pos < (pos[:, None] // ratio)
            any_far = (meta.decode_max_pos is None and (bblk.shape[1] - 1) * ratio > d.base) or (
                meta.decode_max_pos is not None and meta.decode_max_pos + 1 > d.base)
            if any_far:
                entry = (pos // d.stride) * d.stride
                n_avail = torch.minimum(entry // ratio, nb_done)
                nbmax = (bblk.shape[1] - 1) if meta.decode_max_pos is None else max(1, (meta.decode_max_pos + 1) // ratio)
                ikeys = bblk[sl, :nbmax, d.Dh :]  # [B, nbmax, di]
                bidx = torch.arange(nbmax, device=dev)
                iinv, ims = self.irope.freqs(end.float())
                ibinv, ibms = self.irope.freqs(blen)
                ic, isn = self.irope.cos_sin(bidx[None, :].expand(B, nbmax), ibinv, ibms)
                ik = rope_full_bf16(ikeys, ic, isn)
                ent = bank.c_entry[sl, ci]
                iqe = ent[:, : d.ih * d.idim].view(B, d.ih, d.idim)
                iwe = ent[:, d.ih * d.idim :]
                ec, esn = self.irope.cos_sin(entry[:, None], iinv, ims)
                qe = rope_full_bf16(iqe, ec, esn)  # [B, ih, di]
                sc = torch.einsum("bhd,bnd->bhn", qe.float(), ik.float())
                sc = torch.relu(sc.to(BF16).float() * (iwe[:, :, None] / math.sqrt(d.idim))).sum(1)
                sc = torch.where(bidx[None, :] < n_avail[:, None], sc, torch.full_like(sc, -1.0))
                kk = min(d.top_k, nbmax)
                chosen = _top_blocks(sc, kk)
                small = n_avail <= d.top_k
                allb = torch.arange(kk, device=dev)[None, :].expand(B, kk)
                chosen = torch.where(small[:, None], allb, chosen)
                far_mask = chosen < n_avail[:, None]
                # pad the near horizon to the selection width
                pad = kk - d.horizon
                if pad > 0:
                    near_pos = torch.cat((near_pos, near_pos.new_zeros((B, pad))), 1)
                    near_mask = torch.cat((near_mask, near_mask.new_zeros((B, pad))), 1)
                elif pad < 0:
                    chosen = torch.cat((chosen, chosen.new_zeros((B, -pad))), 1)
                    far_mask = torch.cat((far_mask, far_mask.new_zeros((B, -pad))), 1)
                bpos = torch.where(far[:, None], chosen, near_pos)
                bmask = torch.where(far[:, None], far_mask, near_mask)
            else:
                bpos, bmask = near_pos, near_mask
        bpos_c = bpos.clamp(0, bblk.shape[1] - 2)
        braw_keys = bblk[sl[:, None], bpos_c][..., : d.Dh]
        c, sn = self.rope.cos_sin(bpos_c, binv, bms)
        bk = rope_tail(braw_keys, c, sn, d.rd).to(BF16)
        keys = torch.cat((wk, bk), 1)
        mask = torch.cat((wvalid, bmask), 1)[:, None, :]
        att = _attend(qr, keys, mask, w["sink"], d.scale)
        return att[:, 0]
