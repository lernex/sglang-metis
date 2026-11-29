# SPDX-License-Identifier: Apache-2.0
# Adapted from mamba_ssm/ops/triton/mamba3/mamba3_siso_step.py
# (Copyright (c) 2025, Dao AI Lab, Goombalab; Apache-2.0).
"""One Mamba-3 SISO decode step that reads and writes each sequence's state in place.

The upstream step kernel takes contiguous per-batch states and returns new ones. A serving engine
keeps the states in a slot pool, so this version addresses them through a slot index per
sequence and updates them where they live. A token at position 0 starts from a zero state, so a
fresh request never reads a slot's previous owner. A negative slot (a padded CUDA-graph row) is
skipped and gets a zero output. The arithmetic is the upstream kernel's, line for line.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from .mamba3_utils import cos_approx, sigmoid_approx, sin_approx, tanh_approx


@triton.jit
def _mamba3_step_slots_kernel(
    Q, K, V, ADT, DT, Trap, Q_bias, K_bias, Angles, D, Slots, Pos,
    Angle_State, SSM_State, K_State, V_State,
    Out,
    stride_q_b, stride_k_b, stride_v_b, stride_v_h,
    stride_adt_b, stride_adt_h, stride_dt_b, stride_dt_h, stride_trap_b, stride_trap_h,
    stride_qb_h, stride_kb_h, stride_ang_b, stride_ang_h,
    stride_as_s, stride_as_h,
    stride_ss_s, stride_ss_h, stride_ss_v,
    stride_ks_s, stride_ks_h,
    stride_vs_s, stride_vs_h,
    stride_o_b, stride_o_h,
    HEADDIM_QK: tl.constexpr,
    HEADDIM_V: tl.constexpr,
    HEADDIM_ANGLES: tl.constexpr,
):
    pid_head = tl.program_id(0)
    pid_b = tl.program_id(1)
    offs_qk = tl.arange(0, HEADDIM_QK)
    offs_v = tl.arange(0, HEADDIM_V)
    offs_r = tl.arange(0, HEADDIM_QK // 2)
    slot = tl.load(Slots + pid_b).to(tl.int64)
    if slot < 0:
        # a padded row: no state to touch, and a defined (zero) output
        tl.store(Out + pid_b * stride_o_b + pid_head * stride_o_h + offs_v, tl.zeros([HEADDIM_V], tl.float32))
        return
    fresh = tl.load(Pos + pid_b) == 0

    PI = 3.141592653589793
    TWO_PI = 2 * PI

    q = tl.load(Q + pid_b * stride_q_b + offs_qk).to(tl.float32)
    k = tl.load(K + pid_b * stride_k_b + offs_qk).to(tl.float32)
    q += tl.load(Q_bias + pid_head * stride_qb_h + offs_qk)
    k += tl.load(K_bias + pid_head * stride_kb_h + offs_qk)

    dt = tl.load(DT + pid_b * stride_dt_b + pid_head * stride_dt_h)
    ang = tl.load(
        Angles + pid_b * stride_ang_b + pid_head * stride_ang_h + offs_r,
        mask=offs_r < HEADDIM_ANGLES, other=0.0,
    ).to(tl.float32)
    ang = tanh_approx(ang) * PI * dt
    as_ptr = Angle_State + slot * stride_as_s + pid_head * stride_as_h + offs_r
    ang_state = tl.load(as_ptr, mask=offs_r < HEADDIM_ANGLES, other=0.0)
    ang_state = tl.where(fresh, 0.0, ang_state)
    ang += ang_state
    ang -= TWO_PI * tl.floor(ang / TWO_PI)
    tl.store(as_ptr, ang, mask=offs_r < HEADDIM_ANGLES)

    cos_b = cos_approx(ang)
    sin_b = sin_approx(ang)
    q0, q1 = tl.split(tl.reshape(q, [HEADDIM_QK // 2, 2]))
    q = tl.reshape(tl.join(q0 * cos_b - q1 * sin_b, q0 * sin_b + q1 * cos_b), [HEADDIM_QK])
    k0, k1 = tl.split(tl.reshape(k, [HEADDIM_QK // 2, 2]))
    k = tl.reshape(tl.join(k0 * cos_b - k1 * sin_b, k0 * sin_b + k1 * cos_b), [HEADDIM_QK])

    ks_ptr = K_State + slot * stride_ks_s + pid_head * stride_ks_h + offs_qk
    vs_ptr = V_State + slot * stride_vs_s + pid_head * stride_vs_h + offs_v
    k_prev = tl.load(ks_ptr)
    v_prev = tl.load(vs_ptr).to(tl.float32)
    k_prev = tl.where(fresh, 0.0, k_prev)
    v_prev = tl.where(fresh, 0.0, v_prev)
    v_raw = tl.load(V + pid_b * stride_v_b + pid_head * stride_v_h + offs_v)
    v = v_raw.to(tl.float32)
    tl.store(ks_ptr, k)
    tl.store(vs_ptr, v_raw)

    adt = tl.load(ADT + pid_b * stride_adt_b + pid_head * stride_adt_h) * 1.44269504089
    trap = sigmoid_approx(tl.load(Trap + pid_b * stride_trap_b + pid_head * stride_trap_h).to(tl.float32))
    alpha = tl.math.exp2(adt)
    beta = alpha * dt * (1 - trap)
    gamma = trap * dt

    ss_ptr = SSM_State + slot * stride_ss_s + pid_head * stride_ss_h + offs_v[:, None] * stride_ss_v + offs_qk[None, :]
    state = tl.load(ss_ptr)
    state = tl.where(fresh, 0.0, state)
    state = state * alpha + (beta * v_prev)[:, None] * k_prev[None, :] + (gamma * v)[:, None] * k[None, :]
    tl.store(ss_ptr, state)

    out = tl.dot(state.to(tl.bfloat16), q.reshape([HEADDIM_QK, 1]).to(tl.bfloat16))
    out = out.reshape([HEADDIM_V]).to(tl.float32)
    out += tl.load(D + pid_head).to(tl.float32) * v
    tl.store(Out + pid_b * stride_o_b + pid_head * stride_o_h + offs_v, out)


def mamba3_step_slots(
    q: torch.Tensor,  # [B, N] normalized C (bf16)
    k: torch.Tensor,  # [B, N] normalized B (bf16)
    v: torch.Tensor,  # [B, H, P]
    adt: torch.Tensor,  # [B, H] fp32
    dt: torch.Tensor,  # [B, H] fp32
    trap: torch.Tensor,  # [B, H] raw (pre-sigmoid)
    q_bias: torch.Tensor,  # [H, N] fp32
    k_bias: torch.Tensor,  # [H, N] fp32
    angles: torch.Tensor,  # [B, H, R] raw (stride 0 over H is fine)
    d: torch.Tensor,  # [H] fp32
    slots: torch.Tensor,  # [B] int
    pos: torch.Tensor,  # [B] int, the token's position
    angle_state: torch.Tensor,  # [S, H, R] fp32 (slot-major view)
    ssm_state: torch.Tensor,  # [S, H, P, N] fp32
    k_state: torch.Tensor,  # [S, H, N] fp32
    v_state: torch.Tensor,  # [S, H, P] bf16
) -> torch.Tensor:
    B, N = q.shape
    _, H, P = v.shape
    R = angles.shape[-1]
    out = torch.empty((B, H, P), device=v.device, dtype=torch.float32)
    if B == 0:
        return out
    assert q.stride(-1) == 1 and k.stride(-1) == 1 and v.stride(-1) == 1 and angles.stride(-1) == 1
    assert ssm_state.stride(-1) == 1 and k_state.stride(-1) == 1 and v_state.stride(-1) == 1
    assert angle_state.stride(-1) == 1
    grid = (H, B)
    _mamba3_step_slots_kernel[grid](
        q, k, v, adt, dt, trap, q_bias, k_bias, angles, d, slots, pos,
        angle_state, ssm_state, k_state, v_state,
        out,
        q.stride(0), k.stride(0), v.stride(0), v.stride(1),
        adt.stride(0), adt.stride(1), dt.stride(0), dt.stride(1), trap.stride(0), trap.stride(1),
        q_bias.stride(0), k_bias.stride(0), angles.stride(0), angles.stride(1),
        angle_state.stride(0), angle_state.stride(1),
        ssm_state.stride(0), ssm_state.stride(1), ssm_state.stride(2),
        k_state.stride(0), k_state.stride(1),
        v_state.stride(0), v_state.stride(1),
        out.stride(0), out.stride(1),
        HEADDIM_QK=N, HEADDIM_V=P, HEADDIM_ANGLES=R,
        num_warps=4, num_stages=1,
    )
    return out
