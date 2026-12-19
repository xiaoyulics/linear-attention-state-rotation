#!/usr/bin/env python3
"""End-to-End 7B/8B & 30B/32B Foundation-Model Linearization, Real-Key Collinearity Audit,
and NVIDIA CUDA Triton Production Benchmark Suite for Fitting-Cayley Monodromy (FCM).

Designed to run standalone on a single Google Colab GPU (A100 40GB/80GB, H100, or L4 22.0GB + 53GB RAM),
with an offline `--smoke-test` mode for local verification before launching on Colab.

Three Experiments Executed:
  - Exp-C1 (NVIDIA CUDA Triton Production Kernel Roofline at 8B & 32B Geometries):
      Benchmarks single-launch CUDA Triton `fcm_fused_recurrent_decode_kernel` vs.
      matched CUDA Triton `gdn_fused_recurrent_decode_kernel` vs. FlashAttention/SDPA
      at exact 8B (H=32, d_h=128) and 32B (H=40, d_h=128) dimensions across 2K-16K prefill
      and fused single-step recurrent decode.
  - Exp-C2 (Pretrained 7B/8B & 30B/32B Real-LLM Consecutive-Key Collinearity & BF16 Pole Audit):
      Extracts real pre-RoPE content keys and post-RoPE keys across layers/heads of pretrained
      8B (Qwen/Qwen3-8B-Base, with QK-RMSNorm) and 32B (Qwen/Qwen2.5-32B, un-normed QK) on
      WikiText-2 + code indentation bursts, quantifying P(sin(theta_t) < tau = 2^{-3.5}) and
      BF16 unsplit Gram-Schmidt Jacobian spikes vs. Fitting-split FCM stability (cap <= 11.3137).
  - Exp-C3 (LoLCATs-Style Attention-to-Linear Hybrid Conversion at 8B & 32B — 3:1 vs. 15:1):
      Converts 75% (3:1) and 93.75% (15:1) of softmax attention layers (preserving positional RoPE!)
      in pretrained 8B and 32B LLMs into Normalized GLA vs. Gated DeltaNet (GDN) vs. FCM
      (Dynamic State Rotation) via per-head layerwise attention-transfer distillation + closed-form
      orthogonal ridge calibration, then evaluates end-to-end 8B and 32B hybrid models on held-out
      WikiText-2 Perplexity, Multi-Hop RULER Variable Tracking (1/2/4-hop), and 64K KV-cache memory.
"""
from __future__ import annotations

import argparse
import gc
import glob
import json
import math
import os
import shutil
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

DEFAULT_TAU = 2.0 ** (-3.5)  # 0.0883883476 (BF16 b=7 Fitting hardware threshold)

try:
    import triton
    import triton.language as tl
    HAS_TRITON = True
except ImportError:
    HAS_TRITON = False


def atomic_save_json(path_str: str, payload: Dict[str, Any]) -> None:
    p = Path(path_str)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp.replace(p)


# ==============================================================================
# 1. Self-Contained CUDA Triton Fused Decode Kernels (GDN & FCM) + 3-Pass Solvers
# ==============================================================================

if HAS_TRITON:
    @triton.jit
    def gdn_fused_recurrent_decode_kernel(
        Q_ptr, K_ptr, V_ptr, LogGamma_ptr, Beta_ptr,
        S_in_ptr, S_out_ptr, Out_ptr,
        DK: tl.constexpr, DV: tl.constexpr, BV: tl.constexpr,
    ):
        pid_v = tl.program_id(0)
        pid_bh = tl.program_id(1)
        offs_k = tl.arange(0, DK)
        offs_v = pid_v * BV + tl.arange(0, BV)
        mask_v = offs_v < DV

        q = tl.load(Q_ptr + pid_bh * DK + offs_k).to(tl.float32)
        k_raw = tl.load(K_ptr + pid_bh * DK + offs_k).to(tl.float32)
        k_norm_sq = tl.sum(k_raw * k_raw, axis=0)
        valid = k_norm_sq >= 1e-24
        k_hat = tl.where(valid, k_raw * tl.rsqrt(tl.maximum(k_norm_sq, 1e-24)), 0.0)

        gamma = tl.exp(tl.load(LogGamma_ptr + pid_bh).to(tl.float32))
        beta = tl.where(valid, tl.minimum(tl.maximum(tl.load(Beta_ptr + pid_bh).to(tl.float32), 0.0), 1.999), 0.0)

        s_ptrs = S_in_ptr + pid_bh * (DK * DV) + offs_k[:, None] * DV + offs_v[None, :]
        s_tile = gamma * tl.load(s_ptrs, mask=mask_v[None, :], other=0.0).to(tl.float32)
        proj_k = tl.sum(k_hat[:, None] * s_tile, axis=0)
        v = tl.load(V_ptr + pid_bh * DV + offs_v, mask=mask_v, other=0.0).to(tl.float32)

        y = beta * (v - proj_k)
        s_new = s_tile + k_hat[:, None] * y[None, :]
        sout_ptrs = S_out_ptr + pid_bh * (DK * DV) + offs_k[:, None] * DV + offs_v[None, :]
        tl.store(sout_ptrs, s_new.to(S_out_ptr.dtype.element_ty), mask=mask_v[None, :])

        out_v = tl.sum(q[:, None] * s_new, axis=0)
        tl.store(Out_ptr + pid_bh * DV + offs_v, out_v.to(Out_ptr.dtype.element_ty), mask=mask_v)

    @triton.jit
    def fcm_fused_recurrent_decode_kernel(
        Q_ptr, K_ptr, V_ptr, LogGamma_ptr, Beta_ptr, Mu_ptr,
        PrevK_ptr, S_in_ptr, S_out_ptr, NewPrevK_ptr, Out_ptr,
        TAU_SQ: tl.constexpr, DK: tl.constexpr, DV: tl.constexpr, BV: tl.constexpr,
    ):
        pid_v = tl.program_id(0)
        pid_bh = tl.program_id(1)
        offs_k = tl.arange(0, DK)
        offs_v = pid_v * BV + tl.arange(0, BV)
        mask_v = offs_v < DV

        q = tl.load(Q_ptr + pid_bh * DK + offs_k).to(tl.float32)
        k_raw = tl.load(K_ptr + pid_bh * DK + offs_k).to(tl.float32)
        pk = tl.load(PrevK_ptr + pid_bh * DK + offs_k).to(tl.float32)

        k_norm_sq = tl.sum(k_raw * k_raw, axis=0)
        valid = k_norm_sq >= 1e-24
        k_hat = tl.where(valid, k_raw * tl.rsqrt(tl.maximum(k_norm_sq, 1e-24)), 0.0)
        if pid_v == 0:
            tl.store(NewPrevK_ptr + pid_bh * DK + offs_k, k_hat.to(NewPrevK_ptr.dtype.element_ty))

        rho = tl.sum(k_hat * pk, axis=0)
        p_perp = pk - rho * k_hat
        p_norm_sq = tl.sum(p_perp * p_perp, axis=0)
        inv_d = tl.rsqrt(TAU_SQ + p_norm_sq)
        u_t = p_perp * inv_d
        st_sq = p_norm_sq * inv_d * inv_d

        gamma = tl.exp(tl.load(LogGamma_ptr + pid_bh).to(tl.float32))
        beta_s = tl.minimum(tl.maximum(tl.load(Beta_ptr + pid_bh).to(tl.float32), 0.0), 1.999)
        rt = tl.where(valid, beta_s / (2.0 - beta_s), 0.0)
        mt = tl.where(valid, tl.load(Mu_ptr + pid_bh).to(tl.float32), 0.0)
        inv_delta = 1.0 / (1.0 + rt + mt * mt * st_sq)

        a11 = 2.0 * inv_delta * (rt + mt * mt * st_sq)
        a12 = 2.0 * inv_delta * mt
        a21 = -2.0 * inv_delta * mt
        a22 = 2.0 * inv_delta * mt * mt
        b1 = 2.0 * rt * inv_delta
        b2 = b1 * mt

        s_ptrs = S_in_ptr + pid_bh * (DK * DV) + offs_k[:, None] * DV + offs_v[None, :]
        s_tile = gamma * tl.load(s_ptrs, mask=mask_v[None, :], other=0.0).to(tl.float32)

        proj_k = tl.sum(k_hat[:, None] * s_tile, axis=0)
        proj_u = tl.sum(u_t[:, None] * s_tile, axis=0)
        v = tl.load(V_ptr + pid_bh * DV + offs_v, mask=mask_v, other=0.0).to(tl.float32)

        y1 = b1 * v - (a11 * proj_k + a12 * proj_u)
        y2 = b2 * v - (a21 * proj_k + a22 * proj_u)

        s_new = s_tile + k_hat[:, None] * y1[None, :] + u_t[:, None] * y2[None, :]
        sout_ptrs = S_out_ptr + pid_bh * (DK * DV) + offs_k[:, None] * DV + offs_v[None, :]
        tl.store(sout_ptrs, s_new.to(S_out_ptr.dtype.element_ty), mask=mask_v[None, :])

        out_v = tl.sum(q[:, None] * s_new, axis=0)
        tl.store(Out_ptr + pid_bh * DV + offs_v, out_v.to(Out_ptr.dtype.element_ty), mask=mask_v)


@torch.amp.autocast("cuda", enabled=False)
def _invert_unit_lower_triangular_power2(l_strict: torch.Tensor, base_block: int = 2) -> torch.Tensor:
    l_strict = l_strict.float()
    n = l_strict.shape[-1]
    eye = torch.eye(n, dtype=l_strict.dtype, device=l_strict.device)
    inv_diag = eye - l_strict * (
        (torch.arange(n, device=l_strict.device)[:, None] // (2 * base_block))
        == (torch.arange(n, device=l_strict.device)[None, :] // (2 * base_block))
    ).to(l_strict.dtype)
    b = 2 * base_block
    while b < n:
        num_pairs = n // (2 * b)
        mat_i = (eye + l_strict).view(*l_strict.shape[:-2], num_pairs, 2 * b, num_pairs, 2 * b)
        inv_v = inv_diag.view(*l_strict.shape[:-2], num_pairs, 2 * b, num_pairs, 2 * b)
        idx = torch.arange(num_pairs, device=l_strict.device)
        c_blk = mat_i[..., idx, b:, idx, :b]
        t1 = inv_v[..., idx, :b, idx, :b]
        t2 = inv_v[..., idx, b:, idx, b:]
        bl = (-torch.matmul(t2, torch.matmul(c_blk, t1))).to(inv_diag.dtype)
        new_inv = inv_diag.clone().view(*l_strict.shape[:-2], num_pairs, 2 * b, num_pairs, 2 * b)
        new_inv[..., idx, b:, idx, :b] = bl
        inv_diag = new_inv.reshape_as(l_strict)
        b *= 2
    return inv_diag


@torch.amp.autocast("cuda", enabled=False)
def three_pass_gla(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    gamma: torch.Tensor,
    chunk_size: int = 64,
    causal_denom_norm: bool = True,
) -> torch.Tensor:
    bh, seq_len, d = q.shape
    orig_dtype = q.dtype
    if causal_denom_norm:
        ones_col = torch.ones((bh, seq_len, 1), dtype=v.dtype, device=v.device)
        v_work = torch.cat([v, ones_col], dim=-1)
    else:
        v_work = v
    dv = v_work.shape[-1]

    c = min(chunk_size, seq_len)
    pad = (c - (seq_len % c)) % c
    if pad > 0:
        q = F.pad(q, (0, 0, 0, pad))
        k = F.pad(k, (0, 0, 0, pad))
        v_work = F.pad(v_work, (0, 0, 0, pad))
        gamma = F.pad(gamma, (0, pad), value=1.0)
    n_pad = q.shape[1]
    m = n_pad // c
    wd = torch.float32
    # Clamp pre-ELU slightly to keep exp stable while strictly positive (ELU(x)+1 > 0)
    qc = (F.elu(torch.clamp(q.to(wd), min=-10.0, max=10.0)) + 1.0).view(bh, m, c, d) / math.sqrt(d)
    kc = (F.elu(torch.clamp(k.to(wd), min=-10.0, max=10.0)) + 1.0).view(bh, m, c, d) / math.sqrt(d)
    vc = v_work.to(wd).view(bh, m, c, dv)
    gc = gamma.to(wd).view(bh, m, c)

    cum_log_g = torch.cumsum(torch.log(torch.clamp(gc, min=1e-12)), dim=-1)
    g_to_0 = torch.exp(cum_log_g)
    tril = torch.tril(torch.ones(c, c, dtype=torch.bool, device=q.device), diagonal=0)
    diff = (cum_log_g.unsqueeze(-1) - cum_log_g.unsqueeze(-2)).masked_fill(~tril, -1e9)
    g_pair = torch.exp(diff) * tril.to(wd)
    g_end = torch.exp(cum_log_g[:, :, -1:] - cum_log_g).unsqueeze(-1)

    state = torch.zeros(bh, d, dv, dtype=wd, device=q.device)
    states = []
    ckv = torch.matmul(kc.transpose(-1, -2), g_end * vc)
    for idx in range(m):
        states.append(state)
        state = g_to_0[:, idx, -1:].unsqueeze(-1) * state + ckv[:, idx]
    all_s = torch.stack(states, dim=1)
    out = g_to_0.unsqueeze(-1) * torch.matmul(qc, all_s) + torch.matmul(g_pair * torch.matmul(qc, kc.transpose(-1, -2)), vc)
    out_trim = out.reshape(bh, n_pad, dv)[:, :seq_len, :]
    if causal_denom_norm:
        num = out_trim[..., :-1]
        den = torch.clamp(out_trim[..., -1:], min=1e-3)
        return (num / den).to(orig_dtype)
    return out_trim.to(orig_dtype)


@torch.amp.autocast("cuda", enabled=False)
def three_pass_gdn(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, gamma: torch.Tensor, beta: torch.Tensor, chunk_size: int = 64) -> torch.Tensor:
    bh, seq_len, d = q.shape
    dv = v.shape[-1]
    orig_dtype = q.dtype
    c = 1
    while c * 2 <= min(chunk_size, seq_len):
        c *= 2
    if c < 4:
        c = 4
    pad = (c - (seq_len % c)) % c
    if pad > 0:
        q = F.pad(q, (0, 0, 0, pad))
        k = F.pad(k, (0, 0, 0, pad))
        v = F.pad(v, (0, 0, 0, pad))
        gamma = F.pad(gamma, (0, pad), value=1.0)
        beta = F.pad(beta, (0, pad), value=0.0)
    n_pad = q.shape[1]
    m = n_pad // c
    wd = torch.float32

    k_f = k.to(wd)
    kn = torch.linalg.vector_norm(k_f, ord=2, dim=-1, keepdim=True)
    valid = kn >= 1e-12
    k_hat = torch.where(valid, k_f / torch.clamp(kn, min=1e-12), torch.zeros_like(k_f))
    beta_c = torch.where(valid.squeeze(-1), torch.clamp(beta.to(wd), 0.0, 1.999), torch.zeros_like(beta, dtype=wd)).view(bh, m, c)

    qc = q.to(wd).view(bh, m, c, d)
    kc = k_hat.view(bh, m, c, d)
    vc = v.to(wd).view(bh, m, c, dv)
    gc = gamma.to(wd).view(bh, m, c)

    cum_log_g = torch.cumsum(torch.log(torch.clamp(gc, min=1e-12)), dim=-1)
    g_to_0 = torch.exp(cum_log_g)
    tril_strict = torch.tril(torch.ones(c, c, dtype=torch.bool, device=q.device), diagonal=-1)
    tril_causal = torch.tril(torch.ones(c, c, dtype=torch.bool, device=q.device), diagonal=0)
    diff_s = (cum_log_g.unsqueeze(-1) - cum_log_g.unsqueeze(-2)).masked_fill(~tril_strict, -1e9)
    diff_c = (cum_log_g.unsqueeze(-1) - cum_log_g.unsqueeze(-2)).masked_fill(~tril_causal, -1e9)
    g_strict = torch.exp(diff_s) * tril_strict.to(wd)
    g_pair = torch.exp(diff_c) * tril_causal.to(wd)
    g_end = torch.exp(cum_log_g[:, :, -1:] - cum_log_g).unsqueeze(-1)

    gram_kk = torch.matmul(kc, kc.transpose(-1, -2))
    l_strict = beta_c.unsqueeze(-1) * g_strict * gram_kk
    t_inv = _invert_unit_lower_triangular_power2(l_strict, base_block=1)

    u_val = torch.matmul(t_inv, beta_c.unsqueeze(-1) * vc)
    w_key = torch.matmul(t_inv, (beta_c * g_to_0).unsqueeze(-1) * kc)

    state = torch.zeros(bh, d, dv, dtype=wd, device=q.device)
    states, ws_list = [], []
    for idx in range(m):
        states.append(state)
        ws = torch.matmul(w_key[:, idx], state)
        ws_list.append(ws)
        state = g_to_0[:, idx, -1:].unsqueeze(-1) * state + torch.matmul(
            kc[:, idx].transpose(-1, -2), g_end[:, idx] * (u_val[:, idx] - ws)
        )
    all_s = torch.stack(states, dim=1)
    all_y = u_val - torch.stack(ws_list, dim=1)
    gram_qk = torch.matmul(qc, kc.transpose(-1, -2))
    out = g_to_0.unsqueeze(-1) * torch.matmul(qc, all_s) + torch.matmul(g_pair * gram_qk, all_y)
    return out.reshape(bh, n_pad, dv)[:, :seq_len, :].to(orig_dtype)


@torch.amp.autocast("cuda", enabled=False)
def three_pass_fcm(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    gamma: torch.Tensor,
    beta: torch.Tensor,
    mu: torch.Tensor,
    chunk_size: int = 32,
    tau: float = DEFAULT_TAU,
) -> torch.Tensor:
    bh, seq_len, d = q.shape
    dv = v.shape[-1]
    orig_dtype = q.dtype
    c = 1
    while c * 2 <= min(chunk_size, seq_len):
        c *= 2
    if c < 4:
        c = 4
    pad = (c - (seq_len % c)) % c
    if pad > 0:
        q = F.pad(q, (0, 0, 0, pad))
        k = F.pad(k, (0, 0, 0, pad))
        v = F.pad(v, (0, 0, 0, pad))
        gamma = F.pad(gamma, (0, pad), value=1.0)
        beta = F.pad(beta, (0, pad), value=0.0)
        mu = F.pad(mu, (0, pad), value=0.0)
    n_pad = q.shape[1]
    m = n_pad // c
    wd = torch.float32

    k_f = k.to(wd)
    kn = torch.linalg.vector_norm(k_f, ord=2, dim=-1, keepdim=True)
    valid = kn >= 1e-12
    k_hat = torch.where(valid, k_f / torch.clamp(kn, min=1e-12), torch.zeros_like(k_f))

    beta_s = torch.clamp(beta.to(wd), 0.0, 1.999)
    r_all = torch.where(valid.squeeze(-1), beta_s / (2.0 - beta_s), torch.zeros_like(beta_s))
    m_all = torch.where(valid.squeeze(-1), mu.to(wd), torch.zeros_like(beta_s))

    k_prev_first = torch.cat(
        [torch.zeros(bh, 1, d, dtype=wd, device=q.device), k_hat[:, :-1, :]], dim=1
    ).view(bh, m, c, d)[:, :, 0:1, :]
    kc = k_hat.view(bh, m, c, d)
    k_tilde = torch.cat([k_prev_first, kc], dim=2)  # [BH, M, C+1, D]

    qc = q.to(wd).view(bh, m, c, d)
    vc = v.to(wd).view(bh, m, c, dv)
    gc = gamma.to(wd).view(bh, m, c)
    rc = r_all.view(bh, m, c)
    mc = m_all.view(bh, m, c)

    gram_kk = torch.matmul(k_tilde, k_tilde.transpose(-1, -2))
    gram_qk = torch.matmul(qc, k_tilde.transpose(-1, -2))

    idx_c = torch.arange(c, device=q.device)
    rho = gram_kk[:, :, idx_c + 1, idx_c]
    prev_sq = gram_kk[:, :, idx_c, idx_c]
    curr_sq = gram_kk[:, :, idx_c + 1, idx_c + 1]
    p_norm_sq = torch.clamp((prev_sq - rho * rho) * curr_sq, min=0.0)
    xi = torch.where(curr_sq > 0.5, torch.rsqrt(tau * tau + p_norm_sq), torch.zeros_like(p_norm_sq))
    st_sq = p_norm_sq * (xi * xi)
    xi_rho = xi * rho

    delta = 1.0 + rc + (mc * mc) * st_sq
    inv_delta = 1.0 / delta
    a00 = 2.0 * inv_delta * (rc + (mc * mc) * st_sq)
    a01 = 2.0 * inv_delta * mc
    a10 = -2.0 * inv_delta * mc
    a11 = 2.0 * inv_delta * (mc * mc)
    b0 = (2.0 * rc * inv_delta).unsqueeze(-1)
    b1 = (2.0 * rc * mc * inv_delta).unsqueeze(-1)

    cum_log_g = torch.cumsum(torch.log(torch.clamp(gc, min=1e-12)), dim=-1)
    g_to_0 = torch.exp(cum_log_g)
    tril_strict = torch.tril(torch.ones(c, c, dtype=torch.bool, device=q.device), diagonal=-1)
    tril_causal = torch.tril(torch.ones(c, c, dtype=torch.bool, device=q.device), diagonal=0)
    diff_s = (cum_log_g.unsqueeze(-1) - cum_log_g.unsqueeze(-2)).masked_fill(~tril_strict, -1e9)
    diff_c = (cum_log_g.unsqueeze(-1) - cum_log_g.unsqueeze(-2)).masked_fill(~tril_causal, -1e9)
    g_strict = torch.exp(diff_s) * tril_strict.to(wd)
    g_pair = torch.exp(diff_c) * tril_causal.to(wd)
    g_end = torch.exp(cum_log_g[:, :, -1:] - cum_log_g).unsqueeze(-1)

    g_kt_kj = gram_kk[:, :, 1:, 1:]
    g_kt_kjm1 = gram_kk[:, :, 1:, :-1]
    g_ktm1_kj = gram_kk[:, :, :-1, 1:]
    g_ktm1_kjm1 = gram_kk[:, :, :-1, :-1]

    xi_t, xi_rho_t = xi.unsqueeze(-1), xi_rho.unsqueeze(-1)
    xi_j, xi_rho_j = xi.unsqueeze(-2), xi_rho.unsqueeze(-2)

    ip_kk = g_kt_kj
    ip_ku = g_kt_kjm1 * xi_j - g_kt_kj * xi_rho_j
    ip_uk = xi_t * g_ktm1_kj - xi_rho_t * g_kt_kj
    ip_uu = (
        xi_t * g_ktm1_kjm1 * xi_j
        - xi_t * g_ktm1_kj * xi_rho_j
        - xi_rho_t * g_kt_kjm1 * xi_j
        + xi_rho_t * g_kt_kj * xi_rho_j
    )

    m00 = g_strict * (a00.unsqueeze(-1) * ip_kk + a01.unsqueeze(-1) * ip_uk)
    m01 = g_strict * (a00.unsqueeze(-1) * ip_ku + a01.unsqueeze(-1) * ip_uu)
    m10 = g_strict * (a10.unsqueeze(-1) * ip_kk + a11.unsqueeze(-1) * ip_uk)
    m11 = g_strict * (a10.unsqueeze(-1) * ip_ku + a11.unsqueeze(-1) * ip_uu)

    l_2c = torch.stack([torch.stack([m00, m01], dim=-1), torch.stack([m10, m11], dim=-1)], dim=-2)
    l_2c = l_2c.permute(0, 1, 2, 4, 3, 5).reshape(bh, m, 2 * c, 2 * c)
    t_inv = _invert_unit_lower_triangular_power2(l_2c, base_block=2)

    rhs_v = torch.stack([b0 * vc, b1 * vc], dim=3).reshape(bh, m, 2 * c, dv)
    c_coeff = torch.zeros(bh, m, c, 2, c + 1, dtype=wd, device=q.device)
    ar_c = torch.arange(c, device=q.device)
    c_coeff[:, :, ar_c, 0, ar_c] = a01 * xi
    c_coeff[:, :, ar_c, 0, ar_c + 1] = a00 - a01 * xi_rho
    c_coeff[:, :, ar_c, 1, ar_c] = a11 * xi
    c_coeff[:, :, ar_c, 1, ar_c + 1] = a10 - a11 * xi_rho
    c_coeff = (g_to_0.view(bh, m, c, 1, 1) * c_coeff).reshape(bh, m, 2 * c, c + 1)

    uw_all = torch.matmul(t_inv, torch.cat([rhs_v, c_coeff], dim=-1))
    y0_v = uw_all[..., :dv]
    w_coeff = uw_all[..., dv:]

    xi_u, xi_rho_u = xi.unsqueeze(-1), xi_rho.unsqueeze(-1)
    y0_even, y0_odd = y0_v[:, :, 0::2, :], y0_v[:, :, 1::2, :]
    z0_fcm = torch.zeros(bh, m, c + 1, dv, dtype=wd, device=q.device)
    z0_fcm[:, :, 1:, :] = g_end * (y0_even - xi_rho_u * y0_odd)
    z0_fcm[:, :, :-1, :] += g_end * (xi_u * y0_odd)

    wc_even, wc_odd = w_coeff[:, :, 0::2, :], w_coeff[:, :, 1::2, :]
    h_fcm = torch.zeros(bh, m, c + 1, c + 1, dtype=wd, device=q.device)
    h_fcm[:, :, 1:, :] = g_end * (wc_even - xi_rho_u * wc_odd)
    h_fcm[:, :, :-1, :] += g_end * (xi_u * wc_odd)

    state = torch.zeros(bh, d, dv, dtype=wd, device=q.device)
    states_list, ptilde_list = [], []
    for idx in range(m):
        states_list.append(state)
        p_tilde = torch.matmul(k_tilde[:, idx], state)
        ptilde_list.append(p_tilde)
        z_tilde = z0_fcm[:, idx] - torch.matmul(h_fcm[:, idx], p_tilde)
        state = g_to_0[:, idx, -1:].unsqueeze(-1) * state + torch.matmul(k_tilde[:, idx].transpose(-1, -2), z_tilde)

    all_states = torch.stack(states_list, dim=1)
    all_p_tilde = torch.stack(ptilde_list, dim=1)
    all_y = (y0_v - torch.matmul(w_coeff, all_p_tilde)).view(bh, m, c, 2, dv)

    qk_k = gram_qk[:, :, :, 1:]
    qk_u = xi.unsqueeze(2) * gram_qk[:, :, :, :-1] - xi_rho.unsqueeze(2) * qk_k
    out = (
        g_to_0.unsqueeze(-1) * torch.matmul(qc, all_states)
        + torch.matmul(g_pair * qk_k, all_y[:, :, :, 0, :])
        + torch.matmul(g_pair * qk_u, all_y[:, :, :, 1, :])
    )
    return out.reshape(bh, n_pad, dv)[:, :seq_len, :].to(orig_dtype)


# ==============================================================================
# 2. Exp-C1: Production 8B & 32B CUDA Triton Decode & Prefill Benchmarks
# ==============================================================================

def run_exp_c1_triton_8b_32b_benchmarks(device: torch.device, quick: bool = False) -> Dict[str, Any]:
    print("\n" + "=" * 78, flush=True)
    print(" [Exp-C1] Production 8B (H=32, D=4096) & 32B (H=40, D=5120) Kernel Benchmarks", flush=True)
    print("=" * 78, flush=True)
    geoms = [
        {"name": "8B_Geometry_H32_D4096", "n_heads": 32, "d_head": 128},
        {"name": "32B_Geometry_H40_D5120", "n_heads": 40, "d_head": 128},
    ]
    seq_lens = ([128] if device.type == "cpu" else [2048, 4096]) if quick else [2048, 4096, 8192, 16384]
    out_res: Dict[str, Any] = {
        "device_name": torch.cuda.get_device_name(0) if device.type == "cuda" else str(device),
        "has_triton": HAS_TRITON and (device.type == "cuda"),
        "geometries": {},
    }

    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize()
        elif device.type == "mps":
            torch.mps.synchronize()

    for gm in geoms:
        H, Dh = gm["n_heads"], gm["d_head"]
        g_rec: Dict[str, Any] = {"prefill_fwd_bwd_tok_s": {}, "decode_B16": {}, "decode_B64": {}}

        for N in seq_lens:
            bh = H  # B=1
            dtype = torch.bfloat16 if device.type in {"cuda", "mps"} else torch.float32
            iters = 2 if quick else 4
            warmup = 1 if quick else 2
            pf: Dict[str, Any] = {}
            for tag, fn in [
                ("gdn_c64", lambda q, k, v, g, b, m: three_pass_gdn(q, k, v, g, b, chunk_size=64)),
                ("fcm_c32_matched_tile", lambda q, k, v, g, b, m: three_pass_fcm(q, k, v, g, b, m, chunk_size=32)),
                ("fcm_c64", lambda q, k, v, g, b, m: three_pass_fcm(q, k, v, g, b, m, chunk_size=64)),
                ("sdpa_flash", lambda q, k, v, g, b, m: F.scaled_dot_product_attention(
                    q.view(1, H, N, Dh), k.view(1, H, N, Dh), v.view(1, H, N, Dh), is_causal=True
                ).reshape(bh, N, Dh)),
            ]:
                try:
                    q = torch.randn(bh, N, Dh, device=device, dtype=dtype, requires_grad=True)
                    k = torch.randn(bh, N, Dh, device=device, dtype=dtype, requires_grad=True)
                    v = torch.randn(bh, N, Dh, device=device, dtype=dtype, requires_grad=True)
                    g = torch.full((bh, N), 0.99, device=device, dtype=dtype, requires_grad=True)
                    b = torch.full((bh, N), 0.85, device=device, dtype=dtype, requires_grad=True)
                    m = torch.full((bh, N), 0.35, device=device, dtype=dtype, requires_grad=True)
                    for _ in range(warmup):
                        y = fn(q, k, v, g, b, m)
                        y.sum().backward()
                        q.grad = k.grad = v.grad = g.grad = b.grad = m.grad = None
                    sync()
                    t0 = time.perf_counter()
                    for _ in range(iters):
                        y = fn(q, k, v, g, b, m)
                        y.sum().backward()
                        q.grad = k.grad = v.grad = g.grad = b.grad = m.grad = None
                    sync()
                    pf[tag] = round(N * iters / (time.perf_counter() - t0), 1)
                except Exception as exc:
                    pf[tag] = -1.0
                    pf[f"{tag}_err"] = str(exc)[:80]
                finally:
                    if device.type == "cuda":
                        torch.cuda.empty_cache()
            pf["matched_tile_ratio"] = round(pf["fcm_c32_matched_tile"] / max(pf["gdn_c64"], 1e-6), 4)
            pf["equal_c64_ratio"] = round(pf["fcm_c64"] / max(pf["gdn_c64"], 1e-6), 4)
            g_rec["prefill_fwd_bwd_tok_s"][f"N={N}_B1"] = pf
            print(f"  [{gm['name']} Prefill N={N}] {json.dumps(pf)}", flush=True)

        # Fused Single-Step Decode (6-round interleaved CUDA Triton timing at B=16 and B=64)
        for B_dec, slot in [((4 if quick else 16), "decode_B16"), ((8 if quick else 64), "decode_B64")]:
            bh_dec = B_dec * H
            dtype_d = torch.bfloat16 if device.type in {"cuda", "mps"} else torch.float32
            qd = torch.randn(bh_dec, Dh, device=device, dtype=dtype_d)
            kd = torch.randn(bh_dec, Dh, device=device, dtype=dtype_d)
            vd = torch.randn(bh_dec, Dh, device=device, dtype=dtype_d)
            log_gd = torch.full((bh_dec,), -0.01, device=device, dtype=torch.float32)
            bd = torch.full((bh_dec,), 0.85, device=device, dtype=dtype_d)
            md = torch.full((bh_dec,), 0.35, device=device, dtype=dtype_d)
            pkd = F.normalize(torch.randn(bh_dec, Dh, device=device, dtype=torch.float32), dim=-1).to(dtype_d)
            sd_in = (torch.randn(bh_dec, Dh, Dh, device=device, dtype=torch.float32) * 0.05).to(dtype_d)

            steps_d = 40 if quick else 500
            if HAS_TRITON and device.type == "cuda":
                bv = 64
                grid = (triton.cdiv(Dh, bv), bh_dec)
                sd_out_g = torch.empty_like(sd_in)
                od_g = torch.empty_like(vd)
                sd_out_f = torch.empty_like(sd_in)
                npk_f = torch.empty_like(pkd)
                od_f = torch.empty_like(vd)

                for _ in range(30):
                    gdn_fused_recurrent_decode_kernel[grid](qd, kd, vd, log_gd, bd, sd_in, sd_out_g, od_g, DK=Dh, DV=Dh, BV=bv)
                    fcm_fused_recurrent_decode_kernel[grid](qd, kd, vd, log_gd, bd, md, pkd, sd_in, sd_out_f, npk_f, od_f, TAU_SQ=DEFAULT_TAU**2, DK=Dh, DV=Dh, BV=bv)
                sync()

                g_trials, f_trials = [], []
                for tr in range(6):
                    if tr % 2 == 0:
                        t0 = time.perf_counter()
                        for _ in range(steps_d):
                            gdn_fused_recurrent_decode_kernel[grid](qd, kd, vd, log_gd, bd, sd_in, sd_out_g, od_g, DK=Dh, DV=Dh, BV=bv)
                        sync()
                        g_trials.append((B_dec * steps_d) / (time.perf_counter() - t0))

                        t0 = time.perf_counter()
                        for _ in range(steps_d):
                            fcm_fused_recurrent_decode_kernel[grid](qd, kd, vd, log_gd, bd, md, pkd, sd_in, sd_out_f, npk_f, od_f, TAU_SQ=DEFAULT_TAU**2, DK=Dh, DV=Dh, BV=bv)
                        sync()
                        f_trials.append((B_dec * steps_d) / (time.perf_counter() - t0))
                    else:
                        t0 = time.perf_counter()
                        for _ in range(steps_d):
                            fcm_fused_recurrent_decode_kernel[grid](qd, kd, vd, log_gd, bd, md, pkd, sd_in, sd_out_f, npk_f, od_f, TAU_SQ=DEFAULT_TAU**2, DK=Dh, DV=Dh, BV=bv)
                        sync()
                        f_trials.append((B_dec * steps_d) / (time.perf_counter() - t0))

                        t0 = time.perf_counter()
                        for _ in range(steps_d):
                            gdn_fused_recurrent_decode_kernel[grid](qd, kd, vd, log_gd, bd, sd_in, sd_out_g, od_g, DK=Dh, DV=Dh, BV=bv)
                        sync()
                        g_trials.append((B_dec * steps_d) / (time.perf_counter() - t0))

                g_tok = round(float(np.mean(g_trials)), 1)
                f_tok = round(float(np.mean(f_trials)), 1)
                g_rec[slot] = {
                    "backend": "cuda_triton_fused_bf16",
                    "batch_size": B_dec,
                    "gdn_tok_s": g_tok,
                    "fcm_tok_s": f_tok,
                    "ratio": round(f_tok / max(g_tok, 1e-6), 4),
                }
            else:
                g_rec[slot] = {"backend": "non_cuda_smoke", "batch_size": B_dec}

        out_res["geometries"][gm["name"]] = g_rec
        print(f"  [{gm['name']} Decode] B16={json.dumps(g_rec['decode_B16'])} | B64={json.dumps(g_rec['decode_B64'])}", flush=True)
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return out_res


# ==============================================================================
# 3. RoPE-Preserving Attention-to-Linear Adapter (LoLCATs Conversion for 8B & 32B)
# ==============================================================================

def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def _apply_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    pos_emb: Optional[Tuple[torch.Tensor, torch.Tensor]],
) -> Tuple[torch.Tensor, torch.Tensor]:
    # q: [B, H, N, Dh], k: [B, H_kv, N, Dh]
    if pos_emb is None:
        return q, k
    cos, sin = pos_emb
    cos = cos.to(device=q.device, dtype=q.dtype).unsqueeze(1)
    sin = sin.to(device=q.device, dtype=q.dtype).unsqueeze(1)
    q_rot = (q * cos) + (_rotate_half(q) * sin)
    k_rot = (k * cos) + (_rotate_half(k) * sin)
    return q_rot, k_rot


def extract_base_qkv(
    base_attn: nn.Module,
    hidden_states: torch.Tensor,
    pos_emb: Optional[Tuple[torch.Tensor, torch.Tensor]],
    n_heads: int,
    n_kv_heads: int,
    d_head: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Computes frozen base Q, K, V including Qwen3 q_norm/k_norm (if present), RoPE, and GQA expansion."""
    bsz, seq_len, _ = hidden_states.shape
    n_rep = n_heads // n_kv_heads
    with torch.no_grad():
        q = base_attn.q_proj(hidden_states).view(bsz, seq_len, n_heads, d_head)
        k = base_attn.k_proj(hidden_states).view(bsz, seq_len, n_kv_heads, d_head)
        v = base_attn.v_proj(hidden_states).view(bsz, seq_len, n_kv_heads, d_head)
        if hasattr(base_attn, "q_norm") and getattr(base_attn, "q_norm") is not None:
            q = base_attn.q_norm(q)
        if hasattr(base_attn, "k_norm") and getattr(base_attn, "k_norm") is not None:
            k = base_attn.k_norm(k)
        q_t, k_t = _apply_rope(q.transpose(1, 2), k.transpose(1, 2), pos_emb)
        q_out = q_t.transpose(1, 2)  # [B, N, H, Dh]
        k_out = k_t.transpose(1, 2)  # [B, N, H_kv, Dh]
        if n_rep > 1:
            k_out = k_out.repeat_interleave(n_rep, dim=2)
            v = v.repeat_interleave(n_rep, dim=2)
    return q_out, k_out, v


class FastDepthwiseConv1d(nn.Module):
    def __init__(self, dim: int, kernel_size: int = 4) -> None:
        super().__init__()
        self.k = kernel_size
        self.weight = nn.Parameter(torch.zeros(kernel_size, dim))
        self.bias = nn.Parameter(torch.zeros(dim))
        with torch.no_grad():
            self.weight[-1, :].fill_(1.0)  # Exact identity warm-start on pretrained features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xp = F.pad(x, (0, 0, self.k - 1, 0))
        n = x.shape[1]
        out = self.bias + self.weight[self.k - 1] * x
        for tap in range(self.k - 1):
            out = out + self.weight[tap] * xp[:, tap : tap + n, :]
        return out


class LinearizedAttentionWrapper(nn.Module):
    """Wraps a frozen pretrained HF Llama/Qwen2.5/Qwen3 self_attn layer (`q_proj`, `k_proj`, `v_proj`, `o_proj`),
    preserving positional RoPE while replacing quadratic softmax with Three-Axis Iso-State
    Normalized `gla`, `gdn` (Gated DeltaNet), or `fcm` (Dynamic State Rotation).

    NOTE: `base_attn` is stored via `object.__setattr__` (not registered as a child submodule)
    so `.to(device)` never disturbs `accelerate`'s `AlignDevicesHook` / CPU-offloaded `meta` tensors on 32B!
    """

    def __init__(self, base_attn: nn.Module, kind: str, d_model: int, n_heads: int, n_kv_heads: int, d_head: int, chunk_size: int = 32):
        super().__init__()
        object.__setattr__(self, "base_attn", base_attn)

        self.kind = kind
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.d_head = d_head
        self.chunk_size = chunk_size

        # Shared LoLCATs per-head feature adapters + causal Conv1d(k=4) + Mamba-2 D*v skip + per-head affine scale
        self.conv_k = FastDepthwiseConv1d(n_heads * d_head, kernel_size=4)
        eye = torch.eye(d_head, dtype=torch.float32).unsqueeze(0).repeat(n_heads, 1, 1)
        self.q_map = nn.Parameter(eye.clone())
        self.k_map = nn.Parameter(eye.clone())
        self.v_skip = nn.Parameter(torch.zeros(1, 1, n_heads, 1))
        self.out_scale = nn.Parameter(torch.ones(1, 1, n_heads, d_head))

        horizons = torch.exp(torch.linspace(math.log(8.0), math.log(1024.0), n_heads))
        init_gamma = torch.exp(-1.0 / horizons)
        init_logit = torch.log(init_gamma / (1.0 - init_gamma))

        self.wg = nn.Linear(d_model, n_heads, bias=True)
        with torch.no_grad():
            nn.init.zeros_(self.wg.weight)
            self.wg.bias.copy_(init_logit)

        if kind in {"gdn", "fcm"}:
            self.wb = nn.Linear(d_model, n_heads, bias=True)
            nn.init.zeros_(self.wb.weight)
            nn.init.constant_(self.wb.bias, -0.3)  # 2 * sigmoid(-0.3) = 0.85, allowing smooth beta in (0, 2)

        if kind == "fcm":
            self.wm = nn.Linear(d_model, n_heads, bias=True)
            nn.init.normal_(self.wm.weight, std=0.01)
            with torch.no_grad():
                self.wm.bias.copy_(torch.linspace(-0.4, 0.4, n_heads))
            self.m_gate = nn.Parameter(torch.full((1, 1, n_heads), 0.12))

    def forward_pre_oproj_from_qkv(
        self,
        hidden_states: torch.Tensor,
        q0: torch.Tensor,
        k0: torch.Tensor,
        v0: torch.Tensor,
    ) -> torch.Tensor:
        """Computes `[B, N, H, Dh]` pre-`o_proj` multi-head output in FP32."""
        bsz, seq_len, _ = hidden_states.shape
        hf = hidden_states.float()
        qf = q0.float()
        kf = self.conv_k(k0.float().reshape(bsz, seq_len, self.n_heads * self.d_head)).view(bsz, seq_len, self.n_heads, self.d_head)
        vf = v0.float()

        q_mapped = torch.einsum("bnhd,hde->bnhe", qf, self.q_map)
        k_mapped = torch.einsum("bnhd,hde->bnhe", kf, self.k_map)

        bh = bsz * self.n_heads
        qh = q_mapped.permute(0, 2, 1, 3).reshape(bh, seq_len, self.d_head)
        kh = k_mapped.permute(0, 2, 1, 3).reshape(bh, seq_len, self.d_head)
        vh = vf.permute(0, 2, 1, 3).reshape(bh, seq_len, self.d_head)
        gh = torch.sigmoid(self.wg(hf)).permute(0, 2, 1).reshape(bh, seq_len)

        if self.kind == "gla":
            oh = three_pass_gla(qh, kh, vh, gh, chunk_size=self.chunk_size, causal_denom_norm=True)
        elif self.kind == "gdn":
            qh_norm = F.normalize(qh, p=2, dim=-1, eps=1e-6)
            bh_step = (2.0 * torch.sigmoid(self.wb(hf))).permute(0, 2, 1).reshape(bh, seq_len)
            oh = three_pass_gdn(qh_norm, kh, vh, gh, bh_step, chunk_size=self.chunk_size)
        elif self.kind == "fcm":
            qh_norm = F.normalize(qh, p=2, dim=-1, eps=1e-6)
            bh_step = (2.0 * torch.sigmoid(self.wb(hf))).permute(0, 2, 1).reshape(bh, seq_len)
            mh = (self.m_gate * 2.0 * torch.tanh(self.wm(hf))).permute(0, 2, 1).reshape(bh, seq_len)
            oh = three_pass_fcm(qh_norm, kh, vh, gh, bh_step, mh, chunk_size=self.chunk_size, tau=DEFAULT_TAU)
        else:
            raise ValueError(f"Unknown linear kind {self.kind}")

        oh_4d = oh.view(bsz, self.n_heads, seq_len, self.d_head).transpose(1, 2)
        return (oh_4d + self.v_skip * vf) * self.out_scale

    def forward(self, hidden_states: torch.Tensor, *args, **kwargs):
        pos_emb = kwargs.get("position_embeddings", None)
        if pos_emb is None and len(args) > 0 and isinstance(args[0], tuple) and len(args[0]) == 2:
            pos_emb = args[0]
        q0, k0, v0 = extract_base_qkv(
            self.base_attn, hidden_states, pos_emb, self.n_heads, self.n_kv_heads, self.d_head
        )
        pre_o = self.forward_pre_oproj_from_qkv(hidden_states, q0, k0, v0)
        merged = pre_o.reshape(hidden_states.shape[0], hidden_states.shape[1], self.n_heads * self.d_head).to(hidden_states.dtype)
        out = self.base_attn.o_proj(merged)
        if getattr(self, "_returns_tuple", True):
            return (out, None)
        return out


# ==============================================================================
# 4. Single-Token Natural-Language Multi-Hop RULER-VT & Real Key Collinearity Audit
# ==============================================================================

def build_natural_ruler_vt_prompts(
    rng: np.random.Generator,
    tok: Any,
    num_samples: int = 32,
    num_hops: int = 4,
    num_distractors: int = 10,
) -> Tuple[List[Tuple[str, str]], List[int]]:
    """Generates natural-language 1-shot RULER Variable Tracking prompts where every variable
    identifier and every target value is strictly verified to encode as a single BPE token.
    """
    raw_vars = list("ABCDEFGHJKLMNPQRSTUVWXYZabcdefghjkmnpqrstuvwxyz")
    raw_vals = ["alpha", "bravo", "delta", "echo", "kilo", "lima", "nova", "omega", "sigma", "titan", "vega", "zephyr", "amber", "coral", "ivory", "onyx"]

    var_pool = [v for v in raw_vars if len(tok.encode(" " + v, add_special_tokens=False)) == 1]
    val_pool = [w for w in raw_vals if len(tok.encode(" " + w, add_special_tokens=False)) == 1]
    if len(var_pool) < num_hops + 1 + 2 * num_distractors:
        var_pool = raw_vars
    if len(val_pool) < 6:
        val_pool = raw_vals[:8]

    cand_ids = [tok.encode(" " + w, add_special_tokens=False)[0] for w in val_pool]
    few_shot_header = (
        "Example:\n"
        f"Let x = {val_pool[0]}. Let y = {val_pool[1]}. Let z = x.\n"
        "Question: What is the final value of z?\n"
        f"Answer: {val_pool[0]}\n\n"
        "Task:\n"
    )

    samples: List[Tuple[str, str]] = []
    for _ in range(num_samples):
        chosen_vars = list(rng.choice(var_pool, size=num_hops + 1 + 2 * num_distractors, replace=False))
        chain = chosen_vars[: num_hops + 1]
        d_vars = chosen_vars[num_hops + 1 :]
        target_val = str(rng.choice(val_pool))

        clauses = [f"Let {chain[0]} = {target_val}."]
        d_ptr = 0
        for hop in range(1, num_hops + 1):
            for _ in range(max(1, num_distractors // max(num_hops, 1))):
                if d_ptr + 1 < len(d_vars):
                    dv_val = str(rng.choice([v for v in val_pool if v != target_val]))
                    clauses.append(f"Let {d_vars[d_ptr]} = {dv_val}. Let {d_vars[d_ptr + 1]} = {d_vars[d_ptr]}.")
                    d_ptr += 2
            clauses.append(f"Let {chain[hop]} = {chain[hop - 1]}.")

        prompt = (
            few_shot_header
            + " ".join(clauses)
            + f"\nQuestion: What is the final value of {chain[num_hops]}?\nAnswer:"
        )
        samples.append((prompt, " " + target_val))
    return samples, cand_ids


def _summarize_sin_angles(all_s: np.ndarray, danger_layers: int, fcm_max_jac: float, n_probed: int) -> Dict[str, Any]:
    min_s = float(all_s.min())
    return {
        "num_layers_probed": n_probed,
        "total_consecutive_key_pairs": int(all_s.size),
        "min_sin_theta": round(min_s, 8),
        "p001_sin_theta": round(float(np.quantile(all_s, 0.001)), 6),
        "p01_sin_theta": round(float(np.quantile(all_s, 0.01)), 6),
        "p05_sin_theta": round(float(np.quantile(all_s, 0.05)), 6),
        "median_sin_theta": round(float(np.median(all_s)), 6),
        "frac_below_fitting_tau_pct": round(100.0 * float((all_s < DEFAULT_TAU).mean()), 3),
        "frac_below_bf16_mantissa_2m7_pct": round(100.0 * float((all_s < (2.0**-7)).mean()), 4),
        "unsplit_max_transverse_jacobian": round(1.0 / max(min_s, 1e-12), 2),
        "fcm_max_transverse_jacobian": round(fcm_max_jac, 4),
        "bf16_danger_layers_count": danger_layers,
    }


def audit_real_llm_key_collinearity(model: nn.Module, input_ids: torch.Tensor, max_layers_probe: int = 16) -> Dict[str, Any]:
    """Hooks both pre-RoPE content keys and post-RoPE keys of a pretrained 8B or 32B LLM to test Theorem 2."""
    layers = model.model.layers
    step = max(1, len(layers) // max_layers_probe)
    probed_indices = list(range(0, len(layers), step))[:max_layers_probe]

    cfg = model.config
    n_heads = cfg.num_attention_heads
    n_kv = getattr(cfg, "num_key_value_heads", n_heads)
    dh = getattr(cfg, "head_dim", cfg.hidden_size // n_heads)

    captured_content: Dict[int, torch.Tensor] = {}
    captured_post_rope: Dict[int, torch.Tensor] = {}
    handles = []
    for idx in probed_indices:
        attn = layers[idx].self_attn
        base = attn.base_attn if isinstance(attn, LinearizedAttentionWrapper) else attn

        def _make_attn_hook(i: int, b_mod: nn.Module):
            def _hk(_mod, args, kwargs, _out):
                h_in = args[0] if len(args) > 0 else kwargs.get("hidden_states")
                pos_emb = kwargs.get("position_embeddings", None)
                bsz, slen, _ = h_in.shape
                with torch.no_grad():
                    k_c = b_mod.k_proj(h_in).view(bsz, slen, n_kv, dh)
                    if hasattr(b_mod, "k_norm") and getattr(b_mod, "k_norm") is not None:
                        k_c = b_mod.k_norm(k_c)
                    captured_content[i] = k_c.detach().cpu()
                    _, k_rot = _apply_rope(k_c.transpose(1, 2), k_c.transpose(1, 2), pos_emb)
                    captured_post_rope[i] = k_rot.transpose(1, 2).detach().cpu()
            return _hk

        handles.append(attn.register_forward_hook(_make_attn_hook(idx, base), with_kwargs=True))

    with torch.no_grad():
        _ = model(input_ids)
    for h in handles:
        h.remove()

    reports: Dict[str, Any] = {}
    for label, store in [("content_keys_pre_rope", captured_content), ("post_rope_keys", captured_post_rope)]:
        s_list: List[np.ndarray] = []
        danger = 0
        fcm_max = 0.0
        for _, k_ten in store.items():
            kh = k_ten.float().permute(0, 2, 1, 3)  # [B, H_kv, N, Dh]
            k_hat = F.normalize(kh, p=2, dim=-1, eps=1e-12)
            cos_th = (k_hat[:, :, 1:, :] * k_hat[:, :, :-1, :]).sum(dim=-1).clamp(-1.0, 1.0).abs()
            sin_th = torch.sqrt(torch.clamp(1.0 - cos_th * cos_th, min=0.0))
            sin_np = sin_th.numpy().reshape(-1)
            s_list.append(sin_np)
            min_sin = float(sin_np.min())
            if min_sin < (2.0**-7):
                danger += 1
            fcm_max = max(fcm_max, 1.0 / math.sqrt(DEFAULT_TAU**2 + min_sin**2))
        all_s = np.concatenate(s_list) if s_list else np.array([1.0])
        reports[label] = _summarize_sin_angles(all_s, danger, fcm_max, len(probed_indices))

    # Flatten content_keys_pre_rope to top-level keys for backwards compatibility while preserving both sub-dicts
    merged = dict(reports["content_keys_pre_rope"])
    merged["content_keys_pre_rope"] = reports["content_keys_pre_rope"]
    merged["post_rope_keys"] = reports["post_rope_keys"]
    return merged


# ==============================================================================
# 5. Exp-C2 & Exp-C3 Runner on Real 8B & 32B Models (or Offline Smoke Model)
# ==============================================================================

def evaluate_ppl_and_ruler(
    model: nn.Module,
    eval_ids_list: List[torch.Tensor],
    ruler_batches: Dict[str, List[Tuple[torch.Tensor, int, List[int]]]],
    device: torch.device,
) -> Dict[str, Any]:
    model.eval()
    total_nll = 0.0
    total_tok = 0
    ppl_bsz = 5
    with torch.no_grad():
        for start in range(0, len(eval_ids_list), ppl_bsz):
            chunk_grp = eval_ids_list[start : start + ppl_bsz]
            if len({int(t.shape[1]) for t in chunk_grp}) == 1:
                ids_d = torch.cat(chunk_grp, dim=0).to(device)
                out = model(ids_d, use_cache=False)
                logits = out.logits[:, :-1, :].float()
                targets = ids_d[:, 1:]
                nll = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1), reduction="sum")
                total_nll += float(nll.item())
                total_tok += int(targets.numel())
            else:
                for ids in chunk_grp:
                    ids_d = ids.to(device)
                    out = model(ids_d, use_cache=False)
                    logits = out.logits[:, :-1, :].float()
                    targets = ids_d[:, 1:]
                    nll = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1), reduction="sum")
                    total_nll += float(nll.item())
                    total_tok += int(targets.numel())
    ppl = round(math.exp(min(total_nll / max(total_tok, 1), 15.0)), 3)

    ruler_acc: Dict[str, float] = {}
    ruler_bsz = 8
    with torch.no_grad():
        for tag, items in ruler_batches.items():
            correct = 0
            # Group items by exact token length for zero-padding bitwise-exact batched forward passes
            by_len: Dict[int, List[Tuple[torch.Tensor, int, List[int]]]] = {}
            for it in items:
                by_len.setdefault(int(it[0].shape[1]), []).append(it)
            for _, grp in by_len.items():
                for start in range(0, len(grp), ruler_bsz):
                    sub = grp[start : start + ruler_bsz]
                    p_batch = torch.cat([x[0] for x in sub], dim=0).to(device)
                    logits_last = model(p_batch, use_cache=False).logits[:, -1, :].float()
                    for bi, (_, gold_id, cand_ids) in enumerate(sub):
                        cand_t = torch.tensor(cand_ids, device=logits_last.device, dtype=torch.long)
                        pred_id = int(cand_t[logits_last[bi][cand_t].argmax()].item())
                        if pred_id == gold_id:
                            correct += 1
            ruler_acc[tag] = round(100.0 * correct / max(len(items), 1), 2)
    return {"val_ppl": ppl, "ruler_vt_acc": ruler_acc}


def distill_and_evaluate_llm(
    model: nn.Module,
    calib_wiki_ids: List[torch.Tensor],
    eval_ids_list: List[torch.Tensor],
    ruler_train_ids: List[torch.Tensor],
    ruler_eval_batches: Dict[str, List[Tuple[torch.Tensor, int, List[int]]]],
    device: torch.device,
    distill_steps: int = 100,
    lr: float = 4e-3,
    kinds_to_run: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Per-head RoPE-preserving LoLCATs attention-transfer distillation + orthogonal ridge calibration."""
    model.eval()
    probe_batch = torch.cat(calib_wiki_ids[:2], dim=0).to(device)
    collinearity_report = audit_real_llm_key_collinearity(model, probe_batch)
    print("  [Collinearity Audit (Content Keys)]:", json.dumps(collinearity_report["content_keys_pre_rope"]), flush=True)
    print("  [Collinearity Audit (Post-RoPE)   ]:", json.dumps(collinearity_report["post_rope_keys"]), flush=True)

    base_metrics = evaluate_ppl_and_ruler(model, eval_ids_list, ruler_eval_batches, device)
    print(f"  [Full Softmax 0:1] PPL={base_metrics['val_ppl']} | RULER={base_metrics['ruler_vt_acc']}", flush=True)

    layers = model.model.layers
    n_layers = len(layers)
    cfg = model.config
    d_model = cfg.hidden_size
    n_heads = cfg.num_attention_heads
    n_kv = getattr(cfg, "num_key_value_heads", n_heads)
    d_head = getattr(cfg, "head_dim", d_model // n_heads)

    # Detect return convention (tuple vs tensor)
    sample_ret_tuple = [True]
    def _probe_ret(_m, _i, out):
        sample_ret_tuple[0] = isinstance(out, tuple)
    h_probe = layers[0].self_attn.register_forward_hook(_probe_ret)
    with torch.no_grad():
        _ = model(calib_wiki_ids[0][:1, :16].to(device), use_cache=False)
    h_probe.remove()

    # Pad/pack all calibration sequences to uniform length `calib_len` so mini-batch distillation runs vectorized on GPU!
    calib_len = calib_wiki_ids[0].shape[1]
    packed_calib: List[Tuple[torch.Tensor, torch.Tensor]] = []  # (input_ids [1, L], token_weights [1, L])
    for cid in calib_wiki_ids:
        w = torch.ones((1, calib_len), dtype=torch.float32)
        packed_calib.append((cid[:, :calib_len], w))
    for rid in ruler_train_ids:
        r_trim = rid[:, -calib_len:]
        r_len = r_trim.shape[1]
        w = torch.zeros((1, calib_len), dtype=torch.float32)
        if r_len < calib_len:
            pad_tok = int(r_trim[0, 0].item())
            pad_t = torch.full((1, calib_len - r_len), pad_tok, dtype=r_trim.dtype)
            r_padded = torch.cat([pad_t, r_trim], dim=1)
            w[:, calib_len - r_len :] = 1.0
        else:
            r_padded = r_trim
            w[:, :] = 1.0
        # Emphasize final multi-hop query readout positions where variable resolution occurs
        w[:, -8:] = 6.0
        packed_calib.append((r_padded, w))

    n_calib = len(packed_calib)
    token_weights_gpu = torch.cat([w for _, w in packed_calib], dim=0).to(device)  # [M, L]

    # Capture per-layer h_in [M, L, D], target_pre_o [M, L, H*Dh] (input to o_proj!), and shared pos_emb (cos, sin)
    layer_in_cache: List[List[torch.Tensor]] = [[] for _ in range(n_layers)]
    layer_pre_o_cache: List[List[torch.Tensor]] = [[] for _ in range(n_layers)]
    pos_cos_list: List[torch.Tensor] = []
    pos_sin_list: List[torch.Tensor] = []
    has_pos_emb = [False]

    hooks = []
    for l_idx in range(n_layers):
        def _mk_attn_in_hook(li: int):
            def _fn(_mod, args, kwargs):
                h_in = args[0] if len(args) > 0 else kwargs.get("hidden_states")
                layer_in_cache[li].append(h_in.detach().to("cpu"))
                if li == 0:
                    pe = kwargs.get("position_embeddings", None)
                    if pe is not None:
                        has_pos_emb[0] = True
                        bsz_cur = h_in.shape[0]
                        pos_cos_list.append(pe[0].detach().expand(bsz_cur, -1, -1).contiguous().to("cpu"))
                        pos_sin_list.append(pe[1].detach().expand(bsz_cur, -1, -1).contiguous().to("cpu"))
            return _fn

        def _mk_oproj_in_hook(li: int):
            def _fn(_mod, args):
                layer_pre_o_cache[li].append(args[0].detach().to("cpu"))
            return _fn

        hooks.append(layers[l_idx].self_attn.register_forward_pre_hook(_mk_attn_in_hook(l_idx), with_kwargs=True))
        hooks.append(layers[l_idx].self_attn.o_proj.register_forward_pre_hook(_mk_oproj_in_hook(l_idx)))

    print(f"  Caching teacher activations across {n_layers} layers on {n_calib} sequences (L={calib_len})...", flush=True)
    t_cache = time.perf_counter()
    cache_bsz = 8
    all_calib_ids = [cid for cid, _ in packed_calib]
    with torch.no_grad():
        for start in range(0, n_calib, cache_bsz):
            c_batch = torch.cat(all_calib_ids[start : start + cache_bsz], dim=0).to(device)
            _ = model(c_batch, use_cache=False)
    for h in hooks:
        h.remove()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    print(f"  Teacher cache captured in {time.perf_counter() - t_cache:.1f}s.", flush=True)

    shared_pos_emb_gpu: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
    if has_pos_emb[0] and len(pos_cos_list) > 0:
        shared_pos_emb_gpu = (
            torch.cat(pos_cos_list, dim=0).to(device),
            torch.cat(pos_sin_list, dim=0).to(device),
        )

    orig_attns = [layers[i].self_attn for i in range(n_layers)]
    conversion_results: Dict[str, Any] = {"full_attention_0_to_1": base_metrics}

    schedules = [
        ("3_to_1", lambda i, L: (i % 4 == 3)),
        ("15_to_1", lambda i, L: (i % 16 == 15) or (L < 16 and i == L - 1)),
    ]
    for sched_name, _ in schedules:
        conversion_results[sched_name] = {}

    # Distill each linear operator family ONCE across all layers converted in 15:1, then evaluate BOTH 3:1 and 15:1!
    keep_in_both = lambda i, L: (i % 4 == 3) and ((i % 16 == 15) or (L < 16 and i == L - 1))
    batch_sz = min(8, n_calib)

    active_kinds = kinds_to_run if kinds_to_run is not None else ["gla", "gdn", "fcm"]
    for kind in active_kinds:
        t_kind = time.perf_counter()
        trained_wrappers: Dict[int, LinearizedAttentionWrapper] = {}

        for l_idx in range(n_layers):
            if keep_in_both(l_idx, n_layers):
                continue

            wrap = LinearizedAttentionWrapper(
                orig_attns[l_idx], kind=kind, d_model=d_model, n_heads=n_heads, n_kv_heads=n_kv, d_head=d_head, chunk_size=32
            ).to(device)
            wrap._returns_tuple = sample_ret_tuple[0]

            h_all = torch.cat(layer_in_cache[l_idx], dim=0).to(device)  # [M, L, D]
            target_all = torch.cat(layer_pre_o_cache[l_idx], dim=0).to(device).view(n_calib, calib_len, n_heads, d_head).float()
            q0_all, k0_all, v0_all = extract_base_qkv(
                orig_attns[l_idx], h_all, shared_pos_emb_gpu, n_heads, n_kv, d_head
            )

            trainable = [p for p in wrap.parameters() if p.requires_grad]
            opt = torch.optim.AdamW(trainable, lr=lr, weight_decay=0.0)
            sched_lr = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(distill_steps, 1), eta_min=lr * 0.1)

            g_rng = torch.Generator(device=device)
            g_rng.manual_seed(2026 + l_idx)

            for st in range(distill_steps):
                if batch_sz < n_calib:
                    idx_b = torch.randperm(n_calib, generator=g_rng, device=device)[:batch_sz]
                else:
                    idx_b = torch.arange(n_calib, device=device)

                pred_b = wrap.forward_pre_oproj_from_qkv(h_all[idx_b], q0_all[idx_b], k0_all[idx_b], v0_all[idx_b])
                targ_b = target_all[idx_b]
                w_b = token_weights_gpu[idx_b].unsqueeze(-1).unsqueeze(-1)  # [B, L, 1, 1]

                # Per-head normalized weighted MSE + directional cosine alignment
                sq_err = (pred_b - targ_b).pow(2).mean(dim=-1, keepdim=True)
                targ_energy = targ_b.pow(2).mean(dim=-1, keepdim=True).clamp(min=1e-4)
                rel_mse = ((sq_err / targ_energy) * w_b).mean()
                cos_loss = ((1.0 - F.cosine_similarity(pred_b, targ_b, dim=-1, eps=1e-6)).unsqueeze(-1) * w_b).mean()
                loss = rel_mse + 0.25 * cos_loss

                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                opt.step()
                sched_lr.step()

            # Closed-form orthogonal ridge calibration on `out_scale` (chunked by batch_sz to minimize peak VRAM!)
            with torch.no_grad():
                num = torch.zeros((1, 1, n_heads, d_head), dtype=torch.float32, device=device)
                den = torch.full((1, 1, n_heads, d_head), 1e-5, dtype=torch.float32, device=device)
                for s_idx in range(0, n_calib, batch_sz):
                    e_idx = min(n_calib, s_idx + batch_sz)
                    p_sub = wrap.forward_pre_oproj_from_qkv(h_all[s_idx:e_idx], q0_all[s_idx:e_idx], k0_all[s_idx:e_idx], v0_all[s_idx:e_idx])
                    w_sub = token_weights_gpu[s_idx:e_idx].unsqueeze(-1).unsqueeze(-1)
                    num = num + (p_sub * target_all[s_idx:e_idx] * w_sub).sum(dim=(0, 1), keepdim=True)
                    den = den + (p_sub.pow(2) * w_sub).sum(dim=(0, 1), keepdim=True)
                    del p_sub
                alpha_star = torch.clamp(num / den, min=0.0, max=4.0)
                wrap.out_scale.mul_(alpha_star)

            del h_all, target_all, q0_all, k0_all, v0_all
            trained_wrappers[l_idx] = wrap.to("cpu")  # Park distilled adapter on CPU during distillation loop to save VRAM!

        print(f"  [{kind.upper():3s}] Distilled {len(trained_wrappers)}/{n_layers} layers in {time.perf_counter() - t_kind:.1f}s.", flush=True)

        # Evaluate both 3:1 and 15:1 hybrid schedules using the distilled adapters
        for l_idx, w_mod in trained_wrappers.items():
            trained_wrappers[l_idx] = w_mod.to(device)
        for sched_name, keep_full_fn in schedules:
            for l_idx in range(n_layers):
                if keep_full_fn(l_idx, n_layers):
                    layers[l_idx].self_attn = orig_attns[l_idx]
                else:
                    layers[l_idx].self_attn = trained_wrappers[l_idx]

            metrics = evaluate_ppl_and_ruler(model, eval_ids_list, ruler_eval_batches, device)
            n_full = sum(1 for i in range(n_layers) if keep_full_fn(i, n_layers))
            n_lin = n_layers - n_full
            ctx_64k = 65536
            kv_full_b = n_full * (2 * ctx_64k * n_kv * d_head * 2)
            st_lin_b = n_lin * (n_heads * d_head * (d_head + (1 if kind == "fcm" else 0)) * 2)
            metrics["full_attn_layers"] = n_full
            metrics["linear_layers"] = n_lin
            metrics["cache_64k_B1_gib"] = round((kv_full_b + st_lin_b) / (1024**3), 4)
            conversion_results[sched_name][kind] = metrics
            print(
                f"  [Hybrid {sched_name:7s} | {kind.upper():3s}] 64K Cache={metrics['cache_64k_B1_gib']:.3f} GiB | "
                f"PPL={metrics['val_ppl']} | RULER={metrics['ruler_vt_acc']}",
                flush=True,
            )

        for i in range(n_layers):
            layers[i].self_attn = orig_attns[i]
        del trained_wrappers
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    del layer_in_cache, layer_pre_o_cache, shared_pos_emb_gpu
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "collinearity_audit": collinearity_report,
        "hybrid_linearization": conversion_results,
    }


# ==============================================================================
# 6. Model Loader (Pretrained 8B & 32B on Colab, or Synthetic Smoke Model)
# ==============================================================================

class _SmokeAttn(nn.Module):
    def __init__(self, d_model: int, n_heads: int, n_kv: int, d_head: int):
        super().__init__()
        self.n_heads, self.n_kv, self.d_head = n_heads, n_kv, d_head
        self.q_proj = nn.Linear(d_model, n_heads * d_head, bias=False)
        self.k_proj = nn.Linear(d_model, n_kv * d_head, bias=False)
        self.v_proj = nn.Linear(d_model, n_kv * d_head, bias=False)
        self.o_proj = nn.Linear(n_heads * d_head, d_model, bias=False)

    def forward(self, hidden_states: torch.Tensor, *args, **kwargs):
        b, n, _ = hidden_states.shape
        q = self.q_proj(hidden_states).view(b, n, self.n_heads, self.d_head).transpose(1, 2)
        k = self.k_proj(hidden_states).view(b, n, self.n_kv, self.d_head).repeat_interleave(self.n_heads // self.n_kv, dim=2).transpose(1, 2)
        v = self.v_proj(hidden_states).view(b, n, self.n_kv, self.d_head).repeat_interleave(self.n_heads // self.n_kv, dim=2).transpose(1, 2)
        o = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(b, n, self.n_heads * self.d_head)
        return (self.o_proj(o), None)


class _SmokeLayer(nn.Module):
    def __init__(self, d_model: int, n_heads: int, n_kv: int, d_head: int):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.self_attn = _SmokeAttn(d_model, n_heads, n_kv, d_head)
        self.norm2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(nn.Linear(d_model, 2 * d_model), nn.SiLU(), nn.Linear(2 * d_model, d_model))

    def forward(self, x: torch.Tensor):
        a_out = self.self_attn(hidden_states=self.norm1(x), position_embeddings=None)
        x = x + (a_out[0] if isinstance(a_out, tuple) else a_out)
        x = x + self.mlp(self.norm2(x))
        return x


class _SmokeHFModel(nn.Module):
    def __init__(self, vocab: int = 256, d_model: int = 128, n_layers: int = 16, n_heads: int = 4, n_kv: int = 2):
        super().__init__()
        d_head = d_model // n_heads
        self.config = type("Cfg", (), {
            "hidden_size": d_model, "num_attention_heads": n_heads, "num_key_value_heads": n_kv, "head_dim": d_head
        })()
        self.emb = nn.Embedding(vocab, d_model)
        self.model = nn.Module()
        self.model.layers = nn.ModuleList([_SmokeLayer(d_model, n_heads, n_kv, d_head) for _ in range(n_layers)])
        self.head = nn.Linear(d_model, vocab, bias=False)

    def forward(self, input_ids: torch.Tensor, **kwargs):
        x = self.emb(input_ids)
        for lyr in self.model.layers:
            x = lyr(x)
        return type("Out", (), {"logits": self.head(x)})()


def _clear_hf_model_cache(model_id: str) -> None:
    slug = "models--" + model_id.replace("/", "--")
    hf_home = Path(os.environ.get("HF_HOME", str(Path.home() / ".cache" / "huggingface")))
    for p_str in glob.glob(str(hf_home / "hub" / f"{slug}*")):
        try:
            shutil.rmtree(p_str, ignore_errors=True)
            print(f"  [Disk Hygiene] Cleared HF cache {p_str}", flush=True)
        except Exception:
            pass


def run_hf_tier(
    model_id: str,
    device: torch.device,
    load_4bit: bool,
    vram_gb: float,
    distill_steps: int,
    clear_cache_after: bool = False,
    kinds_to_run: Optional[List[str]] = None,
) -> Dict[str, Any]:
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from datasets import load_dataset

    print("\n" + "=" * 78, flush=True)
    print(f" Loading Pretrained Foundation Model: {model_id} (4-bit={load_4bit}, VRAM={vram_gb:.1f} GiB)", flush=True)
    print("=" * 78, flush=True)
    t_load = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    cfg_pre = AutoConfig.from_pretrained(model_id, trust_remote_code=True)
    n_total_layers = int(cfg_pre.num_hidden_layers)

    is_large_30b = any(tag in model_id.lower() for tag in ["30b", "32b", "34b", "70b"])
    if load_4bit:
        enable_cpu_offload = is_large_30b and (vram_gb < 35.0)
        if enable_cpu_offload:
            # Deterministic GPU+CPU device map: keep embed_tokens, rotary_emb, and first 46 layers (~13.2 GiB) on cuda:0
            n_gpu_layers = min(n_total_layers, max(32, int(n_total_layers * 0.68)))
            dmap: Any = {"model.embed_tokens": 0, "model.rotary_emb": 0, "model.norm": "cpu", "lm_head": "cpu"}
            for li in range(n_total_layers):
                dmap[f"model.layers.{li}"] = 0 if li < n_gpu_layers else "cpu"
            print(f"  [32B Memory Map] Deterministic 4-bit GPU+CPU split: layers 0..{n_gpu_layers-1} -> cuda:0, {n_gpu_layers}..{n_total_layers-1} -> cpu", flush=True)
        else:
            dmap = "auto"
        bnb_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=(not enable_cpu_offload),
            bnb_4bit_compute_dtype=torch.bfloat16,
            llm_int8_enable_fp32_cpu_offload=enable_cpu_offload,
        )
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            quantization_config=bnb_cfg,
            device_map=dmap,
            dtype=torch.bfloat16,
            trust_remote_code=True,
        )
    else:
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            dtype=torch.bfloat16,
            device_map="auto",
            trust_remote_code=True,
        )
    print(f"  Loaded {model_id} in {time.perf_counter() - t_load:.1f}s.", flush=True)

    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1")
    train_txt = "\n".join([t for t in ds["train"]["text"][:1600] if len(t.strip()) > 40])
    val_txt = "\n".join([t for t in ds["validation"]["text"][:700] if len(t.strip()) > 40])
    # Inject realistic code indentation/formatting bursts into calibration probe
    code_burst = "\n" + ("    " * 24 + "x_0 = x_0\n") * 12
    train_ids = tok(code_burst + "\n" + train_txt, return_tensors="pt").input_ids[0]
    val_ids = tok(val_txt, return_tensors="pt").input_ids[0]

    calib_len = 256
    eval_len = 512
    calib_wiki_ids = [train_ids[i * calib_len : (i + 1) * calib_len].unsqueeze(0) for i in range(min(16, len(train_ids) // calib_len))]
    eval_ids = [val_ids[i * eval_len : (i + 1) * eval_len].unsqueeze(0) for i in range(min(10, len(val_ids) // eval_len))]

    rng = np.random.default_rng(2026)
    ruler_train_prompts, cand_ids = build_natural_ruler_vt_prompts(rng, tok, num_samples=16, num_hops=3, num_distractors=8)
    ruler_train_ids = [tok(p + a, return_tensors="pt").input_ids for p, a in ruler_train_prompts]

    ruler_eval_batches: Dict[str, List[Tuple[torch.Tensor, int, List[int]]]] = {}
    for hop in [1, 2, 4]:
        prompts, c_ids = build_natural_ruler_vt_prompts(rng, tok, num_samples=32, num_hops=hop, num_distractors=10)
        items = []
        for p, a in prompts:
            pids = tok(p, return_tensors="pt").input_ids
            gid = tok.encode(a, add_special_tokens=False)[0]
            items.append((pids, gid, c_ids))
        ruler_eval_batches[f"{hop}hop"] = items

    res = distill_and_evaluate_llm(
        model,
        calib_wiki_ids,
        eval_ids,
        ruler_train_ids,
        ruler_eval_batches,
        device=device,
        distill_steps=distill_steps,
        kinds_to_run=kinds_to_run,
    )
    res["model_id"] = model_id
    res["num_layers"] = int(model.config.num_hidden_layers)
    res["hidden_size"] = int(model.config.hidden_size)
    res["num_attention_heads"] = int(model.config.num_attention_heads)
    res["num_key_value_heads"] = int(getattr(model.config, "num_key_value_heads", model.config.num_attention_heads))
    res["quantized_4bit_base"] = load_4bit

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if clear_cache_after:
        _clear_hf_model_cache(model_id)
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke-test", action="store_true", help="Run fast offline verification without downloading 8B/32B weights.")
    ap.add_argument("--device", default="auto", help="Device override: auto, cuda, mps, or cpu.")
    ap.add_argument("--model-8b", default="Qwen/Qwen3-8B-Base", help="7B/8B base pretrained model ID (e.g. Qwen/Qwen3-8B-Base or Qwen/Qwen2.5-7B)")
    ap.add_argument("--model-32b", default="Qwen/Qwen2.5-32B", help="30B/32B base pretrained model ID (e.g. Qwen/Qwen2.5-32B or Qwen/Qwen3-30B-A3B)")
    ap.add_argument("--skip-c1", action="store_true", help="Skip Exp-C1 kernel benchmarks when running 32B in a fresh OS subprocess.")
    ap.add_argument("--skip-8b", action="store_true")
    ap.add_argument("--skip-32b", action="store_true", help="Skip 32B if running on <20GB VRAM T4.")
    ap.add_argument("--kinds", default="gla,gdn,fcm", help="Comma-separated operator kinds to distill/evaluate.")
    ap.add_argument("--distill-steps", type=int, default=100)
    ap.add_argument("--out", default="colab_7b_32b_results.json")
    args = ap.parse_args()

    if args.device != "auto":
        device = torch.device(args.device)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))

    if args.smoke_test:
        print("=== Running Local End-to-End Smoke Verification ===", flush=True)
        c1 = run_exp_c1_triton_8b_32b_benchmarks(device, quick=True)
        torch.manual_seed(2026)
        smoke_m = _SmokeHFModel(vocab=256, d_model=128, n_layers=16, n_heads=4, n_kv=2).to(device)
        c_list = [torch.randint(10, 200, (1, 64)) for _ in range(4)]
        c_list[0][0, 10:30] = 42  # Repetitive token burst for collinearity probe
        e_list = [torch.randint(10, 200, (1, 64)) for _ in range(2)]
        r_train = [torch.randint(10, 200, (1, 52)) for _ in range(2)]
        r_eval = {"2hop": [(torch.randint(10, 200, (1, 48)), 25, [25, 26, 27, 28]) for _ in range(4)]}
        smoke_res = distill_and_evaluate_llm(smoke_m, c_list, e_list, r_train, r_eval, device=device, distill_steps=6)
        report = {"mode": "smoke_test", "exp_c1_kernels": c1, "smoke_linearization": smoke_res}
        atomic_save_json(args.out, report)
        print("Smoke test PASSED ->", args.out, flush=True)
        return 0

    vram_gb = (torch.cuda.get_device_properties(0).total_memory / (1024**3)) if device.type == "cuda" else 0.0
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else str(device)
    print(f"Detected CUDA Device: {gpu_name} ({vram_gb:.2f} GiB VRAM)", flush=True)

    full_report: Dict[str, Any] = {
        "gpu": gpu_name,
        "vram_gib": round(vram_gb, 2),
        "status": "running_exp_c1",
        "exp_c1_triton_8b_32b_kernels": None,
        "exp_7b_8b_foundation_model": None,
        "exp_30b_32b_foundation_model": None,
    }

    if not args.skip_c1:
        c1 = run_exp_c1_triton_8b_32b_benchmarks(device, quick=False)
        full_report["exp_c1_triton_8b_32b_kernels"] = c1
        full_report["status"] = "completed_exp_c1"
        atomic_save_json(args.out, full_report)

    kinds_list = [k.strip() for k in args.kinds.split(",") if k.strip()]

    if not args.skip_8b:
        full_report["status"] = f"running_8b_{args.model_8b}"
        atomic_save_json(args.out, full_report)
        res_8b = run_hf_tier(
            args.model_8b,
            device=device,
            load_4bit=(vram_gb < 35.0),
            vram_gb=vram_gb,
            distill_steps=args.distill_steps,
            clear_cache_after=False,
            kinds_to_run=kinds_list,
        )
        full_report["exp_7b_8b_foundation_model"] = res_8b
        full_report["status"] = "completed_8b"
        atomic_save_json(args.out, full_report)

    if not args.skip_32b and vram_gb >= 20.0:
        full_report["status"] = f"running_32b_{args.model_32b}"
        atomic_save_json(args.out, full_report)
        res_32b = run_hf_tier(
            args.model_32b,
            device=device,
            load_4bit=True,
            vram_gb=vram_gb,
            distill_steps=args.distill_steps,
            clear_cache_after=False,
            kinds_to_run=kinds_list,
        )
        full_report["exp_30b_32b_foundation_model"] = res_32b
        full_report["status"] = "completed_all"
        atomic_save_json(args.out, full_report)
    elif not args.skip_32b:
        print(f"Skipping 32B model (VRAM={vram_gb:.1f} GiB < 20.0 GiB).", flush=True)
        full_report["status"] = "completed_8b_skipped_32b"
        atomic_save_json(args.out, full_report)
    else:
        full_report["status"] = "completed_selected"
        atomic_save_json(args.out, full_report)

    print("\nALL COLAB 7B/8B & 30B/32B EXPERIMENTS COMPLETE ->", args.out, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
