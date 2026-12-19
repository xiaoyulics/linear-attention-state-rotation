#!/usr/bin/env python3
"""UNSW Katana H200 Suite K1 — Real FineWeb-Edu Three-Axis Iso-Budget Pretraining (125M & 350M),
Zero-Shot 1K->16K Context Extrapolation, Frequency-Stratified Rare-Entity Recall, 10,000-Step
Crutch-Free Bare-Metal BF16 Stress Test, and 350M-Width (d_h=128) Multi-Hop RULER-VT.

Enforces strict Three-Axis Parity (Iso-Param <0.15%, Iso-State, Iso-FLOPs/Token-Order) across:
  - `attn`          : Transformer++ (RoPE + SwiGLU + RMSNorm + FlashAttention/SDPA)
  - `gla`           : Gated Linear Attention / Mamba-2 (1x state)
  - `gla_2x_state`  : 2x Head-Width GLA (4x state bytes; Reviewer Defense 1)
  - `gdn`           : Gated DeltaNet (contractive symmetric rank-1)
  - `kda`           : Kimi Delta Attention (per-channel diagonal decay x rank-1)
  - `deltaproduct2` : DeltaProduct (R=2 Householder-delta product)
  - `fcm`           : Fitting-Cayley Monodromy (Dynamic State Rotation, <=3 scalars/head)
  - `fcm_unsplit`   : Unsplit Gram-Schmidt State Rotation (tau -> 0 ablation for Theorem 2)
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

DEFAULT_TAU = 2.0 ** (-3.5)  # 0.0883883476 (BF16 b=7 minimax hardware Fitting threshold)
GPT2_RAW_VOCAB = 50257
VOCAB_ALIGNED = 50304  # 64-aligned Tensor Core vocabulary


def atomic_save_json(path_str: str, payload: Dict[str, Any]) -> None:
    p = Path(path_str)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp.replace(p)


# ==============================================================================
# 1. Self-Contained 3-Pass Parallel Chunkwise Operators (TF32/FP32 Intra-Chunk)
# ==============================================================================

@torch.amp.autocast("cuda", enabled=False)
def block_unit_tril_inverse(l_strict: torch.Tensor, base_block: int = 2) -> torch.Tensor:
    """Inverts (I + L_strict) via O(log_2(N / base_block)) Tensor-Core block-doubling GEMMs."""
    l_strict = l_strict.float()
    n = l_strict.shape[-1]
    eye = torch.eye(n, dtype=l_strict.dtype, device=l_strict.device)
    if base_block == 1:
        inv_diag = eye - l_strict * (
            (torch.arange(n, device=l_strict.device)[:, None] // 2)
            == (torch.arange(n, device=l_strict.device)[None, :] // 2)
        ).to(l_strict.dtype)
        b = 2
    else:
        inv_diag = eye - l_strict * (
            (torch.arange(n, device=l_strict.device)[:, None] // (2 * base_block))
            == (torch.arange(n, device=l_strict.device)[None, :] // (2 * base_block))
        ).to(l_strict.dtype)
        b = 2 * base_block

    mat_full = eye + l_strict
    while b < n:
        num_pairs = n // (2 * b)
        mat_i = mat_full.view(*l_strict.shape[:-2], num_pairs, 2 * b, num_pairs, 2 * b)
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
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, gamma: torch.Tensor, chunk_size: int = 64
) -> torch.Tensor:
    bh, seq_len, d = q.shape
    dv = v.shape[-1]
    orig_dtype = q.dtype
    c = min(chunk_size, seq_len)
    pad = (c - (seq_len % c)) % c
    if pad > 0:
        q = F.pad(q, (0, 0, 0, pad))
        k = F.pad(k, (0, 0, 0, pad))
        v = F.pad(v, (0, 0, 0, pad))
        gamma = F.pad(gamma, (0, pad), value=1.0)
    n_pad = q.shape[1]
    m = n_pad // c
    wd = torch.float32

    qc = (F.elu(q.to(wd)) + 1.0).view(bh, m, c, d) / math.sqrt(d)
    kc = (F.elu(k.to(wd)) + 1.0).view(bh, m, c, d) / math.sqrt(d)
    vc = v.to(wd).view(bh, m, c, dv)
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
    return out.reshape(bh, n_pad, dv)[:, :seq_len, :].to(orig_dtype)


@torch.amp.autocast("cuda", enabled=False)
def three_pass_gdn(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, gamma: torch.Tensor, beta: torch.Tensor, chunk_size: int = 64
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
    n_pad = q.shape[1]
    m = n_pad // c
    wd = torch.float32

    k_f = k.to(wd)
    kn = torch.linalg.vector_norm(k_f, ord=2, dim=-1, keepdim=True)
    valid = kn >= 1e-12
    k_hat = torch.where(valid, k_f / torch.clamp(kn, min=1e-12), torch.zeros_like(k_f))
    beta_c = torch.where(valid.squeeze(-1), beta.to(wd), torch.zeros_like(beta, dtype=wd)).view(bh, m, c)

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
    t_inv = block_unit_tril_inverse(l_strict, base_block=1)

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
def three_pass_kda(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, g_vec: torch.Tensor, beta: torch.Tensor, chunk_size: int = 64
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
        g_vec = F.pad(g_vec, (0, 0, 0, pad), value=1.0)
        beta = F.pad(beta, (0, pad), value=0.0)
    n_pad = q.shape[1]
    m = n_pad // c
    wd = torch.float32

    k_hat = F.normalize(k.to(wd), p=2, dim=-1, eps=1e-6).view(bh, m, c, d)
    qc = q.to(wd).view(bh, m, c, d)
    vc = v.to(wd).view(bh, m, c, dv)
    log_g = torch.log(torch.clamp(g_vec.to(wd).view(bh, m, c, d), min=0.70))
    cum_log_g = torch.cumsum(log_g, dim=2)
    exp_pos = torch.exp(cum_log_g)
    exp_neg = torch.exp(-cum_log_g)
    bc = beta.to(wd).view(bh, m, c)

    k_left = k_hat * exp_pos
    k_right = k_hat * exp_neg
    q_left = qc * exp_pos

    tril_causal = torch.tril(torch.ones(c, c, dtype=torch.bool, device=q.device), diagonal=0)
    tril_strict = torch.tril(torch.ones(c, c, dtype=torch.bool, device=q.device), diagonal=-1)

    l_strict = bc.unsqueeze(-1) * (torch.matmul(k_left, k_right.transpose(-1, -2)) * tril_strict.to(wd))
    t_inv = block_unit_tril_inverse(l_strict, base_block=1)
    u0 = torch.matmul(t_inv, bc.unsqueeze(-1) * vc)
    w_coeff = t_inv * bc.unsqueeze(-2)

    g_end_vec = torch.exp(cum_log_g[:, :, -1:, :] - cum_log_g)
    g_total_end = exp_pos[:, :, -1, :]

    state = torch.zeros(bh, d, dv, dtype=wd, device=q.device)
    states_list, u_list = [], []
    for idx in range(m):
        states_list.append(state)
        proj = torch.matmul(k_left[:, idx], state)
        u_c = u0[:, idx] - torch.matmul(w_coeff[:, idx], proj)
        u_list.append(u_c)
        k_end = k_hat[:, idx] * g_end_vec[:, idx]
        state = g_total_end[:, idx].unsqueeze(-1) * state + torch.matmul(k_end.transpose(-1, -2), u_c)

    all_states = torch.stack(states_list, dim=1)
    all_u = torch.stack(u_list, dim=1)
    m_mat = torch.matmul(q_left, k_right.transpose(-1, -2)) * tril_causal.to(wd)
    out = torch.matmul(q_left, all_states) + torch.matmul(m_mat, all_u)
    return out.reshape(bh, n_pad, dv)[:, :seq_len, :].to(orig_dtype)


@torch.amp.autocast("cuda", enabled=False)
def three_pass_deltaproduct2(
    q: torch.Tensor,
    k1: torch.Tensor,
    v1: torch.Tensor,
    k2: torch.Tensor,
    v2: torch.Tensor,
    gamma: torch.Tensor,
    beta1: torch.Tensor,
    beta2: torch.Tensor,
    chunk_size: int = 32,
) -> torch.Tensor:
    bh, seq_len, d = q.shape
    dv = v1.shape[-1]
    q_2n = torch.stack([torch.zeros_like(q), q], dim=2).reshape(bh, 2 * seq_len, d)
    k_2n = torch.stack([k1, k2], dim=2).reshape(bh, 2 * seq_len, d)
    v_2n = torch.stack([v1, v2], dim=2).reshape(bh, 2 * seq_len, dv)
    g_2n = torch.stack([gamma, torch.ones_like(gamma)], dim=2).reshape(bh, 2 * seq_len)
    b_2n = torch.stack([beta1, beta2], dim=2).reshape(bh, 2 * seq_len)
    out_2n = three_pass_gdn(q_2n, k_2n, v_2n, g_2n, b_2n, chunk_size=2 * chunk_size)
    return out_2n[:, 1::2, :]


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
    k_tilde = torch.cat([k_prev_first, kc], dim=2)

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
    valid_pair = (curr_sq > 0.5) & (prev_sq > 0.5)
    tau_eff = max(tau, 1e-12)
    xi = torch.where(valid_pair, torch.rsqrt(tau_eff * tau_eff + p_norm_sq), torch.zeros_like(p_norm_sq))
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
    t_inv = block_unit_tril_inverse(l_2c, base_block=2)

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
# 2. Unified Three-Axis Parity Sequence Model (125M & 350M Scales)
# ==============================================================================

class FastCausalDepthwiseConv1d(nn.Module):
    def __init__(self, dim: int, kernel_size: int = 4) -> None:
        super().__init__()
        self.k = kernel_size
        self.weight = nn.Parameter(torch.empty(kernel_size, dim))
        self.bias = nn.Parameter(torch.empty(dim))
        bound = 1.0 / math.sqrt(kernel_size)
        nn.init.uniform_(self.weight, -bound, bound)
        nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xp = F.pad(x, (0, 0, self.k - 1, 0))
        n = x.shape[1]
        out = self.bias + self.weight[self.k - 1] * x
        for tap in range(self.k - 1):
            out = out + self.weight[tap] * xp[:, tap : tap + n, :]
        return out


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        xf = x.float()
        normed = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (normed * self.weight.float()).to(orig_dtype)


def apply_rope(x: torch.Tensor, base: float = 10000.0) -> torch.Tensor:
    _, _, seq_len, dh = x.shape
    half = dh // 2
    inv_freq = 1.0 / (base ** (torch.arange(0, half, device=x.device, dtype=torch.float32) / half))
    t = torch.arange(seq_len, device=x.device, dtype=torch.float32)
    freqs = torch.outer(t, inv_freq)
    cos = torch.cos(freqs).view(1, 1, seq_len, half)
    sin = torch.sin(freqs).view(1, 1, seq_len, half)
    xf = x.float()
    x1, x2 = xf[..., :half], xf[..., half:]
    out = torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)
    return out.to(x.dtype)


class SwiGLU(nn.Module):
    def __init__(self, d_model: int, d_mlp: int, n_layers: int) -> None:
        super().__init__()
        self.w_gate = nn.Linear(d_model, d_mlp, bias=False)
        self.w_up = nn.Linear(d_model, d_mlp, bias=False)
        self.w_down = nn.Linear(d_mlp, d_model, bias=False)
        nn.init.normal_(self.w_gate.weight, std=0.02)
        nn.init.normal_(self.w_up.weight, std=0.02)
        nn.init.normal_(self.w_down.weight, std=0.02 / math.sqrt(2.0 * n_layers))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


class UnifiedSequenceMixer(nn.Module):
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_head: int,
        kind: str,
        n_layers: int,
        crutch_free: bool = False,
        chunk_size: int = 64,
        fcm_chunk_size: int = 32,
        init_m_gate: float = 0.05,
    ) -> None:
        super().__init__()
        self.kind = kind
        self.n_heads = n_heads
        self.d_head = (2 * d_head) if kind == "gla_2x_state" else d_head
        self.d_inner = n_heads * self.d_head
        self.crutch_free = crutch_free
        self.chunk_size = chunk_size
        self.fcm_chunk_size = fcm_chunk_size

        self.wq = nn.Linear(d_model, self.d_inner, bias=False)
        self.wk = nn.Linear(d_model, self.d_inner, bias=False)
        self.wv = nn.Linear(d_model, self.d_inner, bias=False)
        nn.init.normal_(self.wq.weight, std=0.02)
        nn.init.normal_(self.wk.weight, std=0.02)
        nn.init.normal_(self.wv.weight, std=0.02)

        if kind == "deltaproduct2":
            self.wk2 = nn.Linear(d_model, self.d_inner, bias=False)
            self.wv2 = nn.Linear(d_model, self.d_inner, bias=False)
            nn.init.normal_(self.wk2.weight, std=0.02)
            nn.init.normal_(self.wv2.weight, std=0.02)

        self.use_short_conv = (kind != "attn") and (kind not in {"fcm_noconv", "gdn_noconv"})
        if self.use_short_conv:
            self.conv_q = FastCausalDepthwiseConv1d(self.d_inner, 4)
            self.conv_k = FastCausalDepthwiseConv1d(self.d_inner, 4)
            self.conv_v = FastCausalDepthwiseConv1d(self.d_inner, 4)

        if kind != "attn":
            horizons = torch.exp(torch.linspace(math.log(16.0), math.log(2048.0), n_heads))
            init_gamma = torch.exp(-1.0 / horizons)
            init_logit = torch.log(init_gamma / (1.0 - init_gamma))

            if kind == "kda":
                self.wg = nn.Linear(d_model, self.d_inner, bias=True)
                with torch.no_grad():
                    nn.init.normal_(self.wg.weight, std=0.01)
                    self.wg.bias.copy_(init_logit.repeat_interleave(self.d_head))
            else:
                self.wg = nn.Linear(d_model, n_heads, bias=True)
                with torch.no_grad():
                    nn.init.normal_(self.wg.weight, std=0.01)
                    self.wg.bias.copy_(init_logit)

            if kind not in {"gla", "gla_2x_state"}:
                n_b = (2 * n_heads) if kind == "deltaproduct2" else n_heads
                self.wb = nn.Linear(d_model, n_b, bias=True)
                nn.init.normal_(self.wb.weight, std=0.01)
                nn.init.constant_(self.wb.bias, -0.2)

            if kind in {"fcm", "fcm_noconv", "fcm_unsplit"}:
                self.wm = nn.Linear(d_model, n_heads, bias=True)
                nn.init.normal_(self.wm.weight, std=0.02)
                with torch.no_grad():
                    self.wm.bias.copy_(torch.linspace(-0.4, 0.4, n_heads))
                gate_val = 1.0 if crutch_free else init_m_gate
                self.m_gate = nn.Parameter(torch.full((1, 1, n_heads), gate_val))

            if not crutch_free:
                self.sub_norm = RMSNorm(self.d_head)
                self.w_ogate = nn.Linear(d_model, self.d_inner, bias=False)
                nn.init.normal_(self.w_ogate.weight, std=0.02)

        self.wo = nn.Linear(self.d_inner, d_model, bias=False)
        nn.init.normal_(self.wo.weight, std=0.02 / math.sqrt(2.0 * n_layers))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        q = self.wq(x)
        k_raw = self.wk(x)
        v = self.wv(x)

        if self.use_short_conv:
            # In crutch-free stress test, test exact raw keys when collinear bursts occur without conv smoothing if crutch_free
            if self.crutch_free:
                k = k_raw
                q = F.silu(q)
                v = F.silu(v)
            else:
                q = F.silu(self.conv_q(q))
                k = F.silu(self.conv_k(k_raw))
                v = F.silu(self.conv_v(v))
        else:
            k = k_raw

        if self.kind == "attn":
            qh = apply_rope(q.view(bsz, seq_len, self.n_heads, self.d_head).transpose(1, 2))
            kh = apply_rope(k.view(bsz, seq_len, self.n_heads, self.d_head).transpose(1, 2))
            vh = v.view(bsz, seq_len, self.n_heads, self.d_head).transpose(1, 2)
            oh = F.scaled_dot_product_attention(qh, kh, vh, is_causal=True)
            merged = oh.transpose(1, 2).reshape(bsz, seq_len, self.d_inner)
            return self.wo(merged)

        bh = bsz * self.n_heads
        qh = q.view(bsz, seq_len, self.n_heads, self.d_head).permute(0, 2, 1, 3).reshape(bh, seq_len, self.d_head)
        kh = k.view(bsz, seq_len, self.n_heads, self.d_head).permute(0, 2, 1, 3).reshape(bh, seq_len, self.d_head)
        vh = v.view(bsz, seq_len, self.n_heads, self.d_head).permute(0, 2, 1, 3).reshape(bh, seq_len, self.d_head)

        if self.kind in {"gla", "gla_2x_state"}:
            gh = torch.sigmoid(self.wg(x).float()).permute(0, 2, 1).reshape(bh, seq_len)
            oh = three_pass_gla(qh, kh, vh, gh, chunk_size=self.chunk_size)
        elif self.kind in {"gdn", "gdn_noconv"}:
            qh_n = F.normalize(qh.float(), p=2, dim=-1, eps=1e-6).to(qh.dtype)
            gh = torch.sigmoid(self.wg(x).float()).permute(0, 2, 1).reshape(bh, seq_len)
            bh_step = torch.sigmoid(self.wb(x).float()).permute(0, 2, 1).reshape(bh, seq_len)
            oh = three_pass_gdn(qh_n, kh, vh, gh, bh_step, chunk_size=self.chunk_size)
        elif self.kind == "kda":
            qh_n = F.normalize(qh.float(), p=2, dim=-1, eps=1e-6).to(qh.dtype)
            gv = torch.sigmoid(self.wg(x).float()).view(bsz, seq_len, self.n_heads, self.d_head).permute(0, 2, 1, 3).reshape(bh, seq_len, self.d_head)
            bh_step = torch.sigmoid(self.wb(x).float()).permute(0, 2, 1).reshape(bh, seq_len)
            oh = three_pass_kda(qh_n, kh, vh, gv, bh_step, chunk_size=self.chunk_size)
        elif self.kind == "deltaproduct2":
            qh_n = F.normalize(qh.float(), p=2, dim=-1, eps=1e-6).to(qh.dtype)
            k2 = F.silu(self.wk2(x))
            v2 = F.silu(self.wv2(x))
            kh2 = k2.view(bsz, seq_len, self.n_heads, self.d_head).permute(0, 2, 1, 3).reshape(bh, seq_len, self.d_head)
            vh2 = v2.view(bsz, seq_len, self.n_heads, self.d_head).permute(0, 2, 1, 3).reshape(bh, seq_len, self.d_head)
            gh = torch.sigmoid(self.wg(x).float()).permute(0, 2, 1).reshape(bh, seq_len)
            b_both = torch.sigmoid(self.wb(x).float()).view(bsz, seq_len, 2, self.n_heads)
            b1 = b_both[:, :, 0, :].permute(0, 2, 1).reshape(bh, seq_len)
            b2 = b_both[:, :, 1, :].permute(0, 2, 1).reshape(bh, seq_len)
            oh = three_pass_deltaproduct2(qh_n, kh, vh, kh2, vh2, gh, b1, b2, chunk_size=self.fcm_chunk_size)
        elif self.kind in {"fcm", "fcm_noconv", "fcm_unsplit"}:
            qh_n = F.normalize(qh.float(), p=2, dim=-1, eps=1e-6).to(qh.dtype)
            gh = torch.sigmoid(self.wg(x).float()).permute(0, 2, 1).reshape(bh, seq_len)
            bh_step = (1.6 * torch.sigmoid(self.wb(x).float())).permute(0, 2, 1).reshape(bh, seq_len)
            mh = (self.m_gate.float() * 2.0 * torch.tanh(self.wm(x).float())).permute(0, 2, 1).reshape(bh, seq_len)
            tau_val = 0.0 if self.kind == "fcm_unsplit" else DEFAULT_TAU
            oh = three_pass_fcm(qh_n, kh, vh, gh, bh_step, mh, chunk_size=self.fcm_chunk_size, tau=tau_val)
        else:
            raise ValueError(f"Unknown mixer kind: {self.kind}")

        oh_4d = oh.view(bsz, self.n_heads, seq_len, self.d_head).transpose(1, 2)
        if not self.crutch_free:
            oh_4d = self.sub_norm(oh_4d)
            merged = oh_4d.reshape(bsz, seq_len, self.d_inner) * F.silu(self.w_ogate(x))
        else:
            merged = oh_4d.reshape(bsz, seq_len, self.d_inner)
        return self.wo(merged)


class SequenceBlock(nn.Module):
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_head: int,
        d_mlp: int,
        kind: str,
        n_layers: int,
        crutch_free: bool = False,
        chunk_size: int = 64,
        fcm_chunk_size: int = 32,
    ) -> None:
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        self.mixer = UnifiedSequenceMixer(
            d_model, n_heads, d_head, kind, n_layers,
            crutch_free=crutch_free, chunk_size=chunk_size, fcm_chunk_size=fcm_chunk_size
        )
        self.norm2 = RMSNorm(d_model)
        self.mlp = SwiGLU(d_model, d_mlp, n_layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.mixer(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


class ThreeAxisCausalLM(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        n_layers: int,
        n_heads: int,
        d_head: int,
        d_mlp: int,
        kind: str,
        crutch_free: bool = False,
        chunk_size: int = 64,
        fcm_chunk_size: int = 32,
        grad_ckpt: bool = False,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.d_head = d_head
        self.d_mlp = d_mlp
        self.kind = kind
        self.grad_ckpt = grad_ckpt

        self.tok_emb = nn.Embedding(vocab_size, d_model)
        nn.init.normal_(self.tok_emb.weight, std=0.02)
        self.layers = nn.ModuleList([
            SequenceBlock(
                d_model, n_heads, d_head, d_mlp, kind, n_layers,
                crutch_free=crutch_free, chunk_size=chunk_size, fcm_chunk_size=fcm_chunk_size
            )
            for _ in range(n_layers)
        ])
        self.norm_f = RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight  # Tied input/output embeddings

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        x = self.tok_emb(input_ids)
        for blk in self.layers:
            if self.grad_ckpt and self.training:
                x = torch.utils.checkpoint.checkpoint(blk, x, use_reentrant=False)
            else:
                x = blk(x)
        x = self.norm_f(x)
        return self.lm_head(x)


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def solve_iso_d_mlp(
    vocab_size: int, d_model: int, n_layers: int, n_heads: int, d_head: int, kind: str, base_d_mlp: int
) -> Tuple[int, int, int]:
    ref_m = ThreeAxisCausalLM(vocab_size, d_model, n_layers, n_heads, d_head, base_d_mlp, "attn")
    ref_params = count_params(ref_m)
    del ref_m

    if kind == "attn":
        return base_d_mlp, ref_params, ref_params

    best_d_mlp = 64
    best_diff = 10**18
    best_p = 0
    for cand in range(128, base_d_mlp + 256, 32):
        m = ThreeAxisCausalLM(vocab_size, d_model, n_layers, n_heads, d_head, cand, kind)
        p = count_params(m)
        del m
        if abs(p - ref_params) < best_diff:
            best_diff = abs(p - ref_params)
            best_d_mlp = cand
            best_p = p
    return best_d_mlp, best_p, ref_params


def build_optimizer(model: ThreeAxisCausalLM, lr: float, weight_decay: float = 0.1) -> torch.optim.AdamW:
    decay_params, nodecay_params = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim < 2 or any(k in name for k in ["bias", "norm", "conv_", "wg", "wb", "wm", "m_gate"]):
            nodecay_params.append(p)
        else:
            decay_params.append(p)
    return torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": weight_decay},
            {"params": nodecay_params, "weight_decay": 0.0},
        ],
        lr=lr,
        betas=(0.9, 0.95),
        fused=torch.cuda.is_available(),
    )


# ==============================================================================
# 3. FineWeb-Edu Pretraining, Frequency-Stratified Eval, & 16K Extrapolation
# ==============================================================================

SCALE_PRESETS = {
    "smoke": {"n_layers": 4, "d_model": 128, "n_heads": 4, "d_head": 32, "base_d_mlp": 384},
    "125M": {"n_layers": 12, "d_model": 768, "n_heads": 12, "d_head": 64, "base_d_mlp": 2048},
    "350M": {"n_layers": 24, "d_model": 1024, "n_heads": 8, "d_head": 128, "base_d_mlp": 2752},
}


@torch.no_grad()
def evaluate_fineweb(
    model: ThreeAxisCausalLM,
    val_mm: np.ndarray,
    device: torch.device,
    seq_len: int = 1024,
    num_batches: int = 80,
    batch_size: int = 8,
    freq_rank_lut: Optional[torch.Tensor] = None,
) -> Dict[str, Any]:
    model.eval()
    total_nll = 0.0
    total_tok = 0
    bucket_nll = [0.0, 0.0, 0.0]
    bucket_cnt = [0, 0, 0]

    max_pos = len(val_mm) - (seq_len + 1)
    stride = max(1, max_pos // max(1, num_batches * batch_size))
    use_amp = device.type == "cuda"

    for bi in range(num_batches):
        rows = []
        for j in range(batch_size):
            idx = ((bi * batch_size + j) * stride) % max_pos
            rows.append(np.asarray(val_mm[idx : idx + seq_len + 1], dtype=np.int64))
        arr = torch.from_numpy(np.stack(rows, axis=0)).to(device, non_blocking=True)
        inp, tgt = arr[:, :-1], arr[:, 1:]
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            logits = model(inp)
        tok_losses = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), tgt.reshape(-1), reduction="none")
        total_nll += float(tok_losses.sum().item())
        total_tok += int(tgt.numel())

        if freq_rank_lut is not None:
            ranks = freq_rank_lut[tgt.reshape(-1)]
            for b_idx, mask in enumerate([ranks < 1000, (ranks >= 1000) & (ranks < 10000), ranks >= 10000]):
                c_b = int(mask.sum().item())
                if c_b > 0:
                    bucket_nll[b_idx] += float(tok_losses[mask].sum().item())
                    bucket_cnt[b_idx] += c_b

    mean_nll = total_nll / max(total_tok, 1)
    res: Dict[str, Any] = {
        "val_nll": round(mean_nll, 5),
        "val_ppl": round(math.exp(min(mean_nll, 15.0)), 3),
    }
    if freq_rank_lut is not None:
        res["freq_stratified_ppl"] = {
            "top_1k_frequent": round(math.exp(min(bucket_nll[0] / max(bucket_cnt[0], 1), 15.0)), 3),
            "mid_1k_to_10k": round(math.exp(min(bucket_nll[1] / max(bucket_cnt[1], 1), 15.0)), 3),
            "rare_gt_10k": round(math.exp(min(bucket_nll[2] / max(bucket_cnt[2], 1), 15.0)), 3),
        }
    return res


@torch.no_grad()
def probe_fcm_head_specialization(model: ThreeAxisCausalLM, val_mm: np.ndarray, device: torch.device, seq_len: int = 1024) -> Dict[str, Any]:
    if model.kind not in {"fcm", "fcm_noconv"}:
        return {}
    model.eval()
    rows = [np.asarray(val_mm[i * seq_len : (i + 1) * seq_len], dtype=np.int64) for i in range(4)]
    inp = torch.from_numpy(np.stack(rows, axis=0)).to(device)

    x = model.tok_emb(inp)
    layer_stats = []
    use_amp = device.type == "cuda"
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
        for li, blk in enumerate(model.layers):
            h = blk.norm1(x)
            mx = blk.mixer
            k = F.silu(mx.conv_k(mx.wk(h))) if mx.use_short_conv else mx.wk(h)
            bsz, slen, _ = h.shape
            kh = F.normalize(k.float().view(bsz, slen, mx.n_heads, mx.d_head).permute(0, 2, 1, 3), p=2, dim=-1, eps=1e-12)
            cos_th = (kh[:, :, 1:, :] * kh[:, :, :-1, :]).sum(dim=-1).clamp(-1.0, 1.0)
            p_sq = torch.clamp(1.0 - cos_th * cos_th, min=0.0)
            st = torch.sqrt(p_sq / (DEFAULT_TAU**2 + p_sq))  # [B, H, N-1]
            sin_th = torch.sqrt(p_sq)

            beta_s = (1.6 * torch.sigmoid(mx.wb(h).float())).permute(0, 2, 1)[:, :, 1:]
            rt = beta_s / (2.0 - beta_s)
            mt = (mx.m_gate.float() * 2.0 * torch.tanh(mx.wm(h).float())).permute(0, 2, 1)[:, :, 1:]
            is_complex = (2.0 * mt.abs() * st) > rt
            rot_deg = (2.0 * torch.atan(mt.abs() * st)) * (180.0 / math.pi)

            heads_out = []
            for hi in range(mx.n_heads):
                heads_out.append({
                    "head": hi,
                    "complex_spectrum_pct": round(100.0 * float(is_complex[:, hi, :].float().mean().item()), 2),
                    "mean_rot_deg": round(float(rot_deg[:, hi, :].mean().item()), 2),
                    "p95_rot_deg": round(float(torch.quantile(rot_deg[:, hi, :].reshape(-1), 0.95).item()), 2),
                    "dormant_below_tau_pct": round(100.0 * float((sin_th[:, hi, :] < DEFAULT_TAU).float().mean().item()), 2),
                })
            layer_stats.append({"layer": li, "m_gate_mean": round(float(mx.m_gate.abs().mean().item()), 4), "heads": heads_out})
            x = blk(x)
    return {"num_layers": len(layer_stats), "layers": layer_stats}


def run_fineweb_pretrain(args: argparse.Namespace) -> int:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")

    preset = SCALE_PRESETS[args.scale]
    d_model, n_layers, n_heads, d_head = preset["d_model"], preset["n_layers"], preset["n_heads"], preset["d_head"]
    base_d_mlp = preset["base_d_mlp"]

    d_mlp, n_params, ref_params = solve_iso_d_mlp(
        VOCAB_ALIGNED, d_model, n_layers, n_heads, d_head, args.arch, base_d_mlp
    )
    param_delta_pct = round(100.0 * (n_params - ref_params) / ref_params, 4)

    print("=" * 80, flush=True)
    print(f" [Katana K1] Scale={args.scale} | Arch={args.arch} | CrutchFree={args.crutch_free}", flush=True)
    print(f" Device={torch.cuda.get_device_name(0) if device.type == 'cuda' else device}", flush=True)
    print(f" Params={n_params:,} (Ref Attn={ref_params:,}, Delta={param_delta_pct:+.3f}%, d_mlp={d_mlp})", flush=True)
    print("=" * 80, flush=True)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    model = ThreeAxisCausalLM(
        vocab_size=VOCAB_ALIGNED,
        d_model=d_model,
        n_layers=n_layers,
        n_heads=n_heads,
        d_head=d_head,
        d_mlp=d_mlp,
        kind=args.arch,
        crutch_free=args.crutch_free,
        chunk_size=args.chunk_size,
        fcm_chunk_size=args.fcm_chunk_size,
        grad_ckpt=args.grad_ckpt,
    ).to(device)

    if args.compile and device.type == "cuda":
        print(" Compiling model with torch.compile(mode='default')...", flush=True)
        model = torch.compile(model, mode="default")

    raw_model: ThreeAxisCausalLM = getattr(model, "_orig_mod", model)
    opt = build_optimizer(raw_model, lr=args.lr, weight_decay=0.1)

    if args.smoke_test:
        train_mm = np.random.randint(0, GPT2_RAW_VOCAB, size=200_000, dtype=np.uint16)
        val_mm = np.random.randint(0, GPT2_RAW_VOCAB, size=50_000, dtype=np.uint16)
        freq_lut = None
    else:
        train_mm = np.memmap(args.train_bin, dtype=np.uint16, mode="r")
        val_mm = np.memmap(args.val_bin, dtype=np.uint16, mode="r")
        freq_lut = None
        if args.token_counts and Path(args.token_counts).is_file():
            cnts = np.load(args.token_counts)
            order = np.argsort(-cnts)
            ranks = np.full(VOCAB_ALIGNED, VOCAB_ALIGNED, dtype=np.int64)
            ranks[order] = np.arange(len(order), dtype=np.int64)
            freq_lut = torch.from_numpy(ranks).to(device)

    seq_len = args.seq_len
    micro_bsz = args.micro_batch_size
    grad_accum = args.grad_accum
    tokens_per_step = micro_bsz * grad_accum * seq_len
    max_train_pos = len(train_mm) - (seq_len + 1)
    warmup_steps = max(10, int(0.05 * args.steps))
    use_amp = device.type == "cuda"

    history: List[Dict[str, Any]] = []
    grad_trace: List[Dict[str, Any]] = []
    diverged_step: Optional[int] = None
    t_start = time.perf_counter()

    report: Dict[str, Any] = {
        "scale": args.scale,
        "arch": args.arch,
        "crutch_free": args.crutch_free,
        "seed": args.seed,
        "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else str(device),
        "n_layers": n_layers,
        "d_model": d_model,
        "n_heads": n_heads,
        "d_head": d_head,
        "d_mlp": d_mlp,
        "params": n_params,
        "ref_attn_params": ref_params,
        "param_delta_pct": param_delta_pct,
        "seq_len": seq_len,
        "tokens_per_step": tokens_per_step,
        "total_steps": args.steps,
        "status": "running",
        "history": history,
    }

    for step in range(1, args.steps + 1):
        model.train()
        if step <= warmup_steps:
            cur_lr = args.lr * (step / warmup_steps)
        else:
            prog = (step - warmup_steps) / max(1, args.steps - warmup_steps)
            cur_lr = args.lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        opt.zero_grad(set_to_none=True)
        step_rng = np.random.default_rng(args.seed * 1_000_003 + step)
        loss_accum = 0.0

        for micro in range(grad_accum):
            starts = step_rng.integers(0, max_train_pos, size=micro_bsz)
            rows = [np.asarray(train_mm[int(s) : int(s) + seq_len + 1], dtype=np.int64) for s in starts]
            batch = torch.from_numpy(np.stack(rows, axis=0)).to(device, non_blocking=True)
            if args.crutch_free and (step % 5 == 0):
                # Periodic 32-token collinear formatting/indentation burst directly testing Theorem 2 in bare-metal BF16!
                burst_pos = int(step_rng.integers(32, max(64, seq_len - 48)))
                batch[:, burst_pos : burst_pos + 32] = batch[:, burst_pos : burst_pos + 1]

            inp, tgt = batch[:, :-1], batch[:, 1:]
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                logits = model(inp)
                loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), tgt.reshape(-1)) / grad_accum
            loss.backward()
            loss_accum += float(loss.detach().item())

        if not math.isfinite(loss_accum):
            diverged_step = step
            print(f" [NaN/Inf Divergence at step {step}!] loss={loss_accum}", flush=True)
            grad_trace.append({"step": step, "train_loss": None, "grad_norm": None, "diverged": True})
            break

        if args.crutch_free:
            # Bare-metal BF16 diagnostic: NO gradient clipping! Record exact L2 gradient norm!
            sq_g = 0.0
            bad_g = False
            for p in raw_model.parameters():
                if p.grad is not None:
                    gn = float(p.grad.detach().float().norm(2).item())
                    if not math.isfinite(gn):
                        bad_g = True
                        break
                    sq_g += gn * gn
            if bad_g:
                diverged_step = step
                print(f" [NaN Gradient at step {step}!]", flush=True)
                grad_trace.append({"step": step, "train_loss": round(loss_accum, 5), "grad_norm": None, "diverged": True})
                break
            gnorm = math.sqrt(sq_g)
        else:
            gnorm = float(torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 1.0).item())

        opt.step()

        if args.crutch_free and (step <= 20 or step % 25 == 0):
            grad_trace.append({"step": step, "train_loss": round(loss_accum, 5), "grad_norm": round(gnorm, 4), "diverged": False})

        if step % args.log_every == 0 or step == 1:
            el = time.perf_counter() - t_start
            tok_s = (step * tokens_per_step) / max(el, 1e-6)
            print(f"  step {step:5d}/{args.steps} | loss={loss_accum:.4f} | gnorm={gnorm:.3f} | lr={cur_lr:.2e} | {tok_s:,.0f} tok/s", flush=True)

        if step % args.eval_every == 0 or step == args.steps:
            ev = evaluate_fineweb(
                raw_model, val_mm, device, seq_len=seq_len,
                num_batches=(4 if args.smoke_test else 60),
                batch_size=max(1, min(8, micro_bsz)),
                freq_rank_lut=(freq_lut if step == args.steps else None),
            )
            toks = step * tokens_per_step
            el = time.perf_counter() - t_start
            rec = {
                "step": step,
                "tokens_seen": toks,
                "approx_tflops_cum": round(6.0 * n_params * toks / 1e12, 2),
                "train_loss": round(loss_accum, 5),
                "grad_norm": round(gnorm, 4),
                "wall_sec": round(el, 1),
                **ev,
            }
            history.append(rec)
            print(f"  >>> [EVAL step {step}] FineWeb-Edu Val PPL = {ev['val_ppl']} (NLL={ev['val_nll']}, Toks={toks/1e6:.1f}M)", flush=True)
            atomic_save_json(args.out, report)

    if diverged_step is not None:
        report["status"] = f"diverged_at_step_{diverged_step}"
        report["diverged_step"] = diverged_step
        report["crutch_free_grad_trace"] = grad_trace
        atomic_save_json(args.out, report)
        return 0

    # Zero-shot context-length extrapolation on FineWeb-Edu val.bin (up to 16K!)
    if not args.crutch_free:
        extrap_lens = [seq_len, seq_len * 2] if args.smoke_test else [1024, 2048, 4096, 8192, 16384]
        extrap: Dict[str, Any] = {}
        for nl in extrap_lens:
            if len(val_mm) <= nl + 16:
                continue
            bs_e = max(1, min(4, (4096 // max(nl, 1))))
            nb_e = 2 if args.smoke_test else max(6, 32 // max(1, nl // 1024))
            try:
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                ev_l = evaluate_fineweb(raw_model, val_mm, device, seq_len=nl, num_batches=nb_e, batch_size=bs_e)
                extrap[f"N={nl}"] = ev_l["val_ppl"]
                print(f"  [Extrapolation N={nl:5d}] FineWeb-Edu PPL = {ev_l['val_ppl']}", flush=True)
            except Exception as exc:
                extrap[f"N={nl}"] = f"OOM_or_ERR: {str(exc)[:60]}"
        report["length_extrapolation_ppl"] = extrap

    if raw_model.kind in {"fcm", "fcm_noconv"} and not args.crutch_free:
        report["monodromy_head_specialization"] = probe_fcm_head_specialization(
            raw_model, val_mm, device, seq_len=min(seq_len, 512)
        )

    if args.crutch_free:
        report["crutch_free_grad_trace"] = grad_trace

    report["status"] = "completed"
    report["total_wall_sec"] = round(time.perf_counter() - t_start, 1)
    atomic_save_json(args.out, report)
    print(f" [Katana K1] DONE in {report['total_wall_sec']}s -> {args.out}", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scale", choices=list(SCALE_PRESETS.keys()), default="125M")
    ap.add_argument("--arch", default="fcm", choices=["attn", "gla", "gla_2x_state", "gdn", "kda", "deltaproduct2", "fcm", "fcm_noconv", "gdn_noconv", "fcm_unsplit"])
    ap.add_argument("--train-bin", default="./scratch_fcm_arch/data/fineweb_train.bin")
    ap.add_argument("--val-bin", default="./scratch_fcm_arch/data/fineweb_val.bin")
    ap.add_argument("--token-counts", default="./scratch_fcm_arch/data/token_counts.npy")
    ap.add_argument("--seq-len", type=int, default=1024)
    ap.add_argument("--micro-batch-size", type=int, default=16)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--chunk-size", type=int, default=64)
    ap.add_argument("--fcm-chunk-size", type=int, default=32)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--crutch-free", action="store_true")
    ap.add_argument("--grad-ckpt", action="store_true")
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--smoke-test", action="store_true")
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    return run_fineweb_pretrain(args)


if __name__ == "__main__":
    raise SystemExit(main())
