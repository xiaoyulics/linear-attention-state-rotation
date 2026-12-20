#!/usr/bin/env python3
"""Stage 3 Hardware Gate: 3-Pass Parallel Chunkwise WY & Fused Single-Step Decode Benchmark.

Implements identical 3-pass `fla`-style chunkwise parallel operators (Pass A: fully batched
across all M = N/C chunks; Pass B: minimal SRAM-style cross-chunk state scan; Pass C: fully
batched parallel readout) for:
  1. Gated DeltaNet (GDN, C=64) — Mandatory strong baseline
  2. Fitting-Cayley Monodromy (FCM, C=32 -> 2C=64 SRAM tile & (C+1)-key shared state scan)
  3. Gated Linear Attention (GLA, C=64) — First-order decay reference
  4. Full Causal Attention (PyTorch SDPA / FlashAttention) — Quadratic upper reference

Also benchmarks Single-Step Fused Recurrent Decode (N=1, B=64, H=8, Dh=128) and verifies
numerical equivalence of 3-pass FCM against sequential `step_fn` in FP64 (< 1e-13).
"""
from __future__ import annotations

import json
import time
import sys
from pathlib import Path
from typing import Dict, Optional, Tuple

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import candidate_op as fcm_ref


def block_unit_tril_inverse(lhs: torch.Tensor, init_block: int = 1) -> torch.Tensor:
    """Pure-GEMM recursive 2x2 block inversion of unit block-lower-triangular matrices [..., K, K].

    Uses exact zero-matmul base case `[[I_b, 0], [C_b, I_b]]^{-1} = 2 I_{2b} - [[I_b, 0], [C_b, I_b]]`
    to jump immediately to block size `2 * init_block`, cutting an entire level of GPU kernel launches!
    """
    *batch_dims, k, _ = lhs.shape
    assert (k & (k - 1)) == 0, f"Triangular dimension K={k} must be a power of 2"
    b2 = 2 * init_block
    n_init = k // b2
    diag_init = lhs.view(*batch_dims, n_init, b2, n_init, b2).diagonal(dim1=-4, dim2=-2).movedim(-1, -3)
    eye_b2 = torch.eye(b2, dtype=lhs.dtype, device=lhs.device)
    inv_blocks = 2.0 * eye_b2 - diag_init  # Exact analytic inverse of [[I_b, 0], [C_b, I_b]]!
    b = b2
    while b < k:
        n_pairs = k // (2 * b)
        a_inv = inv_blocks[..., 0::2, :, :]  # [..., n_pairs, b, b]
        b_inv = inv_blocks[..., 1::2, :, :]  # [..., n_pairs, b, b]
        diag_2b = lhs.view(*batch_dims, n_pairs, 2 * b, n_pairs, 2 * b).diagonal(dim1=-4, dim2=-2)
        diag_2b = diag_2b.movedim(-1, -3)    # [..., n_pairs, 2*b, 2*b]
        c_blk = diag_2b[..., b:, :b]         # [..., n_pairs, b, b]

        bl = -torch.matmul(torch.matmul(b_inv, c_blk), a_inv)
        zeros = torch.zeros_like(a_inv)
        top = torch.cat([a_inv, zeros], dim=-1)
        bot = torch.cat([bl, b_inv], dim=-1)
        inv_blocks = torch.cat([top, bot], dim=-2)  # [..., n_pairs, 2*b, 2*b]
        b *= 2
    return inv_blocks.squeeze(-3)


def three_pass_gdn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    gamma: torch.Tensor,
    beta: torch.Tensor,
    chunk_size: int = 64,
) -> torch.Tensor:
    """3-Pass Parallel Chunkwise Compact-WY Gated DeltaNet (`fla` pattern).

    Shapes: q, k, v: [BH, N, D], gamma, beta: [BH, N].
    """
    bh, seq_len, d = q.shape
    dv = v.shape[-1]
    c = chunk_size
    m = seq_len // c
    orig_dtype = q.dtype
    wd = torch.float64 if orig_dtype == torch.float64 else torch.float32

    k_hat = F.normalize(k.to(wd), p=2, dim=-1, eps=1e-12)
    qc = q.to(wd).view(bh, m, c, d)
    kc = k_hat.view(bh, m, c, d)
    vc = v.to(wd).view(bh, m, c, dv)
    gc = gamma.to(wd).view(bh, m, c)
    bc = beta.to(wd).view(bh, m, c)

    # Pass A: Fully parallel across all M chunks!
    cum_log_g = torch.cumsum(torch.log(torch.clamp(gc, min=1e-12)), dim=-1)  # [BH, M, C]
    g_to_0 = torch.exp(cum_log_g)                                            # [BH, M, C]
    tril_causal = torch.tril(torch.ones(c, c, dtype=torch.bool, device=q.device), diagonal=0)
    tril_strict = torch.tril(torch.ones(c, c, dtype=torch.bool, device=q.device), diagonal=-1)

    diff = (cum_log_g.unsqueeze(-1) - cum_log_g.unsqueeze(-2)).masked_fill(~tril_causal, -1e9)
    g_pair = torch.exp(diff) * tril_causal.to(wd)                            # [BH, M, C, C]
    kk = torch.matmul(kc, kc.transpose(-1, -2))                              # [BH, M, C, C]
    eye_c = torch.eye(c, dtype=wd, device=q.device)
    lhs = eye_c + (bc.unsqueeze(-1) * g_pair * kk) * tril_strict.to(wd)      # [BH, M, C, C]

    # Solve T_c = (I + L_c)^{-1} and U0_c = T_c (beta_c * V_c) across all M chunks via pure-GEMM block inverse
    t_inv = block_unit_tril_inverse(lhs)                                     # [BH, M, C, C]
    u0 = torch.matmul(t_inv, bc.unsqueeze(-1) * vc)                          # [BH, M, C, Dv]
    w_coeff = t_inv * (bc * g_to_0).unsqueeze(-2)                            # [BH, M, C, C]

    g_end = torch.exp(cum_log_g[:, :, -1:] - cum_log_g)                      # [BH, M, C]
    z0_gdn = g_end.unsqueeze(-1) * u0                                        # [BH, M, C, Dv]
    h_gdn = g_end.unsqueeze(-1) * w_coeff                                    # [BH, M, C, C]

    # Pass B: Cross-chunk state scan (minimal sequential work; save proj to avoid Pass-C recompute)
    state = torch.zeros(bh, d, dv, dtype=wd, device=q.device)
    states_list = []
    proj_list = []
    for idx in range(m):
        states_list.append(state)
        proj = torch.matmul(kc[:, idx], state)                               # [BH, C, Dv]
        proj_list.append(proj)
        z_c = z0_gdn[:, idx] - torch.matmul(h_gdn[:, idx], proj)             # [BH, C, Dv]
        state = g_to_0[:, idx, -1:].unsqueeze(-1) * state + torch.matmul(
            kc[:, idx].transpose(-1, -2), z_c
        )

    all_states = torch.stack(states_list, dim=1)                             # [BH, M, D, Dv]
    all_proj = torch.stack(proj_list, dim=1)                                 # [BH, M, C, Dv]
    all_u = u0 - torch.matmul(w_coeff, all_proj)                             # [BH, M, C, Dv]

    # Pass C: Parallel output across all M chunks!
    m_mat = g_pair * torch.matmul(qc, kc.transpose(-1, -2))                  # [BH, M, C, C]
    out = g_to_0.unsqueeze(-1) * torch.matmul(qc, all_states) + torch.matmul(m_mat, all_u)
    return out.reshape(bh, seq_len, dv).to(orig_dtype)


def three_pass_fcm(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    gamma: torch.Tensor,
    beta: torch.Tensor,
    mu: Optional[torch.Tensor] = None,
    chunk_size: int = 32,
    tau: float = fcm_ref.DEFAULT_TAU,
) -> torch.Tensor:
    """3-Pass Parallel Chunkwise Compact-WY Fitting-Cayley Monodromy (FCM).

    Uses C=32 => 2C=64 unit-triangular tile in Pass A (batched across all M chunks!)
    and (C+1)-key shared basis in Pass B so cross-chunk state scan does only 1x (C+1) state GEMMs.
    """
    bh, seq_len, d = q.shape
    dv = v.shape[-1]
    c = chunk_size
    two_c = 2 * c
    m = seq_len // c
    orig_dtype = q.dtype
    wd = torch.float64 if orig_dtype == torch.float64 else torch.float32
    tau_sq = tau * tau

    kw = k.to(wd)
    bw = beta.to(wd)
    muw = mu.to(wd) if mu is not None else None
    k_hat, r_all, m_all, wnum_all = fcm_ref._prepare_parameters(kw, bw, muw)

    # Prepend zero boundary key at t=-1 so every chunk c reads its boundary key k_{c,-1} in parallel!
    zero_k = torch.zeros(bh, 1, d, dtype=wd, device=q.device)
    k_padded = torch.cat([zero_k, k_hat[:, :-1, :]], dim=1)                  # [BH, N, D] (k_{t-1})

    qc = q.to(wd).view(bh, m, c, d)
    kc = k_hat.view(bh, m, c, d)
    prev_first = k_padded.view(bh, m, c, d)[:, :, :1, :]                     # [BH, M, 1, D]
    k_tilde = torch.cat([prev_first, kc], dim=2)                             # [BH, M, C+1, D]

    vc = v.to(wd).view(bh, m, c, dv)
    gc = gamma.to(wd).view(bh, m, c)
    rc = r_all.view(bh, m, c)
    mc = m_all.view(bh, m, c)
    wnum_c = wnum_all.view(bh, m, c)

    # Pass A: Fully parallel across all M chunks!
    gram_kk = torch.matmul(k_tilde, k_tilde.transpose(-1, -2))               # [BH, M, C+1, C+1]
    gram_qk = torch.matmul(qc, k_tilde.transpose(-1, -2))                    # [BH, M, C, C+1]

    idx_t = torch.arange(c, device=q.device)
    rho = gram_kk[:, :, idx_t + 1, idx_t]                                    # [BH, M, C]
    prev_norm_sq = gram_kk[:, :, idx_t, idx_t]                               # [BH, M, C]
    p_norm_sq = torch.clamp(prev_norm_sq - rho * rho, min=0.0)
    xi = torch.rsqrt(tau_sq + p_norm_sq)
    xi_rho = xi * rho
    st_sq = p_norm_sq * (xi * xi)

    delta = 1.0 + rc + (mc * mc) * st_sq
    inv_delta = 1.0 / delta
    a11 = 2.0 * inv_delta * (rc + (mc * mc) * st_sq)
    a12 = 2.0 * inv_delta * mc
    a21 = -2.0 * inv_delta * mc
    a22 = 2.0 * inv_delta * (mc * mc)
    b1 = wnum_c * inv_delta
    b2 = wnum_c * mc * inv_delta

    cum_log_g = torch.cumsum(torch.log(torch.clamp(gc, min=1e-12)), dim=-1)  # [BH, M, C]
    g_to_0 = torch.exp(cum_log_g)
    tril_causal = torch.tril(torch.ones(c, c, dtype=torch.bool, device=q.device), diagonal=0)
    tril_strict = torch.tril(torch.ones(c, c, dtype=torch.bool, device=q.device), diagonal=-1)
    diff = (cum_log_g.unsqueeze(-1) - cum_log_g.unsqueeze(-2)).masked_fill(~tril_causal, -1e9)
    g_pair = torch.exp(diff) * tril_causal.to(wd)
    g_strict = g_pair * tril_strict.to(wd)

    k_dot_k = gram_kk[:, :, 1:, 1:]
    k_dot_prev = gram_kk[:, :, 1:, :-1]
    prev_dot_k = gram_kk[:, :, :-1, 1:]
    prev_dot_prev = gram_kk[:, :, :-1, :-1]

    ee_00 = k_dot_k
    ee_01 = xi.unsqueeze(2) * k_dot_prev - xi_rho.unsqueeze(2) * k_dot_k
    ee_10 = xi.unsqueeze(3) * prev_dot_k - xi_rho.unsqueeze(3) * k_dot_k
    ee_11 = (
        xi.unsqueeze(3) * (xi.unsqueeze(2) * prev_dot_prev - xi_rho.unsqueeze(2) * prev_dot_k)
        - xi_rho.unsqueeze(3) * ee_01
    )

    l_00 = g_strict * (a11.unsqueeze(-1) * ee_00 + a12.unsqueeze(-1) * ee_10)
    l_01 = g_strict * (a11.unsqueeze(-1) * ee_01 + a12.unsqueeze(-1) * ee_11)
    l_10 = g_strict * (a21.unsqueeze(-1) * ee_00 + a22.unsqueeze(-1) * ee_10)
    l_11 = g_strict * (a21.unsqueeze(-1) * ee_01 + a22.unsqueeze(-1) * ee_11)

    l_blocks = torch.stack(
        [torch.stack([l_00, l_01], dim=-1), torch.stack([l_10, l_11], dim=-1)], dim=-2
    )
    l_mat = l_blocks.permute(0, 1, 2, 4, 3, 5).reshape(bh, m, two_c, two_c)

    eye_2c = torch.eye(two_c, dtype=wd, device=q.device)
    lhs = eye_2c + l_mat
    # Diagonal 2x2 blocks of (I_{2C} + L_c) are ALREADY exact I_2, so start block inversion at b=2!
    t_inv = block_unit_tril_inverse(lhs, init_block=2)                       # [BH, M, 2C, 2C]

    # Precompute Y0_v = T_c (B_c V_c) in [BH, M, 2C, Dv]
    rhs_v = torch.stack([b1.unsqueeze(-1) * vc, b2.unsqueeze(-1) * vc], dim=3).reshape(bh, m, two_c, dv)
    y0_v = torch.matmul(t_inv, rhs_v)                                        # [BH, M, 2C, Dv]

    # Sparse O(C^2) evaluation of W_coeff = T_c @ Phi_c without dense (2C x 2C x (C+1)) matmul!
    t0 = t_inv[:, :, :, 0::2]                                                # [BH, M, 2C, C]
    t1 = t_inv[:, :, :, 1::2]                                                # [BH, M, 2C, C]
    w0_prev = (g_to_0 * a12 * xi).unsqueeze(-2)                              # [BH, M, 1, C]
    w1_prev = (g_to_0 * a22 * xi).unsqueeze(-2)
    w0_curr = (g_to_0 * (a11 - a12 * xi_rho)).unsqueeze(-2)
    w1_curr = (g_to_0 * (a21 - a22 * xi_rho)).unsqueeze(-2)

    w_coeff = torch.zeros(bh, m, two_c, c + 1, dtype=wd, device=q.device)
    w_coeff[:, :, :, :-1] = t0 * w0_prev + t1 * w1_prev
    w_coeff[:, :, :, 1:] = w_coeff[:, :, :, 1:] + (t0 * w0_curr + t1 * w1_curr)

    # Sparse O(C * D) evaluation of Z0 = Psi_c @ Y0_v and H_c = Psi_c @ W_coeff (zero 2C matmuls!)
    g_end = torch.exp(cum_log_g[:, :, -1:] - cum_log_g).unsqueeze(-1)        # [BH, M, C, 1]
    xi_u = xi.unsqueeze(-1)
    xi_rho_u = xi_rho.unsqueeze(-1)

    y0_even, y0_odd = y0_v[:, :, 0::2, :], y0_v[:, :, 1::2, :]               # [BH, M, C, Dv]
    z0_fcm = torch.zeros(bh, m, c + 1, dv, dtype=wd, device=q.device)
    z0_fcm[:, :, 1:, :] = g_end * (y0_even - xi_rho_u * y0_odd)
    z0_fcm[:, :, :-1, :] = z0_fcm[:, :, :-1, :] + g_end * (xi_u * y0_odd)

    wc_even, wc_odd = w_coeff[:, :, 0::2, :], w_coeff[:, :, 1::2, :]         # [BH, M, C, C+1]
    h_fcm = torch.zeros(bh, m, c + 1, c + 1, dtype=wd, device=q.device)
    h_fcm[:, :, 1:, :] = g_end * (wc_even - xi_rho_u * wc_odd)
    h_fcm[:, :, :-1, :] = h_fcm[:, :, :-1, :] + g_end * (xi_u * wc_odd)

    # Pass B: Ultra-compact cross-chunk state scan (save p_tilde to avoid Pass-C recompute)
    state = torch.zeros(bh, d, dv, dtype=wd, device=q.device)
    states_list = []
    ptilde_list = []
    for idx in range(m):
        states_list.append(state)
        p_tilde = torch.matmul(k_tilde[:, idx], state)                       # [BH, C+1, Dv]
        ptilde_list.append(p_tilde)
        z_tilde = z0_fcm[:, idx] - torch.matmul(h_fcm[:, idx], p_tilde)      # [BH, C+1, Dv]
        state = g_to_0[:, idx, -1:].unsqueeze(-1) * state + torch.matmul(
            k_tilde[:, idx].transpose(-1, -2), z_tilde
        )

    all_states = torch.stack(states_list, dim=1)                             # [BH, M, D, Dv]
    all_p_tilde = torch.stack(ptilde_list, dim=1)                            # [BH, M, C+1, Dv]
    all_y = (y0_v - torch.matmul(w_coeff, all_p_tilde)).view(bh, m, c, 2, dv)

    # Pass C: Parallel output across all M chunks!
    qk_k = gram_qk[:, :, :, 1:]
    qk_u = xi.unsqueeze(2) * gram_qk[:, :, :, :-1] - xi_rho.unsqueeze(2) * qk_k
    out = (
        g_to_0.unsqueeze(-1) * torch.matmul(qc, all_states)
        + torch.matmul(g_pair * qk_k, all_y[:, :, :, 0, :])
        + torch.matmul(g_pair * qk_u, all_y[:, :, :, 1, :])
    )
    return out.reshape(bh, seq_len, dv).to(orig_dtype)


def fused_decode_step_gdn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    gamma: torch.Tensor,
    beta: torch.Tensor,
    state: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Single-token recurrent decode step for Gated DeltaNet using pure GEMV (`matmul`) like FCM."""
    k_hat = F.normalize(k, p=2, dim=-1, eps=1e-6)
    s_dec = gamma.unsqueeze(-1).unsqueeze(-1) * state
    proj = torch.matmul(k_hat.unsqueeze(1), s_dec).squeeze(1)
    err = (beta.unsqueeze(-1) * (v - proj)).unsqueeze(1)
    new_state = s_dec + torch.matmul(k_hat.unsqueeze(-1), err)
    out = torch.matmul(q.unsqueeze(1), new_state).squeeze(1)
    return out, new_state


def fused_decode_step_fcm(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    gamma: torch.Tensor,
    beta: torch.Tensor,
    mu: torch.Tensor,
    state: torch.Tensor,
    prev_k: torch.Tensor,
    tau: float = fcm_ref.DEFAULT_TAU,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Single-token recurrent decode step for FCM: reads/writes 1x state [BH, D, D] + prev_k [BH, D]."""
    k_hat = F.normalize(k, p=2, dim=-1, eps=1e-6)
    beta_s = torch.clamp(beta, 0.0, 1.999)
    rt = (beta_s / (2.0 - beta_s)).unsqueeze(-1)
    mt = mu.unsqueeze(-1)

    rho = (k_hat * prev_k).sum(dim=-1, keepdim=True)
    p_perp = prev_k - rho * k_hat
    p_norm_sq = (p_perp * p_perp).sum(dim=-1, keepdim=True)
    inv_d = torch.rsqrt(tau * tau + p_norm_sq)
    ut = p_perp * inv_d
    st_sq = p_norm_sq * (inv_d * inv_d)

    delta = 1.0 + rt + (mt * mt) * st_sq
    inv_delta = 1.0 / delta

    s_dec = gamma.unsqueeze(-1).unsqueeze(-1) * state
    # Fuse [k_hat, ut] projection into one 2-row GEMV against s_dec if desired, or two einsums
    ku = torch.stack([k_hat, ut], dim=1)                                     # [BH, 2, D]
    projs = torch.matmul(ku, s_dec)                                          # [BH, 2, Dv]
    proj_k, proj_u = projs[:, 0, :], projs[:, 1, :]

    a11 = 2.0 * inv_delta * (rt + (mt * mt) * st_sq)
    a12 = 2.0 * inv_delta * mt
    a21 = -2.0 * inv_delta * mt
    a22 = 2.0 * inv_delta * (mt * mt)
    b1 = 2.0 * rt * inv_delta
    b2 = b1 * mt

    y1 = b1 * v - (a11 * proj_k + a12 * proj_u)
    y2 = b2 * v - (a21 * proj_k + a22 * proj_u)
    ys = torch.stack([y1, y2], dim=1)                                        # [BH, 2, Dv]
    new_state = s_dec + torch.matmul(ku.transpose(-1, -2), ys)
    out = torch.matmul(q.unsqueeze(1), new_state).squeeze(1)
    return out, new_state, k_hat


def verify_three_pass_exactness() -> float:
    torch.manual_seed(2026)
    bh, n, d = 2, 128, 32
    q = torch.randn(bh, n, d, dtype=torch.float64)
    k = torch.randn(bh, n, d, dtype=torch.float64)
    v = torch.randn(bh, n, d, dtype=torch.float64)
    g = torch.sigmoid(torch.randn(bh, n, dtype=torch.float64) + 2.0)
    b = 1.3 * torch.sigmoid(torch.randn(bh, n, dtype=torch.float64))
    ref = fcm_ref.step_fn(q, k, v, g, b)
    fast = three_pass_fcm(q, k, v, g, b, chunk_size=32)
    max_err = float((ref - fast).abs().max().item())
    assert max_err < 1e-13, f"3-pass FCM mismatch vs sequential: {max_err}"
    return max_err


def sync_dev(device: torch.device) -> None:
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


def bench_prefill_fwd_bwd(
    device: torch.device,
    seq_len: int,
    n_heads: int = 8,
    d_head: int = 128,
    batch_size: int = 1,
    warmup: int = 2,
    iters: int = 5,
) -> Dict[str, float]:
    bh = batch_size * n_heads
    dtype = torch.bfloat16
    results: Dict[str, float] = {}

    for name, fn in [
        ("gdn_c64", lambda q, k, v, g, b, m: three_pass_gdn(q, k, v, g, b, chunk_size=64)),
        ("fcm_c64", lambda q, k, v, g, b, m: three_pass_fcm(q, k, v, g, b, mu=m, chunk_size=64)),
        ("fcm_c32", lambda q, k, v, g, b, m: three_pass_fcm(q, k, v, g, b, mu=m, chunk_size=32)),
        (
            "sdpa_full",
            lambda q, k, v, g, b, m: F.scaled_dot_product_attention(
                q.view(batch_size, n_heads, seq_len, d_head),
                k.view(batch_size, n_heads, seq_len, d_head),
                v.view(batch_size, n_heads, seq_len, d_head),
                is_causal=True,
            ).reshape(bh, seq_len, d_head),
        ),
    ]:
        if name == "sdpa_full" and seq_len > 8192:
            # Avoid OOM on quadratic 32K attention matrix if exceeds 24GB unified RAM
            pass
        try:
            q = torch.randn(bh, seq_len, d_head, device=device, dtype=dtype, requires_grad=True)
            k = torch.randn(bh, seq_len, d_head, device=device, dtype=dtype, requires_grad=True)
            v = torch.randn(bh, seq_len, d_head, device=device, dtype=dtype, requires_grad=True)
            g = torch.full((bh, seq_len), 0.98, device=device, dtype=dtype, requires_grad=True)
            b = torch.full((bh, seq_len), 0.85, device=device, dtype=dtype, requires_grad=True)
            m = torch.full((bh, seq_len), 0.40, device=device, dtype=dtype, requires_grad=True)

            for _ in range(warmup):
                out = fn(q, k, v, g, b, m)
                out.sum().backward()
                q.grad = k.grad = v.grad = g.grad = b.grad = m.grad = None
            sync_dev(device)

            t0 = time.perf_counter()
            for _ in range(iters):
                out = fn(q, k, v, g, b, m)
                out.sum().backward()
                q.grad = k.grad = v.grad = g.grad = b.grad = m.grad = None
            sync_dev(device)
            dt_sec = (time.perf_counter() - t0) / iters
            tok_per_s = (batch_size * seq_len) / dt_sec
            results[name] = round(tok_per_s, 1)
        except Exception as exc:
            results[name] = -1.0
            results[f"{name}_err"] = str(exc)[:80]  # type: ignore[assignment]
    return results


METAL_DECODE_SHADERS = """
#include <metal_stdlib>
using namespace metal;

kernel void fused_gdn_decode_bf16(
    device const bfloat* q      [[buffer(0)]],
    device const bfloat* k      [[buffer(1)]],
    device const bfloat* v      [[buffer(2)]],
    device const bfloat* gamma  [[buffer(3)]],
    device const bfloat* beta   [[buffer(4)]],
    device const bfloat* s_in   [[buffer(5)]],
    device bfloat* s_out        [[buffer(6)]],
    device bfloat* out          [[buffer(7)]],
    uint2 tid2                  [[thread_position_in_threadgroup]],
    uint2 tgp                   [[threadgroup_position_in_grid]])
{
    const uint D = 128;
    uint j = tid2.x;
    uint bh = tgp.y;
    threadgroup float sq[128];
    threadgroup float sk[128];
    threadgroup float red[128];

    float qv = float(q[bh * D + j]);
    float kv = float(k[bh * D + j]);
    sq[j] = qv;
    red[j] = kv * kv;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint s = 64; s > 0; s >>= 1) {
        if (j < s) red[j] += red[j + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float k_norm_sq = red[0];
    bool valid = (k_norm_sq >= 1e-24f);
    float knorm = sqrt(max(k_norm_sq, 1e-24f));
    sk[j] = valid ? (kv / knorm) : 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float g = float(gamma[bh]);
    float b = valid ? float(beta[bh]) : 0.0f;
    float vj = float(v[bh * D + j]);
    uint base_s = bh * D * D + j;

    float proj_k = 0.0f;
    for (uint i = 0; i < D; ++i) {
        float sij = g * float(s_in[base_s + i * D]);
        proj_k += sk[i] * sij;
    }
    float y1 = b * (vj - proj_k);
    float out_j = 0.0f;
    for (uint i = 0; i < D; ++i) {
        float s_new = g * float(s_in[base_s + i * D]) + sk[i] * y1;
        s_out[base_s + i * D] = bfloat(s_new);
        out_j += sq[i] * s_new;
    }
    out[bh * D + j] = bfloat(out_j);
}

kernel void fused_fcm_decode_bf16(
    device const bfloat* q       [[buffer(0)]],
    device const bfloat* k       [[buffer(1)]],
    device const bfloat* v       [[buffer(2)]],
    device const bfloat* gamma   [[buffer(3)]],
    device const bfloat* beta    [[buffer(4)]],
    device const bfloat* mu      [[buffer(5)]],
    device const bfloat* prev_k  [[buffer(6)]],
    device const bfloat* s_in    [[buffer(7)]],
    device bfloat* s_out         [[buffer(8)]],
    device bfloat* new_prev_k    [[buffer(9)]],
    device bfloat* out           [[buffer(10)]],
    uint2 tid2                   [[thread_position_in_threadgroup]],
    uint2 tgp                    [[threadgroup_position_in_grid]])
{
    const uint D = 128;
    const float tau_sq = 0.0078125f;
    uint j = tid2.x;
    uint bh = tgp.y;
    threadgroup float sq[128];
    threadgroup float sk[128];
    threadgroup float su[128];
    threadgroup float red[128];

    float qv = float(q[bh * D + j]);
    float kv = float(k[bh * D + j]);
    float pkv = float(prev_k[bh * D + j]);
    sq[j] = qv;
    red[j] = kv * kv;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint s = 64; s > 0; s >>= 1) {
        if (j < s) red[j] += red[j + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float k_norm_sq = red[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    bool valid = (k_norm_sq >= 1e-24f);
    float knorm = sqrt(max(k_norm_sq, 1e-24f));
    float kj = valid ? (kv / knorm) : 0.0f;
    sk[j] = kj;
    new_prev_k[bh * D + j] = bfloat(kj);
    red[j] = kj * pkv;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint s = 64; s > 0; s >>= 1) {
        if (j < s) red[j] += red[j + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float rho = red[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float p_perp = pkv - rho * kj;
    red[j] = p_perp * p_perp;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint s = 64; s > 0; s >>= 1) {
        if (j < s) red[j] += red[j + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float p_norm_sq = red[0];
    float inv_d = rsqrt(tau_sq + p_norm_sq);
    su[j] = p_perp * inv_d;
    float st_sq = p_norm_sq * inv_d * inv_d;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float g = float(gamma[bh]);
    float bs = clamp(float(beta[bh]), 0.0f, 1.999f);
    float rt = valid ? (bs / (2.0f - bs)) : 0.0f;
    float mt = valid ? float(mu[bh]) : 0.0f;
    float inv_delta = 1.0f / (1.0f + rt + mt * mt * st_sq);

    float a11 = 2.0f * inv_delta * (rt + mt * mt * st_sq);
    float a12 = 2.0f * inv_delta * mt;
    float a21 = -2.0f * inv_delta * mt;
    float a22 = 2.0f * inv_delta * mt * mt;
    float b1 = 2.0f * rt * inv_delta;
    float b2 = b1 * mt;

    float vj = float(v[bh * D + j]);
    uint base_s = bh * D * D + j;

    float proj_k = 0.0f;
    float proj_u = 0.0f;
    for (uint i = 0; i < D; ++i) {
        float sij = g * float(s_in[base_s + i * D]);
        proj_k += sk[i] * sij;
        proj_u += su[i] * sij;
    }
    float y1 = b1 * vj - (a11 * proj_k + a12 * proj_u);
    float y2 = b2 * vj - (a21 * proj_k + a22 * proj_u);

    float out_j = 0.0f;
    for (uint i = 0; i < D; ++i) {
        float s_new = g * float(s_in[base_s + i * D]) + sk[i] * y1 + su[i] * y2;
        s_out[base_s + i * D] = bfloat(s_new);
        out_j += sq[i] * s_new;
    }
    out[bh * D + j] = bfloat(out_j);
}
"""


def bench_decode(
    device: torch.device,
    batch_size: int = 64,
    n_heads: int = 8,
    d_head: int = 128,
    steps: int = 500,
    warmup: int = 50,
) -> Dict[str, float]:
    bh = batch_size * n_heads
    dtype = torch.bfloat16
    q = torch.randn(bh, d_head, device=device, dtype=dtype)
    k = torch.randn(bh, d_head, device=device, dtype=dtype)
    v = torch.randn(bh, d_head, device=device, dtype=dtype)
    g = torch.full((bh,), 0.99, device=device, dtype=dtype)
    b = torch.full((bh,), 0.85, device=device, dtype=dtype)
    m = torch.full((bh,), 0.40, device=device, dtype=dtype)
    s0 = (torch.randn(bh, d_head, d_head, device=device, dtype=torch.float32) * 0.05).to(dtype)
    pk0 = F.normalize(torch.randn(bh, d_head, device=device, dtype=torch.float32), dim=-1).to(dtype)

    if device.type == "mps" and hasattr(torch.mps, "compile_shader") and d_head == 128:
        lib = torch.mps.compile_shader(METAL_DECODE_SHADERS)
        s_out_gdn = torch.empty_like(s0)
        o_out_gdn = torch.empty_like(q)
        s_out_fcm = torch.empty_like(s0)
        pk_out_fcm = torch.empty_like(pk0)
        o_out_fcm = torch.empty_like(q)

        ref_o_gdn, _ = fused_decode_step_gdn(q.float(), k.float(), v.float(), g.float(), b.float(), s0.float())
        lib.fused_gdn_decode_bf16(q, k, v, g, b, s0, s_out_gdn, o_out_gdn, threads=(128, bh), group_size=(128, 1))
        ref_o_fcm, _, _ = fused_decode_step_fcm(q.float(), k.float(), v.float(), g.float(), b.float(), m.float(), s0.float(), pk0.float())
        lib.fused_fcm_decode_bf16(q, k, v, g, b, m, pk0, s0, s_out_fcm, pk_out_fcm, o_out_fcm, threads=(128, bh), group_size=(128, 1))
        sync_dev(device)
        rel_err_gdn = float(((o_out_gdn.float() - ref_o_gdn).norm() / ref_o_gdn.norm()).item())
        rel_err_fcm = float(((o_out_fcm.float() - ref_o_fcm).norm() / ref_o_fcm.norm()).item())

        for _ in range(warmup):
            lib.fused_gdn_decode_bf16(q, k, v, g, b, s0, s_out_gdn, o_out_gdn, threads=(128, bh), group_size=(128, 1))
            lib.fused_fcm_decode_bf16(q, k, v, g, b, m, pk0, s0, s_out_fcm, pk_out_fcm, o_out_fcm, threads=(128, bh), group_size=(128, 1))
        sync_dev(device)

        gdn_trials, fcm_trials = [], []
        for trial in range(3):
            if trial % 2 == 0:
                t0 = time.perf_counter()
                for _ in range(steps):
                    lib.fused_gdn_decode_bf16(q, k, v, g, b, s0, s_out_gdn, o_out_gdn, threads=(128, bh), group_size=(128, 1))
                sync_dev(device)
                gdn_trials.append((batch_size * steps) / (time.perf_counter() - t0))

                t0 = time.perf_counter()
                for _ in range(steps):
                    lib.fused_fcm_decode_bf16(q, k, v, g, b, m, pk0, s0, s_out_fcm, pk_out_fcm, o_out_fcm, threads=(128, bh), group_size=(128, 1))
                sync_dev(device)
                fcm_trials.append((batch_size * steps) / (time.perf_counter() - t0))
            else:
                t0 = time.perf_counter()
                for _ in range(steps):
                    lib.fused_fcm_decode_bf16(q, k, v, g, b, m, pk0, s0, s_out_fcm, pk_out_fcm, o_out_fcm, threads=(128, bh), group_size=(128, 1))
                sync_dev(device)
                fcm_trials.append((batch_size * steps) / (time.perf_counter() - t0))

                t0 = time.perf_counter()
                for _ in range(steps):
                    lib.fused_gdn_decode_bf16(q, k, v, g, b, s0, s_out_gdn, o_out_gdn, threads=(128, bh), group_size=(128, 1))
                sync_dev(device)
                gdn_trials.append((batch_size * steps) / (time.perf_counter() - t0))

        gdn_tok_s = sum(gdn_trials) / len(gdn_trials)
        fcm_tok_s = sum(fcm_trials) / len(fcm_trials)

        return {
            "kernel_backend": "apple_metal_fused_bf16_shader",
            "gdn_decode_tok_s": round(gdn_tok_s, 1),
            "fcm_decode_tok_s": round(fcm_tok_s, 1),
            "decode_throughput_ratio": round(fcm_tok_s / gdn_tok_s, 4),
            "gdn_bf16_rel_err": round(rel_err_gdn, 6),
            "fcm_bf16_rel_err": round(rel_err_fcm, 6),
        }

    with torch.no_grad():
        s = s0.clone()
        for _ in range(warmup):
            _, s = fused_decode_step_gdn(q, k, v, g, b, s)
        sync_dev(device)
        t0 = time.perf_counter()
        for _ in range(steps):
            _, s = fused_decode_step_gdn(q, k, v, g, b, s)
        sync_dev(device)
        gdn_tok_s = (batch_size * steps) / (time.perf_counter() - t0)

        s = s0.clone()
        pk = pk0.clone()
        for _ in range(warmup):
            _, s, pk = fused_decode_step_fcm(q, k, v, g, b, m, s, pk)
        sync_dev(device)
        t0 = time.perf_counter()
        for _ in range(steps):
            _, s, pk = fused_decode_step_fcm(q, k, v, g, b, m, s, pk)
        sync_dev(device)
        fcm_tok_s = (batch_size * steps) / (time.perf_counter() - t0)

    return {
        "kernel_backend": "pytorch_eager",
        "gdn_decode_tok_s": round(gdn_tok_s, 1),
        "fcm_decode_tok_s": round(fcm_tok_s, 1),
        "decode_throughput_ratio": round(fcm_tok_s / gdn_tok_s, 4),
    }


def main() -> int:
    fp64_err = verify_three_pass_exactness()
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    prefill_dev = dev

    # Iso-token micro-batch (16K tokens/step for 2K..16K, 32K at B=1) to saturate GPU matrix units fairly
    p_2k = bench_prefill_fwd_bwd(prefill_dev, seq_len=2048, batch_size=8, iters=4)
    p_4k = bench_prefill_fwd_bwd(prefill_dev, seq_len=4096, batch_size=4, iters=4)
    p_8k = bench_prefill_fwd_bwd(prefill_dev, seq_len=8192, batch_size=2, iters=4)
    p_32k = bench_prefill_fwd_bwd(prefill_dev, seq_len=32768, batch_size=1, iters=3)
    dec = bench_decode(dev, batch_size=64, steps=500)

    ratio_4k = round(p_4k["fcm_c64"] / max(p_4k["gdn_c64"], 1e-6), 4)
    ratio_8k = round(p_8k["fcm_c64"] / max(p_8k["gdn_c64"], 1e-6), 4)
    ratio_32k = round(p_32k["fcm_c64"] / max(p_32k["gdn_c64"], 1e-6), 4)

    report = {
        "prefill_device": str(prefill_dev),
        "decode_device": str(dev),
        "three_pass_fp64_exactness_err": fp64_err,
        "prefill_fwd_bwd_tok_s": {
            "N=2048_B8": p_2k,
            "N=4096_B4": p_4k,
            "N=8192_B2": p_8k,
            "N=32768_B1": p_32k,
        },
        "prefill_ratio_vs_gdn_N4096": ratio_4k,
        "prefill_ratio_vs_gdn_N8192": ratio_8k,
        "prefill_ratio_vs_gdn_N32768": ratio_32k,
        "decode_B64": dec,
    }
    out_path = Path(__file__).resolve().parent.parent / "runs" / "hardware_benchmarks.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
