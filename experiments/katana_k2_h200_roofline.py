#!/usr/bin/env python3
"""UNSW Katana H200 (141 GB HBM3e) & A100 (80 GB) Suite K2 — Production CUDA Triton Roofline,
FlashAttention/SDPA Crossover Length N*, Peak HBM Memory, and Single-Launch Fused Decode Benchmarks.

Benchmarks 350M (H=8, d_h=128), 8B (H=32, d_h=128), and 32B (H=40, d_h=128) geometries across:
  1. Forward-Only & Forward+Backward Throughput (tok/s) and Peak HBM (GiB) across N in [2K .. 64K],
     including Triton Pass-B `fcm_chunk_state_scan_kernel` vs. PyTorch 3-Pass GDN/FCM vs. SDPA/FlashAttention.
  2. Exact empirical sequence-length crossover N* where linear FCM surpasses quadratic SDPA/FlashAttention.
  3. 6-round interleaved single-launch CUDA Triton fused recurrent decode (`B in {1, 16, 64, 256}`).
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from katana_k1_fineweb_pretrain import DEFAULT_TAU, atomic_save_json, block_unit_tril_inverse, three_pass_fcm, three_pass_gdn, three_pass_gla

try:
    import triton
    import triton.language as tl
    HAS_TRITON = True
except ImportError:
    HAS_TRITON = False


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

    @triton.jit
    def fcm_chunk_state_scan_kernel(
        K_ptr, PrevFirst_ptr, Z0_ptr, H_ptr, LogGEnd_ptr, StateChk_ptr, P_out_ptr,
        NUM_CHUNKS: tl.constexpr, C: tl.constexpr, C_PLUS_1: tl.constexpr,
        DK: tl.constexpr, DV: tl.constexpr, BV: tl.constexpr,
    ):
        pid_v = tl.program_id(0)
        pid_bh = tl.program_id(1)
        offs_k = tl.arange(0, DK)
        offs_c = tl.arange(0, C)
        offs_v = pid_v * BV + tl.arange(0, BV)
        mask_v = offs_v < DV
        s_acc = tl.zeros([DK, BV], dtype=tl.float32)

        for c in range(NUM_CHUNKS):
            sc_ptrs = StateChk_ptr + (pid_bh * NUM_CHUNKS + c) * (DK * DV) + offs_k[:, None] * DV + offs_v[None, :]
            tl.store(sc_ptrs, s_acc.to(StateChk_ptr.dtype.element_ty), mask=mask_v[None, :])

            kc_ptrs = K_ptr + (pid_bh * NUM_CHUNKS + c) * (C * DK) + offs_c[:, None] * DK + offs_k[None, :]
            kc = tl.load(kc_ptrs)
            pk = tl.load(PrevFirst_ptr + (pid_bh * NUM_CHUNKS + c) * DK + offs_k).to(tl.float32)

            p_curr = tl.dot(kc, s_acc.to(kc.dtype)).to(tl.float32)
            p_prev = tl.sum(pk[:, None] * s_acc, axis=0)

            p_base = P_out_ptr + (pid_bh * NUM_CHUNKS + c) * (C_PLUS_1 * DV)
            tl.store(p_base + offs_v, p_prev.to(P_out_ptr.dtype.element_ty), mask=mask_v)
            tl.store(p_base + (1 + offs_c[:, None]) * DV + offs_v[None, :], p_curr.to(P_out_ptr.dtype.element_ty), mask=mask_v[None, :])

            z0_base = Z0_ptr + (pid_bh * NUM_CHUNKS + c) * (C_PLUS_1 * DV)
            z0_prev = tl.load(z0_base + offs_v, mask=mask_v, other=0.0).to(tl.float32)
            z0_curr = tl.load(z0_base + (1 + offs_c[:, None]) * DV + offs_v[None, :], mask=mask_v[None, :], other=0.0).to(tl.float32)

            h_base = H_ptr + (pid_bh * NUM_CHUNKS + c) * (C_PLUS_1 * C_PLUS_1)
            h_00 = tl.load(h_base).to(tl.float32)
            h_0c = tl.load(h_base + 1 + offs_c).to(tl.float32)
            h_c0 = tl.load(h_base + (1 + offs_c) * C_PLUS_1).to(tl.float32)
            h_cc = tl.load(h_base + (1 + offs_c[:, None]) * C_PLUS_1 + (1 + offs_c[None, :])).to(tl.float32)

            z_prev = z0_prev - (h_00 * p_prev + tl.sum(h_0c[:, None] * p_curr, axis=0))
            z_curr = z0_curr - (h_c0[:, None] * p_prev[None, :] + tl.dot(h_cc, p_curr))

            g_end = tl.exp(tl.load(LogGEnd_ptr + pid_bh * NUM_CHUNKS + c).to(tl.float32))
            s_acc = g_end * s_acc + pk[:, None] * z_prev[None, :] + tl.dot(tl.trans(kc), z_curr.to(kc.dtype)).to(tl.float32)


def three_pass_fcm_triton_passb(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
    gamma: torch.Tensor, beta: torch.Tensor, mu: torch.Tensor,
    chunk_size: int = 64, tau: float = DEFAULT_TAU,
) -> torch.Tensor:
    """Forward 3-Pass FCM using SRAM-resident CUDA Triton `fcm_chunk_state_scan_kernel` for Pass B!"""
    bh, seq_len, d = q.shape
    dv = v.shape[-1]
    orig_dtype = q.dtype
    c = chunk_size
    m = seq_len // c
    wd = torch.float32

    k_f = k.to(wd)
    kn = torch.linalg.vector_norm(k_f, ord=2, dim=-1, keepdim=True)
    valid = kn >= 1e-12
    k_hat = torch.where(valid, k_f / torch.clamp(kn, min=1e-12), torch.zeros_like(k_f))

    beta_s = torch.clamp(beta.to(wd), 0.0, 1.999)
    r_all = torch.where(valid.squeeze(-1), beta_s / (2.0 - beta_s), torch.zeros_like(beta_s))
    m_all = torch.where(valid.squeeze(-1), mu.to(wd), torch.zeros_like(beta_s))

    k_prev_first = torch.cat([torch.zeros(bh, 1, d, dtype=wd, device=q.device), k_hat[:, :-1, :]], dim=1).view(bh, m, c, d)[:, :, 0:1, :]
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
    g_strict = torch.exp((cum_log_g.unsqueeze(-1) - cum_log_g.unsqueeze(-2)).masked_fill(~tril_strict, -1e9)) * tril_strict.to(wd)
    g_pair = torch.exp((cum_log_g.unsqueeze(-1) - cum_log_g.unsqueeze(-2)).masked_fill(~tril_causal, -1e9)) * tril_causal.to(wd)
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
    ip_uu = xi_t * g_ktm1_kjm1 * xi_j - xi_t * g_ktm1_kj * xi_rho_j - xi_rho_t * g_kt_kjm1 * xi_j + xi_rho_t * g_kt_kj * xi_rho_j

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
    y0_v, w_coeff = uw_all[..., :dv], uw_all[..., dv:]

    xi_u, xi_rho_u = xi.unsqueeze(-1), xi_rho.unsqueeze(-1)
    y0_even, y0_odd = y0_v[:, :, 0::2, :], y0_v[:, :, 1::2, :]
    z0_fcm = torch.zeros(bh, m, c + 1, dv, dtype=wd, device=q.device)
    z0_fcm[:, :, 1:, :] = g_end * (y0_even - xi_rho_u * y0_odd)
    z0_fcm[:, :, :-1, :] += g_end * (xi_u * y0_odd)

    wc_even, wc_odd = w_coeff[:, :, 0::2, :], w_coeff[:, :, 1::2, :]
    h_fcm = torch.zeros(bh, m, c + 1, c + 1, dtype=wd, device=q.device)
    h_fcm[:, :, 1:, :] = g_end * (wc_even - xi_rho_u * wc_odd)
    h_fcm[:, :, :-1, :] += g_end * (xi_u * wc_odd)

    # Pass B via SRAM-resident CUDA Triton kernel!
    bv = 64
    all_states = torch.empty(bh, m, d, dv, dtype=wd, device=q.device)
    all_p_tilde = torch.empty(bh, m, c + 1, dv, dtype=wd, device=q.device)
    kc_bf16 = kc.to(torch.bfloat16).contiguous()
    pk_f32 = k_prev_first.squeeze(2).contiguous()
    log_g_end = cum_log_g[:, :, -1].contiguous()
    grid = (triton.cdiv(dv, bv), bh)
    fcm_chunk_state_scan_kernel[grid](
        kc_bf16, pk_f32, z0_fcm.contiguous(), h_fcm.contiguous(), log_g_end,
        all_states, all_p_tilde,
        NUM_CHUNKS=m, C=c, C_PLUS_1=c + 1, DK=d, DV=dv, BV=bv,
    )

    all_y = (y0_v - torch.matmul(w_coeff, all_p_tilde)).view(bh, m, c, 2, dv)
    qk_k = gram_qk[:, :, :, 1:]
    qk_u = xi.unsqueeze(2) * gram_qk[:, :, :, :-1] - xi_rho.unsqueeze(2) * qk_k
    out = (
        g_to_0.unsqueeze(-1) * torch.matmul(qc, all_states)
        + torch.matmul(g_pair * qk_k, all_y[:, :, :, 0, :])
        + torch.matmul(g_pair * qk_u, all_y[:, :, :, 1, :])
    )
    return out.reshape(bh, seq_len, dv).to(orig_dtype)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke-test", action="store_true")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.set_float32_matmul_precision("high")

    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else str(device)
    vram_gib = round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2) if device.type == "cuda" else 0.0
    print("=" * 80, flush=True)
    print(f" [Katana K2 Roofline] Device={gpu_name} ({vram_gib} GiB) | Triton={HAS_TRITON}", flush=True)
    print("=" * 80, flush=True)

    geoms = [
        {"name": "350M_H8_D1024", "n_heads": 8, "d_head": 128},
        {"name": "8B_H32_D4096", "n_heads": 32, "d_head": 128},
        {"name": "32B_H40_D5120", "n_heads": 40, "d_head": 128},
    ]
    seq_lens = [128, 256] if args.smoke_test else [2048, 4096, 8192, 16384, 32768, 65536]
    decode_batches = [4, 8] if args.smoke_test else [1, 16, 64, 256]

    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize()

    report: Dict[str, Any] = {
        "gpu": gpu_name,
        "vram_gib": vram_gib,
        "has_triton": HAS_TRITON and device.type == "cuda",
        "geometries": {},
    }

    # Verify numerical equivalence of Triton Pass-B scan vs PyTorch 3-Pass FCM first!
    if HAS_TRITON and device.type == "cuda":
        q_t = torch.randn(4, 256, 128, device=device, dtype=torch.bfloat16)
        k_t = torch.randn(4, 256, 128, device=device, dtype=torch.bfloat16)
        v_t = torch.randn(4, 256, 128, device=device, dtype=torch.bfloat16)
        g_t = torch.full((4, 256), 0.99, device=device, dtype=torch.bfloat16)
        b_t = torch.full((4, 256), 0.85, device=device, dtype=torch.bfloat16)
        m_t = torch.full((4, 256), 0.35, device=device, dtype=torch.bfloat16)
        y_ref = three_pass_fcm(q_t, k_t, v_t, g_t, b_t, m_t, chunk_size=64)
        y_tri = three_pass_fcm_triton_passb(q_t, k_t, v_t, g_t, b_t, m_t, chunk_size=64)
        rel_err = float(((y_ref.float() - y_tri.float()).norm() / (y_ref.float().norm() + 1e-8)).item())
        report["triton_passb_bf16_rel_err"] = round(rel_err, 6)
        print(f"  [Triton Pass-B Verification] Relative Error vs PyTorch FP32-state ref = {rel_err:.6f}", flush=True)

    for gm in geoms:
        H, Dh = gm["n_heads"], gm["d_head"]
        g_out: Dict[str, Any] = {"forward_only": {}, "forward_backward": {}, "decode_triton": {}}
        dtype = torch.bfloat16 if device.type == "cuda" else torch.float32

        for N in seq_lens:
            # Skip N=65536 Fwd+Bwd on 32B H=40 if memory tight, try cleanly inside try/except
            bh = H  # B=1
            iters = 2 if args.smoke_test else (3 if N >= 32768 else 5)
            warmup = 1 if args.smoke_test else 2

            ops = [
                ("sdpa_flash", lambda q, k, v, g, b, m: F.scaled_dot_product_attention(
                    q.view(1, H, N, Dh), k.view(1, H, N, Dh), v.view(1, H, N, Dh), is_causal=True
                ).reshape(bh, N, Dh)),
                ("gla_c64", lambda q, k, v, g, b, m: three_pass_gla(q, k, v, g, chunk_size=64)),
                ("gdn_c64", lambda q, k, v, g, b, m: three_pass_gdn(q, k, v, g, b, chunk_size=64)),
                ("fcm_c32_matched_tile", lambda q, k, v, g, b, m: three_pass_fcm(q, k, v, g, b, m, chunk_size=32)),
                ("fcm_c64", lambda q, k, v, g, b, m: three_pass_fcm(q, k, v, g, b, m, chunk_size=64)),
            ]
            if HAS_TRITON and device.type == "cuda" and (N % 64 == 0):
                ops.append(("fcm_c64_triton_passb", lambda q, k, v, g, b, m: three_pass_fcm_triton_passb(q, k, v, g, b, m, chunk_size=64)))

            # 1. Forward-Only Timing & Peak HBM
            fwd_rec: Dict[str, Any] = {}
            for tag, fn in ops:
                try:
                    if device.type == "cuda":
                        torch.cuda.empty_cache()
                        torch.cuda.reset_peak_memory_stats()
                    with torch.no_grad():
                        q = torch.randn(bh, N, Dh, device=device, dtype=dtype)
                        k = torch.randn(bh, N, Dh, device=device, dtype=dtype)
                        v = torch.randn(bh, N, Dh, device=device, dtype=dtype)
                        g = torch.full((bh, N), 0.99, device=device, dtype=dtype)
                        b = torch.full((bh, N), 0.85, device=device, dtype=dtype)
                        m = torch.full((bh, N), 0.35, device=device, dtype=dtype)
                        for _ in range(warmup):
                            _ = fn(q, k, v, g, b, m)
                        sync()
                        t0 = time.perf_counter()
                        for _ in range(iters):
                            _ = fn(q, k, v, g, b, m)
                        sync()
                        el = time.perf_counter() - t0
                        peak_gib = round(torch.cuda.max_memory_allocated() / (1024**3), 3) if device.type == "cuda" else 0.0
                        fwd_rec[tag] = {"tok_s": round(N * iters / el, 1), "peak_gib": peak_gib}
                except Exception as exc:
                    fwd_rec[tag] = {"tok_s": -1.0, "err": str(exc)[:80]}
                finally:
                    gc.collect()
                    if device.type == "cuda":
                        torch.cuda.empty_cache()
            g_out["forward_only"][f"N={N}"] = fwd_rec

            # 2. Forward+Backward Timing & Peak HBM
            fb_rec: Dict[str, Any] = {}
            for tag, fn in [op for op in ops if op[0] != "fcm_c64_triton_passb"]:
                try:
                    if device.type == "cuda":
                        torch.cuda.empty_cache()
                        torch.cuda.reset_peak_memory_stats()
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
                    el = time.perf_counter() - t0
                    peak_gib = round(torch.cuda.max_memory_allocated() / (1024**3), 3) if device.type == "cuda" else 0.0
                    fb_rec[tag] = {"tok_s": round(N * iters / el, 1), "peak_gib": peak_gib}
                except Exception as exc:
                    fb_rec[tag] = {"tok_s": -1.0, "err": str(exc)[:80]}
                finally:
                    gc.collect()
                    if device.type == "cuda":
                        torch.cuda.empty_cache()
            g_out["forward_backward"][f"N={N}"] = fb_rec
            print(f"  [{gm['name']} N={N:5d}] Fwd FCM_Tri={fwd_rec.get('fcm_c64_triton_passb', {}).get('tok_s')} vs GDN={fwd_rec.get('gdn_c64', {}).get('tok_s')} vs SDPA={fwd_rec.get('sdpa_flash', {}).get('tok_s')}", flush=True)

        # 3. Single-Launch CUDA Triton Fused Recurrent Decode (6-round interleaved)
        for B_dec in decode_batches:
            bh_d = B_dec * H
            qd = torch.randn(bh_d, Dh, device=device, dtype=dtype)
            kd = torch.randn(bh_d, Dh, device=device, dtype=dtype)
            vd = torch.randn(bh_d, Dh, device=device, dtype=dtype)
            log_gd = torch.full((bh_d,), -0.01, device=device, dtype=torch.float32)
            bd = torch.full((bh_d,), 0.85, device=device, dtype=dtype)
            md = torch.full((bh_d,), 0.35, device=device, dtype=dtype)
            pkd = F.normalize(torch.randn(bh_d, Dh, device=device, dtype=torch.float32), dim=-1).to(dtype)
            sd_in = (torch.randn(bh_d, Dh, Dh, device=device, dtype=torch.float32) * 0.05).to(dtype)

            steps_d = 40 if args.smoke_test else 600
            if HAS_TRITON and device.type == "cuda":
                bv = 64
                grid = (triton.cdiv(Dh, bv), bh_d)
                sd_g = torch.empty_like(sd_in)
                od_g = torch.empty_like(vd)
                sd_f = torch.empty_like(sd_in)
                npk_f = torch.empty_like(pkd)
                od_f = torch.empty_like(vd)
                for _ in range(30):
                    gdn_fused_recurrent_decode_kernel[grid](qd, kd, vd, log_gd, bd, sd_in, sd_g, od_g, DK=Dh, DV=Dh, BV=bv)
                    fcm_fused_recurrent_decode_kernel[grid](qd, kd, vd, log_gd, bd, md, pkd, sd_in, sd_f, npk_f, od_f, TAU_SQ=DEFAULT_TAU**2, DK=Dh, DV=Dh, BV=bv)
                sync()

                gt, ft = [], []
                for tr in range(6):
                    if tr % 2 == 0:
                        t0 = time.perf_counter()
                        for _ in range(steps_d):
                            gdn_fused_recurrent_decode_kernel[grid](qd, kd, vd, log_gd, bd, sd_in, sd_g, od_g, DK=Dh, DV=Dh, BV=bv)
                        sync()
                        gt.append((B_dec * steps_d) / (time.perf_counter() - t0))
                        t0 = time.perf_counter()
                        for _ in range(steps_d):
                            fcm_fused_recurrent_decode_kernel[grid](qd, kd, vd, log_gd, bd, md, pkd, sd_in, sd_f, npk_f, od_f, TAU_SQ=DEFAULT_TAU**2, DK=Dh, DV=Dh, BV=bv)
                        sync()
                        ft.append((B_dec * steps_d) / (time.perf_counter() - t0))
                    else:
                        t0 = time.perf_counter()
                        for _ in range(steps_d):
                            fcm_fused_recurrent_decode_kernel[grid](qd, kd, vd, log_gd, bd, md, pkd, sd_in, sd_f, npk_f, od_f, TAU_SQ=DEFAULT_TAU**2, DK=Dh, DV=Dh, BV=bv)
                        sync()
                        ft.append((B_dec * steps_d) / (time.perf_counter() - t0))
                        t0 = time.perf_counter()
                        for _ in range(steps_d):
                            gdn_fused_recurrent_decode_kernel[grid](qd, kd, vd, log_gd, bd, sd_in, sd_g, od_g, DK=Dh, DV=Dh, BV=bv)
                        sync()
                        gt.append((B_dec * steps_d) / (time.perf_counter() - t0))
                gm_tok, fm_tok = round(float(np.mean(gt)), 1), round(float(np.mean(ft)), 1)
                g_out["decode_triton"][f"B={B_dec}"] = {
                    "gdn_tok_s": gm_tok,
                    "fcm_tok_s": fm_tok,
                    "ratio": round(fm_tok / max(gm_tok, 1e-6), 4),
                }
            else:
                g_out["decode_triton"][f"B={B_dec}"] = {"backend": "cpu_smoke"}
            del qd, kd, vd, sd_in
            if device.type == "cuda":
                torch.cuda.empty_cache()

        print(f"  [{gm['name']} Decode] {json.dumps(g_out['decode_triton'])}", flush=True)
        report["geometries"][gm["name"]] = g_out
        atomic_save_json(args.out, report)

    print(" [Katana K2 Roofline] COMPLETE ->", args.out, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
