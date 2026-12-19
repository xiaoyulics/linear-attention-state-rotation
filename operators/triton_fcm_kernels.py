"""Triton Reference Kernels for Fitting-Cayley Monodromy (FCM) — Fused Decode & Chunkwise Scan.

Provides cross-platform CUDA/ROCm Triton kernels complementing the Apple Silicon Metal shaders
in `benchmark_hardware.py`:
  1. `fcm_fused_recurrent_decode_kernel`: Single-launch fused N=1 decode reading S_{t-1} once
     from HBM, computing Fitting innovation u_t = (I - k_hat k_hat^T) prev_k / sqrt(tau^2 + ||...||^2)
     on-chip, updating S_t in FP32 accumulators tiled over BV=64, writing S_t once, and emitting o_t.
     Enforces out-of-place `NewPrevK_ptr != PrevK_ptr` ping-pong across multi-CTA `DV > BV` launches
     to prevent cross-SM read-after-write aliasing races.
  2. `fcm_chunk_state_scan_kernel`: Pass B cross-chunk (C+1)-key shared-basis state scan holding
     FP32 state slice S in [DK, BV] SRAM registers (128 x 64 x 4B = 32 KiB < 164 KiB A100 / 228 KiB H100)
     and consuming FP32 `CumLogG_end` directly so long decay horizons tau_h >= 512 retain full precision.
"""
from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl
    HAS_TRITON = True
except ImportError:
    HAS_TRITON = False


if HAS_TRITON:
    @triton.jit
    def fcm_fused_recurrent_decode_kernel(
        Q_ptr, K_ptr, V_ptr, LogGamma_ptr, Beta_ptr, Mu_ptr,
        PrevK_ptr, S_in_ptr, S_out_ptr, NewPrevK_ptr, Out_ptr,
        TAU_SQ: tl.constexpr,
        DK: tl.constexpr,
        DV: tl.constexpr,
        BV: tl.constexpr,
    ):
        """Grid: (cdiv(DV, BV), B * H). Requires `PrevK_ptr != NewPrevK_ptr` when `DV > BV`."""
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

        # Accept FP32 log_gamma = logsigmoid(wg.float()) so long horizons tau_h >= 512 never quantize to 1.0 in BF16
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
        K_ptr,          # [BH, M, C, DK] unit-normalized chunk keys
        PrevFirst_ptr,  # [BH, M, DK] boundary key k_{c,-1} per chunk
        Z0_ptr,         # [BH, M, C_PLUS_1, DV] precomputed Pass-A value contribution
        H_ptr,          # [BH, M, C_PLUS_1, C_PLUS_1] precomputed Pass-A WY coupling
        LogGEnd_ptr,    # [BH, M] FP32 total chunk log-decay psi_{C-1}
        StateChk_ptr,   # [BH, M, DK, DV] output boundary state checkpoints for Pass C & backward
        P_out_ptr,      # [BH, M, C_PLUS_1, DV] saved K_tilde @ S_{[c]} projections (avoids Pass-C recompute!)
        NUM_CHUNKS: tl.constexpr,
        C: tl.constexpr,
        C_PLUS_1: tl.constexpr,
        DK: tl.constexpr,
        DV: tl.constexpr,
        BV: tl.constexpr,
    ):
        """Pass-B SRAM-resident cross-chunk scan (`grid = (cdiv(DV, BV), B * H)`).

        Splits K_tilde = [k_{c,-1}; K_c] into a 1-row register GEMV + power-of-2 [C, DK] `tl.dot`
        to preserve 16-byte Tensor Core tile alignment while holding FP32 state [DK, BV] in registers.
        """
        pid_v = tl.program_id(0)
        pid_bh = tl.program_id(1)

        offs_k = tl.arange(0, DK)
        offs_c = tl.arange(0, C)
        offs_v = pid_v * BV + tl.arange(0, BV)
        mask_v = offs_v < DV

        # SRAM-resident FP32 state slice [DK, BV] (32 KiB for DK=128, BV=64)
        s_acc = tl.zeros([DK, BV], dtype=tl.float32)

        for c in range(NUM_CHUNKS):
            # Checkpoint boundary state S_{[c]} for parallel Pass-C readout & backward replay
            sc_ptrs = (
                StateChk_ptr + (pid_bh * NUM_CHUNKS + c) * (DK * DV)
                + offs_k[:, None] * DV + offs_v[None, :]
            )
            tl.store(sc_ptrs, s_acc.to(StateChk_ptr.dtype.element_ty), mask=mask_v[None, :])

            # Load power-of-2 K_c [C, DK] and 1-row boundary key k_{c,-1} [DK]
            kc_ptrs = K_ptr + (pid_bh * NUM_CHUNKS + c) * (C * DK) + offs_c[:, None] * DK + offs_k[None, :]
            kc = tl.load(kc_ptrs)
            pk = tl.load(PrevFirst_ptr + (pid_bh * NUM_CHUNKS + c) * DK + offs_k).to(tl.float32)

            p_curr = tl.dot(kc, s_acc.to(kc.dtype)).to(tl.float32)   # [C, BV] Tensor Core GEMM
            p_prev = tl.sum(pk[:, None] * s_acc, axis=0)             # [BV] register GEMV

            # Store P_tilde = [p_prev; p_curr] to HBM for Pass C and compute Z_c = Z0 - H_c @ P_tilde
            p_base = P_out_ptr + (pid_bh * NUM_CHUNKS + c) * (C_PLUS_1 * DV)
            tl.store(p_base + offs_v, p_prev.to(P_out_ptr.dtype.element_ty), mask=mask_v)
            tl.store(
                p_base + (1 + offs_c[:, None]) * DV + offs_v[None, :],
                p_curr.to(P_out_ptr.dtype.element_ty),
                mask=mask_v[None, :],
            )

            z0_base = Z0_ptr + (pid_bh * NUM_CHUNKS + c) * (C_PLUS_1 * DV)
            z0_prev = tl.load(z0_base + offs_v, mask=mask_v, other=0.0).to(tl.float32)
            z0_curr = tl.load(
                z0_base + (1 + offs_c[:, None]) * DV + offs_v[None, :],
                mask=mask_v[None, :],
                other=0.0,
            ).to(tl.float32)

            h_base = H_ptr + (pid_bh * NUM_CHUNKS + c) * (C_PLUS_1 * C_PLUS_1)
            h_00 = tl.load(h_base).to(tl.float32)
            h_0c = tl.load(h_base + 1 + offs_c).to(tl.float32)
            h_c0 = tl.load(h_base + (1 + offs_c) * C_PLUS_1).to(tl.float32)
            h_cc = tl.load(h_base + (1 + offs_c[:, None]) * C_PLUS_1 + (1 + offs_c[None, :])).to(tl.float32)

            z_prev = z0_prev - (h_00 * p_prev + tl.sum(h_0c[:, None] * p_curr, axis=0))
            z_curr = z0_curr - (h_c0[:, None] * p_prev[None, :] + tl.dot(h_cc, p_curr))

            g_end = tl.exp(tl.load(LogGEnd_ptr + pid_bh * NUM_CHUNKS + c).to(tl.float32))
            s_acc = (
                g_end * s_acc
                + pk[:, None] * z_prev[None, :]
                + tl.dot(tl.trans(kc), z_curr.to(kc.dtype)).to(tl.float32)
            )


def launch_fcm_fused_decode_triton(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    log_gamma: torch.Tensor,
    beta: torch.Tensor,
    mu: torch.Tensor,
    prev_k: torch.Tensor,
    s_in: torch.Tensor,
    tau_sq: float = 0.0078125,
    bv: int = 64,
):
    """Safe host wrapper enforcing out-of-place `new_prev_k` ping-pong across value-tiled CTAs."""
    if not HAS_TRITON:
        raise RuntimeError("Triton is not installed in this environment.")
    bh, dk = q.shape
    dv = v.shape[-1]
    new_prev_k = torch.empty_like(prev_k)
    assert new_prev_k.data_ptr() != prev_k.data_ptr(), "PrevK and NewPrevK must not alias across DV > BV CTAs!"
    s_out = torch.empty_like(s_in)
    out = torch.empty_like(v)
    grid = (triton.cdiv(dv, bv), bh)
    fcm_fused_recurrent_decode_kernel[grid](
        q, k, v, log_gamma, beta, mu, prev_k, s_in, s_out, new_prev_k, out,
        TAU_SQ=tau_sq, DK=dk, DV=dv, BV=bv,
    )
    return out, s_out, new_prev_k
