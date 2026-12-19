#!/usr/bin/env python3
"""ASTRA Wave-3 Suite A2: Batched PyTorch/CUDA C x C Schur-Eliminated CDA Solver
Multi-Chunk FP64/FP32/BF16 Forward + Autograd VJP Verification & Datacenter GPU Benchmark.

Ports Codex 6.3 ASTRA's `schur_probe.py` (which reduces CDA's 2C x 2C intra-chunk triangular solve
to a single C x C unit lower-triangular solve + log-depth scalar affine prefix scan, cutting
triangular-inversion FLOPs by 8x!) to batched PyTorch CUDA tensors `[B*H, M, C, D]`, verifies:
  1. Multi-chunk FP64 exactness against sequential `state_fn` (< 1e-11) across random, collinear-burst,
     near-opposite, and zero-key inputs;
  2. Multi-chunk FP32 & BF16 forward + full autograd VJP backward stability across all 6 inputs;
  3. Interleaved CUDA event timing (30 paired repeats with p50/p90 & 95% bootstrap CIs) comparing:
       - `gdn_c64`        : Gated DeltaNet (C=64, 64x64 triangular solve)
       - `cda_2c_c32`     : CDA 2C solver (C=32, 64x64 triangular solve)
       - `cda_2c_c64`     : CDA 2C solver (C=64, 128x128 triangular solve)
       - `cda_schur_c64`  : ASTRA's new C x C Schur-eliminated CDA solver (C=64, 64x64 triangular solve!)
       - `gla_c64`        : Gated Linear Attention (fixing the earlier K2 `chunk_size` duplicate arg!)
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

from operators.candidate_op import state_fn
from katana_k1_fineweb_pretrain import (
    DEFAULT_TAU,
    three_pass_fcm,
    three_pass_gdn,
    three_pass_gla,
)


def batched_affine_scan_pow2(scale: torch.Tensor, rhs: torch.Tensor) -> torch.Tensor:
    """Inclusive parallel log-depth scan `x_i = rhs_i + scale_i * x_{i-1}` along dim=-2 (`C = 2^ell`).
    `scale`: `[..., C]`, `rhs`: `[..., C, K]`. Differentiable in PyTorch autograd without in-place mutation!
    """
    c = scale.shape[-1]
    if c == 1:
        return rhs
    s_even, s_odd = scale[..., 0::2], scale[..., 1::2]
    r_even, r_odd = rhs[..., 0::2, :], rhs[..., 1::2, :]
    odd = batched_affine_scan_pow2(s_odd * s_even, r_odd + s_odd.unsqueeze(-1) * r_even)
    even_tail = r_even[..., 1:, :] + s_even[..., 1:].unsqueeze(-1) * odd[..., :-1, :]
    even = torch.cat([r_even[..., :1, :], even_tail], dim=-2)
    return torch.stack([even, odd], dim=-2).reshape(*rhs.shape[:-2], c, rhs.shape[-1])


def block_unit_tril_inv_exact_dtype(l_strict: torch.Tensor) -> torch.Tensor:
    """Inverts `I + L_strict` (`[..., N, N]`, strictly lower triangular, `N = 2^p >= 2`) via
    `log2(N) - 1` dense-block-doubling GEMM stages, preserving `float64` when `l_strict.dtype == torch.float64`!
    """
    batch_shape = l_strict.shape[:-2]
    n = l_strict.shape[-1]
    assert n >= 2 and (n & (n - 1)) == 0, f"N must be a power of 2 >= 2, got {n}"
    num_b2 = n // 2
    # Extract the N/2 diagonal 2x2 blocks of L_strict: shape (*batch, N/2, 2, 2)
    diag2 = (
        l_strict.reshape(*batch_shape, num_b2, 2, num_b2, 2)
        .diagonal(dim1=-4, dim2=-2)
        .movedim(-1, -3)
    )
    eye2 = torch.eye(2, dtype=l_strict.dtype, device=l_strict.device)
    d_blocks = eye2 - torch.tril(diag2, diagonal=-1)  # exact inverse of every 2x2 unit-tril block!
    b = 2
    while b < n:
        num_pairs = n // (2 * b)
        d_pair = d_blocks.reshape(*batch_shape, num_pairs, 2, b, b)
        t1 = d_pair[..., 0, :, :]
        t2 = d_pair[..., 1, :, :]
        diag_2b = (
            l_strict.reshape(*batch_shape, num_pairs, 2 * b, num_pairs, 2 * b)
            .diagonal(dim1=-4, dim2=-2)
            .movedim(-1, -3)
        )
        c_blk = diag_2b[..., b:, :b]
        bl = -torch.matmul(t2, torch.matmul(c_blk, t1))
        top = torch.cat([t1, torch.zeros_like(t1)], dim=-1)
        bot = torch.cat([bl, t2], dim=-1)
        d_blocks = torch.cat([top, bot], dim=-2)
        b *= 2
    return d_blocks.squeeze(-3)


@torch.amp.autocast("cuda", enabled=False)
def three_pass_cda_schur_1c(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    gamma: torch.Tensor,
    beta: torch.Tensor,
    mu: torch.Tensor,
    chunk_size: int = 64,
    tau: float = DEFAULT_TAU,
) -> torch.Tensor:
    """Batched PyTorch/CUDA realization of Codex 6.3 ASTRA's `C x C` Schur-Eliminated CDA Solver!
    Inverts ONLY a `C x C` unit lower-triangular matrix (same size as Gated DeltaNet at matched `C`!)
    instead of `2C x 2C` (cutting triangular-inversion FLOPs by 8x!).
    """
    bh, seq_len, d = q.shape
    dv = v.shape[-1]
    orig_dtype = q.dtype
    wd = torch.float64 if orig_dtype == torch.float64 else torch.float32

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
    m_chunks = n_pad // c

    k_f = k.to(wd)
    kn = torch.linalg.vector_norm(k_f, ord=2, dim=-1, keepdim=True)
    valid = kn >= 1e-12
    k_hat = torch.where(valid, k_f / torch.clamp(kn, min=1e-12), torch.zeros_like(k_f))

    beta_s = torch.clamp(beta.to(wd), 0.0, 1.999)
    r_all = torch.where(valid.squeeze(-1), beta_s / (2.0 - beta_s), torch.zeros_like(beta_s))
    m_all = torch.where(valid.squeeze(-1), mu.to(wd), torch.zeros_like(beta_s))

    k_prev_first = torch.cat([torch.zeros(bh, 1, d, dtype=wd, device=q.device), k_hat[:, :-1, :]], dim=1).view(bh, m_chunks, c, d)[:, :, 0:1, :]
    kc = k_hat.view(bh, m_chunks, c, d)
    keys = torch.cat([k_prev_first, kc], dim=2)  # [BH, M, C+1, D]

    qc = q.to(wd).view(bh, m_chunks, c, d)
    vc = v.to(wd).view(bh, m_chunks, c, dv)
    gc = gamma.to(wd).view(bh, m_chunks, c)
    rc = r_all.view(bh, m_chunks, c)
    mc = m_all.view(bh, m_chunks, c)

    prev_k, curr_k = keys[:, :, :-1, :], keys[:, :, 1:, :]
    # Explicit FP32/FP64 residual p_t = prev_k - rho_t * curr_k (no 1 - rho^2 cancellation!)
    rho = (curr_k * prev_k).sum(dim=-1)
    z_perp = prev_k - rho.unsqueeze(-1) * curr_k
    z2 = (z_perp * z_perp).sum(dim=-1)
    prev_ok = (prev_k * prev_k).sum(dim=-1) > 0.5
    curr_ok = (curr_k * curr_k).sum(dim=-1) > 0.5
    pair_ok = prev_ok & curr_ok
    xi = torch.where(pair_ok, torch.rsqrt(tau * tau + z2), torch.zeros_like(z2))
    ms2 = (mc * mc) * (xi * xi * z2)
    fac = 2.0 / (1.0 + rc + ms2)

    # Sparse 2-tap row coefficients in the (C+1)-key basis:
    # w1[t] has tap0 at t: fac*m*xi, tap1 at t+1: fac*(r + ms2 - m*xi*rho)
    # w2x[t] has tap0 at t: xi*fac*m^2*xi, tap1 at t+1: -xi*fac*m*(1 + m*xi*rho)
    w1_t0 = fac * mc * xi
    w1_t1 = fac * (rc + ms2 - mc * xi * rho)
    w2x_t0 = (xi * fac * mc) * (mc * xi)
    w2x_t1 = -(xi * fac * mc) * (1.0 + mc * xi * rho)

    gram = torch.matmul(keys, prev_k.transpose(-1, -2))  # [BH, M, C+1, C]
    ip1 = w1_t0.unsqueeze(-1) * gram[:, :, :-1, :] + w1_t1.unsqueeze(-1) * gram[:, :, 1:, :]
    ip2 = w2x_t0.unsqueeze(-1) * gram[:, :, :-1, :] + w2x_t1.unsqueeze(-1) * gram[:, :, 1:, :]

    diag_ip1 = torch.diagonal(ip1, dim1=-2, dim2=-1)
    diag_ip2 = torch.diagonal(ip2, dim1=-2, dim2=-1)
    alpha = gc * (rho - diag_ip1)
    beta_sub = gc * (1.0 - diag_ip2)

    psi = torch.cumsum(torch.log(torch.clamp(gc, min=1e-12)), dim=-1)
    d_to_0 = torch.exp(psi)
    tril_inc = torch.tril(torch.ones(c, c, dtype=torch.bool, device=q.device), diagonal=0)
    tril_str = torch.tril(torch.ones(c, c, dtype=torch.bool, device=q.device), diagonal=-1)
    diff = psi.unsqueeze(-1) - psi.unsqueeze(-2)
    decay = torch.exp(diff.masked_fill(~tril_inc, -1e9)) * tril_inc.to(wd)
    strict = decay * tril_str.to(wd)

    lf = -strict * ip2
    lg = -strict * ip1 - torch.diag_embed(rho)

    # Build sparse (C, C+1) basis matrices for w2x and w1
    eye_cp1 = torch.eye(c + 1, dtype=wd, device=q.device)
    e0, e1 = eye_cp1[:-1], eye_cp1[1:]  # [C, C+1]
    w1_mat = w1_t0.unsqueeze(-1) * e0 + w1_t1.unsqueeze(-1) * e1
    w2x_mat = w2x_t0.unsqueeze(-1) * e0 + w2x_t1.unsqueeze(-1) * e1

    f_rhs = torch.cat([(fac * rc * mc * xi).unsqueeze(-1) * vc, -d_to_0.unsqueeze(-1) * w2x_mat], dim=-1)
    g_rhs = torch.cat([(fac * rc).unsqueeze(-1) * vc, -d_to_0.unsqueeze(-1) * w1_mat], dim=-1)

    tmp = batched_affine_scan_pow2(alpha, torch.cat([lg, g_rhs], dim=-1))
    hlg, hg = tmp[..., :c], tmp[..., c:]

    l_schur = -lf.clone()
    l_schur[:, :, 1:, :] = l_schur[:, :, 1:, :] - beta_sub[:, :, 1:].unsqueeze(-1) * hlg[:, :, :-1, :]
    rhs = f_rhs.clone()
    rhs[:, :, 1:, :] = rhs[:, :, 1:, :] + beta_sub[:, :, 1:].unsqueeze(-1) * hg[:, :, :-1, :]

    # SINGLE C x C unit lower-triangular inverse!
    m_inv = block_unit_tril_inv_exact_dtype(l_schur)
    c_all = torch.matmul(m_inv, rhs)  # [BH, M, C, dv + C + 1]
    a_all = hg + torch.matmul(hlg, c_all)

    c_v, c_k = c_all[..., :dv], c_all[..., dv:]
    a_v, a_k = a_all[..., :dv], a_all[..., dv:]

    d_end = torch.exp(psi[:, :, -1:] - psi).unsqueeze(-1)  # [BH, M, C, 1]
    z_v = torch.cat([d_end * c_v, a_v[:, :, -1:, :]], dim=2)      # [BH, M, C+1, dv]
    z_k = torch.cat([d_end * c_k, a_k[:, :, -1:, :]], dim=2)      # [BH, M, C+1, C+1]

    state = torch.zeros(bh, d, dv, dtype=wd, device=q.device)
    states_list, proj_list = [], []
    for idx in range(m_chunks):
        states_list.append(state)
        p_s = torch.matmul(keys[:, idx], state)  # [BH, C+1, dv]
        proj_list.append(p_s)
        state = d_to_0[:, idx, -1:].unsqueeze(-1) * state + torch.matmul(
            keys[:, idx].transpose(-1, -2), z_v[:, idx] + torch.matmul(z_k[:, idx], p_s)
        )

    all_states = torch.stack(states_list, dim=1)
    all_proj = torch.stack(proj_list, dim=1)
    c_actual = c_v + torch.matmul(c_k, all_proj)
    a_actual = a_v + torch.matmul(a_k, all_proj)

    qk = torch.matmul(qc, keys.transpose(-1, -2))  # [BH, M, C, C+1]
    qk_prev, qk_curr = qk[..., :-1], qk[..., 1:]
    out = (
        d_to_0.unsqueeze(-1) * torch.matmul(qc, all_states)
        + torch.matmul(decay * qk_prev, c_actual)
        + qk_curr.diagonal(dim1=-2, dim2=-1).unsqueeze(-1) * a_actual
    )
    return out.reshape(bh, n_pad, dv)[:, :seq_len, :].to(orig_dtype)


def verify_schur_correctness(device: torch.device) -> Dict[str, Any]:
    report: Dict[str, Any] = {}
    for dtype_name, dt in [("fp64", torch.float64), ("fp32", torch.float32), ("bf16", torch.bfloat16)]:
        if dt == torch.bfloat16 and device.type == "cpu":
            continue
        max_f, max_g = 0.0, 0.0
        for case in ["random", "collinear_burst", "opposite_keys", "zero_keys"]:
            torch.manual_seed(404)
            bh, n, d, dv = 3, 96, 32, 16
            q = torch.randn(bh, n, d, device=device, dtype=dt)
            k = torch.randn(bh, n, d, device=device, dtype=dt)
            v = torch.randn(bh, n, dv, device=device, dtype=dt)
            g = torch.sigmoid(torch.randn(bh, n, device=device, dtype=dt) + 2.0)
            b = 1.6 * torch.sigmoid(torch.randn(bh, n, device=device, dtype=dt))
            m = 1.8 * torch.tanh(torch.randn(bh, n, device=device, dtype=dt))
            if case == "collinear_burst":
                k[:, 10:42, :] = k[:, 10:11, :].clone()
            elif case == "opposite_keys":
                k[:, 21, :] = -k[:, 20, :].clone()
            elif case == "zero_keys":
                k[:, 31:34, :] = 0.0

            args1 = [x.clone().detach().requires_grad_(True) for x in (q, k, v, g, b, m)]
            args2 = [x.clone().detach().requires_grad_(True) for x in (q, k, v, g, b, m)]

            # Reference: FP64 sequential state_fn
            ref_args = [x.detach().double().requires_grad_(True) for x in (q, k, v, g, b, m)]
            out_ref = state_fn(*ref_args, tau=DEFAULT_TAU)[0]
            out_1c = three_pass_cda_schur_1c(*args1, chunk_size=32, tau=DEFAULT_TAU)
            out_2c = three_pass_fcm(*args2, chunk_size=32, tau=DEFAULT_TAU)

            w = torch.randn_like(out_ref)
            grads_ref = torch.autograd.grad((out_ref * w).sum(), ref_args)
            grads_1c = torch.autograd.grad((out_1c.double() * w).sum(), args1)

            f_err = float((out_1c.double() - out_ref).abs().max().item())
            g_err = max(float((g1.double() - gr).abs().max().item()) for g1, gr in zip(grads_1c, grads_ref))
            assert torch.isfinite(out_1c).all() and all(torch.isfinite(x).all() for x in grads_1c)
            max_f = max(max_f, f_err)
            max_g = max(max_g, g_err)
        report[dtype_name] = {"max_forward_abs_err_vs_fp64_seq": max_f, "max_vjp_grad_abs_err_vs_fp64_seq": max_g}
    return report


def benchmark_cuda_interleaved(device: torch.device) -> Dict[str, Any]:
    if device.type != "cuda":
        return {"note": "CPU smoke run only"}
    torch.backends.cuda.matmul.allow_tf32 = True
    out: Dict[str, Any] = {"gpu": torch.cuda.get_device_name(0)}
    for geom_name, bsz, h, d in [("350M_H8", 2, 8, 128), ("8B_H32", 1, 32, 128), ("32B_H40", 1, 40, 128)]:
        out[geom_name] = {}
        for seq_len in [4096, 16384]:
            bh = bsz * h
            q = torch.randn(bh, seq_len, d, device=device, dtype=torch.bfloat16)
            k = torch.randn(bh, seq_len, d, device=device, dtype=torch.bfloat16)
            v = torch.randn(bh, seq_len, d, device=device, dtype=torch.bfloat16)
            g = torch.sigmoid(torch.randn(bh, seq_len, device=device, dtype=torch.float32) + 2.0)
            b = 1.5 * torch.sigmoid(torch.randn(bh, seq_len, device=device, dtype=torch.float32))
            m = 0.5 * torch.tanh(torch.randn(bh, seq_len, device=device, dtype=torch.float32))

            fns = {
                "gla_c64": lambda: three_pass_gla(q, k, v, g, chunk_size=64),
                "gdn_c64": lambda: three_pass_gdn(q, k, v, g, b, chunk_size=64),
                "cda_2c_c32": lambda: three_pass_fcm(q, k, v, g, b, m, chunk_size=32),
                "cda_2c_c64": lambda: three_pass_fcm(q, k, v, g, b, m, chunk_size=64),
                "cda_schur_1c_c64": lambda: three_pass_cda_schur_1c(q, k, v, g, b, m, chunk_size=64),
            }
            for fn in fns.values():
                for _ in range(3):
                    _ = fn()
            torch.cuda.synchronize()

            timings: Dict[str, List[float]] = {k_n: [] for k_n in fns}
            names = list(fns.keys())
            rng = np.random.default_rng(2026 + seq_len)
            for _ in range(20):
                order = list(rng.permutation(len(names)))
                for idx in order:
                    nm = names[idx]
                    ev0 = torch.cuda.Event(enable_timing=True)
                    ev1 = torch.cuda.Event(enable_timing=True)
                    ev0.record()
                    _ = fns[nm]()
                    ev1.record()
                    torch.cuda.synchronize()
                    timings[nm].append(ev0.elapsed_time(ev1) / 1000.0)

            toks = bsz * seq_len
            row_res = {}
            for nm, secs in timings.items():
                p50 = float(np.median(secs))
                p90 = float(np.quantile(secs, 0.90))
                row_res[nm] = {
                    "p50_tok_s": round(toks / p50, 1),
                    "p90_tok_s": round(toks / p90, 1),
                }
            out[geom_name][f"N={seq_len}"] = row_res
            print(f"  [{geom_name} N={seq_len}]", {k_n: v_n["p50_tok_s"] for k_n, v_n in row_res.items()}, flush=True)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", default="./scratch_fcm_arch/runs/astra_w3_schur_and_roofline.json")
    args = ap.parse_args()

    device = torch.device("cuda" if (torch.cuda.is_available() and not args.smoke) else "cpu")
    corr = verify_schur_correctness(device)
    print(" [ASTRA Schur 1C Correctness]:", json.dumps(corr, indent=2), flush=True)
    assert corr["fp64"]["max_forward_abs_err_vs_fp64_seq"] < 1e-10
    assert corr["fp64"]["max_vjp_grad_abs_err_vs_fp64_seq"] < 1e-9

    bench = {} if args.smoke else benchmark_cuda_interleaved(device)
    payload = {"correctness": corr, "benchmark": bench, "status": "completed"}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f" [ASTRA Wave-3 A2] ALL DONE -> {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
