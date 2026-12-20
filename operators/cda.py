#!/usr/bin/env python3
"""PyTorch operators for recurrent memory, chunked training and incremental decoding.

Includes:
  1. `cda_prefill` & `cda_step`: Exact (C+1)-key shared-basis C x C Schur
     solver + O(1) stateful N=1 recurrent decode step.
  2. `cda_train`: Macro-chunk boundary-checkpointed C x C Schur solver
     differentiating all 6 inputs `(q, k, v, gamma, beta, mu)` up to 128K+ tokens.
  3. `three_pass_gla_masked_state` & `step_gla_one`, `three_pass_gdn_state` & `step_gdn_one`,
     `three_pass_kda_state` & `step_kda_one`: Matched chunkwise prefill + exact O(1) stateful N=1
     recurrent decode steps (supporting exact neutral left-padding via `valid_mask_bh`).
  4. `surgical_cda_replay`: Frozen-checkpoint old-state rotation intervention (`full`, `no_R_old`,
     `transpose_R_old`, `no_R_write`, `zero_m`) preserving tilted delta direction, step size, and write.
"""
from __future__ import annotations

import hashlib
import math
from typing import List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
import torch.utils.checkpoint

DEFAULT_TAU: float = 2.0 ** (-3.5)  # 0.08838834764831845 (BF16 b=7 minimax damping scale)


def tensor_sha256(t: torch.Tensor) -> str:
    arr = np.ascontiguousarray(t.detach().cpu().numpy())
    return hashlib.sha256(arr.tobytes()).hexdigest()[:16]


def block_unit_tril_inv_exact_dtype(l_strict: torch.Tensor, base_block: int = 1) -> torch.Tensor:
    """Inverts `(I + l_strict)` in `l_strict.dtype` (`FP64` or `FP32`) via power-of-2 block doubling."""
    wd = l_strict.dtype
    n = l_strict.shape[-1]
    eye = torch.eye(n, dtype=wd, device=l_strict.device)
    ar = torch.arange(n, device=l_strict.device)
    if base_block == 1:
        mask = (ar[:, None] // 2) == (ar[None, :] // 2)
        inv_diag = eye - l_strict * mask.to(wd)
        b = 2
    else:
        mask = (ar[:, None] // (2 * base_block)) == (ar[None, :] // (2 * base_block))
        inv_diag = eye - l_strict * mask.to(wd)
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
        bl = -torch.matmul(t2, torch.matmul(c_blk, t1))
        new_inv = inv_diag.clone().view(*l_strict.shape[:-2], num_pairs, 2 * b, num_pairs, 2 * b)
        new_inv[..., idx, b:, idx, :b] = bl
        inv_diag = new_inv.reshape_as(l_strict)
        b *= 2
    return inv_diag


def batched_affine_scan_pow2(alpha: torch.Tensor, rhs: torch.Tensor) -> torch.Tensor:
    """Solves `(I - A_sub) X = rhs` where `(A_sub)_{t, t-1} = alpha_t` via `log_2(C)` parallel doubling."""
    c = alpha.shape[-1]
    a_cur = alpha.clone()
    a_cur[..., 0] = 0.0
    x_cur = rhs.clone()
    stride = 1
    while stride < c:
        x_prev = F.pad(x_cur[..., :-stride, :], (0, 0, stride, 0))
        a_prev = F.pad(a_cur[..., :-stride], (stride, 0), value=0.0)
        x_cur = x_cur + a_cur.unsqueeze(-1) * x_prev
        a_cur = a_cur * a_prev
        stride *= 2
    return x_cur


# ==============================================================================
# 1. GLA (Causal-Denom Normalized, Neutral Left-Pad Aware) + N=1 Step
# ==============================================================================

def three_pass_gla_masked_state(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    gamma: torch.Tensor,
    valid_mask_bh: Optional[torch.Tensor] = None,
    chunk_size: int = 64,
    return_state: bool = False,
):
    bh, seq_len, d = q.shape
    orig_dtype = q.dtype
    wd = torch.float64 if orig_dtype == torch.float64 else torch.float32
    with torch.amp.autocast("cuda", enabled=False):
        ones_col = torch.ones((bh, seq_len, 1), dtype=wd, device=v.device)
        v_work = torch.cat([v.to(wd), ones_col], dim=-1)
        dv = v_work.shape[-1]

        qf = (F.elu(torch.clamp(q.to(wd), -10.0, 10.0)) + 1.0) / math.sqrt(d)
        kf = (F.elu(torch.clamp(k.to(wd), -10.0, 10.0)) + 1.0) / math.sqrt(d)
        vf = v_work
        gf = torch.clamp(gamma.to(wd), min=1e-12)
        if valid_mask_bh is not None:
            vm = valid_mask_bh.unsqueeze(-1).to(wd)
            qf = qf * vm
            kf = kf * vm
            vf = vf * vm
            gf = torch.where(valid_mask_bh, gf, torch.ones_like(gf))

        c = min(chunk_size, max(4, seq_len))
        pad = (c - (seq_len % c)) % c
        if pad > 0:
            qf = F.pad(qf, (0, 0, 0, pad))
            kf = F.pad(kf, (0, 0, 0, pad))
            vf = F.pad(vf, (0, 0, 0, pad))
            gf = F.pad(gf, (0, pad), value=1.0)
        n_pad = qf.shape[1]
        m = n_pad // c
        qc, kc, vc, gc = qf.view(bh, m, c, d), kf.view(bh, m, c, d), vf.view(bh, m, c, dv), gf.view(bh, m, c)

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
        num = out_trim[..., :-1]
        den = torch.clamp(out_trim[..., -1:], min=1e-3)
        res = (num / den).to(orig_dtype)
        if return_state:
            return res, state
        return res


def step_gla_one(
    q1: torch.Tensor,
    k1: torch.Tensor,
    v1: torch.Tensor,
    g1: torch.Tensor,
    state: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    orig_dtype = q1.dtype
    wd = state.dtype
    with torch.amp.autocast("cuda", enabled=False):
        d = q1.shape[-1]
        qf = (F.elu(torch.clamp(q1.to(wd), -10.0, 10.0)) + 1.0) / math.sqrt(d)
        kf = (F.elu(torch.clamp(k1.to(wd), -10.0, 10.0)) + 1.0) / math.sqrt(d)
        ones = torch.ones((v1.shape[0], 1), dtype=wd, device=v1.device)
        vf = torch.cat([v1.to(wd), ones], dim=-1)
        gf = torch.clamp(g1.to(wd), min=1e-12).view(-1, 1, 1)
        st_new = gf * state + torch.einsum("bd,bv->bdv", kf, vf)
        raw = torch.einsum("bd,bdv->bv", qf, st_new)
        out1 = (raw[..., :-1] / torch.clamp(raw[..., -1:], min=1e-3)).to(orig_dtype)
        return out1, st_new


# ==============================================================================
# 2. GDN (PSD & Refl) + N=1 Step
# ==============================================================================

def three_pass_gdn_state(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    gamma: torch.Tensor,
    beta: torch.Tensor,
    chunk_size: int = 64,
    return_state: bool = False,
):
    bh, seq_len, d = q.shape
    dv = v.shape[-1]
    orig_dtype = q.dtype
    wd = torch.float64 if orig_dtype == torch.float64 else torch.float32
    with torch.amp.autocast("cuda", enabled=False):
        qf_raw, kf_raw, vf_raw = q.to(wd), k.to(wd), v.to(wd)
        gf_raw = torch.clamp(gamma.to(wd), min=1e-12)
        bf_raw = torch.clamp(beta.to(wd), 0.0, 1.999)

        c = 1
        while c * 2 <= min(chunk_size, max(4, seq_len)):
            c *= 2
        if c < 4:
            c = 4
        pad = (c - (seq_len % c)) % c
        if pad > 0:
            qf = F.pad(qf_raw, (0, 0, 0, pad))
            kf = F.pad(kf_raw, (0, 0, 0, pad))
            vf = F.pad(vf_raw, (0, 0, 0, pad))
            gf = F.pad(gf_raw, (0, pad), value=1.0)
            bf = F.pad(bf_raw, (0, pad), value=0.0)
        else:
            qf, kf, vf, gf, bf = qf_raw, kf_raw, vf_raw, gf_raw, bf_raw
        n_pad = qf.shape[1]
        m = n_pad // c

        kn = torch.linalg.vector_norm(kf, ord=2, dim=-1, keepdim=True)
        valid = kn >= 1e-12
        k_hat = torch.where(valid, kf / torch.clamp(kn, min=1e-12), torch.zeros_like(kf))
        beta_c = torch.where(valid.squeeze(-1), bf, torch.zeros_like(bf)).view(bh, m, c)

        qc = qf.view(bh, m, c, d)
        kc = k_hat.view(bh, m, c, d)
        vc = vf.view(bh, m, c, dv)
        gc = gf.view(bh, m, c)

        cum_log_g = torch.cumsum(torch.log(gc), dim=-1)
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
        t_inv = block_unit_tril_inv_exact_dtype(l_strict, base_block=1)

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
        out_trim = out.reshape(bh, n_pad, dv)[:, :seq_len, :].to(orig_dtype)
        if return_state:
            return out_trim, state
        return out_trim


def step_gdn_one(
    q1: torch.Tensor,
    k1: torch.Tensor,
    v1: torch.Tensor,
    g1: torch.Tensor,
    b1: torch.Tensor,
    state: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    orig_dtype = q1.dtype
    wd = state.dtype
    with torch.amp.autocast("cuda", enabled=False):
        qf, kf, vf = q1.to(wd), k1.to(wd), v1.to(wd)
        gf = torch.clamp(g1.to(wd), min=1e-12).view(-1, 1, 1)
        bf = torch.clamp(b1.to(wd), 0.0, 1.999)
        kn = torch.linalg.vector_norm(kf, ord=2, dim=-1, keepdim=True)
        valid = kn >= 1e-12
        kh = torch.where(valid, kf / torch.clamp(kn, min=1e-12), torch.zeros_like(kf))
        bt = torch.where(valid.squeeze(-1), bf, torch.zeros_like(bf)).unsqueeze(-1)
        s_dec = gf * state
        proj_k = torch.einsum("bd,bdv->bv", kh, s_dec)
        st_new = s_dec + torch.einsum("bd,bv->bdv", kh, bt * (vf - proj_k))
        out1 = torch.einsum("bd,bdv->bv", qf, st_new).to(orig_dtype)
        return out1, st_new


# ==============================================================================
# 3. KDA (Per-Channel Diagonal Decay x Rank-1 Delta) + N=1 Step
# ==============================================================================

def three_pass_kda_state(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g_vec: torch.Tensor,
    beta: torch.Tensor,
    chunk_size: int = 64,
    return_state: bool = False,
):
    bh, seq_len, d = q.shape
    dv = v.shape[-1]
    orig_dtype = q.dtype
    wd = torch.float64 if orig_dtype == torch.float64 else torch.float32
    with torch.amp.autocast("cuda", enabled=False):
        qf_raw, kf_raw, vf_raw = q.to(wd), k.to(wd), v.to(wd)
        gvf_raw = torch.clamp(g_vec.to(wd), min=1e-12)
        bf_raw = torch.clamp(beta.to(wd), 0.0, 1.999)

        c = 1
        while c * 2 <= min(chunk_size, max(4, seq_len)):
            c *= 2
        if c < 4:
            c = 4
        pad = (c - (seq_len % c)) % c
        if pad > 0:
            qf = F.pad(qf_raw, (0, 0, 0, pad))
            kf = F.pad(kf_raw, (0, 0, 0, pad))
            vf = F.pad(vf_raw, (0, 0, 0, pad))
            gvf = F.pad(gvf_raw, (0, 0, 0, pad), value=1.0)
            bf = F.pad(bf_raw, (0, pad), value=0.0)
        else:
            qf, kf, vf, gvf, bf = qf_raw, kf_raw, vf_raw, gvf_raw, bf_raw
        n_pad = qf.shape[1]
        m = n_pad // c

        kn = torch.linalg.vector_norm(kf, ord=2, dim=-1, keepdim=True)
        valid = kn >= 1e-12
        k_hat = torch.where(valid, kf / torch.clamp(kn, min=1e-12), torch.zeros_like(kf))
        beta_c = torch.where(valid.squeeze(-1), bf, torch.zeros_like(bf)).view(bh, m, c)

        qc = qf.view(bh, m, c, d)
        kc = k_hat.view(bh, m, c, d)
        vc = vf.view(bh, m, c, dv)
        log_gc = torch.log(gvf.view(bh, m, c, d))
        psi = torch.cumsum(log_gc, dim=2)  # [BH, M, C, D]
        g_to_0 = torch.exp(psi)

        tril_strict = torch.tril(torch.ones(c, c, dtype=torch.bool, device=q.device), diagonal=-1)
        tril_causal = torch.tril(torch.ones(c, c, dtype=torch.bool, device=q.device), diagonal=0)
        # Pairwise channel-decayed inner products: sum_r k_t[r] * exp(psi_t[r] - psi_j[r]) * k_j[r]
        diff_psi = psi.unsqueeze(3) - psi.unsqueeze(2)  # [BH, M, C, C, D]
        exp_strict = torch.exp(diff_psi.masked_fill(~tril_strict.view(1, 1, c, c, 1), -1e9)) * tril_strict.view(1, 1, c, c, 1).to(wd)
        exp_causal = torch.exp(diff_psi.masked_fill(~tril_causal.view(1, 1, c, c, 1), -1e9)) * tril_causal.view(1, 1, c, c, 1).to(wd)

        kk_dec_strict = (kc.unsqueeze(3) * exp_strict * kc.unsqueeze(2)).sum(dim=-1)
        qk_dec_causal = (qc.unsqueeze(3) * exp_causal * kc.unsqueeze(2)).sum(dim=-1)

        l_strict = beta_c.unsqueeze(-1) * kk_dec_strict
        t_inv = block_unit_tril_inv_exact_dtype(l_strict, base_block=1)
        u_val = torch.matmul(t_inv, beta_c.unsqueeze(-1) * vc)
        w_key = torch.matmul(t_inv, beta_c.unsqueeze(-1) * (g_to_0 * kc))
        g_end_vec = torch.exp(psi[:, :, -1:, :] - psi)  # [BH, M, C, D]

        state = torch.zeros(bh, d, dv, dtype=wd, device=q.device)
        states, ws_list = [], []
        for idx in range(m):
            states.append(state)
            ws = torch.matmul(w_key[:, idx], state)
            ws_list.append(ws)
            k_scaled = g_end_vec[:, idx] * kc[:, idx]
            state = g_to_0[:, idx, -1, :].unsqueeze(-1) * state + torch.matmul(
                k_scaled.transpose(-1, -2), u_val[:, idx] - ws
            )
        all_s = torch.stack(states, dim=1)
        all_y = u_val - torch.stack(ws_list, dim=1)
        out = torch.matmul(g_to_0 * qc, all_s) + torch.matmul(qk_dec_causal, all_y)
        out_trim = out.reshape(bh, n_pad, dv)[:, :seq_len, :].to(orig_dtype)
        if return_state:
            return out_trim, state
        return out_trim


def step_kda_one(
    q1: torch.Tensor,
    k1: torch.Tensor,
    v1: torch.Tensor,
    gv1: torch.Tensor,
    b1: torch.Tensor,
    state: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    orig_dtype = q1.dtype
    wd = state.dtype
    with torch.amp.autocast("cuda", enabled=False):
        qf, kf, vf = q1.to(wd), k1.to(wd), v1.to(wd)
        gvf = torch.clamp(gv1.to(wd), min=1e-12).unsqueeze(-1)
        bf = torch.clamp(b1.to(wd), 0.0, 1.999)
        kn = torch.linalg.vector_norm(kf, ord=2, dim=-1, keepdim=True)
        valid = kn >= 1e-12
        kh = torch.where(valid, kf / torch.clamp(kn, min=1e-12), torch.zeros_like(kf))
        bt = torch.where(valid.squeeze(-1), bf, torch.zeros_like(bf)).unsqueeze(-1)
        s_dec = gvf * state
        proj_k = torch.einsum("bd,bdv->bv", kh, s_dec)
        st_new = s_dec + torch.einsum("bd,bv->bdv", kh, bt * (vf - proj_k))
        out1 = torch.einsum("bd,bdv->bv", qf, st_new).to(orig_dtype)
        return out1, st_new


# ==============================================================================
# 4. CDA Schur-1C, Macro-Chunk Checkpointed Schur-1C, N=1 Step, & Surgical Replay
# ==============================================================================

def cda_prefill(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    gamma: torch.Tensor,
    beta: torch.Tensor,
    mu: torch.Tensor,
    chunk_size: int = 64,
    tau: float = DEFAULT_TAU,
    init_state: Optional[torch.Tensor] = None,
    init_prev_k: Optional[torch.Tensor] = None,
    return_state: bool = False,
    force_fp32: bool = False,
):
    """Process a sequence with the shared-key Schur solver.

    Flatten batch and heads into B. Queries and keys have shape [B, N, K],
    values [B, N, V], and gamma, beta and mu [B, N]. Keys are normalized here.
    Gamma controls retention, beta controls the write and mu sets rotation.
    Return outputs [B, N, V]. With return_state=True, also return the final
    memory [B, K, V] and normalized key [B, K] for cda_step or another prefill.
    """
    bh, seq_len, d = q.shape
    dv = v.shape[-1]
    orig_dtype = q.dtype
    wd = torch.float64 if (orig_dtype == torch.float64 and not force_fp32) else torch.float32

    with torch.amp.autocast("cuda", enabled=False):
        qf_raw, kf_raw, vf_raw = q.to(wd), k.to(wd), v.to(wd)
        gf_raw = torch.clamp(gamma.to(wd), min=1e-12)
        bf_raw = torch.clamp(beta.to(wd), 0.0, 1.999)
        mf_raw = mu.to(wd)

        kn_unpad = torch.linalg.vector_norm(kf_raw, ord=2, dim=-1, keepdim=True)
        valid_unpad = kn_unpad >= 1e-12
        k_hat_unpad = torch.where(valid_unpad, kf_raw / torch.clamp(kn_unpad, min=1e-12), torch.zeros_like(kf_raw))
        final_prev_k = k_hat_unpad[:, seq_len - 1, :]

        c = 1
        while c * 2 <= min(chunk_size, max(4, seq_len)):
            c *= 2
        if c < 4:
            c = 4
        pad = (c - (seq_len % c)) % c
        if pad > 0:
            qf = F.pad(qf_raw, (0, 0, 0, pad))
            k_hat = F.pad(k_hat_unpad, (0, 0, 0, pad))
            valid_m = F.pad(valid_unpad.squeeze(-1), (0, pad), value=False)
            vf = F.pad(vf_raw, (0, 0, 0, pad))
            gf_eff = F.pad(gf_raw, (0, pad), value=1.0)
            bf = F.pad(bf_raw, (0, pad), value=0.0)
            mf = F.pad(mf_raw, (0, pad), value=0.0)
        else:
            qf, k_hat, vf = qf_raw, k_hat_unpad, vf_raw
            valid_m = valid_unpad.squeeze(-1)
            gf_eff, bf, mf = gf_raw, bf_raw, mf_raw

        n_pad = qf.shape[1]
        m_chunks = n_pad // c

        r_all = torch.where(valid_m, bf / (2.0 - bf), torch.zeros_like(bf))
        m_all = torch.where(valid_m, mf, torch.zeros_like(mf))

        if init_prev_k is None:
            k_prev0 = torch.zeros(bh, 1, d, dtype=wd, device=q.device)
        else:
            k_prev0 = init_prev_k.to(wd).view(bh, 1, d)

        k_shifted = torch.cat([k_prev0, k_hat[:, :-1, :]], dim=1).view(bh, m_chunks, c, d)
        kc = k_hat.view(bh, m_chunks, c, d)
        keys = torch.cat([k_shifted[:, :, :1, :], kc], dim=2)

        qc = qf.view(bh, m_chunks, c, d)
        vc = vf.view(bh, m_chunks, c, dv)
        gc = gf_eff.view(bh, m_chunks, c)
        rc = r_all.view(bh, m_chunks, c)
        mc = m_all.view(bh, m_chunks, c)

        prev_k, curr_k = keys[:, :, :-1, :], keys[:, :, 1:, :]
        rho = (prev_k * curr_k).sum(dim=-1)
        z_perp = prev_k - rho.unsqueeze(-1) * curr_k
        z2 = (z_perp * z_perp).sum(dim=-1)
        pair_ok = ((prev_k * prev_k).sum(dim=-1) > 0.5) & ((curr_k * curr_k).sum(dim=-1) > 0.5)
        xi = torch.where(pair_ok, torch.rsqrt(tau * tau + z2), torch.zeros_like(z2))
        ms2 = (mc * mc) * (xi * xi * z2)
        fac = 2.0 / (1.0 + rc + ms2)

        w1_t0 = fac * mc * xi
        w1_t1 = fac * (rc + ms2 - mc * xi * rho)
        w2x_t0 = (xi * fac * mc) * (mc * xi)
        w2x_t1 = -(xi * fac * mc) * (1.0 + mc * xi * rho)

        gram = torch.matmul(keys, prev_k.transpose(-1, -2))
        ip1 = w1_t0.unsqueeze(-1) * gram[:, :, :-1, :] + w1_t1.unsqueeze(-1) * gram[:, :, 1:, :]
        ip2 = w2x_t0.unsqueeze(-1) * gram[:, :, :-1, :] + w2x_t1.unsqueeze(-1) * gram[:, :, 1:, :]

        diag_ip1 = torch.diagonal(ip1, dim1=-2, dim2=-1)
        diag_ip2 = torch.diagonal(ip2, dim1=-2, dim2=-1)
        alpha = gc * (rho - diag_ip1)
        beta_sub = gc * (1.0 - diag_ip2)

        psi = torch.cumsum(torch.log(gc), dim=-1)
        d_to_0 = torch.exp(psi)
        tril_inc = torch.tril(torch.ones(c, c, dtype=torch.bool, device=q.device), diagonal=0)
        tril_str = torch.tril(torch.ones(c, c, dtype=torch.bool, device=q.device), diagonal=-1)
        diff = psi.unsqueeze(-1) - psi.unsqueeze(-2)
        decay = torch.exp(diff.masked_fill(~tril_inc, -1e9)) * tril_inc.to(wd)
        strict = decay * tril_str.to(wd)

        lf = -strict * ip2
        lg = -strict * ip1 - torch.diag_embed(rho)

        eye_cp1 = torch.eye(c + 1, dtype=wd, device=q.device)
        e0, e1 = eye_cp1[:-1], eye_cp1[1:]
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

        m_inv = block_unit_tril_inv_exact_dtype(l_schur, base_block=1)
        c_all = torch.matmul(m_inv, rhs)
        a_all = hg + torch.matmul(hlg, c_all)

        c_v, c_k = c_all[..., :dv], c_all[..., dv:]
        a_v, a_k = a_all[..., :dv], a_all[..., dv:]

        d_end = torch.exp(psi[:, :, -1:] - psi).unsqueeze(-1)
        z_v = torch.cat([d_end * c_v, a_v[:, :, -1:, :]], dim=2)
        z_k = torch.cat([d_end * c_k, a_k[:, :, -1:, :]], dim=2)

        state = (
            torch.zeros(bh, d, dv, dtype=wd, device=q.device)
            if init_state is None
            else init_state.to(wd)
        )
        states_list, proj_list = [], []
        for idx in range(m_chunks):
            states_list.append(state)
            p_s = torch.matmul(keys[:, idx], state)
            proj_list.append(p_s)
            state = d_to_0[:, idx, -1:].unsqueeze(-1) * state + torch.matmul(
                keys[:, idx].transpose(-1, -2), z_v[:, idx] + torch.matmul(z_k[:, idx], p_s)
            )

        all_states = torch.stack(states_list, dim=1)
        all_proj = torch.stack(proj_list, dim=1)
        c_actual = c_v + torch.matmul(c_k, all_proj)
        a_actual = a_v + torch.matmul(a_k, all_proj)

        qk = torch.matmul(qc, keys.transpose(-1, -2))
        qk_prev, qk_curr = qk[..., :-1], qk[..., 1:]
        out = (
            d_to_0.unsqueeze(-1) * torch.matmul(qc, all_states)
            + torch.matmul(decay * qk_prev, c_actual)
            + qk_curr.diagonal(dim1=-2, dim2=-1).unsqueeze(-1) * a_actual
        )
        out_trim = out.reshape(bh, n_pad, dv)[:, :seq_len, :].to(orig_dtype)
        if return_state:
            return out_trim, state, final_prev_k
        return out_trim


def cda_train(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    gamma: torch.Tensor,
    beta: torch.Tensor,
    mu: torch.Tensor,
    chunk_size: int = 64,
    ckpt_chunks: int = 8,
    tau: float = DEFAULT_TAU,
) -> torch.Tensor:
    """Compute the same sequence outputs as cda_prefill with gradient checkpointing.

    Save the memory and key every ckpt_chunks chunks and recompute intervening
    operations on the backward pass. All six inputs can receive gradients.
    """
    if chunk_size < 1 or ckpt_chunks < 1:
        raise ValueError("chunk_size and ckpt_chunks must be positive")
    bh, seq_len, d = q.shape
    dv = v.shape[-1]
    orig_dtype = q.dtype
    wd = torch.float64 if orig_dtype == torch.float64 else torch.float32

    macro_len = chunk_size * ckpt_chunks
    if seq_len <= macro_len or not torch.is_grad_enabled():
        return cda_prefill(q, k, v, gamma, beta, mu, chunk_size=chunk_size, tau=tau)

    state = torch.zeros(bh, d, dv, dtype=wd, device=q.device)
    prev_k = torch.zeros(bh, d, dtype=wd, device=q.device)
    outs: List[torch.Tensor] = []

    def _blk_fn(qb, kb, vb, gb, bb, mb, st_in, pk_in):
        return cda_prefill(
            qb, kb, vb, gb, bb, mb,
            chunk_size=chunk_size, tau=tau,
            init_state=st_in, init_prev_k=pk_in, return_state=True,
        )

    for s0 in range(0, seq_len, macro_len):
        s1 = min(seq_len, s0 + macro_len)
        ob, state, prev_k = torch.utils.checkpoint.checkpoint(
            _blk_fn,
            q[:, s0:s1], k[:, s0:s1], v[:, s0:s1],
            gamma[:, s0:s1], beta[:, s0:s1], mu[:, s0:s1],
            state, prev_k,
            use_reentrant=False,
        )
        outs.append(ob)
    return torch.cat(outs, dim=1)


def cda_step(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    gamma: torch.Tensor,
    beta: torch.Tensor,
    mu: torch.Tensor,
    state: torch.Tensor,
    prev_key: torch.Tensor,
    tau: float = DEFAULT_TAU,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Read a token and return (output, updated memory, normalized key).

    q, k and prev_key have shape [B, K], v has shape [B, V], and each gate
    has shape [B]. For a new sequence, initialize state [B, K, V] and prev_key
    to zeros. Use FP32 memory for BF16 inputs. Pass both returned tensors to
    the next step, keeping the head order unchanged.
    """
    orig_dtype = q.dtype
    wd = state.dtype
    with torch.amp.autocast("cuda", enabled=False):
        qf, kf, vf = q.to(wd), k.to(wd), v.to(wd)
        gf = torch.clamp(gamma.to(wd), min=1e-12).view(-1, 1, 1)
        bf = torch.clamp(beta.to(wd), 0.0, 1.999)
        mf = mu.to(wd)
        st = state
        pk = prev_key

        kn = torch.linalg.vector_norm(kf, ord=2, dim=-1, keepdim=True)
        valid = kn >= 1e-12
        kh = torch.where(valid, kf / torch.clamp(kn, min=1e-12), torch.zeros_like(kf))
        vs = valid.squeeze(-1)
        rt = torch.where(vs, bf / (2.0 - bf), torch.zeros_like(bf)).unsqueeze(-1)
        mt = torch.where(vs, mf, torch.zeros_like(mf)).unsqueeze(-1)

        pair_ok = (pk.square().sum(-1, keepdim=True) > 0.5) & (kh.square().sum(-1, keepdim=True) > 0.5)
        rho = (kh * pk).sum(-1, keepdim=True)
        p_perp = pk - rho * kh
        p2 = p_perp.square().sum(-1, keepdim=True)
        inv_d = torch.where(pair_ok, torch.rsqrt(tau * tau + p2), torch.zeros_like(p2))
        ut = p_perp * inv_d
        st2 = p2 * (inv_d * inv_d)

        inv_delta = 1.0 / (1.0 + rt + (mt * mt) * st2)
        s_dec = gf * st
        proj_k = torch.einsum("bd,bdv->bv", kh, s_dec)
        proj_u = torch.einsum("bd,bdv->bv", ut, s_dec)

        a11 = 2.0 * inv_delta * (rt + (mt * mt) * st2)
        a12 = 2.0 * inv_delta * mt
        a21 = -2.0 * inv_delta * mt
        a22 = 2.0 * inv_delta * (mt * mt)
        b_1 = 2.0 * rt * inv_delta
        b_2 = 2.0 * rt * mt * inv_delta

        y1 = b_1 * vf - (a11 * proj_k + a12 * proj_u)
        y2 = b_2 * vf - (a21 * proj_k + a22 * proj_u)
        st_new = s_dec + torch.einsum("bd,bv->bdv", kh, y1) + torch.einsum("bd,bv->bdv", ut, y2)
        out1 = torch.einsum("bd,bdv->bv", qf, st_new).to(orig_dtype)
        # If invalid key, preserve prev_key=0 matching piecewise rule
        return out1, st_new, kh


def surgical_cda_replay(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    gamma: torch.Tensor,
    beta: torch.Tensor,
    mu: torch.Tensor,
    mode: str = "full",
    mask: Optional[torch.Tensor] = None,
    tau: float = DEFAULT_TAU,
) -> torch.Tensor:
    assert mode in {"full", "no_R_old", "transpose_R_old", "no_R_write", "zero_m"}
    bh, seq_len, d = q.shape
    dv = v.shape[-1]
    orig_dtype = q.dtype
    wd = torch.float64 if orig_dtype == torch.float64 else torch.float32
    if mask is None:
        mask = torch.ones((bh, seq_len), dtype=torch.bool, device=q.device)

    with torch.amp.autocast("cuda", enabled=False):
        qf, kf, vf = q.to(wd), k.to(wd), v.to(wd)
        gf = torch.clamp(gamma.to(wd), min=1e-12)
        bf = torch.clamp(beta.to(wd), 0.0, 1.999)
        mf = mu.to(wd)
        if mode == "zero_m":
            mf = torch.where(mask, torch.zeros_like(mf), mf)

        kn = torch.linalg.vector_norm(kf, ord=2, dim=-1, keepdim=True)
        ok = kn >= 1e-12
        kh = torch.where(ok, kf / torch.clamp(kn, min=1e-12), torch.zeros_like(kf))
        kp = torch.cat([kh.new_zeros(bh, 1, d), kh[:, :-1, :]], dim=1)
        pair_ok = (kp.square().sum(-1, keepdim=True) > 0.5) & (kh.square().sum(-1, keepdim=True) > 0.5)
        rho = (kp * kh).sum(-1, keepdim=True)
        p = kp - rho * kh
        inv_d = torch.where(pair_ok, torch.rsqrt(tau * tau + p.square().sum(-1, keepdim=True)), torch.zeros_like(rho))
        u = p * inv_d

        ok_f = ok.to(wd)
        z = u * mf.unsqueeze(-1) * ok_f
        ell2 = 1.0 + z.square().sum(-1, keepdim=True)
        r = (bf / (2.0 - bf)).unsqueeze(-1) * ok_f
        b_step = 2.0 * r / (r + ell2)

        state = kh.new_zeros(bh, d, dv)
        outs = []
        for i in range(seq_len):
            a = kh[:, i, :]
            h = z[:, i, :]
            nn_minus = a - h
            old = state * gf[:, i].view(bh, 1, 1)
            read_nn = torch.einsum("bd,bdv->bv", nn_minus, old)
            old_delta = old - torch.einsum("bd,bv->bdv", nn_minus, (b_step[:, i] / ell2[:, i]) * read_nn)

            ca = torch.einsum("bd,bdv->bv", a, old_delta)
            fh = torch.einsum("bd,bdv->bv", h, old_delta)
            inv_e2 = (1.0 / ell2[:, i]).unsqueeze(-1)
            if mode == "transpose_R_old":
                rot_fwd = old_delta + 2.0 * (
                    torch.einsum("bd,bv->bdv", h, ca - fh)
                    - torch.einsum("bd,bv->bdv", a, (ell2[:, i] - 1.0) * ca + fh)
                ) * inv_e2
                rot_rev = old_delta + 2.0 * (
                    torch.einsum("bd,bv->bdv", -h, ca + fh)
                    - torch.einsum("bd,bv->bdv", a, (ell2[:, i] - 1.0) * ca - fh)
                ) * inv_e2
                rotated = torch.where(mask[:, i].view(bh, 1, 1), rot_rev, rot_fwd)
            elif mode == "no_R_old":
                rot_fwd = old_delta + 2.0 * (
                    torch.einsum("bd,bv->bdv", h, ca - fh)
                    - torch.einsum("bd,bv->bdv", a, (ell2[:, i] - 1.0) * ca + fh)
                ) * inv_e2
                rotated = torch.where(mask[:, i].view(bh, 1, 1), old_delta, rot_fwd)
            else:
                rotated = old_delta + 2.0 * (
                    torch.einsum("bd,bv->bdv", h, ca - fh)
                    - torch.einsum("bd,bv->bdv", a, (ell2[:, i] - 1.0) * ca + fh)
                ) * inv_e2

            write_vec = torch.where(mask[:, i].view(bh, 1), nn_minus, a + h) if mode == "no_R_write" else (a + h)
            state = rotated + torch.einsum("bd,bv->bdv", write_vec, b_step[:, i] * vf[:, i, :])
            outs.append(torch.einsum("bd,bdv->bv", qf[:, i, :], state))
        return torch.stack(outs, dim=1).to(orig_dtype)


if __name__ == "__main__":
    torch.manual_seed(2026)
    bh, n, d, dv = 3, 73, 16, 12
    q = torch.randn(bh, n, d, dtype=torch.float64)
    k = torch.randn(bh, n, d, dtype=torch.float64)
    v = torch.randn(bh, n, dv, dtype=torch.float64)
    g = torch.rand(bh, n, dtype=torch.float64).clamp(0.5, 0.999)
    gv = torch.rand(bh, n, d, dtype=torch.float64).clamp(0.5, 0.999)
    b = torch.rand(bh, n, dtype=torch.float64) * 1.85
    m = (torch.rand(bh, n, dtype=torch.float64) - 0.5) * 4.0

    # Test Prefill (0..50) + Incremental Step (50..73) for ALL FOUR FAMILIES: GLA, GDN, KDA, CDA!
    split = 50

    # 1. GLA
    full_gla = three_pass_gla_masked_state(q, k, v, g, chunk_size=16)
    pf_gla, st_gla = three_pass_gla_masked_state(q[:, :split], k[:, :split], v[:, :split], g[:, :split], chunk_size=16, return_state=True)
    tl_gla = []
    for ti in range(split, n):
        o1, st_gla = step_gla_one(q[:, ti], k[:, ti], v[:, ti], g[:, ti], st_gla)
        tl_gla.append(o1)
    err_gla = (full_gla - torch.cat([pf_gla, torch.stack(tl_gla, 1)], 1)).abs().max().item()

    # 2. GDN
    full_gdn = three_pass_gdn_state(q, k, v, g, b, chunk_size=16)
    pf_gdn, st_gdn = three_pass_gdn_state(q[:, :split], k[:, :split], v[:, :split], g[:, :split], b[:, :split], chunk_size=16, return_state=True)
    tl_gdn = []
    for ti in range(split, n):
        o1, st_gdn = step_gdn_one(q[:, ti], k[:, ti], v[:, ti], g[:, ti], b[:, ti], st_gdn)
        tl_gdn.append(o1)
    err_gdn = (full_gdn - torch.cat([pf_gdn, torch.stack(tl_gdn, 1)], 1)).abs().max().item()

    # 3. KDA
    full_kda = three_pass_kda_state(q, k, v, gv, b, chunk_size=16)
    pf_kda, st_kda = three_pass_kda_state(q[:, :split], k[:, :split], v[:, :split], gv[:, :split], b[:, :split], chunk_size=16, return_state=True)
    tl_kda = []
    for ti in range(split, n):
        o1, st_kda = step_kda_one(q[:, ti], k[:, ti], v[:, ti], gv[:, ti], b[:, ti], st_kda)
        tl_kda.append(o1)
    err_kda = (full_kda - torch.cat([pf_kda, torch.stack(tl_kda, 1)], 1)).abs().max().item()

    # 4. CDA
    full_cda = cda_prefill(q, k, v, g, b, m, chunk_size=16)
    pf_cda, st_cda, pk_cda = cda_prefill(q[:, :split], k[:, :split], v[:, :split], g[:, :split], b[:, :split], m[:, :split], chunk_size=16, return_state=True)
    tl_cda = []
    for ti in range(split, n):
        o1, st_cda, pk_cda = cda_step(q[:, ti], k[:, ti], v[:, ti], g[:, ti], b[:, ti], m[:, ti], st_cda, pk_cda)
        tl_cda.append(o1)
    err_cda = (full_cda - torch.cat([pf_cda, torch.stack(tl_cda, 1)], 1)).abs().max().item()

    print(f"Prefill+StepN=1 FP64 max errors -> GLA={err_gla:.2e} | GDN={err_gdn:.2e} | KDA={err_kda:.2e} | CDA={err_cda:.2e}")
    assert max(err_gla, err_gdn, err_kda, err_cda) < 1e-12
    print("ALL 4 FAMILIES (GLA, GDN, KDA, CDA) INCREMENTAL STATEFUL DECODE PASSED TO <1e-12!")
