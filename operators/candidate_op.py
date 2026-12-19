"""Cayley Delta Attention (CDA) Sequence Operator — Reference & Chunkwise Parallel Forms.

Implements the bare sequence operator T_theta(X) via the damped two-plane Cayley recurrence:
  (I + G_t) S_t = (I - G_t) gamma_t S_{t-1} + 2 r_t k_hat_t v_t^T,   o_t = S_t^T q_t
where:
  k_hat_t = k_t / ||k_t||_2  (masked to 0 when ||k_t||_2 < eps so k_t = 0 => S_t = gamma_t S_{t-1})
  p_t     = (I - k_hat_t k_hat_t^T) k_hat_{t-1}
  u_t     = p_t / sqrt(tau^2 + ||p_t||_2^2)
  G_t     = r_t k_hat_t k_hat_t^T + m_t (k_hat_t u_t^T - u_t k_hat_t^T)

Strictly 3 Core Free Variables per Head and Step:
  1. gamma_t in (0, 1] : Scalar memory retention gate
  2. beta_t  in [0, 2) : Symmetric delta erasure/write rate (r_t = beta_t / (2 - beta_t) >= 0)
  3. m_t     in R      : Skew-symmetric plane rotation rate on span(k_hat_t, u_t)
with precision-matched damping constant tau = 2^{-b/2} (b=7 => tau = 2^{-3.5} in BF16).
"""
from __future__ import annotations

from typing import List, Optional, Tuple

import torch
import torch.nn.functional as F


DEFAULT_TAU: float = 0.08838834764831845  # 2^{-3.5}, calibrated to BF16 b=7 mantissa half-band
DEFAULT_MU_RATIO: float = 1.0             # Default plane-rotation coupling when mu is omitted


def _prepare_parameters(
    k: torch.Tensor,
    beta: torch.Tensor,
    mu: Optional[torch.Tensor],
    eps: float = 1e-12,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Normalize keys with zero-key masking and map (beta, mu) -> (k_hat, r_t, m_t, write_num_t).

    Preserves FP64 precision when `k.dtype == torch.float64`, and promotes BF16/FP16 to FP32
    before norm/division so BF16 never rounds 1.999999 up to 2.0.
    Strictly 3 core free variables: write_num_t is locked identically to 2 * r_t.
    When ||k_t||_2 < eps, valid=0 masks k_hat_t=0, r_t=0, m_t=0 so G_t=0 => S_t = gamma_t S_{t-1}.
    """
    calc_dtype = torch.float64 if k.dtype == torch.float64 else torch.float32
    k_calc = k.to(calc_dtype)
    raw_norm = torch.linalg.vector_norm(k_calc, ord=2, dim=-1, keepdim=True)
    valid = raw_norm >= eps
    k_hat = torch.where(valid, (k_calc / raw_norm.clamp(min=eps)).to(k.dtype), torch.zeros_like(k))
    valid_s = valid.squeeze(-1).to(k.dtype)

    beta_f = torch.clamp(beta.to(calc_dtype), min=0.0, max=1.999)
    r_t = (beta_f / (2.0 - beta_f)).to(k.dtype) * valid_s
    m_raw = (DEFAULT_MU_RATIO * beta_f).to(k.dtype) if mu is None else mu.to(k.dtype)
    m_t = m_raw * valid_s
    write_num_t = 2.0 * r_t
    return k_hat, r_t, m_t, write_num_t


def state_fn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    gamma: torch.Tensor,
    beta: torch.Tensor,
    mu: Optional[torch.Tensor] = None,
    tau: float = DEFAULT_TAU,
    init_state: Optional[torch.Tensor] = None,
    init_prev_k: Optional[torch.Tensor] = None,
    return_prev_k: bool = False,
):
    """Reference token-level recurrence returning `(out, final_state)` (or `(out, final_state, final_prev_k)`)."""
    bsz, seq_len, dk = q.shape
    dv = v.shape[-1]
    k_hat, r_all, m_all, wnum_all = _prepare_parameters(k, beta, mu)
    gamma_eff = torch.clamp(gamma, min=1e-12)

    state = (
        torch.zeros(bsz, dk, dv, dtype=q.dtype, device=q.device)
        if init_state is None
        else init_state.clone()
    )
    prev_k = (
        torch.zeros(bsz, dk, dtype=q.dtype, device=q.device)
        if init_prev_k is None
        else init_prev_k.clone()
    )
    tau_sq = tau * tau
    outs: List[torch.Tensor] = []

    for t in range(seq_len):
        qt = q[:, t, :]                         # [B, Dk]
        kt = k_hat[:, t, :]                     # [B, Dk]
        vt = v[:, t, :]                         # [B, Dv]
        gt = gamma_eff[:, t].view(bsz, 1, 1)    # [B, 1, 1]
        rt = r_all[:, t].view(bsz, 1)           # [B, 1]
        mt = m_all[:, t].view(bsz, 1)           # [B, 1]
        wnum = wnum_all[:, t].view(bsz, 1)      # [B, 1]

        prev_ok = prev_k.square().sum(dim=-1, keepdim=True) > 0.5
        curr_ok = kt.square().sum(dim=-1, keepdim=True) > 0.5
        pair_ok = prev_ok & curr_ok
        rho = (kt * prev_k).sum(dim=-1, keepdim=True)          # [B, 1]
        p_perp = prev_k - rho * kt                             # [B, Dk]
        p_norm_sq = (p_perp * p_perp).sum(dim=-1, keepdim=True)
        inv_denom = torch.where(pair_ok, torch.rsqrt(tau_sq + p_norm_sq), torch.zeros_like(p_norm_sq))
        ut = p_perp * inv_denom                                # [B, Dk]
        st_sq = p_norm_sq * (inv_denom * inv_denom)            # [B, 1]

        delta = 1.0 + rt + (mt * mt) * st_sq                   # [B, 1]
        inv_delta = 1.0 / delta

        s_dec = gt * state                                     # [B, Dk, Dv]
        proj_k = torch.einsum("bd,bdv->bv", kt, s_dec)         # [B, Dv]
        proj_u = torch.einsum("bd,bdv->bv", ut, s_dec)         # [B, Dv]

        a11 = 2.0 * inv_delta * (rt + (mt * mt) * st_sq)
        a12 = 2.0 * inv_delta * mt
        a21 = -2.0 * inv_delta * mt
        a22 = 2.0 * inv_delta * (mt * mt)

        b1 = wnum * inv_delta
        b2 = wnum * mt * inv_delta

        y1 = b1 * vt - (a11 * proj_k + a12 * proj_u)           # [B, Dv]
        y2 = b2 * vt - (a21 * proj_k + a22 * proj_u)           # [B, Dv]

        state = s_dec + torch.einsum("bd,bv->bdv", kt, y1) + torch.einsum("bd,bv->bdv", ut, y2)
        outs.append(torch.einsum("bd,bdv->bv", qt, state))
        prev_k = kt

    out_full = torch.stack(outs, dim=1)
    if return_prev_k:
        return out_full, state, prev_k
    return out_full, state


def step_fn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    gamma: torch.Tensor,
    beta: torch.Tensor,
    mu: Optional[torch.Tensor] = None,
    tau: float = DEFAULT_TAU,
) -> torch.Tensor:
    """Token-level recurrence compatible with `verify_operator.py`."""
    return state_fn(q, k, v, gamma, beta, mu=mu, tau=tau)[0]


def chunk_state_fn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    gamma: torch.Tensor,
    beta: torch.Tensor,
    chunk_size: int = 32,
    mu: Optional[torch.Tensor] = None,
    tau: float = DEFAULT_TAU,
    init_state: Optional[torch.Tensor] = None,
    init_prev_k: Optional[torch.Tensor] = None,
    return_prev_k: bool = False,
):
    """(C+1)-Key Shared-Basis Chunkwise Compact-WY Parallel Form supporting arbitrary `seq_len >= 1`
    via neutral zero-key / unit-decay tail padding and optional `return_prev_k`."""
    bsz, seq_len, dk = q.shape
    dv = v.shape[-1]
    assert seq_len >= 1 and chunk_size >= 4 and (chunk_size & (chunk_size - 1)) == 0

    orig_dtype = q.dtype
    work_dtype = torch.float64 if orig_dtype == torch.float64 else torch.float32

    qw = q.to(work_dtype)
    kw = k.to(work_dtype)
    vw = v.to(work_dtype)
    gw = torch.clamp(gamma.to(work_dtype), min=1e-12)
    bw = beta.to(work_dtype)
    muw = (
        mu.to(work_dtype)
        if mu is not None
        else DEFAULT_MU_RATIO * bw.clamp(0.0, 1.999)
    )

    k_hat_unpadded, _, _, _ = _prepare_parameters(kw, bw, muw)
    final_prev_k = k_hat_unpadded[:, seq_len - 1, :]

    pad = (chunk_size - (seq_len % chunk_size)) % chunk_size
    if pad > 0:
        qw = F.pad(qw, (0, 0, 0, pad))
        kw = F.pad(kw, (0, 0, 0, pad))
        vw = F.pad(vw, (0, 0, 0, pad))
        gw = F.pad(gw, (0, pad), value=1.0)
        bw = F.pad(bw, (0, pad), value=0.0)
        muw = F.pad(muw, (0, pad), value=0.0)

    k_hat, r_all, m_all, wnum_all = _prepare_parameters(kw, bw, muw)

    c_len = chunk_size
    two_c = 2 * c_len
    num_chunks = qw.shape[1] // c_len
    tau_sq = tau * tau

    state = (
        torch.zeros(bsz, dk, dv, dtype=work_dtype, device=q.device)
        if init_state is None
        else init_state.to(work_dtype).clone()
    )
    prev_k = (
        torch.zeros(bsz, 1, dk, dtype=work_dtype, device=q.device)
        if init_prev_k is None
        else init_prev_k.to(work_dtype).view(bsz, 1, dk).clone()
    )

    eye_2c = torch.eye(two_c, dtype=work_dtype, device=q.device).unsqueeze(0)
    tril_strict_c = torch.tril(torch.ones(c_len, c_len, dtype=torch.bool, device=q.device), diagonal=-1)
    tril_causal_c = torch.tril(torch.ones(c_len, c_len, dtype=torch.bool, device=q.device), diagonal=0)

    out_chunks: List[torch.Tensor] = []

    for c in range(num_chunks):
        s0, s1 = c * c_len, (c + 1) * c_len
        qc = qw[:, s0:s1, :]                    # [B, C, Dk]
        kc = k_hat[:, s0:s1, :]                 # [B, C, Dk]
        vc = vw[:, s0:s1, :]                    # [B, C, Dv]
        gc = gw[:, s0:s1]                       # [B, C]
        rc = r_all[:, s0:s1]                    # [B, C]
        mc = m_all[:, s0:s1]                    # [B, C]
        wnum_c = wnum_all[:, s0:s1]             # [B, C]

        k_tilde = torch.cat([prev_k, kc], dim=1)                    # [B, C+1, Dk]
        gram_kk = torch.matmul(k_tilde, k_tilde.transpose(-1, -2))  # [B, C+1, C+1]
        gram_qk = torch.matmul(qc, k_tilde.transpose(-1, -2))       # [B, C, C+1]

        idx_t = torch.arange(c_len, device=q.device)
        rho = gram_kk[:, idx_t + 1, idx_t]                          # [B, C]
        prev_norm_sq = gram_kk[:, idx_t, idx_t]                     # [B, C]
        curr_norm_sq = gram_kk[:, idx_t + 1, idx_t + 1]             # [B, C] (1 if valid, 0 if zero-key)
        # Explicit residual vector p_perp = k_{t-1} - rho_t * k_t avoids 1 - rho^2 catastrophic cancellation!
        p_perp_c = k_tilde[:, :-1, :] - rho.unsqueeze(-1) * kc      # [B, C, Dk]
        p_norm_sq = (p_perp_c * p_perp_c).sum(dim=-1)               # [B, C]
        pair_ok = (prev_norm_sq > 0.5) & (curr_norm_sq > 0.5)
        xi = torch.where(pair_ok, torch.rsqrt(tau_sq + p_norm_sq), torch.zeros_like(p_norm_sq))
        xi_rho = xi * rho                                           # [B, C]
        st_sq = p_norm_sq * (xi * xi)                               # [B, C]

        delta = 1.0 + rc + (mc * mc) * st_sq                        # [B, C]
        inv_delta = 1.0 / delta
        a11 = 2.0 * inv_delta * (rc + (mc * mc) * st_sq)
        a12 = 2.0 * inv_delta * mc
        a21 = -2.0 * inv_delta * mc
        a22 = 2.0 * inv_delta * (mc * mc)
        b1 = wnum_c * inv_delta
        b2 = wnum_c * mc * inv_delta

        cum_log_g = torch.cumsum(torch.log(torch.clamp(gc, min=1e-12)), dim=-1)  # [B, C]
        g_to_0 = torch.exp(cum_log_g)                                            # [B, C]
        diff_log = (cum_log_g.unsqueeze(-1) - cum_log_g.unsqueeze(-2)).masked_fill(
            ~tril_causal_c.unsqueeze(0), -1e9
        )
        g_pair = torch.exp(diff_log) * tril_causal_c.unsqueeze(0).to(work_dtype)  # [B, C, C]
        g_strict = g_pair * tril_strict_c.unsqueeze(0).to(work_dtype)             # [B, C, C]

        k_dot_k = gram_kk[:, 1:, 1:]
        k_dot_prev = gram_kk[:, 1:, :-1]
        prev_dot_k = gram_kk[:, :-1, 1:]
        prev_dot_prev = gram_kk[:, :-1, :-1]

        ee_00 = k_dot_k
        ee_01 = xi.unsqueeze(1) * k_dot_prev - xi_rho.unsqueeze(1) * k_dot_k
        ee_10 = xi.unsqueeze(2) * prev_dot_k - xi_rho.unsqueeze(2) * k_dot_k
        ee_11 = (
            xi.unsqueeze(2) * (xi.unsqueeze(1) * prev_dot_prev - xi_rho.unsqueeze(1) * prev_dot_k)
            - xi_rho.unsqueeze(2) * ee_01
        )

        l_00 = g_strict * (a11.unsqueeze(-1) * ee_00 + a12.unsqueeze(-1) * ee_10)
        l_01 = g_strict * (a11.unsqueeze(-1) * ee_01 + a12.unsqueeze(-1) * ee_11)
        l_10 = g_strict * (a21.unsqueeze(-1) * ee_00 + a22.unsqueeze(-1) * ee_10)
        l_11 = g_strict * (a21.unsqueeze(-1) * ee_01 + a22.unsqueeze(-1) * ee_11)

        l_blocks = torch.stack(
            [
                torch.stack([l_00, l_01], dim=-1),
                torch.stack([l_10, l_11], dim=-1),
            ],
            dim=-2,
        )
        l_mat = l_blocks.permute(0, 1, 3, 2, 4).reshape(bsz, two_c, two_c)

        p_tilde = torch.matmul(k_tilde, state)                      # [B, C+1, Dv]
        proj_k0 = p_tilde[:, 1:, :]                                 # [B, C, Dv]
        proj_u0 = xi.unsqueeze(-1) * p_tilde[:, :-1, :] - xi_rho.unsqueeze(-1) * p_tilde[:, 1:, :]

        rhs_0 = b1.unsqueeze(-1) * vc - (g_to_0.unsqueeze(-1) * (a11.unsqueeze(-1) * proj_k0 + a12.unsqueeze(-1) * proj_u0))
        rhs_1 = b2.unsqueeze(-1) * vc - (g_to_0.unsqueeze(-1) * (a21.unsqueeze(-1) * proj_k0 + a22.unsqueeze(-1) * proj_u0))
        rhs = torch.stack([rhs_0, rhs_1], dim=2).reshape(bsz, two_c, dv)

        lhs = eye_2c.expand(bsz, -1, -1) + l_mat
        y_mat = torch.linalg.solve_triangular(lhs, rhs, upper=False, unitriangular=True)
        y_pair = y_mat.view(bsz, c_len, 2, dv)
        y0 = y_pair[:, :, 0, :]
        y1 = y_pair[:, :, 1, :]

        qk_k = gram_qk[:, :, 1:]
        qk_u = xi.unsqueeze(1) * gram_qk[:, :, :-1] - xi_rho.unsqueeze(1) * qk_k
        m_k = g_pair * qk_k
        m_u = g_pair * qk_u
        oc = g_to_0.unsqueeze(-1) * torch.matmul(qc, state) + torch.matmul(m_k, y0) + torch.matmul(m_u, y1)
        out_chunks.append(oc.to(orig_dtype))

        g_end = torch.exp(cum_log_g[:, -1:] - cum_log_g).unsqueeze(-1)
        y0_scaled = g_end * y0
        y1_scaled = g_end * y1

        z_tilde = torch.zeros(bsz, c_len + 1, dv, dtype=work_dtype, device=q.device)
        z_tilde[:, 1:, :] = y0_scaled - xi_rho.unsqueeze(-1) * y1_scaled
        z_tilde[:, :-1, :] = z_tilde[:, :-1, :] + xi.unsqueeze(-1) * y1_scaled

        state = g_to_0[:, -1:].unsqueeze(-1) * state + torch.matmul(k_tilde.transpose(-1, -2), z_tilde)
        prev_k = kc[:, -1:, :]

    out_trimmed = torch.cat(out_chunks, dim=1)[:, :seq_len, :].to(orig_dtype)
    if return_prev_k:
        return out_trimmed, state.to(orig_dtype), final_prev_k.to(orig_dtype)
    return out_trimmed, state.to(orig_dtype)


def chunk_fn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    gamma: torch.Tensor,
    beta: torch.Tensor,
    chunk_size: int = 32,
    mu: Optional[torch.Tensor] = None,
    tau: float = DEFAULT_TAU,
) -> torch.Tensor:
    """Chunkwise parallel form compatible with `verify_operator.py`."""
    return chunk_state_fn(
        q, k, v, gamma, beta, chunk_size=chunk_size, mu=mu, tau=tau
    )[0]
