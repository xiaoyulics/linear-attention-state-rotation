#!/usr/bin/env python3
"""ASTRA Wave-4 Mechanistic & Competitive Closure Suite (`w4_mech_ckda`):
  1. Independent 10,000-Sample Holdout Oriented Two-Slot Swap ((X, Y) -> (-Y, X)) across all 8 operator classes:
     `gla`, `gdn_psd`, `kda`, `gdn_refl`, `gdn_2step_psd`, `ckda` (signed channel gates in [-1,1] + beta in [0,2]),
     `deltaprod2_refl`, and `cda` — reporting holdout NMSE AND exact 2D operator Frobenius loss 0.5*||M - J||_F^2.
  2. Train all eight operators from scratch with shared minibatches and an isolated checkpoint directory.
     Model-specific parameter shapes can still differ. No earlier checkpoints are loaded.
  3. Granular Causal Rotation-Factor Replay on Frozen `CDA` Checkpoints across ALL 6 depths h in [1, 2, 3, 4, 6, 8]:
     - `full`
     - `no_R_write` (all steps)
     - `no_R_old_query_path` (ONLY the h PTR_DST tokens on the true causal query chain!)
     - `no_R_old_other_chains_all` (ALL 3h PTR_DST tokens on the 3 non-queried chains!)
     - `no_R_old_other_chain_matched` (count-matched h PTR_DST tokens on 1 non-queried chain, shared across pair)
     - `no_R_old_energy_matched` (per hop l, distractor PTR_DST with closest ||(R_t - I) old_t||_F to query PTR_DST!)
     - `reverse_R_old_query_path` (replace R_t -> R_t^T on the h query-path PTR_DST tokens!)
     - Single-Edge Surgical Removal Heatmap Accuracy(h, edge=l) for h=4 (l=1..4) and h=6 (l=1..6):
       query-chain single edge l vs. distractor-chain single edge l!
"""
from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for p in (str(HERE), str(ROOT), str(ROOT / "code"), str(ROOT / "docs" / "cda_redteam_20261216")):
    if p not in sys.path:
        sys.path.insert(0, p)

from katana_k1_fineweb_pretrain import (
    DEFAULT_TAU,
    three_pass_deltaproduct2,
    three_pass_fcm,
    three_pass_gdn,
    three_pass_gla,
    three_pass_kda,
)

NUM_ROLES = 5
NUM_VARS = 48
NUM_VALS = 16
FEAT_DIM = NUM_ROLES + NUM_VARS + NUM_VALS


# ==============================================================================
# 1. Exact Signed-Channel Complex KDA Scan & Extended Rotation-Factor Replay
# ==============================================================================

def ckda_signed_scan(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, g_signed: torch.Tensor, beta: torch.Tensor
) -> torch.Tensor:
    """Exact sequential scan for Complex KDA with signed real channel gates g_t in (-1, 1)^{d_h}
    and extended delta step beta_t in (0, 2):
        S_t = (I - beta_t k_hat_t k_hat_t^T)(Diag(g_t) S_{t-1}) + beta_t k_hat_t v_t^T,  o_t = S_t^T q_t.
    """
    bh, seq_len, d = q.shape
    dv = v.shape[-1]
    orig_dtype = q.dtype
    qf, kf, vf, gf, bf = [x.float() for x in (q, k, v, g_signed, beta)]
    kn = kf.norm(dim=-1, keepdim=True)
    ok = kn >= 1e-12
    kh = torch.where(ok, kf / kn.clamp_min(1e-12), torch.zeros_like(kf))
    bf = torch.where(ok.squeeze(-1), bf, torch.zeros_like(bf))

    state = kf.new_zeros(bh, d, dv)
    outs = []
    for t_ix in range(seq_len):
        kt = kh[:, t_ix]                      # [B, d]
        gt = gf[:, t_ix].unsqueeze(-1)        # [B, d, 1]
        bt = bf[:, t_ix].view(bh, 1, 1)       # [B, 1, 1]
        vt = vf[:, t_ix]                      # [B, dv]
        qt = qf[:, t_ix]                      # [B, d]

        s_dec = gt * state
        proj = (kt.unsqueeze(-1) * s_dec).sum(dim=1, keepdim=True)  # [B, 1, dv]
        state = s_dec - bt * (kt.unsqueeze(-1) * proj) + bt * (kt.unsqueeze(-1) * vt.unsqueeze(1))
        outs.append((qt.unsqueeze(-1) * state).sum(dim=1))
    return torch.stack(outs, dim=1).to(orig_dtype)


@torch.no_grad()
def rotation_factor_replay_ext(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    gamma: torch.Tensor,
    beta: torch.Tensor,
    mu: torch.Tensor,
    mode: str = "full",
    mask: Optional[torch.Tensor] = None,
    tau: float = DEFAULT_TAU,
    return_rot_energy: bool = False,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Extended rotation-factor replay supporting:
      - `full`
      - `no_R_old`      : replace R_t -> I on old tilted-delta state at masked steps
      - `no_R_write`    : replace R_t -> I on new write at masked steps
      - `reverse_R_old` : replace R_t -> R_t^T (invert rotation direction!) on old state at masked steps
      - `return_rot_energy`: returns step-wise ||(R_t - I) * old_t||_F for energy-matched control selection!
    """
    assert mode in {"full", "no_R_old", "no_R_write", "reverse_R_old"}
    n, l, d = k.shape
    dv = v.shape[-1]
    q0, k0, v0, g, be, m = [a.float() for a in (q, k, v, gamma, beta, mu)]
    if mask is None:
        mask = torch.ones_like(m, dtype=torch.bool)

    norm = k0.norm(dim=-1, keepdim=True)
    ok = norm >= 1e-12
    kh = torch.where(ok, k0 / norm.clamp_min(1e-12), torch.zeros_like(k0))
    prev = kh.new_zeros(n, d)
    kp = torch.cat((prev[:, None, :], kh[:, :-1, :]), dim=1)
    prev_ok = kp.square().sum(-1, keepdim=True) > 0.5
    pair_ok = ok & prev_ok
    p = kp - (kp * kh).sum(-1, keepdim=True) * kh
    inv_d = torch.where(pair_ok, torch.rsqrt(tau * tau + p.square().sum(-1, keepdim=True)), torch.zeros_like(norm))
    u = p * inv_d

    z = u * m[..., None] * ok
    ell2 = 1.0 + z.square().sum(-1, keepdim=True)
    be_c = be.clamp(0.0, 1.999)[..., None]
    r = (be_c / (2.0 - be_c)) * ok
    b = 2.0 * r / (r + ell2)

    state = kh.new_zeros(n, d, dv)
    ys = []
    rot_energies = kh.new_zeros(n, l) if return_rot_energy else None

    for i in range(l):
        a, h = kh[:, i], z[:, i]
        nn_v = a - h
        old = state * g[:, i, None, None]
        read_nn = (nn_v[:, :, None] * old).sum(1)
        old = old - (nn_v[:, :, None] * ((b[:, i] / ell2[:, i]) * read_nn)[:, None, :])

        c = (a[:, :, None] * old).sum(1)
        f = (h[:, :, None] * old).sum(1)
        delta_rot = 2.0 * (
            h[:, :, None] * (c - f)[:, None, :]
            - a[:, :, None] * ((ell2[:, i] - 1.0) * c + f)[:, None, :]
        ) / ell2[:, i, :, None]
        rotated = old + delta_rot

        if return_rot_energy:
            rot_energies[:, i] = delta_rot.square().sum(dim=(1, 2)).sqrt()

        if mode == "no_R_old":
            rotated = torch.where(mask[:, i, None, None], old, rotated)
        elif mode == "reverse_R_old":
            delta_rev = 2.0 * (
                (-h)[:, :, None] * (c + f)[:, None, :]
                - a[:, :, None] * ((ell2[:, i] - 1.0) * c - f)[:, None, :]
            ) / ell2[:, i, :, None]
            rotated = torch.where(mask[:, i, None, None], old + delta_rev, rotated)

        write = a + h
        if mode == "no_R_write":
            write = torch.where(mask[:, i, None], nn_v, write)

        state = rotated + write[:, :, None] * (b[:, i] * v0[:, i])[:, None, :]
        ys.append((q0[:, i, :, None] * state).sum(1))

    return torch.stack(ys, dim=1).to(q.dtype), rot_energies


# ==============================================================================
# 2. Holdout Oriented Two-Value Swap ((X, Y) -> (-Y, X), 10,000 Independent Pairs)
# ==============================================================================

def run_holdout_oriented_swap(device: torch.device, d_k: int = 32, d_v: int = 16, steps: int = 500) -> Dict[str, Any]:
    """Trains each single-step homogeneous family on 500 random batches and evaluates on an independent
    10,000-pair holdout set + computes exact 2D projected Frobenius loss 0.5*||U^T T U - J||_F^2!
    Note: KDA & CKDA use standard fixed coordinate basis mixed with random orthogonal pairs (via learned D-dim
    diagonal gate g_vec in (0, 1]^{d_k} for KDA and signed g_vec in (-1, 1)^{d_k} for CKDA).
    """
    arms = ["gla", "gdn_psd", "kda", "gdn_refl", "gdn_2step_psd", "ckda", "deltaprod2_refl", "cda"]
    out: Dict[str, Any] = {}

    # Fixed 10,000-sample holdout set
    g_hold = torch.Generator(device=device)
    g_hold.manual_seed(99999)
    n_hold = 10000
    q_orth_h, _ = torch.linalg.qr(torch.randn(n_hold, d_k, 2, generator=g_hold, device=device))
    ah_all, bh_all = q_orth_h[:, :, 0], q_orth_h[:, :, 1]
    xh_all = F.normalize(torch.randn(n_hold, d_v, generator=g_hold, device=device), dim=-1)
    yh_all = F.normalize(torch.randn(n_hold, d_v, generator=g_hold, device=device), dim=-1)

    for arm in arms:
        torch.manual_seed(2026)
        theta1 = nn.Parameter(torch.tensor(0.35, device=device))
        theta2 = nn.Parameter(torch.tensor(1.13, device=device))
        raw_gamma = nn.Parameter(torch.tensor(4.0, device=device))
        raw_beta1 = nn.Parameter(torch.tensor(2.0, device=device))
        raw_beta2 = nn.Parameter(torch.tensor(2.0, device=device))
        raw_mu = nn.Parameter(torch.tensor(-1.0, device=device))
        # Oracle diagonal gate parametrized in the 2D active plane (best possible case for KDA/CKDA!)
        raw_diag2 = nn.Parameter(torch.tensor([1.5, -1.5], device=device))
        opt = torch.optim.Adam([theta1, theta2, raw_gamma, raw_beta1, raw_beta2, raw_mu, raw_diag2], lr=3e-2)

        def _apply(a_k: torch.Tensor, b_k: torch.Tensor, s_in: torch.Tensor) -> torch.Tensor:
            gam = torch.sigmoid(raw_gamma)
            if arm == "gla":
                # Best possible positive diagonal gate IN the active (a, b) basis: g_a in (0,1], g_b in (0,1]
                ga, gb = torch.sigmoid(raw_diag2[0]), torch.sigmoid(raw_diag2[1])
                pa = (a_k.unsqueeze(-1) * s_in).sum(1, keepdim=True)
                pb = (b_k.unsqueeze(-1) * s_in).sum(1, keepdim=True)
                s_perp = s_in - a_k.unsqueeze(-1) * pa - b_k.unsqueeze(-1) * pb
                return s_perp + ga * a_k.unsqueeze(-1) * pa + gb * b_k.unsqueeze(-1) * pb
            elif arm in ("gdn_psd", "gdn_refl"):
                n1 = torch.cos(theta1) * a_k + torch.sin(theta1) * b_k
                bmax = 1.0 if arm == "gdn_psd" else 2.0
                b1 = bmax * torch.sigmoid(raw_beta1)
                return gam * (s_in - b1 * n1.unsqueeze(-1) * (n1.unsqueeze(-1) * s_in).sum(1, keepdim=True))
            elif arm in ("kda", "ckda"):
                # Best possible 2D channel gate (positive (0,1]^2 for KDA, signed (-1,1)^2 for CKDA) followed by rank-1 delta!
                if arm == "kda":
                    ga, gb = torch.sigmoid(raw_diag2[0]), torch.sigmoid(raw_diag2[1])
                    b1 = 1.0 * torch.sigmoid(raw_beta1)
                else:
                    ga, gb = torch.tanh(raw_diag2[0]), torch.tanh(raw_diag2[1])
                    b1 = 2.0 * torch.sigmoid(raw_beta1)
                pa = (a_k.unsqueeze(-1) * s_in).sum(1, keepdim=True)
                pb = (b_k.unsqueeze(-1) * s_in).sum(1, keepdim=True)
                s_dec = (s_in - a_k.unsqueeze(-1) * pa - b_k.unsqueeze(-1) * pb) + ga * a_k.unsqueeze(-1) * pa + gb * b_k.unsqueeze(-1) * pb
                n1 = torch.cos(theta1) * a_k + torch.sin(theta1) * b_k
                return s_dec - b1 * n1.unsqueeze(-1) * (n1.unsqueeze(-1) * s_dec).sum(1, keepdim=True)
            elif arm in ("gdn_2step_psd", "deltaprod2_refl"):
                n1 = torch.cos(theta1) * a_k + torch.sin(theta1) * b_k
                n2 = torch.cos(theta2) * a_k + torch.sin(theta2) * b_k
                bmax = 1.0 if arm == "gdn_2step_psd" else 2.0
                b1 = bmax * torch.sigmoid(raw_beta1)
                b2 = bmax * torch.sigmoid(raw_beta2)
                st = s_in - b1 * n1.unsqueeze(-1) * (n1.unsqueeze(-1) * s_in).sum(1, keepdim=True)
                return gam * (st - b2 * n2.unsqueeze(-1) * (n2.unsqueeze(-1) * st).sum(1, keepdim=True))
            else:
                r_t = (1.6 * torch.sigmoid(raw_beta2 - 5.0)) / (2.0 - 1.6 * torch.sigmoid(raw_beta2 - 5.0))
                m_t = 3.0 * torch.tanh(raw_mu)
                u_t = a_k / math.sqrt(DEFAULT_TAU**2 + 1.0)
                st_sq = 1.0 / (DEFAULT_TAU**2 + 1.0)
                delta = 1.0 + r_t + (m_t * m_t) * st_sq
                a11 = 2.0 * (r_t + m_t * m_t * st_sq) / delta
                a12 = 2.0 * m_t / delta
                a21 = -2.0 * m_t / delta
                a22 = 2.0 * (m_t * m_t) / delta
                pk = (b_k.unsqueeze(-1) * s_in).sum(1)
                pu = (u_t.unsqueeze(-1) * s_in).sum(1)
                return gam * (
                    s_in
                    - b_k.unsqueeze(-1) * (a11 * pk + a12 * pu).unsqueeze(1)
                    - u_t.unsqueeze(-1) * (a21 * pk + a22 * pu).unsqueeze(1)
                )

        for _ in range(steps):
            bsz = 128
            qo, _ = torch.linalg.qr(torch.randn(bsz, d_k, 2, device=device))
            ak, bk = qo[:, :, 0], qo[:, :, 1]
            xv = F.normalize(torch.randn(bsz, d_v, device=device), dim=-1)
            yv = F.normalize(torch.randn(bsz, d_v, device=device), dim=-1)
            s0 = ak.unsqueeze(-1) * xv.unsqueeze(1) + bk.unsqueeze(-1) * yv.unsqueeze(1)
            s1 = _apply(ak, bk, s0)
            ra = (ak.unsqueeze(-1) * s1).sum(1)
            rb = (bk.unsqueeze(-1) * s1).sum(1)
            loss = 0.5 * ((ra + yv).pow(2).sum(-1) + (rb - xv).pow(2).sum(-1)).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()

        with torch.no_grad():
            s0_h = ah_all.unsqueeze(-1) * xh_all.unsqueeze(1) + bh_all.unsqueeze(-1) * yh_all.unsqueeze(1)
            s1_h = _apply(ah_all, bh_all, s0_h)
            rah = (ah_all.unsqueeze(-1) * s1_h).sum(1)
            rbh = (bh_all.unsqueeze(-1) * s1_h).sum(1)
            holdout_nmse = float(0.5 * ((rah + yh_all).pow(2).sum(-1) + (rbh - xh_all).pow(2).sum(-1)).mean().item())

            # Exact 2x2 operator M = U^T T U on canonical (e_1, e_2)
            e1 = torch.zeros(1, d_k, device=device); e1[0, 0] = 1.0
            e2 = torch.zeros(1, d_k, device=device); e2[0, 1] = 1.0
            s_e1 = _apply(e1, e2, e1.unsqueeze(-1))
            s_e2 = _apply(e1, e2, e2.unsqueeze(-1))
            m11 = float((e1 * s_e1.squeeze(-1)).sum().item())
            m21 = float((e2 * s_e1.squeeze(-1)).sum().item())
            m12 = float((e1 * s_e2.squeeze(-1)).sum().item())
            m22 = float((e2 * s_e2.squeeze(-1)).sum().item())
            frob_half = 0.5 * ((m11 - 0.0) ** 2 + (m12 + 1.0) ** 2 + (m21 - 1.0) ** 2 + (m22 - 0.0) ** 2)
            skew_z = 0.5 * (m21 - m12)

        out[arm] = {
            "holdout_10k_nmse": round(holdout_nmse, 6),
            "exact_2d_frob_loss": round(frob_half, 6),
            "skew_z": round(skew_z, 6),
            "M_2x2": [[round(m11, 5), round(m12, 5)], [round(m21, 5), round(m22, 5)]],
        }
    return out


# ==============================================================================
# 3. Paired Counterfactual Generator Tracking Exact Query-Path & Chain Positions
# ==============================================================================

def generate_paired_pointer_batch_detailed(
    rng: random.Random,
    num_pairs: int,
    hops: int,
    num_chains: int = 4,
    extra_distractors: int = 4,
) -> Dict[str, Any]:
    raw_len = (num_chains + extra_distractors) + (2 * num_chains * hops) + 1
    seq_len = ((raw_len + 15) // 16) * 16
    pad_len = seq_len - raw_len

    xa = torch.zeros(num_pairs, seq_len, FEAT_DIM, dtype=torch.float32)
    xb = torch.zeros(num_pairs, seq_len, FEAT_DIM, dtype=torch.float32)
    ya = torch.zeros(num_pairs, dtype=torch.long)
    yb = torch.zeros(num_pairs, dtype=torch.long)
    cands_list: List[List[int]] = []

    # Exact chain-and-level indexed PTR_DST positions: chain_pos[is_b][pair_i][hop_l_0idx][chain_c]
    qpath_pos_a: List[List[int]] = []   # length `hops` (ordered l=1..hops along causal query chain!)
    qpath_pos_b: List[List[int]] = []
    other_all_pos_a: List[List[int]] = []  # length `3 * hops`
    other_all_pos_b: List[List[int]] = []
    other_1chain_pos_a: List[List[int]] = []  # length `hops` (count-matched single non-swapped distractor chain!)
    other_1chain_pos_b: List[List[int]] = []
    level_other_pos_a: List[List[List[int]]] = []  # [pair_i][hop_0idx] -> list of 3 distractor PTR_DST positions
    level_other_pos_b: List[List[List[int]]] = []

    all_vars = list(range(NUM_VARS))
    all_vals = list(range(NUM_VALS))

    for i in range(num_pairs):
        needed_vars = num_chains * (hops + 1) + extra_distractors
        chosen_vars = rng.sample(all_vars, needed_vars)
        levels = [chosen_vars[l * num_chains : (l + 1) * num_chains] for l in range(hops + 1)]
        dist_vars = chosen_vars[num_chains * (hops + 1) :]

        chain_vals = rng.sample(all_vals, num_chains)
        dist_vals = [rng.choice(all_vals) for _ in range(extra_distractors)]
        q_chain, other_chain = rng.sample(range(num_chains), 2)
        spectator_chains = [c for c in range(num_chains) if c not in (q_chain, other_chain)]
        matched_dist_chain = spectator_chains[0]
        swap_edge = rng.randrange(1, hops + 1)

        write_items = [(levels[0][c], chain_vals[c]) for c in range(num_chains)] + list(zip(dist_vars, dist_vals))
        write_order = rng.sample(range(len(write_items)), len(write_items))
        hop_orders = [rng.sample(range(num_chains), num_chains) for _ in range(hops)]

        for is_b, x_buf, y_buf, qp_out, oa_out, o1_out, lo_out in [
            (False, xa, ya, qpath_pos_a, other_all_pos_a, other_1chain_pos_a, level_other_pos_a),
            (True, xb, yb, qpath_pos_b, other_all_pos_b, other_1chain_pos_b, level_other_pos_b),
        ]:
            # Trace true causal chain index backwards from q_chain at level `hops`!
            causal_chain_at_hop = [0] * hops  # hop l in 1..hops -> which lhs chain j carries the queried value!
            cur_c = q_chain
            for l in range(hops, 0, -1):
                causal_chain_at_hop[l - 1] = cur_c
                if is_b and l == swap_edge and cur_c in (q_chain, other_chain):
                    cur_c = other_chain if cur_c == q_chain else q_chain

            env: Dict[int, int] = {}
            pos = 0
            for _ in range(pad_len):
                x_buf[i, pos, 0] = 1.0
                pos += 1
            for wi in write_order:
                vr, vl = write_items[wi]
                env[vr] = vl
                x_buf[i, pos, 1] = 1.0
                x_buf[i, pos, NUM_ROLES + vr] = 1.0
                x_buf[i, pos, NUM_ROLES + NUM_VARS + vl] = 1.0
                pos += 1

            qp_i: List[int] = [0] * hops
            oa_i: List[int] = []
            o1_i: List[int] = [0] * hops
            lo_i: List[List[int]] = [[] for _ in range(hops)]

            for l in range(1, hops + 1):
                true_j = causal_chain_at_hop[l - 1]
                for j in hop_orders[l - 1]:
                    src_c = j
                    if is_b and l == swap_edge and j in (q_chain, other_chain):
                        src_c = other_chain if j == q_chain else q_chain
                    rhs = levels[l - 1][src_c]
                    lhs = levels[l][j]
                    env[lhs] = env[rhs]
                    x_buf[i, pos, 2] = 1.0
                    x_buf[i, pos, NUM_ROLES + rhs] = 1.0
                    pos += 1
                    x_buf[i, pos, 3] = 1.0
                    x_buf[i, pos, NUM_ROLES + lhs] = 1.0
                    if j == true_j:
                        qp_i[l - 1] = pos
                    else:
                        oa_i.append(pos)
                        lo_i[l - 1].append(pos)
                    if j == matched_dist_chain:
                        o1_i[l - 1] = pos
                    pos += 1

            q_var = levels[hops][q_chain]
            x_buf[i, pos, 4] = 1.0
            x_buf[i, pos, NUM_ROLES + q_var] = 1.0
            assert pos == seq_len - 1
            assert env[q_var] == chain_vals[cur_c]
            y_buf[i] = env[q_var]
            qp_out.append(qp_i)
            oa_out.append(oa_i)
            o1_out.append(o1_i)
            lo_out.append(lo_i)

        assert int(ya[i].item()) != int(yb[i].item())
        cands_list.append(chain_vals)

    return {
        "xa": xa,
        "xb": xb,
        "ya": ya,
        "yb": yb,
        "candidates": cands_list,
        "qpath_pos_a": qpath_pos_a,
        "qpath_pos_b": qpath_pos_b,
        "other_all_pos_a": other_all_pos_a,
        "other_all_pos_b": other_all_pos_b,
        "other_1chain_pos_a": other_1chain_pos_a,
        "other_1chain_pos_b": other_1chain_pos_b,
        "level_other_pos_a": level_other_pos_a,
        "level_other_pos_b": level_other_pos_b,
    }


class ExtendedZeroBypassOperator(nn.Module):
    def __init__(self, kind: str, d_head: int = 24) -> None:
        super().__init__()
        self.kind = kind
        self.dh = d_head
        gate_in = NUM_ROLES + NUM_VARS

        self.wq = nn.Linear(NUM_VARS, d_head, bias=False)
        self.wk = nn.Linear(NUM_VARS, d_head, bias=False)
        self.wv = nn.Linear(NUM_VALS, d_head, bias=False)
        nn.init.orthogonal_(self.wk.weight)
        with torch.no_grad():
            self.wq.weight.copy_(self.wk.weight)
        nn.init.orthogonal_(self.wv.weight)

        self.use_conv2 = kind in {"gdn_psd", "gdn_refl", "kda", "ckda", "gdn_2step_psd", "deltaprod2_refl"}
        if self.use_conv2:
            self.conv_k_w = nn.Parameter(torch.empty(2, d_head))
            with torch.no_grad():
                self.conv_k_w[0].fill_(-0.70)
                self.conv_k_w[1].fill_(0.70)

        if kind in {"gdn_2step_psd", "deltaprod2_refl"}:
            self.wk2 = nn.Linear(NUM_VARS, d_head, bias=False)
            with torch.no_grad():
                self.wk2.weight.copy_(self.wk.weight)
            self.conv_k2_w = nn.Parameter(torch.empty(2, d_head))
            with torch.no_grad():
                self.conv_k2_w[0].fill_(0.0)
                self.conv_k2_w[1].fill_(1.0)

        if kind in {"kda", "ckda"}:
            self.wg = nn.Linear(gate_in, d_head, bias=True)
        else:
            self.wg = nn.Linear(gate_in, 1, bias=True)
        nn.init.zeros_(self.wg.weight)
        nn.init.constant_(self.wg.bias, 3.0 if kind == "ckda" else 4.5)

        self.wb = nn.Linear(gate_in, 2 if kind in {"gdn_2step_psd", "deltaprod2_refl"} else 1, bias=True)
        nn.init.zeros_(self.wb.weight)
        nn.init.constant_(self.wb.bias, -2.2)

        if kind == "cda":
            self.wm = nn.Linear(gate_in, 1, bias=True)
            nn.init.zeros_(self.wm.weight)
            nn.init.constant_(self.wm.bias, 0.0)

        self.readout = nn.Linear(d_head, NUM_VALS, bias=False)
        with torch.no_grad():
            self.readout.weight.copy_(self.wv.weight.T)

    def forward_with_energy(
        self,
        x: torch.Tensor,
        replay_mode: Optional[str] = None,
        replay_mask: Optional[torch.Tensor] = None,
        return_energy: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        x_gate = x[:, :, : NUM_ROLES + NUM_VARS]
        x_var = x[:, :, NUM_ROLES : NUM_ROLES + NUM_VARS]
        x_val = x[:, :, NUM_ROLES + NUM_VARS :]

        q = self.wq(x_var)
        k_raw = self.wk(x_var)
        v = self.wv(x_val)

        is_ptr_dst = x[:, :, 3:4]
        if self.use_conv2:
            k_prev = F.pad(k_raw[:, :-1, :], (0, 0, 1, 0))
            k_mix = self.conv_k_w[0].view(1, 1, -1) * k_prev + self.conv_k_w[1].view(1, 1, -1) * k_raw
            k = (1.0 - is_ptr_dst) * k_raw + is_ptr_dst * k_mix
        else:
            k = k_raw

        rot_e = None
        if self.kind == "gla_fixed":
            gh = torch.sigmoid(self.wg(x_gate)).squeeze(-1)
            # Pass raw q, k ONCE (three_pass_gla internally applies ELU+1)!
            oh = three_pass_gla(q, k, v, gh, chunk_size=16)
        elif self.kind in {"gdn_psd", "gdn_refl"}:
            gh = torch.sigmoid(self.wg(x_gate)).squeeze(-1)
            b_scale = 1.0 if self.kind == "gdn_psd" else 1.995
            bh = b_scale * torch.sigmoid(self.wb(x_gate)).squeeze(-1)
            oh = three_pass_gdn(F.normalize(q, dim=-1, eps=1e-6), k, v, gh, bh, chunk_size=16)
        elif self.kind == "kda":
            gv = torch.sigmoid(self.wg(x_gate))
            bh = torch.sigmoid(self.wb(x_gate)).squeeze(-1)
            oh = three_pass_kda(F.normalize(q, dim=-1, eps=1e-6), k, v, gv, bh, chunk_size=16)
        elif self.kind == "ckda":
            # Signed channel gate in (-1, 1)^{d_h} + reflection delta in (0, 1.995)
            gv_signed = torch.tanh(self.wg(x_gate))
            bh = 1.995 * torch.sigmoid(self.wb(x_gate)).squeeze(-1)
            oh = ckda_signed_scan(F.normalize(q, dim=-1, eps=1e-6), k, v, gv_signed, bh)
        elif self.kind in {"gdn_2step_psd", "deltaprod2_refl"}:
            gh = torch.sigmoid(self.wg(x_gate)).squeeze(-1)
            k2_raw = self.wk2(x_var)
            k2_prev = F.pad(k2_raw[:, :-1, :], (0, 0, 1, 0))
            k2_mix = self.conv_k2_w[0].view(1, 1, -1) * k2_prev + self.conv_k2_w[1].view(1, 1, -1) * k2_raw
            k2 = (1.0 - is_ptr_dst) * k2_raw + is_ptr_dst * k2_mix
            b_scale = 1.0 if self.kind == "gdn_2step_psd" else 1.995
            bb = b_scale * torch.sigmoid(self.wb(x_gate))
            b2 = bb[:, :, 1] * is_ptr_dst.squeeze(-1)
            oh = three_pass_deltaproduct2(
                F.normalize(q, dim=-1, eps=1e-6), k, v, k2, torch.zeros_like(v), gh, bb[:, :, 0], b2, chunk_size=16
            )
        elif self.kind == "cda":
            gh = torch.sigmoid(self.wg(x_gate)).squeeze(-1)
            bh = 1.6 * torch.sigmoid(self.wb(x_gate)).squeeze(-1)
            mh = 2.5 * torch.tanh(self.wm(x_gate)).squeeze(-1)
            qn = F.normalize(q, dim=-1, eps=1e-6)
            if replay_mode is not None or return_energy:
                oh, rot_e = rotation_factor_replay_ext(
                    qn, k, v, gh, bh, mh, mode=replay_mode or "full", mask=replay_mask, tau=DEFAULT_TAU, return_rot_energy=return_energy
                )
            else:
                oh = three_pass_fcm(qn, k, v, gh, bh, mh, chunk_size=16, tau=DEFAULT_TAU)
        else:
            raise ValueError(self.kind)

        return self.readout(oh[:, -1, :]), rot_e

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_with_energy(x)[0]


@torch.no_grad()
def eval_metrics_from_logits(
    la: torch.Tensor, lb: torch.Tensor, ya: torch.Tensor, yb: torch.Tensor, cands_list: List[List[int]]
) -> Dict[str, float]:
    n_pairs = la.shape[0]
    s4, b4, b16, sw4 = [], [], [], []
    for i in range(n_pairs):
        cands = cands_list[i]
        aa, ab = int(ya[i].item()), int(yb[i].item())
        pa4 = max(cands, key=lambda c: float(la[i, c].item()))
        pb4 = max(cands, key=lambda c: float(lb[i, c].item()))
        pa16 = int(la[i].argmax().item())
        pb16 = int(lb[i].argmax().item())

        s4.append(50.0 * (int(pa4 == aa) + int(pb4 == ab)))
        b4.append(100.0 if (pa4 == aa and pb4 == ab) else 0.0)
        b16.append(100.0 if (pa16 == aa and pb16 == ab) else 0.0)
        sw4.append(100.0 if (pa4 != pb4) else 0.0)

    return {
        "paired_4choice_pct": round(float(np.mean(b4)), 2),
        "paired_16class_pct": round(float(np.mean(b16)), 2),
        "single_4choice_pct": round(float(np.mean(s4)), 2),
        "switch_4choice_pct": round(float(np.mean(sw4)), 2),
    }


def summarize_seeds(rows: List[Dict[str, float]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for k in rows[0]:
        vals = [r[k] for r in rows]
        out[k] = {"mean": round(float(np.mean(vals)), 2), "sd": round(float(np.std(vals, ddof=0)), 2), "seeds": vals}
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=750)
    ap.add_argument("--d-head", type=int, default=24)
    ap.add_argument("--seeds", default="2026,2027,2028")
    ap.add_argument("--ckpt-dir", type=Path, required=True, help="New directory for this run")
    ap.add_argument("--out", type=Path, required=True, help="New output JSON")
    args = ap.parse_args()

    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_dir = Path(args.ckpt_dir)
    if args.out.exists():
        ap.error("Output already exists")
    ckpt_dir.mkdir(parents=True, exist_ok=False)
    seeds = [int(s) for s in args.seeds.split(",")]
    depths = [1, 2, 3, 4, 6, 8]

    print(f" [ASTRA W4 Mech+CKDA] Device={device} | GPU={torch.cuda.get_device_name(0) if device.type=='cuda' else 'cpu'}", flush=True)
    swap_res = run_holdout_oriented_swap(device=device)
    print(" [Holdout 10k Swap]:", json.dumps({k: v["holdout_10k_nmse"] for k, v in swap_res.items()}), flush=True)

    # Identical held-out 256-pair suites per depth
    suites = {h: generate_paired_pointer_batch_detailed(random.Random(90000 + h), 256, h) for h in depths}

    all_arms = ["gla_fixed", "gdn_psd", "kda", "gdn_refl", "gdn_2step_psd", "ckda", "deltaprod2_refl", "cda"]
    arm_models: Dict[str, List[ExtendedZeroBypassOperator]] = {a: [] for a in all_arms}
    param_ledger: Dict[str, Dict[str, int]] = {}

    ledger = {}
    digests = {}
    for arm in all_arms:
        for sd in seeds:
            torch.manual_seed(sd)
            np.random.seed(sd)
            batch_hash = hashlib.sha256()
            m = ExtendedZeroBypassOperator(arm, d_head=args.d_head).to(device)
            if arm not in param_ledger:
                tot_p = sum(p.numel() for p in m.parameters())
                kv_p = m.wk.weight.numel() + m.wv.weight.numel() + (m.wk2.weight.numel() if hasattr(m, "wk2") else 0)
                param_ledger[arm] = {"total_params": tot_p, "kv_params": kv_p, "q_params": m.wq.weight.numel()}

            ckpt_p = ckpt_dir / f"zerobypass_{arm}_seed{sd}.pt"
            tr_rng = random.Random(sd * 13 + 7)
            opt = torch.optim.AdamW(m.parameters(), lr=3.5e-3, weight_decay=1e-4)
            sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=2e-4)
            m.train()
            for st_i in range(1, args.steps + 1):
                h_tr = tr_rng.choice([1, 2, 3, 4])
                b_tr = generate_paired_pointer_batch_detailed(tr_rng, 24, h_tr)
                batch_hash.update(bytes([h_tr]))
                for key in ("xa", "xb", "ya", "yb"):
                    batch_hash.update(b_tr[key].contiguous().numpy().tobytes())
                x_cat = torch.cat([b_tr["xa"], b_tr["xb"]], dim=0).to(device)
                y_cat = torch.cat([b_tr["ya"], b_tr["yb"]], dim=0).to(device)
                logits = m(x_cat)
                loss = F.cross_entropy(logits, y_cat)
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                opt.step()
                sch.step()
            digest = batch_hash.hexdigest()
            if digest != digests.setdefault(sd, digest):
                raise RuntimeError(f"Minibatch mismatch for {arm}, seed {sd}")
            meta = {"arm": arm, "init_seed": sd, "data_seed": 13*sd+7,
                    "steps": args.steps, "d_head": args.d_head, "pairs_per_step": 24,
                    "depths_uniform": [1,2,3,4], "batch_sha256": digest,
                    "optimizer": "AdamW", "lr": 3.5e-3, "cosine_min": 2e-4,
                    "weight_decay": 1e-4, "grad_norm_clip": 1.0, "loaded": False}
            torch.save({**meta, "state_dict": {k: v.detach().cpu() for k,v in m.state_dict().items()}}, ckpt_p)
            ledger[ckpt_p.name] = {**meta, "checkpoint_sha256": hashlib.sha256(ckpt_p.read_bytes()).hexdigest()}
            m.eval()
            arm_models[arm].append(m)

    # Evaluate all 8 arms across all 6 depths
    arm_results: Dict[str, Any] = {}
    for arm in all_arms:
        arm_results[arm] = {"params": param_ledger[arm], "depths": {}}
        for h in depths:
            su = suites[h]
            xa_d, xb_d = su["xa"].to(device), su["xb"].to(device)
            s_rows = []
            for m in arm_models[arm]:
                s_rows.append(eval_metrics_from_logits(m(xa_d).cpu(), m(xb_d).cpu(), su["ya"], su["yb"], su["candidates"]))
            arm_results[arm]["depths"][f"h{h}"] = summarize_seeds(s_rows)
        print(
            f" >>> [{arm:16s}] 4-choice h1/2/3/4/6/8 = "
            + " / ".join(f"{arm_results[arm]['depths'][f'h{h}']['paired_4choice_pct']['mean']}%" for h in depths)
            + f" | 16-class h4/h6 = {arm_results[arm]['depths']['h4']['paired_16class_pct']['mean']}% / {arm_results[arm]['depths']['h6']['paired_16class_pct']['mean']}%",
            flush=True,
        )

    # Granular Causal Rotation-Factor Replay on Frozen CDA across ALL 6 depths
    def _build_mask(n_p: int, slen: int, pos_lists: List[List[int]]) -> torch.Tensor:
        mk = torch.zeros((n_p, slen), dtype=torch.bool, device=device)
        for bi, plist in enumerate(pos_lists):
            for px in plist:
                mk[bi, px] = True
        return mk

    replay_summary: Dict[str, Any] = {
        "full": {},
        "no_R_write_all": {},
        "no_R_old_query_path": {},
        "no_R_old_other_chains_all": {},
        "no_R_old_other_chain_matched": {},
        "no_R_old_energy_matched": {},
        "reverse_R_old_query_path": {},
    }

    for h in depths:
        su = suites[h]
        xa_d, xb_d = su["xa"].to(device), su["xb"].to(device)
        np_b, slen, _ = xa_d.shape

        mk_qp_a = _build_mask(np_b, slen, su["qpath_pos_a"])
        mk_qp_b = _build_mask(np_b, slen, su["qpath_pos_b"])
        mk_oa_a = _build_mask(np_b, slen, su["other_all_pos_a"])
        mk_oa_b = _build_mask(np_b, slen, su["other_all_pos_b"])
        mk_o1_a = _build_mask(np_b, slen, su["other_1chain_pos_a"])
        mk_o1_b = _build_mask(np_b, slen, su["other_1chain_pos_b"])
        mk_all = torch.ones((np_b, slen), dtype=torch.bool, device=device)

        rows_by_key: Dict[str, List[Dict[str, float]]] = {k: [] for k in replay_summary}

        for m in arm_models["cda"]:
            la_full, ea = m.forward_with_energy(xa_d, replay_mode="full", return_energy=True)
            lb_full, eb = m.forward_with_energy(xb_d, replay_mode="full", return_energy=True)
            rows_by_key["full"].append(eval_metrics_from_logits(la_full.cpu(), lb_full.cpu(), su["ya"], su["yb"], su["candidates"]))

            # Energy-matched distractor PTR_DST per hop level!
            mk_em_a = torch.zeros((np_b, slen), dtype=torch.bool, device=device)
            mk_em_b = torch.zeros((np_b, slen), dtype=torch.bool, device=device)
            for bi in range(np_b):
                for l_ix in range(h):
                    q_pa = su["qpath_pos_a"][bi][l_ix]
                    e_qa = float(ea[bi, q_pa].item())
                    best_oa = min(su["level_other_pos_a"][bi][l_ix], key=lambda p: abs(float(ea[bi, p].item()) - e_qa))
                    mk_em_a[bi, best_oa] = True

                    q_pb = su["qpath_pos_b"][bi][l_ix]
                    e_qb = float(eb[bi, q_pb].item())
                    best_ob = min(su["level_other_pos_b"][bi][l_ix], key=lambda p: abs(float(eb[bi, p].item()) - e_qb))
                    mk_em_b[bi, best_ob] = True

            for k_name, mode_s, ma, mb in [
                ("no_R_write_all", "no_R_write", mk_all, mk_all),
                ("no_R_old_query_path", "no_R_old", mk_qp_a, mk_qp_b),
                ("no_R_old_other_chains_all", "no_R_old", mk_oa_a, mk_oa_b),
                ("no_R_old_other_chain_matched", "no_R_old", mk_o1_a, mk_o1_b),
                ("no_R_old_energy_matched", "no_R_old", mk_em_a, mk_em_b),
                ("reverse_R_old_query_path", "reverse_R_old", mk_qp_a, mk_qp_b),
            ]:
                la_i, _ = m.forward_with_energy(xa_d, replay_mode=mode_s, replay_mask=ma)
                lb_i, _ = m.forward_with_energy(xb_d, replay_mode=mode_s, replay_mask=mb)
                rows_by_key[k_name].append(eval_metrics_from_logits(la_i.cpu(), lb_i.cpu(), su["ya"], su["yb"], su["candidates"]))

        for k_name in replay_summary:
            replay_summary[k_name][f"h{h}"] = summarize_seeds(rows_by_key[k_name])

    # Single-Edge Surgical Removal Heatmap at h=4 (edges 1..4) and h=6 (edges 1..6)
    single_edge_heatmap: Dict[str, Any] = {}
    for h_hm in [4, 6]:
        su = suites[h_hm]
        xa_d, xb_d = su["xa"].to(device), su["xb"].to(device)
        np_b, slen, _ = xa_d.shape
        single_edge_heatmap[f"h{h_hm}"] = {"query_chain_edge": {}, "distractor_chain_edge": {}}
        for l_ix in range(h_hm):
            mk_qa = _build_mask(np_b, slen, [[p[l_ix]] for p in su["qpath_pos_a"]])
            mk_qb = _build_mask(np_b, slen, [[p[l_ix]] for p in su["qpath_pos_b"]])
            mk_da = _build_mask(np_b, slen, [[p[l_ix]] for p in su["other_1chain_pos_a"]])
            mk_db = _build_mask(np_b, slen, [[p[l_ix]] for p in su["other_1chain_pos_b"]])
            rq, rd = [], []
            for m in arm_models["cda"]:
                la_q, _ = m.forward_with_energy(xa_d, replay_mode="no_R_old", replay_mask=mk_qa)
                lb_q, _ = m.forward_with_energy(xb_d, replay_mode="no_R_old", replay_mask=mk_qb)
                rq.append(eval_metrics_from_logits(la_q.cpu(), lb_q.cpu(), su["ya"], su["yb"], su["candidates"]))

                la_d, _ = m.forward_with_energy(xa_d, replay_mode="no_R_old", replay_mask=mk_da)
                lb_d, _ = m.forward_with_energy(xb_d, replay_mode="no_R_old", replay_mask=mk_db)
                rd.append(eval_metrics_from_logits(la_d.cpu(), lb_d.cpu(), su["ya"], su["yb"], su["candidates"]))
            single_edge_heatmap[f"h{h_hm}"]["query_chain_edge"][f"hop_{l_ix+1}"] = summarize_seeds(rq)
            single_edge_heatmap[f"h{h_hm}"]["distractor_chain_edge"][f"hop_{l_ix+1}"] = summarize_seeds(rd)

    report = {
        "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "training_steps": args.steps,
        "provenance": ledger,
        "sources": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                    for p in [Path(__file__), Path(inspect.getfile(three_pass_fcm))]},
        "torch": str(torch.__version__), "cuda": torch.version.cuda,
        "test": {"pairs_per_depth": 256, "seed": "90000+h"},
        "seeds": seeds,
        "holdout_10k_oriented_swap": swap_res,
        "paired_counterfactual_8arms": arm_results,
        "rotation_factor_replay_all_depths": replay_summary,
        "single_edge_surgical_heatmap": single_edge_heatmap,
        "wall_sec": round(time.perf_counter() - t0, 2),
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=2, allow_nan=False))
    print(f" [ASTRA W4 Mech+CKDA] DONE in {report['wall_sec']}s -> {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
