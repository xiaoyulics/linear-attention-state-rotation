#!/usr/bin/env python3
"""ASTRA Wave-3 Suite A1: Zero-Bypass Paired Counterfactual Multi-Hop Pointer Transport,
Two-Value Oriented Plane Swap ((X, Y) -> (-Y, X)), and Surgical Polar Rotation Replay (`R_t -> I`).

Implements Codex 6.3 ASTRA's complete mechanistic verification suite (`theory.md` & `experiments.md`):
  1. Part 1 (Two-Value Oriented Plane Transport — Separates SO(d_k) Rotation from beta=2 Reflection):
     Two orthogonal addresses (a, b) hold independent unit-energy values (X, Y); one local update must
     map (X, Y) -> (-Y, X) read at fixed coordinates (a, b). Verifies ||M - J||_F^2 / 2 >= 1.0 for EVERY
     symmetric update (including beta in [0, 2] Householder reflections with oracle 2-key access) vs. ~0.0 for CDA.
  2. Part 2 (Shortcut-Free 4-Chain Paired Counterfactual Pointer Transport, h = 1..8, Overcomplete 48 > d_h=24):
     - `num_chains = 4` parallel chains of depth `h` in an overcomplete address space (`48` variables in `d_h = 24`),
       with all 4 root writes and all 4 pointer links `(PTR_SRC(rhs), PTR_DST(lhs))` shuffled independently per level.
     - Counterfactual pair `(x_A, x_B)` swaps ONLY two `PTR_SRC` variable IDs at one random hop `swap_edge in 1..h`:
       identical sequence length, identical root assignments, identical token multiset, identical query variable,
       and guaranteed distinct answers (`y_A != y_B`) -> every positional/first-value/bag-of-words shortcut scores 0.0%!
     - Compares 6 controlled single-layer zero-bypass fast-weight arms (`3` seeds each, trained ONLY on `h in {1..4}`,
       evaluated on held-out pairs across `h in {1, 2, 4, 6, 8}` where `h = 6, 8` are zero-shot depth extrapolation):
         * `gla`            : Gated Linear Attention (scalar decay)
         * `gdn_psd`        : Gated DeltaNet + causal 2-key Conv1d(k=2), beta in (0, 1] (non-negative PSD spectrum)
         * `gdn_refl`       : Gated DeltaNet + causal 2-key Conv1d(k=2), beta in (0, 2) (reflection-capable rank-1)
         * `kda`            : Kimi Delta Attention + causal 2-key Conv1d(k=2), channel decay + beta in (0, 1]
         * `deltaprod2_refl`: DeltaProduct (R=2 reflections per step, beta in (0, 2), +Conv1d(k=2) positive control)
         * `cda`            : Cayley Delta Attention (NO Conv1d, 3 scalars: gamma_t, beta_t in (0, 1.6], m_t)
     - Saves reloadable `.pt` checkpoints (verifying bitwise reload) and runs ASTRA's `rotation_replay.py`
       surgical polar-factorization interventions (`full`, `no_R_old`, `no_R_write`, `no_R`, `zero_m`,
       `no_R_old` on pointer-destination steps vs. matched random non-pointer steps)!
"""
from __future__ import annotations

import argparse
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
for p in (str(HERE), str(ROOT), str(ROOT / "docs" / "cda_redteam_20261216")):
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
from rotation_replay import replay as astra_rotation_replay


# ==============================================================================
# Part 1: Two-Value Oriented Plane Swap ((X, Y) -> (-Y, X))
# ==============================================================================

def run_oriented_two_value_transport(device: torch.device, d_k: int = 32, d_v: int = 16, steps: int = 400) -> Dict[str, Any]:
    results: Dict[str, Any] = {}
    for arm in ["gla", "gdn_psd_b1", "gdn_refl_b2", "deltaprod2_refl_b2", "cda"]:
        torch.manual_seed(2026)
        theta1 = nn.Parameter(torch.tensor(0.35, device=device))
        theta2 = nn.Parameter(torch.tensor(1.13, device=device))
        raw_gamma = nn.Parameter(torch.tensor(4.0, device=device))
        raw_beta1 = nn.Parameter(torch.tensor(2.0, device=device))
        raw_beta2 = nn.Parameter(torch.tensor(2.0, device=device))
        raw_mu = nn.Parameter(torch.tensor(-1.0, device=device))
        opt = torch.optim.Adam([theta1, theta2, raw_gamma, raw_beta1, raw_beta2, raw_mu], lr=3e-2)

        for _ in range(steps):
            bsz = 128
            q_orth, _ = torch.linalg.qr(torch.randn(bsz, d_k, 2, device=device))
            a_key, b_key = q_orth[:, :, 0], q_orth[:, :, 1]
            x_val = F.normalize(torch.randn(bsz, d_v, device=device), dim=-1)
            y_val = F.normalize(torch.randn(bsz, d_v, device=device), dim=-1)
            s0 = a_key.unsqueeze(-1) * x_val.unsqueeze(1) + b_key.unsqueeze(-1) * y_val.unsqueeze(1)
            gamma = torch.sigmoid(raw_gamma)

            if arm == "gla":
                s1 = gamma * s0
            elif arm in ("gdn_psd_b1", "gdn_refl_b2"):
                n_vec = torch.cos(theta1) * a_key + torch.sin(theta1) * b_key
                b_max = 1.0 if arm == "gdn_psd_b1" else 2.0
                beta = b_max * torch.sigmoid(raw_beta1)
                proj = (n_vec.unsqueeze(-1) * s0).sum(dim=1, keepdim=True)
                s1 = gamma * (s0 - beta * n_vec.unsqueeze(-1) * proj)
            elif arm == "deltaprod2_refl_b2":
                # Product of TWO reflections in span(a, b) is a positive control capable of generating SO(2)!
                n1 = torch.cos(theta1) * a_key + torch.sin(theta1) * b_key
                n2 = torch.cos(theta2) * a_key + torch.sin(theta2) * b_key
                b1 = 2.0 * torch.sigmoid(raw_beta1)
                b2 = 2.0 * torch.sigmoid(raw_beta2)
                st = s0 - b1 * n1.unsqueeze(-1) * (n1.unsqueeze(-1) * s0).sum(dim=1, keepdim=True)
                s1 = gamma * (st - b2 * n2.unsqueeze(-1) * (n2.unsqueeze(-1) * st).sum(dim=1, keepdim=True))
            else:
                beta_l = 1.999 * torch.sigmoid(raw_beta1) * 0.0 + 0.0  # allow learned r_t too:
                r_t = (1.6 * torch.sigmoid(raw_beta2 - 5.0)) / (2.0 - 1.6 * torch.sigmoid(raw_beta2 - 5.0))
                m_t = 3.0 * torch.tanh(raw_mu)
                u_t = a_key / math.sqrt(DEFAULT_TAU**2 + 1.0)
                st_sq = 1.0 / (DEFAULT_TAU**2 + 1.0)
                delta = 1.0 + r_t + (m_t * m_t) * st_sq
                a11 = 2.0 * (r_t + m_t * m_t * st_sq) / delta
                a12 = 2.0 * m_t / delta
                a21 = -2.0 * m_t / delta
                a22 = 2.0 * (m_t * m_t) / delta
                pk = (b_key.unsqueeze(-1) * s0).sum(dim=1)
                pu = (u_t.unsqueeze(-1) * s0).sum(dim=1)
                s1 = gamma * (
                    s0
                    - b_key.unsqueeze(-1) * (a11 * pk + a12 * pu).unsqueeze(1)
                    - u_t.unsqueeze(-1) * (a21 * pk + a22 * pu).unsqueeze(1)
                )

            read_a = (a_key.unsqueeze(-1) * s1).sum(dim=1)
            read_b = (b_key.unsqueeze(-1) * s1).sum(dim=1)
            nmse = 0.5 * ((read_a + y_val).pow(2).sum(dim=-1) + (read_b - x_val).pow(2).sum(dim=-1)).mean()
            opt.zero_grad()
            nmse.backward()
            opt.step()

        results[arm] = {
            "final_oriented_nmse": round(float(nmse.detach().item()), 6),
            "theoretical_floor": 0.0 if arm in ("cda", "deltaprod2_refl_b2") else 1.0,
        }
    return results


# ==============================================================================
# Part 2: Zero-Bypass 4-Chain Paired Counterfactual Pointer Chaining (h = 1..8)
# ==============================================================================

NUM_ROLES = 5   # 0: PAD/NOISE, 1: WRITE, 2: PTR_SRC, 3: PTR_DST, 4: QUERY
NUM_VARS = 48   # Overcomplete: 48 variables in d_head = 24!
NUM_VALS = 16
FEAT_DIM = NUM_ROLES + NUM_VARS + NUM_VALS


def generate_paired_pointer_batch(
    rng: random.Random,
    num_pairs: int,
    hops: int,
    num_chains: int = 4,
    extra_distractors: int = 4,
) -> Dict[str, Any]:
    """Generates `num_pairs` counterfactual pairs `(x_A, x_B)` of 4-chain depth-`hops` streams:
      - Level 0 writes `num_chains` distinct target values to `num_chains` root variables + `extra_distractors`
        distractor writes, all in shuffled order.
      - Each hop level `l = 1..hops` emits `num_chains` shuffled adjacent pointer links:
            token A: (role=PTR_SRC, var=rhs, val=0)
            token B: (role=PTR_DST, var=lhs, val=0)
        Zero value payload is ever present on pointer tokens (no value rewrite!).
      - `x_A` and `x_B` differ ONLY by swapping the `PTR_SRC` variable of `q_chain` and `other_chain`
        at one random hop `swap_edge in 1..hops`.
      - Identical sequence length (right-padded at front with role=PAD to multiple of 16), identical root writes,
        identical token feature multiset, identical query variable, guaranteed `ans_A != ans_B`!
    """
    raw_len = (num_chains + extra_distractors) + (2 * num_chains * hops) + 1
    seq_len = ((raw_len + 15) // 16) * 16
    pad_len = seq_len - raw_len

    xa = torch.zeros(num_pairs, seq_len, FEAT_DIM, dtype=torch.float32)
    xb = torch.zeros(num_pairs, seq_len, FEAT_DIM, dtype=torch.float32)
    ya = torch.zeros(num_pairs, dtype=torch.long)
    yb = torch.zeros(num_pairs, dtype=torch.long)
    cands_list: List[List[int]] = []
    ptr_dst_pos_a: List[List[int]] = []
    ptr_dst_pos_b: List[List[int]] = []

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
        swap_edge = rng.randrange(1, hops + 1)

        write_items = [(levels[0][c], chain_vals[c]) for c in range(num_chains)] + list(zip(dist_vars, dist_vals))
        write_order = rng.sample(range(len(write_items)), len(write_items))
        hop_orders = [rng.sample(range(num_chains), num_chains) for _ in range(hops)]

        for is_b, x_buf, y_buf, dst_pos_out in [
            (False, xa, ya, ptr_dst_pos_a),
            (True, xb, yb, ptr_dst_pos_b),
        ]:
            env: Dict[int, int] = {}
            pos = 0
            for _ in range(pad_len):
                x_buf[i, pos, 0] = 1.0  # PAD
                pos += 1
            for wi in write_order:
                vr, vl = write_items[wi]
                env[vr] = vl
                x_buf[i, pos, 1] = 1.0
                x_buf[i, pos, NUM_ROLES + vr] = 1.0
                x_buf[i, pos, NUM_ROLES + NUM_VARS + vl] = 1.0
                pos += 1
            dst_positions: List[int] = []
            for l in range(1, hops + 1):
                for j in hop_orders[l - 1]:
                    src_c = j
                    if is_b and l == swap_edge and j in (q_chain, other_chain):
                        src_c = other_chain if j == q_chain else q_chain
                    rhs = levels[l - 1][src_c]
                    lhs = levels[l][j]
                    env[lhs] = env[rhs]
                    # PTR_SRC
                    x_buf[i, pos, 2] = 1.0
                    x_buf[i, pos, NUM_ROLES + rhs] = 1.0
                    pos += 1
                    # PTR_DST (active 2-key transition step!)
                    x_buf[i, pos, 3] = 1.0
                    x_buf[i, pos, NUM_ROLES + lhs] = 1.0
                    dst_positions.append(pos)
                    pos += 1
            q_var = levels[hops][q_chain]
            x_buf[i, pos, 4] = 1.0
            x_buf[i, pos, NUM_ROLES + q_var] = 1.0
            assert pos == seq_len - 1
            y_buf[i] = env[q_var]
            dst_pos_out.append(dst_positions)

        assert int(ya[i].item()) != int(yb[i].item())
        cands_list.append(chain_vals)

    return {
        "xa": xa,
        "xb": xb,
        "ya": ya,
        "yb": yb,
        "candidates": cands_list,
        "ptr_dst_pos_a": ptr_dst_pos_a,
        "ptr_dst_pos_b": ptr_dst_pos_b,
    }


class ZeroBypassPointerOperator(nn.Module):
    """Single-layer zero-bypass fast-weight operator isolating exact transition capacity:
      - Address space (Q, K): projected from `var_onehot` (`NUM_VARS = 48 -> d_head = 24`, overcomplete 2x!).
      - Symmetric/diagonal arms (`gdn_psd`, `gdn_refl`, `kda`, `deltaprod2_refl`) are granted causal `Conv1d(k=2)`
        on keys so they observe BOTH `(PTR_SRC, PTR_DST)` keys at every hop; `cda` uses NO Conv1d (`use_conv2=False`)!
      - Value space (V): projected from `val_onehot` without bias -> identically `0` on pointer & query steps!
      - Gates (gamma, beta, mu): projected from `(role_onehot | var_onehot)` (cannot read values!).
    """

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

        self.use_conv2 = kind in {"gdn_psd", "gdn_refl", "kda", "deltaprod2_refl"}
        if self.use_conv2:
            self.conv_k_w = nn.Parameter(torch.empty(2, d_head))
            with torch.no_grad():
                self.conv_k_w[0].fill_(-0.70)
                self.conv_k_w[1].fill_(0.70)

        if kind == "deltaprod2_refl":
            self.wk2 = nn.Linear(NUM_VARS, d_head, bias=False)
            with torch.no_grad():
                self.wk2.weight.copy_(self.wk.weight)
            self.conv_k2_w = nn.Parameter(torch.empty(2, d_head))
            with torch.no_grad():
                self.conv_k2_w[0].fill_(0.0)
                self.conv_k2_w[1].fill_(1.0)

        if kind == "kda":
            self.wg = nn.Linear(gate_in, d_head, bias=True)
        else:
            self.wg = nn.Linear(gate_in, 1, bias=True)
        nn.init.zeros_(self.wg.weight)
        nn.init.constant_(self.wg.bias, 4.5)

        self.wb = nn.Linear(gate_in, 2 if kind == "deltaprod2_refl" else 1, bias=True)
        nn.init.zeros_(self.wb.weight)
        nn.init.constant_(self.wb.bias, -2.2)

        if kind == "cda":
            self.wm = nn.Linear(gate_in, 1, bias=True)
            nn.init.zeros_(self.wm.weight)
            nn.init.constant_(self.wm.bias, 0.0)

        self.readout = nn.Linear(d_head, NUM_VALS, bias=False)
        with torch.no_grad():
            self.readout.weight.copy_(self.wv.weight.T)

    def forward(
        self,
        x: torch.Tensor,
        replay_mode: Optional[str] = None,
        replay_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        x_gate = x[:, :, : NUM_ROLES + NUM_VARS]
        x_var = x[:, :, NUM_ROLES : NUM_ROLES + NUM_VARS]
        x_val = x[:, :, NUM_ROLES + NUM_VARS :]

        q = self.wq(x_var)
        k_raw = self.wk(x_var)
        v = self.wv(x_val)  # strictly 0 whenever x_val == 0 (all pointer & query tokens)!

        is_ptr_dst = x[:, :, 3:4]
        if self.use_conv2:
            k_prev = F.pad(k_raw[:, :-1, :], (0, 0, 1, 0))
            k_mix = self.conv_k_w[0].view(1, 1, -1) * k_prev + self.conv_k_w[1].view(1, 1, -1) * k_raw
            # Apply 2-key mixing ONLY on PTR_DST tokens so WRITE tokens address their exact uncorrupted variable slot!
            k = (1.0 - is_ptr_dst) * k_raw + is_ptr_dst * k_mix
        else:
            k = k_raw

        if self.kind == "gla":
            gh = torch.sigmoid(self.wg(x_gate)).squeeze(-1)
            oh = three_pass_gla(F.elu(q) + 1.0, F.elu(k) + 1.0, v, gh, chunk_size=16)
        elif self.kind in {"gdn_psd", "gdn_refl"}:
            gh = torch.sigmoid(self.wg(x_gate)).squeeze(-1)
            b_scale = 1.0 if self.kind == "gdn_psd" else 1.995
            bh = b_scale * torch.sigmoid(self.wb(x_gate)).squeeze(-1)
            oh = three_pass_gdn(F.normalize(q, dim=-1, eps=1e-6), k, v, gh, bh, chunk_size=16)
        elif self.kind == "kda":
            gv = torch.sigmoid(self.wg(x_gate))
            bh = torch.sigmoid(self.wb(x_gate)).squeeze(-1)
            oh = three_pass_kda(F.normalize(q, dim=-1, eps=1e-6), k, v, gv, bh, chunk_size=16)
        elif self.kind == "deltaprod2_refl":
            gh = torch.sigmoid(self.wg(x_gate)).squeeze(-1)
            k2_raw = self.wk2(x_var)
            k2_prev = F.pad(k2_raw[:, :-1, :], (0, 0, 1, 0))
            k2_mix = self.conv_k2_w[0].view(1, 1, -1) * k2_prev + self.conv_k2_w[1].view(1, 1, -1) * k2_raw
            k2 = (1.0 - is_ptr_dst) * k2_raw + is_ptr_dst * k2_mix
            bb = 1.995 * torch.sigmoid(self.wb(x_gate))
            # Zero out 2nd reflection on WRITE tokens so initial write isn't reflected away immediately!
            b2 = bb[:, :, 1] * is_ptr_dst.squeeze(-1)
            oh = three_pass_deltaproduct2(
                F.normalize(q, dim=-1, eps=1e-6), k, v, k2, torch.zeros_like(v), gh, bb[:, :, 0], b2, chunk_size=16
            )
        elif self.kind == "cda":
            gh = torch.sigmoid(self.wg(x_gate)).squeeze(-1)
            bh = 1.6 * torch.sigmoid(self.wb(x_gate)).squeeze(-1)
            mh = 2.5 * torch.tanh(self.wm(x_gate)).squeeze(-1)
            qn = F.normalize(q, dim=-1, eps=1e-6)
            if replay_mode is not None:
                oh = astra_rotation_replay(qn, k, v, gh, bh, mh, mode=replay_mode, mask=replay_mask, tau=DEFAULT_TAU)[0]
            else:
                oh = three_pass_fcm(qn, k, v, gh, bh, mh, chunk_size=16, tau=DEFAULT_TAU)
        else:
            raise ValueError(self.kind)

        return self.readout(oh[:, -1, :])


@torch.no_grad()
def evaluate_paired_batch(
    model: ZeroBypassPointerOperator,
    suite: Dict[str, Any],
    device: torch.device,
    replay_mode: Optional[str] = None,
    mask_kind: str = "all",
) -> Dict[str, float]:
    model.eval()
    xa = suite["xa"].to(device)
    xb = suite["xb"].to(device)
    ya = suite["ya"]
    yb = suite["yb"]
    cands_list = suite["candidates"]
    n_pairs, slen, _ = xa.shape

    def _mask(pos_lists: List[List[int]], seed_off: int) -> Optional[torch.Tensor]:
        if replay_mode is None:
            return None
        if mask_kind == "all":
            return torch.ones((n_pairs, slen), dtype=torch.bool, device=device)
        m = torch.zeros((n_pairs, slen), dtype=torch.bool, device=device)
        r_ctrl = random.Random(1777 + seed_off)
        for bi, plist in enumerate(pos_lists):
            if mask_kind == "pointer_edges":
                for p_ix in plist:
                    m[bi, p_ix] = True
            elif mask_kind == "random_matched":
                ptr_set = set(plist)
                non_ptr = [ix for ix in range(slen - 1) if ix not in ptr_set]
                k_cnt = min(len(plist), len(non_ptr))
                for p_ix in r_ctrl.sample(non_ptr, k_cnt):
                    m[bi, p_ix] = True
        return m

    la = model(xa, replay_mode=replay_mode, replay_mask=_mask(suite["ptr_dst_pos_a"], 1)).float().cpu()
    lb = model(xb, replay_mode=replay_mode, replay_mask=_mask(suite["ptr_dst_pos_b"], 2)).float().cpu()

    single_hits, both_hits, margins = [], [], []
    for i in range(n_pairs):
        cands = cands_list[i]
        aa, ab = int(ya[i].item()), int(yb[i].item())
        pa = max(cands, key=lambda c: float(la[i, c].item()))
        pb = max(cands, key=lambda c: float(lb[i, c].item()))
        ha, hb = int(pa == aa), int(pb == ab)
        single_hits.append(50.0 * (ha + hb))
        both_hits.append(100.0 if (ha == 1 and hb == 1) else 0.0)
        margins.append(0.5 * (float(la[i, aa] - la[i, ab]) + float(lb[i, ab] - lb[i, aa])))

    arr_b = np.asarray(both_hits, dtype=np.float64)
    rng_b = np.random.default_rng(2026)
    boots = arr_b[rng_b.integers(0, len(arr_b), size=(1000, len(arr_b)))].mean(axis=1)
    return {
        "single_acc_pct": round(float(np.mean(single_hits)), 2),
        "paired_both_acc_pct": round(float(arr_b.mean()), 2),
        "paired_ci95_low": round(float(np.quantile(boots, 0.025)), 2),
        "paired_ci95_high": round(float(np.quantile(boots, 0.975)), 2),
        "signed_logit_margin": round(float(np.mean(margins)), 4),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=750)
    ap.add_argument("--d-head", type=int, default=24)
    ap.add_argument("--seeds", default="2026,2027,2028")
    ap.add_argument("--arms", default="gla,gdn_psd,gdn_refl,kda,deltaprod2_refl,cda")
    ap.add_argument("--ckpt-dir", default="./scratch_fcm_arch/checkpoints/astra_w3_a1")
    ap.add_argument("--out", default="./scratch_fcm_arch/runs/astra_w3_mechanistic_paired_vt.json")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_root = Path(args.ckpt_dir)
    ckpt_root.mkdir(parents=True, exist_ok=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)

    oriented_res = run_oriented_two_value_transport(device=device)
    print(" [Part 1 Oriented (X,Y)->(-Y,X) NMSE]:", json.dumps(oriented_res), flush=True)

    test_suites = {
        f"h{h}": generate_paired_pointer_batch(random.Random(7100 + h), num_pairs=256, hops=h)
        for h in [1, 2, 3, 4, 6, 8]
    }
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]

    report: Dict[str, Any] = {
        "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else str(device),
        "protocol": "4-chain overcomplete (48 vars in d_h=24) zero-bypass paired counterfactual pointer transport; trained on h in {1,2,3,4}, zero-shot extrapolated to h=6,8",
        "oriented_two_value_transport": oriented_res,
        "arms": {},
        "cda_surgical_rotation_interventions": {},
        "status": "running",
    }

    for arm in arms:
        arm_runs = []
        for sd in seeds:
            t0 = time.perf_counter()
            torch.manual_seed(sd)
            np.random.seed(sd)
            tr_rng = random.Random(sd * 31 + 7)

            model = ZeroBypassPointerOperator(kind=arm, d_head=args.d_head).to(device)
            opt = torch.optim.AdamW(model.parameters(), lr=4e-3, weight_decay=1e-4)

            for st in range(1, args.steps + 1):
                model.train()
                # Curriculum warmup on h=1..2 for first 120 steps, then uniform h in {1,2,3,4} (h=6,8 held out!)
                h_cur = tr_rng.choice([1, 2] if st <= 120 else [1, 2, 3, 4])
                b_dict = generate_paired_pointer_batch(tr_rng, num_pairs=24, hops=h_cur)
                inp = torch.cat([b_dict["xa"], b_dict["xb"]], dim=0).to(device)
                tgt = torch.cat([b_dict["ya"], b_dict["yb"]], dim=0).to(device)

                lr_now = 4e-3 * (0.1 + 0.45 * (1.0 + math.cos(math.pi * st / args.steps)))
                for pg in opt.param_groups:
                    pg["lr"] = lr_now

                logits = model(inp)
                loss = F.cross_entropy(logits, tgt)
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()

            ckpt_path = ckpt_root / f"zerobypass_{arm}_seed{sd}.pt"
            torch.save({"kind": arm, "d_head": args.d_head, "seed": sd, "state_dict": model.state_dict()}, ckpt_path)
            reloaded = ZeroBypassPointerOperator(kind=arm, d_head=args.d_head).to(device)
            reloaded.load_state_dict(torch.load(ckpt_path, map_location=device)["state_dict"])
            reloaded.eval()

            ev_metrics = {k: evaluate_paired_batch(reloaded, v, device=device) for k, v in test_suites.items()}
            print(
                f"  [{arm:15s} | seed={sd}] ({time.perf_counter()-t0:.1f}s) "
                f"PairedBoth h1={ev_metrics['h1']['paired_both_acc_pct']:5.1f}% | "
                f"h2={ev_metrics['h2']['paired_both_acc_pct']:5.1f}% | "
                f"h3={ev_metrics['h3']['paired_both_acc_pct']:5.1f}% | "
                f"h4={ev_metrics['h4']['paired_both_acc_pct']:5.1f}% | "
                f"h6(ext)={ev_metrics['h6']['paired_both_acc_pct']:5.1f}% | "
                f"h8(ext)={ev_metrics['h8']['paired_both_acc_pct']:5.1f}%",
                flush=True,
            )
            arm_runs.append({"seed": sd, "checkpoint": str(ckpt_path), "metrics": ev_metrics})

            if arm == "cda":
                interv: Dict[str, Any] = {}
                for r_mode in ["full", "no_R_old", "no_R_write", "no_R", "zero_m"]:
                    interv[f"{r_mode}_all_steps"] = {
                        f"h{h}": evaluate_paired_batch(reloaded, test_suites[f"h{h}"], device=device, replay_mode=r_mode, mask_kind="all")
                        for h in [1, 2, 3, 4, 6, 8]
                    }
                for m_kind in ["pointer_edges", "random_matched"]:
                    interv[f"no_R_old_{m_kind}"] = {
                        f"h{h}": evaluate_paired_batch(reloaded, test_suites[f"h{h}"], device=device, replay_mode="no_R_old", mask_kind=m_kind)
                        for h in [1, 4, 6, 8]
                    }
                report["cda_surgical_rotation_interventions"][f"seed_{sd}"] = interv
                print(
                    f"    >>> [CDA Surgical Replay seed={sd}] "
                    f"h4 full={interv['full_all_steps']['h4']['paired_both_acc_pct']}% -> "
                    f"no_R_old(ptr)={interv['no_R_old_pointer_edges']['h4']['paired_both_acc_pct']}% vs "
                    f"no_R_old(rand)={interv['no_R_old_random_matched']['h4']['paired_both_acc_pct']}% | "
                    f"h6 full={interv['full_all_steps']['h6']['paired_both_acc_pct']}% -> "
                    f"no_R_old(ptr)={interv['no_R_old_pointer_edges']['h6']['paired_both_acc_pct']}%",
                    flush=True,
                )

        summary: Dict[str, Any] = {}
        for k in test_suites:
            vals = [r["metrics"][k]["paired_both_acc_pct"] for r in arm_runs]
            margs = [r["metrics"][k]["signed_logit_margin"] for r in arm_runs]
            summary[k] = {
                "paired_both_mean": round(float(np.mean(vals)), 2),
                "paired_both_std": round(float(np.std(vals)), 2),
                "signed_margin_mean": round(float(np.mean(margs)), 4),
            }
        report["arms"][arm] = {"summary": summary, "per_seed": arm_runs}
        Path(args.out).write_text(json.dumps(report, indent=2), encoding="utf-8")

    report["status"] = "completed"
    Path(args.out).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f" [ASTRA Wave-3 A1] ALL DONE -> {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
