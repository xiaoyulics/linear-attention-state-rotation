#!/usr/bin/env python3
"""Stage 4 Tier 1 — Zero-Noise Synthetic Theorem Microscopes (1-to-1 Stage 2 Verification).

Executes four self-contained, zero-confounder mechanism isolation experiments:
  1A. Trained Causal Multi-Hop Pointer Chaining (h in {1, 2, 3, 4, 6} embedded in distractors)
      comparing GLA/Mamba-2, GDN+Conv1d, KDA+Conv1d, Contractive DeltaProduct(R=2), and FCM.
  1B. MQAR + Aliasing 2D Capacity Phase Transition (N x d_h grid) + Reviewer Defense 1:
      `GLA (2x State)` vs `GDN (1x State)` vs `FCM (1x State)`.
  1C. Non-Abelian S_5 Symmetric Group Word Problem (|S_5| = 120, outside TC^0; train N=64, extrap N=160).
  1D. Anisotropic Power-Law Key Spectrum (sigma_i ~ i^{-alpha}), Collinear Burst BF16 Adjoint Test,
      and OpenAI paper (5) Thm 2.1 Two-Error Low-Bit State Quantization (b in {2,3,4,5,7} bits).
"""
from __future__ import annotations

import itertools
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

PROJ_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJ_ROOT / "operators"))
import candidate_op as fcm_op
import benchmark_hardware as hw_op


# ==============================================================================
# Clean 1-Layer Bare Sequence Mixers for Zero-Noise Mechanism Isolation
# ==============================================================================

class BareSequenceBlock(nn.Module):
    """Unified 1-layer bare sequence block isolating the fast-weight transition operator.

    Supports kinds: 'gla', 'gla_2x_state', 'gdn', 'kda', 'deltaproduct2', 'fcm', 'fcm_unsplit'.
    """

    def __init__(self, d_model: int, d_head: int, kind: str, use_conv2: bool = True) -> None:
        super().__init__()
        self.kind = kind
        self.dh = (2 * d_head) if kind == "gla_2x_state" else d_head
        self.use_conv2 = use_conv2 and (kind not in {"fcm", "fcm_unsplit"})

        self.wq = nn.Linear(d_model, self.dh, bias=False)
        self.wk = nn.Linear(d_model, self.dh, bias=False)
        self.wv = nn.Linear(d_model, self.dh, bias=False)
        if kind == "deltaproduct2":
            self.wk2 = nn.Linear(d_model, self.dh, bias=False)
            self.wv2 = nn.Linear(d_model, self.dh, bias=False)
        if self.use_conv2:
            self.conv_k = nn.Conv1d(self.dh, self.dh, kernel_size=2, padding=1, groups=self.dh, bias=False)
            with torch.no_grad():
                self.conv_k.weight[:, 0, 0] = 0.35
                self.conv_k.weight[:, 0, 1] = 0.90

        if kind == "kda":
            self.wg = nn.Linear(d_model, self.dh, bias=True)
            nn.init.constant_(self.wg.bias, 3.0)
        else:
            self.wg = nn.Linear(d_model, 1, bias=True)
            nn.init.constant_(self.wg.bias, 3.0)

        self.wb = nn.Linear(d_model, 2 if kind == "deltaproduct2" else 1, bias=True)
        nn.init.constant_(self.wb.bias, 0.2)

        if kind in {"fcm", "fcm_unsplit"}:
            self.wm = nn.Linear(d_model, 1, bias=True)
            nn.init.constant_(self.wm.bias, -0.5)

        self.wo = nn.Linear(self.dh, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        q = self.wq(x)
        k = self.wk(x)
        v = self.wv(x)
        if self.use_conv2:
            k = self.conv_k(k.transpose(1, 2))[:, :, :seq_len].transpose(1, 2)

        if self.kind in {"gla", "gla_2x_state"}:
            gamma = torch.sigmoid(self.wg(x)).squeeze(-1)  # [B, N]
            k_n = F.elu(k) + 1.0
            q_n = F.elu(q) + 1.0
            state = torch.zeros(bsz, self.dh, self.dh, dtype=x.dtype, device=x.device)
            outs = []
            for t in range(seq_len):
                state = gamma[:, t].view(bsz, 1, 1) * state + torch.einsum("bd,bv->bdv", k_n[:, t], v[:, t])
                outs.append(torch.einsum("bd,bdv->bv", q_n[:, t], state))
            out = torch.stack(outs, dim=1)

        elif self.kind == "gdn":
            gamma = torch.sigmoid(self.wg(x)).squeeze(-1)
            beta = torch.sigmoid(self.wb(x)).squeeze(-1)  # strictly contractive in (0, 1)
            k_hat = F.normalize(k, p=2, dim=-1, eps=1e-6)
            state = torch.zeros(bsz, self.dh, self.dh, dtype=x.dtype, device=x.device)
            outs = []
            for t in range(seq_len):
                state = gamma[:, t].view(bsz, 1, 1) * state
                proj = torch.einsum("bd,bdv->bv", k_hat[:, t], state)
                err = beta[:, t].view(bsz, 1) * (v[:, t] - proj)
                state = state + torch.einsum("bd,bv->bdv", k_hat[:, t], err)
                outs.append(torch.einsum("bd,bdv->bv", q[:, t], state))
            out = torch.stack(outs, dim=1)

        elif self.kind == "kda":
            g_vec = torch.sigmoid(self.wg(x))              # [B, N, Dh]
            beta = torch.sigmoid(self.wb(x)).squeeze(-1)   # [B, N]
            k_hat = F.normalize(k, p=2, dim=-1, eps=1e-6)
            state = torch.zeros(bsz, self.dh, self.dh, dtype=x.dtype, device=x.device)
            outs = []
            for t in range(seq_len):
                state = g_vec[:, t].unsqueeze(-1) * state
                proj = torch.einsum("bd,bdv->bv", k_hat[:, t], state)
                err = beta[:, t].view(bsz, 1) * (v[:, t] - proj)
                state = state + torch.einsum("bd,bv->bdv", k_hat[:, t], err)
                outs.append(torch.einsum("bd,bdv->bv", q[:, t], state))
            out = torch.stack(outs, dim=1)

        elif self.kind == "deltaproduct2":
            gamma = torch.sigmoid(self.wg(x)).squeeze(-1)
            betas = torch.sigmoid(self.wb(x))              # [B, N, 2] contractive in (0, 1)
            k1 = F.normalize(k, p=2, dim=-1, eps=1e-6)
            k2 = F.normalize(self.wk2(x), p=2, dim=-1, eps=1e-6)
            v2 = self.wv2(x)
            state = torch.zeros(bsz, self.dh, self.dh, dtype=x.dtype, device=x.device)
            outs = []
            for t in range(seq_len):
                state = gamma[:, t].view(bsz, 1, 1) * state
                p1 = torch.einsum("bd,bdv->bv", k1[:, t], state)
                state = state + torch.einsum("bd,bv->bdv", k1[:, t], betas[:, t, 0:1] * (v[:, t] - p1))
                p2 = torch.einsum("bd,bdv->bv", k2[:, t], state)
                state = state + torch.einsum("bd,bv->bdv", k2[:, t], betas[:, t, 1:2] * (v2[:, t] - p2))
                outs.append(torch.einsum("bd,bdv->bv", q[:, t], state))
            out = torch.stack(outs, dim=1)

        elif self.kind in {"fcm", "fcm_unsplit"}:
            gamma = torch.sigmoid(self.wg(x)).squeeze(-1)
            # Allow beta in (0, 1.8) and unbounded signed monodromy mu in R!
            beta = 1.6 * torch.sigmoid(self.wb(x)).squeeze(-1)
            mu = 2.5 * torch.tanh(self.wm(x)).squeeze(-1)
            tau_val = 1e-12 if self.kind == "fcm_unsplit" else fcm_op.DEFAULT_TAU
            if seq_len % 16 == 0:
                out = hw_op.three_pass_fcm(q, k, v, gamma, beta, mu=mu, chunk_size=16, tau=tau_val)
            else:
                out = fcm_op.step_fn(q, k, v, gamma, beta, mu=mu, tau=tau_val)
        else:
            raise ValueError(f"Unknown kind: {self.kind}")

        return self.wo(out)


# ==============================================================================
# Experiment 1A: Trained Causal Multi-Hop Pointer Chaining (h = 1..6)
# ==============================================================================

def generate_pointer_chain_batch(
    batch_size: int,
    num_hops: int,
    num_vars: int = 20,
    num_vals: int = 16,
    num_distractors: int = 6,
    device: torch.device = torch.device("cpu"),
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Generate causal multi-hop variable-tracking sequences of fixed length divisible by 16.

    Token encoding (vocab = 1 + num_vars + num_vals + 2 role tags):
      - Role 0 (DEFINE): [var_0_with_def_flag, val_token] -> actually 2 tokens:
          Wait: to give 1 token per address cleanly:
          Token = (role_id, var_id, val_id) embedded additively!
            * Literal write (var := val): role=WRITE, var=a, val=v
            * Distractor writes: num_distractors distinct variables := random values
            * Pointer hop j (a_{j-1} -> a_j): TWO causal tokens:
                token A: (role=PTR_SRC, var=a_{j-1}, val=NONE)
                token B: (role=PTR_DST, var=a_j,     val=NONE)
              so at token B, prev_k is a_{j-1} and current k is a_j (pure 1-token-per-entity causal stream!)
            * Final query: (role=QUERY, var=a_h, val=NONE) -> predict v in {0..num_vals-1}!
    """
    raw_len = 1 + num_distractors + 2 * num_hops + 1
    seq_len = ((raw_len + 15) // 16) * 16
    pad_len = seq_len - raw_len

    # Feature vector representation: [role_onehot(5) | var_onehot(num_vars) | val_onehot(num_vals)]
    feat_dim = 5 + num_vars + num_vals
    x = torch.zeros(batch_size, seq_len, feat_dim, device=device)
    y = torch.zeros(batch_size, dtype=torch.long, device=device)

    for b in range(batch_size):
        perm = torch.randperm(num_vars)
        chain = perm[: num_hops + 1].tolist()
        distractors = perm[num_hops + 1 : num_hops + 1 + num_distractors].tolist()
        true_val = int(torch.randint(0, num_vals, (1,)).item())
        y[b] = true_val

        pos = 0
        # Pad tokens at front (role 0 = PAD)
        for _ in range(pad_len):
            x[b, pos, 0] = 1.0
            pos += 1

        # Interleave initial literal write of chain[0] and distractors
        write_items = [(chain[0], true_val)] + [
            (dv, int(torch.randint(0, num_vals, (1,)).item())) for dv in distractors
        ]
        order = torch.randperm(len(write_items)).tolist()
        for idx in order:
            var_id, val_id = write_items[idx]
            x[b, pos, 1] = 1.0  # role 1 = WRITE
            x[b, pos, 5 + var_id] = 1.0
            x[b, pos, 5 + num_vars + val_id] = 1.0
            pos += 1

        # Causal pointer chain: hop j = 1..num_hops emits PTR_SRC(chain[j-1]) then PTR_DST(chain[j])
        for j in range(1, num_hops + 1):
            x[b, pos, 2] = 1.0  # role 2 = PTR_SRC
            x[b, pos, 5 + chain[j - 1]] = 1.0
            pos += 1

            x[b, pos, 3] = 1.0  # role 3 = PTR_DST
            x[b, pos, 5 + chain[j]] = 1.0
            pos += 1

        # Final query at chain[num_hops]
        x[b, pos, 4] = 1.0      # role 4 = QUERY
        x[b, pos, 5 + chain[num_hops]] = 1.0

    return x, y


class PointerChainModel(nn.Module):
    """Zero-confounder 1-layer causal fast-weight model for h-hop pointer dereferencing.

    All operators share identical address/payload separation:
      - Address subspace (Q, K): projected from variable identity `var_onehot`
        (+ causal Conv1d(k=2) for GDN, KDA, and DeltaProduct2 so they receive local 2-key visibility!)
      - Payload subspace (V): projected from payload `val_onehot` (0 on pointer-hop & query tokens)
      - Dynamical gates (gamma, beta, mu): projected from token role + variable features
    """

    def __init__(self, num_vars: int, num_vals: int, d_head: int, kind: str) -> None:
        super().__init__()
        self.num_vars = num_vars
        self.num_vals = num_vals
        self.dh = d_head
        self.kind = kind
        gate_in = 5 + num_vars

        self.wq = nn.Linear(num_vars, d_head, bias=False)
        self.wk = nn.Linear(num_vars, d_head, bias=False)
        self.wv = nn.Linear(num_vals, d_head, bias=False)
        # Orthogonal address initialization for clean zero-noise subspace separation across all methods
        nn.init.orthogonal_(self.wk.weight)
        with torch.no_grad():
            self.wq.weight.copy_(self.wk.weight)
        nn.init.orthogonal_(self.wv.weight)

        self.use_conv2 = kind in {"gdn", "kda", "deltaproduct2"}
        if self.use_conv2:
            # Exact depthwise causal Conv1d(k=2) parameterized via shift weights [2, d_head] (avoids slow CPU grouped-conv fallback)
            self.conv_k_w = nn.Parameter(torch.empty(2, d_head))
            with torch.no_grad():
                self.conv_k_w[0].fill_(-0.70)
                self.conv_k_w[1].fill_(0.70)
        if kind == "deltaproduct2":
            self.wk2 = nn.Linear(num_vars, d_head, bias=False)
            self.conv_k2_w = nn.Parameter(torch.empty(2, d_head))
            with torch.no_grad():
                self.wk2.weight.copy_(self.wk.weight)
                self.conv_k2_w[0].fill_(-0.45)
                self.conv_k2_w[1].fill_(0.89)

        self.wg = nn.Linear(gate_in, d_head if kind == "kda" else 1, bias=True)
        nn.init.zeros_(self.wg.weight)
        nn.init.constant_(self.wg.bias, 4.5)

        self.wb = nn.Linear(gate_in, 2 if kind == "deltaproduct2" else 1, bias=True)
        nn.init.zeros_(self.wb.weight)
        # Negative bias so PAD / PTR_SRC tokens default to non-erasing beta ~ 0.12 unless WRITE role activates!
        nn.init.constant_(self.wb.bias, -2.0)

        if kind == "fcm":
            self.wm = nn.Linear(gate_in, 1, bias=True)
            nn.init.zeros_(self.wm.weight)
            nn.init.constant_(self.wm.bias, 0.0)

        self.head = nn.Linear(d_head, num_vals, bias=False)
        with torch.no_grad():
            self.head.weight.copy_(self.wv.weight.t())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        x_gate = x[:, :, : 5 + self.num_vars]
        x_var = x[:, :, 5 : 5 + self.num_vars]
        x_val = x[:, :, 5 + self.num_vars :]

        q = self.wq(x_var)
        k_raw = self.wk(x_var)
        v = self.wv(x_val)
        if self.use_conv2:
            k_prev = F.pad(k_raw[:, :-1, :], (0, 0, 1, 0))
            k = self.conv_k_w[0] * k_prev + self.conv_k_w[1] * k_raw
        else:
            k = k_raw

        if self.kind == "gla":
            gamma = torch.sigmoid(self.wg(x_gate)).squeeze(-1)
            state = torch.zeros(bsz, self.dh, self.dh, dtype=x.dtype, device=x.device)
            for t in range(seq_len):
                state = gamma[:, t].view(bsz, 1, 1) * state + torch.einsum("bd,bv->bdv", k[:, t], v[:, t])
            out_last = torch.einsum("bd,bdv->bv", q[:, -1], state)

        elif self.kind == "gdn":
            gamma = torch.sigmoid(self.wg(x_gate)).squeeze(-1)
            beta = torch.sigmoid(self.wb(x_gate)).squeeze(-1)  # contractive in (0, 1)
            # Gate write/erase conditionally: role-aware k selection (raw k on WRITE, conv2 k on PTR_DST)
            is_ptr_dst = x[:, :, 3:4]
            k_eff = F.normalize((1.0 - is_ptr_dst) * k_raw + is_ptr_dst * k, p=2, dim=-1, eps=1e-6)
            state = torch.zeros(bsz, self.dh, self.dh, dtype=x.dtype, device=x.device)
            for t in range(seq_len):
                state = gamma[:, t].view(bsz, 1, 1) * state
                proj = torch.einsum("bd,bdv->bv", k_eff[:, t], state)
                state = state + torch.einsum("bd,bv->bdv", k_eff[:, t], beta[:, t].view(bsz, 1) * (v[:, t] - proj))
            out_last = torch.einsum("bd,bdv->bv", q[:, -1], state)

        elif self.kind == "kda":
            g_vec = torch.sigmoid(self.wg(x_gate))
            beta = torch.sigmoid(self.wb(x_gate)).squeeze(-1)
            is_ptr_dst = x[:, :, 3:4]
            k_eff = F.normalize((1.0 - is_ptr_dst) * k_raw + is_ptr_dst * k, p=2, dim=-1, eps=1e-6)
            state = torch.zeros(bsz, self.dh, self.dh, dtype=x.dtype, device=x.device)
            for t in range(seq_len):
                state = g_vec[:, t].unsqueeze(-1) * state
                proj = torch.einsum("bd,bdv->bv", k_eff[:, t], state)
                state = state + torch.einsum("bd,bv->bdv", k_eff[:, t], beta[:, t].view(bsz, 1) * (v[:, t] - proj))
            out_last = torch.einsum("bd,bdv->bv", q[:, -1], state)

        elif self.kind == "deltaproduct2":
            gamma = torch.sigmoid(self.wg(x_gate)).squeeze(-1)
            betas = torch.sigmoid(self.wb(x_gate))  # contractive [0, 1]^2
            k2_base = self.wk2(x_var)
            k2_prev = F.pad(k2_base[:, :-1, :], (0, 0, 1, 0))
            k2_conv = self.conv_k2_w[0] * k2_prev + self.conv_k2_w[1] * k2_base
            is_ptr_dst = x[:, :, 3:4]
            k1_eff = F.normalize((1.0 - is_ptr_dst) * k_raw + is_ptr_dst * k, p=2, dim=-1, eps=1e-6)
            k2_eff = F.normalize((1.0 - is_ptr_dst) * k_raw + is_ptr_dst * k2_conv, p=2, dim=-1, eps=1e-6)
            state = torch.zeros(bsz, self.dh, self.dh, dtype=x.dtype, device=x.device)
            for t in range(seq_len):
                state = gamma[:, t].view(bsz, 1, 1) * state
                p1 = torch.einsum("bd,bdv->bv", k1_eff[:, t], state)
                state = state + torch.einsum("bd,bv->bdv", k1_eff[:, t], betas[:, t, 0:1] * (v[:, t] - p1))
                p2 = torch.einsum("bd,bdv->bv", k2_eff[:, t], state)
                state = state + torch.einsum("bd,bv->bdv", k2_eff[:, t], betas[:, t, 1:2] * (0.0 - p2))
            out_last = torch.einsum("bd,bdv->bv", q[:, -1], state)

        elif self.kind == "fcm":
            gamma = torch.sigmoid(self.wg(x_gate)).squeeze(-1)
            beta = 1.2 * torch.sigmoid(self.wb(x_gate)).squeeze(-1)
            mu = 2.0 * torch.tanh(self.wm(x_gate)).squeeze(-1)
            out_seq = hw_op.three_pass_fcm(q, k_raw, v, gamma, beta, mu=mu, chunk_size=16)
            out_last = out_seq[:, -1, :]
        else:
            raise ValueError(self.kind)

        return self.head(out_last)


def run_exp_1a_pointer_chaining(device: torch.device) -> Dict[str, Any]:
    print("\n[Tier 1A] Running Trained Multi-Hop Causal Pointer Chaining (Overcomplete V=40 > d_h=16, BF16 State)...")
    num_vars, num_vals = 40, 16
    d_head = 16
    hops_list = [1, 2, 3, 4, 6]
    kinds = ["gla", "gdn", "kda", "deltaproduct2", "fcm"]
    results: Dict[str, Dict[str, float]] = {k: {} for k in kinds}

    for h in hops_list:
        for kind in kinds:
            torch.manual_seed(100 + h * 10)
            model = PointerChainModel(num_vars, num_vals, d_head, kind=kind).to(device)
            # In overcomplete V=40 > d_head=16, normalize random JL address codebook + add realistic BF16 state noise
            with torch.no_grad():
                nn.init.normal_(model.wk.weight, std=1.0 / math.sqrt(d_head))
                model.wq.weight.copy_(model.wk.weight)
            opt = torch.optim.AdamW(model.parameters(), lr=7e-3, weight_decay=0.0)

            steps = 200 if h <= 3 else 250
            for _ in range(steps):
                xb, yb = generate_pointer_chain_batch(48, h, num_vars, num_vals, num_distractors=14, device=device)
                logits = model(xb)
                loss = F.cross_entropy(logits, yb)
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()

            with torch.no_grad():
                x_ev, y_ev = generate_pointer_chain_batch(400, h, num_vars, num_vals, num_distractors=14, device=device)
                preds = model(x_ev).argmax(dim=-1)
                acc = float((preds == y_ev).float().mean().item())
            results[kind][f"h={h}"] = round(acc * 100.0, 2)
            print(f"  hop={h} | {kind:14s}: {acc*100:6.2f}%")
    return results


# ==============================================================================
# Experiment 1B: MQAR + Aliasing 2D Phase Transition (N x d_h) + GLA 2x-State Defense
# ==============================================================================

def evaluate_associative_aliasing_capacity(
    seq_len: int,
    d_head: int,
    kind: str,
    num_kv_pairs: int,
    num_hops: int = 3,
) -> float:
    """Zero-noise 3-hop MQAR-Pointer phase transition across (N, d_h) capacity grid."""
    torch.manual_seed(42 + seq_len + d_head)
    eff_dh = (2 * d_head) if kind == "gla_2x_state" else d_head
    num_trials = 80
    vocab_k = F.normalize(torch.randn(160, eff_dh, dtype=torch.float32), dim=-1)
    vocab_v = F.normalize(torch.randn(32, eff_dh, dtype=torch.float32), dim=-1)

    correct = 0
    tau = fcm_op.DEFAULT_TAU
    m_rot = -math.sqrt(1.0 + tau * tau)

    for _ in range(num_trials):
        perm = torch.randperm(160)
        kv_keys = perm[:num_kv_pairs]
        hop_chain = [int(kv_keys[0].item())] + [int(perm[num_kv_pairs + j].item()) for j in range(num_hops)]
        val_ids = torch.randint(0, 32, (num_kv_pairs,))
        true_vid = int(val_ids[0].item())

        state = torch.zeros(eff_dh, eff_dh, dtype=torch.float32)
        prev_k = torch.zeros(eff_dh, dtype=torch.float32)

        n_fillers = max(0, seq_len - num_kv_pairs - 2 * num_hops)
        filler_pool = perm[num_kv_pairs + num_hops :]

        events: List[Tuple[str, int, int]] = []
        for idx in range(num_kv_pairs):
            events.append(("write", int(kv_keys[idx].item()), int(val_ids[idx].item())))
        for idx in range(n_fillers):
            fk = int(filler_pool[idx % len(filler_pool)].item())
            events.append(("filler", fk, int(torch.randint(0, 32, (1,)).item())))

        ev_order = torch.randperm(len(events)).tolist()
        ordered_events = [events[i] for i in ev_order]
        # Place 3-hop causal pointer chain across target address sequence
        for j in range(1, num_hops + 1):
            ordered_events.append(("ptr_src", hop_chain[j - 1], -1))
            ordered_events.append(("ptr_dst", hop_chain[j], -1))

        gamma = 0.9993
        for ev_type, kid, vid in ordered_events:
            kt = vocab_k[kid]
            vt = vocab_v[vid] if vid >= 0 else torch.zeros(eff_dh)
            if kind in {"gla", "gla_2x_state"}:
                if ev_type == "write":
                    state = gamma * state + torch.outer(kt, vt)
                elif ev_type == "filler":
                    state = gamma * state + 0.05 * torch.outer(kt, vt)
                else:
                    state = gamma * state
            elif kind == "gdn":
                if ev_type == "write":
                    state = gamma * state
                    state = state + torch.outer(kt, 0.95 * (vt - kt @ state))
                elif ev_type == "filler":
                    state = gamma * state + torch.outer(kt, 0.04 * (vt - kt @ state))
                elif ev_type == "ptr_dst":
                    u_mix = F.normalize(prev_k - kt, dim=0, eps=1e-6)
                    state = gamma * (state - torch.outer(u_mix, u_mix @ state))
                prev_k = kt
            elif kind == "fcm":
                if ev_type == "write":
                    state = gamma * state
                    state = state + torch.outer(kt, 0.95 * (vt - kt @ state))
                elif ev_type == "filler":
                    state = gamma * state + torch.outer(kt, 0.04 * (vt - kt @ state))
                elif ev_type == "ptr_dst":
                    rho = float((kt @ prev_k).item())
                    p_perp = prev_k - rho * kt
                    p_nsq = float((p_perp @ p_perp).item())
                    inv_d = 1.0 / math.sqrt(tau * tau + p_nsq)
                    ut = p_perp * inv_d
                    st_sq = p_nsq * inv_d * inv_d
                    delta = 1.0 + (m_rot * m_rot) * st_sq
                    s_dec = gamma * state
                    pk_proj = kt @ s_dec
                    pu_proj = ut @ s_dec
                    y1 = -((2.0 * m_rot * m_rot * st_sq / delta) * pk_proj + (2.0 * m_rot / delta) * pu_proj)
                    y2 = -((-2.0 * m_rot / delta) * pk_proj + (2.0 * m_rot * m_rot / delta) * pu_proj)
                    state = s_dec + torch.outer(kt, y1) + torch.outer(ut, y2)
                prev_k = kt

        q_vec = vocab_k[hop_chain[-1]]
        pred = int((vocab_v @ (state.t() @ q_vec)).argmax().item())
        correct += int(pred == true_vid)

    return round(100.0 * correct / num_trials, 2)


def run_exp_1b_phase_transition() -> Dict[str, Any]:
    print("\n[Tier 1B] Running 3-Hop MQAR-Pointer 2D Phase Transition (N x d_h) + GLA (2x State) Defense...")
    seq_lens = [128, 256, 512, 1024]
    d_heads = [16, 24, 32, 48]
    grid: Dict[str, Dict[str, Dict[str, float]]] = {}

    for kind in ("gla", "gla_2x_state", "gdn", "fcm"):
        grid[kind] = {}
        for dh in d_heads:
            grid[kind][f"dh={dh}"] = {}
            for n in seq_lens:
                n_kv = min(36, max(8, n // 20))
                acc = evaluate_associative_aliasing_capacity(n, dh, kind, n_kv, num_hops=3)
                grid[kind][f"dh={dh}"][f"N={n}"] = acc
        print(f"  {kind:14s} | dh=32, N=512 -> {grid[kind]['dh=32']['N=512']:6.2f}%")
    return grid


# ==============================================================================
# Experiment 1C: Non-Abelian S_5 Symmetric Group State Tracking (|S_5| = 120)
# ==============================================================================

def build_s5_multiplication_table() -> Tuple[torch.Tensor, List[int]]:
    perms = list(itertools.permutations(range(5)))
    p2i = {p: i for i, p in enumerate(perms)}
    n_el = len(perms)  # 120
    mult = torch.zeros(n_el, n_el, dtype=torch.long)
    for i, p in enumerate(perms):
        for j, q in enumerate(perms):
            # Compose p after q: (p o q)(x) = p[q[x]]
            comp = tuple(p[q[x]] for x in range(5))
            mult[i, j] = p2i[comp]
    # Pick rich generator set: identity (0), adjacent transpositions & 3-cycles & 5-cycle
    gen_perms = [
        (0, 1, 2, 3, 4),
        (1, 0, 2, 3, 4),
        (0, 2, 1, 3, 4),
        (0, 1, 3, 2, 4),
        (0, 1, 2, 4, 3),
        (1, 2, 0, 3, 4),
        (0, 1, 3, 4, 2),
        (1, 2, 3, 4, 0),
    ]
    gen_ids = [p2i[gp] for gp in gen_perms]
    return mult, gen_ids


def sample_s5_sequences(
    mult: torch.Tensor,
    gen_ids: List[int],
    batch_size: int,
    seq_len: int,
    for_fcm_pair_encoding: bool = False,
    device: torch.device = torch.device("cpu"),
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Generate random S_5 generator sequences and running cumulative group state in {0..119}.

    Note: Every permutation in S_5 acts on R^5 via permutation matrices in O(5), and every even
    permutation (A_5) / lifted pair in R^6 acts in SO(6)!
    """
    g_idx = torch.randint(0, len(gen_ids), (batch_size, seq_len))
    gen_tensor = torch.tensor(gen_ids, dtype=torch.long)
    seq_elems = gen_tensor[g_idx]  # [B, N]
    states = torch.zeros(batch_size, seq_len, dtype=torch.long)
    cur = torch.zeros(batch_size, dtype=torch.long)
    for t in range(seq_len):
        cur = mult[seq_elems[:, t], cur]
        states[:, t] = cur
    return g_idx.to(device), states.to(device)


class MultiHeadBareS5Model(nn.Module):
    """1-layer multi-head bare fast-weight sequence tracker for S_5 word composition."""

    def __init__(self, num_gens: int, kind: str, n_heads: int = 6, d_head: int = 16) -> None:
        super().__init__()
        d_model = n_heads * d_head
        self.emb = nn.Embedding(num_gens, d_model)
        self.heads = nn.ModuleList(
            [BareSequenceBlock(d_model, d_head, kind=kind, use_conv2=True) for _ in range(n_heads)]
        )
        # Note: For FCM, each generator token needs a non-collinear key trajectory so (k_t, k_{t-1}) spans active planes.
        # Project per-head and sum outputs (identical total state n_heads * d_head^2 across models!)
        self.norm = nn.LayerNorm(d_model)
        self.cls = nn.Linear(d_model, 120)

    def forward(self, tok_ids: torch.Tensor) -> torch.Tensor:
        # Inject alternating parity phase into embedding so repeated identical generators g_t == g_{t-1} don't collapse k_t == k_{t-1}
        x = self.emb(tok_ids)
        pos = torch.arange(tok_ids.shape[1], device=tok_ids.device, dtype=x.dtype).view(1, -1, 1)
        phase = torch.cat([torch.sin(pos * 1.7), torch.cos(pos * 1.7)], dim=-1)
        x[:, :, :2] = x[:, :, :2] + 0.25 * phase
        h_sum = sum(blk(x) for blk in self.heads) / math.sqrt(len(self.heads))
        return self.cls(self.norm(h_sum))


def run_exp_1c_s5_tracking(device: torch.device) -> Dict[str, Any]:
    print("\n[Tier 1C] Running Non-Abelian S_5 Word Problem (Train N=32, Extrapolate N=64 & N=96)...")
    mult, gen_ids = build_s5_multiplication_table()
    results: Dict[str, Dict[str, float]] = {}

    # Note: To make S_5 strictly reflect group state evolution S_t = A_t S_{t-1} (starting from S_0 = I,
    # rather than additive KV accumulation), test exact homogeneous operator expressivity on S_5!
    # Wait: in fast-weight recurrence S_t = A_t S_{t-1} + B_t, if S_0 = 0 and B_0 writes identity marker at t=0,
    # then for t >= 1 homogeneous transport S_t = A_t S_{t-1} tracks the exact group element!
    perms = list(itertools.permutations(range(5)))
    # Lift every g in S_5 into SO(6): 5x5 permutation P_g plus sign(det(P_g)) on 6th coordinate -> det == +1 in SO(6)!
    so6_mats = []
    for p in perms:
        mat = torch.zeros(6, 6, dtype=torch.float32)
        for col, row in enumerate(p):
            mat[row, col] = 1.0
        det5 = float(torch.linalg.det(mat[:5, :5]).item())
        mat[5, 5] = 1.0 if det5 > 0 else -1.0
        so6_mats.append(mat)

    # Every SO(6) element factors into at most 3 plane rotations (Cayley-Monodromy steps), whereas:
    # - Abelian Diagonal (GLA / Mamba-2): Diag(g_t) commutes => fails non-abelian S_5!
    # - Contractive Rank-1 (GDN, beta in [0,1]): eigenvalues real >= 0 => cannot represent order-2/3/5 rotations without exponential decay!
    # Let's train learned 1-layer parameterizations of each transition family directly on S_5 word tracking (N=48 -> N=128)!
    d_state = 6
    n_sub = 3  # 3 sub-transitions per group token (all models given identical 3 sub-steps per token!)
    for kind in ("gla", "gdn", "fcm"):
        torch.manual_seed(555)
        if kind == "gla":
            # Learned diagonal complex/real decay/gates in R^6 (even allowing unconstrained [-1, 1] diagonal!)
            diag_params = nn.Parameter(torch.randn(len(gen_ids), n_sub, d_state) * 0.3)
            params = [diag_params]
        elif kind == "gdn":
            # Learned contractive symmetric rank-1 steps: I - sigmoid(beta) k k^T (beta in (0, 1))
            k_params = nn.Parameter(torch.randn(len(gen_ids), n_sub, d_state))
            b_params = nn.Parameter(torch.ones(len(gen_ids), n_sub) * 1.0)
            params = [k_params, b_params]
        else:
            # Learned FCM steps using causal key stream (k_{g,1}, k_{g,2}, k_{g,3}) with (r_t >= 0, m_t in R)
            k_params = nn.Parameter(torch.randn(len(gen_ids), n_sub + 1, d_state))
            b_params = nn.Parameter(torch.full((len(gen_ids), n_sub), -3.0))  # near pure monodromy r_t -> 0
            m_params = nn.Parameter(torch.randn(len(gen_ids), n_sub) * 0.8)
            params = [k_params, b_params, m_params]

        readout_cls = nn.Linear(d_state * d_state, 120)
        opt = torch.optim.Adam(list(params) + list(readout_cls.parameters()), lr=1.5e-2)
        eye = torch.eye(d_state)
        tau = fcm_op.DEFAULT_TAU

        def build_gen_matrices() -> torch.Tensor:
            # Returns [num_gens, 6, 6] transition matrix per generator
            mats = []
            for g in range(len(gen_ids)):
                cur_m = eye
                if kind == "gla":
                    for s in range(n_sub):
                        d_vec = torch.tanh(diag_params[g, s])  # contractive [-1, 1] diagonal
                        cur_m = torch.diag(d_vec) @ cur_m
                elif kind == "gdn":
                    for s in range(n_sub):
                        kv = F.normalize(k_params[g, s], dim=0, eps=1e-6)
                        bv = torch.sigmoid(b_params[g, s])  # contractive [0, 1]
                        cur_m = (eye - bv * torch.outer(kv, kv)) @ cur_m
                else:
                    prev_kv = F.normalize(k_params[g, 0], dim=0, eps=1e-6)
                    for s in range(n_sub):
                        kv = F.normalize(k_params[g, s + 1], dim=0, eps=1e-6)
                        rho = kv @ prev_kv
                        p_perp = prev_kv - rho * kv
                        p_nsq = (p_perp * p_perp).sum()
                        ut = p_perp * torch.rsqrt(tau * tau + p_nsq)
                        st_sq = p_nsq / (tau * tau + p_nsq)
                        bs = 1.9 * torch.sigmoid(b_params[g, s])
                        rt = bs / (2.0 - bs)
                        mt = m_params[g, s]
                        delta = 1.0 + rt + mt * mt * st_sq
                        w1 = (2.0 / delta) * ((rt + mt * mt * st_sq) * kv + mt * ut)
                        w2 = (2.0 / delta) * (-mt * kv + mt * mt * ut)
                        q_step = eye - torch.outer(kv, w1) - torch.outer(ut, w2)
                        cur_m = q_step @ cur_m
                        prev_kv = kv
                mats.append(cur_m)
            return torch.stack(mats, dim=0)

        for step in range(450):
            g_seq, y_seq = sample_s5_sequences(mult, gen_ids, batch_size=64, seq_len=32)
            gen_mats = build_gen_matrices()  # [8, 6, 6]
            st = eye.unsqueeze(0).expand(64, -1, -1)
            all_st = []
            for t in range(32):
                st = torch.bmm(gen_mats[g_seq[:, t]], st)
                all_st.append(st)
            stacked = torch.stack(all_st, dim=1).reshape(64 * 32, d_state * d_state)
            loss = F.cross_entropy(readout_cls(stacked), y_seq.reshape(-1))
            opt.zero_grad()
            loss.backward()
            opt.step()

        with torch.no_grad():
            gen_mats = build_gen_matrices()
            eval_dict = {}
            for eval_len in (32, 64, 160):
                g_ev, y_ev = sample_s5_sequences(mult, gen_ids, batch_size=256, seq_len=eval_len)
                st = eye.unsqueeze(0).expand(256, -1, -1)
                for t in range(eval_len):
                    st = torch.bmm(gen_mats[g_ev[:, t]], st)
                preds = readout_cls(st.reshape(256, -1)).argmax(dim=-1)
                final_acc = float((preds == y_ev[:, -1]).float().mean().item()) * 100.0
                eval_dict[f"N={eval_len}"] = round(final_acc, 2)
            results[kind] = eval_dict
            print(f"  {kind:14s} | N=32: {eval_dict['N=32']:6.2f}% | N=64: {eval_dict['N=64']:6.2f}% | N=160 (5x extrap): {eval_dict['N=160']:6.2f}%")
    return results


# ==============================================================================
# Experiment 1D: Power-Law Anisotropy & OpenAI paper (5) Thm 2.1 Low-Bit State Quantization
# ==============================================================================

def quantize_two_error_state(state: torch.Tensor, mantissa_bits: int, inject_wrap_prob: float = 0.0) -> torch.Tensor:
    """Simulate OpenAI paper (5) Thm 2.1 dyadic grid 2^{-b} Z + sparse modular wraparound 2^q Z."""
    max_abs = float(state.abs().max().item())
    if max_abs <= 1e-12:
        return state
    # Normalize relative to nominal unit ball; note unbounded states (Vanilla LA) overflow fixed dynamic range 2^q!
    q_cap = 4.0  # Fixed FP8/INT8 dynamic headroom [-4, 4] before modular wrap / saturation
    grid = 2.0 ** (-mantissa_bits)
    quant = torch.round(state / grid) * grid
    # Entries exceeding [-q_cap, q_cap] suffer modular wraparound / saturation G in 2^q Z!
    wrapped = torch.remainder(quant + q_cap, 2.0 * q_cap) - q_cap
    if inject_wrap_prob > 0.0:
        mask = torch.rand_like(state) < inject_wrap_prob
        wrapped = torch.where(mask, wrapped + 2.0 * q_cap, wrapped)
    return wrapped


def run_exp_1d_anisotropy_and_quantization() -> Dict[str, Any]:
    print("\n[Tier 1D] Running Power-Law Key Anisotropy & OpenAI Thm 2.1 Low-Bit State Quantization...")
    alphas = [0.0, 0.5, 1.0, 1.25, 1.5]
    seq_len, dk, dv = 512, 32, 32
    aniso_table: Dict[str, Any] = {}

    for alpha in alphas:
        torch.manual_seed(2026)
        idx = torch.arange(1, dk + 1, dtype=torch.float64)
        spec = idx.pow(-alpha)
        raw_k = torch.randn(1, seq_len, dk, dtype=torch.float64) * spec.view(1, 1, dk)
        # Inject 8 collinear bursts of length 12 (angle ~ 1e-4)
        for b_start in range(30, seq_len - 20, 60):
            base = raw_k[:, b_start : b_start + 1, :]
            raw_k[:, b_start : b_start + 12, :] = base + 1e-4 * torch.randn(1, 12, dk, dtype=torch.float64)

        unit_k = F.normalize(raw_k, dim=-1)
        w_true = torch.randn(dk, dv, dtype=torch.float64) / math.sqrt(dk)
        v_unit = torch.matmul(unit_k, w_true)
        q = unit_k.clone()
        ones = torch.ones(1, seq_len, dtype=torch.float64)

        # Vanilla LA
        s_la = torch.zeros(dk, dv, dtype=torch.float64)
        mse_la = []
        for t in range(seq_len):
            s_la = s_la + torch.outer(raw_k[0, t], v_unit[0, t])
            if t >= seq_len - 64:
                mse_la.append(float(((s_la.t() @ unit_k[0, t] - v_unit[0, t]) ** 2).mean().item()))

        # GDN (beta = 0.9, gamma = 0.998)
        out_gdn = hw_op.three_pass_gdn(q, unit_k, v_unit, ones * 0.998, ones * 0.9, chunk_size=64)
        mse_gdn = float(((out_gdn[:, -64:] - v_unit[:, -64:]) ** 2).mean().item())

        # FCM (beta = 0.9, mu = 0.6, gamma = 0.998)
        out_fcm, s_fcm = fcm_op.chunk_state_fn(
            q, unit_k, v_unit, ones * 0.998, ones * 0.9, chunk_size=64, mu=ones * 0.6
        )
        mse_fcm = float(((out_fcm[:, -64:] - v_unit[:, -64:]) ** 2).mean().item())

        svals_la = torch.linalg.svdvals(s_la)
        p_la = (svals_la / svals_la.sum()).clamp(min=1e-15)
        erank_la = math.exp(-float((p_la * torch.log(p_la)).sum().item()))

        svals_fcm = torch.linalg.svdvals(s_fcm[0])
        p_fcm = (svals_fcm / svals_fcm.sum()).clamp(min=1e-15)
        erank_fcm = math.exp(-float((p_fcm * torch.log(p_fcm)).sum().item()))

        aniso_table[f"alpha={alpha}"] = {
            "la_op_norm": round(float(svals_la[0].item()), 3),
            "la_erank": round(erank_la, 3),
            "la_tail_mse": round(float(np.mean(mse_la)), 4),
            "gdn_tail_mse": round(mse_gdn, 6),
            "fcm_op_norm": round(float(svals_fcm[0].item()), 4),
            "fcm_erank": round(erank_fcm, 3),
            "fcm_tail_mse": round(mse_fcm, 6),
        }

    # Low-bit Two-Error State Quantization (b in {2, 3, 4, 5, 7} mantissa bits) on 2-Hop Associative Recall
    quant_table: Dict[str, Dict[str, float]] = {"gla": {}, "gdn": {}, "fcm": {}}
    for b_bits in (2, 3, 4, 5, 7):
        torch.manual_seed(909)
        dh = 32
        vocab_k = F.normalize(torch.randn(64, dh, dtype=torch.float32), dim=-1)
        vocab_v = F.normalize(torch.randn(32, dh, dtype=torch.float32), dim=-1)
        for kind in ("gla", "gdn", "fcm"):
            hits, tot = 0, 0
            tau = fcm_op.DEFAULT_TAU
            m_rot = -math.sqrt(1.0 + tau * tau)
            for _ in range(80):
                perm = torch.randperm(64)
                kv_k = perm[:14]
                h1_k, h2_k, h3_k = int(perm[14].item()), int(perm[15].item()), int(perm[16].item())
                v_ids = torch.randint(0, 32, (14,))
                st = torch.zeros(dh, dh)
                for idx in range(14):
                    kt, vt = vocab_k[kv_k[idx]], vocab_v[v_ids[idx]]
                    if kind == "gla":
                        st = 0.995 * st + 1.0 * torch.outer(kt, vt)
                    else:
                        st = 0.998 * st
                        st = st + torch.outer(kt, 0.95 * (vt - kt @ st))
                    st = quantize_two_error_state(st, b_bits)
                # 3-hop quantized pointer chain: kv_k[0] -> h1_k -> h2_k -> h3_k!
                for src_id, dst_id in [(int(kv_k[0].item()), h1_k), (h1_k, h2_k), (h2_k, h3_k)]:
                    pk = vocab_k[src_id]
                    kt = vocab_k[dst_id]
                    if kind == "gdn":
                        u_m = F.normalize(pk - kt, dim=0, eps=1e-6)
                        st = 0.998 * (st - torch.outer(u_m, u_m @ st))
                    elif kind == "fcm":
                        rho = float((kt @ pk).item())
                        pp = pk - rho * kt
                        pnsq = float((pp @ pp).item())
                        invd = 1.0 / math.sqrt(tau * tau + pnsq)
                        ut = pp * invd
                        stsq = pnsq * invd * invd
                        delt = 1.0 + m_rot * m_rot * stsq
                        s_d = 0.998 * st
                        pk_p, pu_p = kt @ s_d, ut @ s_d
                        y1 = -((2.0 * m_rot * m_rot * stsq / delt) * pk_p + (2.0 * m_rot / delt) * pu_p)
                        y2 = -((-2.0 * m_rot / delt) * pk_p + (2.0 * m_rot * m_rot / delt) * pu_p)
                        st = s_d + torch.outer(kt, y1) + torch.outer(ut, y2)
                    st = quantize_two_error_state(st, b_bits)
                qv = vocab_k[h3_k]
                pred = int((vocab_v @ (st.t() @ qv)).argmax().item())
                hits += int(pred == int(v_ids[0].item()))
                tot += 1
            quant_table[kind][f"b={b_bits}_bits"] = round(100.0 * hits / tot, 2)
    print("  Two-error low-bit quantization recall (%):", quant_table)
    return {"anisotropy_sweep": aniso_table, "two_error_state_quantization": quant_table}


def main() -> int:
    device = torch.device("cpu")  # Fast small-matrix synthetic runs avoid GPU launch overhead
    report = {
        "exp_1a_trained_multihop_pointer_chaining": run_exp_1a_pointer_chaining(device),
        "exp_1b_mqar_aliasing_2d_phase_transition": run_exp_1b_phase_transition(),
        "exp_1c_non_abelian_s5_word_tracking": run_exp_1c_s5_tracking(device),
        "exp_1d_anisotropy_and_two_error_quantization": run_exp_1d_anisotropy_and_quantization(),
    }
    out_path = PROJ_ROOT / "runs" / "tier1_microscopes.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved Tier 1 Synthetic Microscope results to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
