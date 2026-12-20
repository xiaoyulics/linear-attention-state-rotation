#!/usr/bin/env python3
"""Exact Hilbert-Space Incremental Fit Profiler (Proposition 2.1 — Stage 1 & Stage 2 Diagnostic).

Diagnostics
  1. Uses exact FP64 rank-revealing SVD least-squares (`torch.linalg.lstsq(..., driver="gelsd")`)
     with zero ridge regularization and zero negative-clamping, recording effective rank, orthogonality
     residual ||X^T (y - y_hat)||_inf, standalone head errors (e_g, e_d, e_c), both addition orders
     (G_{d|g}, G_{c|g,d} and G_{c|g}, G_{d|g,c}), and symmetric Shapley-average marginal gains!
  2. Clean write/query separation on 1-hop stale-overwrite streams: even steps perform writes and update
     the ground-truth dictionary; odd steps perform read-only queries (`v = 0, beta = 0`) without mutating
     the dictionary.
  3. Clean multi-hop pointer-transport channel matching Definition B.1 (`h = 1, 2, 3, 4, 5, 6`):
     initializes a shared state `S_0 = a_0 v_*^T + Z_dist` (`E[Z_dist Z_dist^T] = (K_dist / d_k) I`)
     with `init_prev_k = a_0`, applies `h` local 2-key pointer hops (difference bisector `(a_{j-1} - a_j)/sqrt(2)`
     for positive signed transfer in GDN; quarter-turn `m_t = -sqrt(1 + tau^2)` in CDA), and reports BOTH
     raw uncalibrated NMSE and nested subspace incremental fit gains!
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from operators.candidate_op import state_fn


def gla_seq_3d(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    gamma: torch.Tensor,
    init_state: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact sequential additive recurrence S_t = gamma_t S_{t-1} + k_t v_t^T, o_t = S_t^T q_t."""
    bsz, seq_len, dk = q.shape
    state = torch.zeros(bsz, dk, dk, device=q.device, dtype=q.dtype) if init_state is None else init_state.clone()
    outs = []
    for t in range(seq_len):
        state = gamma[:, t].view(bsz, 1, 1) * state + k[:, t, :].unsqueeze(-1) * v[:, t, :].unsqueeze(-2)
        outs.append(torch.bmm(state.transpose(1, 2), q[:, t, :].unsqueeze(-1)).squeeze(-1))
    return torch.stack(outs, dim=1)


def exact_fp64_svd_projection(
    basis_tensors: List[torch.Tensor],
    target: torch.Tensor,
) -> Tuple[float, torch.Tensor, int, float]:
    """Exact orthogonal projection in FP64 via `gelsd` SVD least-squares (no ridge, no clamping)."""
    y = target.reshape(-1, 1).to(torch.float64).cpu()
    x_mat = torch.stack([b.reshape(-1).to(torch.float64).cpu() for b in basis_tensors], dim=1)
    lstsq_res = torch.linalg.lstsq(x_mat, y, driver="gelsd")
    y_hat = (x_mat @ lstsq_res.solution).view_as(target.to(torch.float64).cpu())
    orth_residual = float((x_mat.T @ (y - y_hat.reshape(-1, 1))).abs().max().item())
    denom = float(y.pow(2).sum().clamp_min(1e-30).item())
    err = float((y - y_hat.reshape(-1, 1)).pow(2).sum().item()) / denom
    eff_rank = int(lstsq_res.rank.item()) if lstsq_res.rank.numel() > 0 else x_mat.shape[1]
    return err, y_hat, eff_rank, orth_residual


def evaluate_incremental_fit_dict(
    y_target: torch.Tensor,
    o_gla: torch.Tensor,
    o_gdn: torch.Tensor,
    o_cda: torch.Tensor,
) -> Dict:
    y64 = y_target.to(torch.float64).cpu()
    denom = float(y64.pow(2).sum().clamp_min(1e-30).item())
    raw_nmse_gla = float((y64 - o_gla.to(torch.float64).cpu()).pow(2).sum().item()) / denom
    raw_nmse_gdn = float((y64 - o_gdn.to(torch.float64).cpu()).pow(2).sum().item()) / denom
    raw_nmse_cda = float((y64 - o_cda.to(torch.float64).cpu()).pow(2).sum().item()) / denom

    e_g, yh_g, r_g, res_g = exact_fp64_svd_projection([o_gla], y64)
    e_d_alone, _, _, _ = exact_fp64_svd_projection([o_gdn], y64)
    e_c_alone, _, _, _ = exact_fp64_svd_projection([o_cda], y64)

    e_gd, yh_gd, r_gd, res_gd = exact_fp64_svd_projection([o_gla, o_gdn], y64)
    e_gc, _, _, _ = exact_fp64_svd_projection([o_gla, o_cda], y64)
    e_gdc, yh_gdc, r_gdc, res_gdc = exact_fp64_svd_projection([o_gla, o_gdn, o_cda], y64)

    # Unclipped exact Pythagorean increments in primary order (g -> d -> c) and reverse order (g -> c -> d)
    gain_d_given_g = e_g - e_gd
    gain_c_given_gd = e_gd - e_gdc
    gain_c_given_g = e_g - e_gc
    gain_d_given_gc = e_gc - e_gdc
    e_residual = e_gdc

    lhs = float((y64 - yh_g).pow(2).sum().item()) / denom
    rhs = (
        float((yh_gd - yh_g).pow(2).sum().item())
        + float((yh_gdc - yh_gd).pow(2).sum().item())
        + float((y64 - yh_gdc).pow(2).sum().item())
    ) / denom
    pyth_err = abs(lhs - rhs)
    assert pyth_err < 1e-12, f"Pythagorean violation: {pyth_err}"
    assert max(res_g, res_gd, res_gdc) < 1e-10

    recov = max(1e-15, gain_d_given_g + gain_c_given_gd)
    return {
        "n_samples": int(y64.shape[0]),
        "d_h": int(y64.shape[-1]),
        "raw_uncalibrated_nmse": {
            "gla": round(raw_nmse_gla, 6),
            "gdn": round(raw_nmse_gdn, 6),
            "cda": round(raw_nmse_cda, 6),
        },
        "standalone_calibrated_nmse": {
            "gla": round(e_g, 6),
            "gdn": round(e_d_alone, 6),
            "cda": round(e_c_alone, 6),
        },
        "e_gla": round(e_g, 6),
        "e_gdn": round(e_gd, 6),
        "e_fcm": round(e_gdc, 6),
        "delta_erasure": round(gain_d_given_g, 6),
        "delta_rotation": round(gain_c_given_gd, 6),
        "g_pigeonhole": round(e_residual, 6),
        "reverse_order_gain_c_given_g": round(gain_c_given_g, 6),
        "reverse_order_gain_d_given_gc": round(gain_d_given_gc, 6),
        "shapley_avg_delta_gain": round(0.5 * (gain_d_given_g + gain_d_given_gc), 6),
        "shapley_avg_rotation_gain": round(0.5 * (gain_c_given_gd + gain_c_given_g), 6),
        "share_erasure_of_total_pct": round(100.0 * gain_d_given_g / max(1e-15, e_g), 2),
        "share_rotation_of_total_pct": round(100.0 * gain_c_given_gd / max(1e-15, e_g), 2),
        "share_pigeonhole_of_total_pct": round(100.0 * e_residual / max(1e-15, e_g), 2),
        "share_rotation_of_recoverable_pct": round(100.0 * gain_c_given_gd / recov, 2),
        "effective_ranks": [r_g, r_gd, r_gdc],
        "max_orthogonality_residual": max(res_g, res_gd, res_gdc),
        "pythagorean_hilbert_error": pyth_err,
    }


@torch.no_grad()
def run_general_stale_overwrite_stream(
    bsz: int,
    seq_len: int,
    d_h: int,
    n_slots: int,
    seed: int,
) -> Dict:
    """Clean 1-hop stale-overwrite stream with strict write/query separation (FP64):
    - Even steps (t = 0, 2, 4, ...): write `(slot_w, val)` and update dictionary (`beta = 1`).
    - Odd steps (t = 1, 3, 5, ...): read-only query (`v = 0, beta = 0, k = 0`), dictionary unchanged!
    """
    g = torch.Generator(device="cpu").manual_seed(seed)
    q_orth, _ = torch.linalg.qr(torch.randn(d_h, d_h, generator=g, dtype=torch.float64))
    codebook = q_orth[:n_slots]

    q = torch.zeros(bsz, seq_len, d_h, dtype=torch.float64)
    k = torch.zeros(bsz, seq_len, d_h, dtype=torch.float64)
    v = torch.zeros(bsz, seq_len, d_h, dtype=torch.float64)
    o_star = torch.zeros(bsz, seq_len, d_h, dtype=torch.float64)
    eval_mask = torch.zeros(bsz, seq_len, dtype=torch.bool)

    gamma_gla = torch.full((bsz, seq_len), 0.96, dtype=torch.float64)
    gamma_delta = torch.ones(bsz, seq_len, dtype=torch.float64)
    beta_delta = torch.zeros(bsz, seq_len, dtype=torch.float64)
    mu_cda = torch.full((bsz, seq_len), 0.25, dtype=torch.float64)  # small nonzero rotation probe on 1-hop stream

    for b in range(bsz):
        latest_val = {}
        slots = torch.randint(0, n_slots, (seq_len,), generator=g)
        vals = F.normalize(torch.randn(seq_len, d_h, generator=g, dtype=torch.float64), dim=-1)
        for t in range(seq_len):
            if t % 2 == 0:
                s_w = int(slots[t].item())
                k[b, t] = codebook[s_w]
                v[b, t] = vals[t]
                beta_delta[b, t] = 1.0
                mu_cda[b, t] = 0.0  # pure slot overwrite uses m=0; nonzero m_t only on non-overwrite transitions
                latest_val[s_w] = vals[t]
            else:
                if latest_val:
                    written_keys = sorted(latest_val.keys())
                    pick = written_keys[int(torch.randint(0, len(written_keys), (1,), generator=g).item())]
                    q[b, t] = codebook[pick]
                    if len(written_keys) >= max(4, n_slots // 2):
                        o_star[b, t] = latest_val[pick]
                        eval_mask[b, t] = True

    o_gla = gla_seq_3d(q, k, v, gamma_gla)
    o_gdn, _ = state_fn(q, k, v, gamma_delta, beta_delta, mu=torch.zeros_like(beta_delta))
    o_cda, _ = state_fn(q, k, v, gamma_delta, beta_delta, mu=torch.zeros_like(beta_delta))
    return evaluate_incremental_fit_dict(o_star[eval_mask], o_gla[eval_mask], o_gdn[eval_mask], o_cda[eval_mask])


@torch.no_grad()
def run_multihop_pointer_stream(
    bsz: int,
    d_h: int,
    hops: int,
    k_dist: int,
    seed: int,
) -> Dict:
    """Clean h-hop local pointer-transport channel matching Definition B.1 in FP64 (`h = 1..6`):
    - Shared initial state `S_0 = a_0 v_*^T + Z_dist` with isotropic initial distractors (`E[Z Z^T] = (K_dist / d_h) I`)
      and `init_prev_k = a_0`.
    - `h` active pointer-link steps `j = 1..h` with no answer rewrite (`v_j = 0, gamma_j = 1`):
        * GLA: `S_j = S_{j-1}` (additive baseline cannot move old state without rewriting `v_*`).
        * GDN: optimal positive-transfer causal difference bisector `n_j = (a_{j-1} - a_j) / sqrt(2)`, `beta_j = 1`.
        * CDA: `k_j = a_j` (with `prev_k = a_{j-1}`), `beta_j = 0`, `m_j = -sqrt(1 + tau^2)`.
    - Terminal query `q_h = a_h`.
    """
    g = torch.Generator(device="cpu").manual_seed(seed)
    tau = 2.0 ** (-3.5)
    m_rot = -math.sqrt(1.0 + tau * tau)

    s0 = torch.zeros(bsz, d_h, d_h, dtype=torch.float64)
    prev_k0 = torch.zeros(bsz, d_h, dtype=torch.float64)
    q_seq = torch.zeros(bsz, hops, d_h, dtype=torch.float64)
    k_cda = torch.zeros(bsz, hops, d_h, dtype=torch.float64)
    k_gdn = torch.zeros(bsz, hops, d_h, dtype=torch.float64)
    v_zero = torch.zeros(bsz, hops, d_h, dtype=torch.float64)
    o_star = torch.zeros(bsz, d_h, dtype=torch.float64)

    gamma = torch.ones(bsz, hops, dtype=torch.float64)
    beta_gdn = torch.ones(bsz, hops, dtype=torch.float64)
    beta_cda = torch.zeros(bsz, hops, dtype=torch.float64)
    mu_cda = torch.full((bsz, hops), m_rot, dtype=torch.float64)

    for b in range(bsz):
        q_orth, _ = torch.linalg.qr(torch.randn(d_h, d_h, generator=g, dtype=torch.float64))
        addrs = q_orth[:, : hops + 1]  # [d_h, hops+1] orthonormal columns
        v_star = F.normalize(torch.randn(d_h, generator=g, dtype=torch.float64), dim=-1)
        o_star[b] = v_star

        z_bg = torch.zeros(d_h, d_h, dtype=torch.float64)
        for _ in range(k_dist):
            dk_vec = torch.randn(d_h, generator=g, dtype=torch.float64) / math.sqrt(d_h)
            dv_vec = F.normalize(torch.randn(d_h, generator=g, dtype=torch.float64), dim=-1)
            z_bg = z_bg + torch.outer(dk_vec, dv_vec)

        s0[b] = torch.outer(addrs[:, 0], v_star) + z_bg
        prev_k0[b] = addrs[:, 0]
        for j in range(1, hops + 1):
            k_cda[b, j - 1] = addrs[:, j]
            k_gdn[b, j - 1] = (addrs[:, j - 1] - addrs[:, j]) / math.sqrt(2.0)
        q_seq[b, hops - 1] = addrs[:, hops]

    o_gla = gla_seq_3d(q_seq, k_cda * 0.0, v_zero, gamma, init_state=s0)[:, -1, :]
    o_gdn, _ = state_fn(q_seq, k_gdn, v_zero, gamma, beta_gdn, mu=torch.zeros_like(beta_gdn), tau=tau, init_state=s0, init_prev_k=prev_k0)
    o_gdn = o_gdn[:, -1, :]
    o_cda, _ = state_fn(q_seq, k_cda, v_zero, gamma, beta_cda, mu=mu_cda, tau=tau, init_state=s0, init_prev_k=prev_k0)
    o_cda = o_cda[:, -1, :]

    res = evaluate_incremental_fit_dict(o_star, o_gla, o_gdn, o_cda)
    res["hops"] = hops
    res["K_dist"] = k_dist
    res["snr_bisector_exact"] = round((3.0 * d_h) / (k_dist * (4.0 ** hops + 2.0)), 6)
    res["snr_cda_exact"] = round(d_h / k_dist, 6)
    return res


def compute_pretrained_8b_32b_nll_differences() -> Dict:
    """Computes adjacent model log-perplexity differences (in nats/token) on archived L4 runs.
    Note: log-PPL differences are empirical NLL differences, NOT Hilbert orthogonal projections.
    """
    hybrid_path = ROOT / "results" / "hybrid_7b_32b_results.json"
    data = json.loads(hybrid_path.read_text())
    out = {}
    mapping = [
        ("exp_7b_8b_foundation_model", "Qwen3-8B-Base (8.2B)"),
        ("exp_30b_32b_foundation_model", "Qwen2.5-32B (32.8B)"),
    ]
    for model_key, label in mapping:
        hyb = data[model_key]["hybrid_linearization"]
        nll_teacher = math.log(hyb["full_attention_0_to_1"]["val_ppl"])
        out[label] = {}
        for ratio_key, ratio_lbl in [("3_to_1", "3:1"), ("15_to_1", "15:1")]:
            ppl_gla = hyb[ratio_key]["gla"]["val_ppl"]
            ppl_gdn = hyb[ratio_key]["gdn"]["val_ppl"]
            ppl_cda = hyb[ratio_key]["fcm"]["val_ppl"]
            nll_gla, nll_gdn, nll_cda = math.log(ppl_gla), math.log(ppl_gdn), math.log(ppl_cda)
            out[label][ratio_lbl] = {
                "ppl_teacher_gla_gdn_cda": [
                    round(hyb["full_attention_0_to_1"]["val_ppl"], 3),
                    round(ppl_gla, 3),
                    round(ppl_gdn, 3),
                    round(ppl_cda, 3),
                ],
                "nll_teacher_nats": round(nll_teacher, 4),
                "excess_nll_gla_vs_teacher_nats": round(nll_gla - nll_teacher, 4),
                "nll_diff_gla_minus_gdn_nats": round(nll_gla - nll_gdn, 4),
                "nll_diff_gdn_minus_cda_nats": round(nll_gdn - nll_cda, 4),
                "nll_diff_cda_minus_teacher_nats": round(nll_cda - nll_teacher, 4),
                "ppl_reduction_cda_vs_gdn_pct": round(100.0 * (ppl_gdn - ppl_cda) / ppl_gdn, 2),
            }
    return out


def main() -> None:
    print("Running Upgraded FP64 SVD Hilbert Incremental Fit Profiler...")

    general_res = {}
    for d_h in [32, 64, 128]:
        r_gen = run_general_stale_overwrite_stream(bsz=64, seq_len=128, d_h=d_h, n_slots=d_h // 2, seed=1200 + d_h)
        general_res[f"dh={d_h}"] = r_gen
        print(
            f"  [1-Hop Stale Overwrite, d_h={d_h}] e(GLA)={r_gen['e_gla']:.4f} = "
            f"G_d|g({r_gen['delta_erasure']:.4f}, {r_gen['share_erasure_of_total_pct']:.1f}% of total) + "
            f"G_c|g,d({r_gen['delta_rotation']:.4f}) + e_res({r_gen['g_pigeonhole']:.4f})"
        )

    pointer_hop_sweep = {}
    for h in [1, 2, 3, 4, 5, 6]:
        r_ptr = run_multihop_pointer_stream(bsz=512, d_h=64, hops=h, k_dist=4, seed=2400 + h)
        pointer_hop_sweep[f"h={h}"] = r_ptr
        print(
            f"  [Pointer h={h}, d_h=64, K=4] raw NMSE (GLA/GDN/CDA)=({r_ptr['raw_uncalibrated_nmse']['gla']:.3f}/"
            f"{r_ptr['raw_uncalibrated_nmse']['gdn']:.3f}/{r_ptr['raw_uncalibrated_nmse']['cda']:.3f}) | "
            f"G_d|g={r_ptr['delta_erasure']:.4f} ({r_ptr['share_erasure_of_total_pct']:.1f}% total), "
            f"G_c|g,d={r_ptr['delta_rotation']:.4f} ({r_ptr['share_rotation_of_total_pct']:.1f}% total, "
            f"{r_ptr['share_rotation_of_recoverable_pct']:.1f}% recov), e_res={r_ptr['g_pigeonhole']:.4f}"
        )

    pointer_scale_sweep = {}
    for d_h, k_dist in [(32, 4), (64, 8), (128, 16)]:
        r_sc = run_multihop_pointer_stream(bsz=512, d_h=d_h, hops=3, k_dist=k_dist, seed=3600 + d_h)
        pointer_scale_sweep[f"dh={d_h}_K={k_dist}"] = r_sc

    summary = {
        "precision": "float64_gelsd_svd",
        "general_1hop_overwrite_sweep": general_res,
        "pointer_hop_sweep_dh64_K4": pointer_hop_sweep,
        "pointer_3hop_scale_sweep": pointer_scale_sweep,
        "pretrained_l4_log_ppl_differences": compute_pretrained_8b_32b_nll_differences(),
    }
    out_path = ROOT / "runs" / "additive_bottleneck_profiler.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved Upgraded FP64 Incremental Fit Profiler -> {out_path}")


if __name__ == "__main__":
    main()
