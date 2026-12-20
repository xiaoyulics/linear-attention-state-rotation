#!/usr/bin/env python3
"""Numerical Falsification & Machine-Precision Verification Suite for Cayley Delta Attention (CDA).

Verifies every mathematical claim numerically in FP64 (strict RFC 8259 JSON, allow_nan=False):
  1. Sharp PSD Rotation-Necessity Bound |M_{21}| <= 1 - (1 - |z|)^2 / 2 (with tight extremizer),
     Multi-Hop Product Bound eta_h <= prod_j [1 - (1 - |z_j|)^2 / 2]^2, and Quantitative Two-Value
     Oriented Swap Decomposition (with M = U^T T U):
         L_swap(T, B) = (1 - z)^2 + 0.5 * ||sym(M)||_F^2 + 0.5 * E||U^T B||_F^2 >= (1 - z)^2
     (== 2.0 on fixed unit Householder reflections in span(a, b), >= 1.0 on all symmetric maps).
  2. Multi-Hop Local Causal Pointer Transport: PSD Symmetric Contraction <= 4^{-h} vs. CDA == 1.0 (h = 1..5),
     plus Unrestricted Non-Local Staircase cos^{2(h+1)}(pi / (2(h+1))).
  3. Dense Full-Jacobian SVD Across [0, pi] and d_k in {2, 3, 8, 64}: Undamped 1/sin(theta) pole
     (undefined at exact 0 and pi) vs. tau-damped single-key <= 1/tau and joint <= sqrt(2)/tau.
  4. CDA 2x2 Closed Form, Exact Rotation-Delta Factorization Q_t = R_t (I - b_t n_{-,t} n_{-,t}^T)
     (plus true right polar decomposition [R_t(I - 2P)][I - (2-b_t)P] when b_t > 1),
     Exact Frobenius State-Energy Identity, and SO(d_k) non-commutativity.
  5. Exact Co-Scaled Degeneration Limits to Normalized Gated DeltaNet (m_t = 0), Exact Longhorn on
     Non-Unit Keys (r_t = a / (2 + a), v'_t = v_t / ||k_t||), Finite-Horizon Scalar-Decay LA (O(lambda^{-1})),
     and Arbitrary Non-Divisible Length / Split Continuation + Full VJP (q, k, v, gamma, beta, mu, S_in, k_in).
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import candidate_op as cda


def test_1_psd_product_and_quantitative_swap() -> Dict[str, Any]:
    torch.manual_seed(2026)
    max_psd_excess = -1e9
    max_extremizer_gap = 0.0
    max_multihop_product_excess = -1e9
    max_swap_identity_err = 0.0
    min_sym_oriented_nmse = 1e9
    max_unit_householder_err_from_2 = 0.0

    j_mat = torch.tensor([[0.0, -1.0], [1.0, 0.0]], dtype=torch.float64)

    # 1(a). Tight extremizer M(z) = [[c, c - z], [c + z, c]], c = (1 - z^2)/2
    for z_val in torch.linspace(0.0, 1.0, 201, dtype=torch.float64):
        z = float(z_val.item())
        c = 0.5 * (1.0 - z * z)
        m_ext = torch.tensor([[c, c - z], [c + z, c]], dtype=torch.float64)
        op_norm = float(torch.linalg.matrix_norm(m_ext, ord=2).item())
        sym_eigs = torch.linalg.eigvalsh(0.5 * (m_ext + m_ext.T))
        assert abs(op_norm - 1.0) < 1e-12 and float(sym_eigs.min().item()) >= -1e-12
        bound = 1.0 - 0.5 * ((1.0 - abs(z)) ** 2)
        max_extremizer_gap = max(max_extremizer_gap, abs(float(m_ext[1, 0].abs().item()) - bound))

    # 1(b). Sweep random contractions + 1,000 explicit PSD contractions
    n_psd_tested = 0
    psd_pool: List[torch.Tensor] = []
    for idx in range(4000):
        if idx < 3000:
            raw = torch.randn(2, 2, dtype=torch.float64)
        else:
            bh = torch.randn(2, 2, dtype=torch.float64)
            raw = bh.T @ bh + float(torch.randn(1, dtype=torch.float64).item()) * j_mat
        smax = float(torch.linalg.matrix_norm(raw, ord=2).item())
        m = raw * (float(torch.rand(1, dtype=torch.float64).item()) / max(smax, 1e-12))
        z = 0.5 * float((m[1, 0] - m[0, 1]).item())
        sym_m = 0.5 * (m + m.T)

        # Exact quantitative swap decomposition on d_k = 6 with M = U^T T U (NOT T^T!)
        q_orth, _ = torch.linalg.qr(torch.randn(6, 2, dtype=torch.float64))
        t_full = q_orth @ m @ q_orth.T
        b_write = torch.randn(6, 4, dtype=torch.float64) * 0.2
        m_comp = q_orth.T @ t_full @ q_orth
        lhs_swap = 0.5 * float(((m_comp - j_mat).pow(2).sum() + (q_orth.T @ b_write).pow(2).sum()).item())
        rhs_swap = ((1.0 - z) ** 2) + 0.5 * float(sym_m.pow(2).sum().item()) + 0.5 * float((q_orth.T @ b_write).pow(2).sum().item())
        max_swap_identity_err = max(max_swap_identity_err, abs(lhs_swap - rhs_swap))

        eigs_sym = torch.linalg.eigvalsh(sym_m)
        if float(eigs_sym.min().item()) >= -1e-12:
            n_psd_tested += 1
            psd_pool.append(m)
            bound = 1.0 - 0.5 * ((1.0 - abs(z)) ** 2)
            max_psd_excess = max(max_psd_excess, float(m[1, 0].abs().item()) - bound)

        nmse_sym = 0.5 * float(((sym_m - j_mat).pow(2).sum()).item())
        min_sym_oriented_nmse = min(min_sym_oriented_nmse, nmse_sym)

    # Verify T = a_1 a_0^T - a_0 a_1^T gives M = U^T T U = J and L_swap = 0!
    u_can = torch.eye(4, 2, dtype=torch.float64)
    t_quarter = torch.outer(u_can[:, 1], u_can[:, 0]) - torch.outer(u_can[:, 0], u_can[:, 1])
    m_quarter = u_can.T @ t_quarter @ u_can
    assert float((m_quarter - j_mat).abs().max().item()) < 1e-15

    # 1(c). Multi-hop local product bound eta_h <= prod_j [1 - 0.5*(1 - |z_j|)^2]^2 for h = 2, 3, 4
    #       under the full d_k-dimensional invariant-past-subspace condition:
    #         (i) T_j decouples active plane P_j = span(e_{j-1}, e_j) from P_j^\perp, AND
    #         (ii) T_j(span(e_0, ..., e_{j-2})) subseteq span(e_0, ..., e_{j-2}) (no past-to-future bypass in P_j^\perp).
    for h in (2, 3, 4):
        dim_full = h + 2
        eye_h = torch.eye(dim_full, dtype=torch.float64)
        for tr in range(200):
            vec = eye_h[0].clone()
            prod_bound = 1.0
            for j in range(1, h + 1):
                mj = psd_pool[(tr * 7 + j * 13) % len(psd_pool)]
                zj = 0.5 * float((mj[1, 0] - mj[0, 1]).item())
                prod_bound *= (1.0 - 0.5 * ((1.0 - abs(zj)) ** 2)) ** 2
                # Build full d_k x d_k transition T_j with nontrivial PSD contractions on BOTH
                # past subspace span(e_0..e_{j-2}) and future subspace span(e_{j+1}..), preserving span(e_0..e_{j-2})!
                t_j = torch.eye(dim_full, dtype=torch.float64)
                t_j[j - 1 : j + 1, j - 1 : j + 1] = mj
                if j >= 2:
                    p_dim = j - 1
                    bp = torch.randn(p_dim, p_dim, dtype=torch.float64)
                    mp_past = bp.T @ bp
                    mp_past = mp_past / max(float(torch.linalg.matrix_norm(mp_past, ord=2).item()), 1.0)
                    t_j[:p_dim, :p_dim] = mp_past
                if j + 1 < dim_full:
                    f_dim = dim_full - (j + 1)
                    bf = torch.randn(f_dim, f_dim, dtype=torch.float64)
                    mp_fut = bf.T @ bf
                    mp_fut = mp_fut / max(float(torch.linalg.matrix_norm(mp_fut, ord=2).item()), 1.0)
                    t_j[j + 1 :, j + 1 :] = mp_fut
                vec = t_j @ vec
            eta_emp = float((vec[h] ** 2).item())
            max_multihop_product_excess = max(max_multihop_product_excess, eta_emp - prod_bound)

    # 1(c-bis). Sharpness witness (4D counterexample): dropping T_j(span(e_0..e_{j-2})) subseteq span(e_0..e_{j-2})
    #           allows T_1 = T_3 = I_4 and T_2 = I_4 - 0.5*(e_0 - e_3)(e_0 - e_3)^T (which acts as I_2 on P_2 = span(e_1,e_2)
    #           with z_j = 0) to achieve eta_3 = 1/4 > 4^{-3} = 1/64 by coupling e_0 -> e_3 inside P_2^\perp!
    e4 = torch.eye(4, dtype=torch.float64)
    d03 = e4[0] - e4[3]
    t2_bypass = e4 - 0.5 * torch.outer(d03, d03)
    eta3_bypass = float(((e4[3] @ (e4 @ t2_bypass @ e4 @ e4[0])) ** 2).item())
    assert abs(eta3_bypass - 0.25) < 1e-15 and eta3_bypass > (4.0 ** (-3))

    # 1(d). Exact unit Householder reflection I_2 - 2 n n^T in span(a, b) has L_swap == 2.0 identically
    for phi in torch.linspace(0.0, math.pi, 181, dtype=torch.float64):
        n_vec = torch.stack([torch.cos(phi), torch.sin(phi)])
        refl = torch.eye(2, dtype=torch.float64) - 2.0 * torch.outer(n_vec, n_vec)
        nmse_refl = 0.5 * float(((refl - j_mat).pow(2).sum()).item())
        max_unit_householder_err_from_2 = max(max_unit_householder_err_from_2, abs(nmse_refl - 2.0))
        min_sym_oriented_nmse = min(min_sym_oriented_nmse, nmse_refl)

    passed = (
        n_psd_tested >= 1000
        and max_psd_excess <= 1e-12
        and max_extremizer_gap <= 1e-12
        and max_multihop_product_excess <= 1e-12
        and max_swap_identity_err <= 1e-13
        and min_sym_oriented_nmse >= 1.0 - 1e-12
        and max_unit_householder_err_from_2 <= 1e-14
    )
    return {
        "passed": passed,
        "psd_contractions_tested": n_psd_tested,
        "max_psd_bound_excess": max_psd_excess,
        "max_tight_extremizer_gap": max_extremizer_gap,
        "max_multihop_product_bound_excess": max_multihop_product_excess,
        "max_quantitative_swap_identity_err": max_swap_identity_err,
        "min_symmetric_oriented_nmse": round(min_sym_oriented_nmse, 12),
        "max_unit_householder_deviation_from_2": max_unit_householder_err_from_2,
    }


def test_2_multihop_pointer_chaining() -> Dict[str, Any]:
    torch.manual_seed(1234)
    dk = 16
    q_orth, _ = torch.linalg.qr(torch.randn(dk, dk, dtype=torch.float64))
    keys = [q_orth[:, j] for j in range(8)]

    local_rank1_sup_sq = {}
    oracle_staircase_theory_sq = {}
    cda_signed_readout = {}
    tau = cda.DEFAULT_TAU

    for h in (1, 2, 3, 4, 5):
        thetas = torch.full((h,), -math.pi / 4.0, dtype=torch.float64, requires_grad=True)
        raw_betas = torch.full((h,), 6.0, dtype=torch.float64, requires_grad=True)
        opt = torch.optim.Adam([thetas, raw_betas], lr=0.05)
        for _ in range(700):
            opt.zero_grad()
            vec = keys[0]
            for j in range(1, h + 1):
                uj = torch.cos(thetas[j - 1]) * keys[j - 1] + torch.sin(thetas[j - 1]) * keys[j]
                bj = torch.sigmoid(raw_betas[j - 1])
                vec = vec - bj * (uj @ vec) * uj
            amp_sq = (keys[h] @ vec) ** 2
            (-amp_sq).backward()
            opt.step()
        local_val = float(amp_sq.detach().item())
        local_rank1_sup_sq[f"h={h}"] = {
            "empirical_sup_energy": round(local_val, 10),
            "theoretical_bound_4_minus_h": round(4.0 ** (-h), 10),
            "violates_bound": local_val > 4.0 ** (-h) + 1e-8,
        }
        oracle_staircase_theory_sq[f"h={h}"] = round(math.cos(math.pi / (2.0 * (h + 1))) ** (2 * (h + 1)), 6)

        seq_len = h + 1
        k_seq = torch.stack([keys[j] for j in range(seq_len)], dim=0).unsqueeze(0)
        q_seq = k_seq.clone()
        v_seq = torch.zeros(1, seq_len, 1, dtype=torch.float64); v_seq[0, 0, 0] = 1.0
        g_seq = torch.ones(1, seq_len, dtype=torch.float64)
        b_seq = torch.zeros(1, seq_len, dtype=torch.float64); b_seq[0, 0] = 1.0
        m_seq = torch.zeros(1, seq_len, dtype=torch.float64); m_seq[0, 1:] = -math.sqrt(1.0 + tau * tau)

        out_cda, _ = cda.state_fn(q_seq, k_seq, v_seq, g_seq, b_seq, mu=m_seq, tau=tau)
        signed_readout = float(out_cda[0, -1, 0].item())
        cda_signed_readout[f"h={h}"] = {
            "signed_amplitude": round(signed_readout, 12),
            "energy": round(signed_readout ** 2, 12),
        }

    passed = (
        all(not v["violates_bound"] for v in local_rank1_sup_sq.values())
        and all(abs(v["signed_amplitude"] - 1.0) < 1e-11 for v in cda_signed_readout.values())
    )
    return {
        "passed": passed,
        "causal_local_psd_rank1_sup": local_rank1_sup_sq,
        "nonlocal_psd_staircase_ceiling": oracle_staircase_theory_sq,
        "cda_single_token_per_hop": cda_signed_readout,
    }


def test_3_dense_full_jacobian_svd() -> Dict[str, Any]:
    """Full-Jacobian SVD across uniform & log-dense angles in [0, pi] and d_k in {2, 3, 8, 64}."""
    tau = cda.DEFAULT_TAU
    cap_single = 1.0 / tau
    cap_joint = math.sqrt(2.0) / tau

    def damped_u(k_prev: torch.Tensor, k_curr: torch.Tensor) -> torch.Tensor:
        p = k_prev - (k_curr @ k_prev) * k_curr
        return p * torch.rsqrt(torch.tensor(tau * tau, dtype=torch.float64) + (p * p).sum())

    max_single_prev_svd = 0.0
    max_single_curr_tan_svd = 0.0
    max_joint_tan_svd = 0.0

    log_eps = [10.0 ** (-e) for e in range(1, 10)]
    thetas = sorted(
        set([0.0, math.pi] + log_eps + [math.pi - x for x in log_eps] + [float(x) for x in torch.linspace(0.02, math.pi - 0.02, 45)])
    )

    for dk in (2, 3, 8, 64):
        k_curr = torch.zeros(dk, dtype=torch.float64); k_curr[0] = 1.0
        e2 = torch.zeros(dk, dtype=torch.float64); e2[1] = 1.0
        # Orthonormal basis of tangent space T_{k_curr} S^{d_k-1} = span(e_2, ..., e_{d_k})
        tan_curr = torch.eye(dk, dtype=torch.float64)[:, 1:]  # [dk, dk-1]

        for th in thetas:
            k_prev = (-k_curr.clone()) if th == math.pi else (math.cos(th) * k_curr + math.sin(th) * e2)
            j_prev = torch.autograd.functional.jacobian(lambda kp: damped_u(kp, k_curr), k_prev)
            j_curr = torch.autograd.functional.jacobian(lambda kc: damped_u(k_prev, kc), k_curr) @ tan_curr
            j_joint = torch.cat([j_prev, j_curr], dim=1)

            max_single_prev_svd = max(max_single_prev_svd, float(torch.linalg.matrix_norm(j_prev, ord=2).item()))
            max_single_curr_tan_svd = max(max_single_curr_tan_svd, float(torch.linalg.matrix_norm(j_curr, ord=2).item()))
            max_joint_tan_svd = max(max_joint_tan_svd, float(torch.linalg.matrix_norm(j_joint, ord=2).item()))

    # Representative table values (strict JSON: null + status string instead of bare Infinity!)
    dk_tab = 16
    k1 = torch.zeros(dk_tab, dtype=torch.float64); k1[0] = 1.0
    e2_t = torch.zeros(dk_tab, dtype=torch.float64); e2_t[1] = 1.0
    tan_t = torch.eye(dk_tab, dtype=torch.float64)[:, 1:]
    pole_table = {}
    for label, th in [
        ("theta=1e-01", 1e-1),
        ("theta=1e-03", 1e-3),
        ("theta=1e-05", 1e-5),
        ("theta=1e-07", 1e-7),
        ("theta=0_exact", 0.0),
        ("theta=pi_opposite", math.pi),
    ]:
        kp = (-k1.clone()) if th == math.pi else (math.cos(th) * k1 + math.sin(th) * e2_t)
        if th in (0.0, math.pi):
            undamped_val = None
            undamped_status = "undefined_0_over_0_pole"
        else:
            j_und = torch.autograd.functional.jacobian(
                lambda x: (x - (k1 @ x) * k1) / torch.linalg.vector_norm(x - (k1 @ x) * k1), kp
            )
            val_u = float(torch.linalg.matrix_norm(j_und, ord=2).item())
            undamped_val = round(val_u, 6) if math.isfinite(val_u) else None
            undamped_status = "finite" if math.isfinite(val_u) else "nonfinite"

        jp = torch.autograd.functional.jacobian(lambda x: damped_u(x, k1), kp)
        jc = torch.autograd.functional.jacobian(lambda x: damped_u(kp, x), k1) @ tan_t
        sp = float(torch.linalg.matrix_norm(jp, ord=2).item())
        sj = float(torch.linalg.matrix_norm(torch.cat([jp, jc], dim=1), ord=2).item())
        pole_table[label] = {
            "undamped_op_norm": undamped_val,
            "undamped_status": undamped_status,
            "damped_prev_op_norm": round(sp, 6),
            "damped_joint_op_norm": round(sj, 6),
        }

    passed = (
        max_single_prev_svd <= cap_single + 1e-11
        and max_single_curr_tan_svd <= cap_single + 1e-11
        and max_joint_tan_svd <= cap_joint + 1e-11
        and pole_table["theta=0_exact"]["undamped_op_norm"] is None
        and pole_table["theta=pi_opposite"]["undamped_op_norm"] is None
    )
    return {
        "passed": passed,
        "num_angles_per_dim": len(thetas),
        "dims_tested": [2, 3, 8, 64],
        "one_over_tau_cap": round(cap_single, 8),
        "sqrt2_over_tau_joint_cap": round(cap_joint, 8),
        "max_single_prev_svd": round(max_single_prev_svd, 8),
        "max_single_curr_tangent_svd": round(max_single_curr_tan_svd, 8),
        "max_joint_svd": round(max_joint_tan_svd, 8),
        "collinear_jacobian_sweep": pole_table,
    }


def test_4_rotation_delta_factorization_and_energy() -> Dict[str, Any]:
    torch.manual_seed(2027)
    dk, dv = 8, 5
    tau = cda.DEFAULT_TAU
    max_closed_err = 0.0
    max_rot_delta_err = 0.0
    max_true_polar_b_gt_1_err = 0.0
    max_energy_id_err = 0.0
    max_op_norm = 0.0
    max_so_dev = 0.0
    max_det_err = 0.0

    eye = torch.eye(dk, dtype=torch.float64)
    s_prev = torch.randn(dk, dv, dtype=torch.float64)

    for idx in range(300):
        k_curr = torch.nn.functional.normalize(torch.randn(dk, dtype=torch.float64), dim=0)
        k_prev = torch.nn.functional.normalize(torch.randn(dk, dtype=torch.float64), dim=0)
        v_t = torch.randn(dv, dtype=torch.float64)
        gamma_t = float(torch.sigmoid(torch.randn(1, dtype=torch.float64)).item())

        rho = float((k_curr @ k_prev).item())
        p_perp = k_prev - rho * k_curr
        u = p_perp / math.sqrt(tau * tau + float((p_perp @ p_perp).item()))
        s_sq = float((u @ u).item())

        # Include explicit b_t > 1 cases (r_t > 1 + x_t^2) to test true polar decomposition when 1 < b_t < 2!
        r_val = 3.5 if (idx % 5 == 0) else float(torch.empty(1, dtype=torch.float64).exponential_().item())
        m_val = 0.25 if (idx % 5 == 0) else float(torch.randn(1, dtype=torch.float64).item() * 2.0)

        omega = torch.outer(k_curr, u) - torch.outer(u, k_curr)
        g_mat = r_val * torch.outer(k_curr, k_curr) + m_val * omega
        q_exact = torch.linalg.solve(eye + g_mat, eye - g_mat)

        delta = 1.0 + r_val + (m_val ** 2) * s_sq
        w1 = (2.0 / delta) * ((r_val + (m_val ** 2) * s_sq) * k_curr + m_val * u)
        w2 = (2.0 / delta) * (-m_val * k_curr + (m_val ** 2) * u)
        q_closed = eye - torch.outer(k_curr, w1) - torch.outer(u, w2)
        max_closed_err = max(max_closed_err, float((q_exact - q_closed).abs().max().item()))

        r_rot = torch.linalg.solve(eye + m_val * omega, eye - m_val * omega)
        ell = math.sqrt(1.0 + (m_val ** 2) * s_sq)
        n_minus = (k_curr - m_val * u) / ell
        n_plus = (k_curr + m_val * u) / ell
        b_eff = (2.0 * r_val) / delta
        p_proj = torch.outer(n_minus, n_minus)
        q_rot_delta = r_rot @ (eye - b_eff * p_proj)
        max_rot_delta_err = max(max_rot_delta_err, float((q_exact - q_rot_delta).abs().max().item()))
        w_vec_exact = torch.linalg.solve(eye + g_mat, 2.0 * r_val * k_curr)
        max_rot_delta_err = max(max_rot_delta_err, float((r_rot @ n_minus - n_plus).abs().max().item()))
        max_rot_delta_err = max(max_rot_delta_err, float((w_vec_exact - b_eff * ell * n_plus).abs().max().item()))

        if b_eff > 1.0:
            # True right polar decomposition when b_t in (1, 2): U_orth = R_t(I - 2P) (det = -1), H_psd = I - (2 - b_t)P >= 0
            u_orth = r_rot @ (eye - 2.0 * p_proj)
            h_psd = eye - (2.0 - b_eff) * p_proj
            assert abs(float(torch.linalg.det(u_orth).item()) + 1.0) < 1e-12
            assert float(torch.linalg.eigvalsh(h_psd).min().item()) >= -1e-12
            max_true_polar_b_gt_1_err = max(max_true_polar_b_gt_1_err, float((q_exact - u_orth @ h_psd).abs().max().item()))

        s_next = torch.linalg.solve(eye + g_mat, (eye - g_mat) @ (gamma_t * s_prev) + 2.0 * r_val * torch.outer(k_curr, v_t))
        s_bar = 0.5 * (s_next + gamma_t * s_prev)
        lhs_e = float((s_next.pow(2).sum() - (gamma_t ** 2) * s_prev.pow(2).sum()).item())
        rhs_e = float((r_val * v_t.pow(2).sum() - 4.0 * r_val * (s_bar.T @ k_curr - 0.5 * v_t).pow(2).sum()).item())
        max_energy_id_err = max(max_energy_id_err, abs(lhs_e - rhs_e))
        s_prev = s_next / max(1.0, float(s_next.norm().item()))

        max_op_norm = max(max_op_norm, float(torch.linalg.matrix_norm(q_closed, ord=2).item()))
        det_emp = float(torch.linalg.det(q_closed).item())
        det_formula = (1.0 + (m_val ** 2) * s_sq - r_val) / delta
        max_det_err = max(max_det_err, abs(det_emp - det_formula))
        svals_so = torch.linalg.svdvals(r_rot)
        max_so_dev = max(max_so_dev, float((svals_so - 1.0).abs().max().item()), abs(float(torch.linalg.det(r_rot).item()) - 1.0))

    passed = (
        max_closed_err < 1e-13
        and max_rot_delta_err < 1e-13
        and max_true_polar_b_gt_1_err < 1e-13
        and max_energy_id_err < 1e-12
        and max_op_norm <= 1.0 + 1e-12
        and max_so_dev < 1e-13
        and max_det_err < 1e-13
    )
    return {
        "passed": passed,
        "max_closed_form_err": max_closed_err,
        "max_rotation_delta_factorization_err": max_rot_delta_err,
        "max_true_polar_b_gt_1_err": max_true_polar_b_gt_1_err,
        "max_frobenius_energy_identity_err": max_energy_id_err,
        "max_op_norm": round(max_op_norm, 14),
        "max_so_d_isometry_dev": max_so_dev,
        "max_det_formula_err": max_det_err,
    }


def test_5_degenerations_longhorn_and_continuation() -> Dict[str, Any]:
    """Verify exact GDN (m=0), exact Longhorn on non-unit keys, finite-N additive limit,
    and arbitrary-length / split continuation + full VJP (including init_state & init_prev_k)."""
    torch.manual_seed(314)
    bsz, seq_len, dk, dv = 2, 64, 16, 12
    q = torch.randn(bsz, seq_len, dk, dtype=torch.float64)
    k_raw = torch.randn(bsz, seq_len, dk, dtype=torch.float64) * 1.35
    k_unit = torch.nn.functional.normalize(k_raw, dim=-1)
    v = torch.randn(bsz, seq_len, dv, dtype=torch.float64)
    gamma = torch.sigmoid(torch.randn(bsz, seq_len, dtype=torch.float64) + 2.0)
    beta = torch.sigmoid(torch.randn(bsz, seq_len, dtype=torch.float64))

    # 5(a). Exact GDN at m_t = 0
    zeros = torch.zeros_like(beta)
    out_cda_m0 = cda.chunk_fn(q, k_unit, v, gamma, beta, chunk_size=16, mu=zeros)
    st_g = torch.zeros(bsz, dk, dv, dtype=torch.float64)
    outs_gdn = []
    for t in range(seq_len):
        st_g = gamma[:, t].view(bsz, 1, 1) * st_g
        err = v[:, t] - torch.einsum("bd,bdv->bv", k_unit[:, t], st_g)
        st_g = st_g + torch.einsum("bd,bv->bdv", k_unit[:, t], beta[:, t].view(bsz, 1) * err)
        outs_gdn.append(torch.einsum("bd,bdv->bv", q[:, t], st_g))
    gdn_err = float((out_cda_m0 - torch.stack(outs_gdn, dim=1)).abs().max().item())

    # 5(b). Exact Longhorn on NON-UNIT keys:
    #       S_t = (I - (eta_t / (1 + eta_t ||k_t||^2)) k_t k_t^T) S_{t-1} + (eta_t / (1 + eta_t ||k_t||^2)) k_t v_t^T
    #       CDA parameters: gamma_t = 1, m_t = 0, a_t = eta_t ||k_t||^2, r_t = a_t / (2 + a_t) => beta_t = a_t / (1 + a_t), v'_t = v_t / ||k_t||
    eta = torch.sigmoid(torch.randn(bsz, seq_len, dtype=torch.float64)) * 2.5
    kn = torch.linalg.vector_norm(k_raw, ord=2, dim=-1)
    a_lh = eta * (kn * kn)
    r_lh = a_lh / (2.0 + a_lh)
    beta_lh = (2.0 * r_lh) / (1.0 + r_lh)
    v_lh = v / kn.unsqueeze(-1)
    ones_g = torch.ones_like(beta_lh)
    out_cda_lh = cda.chunk_fn(q, k_raw, v_lh, ones_g, beta_lh, chunk_size=16, mu=zeros)
    st_lh = torch.zeros(bsz, dk, dv, dtype=torch.float64)
    outs_lh = []
    for t in range(seq_len):
        kt_r = k_raw[:, t]
        step_lh = (eta[:, t] / (1.0 + a_lh[:, t])).view(bsz, 1)
        proj = torch.einsum("bd,bdv->bv", kt_r, st_lh)
        st_lh = st_lh + torch.einsum("bd,bv->bdv", kt_r, step_lh * (v[:, t] - proj))
        outs_lh.append(torch.einsum("bd,bdv->bv", q[:, t], st_lh))
    longhorn_err = float((out_cda_lh - torch.stack(outs_lh, dim=1)).abs().max().item())

    # 5(c). Finite-horizon O(lambda^{-1}) additive limit
    st_la = torch.zeros(bsz, dk, dv, dtype=torch.float64)
    outs_la = []
    for t in range(seq_len):
        st_la = gamma[:, t].view(bsz, 1, 1) * st_la + torch.einsum("bd,bv->bdv", k_raw[:, t], v[:, t])
        outs_la.append(torch.einsum("bd,bdv->bv", q[:, t], st_la))
    out_la = torch.stack(outs_la, dim=1)
    m0 = torch.randn(bsz, seq_len, dtype=torch.float64)
    gla_errs = {}
    for lam in (1e1, 1e3, 1e5, 1e7):
        beta_lam = (2.0 * kn) / (2.0 * lam + kn)
        m_lam = m0 / (2.0 * lam)
        out_lam = cda.chunk_fn(q, k_raw, v, gamma, beta_lam, chunk_size=16, mu=m_lam)
        gla_errs[f"lambda={lam:.0e}"] = float((lam * out_lam - out_la).abs().max().item())

    # 5(d). Arbitrary non-divisible lengths N in {1, 7, 8, 9, 19}, split continuation, zero-key, and full VJP!
    max_nondiv_fwd_err = 0.0
    max_nondiv_vjp_err = 0.0
    max_split_cont_err = 0.0
    c_test = 8
    for n_len in (1, c_test - 1, c_test, c_test + 1, 2 * c_test + 3):
        qn = torch.randn(2, n_len, 10, dtype=torch.float64)
        kn_t = torch.randn(2, n_len, 10, dtype=torch.float64)
        if n_len >= 5:
            kn_t[:, 3, :] = 0.0  # include zero key inside non-divisible run!
        vn = torch.randn(2, n_len, 7, dtype=torch.float64)
        gn = torch.sigmoid(torch.randn(2, n_len, dtype=torch.float64) + 1.0)
        bn = 1.5 * torch.sigmoid(torch.randn(2, n_len, dtype=torch.float64))
        mn = 1.4 * torch.tanh(torch.randn(2, n_len, dtype=torch.float64))
        s0_in = torch.randn(2, 10, 7, dtype=torch.float64)
        kp0_in = torch.nn.functional.normalize(torch.randn(2, 10, dtype=torch.float64), dim=-1)
        kp0_in[1, :] = 0.0  # test zero initial prev_k mask VJP too!

        w_o = torch.randn(2, n_len, 7, dtype=torch.float64)
        w_s = torch.randn(2, 10, 7, dtype=torch.float64)
        w_k = torch.randn(2, 10, dtype=torch.float64)

        a_seq = [t.clone().detach().requires_grad_(True) for t in (qn, kn_t, vn, gn, bn, mn, s0_in, kp0_in)]
        a_chk = [t.clone().detach().requires_grad_(True) for t in (qn, kn_t, vn, gn, bn, mn, s0_in, kp0_in)]

        o_s, st_s, pk_s = cda.state_fn(
            a_seq[0], a_seq[1], a_seq[2], a_seq[3], a_seq[4], mu=a_seq[5], init_state=a_seq[6], init_prev_k=a_seq[7], return_prev_k=True
        )
        o_c, st_c, pk_c = cda.chunk_state_fn(
            a_chk[0], a_chk[1], a_chk[2], a_chk[3], a_chk[4], chunk_size=c_test, mu=a_chk[5], init_state=a_chk[6], init_prev_k=a_chk[7], return_prev_k=True
        )
        max_nondiv_fwd_err = max(
            max_nondiv_fwd_err,
            float((o_s - o_c).abs().max().item()),
            float((st_s - st_c).abs().max().item()),
            float((pk_s - pk_c).abs().max().item()),
        )
        ((o_s * w_o).sum() + (st_s * w_s).sum() + (pk_s * w_k).sum()).backward()
        ((o_c * w_o).sum() + (st_c * w_s).sum() + (pk_c * w_k).sum()).backward()
        for gs, gc in zip(a_seq, a_chk):
            max_nondiv_vjp_err = max(max_nondiv_vjp_err, float((gs.grad - gc.grad).abs().max().item()))

        if n_len >= 5:
            cut = n_len // 2
            o1, s1, pk1 = cda.chunk_state_fn(
                qn[:, :cut], kn_t[:, :cut], vn[:, :cut], gn[:, :cut], bn[:, :cut],
                chunk_size=c_test, mu=mn[:, :cut], init_state=s0_in, init_prev_k=kp0_in, return_prev_k=True
            )
            o2, s2, pk2 = cda.chunk_state_fn(
                qn[:, cut:], kn_t[:, cut:], vn[:, cut:], gn[:, cut:], bn[:, cut:],
                chunk_size=c_test, mu=mn[:, cut:], init_state=s1, init_prev_k=pk1, return_prev_k=True
            )
            max_split_cont_err = max(
                max_split_cont_err,
                float((torch.cat([o1, o2], dim=1) - o_s.detach()).abs().max().item()),
                float((s2 - st_s.detach()).abs().max().item()),
                float((pk2 - pk_s.detach()).abs().max().item()),
            )

        # Regression test for omitted default `mu=None` equivalence between sequential and chunkwise paths!
        o_s_def, st_s_def = cda.state_fn(qn, kn_t, vn, gn, bn, mu=None, init_state=s0_in, init_prev_k=kp0_in)
        o_c_def, st_c_def = cda.chunk_state_fn(
            qn, kn_t, vn, gn, bn, chunk_size=c_test, mu=None, init_state=s0_in, init_prev_k=kp0_in
        )
        max_nondiv_fwd_err = max(
            max_nondiv_fwd_err,
            float((o_s_def - o_c_def).abs().max().item()),
            float((st_s_def - st_c_def).abs().max().item()),
        )

    ratio_100x = gla_errs["lambda=1e+05"] / max(gla_errs["lambda=1e+07"], 1e-16)
    passed = (
        gdn_err < 1e-14
        and longhorn_err < 1e-14
        and max_nondiv_fwd_err < 1e-13
        and max_nondiv_vjp_err < 1e-11
        and max_split_cont_err < 1e-13
        and gla_errs["lambda=1e+07"] < 5e-4
        and 95.0 <= ratio_100x <= 105.0
    )
    return {
        "passed": passed,
        "exact_gdn_m0_max_err": gdn_err,
        "exact_longhorn_nonunit_key_max_err": longhorn_err,
        "max_nondivisible_seq_vs_chunk_fwd_err": max_nondiv_fwd_err,
        "max_nondivisible_seq_vs_chunk_vjp_err": max_nondiv_vjp_err,
        "max_arbitrary_split_continuation_err": max_split_cont_err,
        "coscaled_unnormalized_la_errors": gla_errs,
        "asymptotic_100x_scaling_ratio": round(ratio_100x, 4),
    }


def main() -> int:
    report = {
        "test_1_psd_product_and_quantitative_swap": test_1_psd_product_and_quantitative_swap(),
        "test_2_multihop_pointer_chaining": test_2_multihop_pointer_chaining(),
        "test_3_dense_full_jacobian_svd": test_3_dense_full_jacobian_svd(),
        "test_4_rotation_delta_factorization_and_energy": test_4_rotation_delta_factorization_and_energy(),
        "test_5_degenerations_longhorn_and_continuation": test_5_degenerations_longhorn_and_continuation(),
    }
    overall = all(v["passed"] for v in report.values())
    report["overall_passed"] = overall
    out_path = Path(__file__).resolve().parent.parent / "runs" / "theorem_falsification.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print("THEOREM FALSIFICATION PASSED:", overall, "->", out_path)
    return 0 if overall else 1


if __name__ == "__main__":
    raise SystemExit(main())
