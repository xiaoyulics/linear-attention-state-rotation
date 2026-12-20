#!/usr/bin/env python3
"""Generate all 5 publication-quality vector PDF figures for the FCM manuscript from JSON artifacts."""
from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


PROJ_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJ_ROOT / "results"
FIG_DIR = PROJ_ROOT / "paper" / "figures"

# Harmonized Flagship Editorial Typography & Palette (matched to `impeccable_arxiv.sty` & Figure 2)
plt.rcParams.update({
    "font.family": "serif",
    "font.size": 9.0,
    "axes.titlesize": 9.6,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.9,
    "xtick.labelsize": 8.2,
    "ytick.labelsize": 8.2,
    "legend.fontsize": 7.7,
    "lines.linewidth": 2.4,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#465160",
    "axes.grid": True,
    "grid.alpha": 0.24,
    "grid.linestyle": "--",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

COLORS = {
    "fcm": "#184E87",           # Flagship Cobalt Slate
    "gdn": "#C45716",           # Warm Burnt Ochre
    "kda": "#8B2E42",           # Mulberry Rose
    "dp2": "#15685A",           # Jade Teal
    "gla": "#C28B1E",           # Warm Amber
    "gla2x": "#6F4E37",         # Espresso Umber
    "attn": "#181E25",          # Deep Charcoal
    "unsplit": "#B03A2E",       # Venetian Crimson
}


def load_json(name: str) -> dict:
    return json.loads((RESULTS_DIR / name).read_text(encoding="utf-8"))


def make_fig1_overview(hw: dict, t3: dict) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(11.2, 2.95))

    # Panel (a): Theoretical Multi-Hop Decay (4^{-h}) vs FCM Lossless Monodromy (1.0^h)
    ax = axes[0]
    hops = np.arange(1, 7)
    ax.plot(hops, np.ones_like(hops, dtype=float), "-o", color=COLORS["fcm"], lw=2.7, ms=4.5, label="CDA ($SO(d_k)$ State Rotation: $1.0^h$)")
    ax.plot(hops, (27.0 / 64.0) ** hops, "--s", color=COLORS["kda"], lw=2.25, ms=4.0, label="KDA Rotated Ceiling ($(27/64)^h$)")
    ax.plot(hops, 4.0 ** (-hops), "-.^", color=COLORS["gdn"], lw=2.3, ms=4.2, label="Contractive Rank-1 Ceiling ($4^{-h}$)")
    ax.plot(hops, np.zeros_like(hops, dtype=float) + 1e-4, ":v", color=COLORS["gla"], lw=2.2, ms=4.0, label="Abelian GLA / Mamba-2 ($0$)")
    ax.set_yscale("log")
    ax.set_ylim(8e-5, 2.0)
    ax.set_xticks(hops)
    ax.set_xlabel("Causal Pointer Chain Hops $h$")
    ax.set_ylabel("Transmitted Signal Energy $\\eta_h$")
    ax.set_title("(a) Multi-Hop Transitive Binding Wall")
    ax.legend(loc="lower left", frameon=True, framealpha=0.9)

    # Panel (b): Collinear Key Pole Elimination via Fitting Scale Split (tau = 2^{-3.5})
    ax = axes[1]
    thetas = np.logspace(-6, 0, 200)
    tau = 2.0 ** (-3.5)
    jac_unsplit = 1.0 / np.sin(thetas)
    jac_fcm = 1.0 / np.sqrt(tau ** 2 + np.sin(thetas) ** 2)
    ax.loglog(thetas, jac_unsplit, "--", color=COLORS["unsplit"], lw=2.45, label="Unsplit 2-Plane ($1/\\sin\\theta_t \\to \\infty$)")
    ax.loglog(thetas, jac_fcm, "-", color=COLORS["fcm"], lw=2.75, label="CDA Damped Plane ($\\leq \\tau^{-1} \\approx 11.3$)")
    ax.axvline(2.0 ** (-7), color="#666666", ls=":", lw=1.2, label="BF16 Mantissa Floor ($2^{-7}$)")
    ax.set_xlabel("Consecutive Key Angle $\\theta_t = \\angle(\\hat{k}_t, \\hat{k}_{t-1})$ (rad)")
    ax.set_ylabel("Transverse Adjoint Norm $\\|\\partial u_t / \\partial \\hat{k}_{t-1}\\|_{\\mathrm{op}}$")
    ax.set_title("(b) Damped Two-Key Plane ($\\tau^\\star = 2^{-3.5}$)")
    ax.legend(loc="upper right", frameon=True, framealpha=0.9)

    # Panel (c): Hardware Prefill Scaling Crossover (2K -> 32K)
    ax = axes[2]
    pf = hw["prefill_fwd_bwd_tok_s"]
    keys = ["N=2048_B8", "N=4096_B4", "N=8192_B2", "N=32768_B1"]
    xlabs = ["2K", "4K", "8K", "32K"]
    x_pos = np.arange(len(keys))
    fcm_vals = [pf[k]["fcm_c32"] / 1000.0 for k in keys]
    gdn_vals = [pf[k]["gdn_c64"] / 1000.0 for k in keys]
    sdpa_vals = [pf[k]["sdpa_full"] / 1000.0 if pf[k]["sdpa_full"] > 0 else np.nan for k in keys]

    ax.plot(x_pos, fcm_vals, "-o", color=COLORS["fcm"], lw=2.7, ms=5, label="CDA ($C=32$, $64{\\times}64$ Tile)")
    ax.plot(x_pos, gdn_vals, "--s", color=COLORS["gdn"], lw=2.35, ms=4.5, label="Gated DeltaNet ($C=64$)")
    ax.plot(x_pos, sdpa_vals, ":^", color=COLORS["attn"], lw=2.35, ms=5, label="Full Attention (OOM @ 32K)")
    ax.annotate("OOM\n(32 GiB)", xy=(2.75, 2.0), xytext=(2.45, 16.0),
                arrowprops=dict(arrowstyle="->", color=COLORS["attn"], lw=1.0), fontsize=7.5, color=COLORS["attn"])
    ax.set_xticks(x_pos)
    ax.set_xticklabels(xlabs)
    ax.set_xlabel("Sequence Length $N$ (BF16 Fwd+Bwd)")
    ax.set_ylabel("Throughput ($10^3$ tokens/s)")
    ax.set_title("(c) Linear-Time Prefill Scaling & OOM Boundary")
    ax.legend(loc="upper right", frameon=True, framealpha=0.9)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig1_overview.pdf", bbox_inches="tight")
    plt.close(fig)


def make_fig2_tier1(t1: dict) -> None:
    fig, axes = plt.subplots(1, 4, figsize=(13.2, 3.0))

    # (a) Trained Multi-Hop Pointer Chaining
    ax = axes[0]
    p1a = t1["exp_1a_trained_multihop_pointer_chaining"]
    hops = [1, 2, 3, 4, 6]
    hkeys = [f"h={h}" for h in hops]
    for kind, lab, col, mk in [
        ("fcm", "CDA (Ours)", COLORS["fcm"], "-o"),
        ("deltaproduct2", "DeltaProduct ($R=2$)", COLORS["dp2"], "-.d"),
        ("kda", "KDA + Conv1d", COLORS["kda"], "--^"),
        ("gdn", "GDN + Conv1d", COLORS["gdn"], "--s"),
        ("gla", "GLA / Mamba-2", COLORS["gla"], ":v"),
    ]:
        vals = [p1a[kind][hk] for hk in hkeys]
        ax.plot(hops, vals, mk, color=col, lw=2.7 if kind == "fcm" else 2.25, ms=4.5, label=lab)
    ax.set_xticks(hops)
    ax.set_ylim(-3, 105)
    ax.set_xlabel("Transitive Pointer Hops $h$")
    ax.set_ylabel("Exact Recall Accuracy (%)")
    ax.set_title("(a) Trained 1-Layer Pointer Chaining")
    ax.legend(loc="lower left", fontsize=6.8)

    # (b) Capacity Phase Transition at N=512 across State Dim d_h (+ GLA 2x State Defense)
    ax = axes[1]
    p1b = t1["exp_1b_mqar_aliasing_2d_phase_transition"]
    dhs = [16, 24, 32, 48]
    for kind, lab, col, mk in [
        ("fcm", "CDA ($1\\times$ State)", COLORS["fcm"], "-o"),
        ("gdn", "GDN ($1\\times$ State)", COLORS["gdn"], "--s"),
        ("gla_2x_state", "GLA ($4\\times$ State Bytes, $2 d_h$)", COLORS["gla2x"], "-.^"),
        ("gla", "GLA ($1\\times$ State)", COLORS["gla"], ":v"),
    ]:
        vals = [p1b[kind][f"dh={d}"]["N=512"] for d in dhs]
        ax.plot(dhs, vals, mk, color=col, lw=2.7 if kind == "fcm" else 2.25, ms=4.5, label=lab)
    ax.set_xticks(dhs)
    ax.set_ylim(0, 105)
    ax.set_xlabel("Base Head Dimension $d_h$ ($N=512$)")
    ax.set_ylabel("Associative + Aliasing Recall (%)")
    ax.set_title("(b) Iso-State Capacity vs. $2 d_h$ GLA")
    ax.legend(loc="lower right", fontsize=6.7)

    # (c) Non-Abelian S_5 Symmetric Group Tracking
    ax = axes[2]
    p1c = t1["exp_1c_non_abelian_s5_word_tracking"]
    lens = ["N=32", "N=64", "N=160"]
    xlabs = ["32 (Train)", "64 ($2\\times$)", "160 ($5\\times$)"]
    x = np.arange(len(lens))
    w = 0.25
    ax.bar(x - w, [p1c["gla"][k] for k in lens], width=w, color=COLORS["gla"], label="GLA (Rank-1 Decay)")
    ax.bar(x,     [p1c["gdn"][k] for k in lens], width=w, color=COLORS["gdn"], label="GDN (Real Spectrum)")
    ax.bar(x + w, [p1c["fcm"][k] for k in lens], width=w, color=COLORS["fcm"], label="CDA ($\\mathrm{SO}(d_k) \\supset A_5$)")
    ax.set_xticks(x)
    ax.set_xticklabels(xlabs)
    ax.set_ylim(0, 108)
    ax.set_xlabel("Word Length $N$ ($|S_5| = 120$, 5 Substeps)")
    ax.set_ylabel("Exact $S_5$ State Accuracy (%)")
    ax.set_title("(c) Non-Abelian $S_5$ Word Extrapolation")
    ax.legend(loc="upper right", fontsize=6.8)

    # (d) Two-Error Fixed-Point State Rounding
    ax = axes[3]
    p1d = t1["exp_1d_anisotropy_and_two_error_quantization"]["two_error_state_quantization"]
    bits = [2, 3, 4, 5, 7]
    bkeys = [f"b={b}_bits" for b in bits]
    ax.plot(bits, [p1d["fcm"][bk] for bk in bkeys], "-o", color=COLORS["fcm"], lw=2.6, ms=4.5, label="CDA ($\\|Q_t\\|_{\\mathrm{op}} \\leq 1$)")
    ax.plot(bits, [p1d["gdn"][bk] for bk in bkeys], "--s", color=COLORS["gdn"], lw=2.25, ms=4.2, label="Gated DeltaNet")
    ax.plot(bits, [p1d["gla"][bk] for bk in bkeys], ":v", color=COLORS["gla"], lw=2.25, ms=4.2, label="GLA")
    ax.set_xticks(bits)
    ax.set_xticklabels(["2b", "3b\n($2^{-3}$)", "4b", "5b", "7b\n($2^{-7}$)"])
    ax.set_ylim(0, 105)
    ax.set_xlabel("Fixed-Point Fractional Bits $b$ ($\\Delta = 2^{-b}$)")
    ax.set_ylabel("Rounded-State Recall (%)")
    ax.set_title("(d) Fixed-Point State Rounding")
    ax.legend(loc="lower right", fontsize=6.8)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig2_tier1_microscopes.pdf", bbox_inches="tight")
    plt.close(fig)


def make_fig3_tier2(t2: dict) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(11.4, 3.05))
    scales = ["Scale_S_8M", "Scale_M_18M", "Scale_L_36M"]

    # (a) Three-Axis Iso-Parameter Scaling Ladder (Natural English PPL vs Parameters)
    ax = axes[0]
    for arch, lab, col, mk, sc_list in [
        ("attn", "Transformer++ (RoPE)", COLORS["attn"], ":^", scales),
        ("gla", "GLA / Mamba-2", COLORS["gla"], "-.v", scales),
        ("kda", "KDA (Channel Decay)", COLORS["kda"], "--d", ["Scale_M_18M", "Scale_L_36M"]),
        ("gdn", "Gated DeltaNet", COLORS["gdn"], "--s", scales),
        ("fcm", "CDA (State Rotation)", COLORS["fcm"], "-o", scales),
    ]:
        xs = [t2[s]["models"][arch]["total_params"] / 1e6 for s in sc_list]
        ys = [t2[s]["models"][arch]["val_ppl_by_ctx"]["N=256_in_dist"] for s in sc_list]
        ax.plot(xs, ys, mk, color=col, lw=2.75 if arch == "fcm" else 2.25, ms=5, label=lab)
    ax.set_xlabel("Iso-Calibrated Model Parameters (Millions)")
    ax.set_ylabel("Validation Perplexity (Lower is Better)")
    ax.set_title("(a) Three-Axis Iso-Param Scaling Ladder")
    ax.legend(loc="upper right", fontsize=6.5)

    # (b) Zero-Shot Length Extrapolation at Scale_L (256 -> 2048)
    ax = axes[1]
    ctx_keys = ["N=256_in_dist", "N=512_2x_extrap", "N=1024_4x_extrap", "N=2048_8x_extrap"]
    ctx_labs = ["256\n(1x)", "512\n(2x)", "1024\n(4x)", "2048\n(8x)"]
    cx = np.arange(len(ctx_keys))
    m_large = t2["Scale_L_36M"]["models"]
    for arch, lab, col, mk in [
        ("fcm", "CDA (Ours)", COLORS["fcm"], "-o"),
        ("gdn", "Gated DeltaNet", COLORS["gdn"], "--s"),
        ("gla", "GLA / Mamba-2", COLORS["gla"], "-.v"),
        ("kda", "KDA (Channel Decay)", COLORS["kda"], "--d"),
        ("attn", "Transformer++ (RoPE)", COLORS["attn"], ":^"),
    ]:
        ys = [m_large[arch]["val_ppl_by_ctx"][ck] for ck in ctx_keys]
        ax.plot(cx, ys, mk, color=col, lw=2.75 if arch == "fcm" else 2.25, ms=4.8, label=lab)
    ax.set_xticks(cx)
    ax.set_xticklabels(ctx_labs)
    ax.set_yscale("log")
    ax.set_xlabel("Evaluation Context Length $N_{\\mathrm{eval}}$")
    ax.set_ylabel("Extrapolation Perplexity (log scale)")
    ax.set_title("(b) Zero-Shot Length Extrapolation ($1\\times \\to 8\\times$)")
    ax.legend(loc="upper left", fontsize=6.5)

    # (c) RULER Multi-Hop Variable Tracking Across All 7 Baselines at Scale_M
    ax = axes[2]
    mm = t2["Scale_M_18M"]["models"]
    arch_order = ["gla", "gla_2x_state", "gdn", "kda", "deltaproduct2", "fcm_noconv", "fcm", "attn"]
    arch_names = ["GLA", "GLA\n2xSt", "GDN", "KDA", "Delta\nProd", "CDA\nNoCv", "CDA", "Full\nAttn"]
    x = np.arange(len(arch_order))
    w = 0.36
    vt2 = [mm[a]["ruler_variable_tracking_acc"]["2hop_N256"] for a in arch_order]
    vt4 = [mm[a]["ruler_variable_tracking_acc"]["4hop_N256"] for a in arch_order]
    ax.bar(x - w / 2, vt2, width=w, color="#56B4E9", label="RULER VT (2-Hop)")
    ax.bar(x + w / 2, vt4, width=w, color=COLORS["fcm"], label="RULER VT (4-Hop)")
    ax.set_xticks(x)
    ax.set_xticklabels(arch_names, fontsize=6.4)
    ax.set_ylim(0, 106)
    ax.set_ylabel("In-Context Recall Accuracy (%)")
    ax.set_title("(c) RULER Variable Tracking (Iso-Param Scale-M)")
    ax.legend(loc="upper left", fontsize=7.0)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig3_tier2_scaling.pdf", bbox_inches="tight")
    plt.close(fig)


def make_fig4_crutch_free(t3: dict) -> None:
    cf = t3["crutch_free_bf16"]
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 2.95))

    # (a) Bare-Metal BF16 Gradient Norm Trajectory (No Sub-layer RMSNorm, No Output Gate)
    ax = axes[0]
    for arch, lab, col, ls in [
        ("fcm", "CDA ($\\tau^\\star = 2^{-3.5}$, Damped Plane)", COLORS["fcm"], "-"),
        ("fcm_unsplit", "Unsplit 2-Key ($\\tau = 0$, Collinear Pole)", COLORS["unsplit"], "--x"),
        ("gdn", "Gated DeltaNet (No Sub-RMSNorm)", COLORS["gdn"], "-."),
        ("gla", "GLA (No Sub-RMSNorm)", COLORS["gla"], ":"),
    ]:
        gtrace = cf[arch]["grad_norm_trace_every_10"]
        div_step = cf[arch].get("diverged_or_nan_at_step")
        if div_step is not None:
            xs = np.array([1])
            ys = np.array([gtrace[0]])
            ax.plot(xs, ys, "x", color=col, lw=2.6, ms=6.5, label=f"{lab} (NaN @ step {int(div_step)})")
        else:
            xs = np.arange(0, len(gtrace)) * 8 + 1
            ax.plot(xs, np.clip(gtrace, 1e-2, 5e4), ls, color=col, lw=2.7 if arch == "fcm" else 2.25, label=lab)
    ax.set_yscale("log")
    ax.set_ylim(3e-1, 9e4)
    ax.set_xlabel("Bare-Metal BF16 Pretraining Step (No Clipping, No Sub-Norm)")
    ax.set_ylabel("Global Gradient Norm $\\|\\nabla \\mathcal{L}\\|_2$ (log)")
    ax.set_title("(a) Crutch-Free Bare-Metal BF16 Gradient Stability")
    ax.legend(loc="upper right", fontsize=6.7)

    # (b) Long-Sequence State Spectral Norm ||S_t||_op Trajectory
    ax = axes[1]
    t_pts = [64, 256, 512, 1024, 2048]
    for arch, lab, col, mk in [
        ("fcm", "CDA ($\\|Q_t\\|_{\\mathrm{op}} \\equiv 1$)", COLORS["fcm"], "-o"),
        ("gdn", "Gated DeltaNet", COLORS["gdn"], "--s"),
        ("gla", "GLA / Additive Decay", COLORS["gla"], ":^"),
    ]:
        traj = [cf[arch]["state_op_norm_trajectory"][f"t={tp}"] for tp in t_pts]
        ax.plot(t_pts, traj, mk, color=col, lw=2.7 if arch == "fcm" else 2.3, ms=4.5, label=lab)
    ax.set_yscale("log")
    ax.set_xlabel("Sequence Position $t$ (Anisotropic Power-Law Keys)")
    ax.set_ylabel("Fast-Weight Spectral Norm $\\|S_t\\|_{\\mathrm{op}}$")
    ax.set_title("(b) State Operator-Norm Boundedness")
    ax.legend(loc="center right", fontsize=7.2)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig4_crutch_free_bf16.pdf", bbox_inches="tight")
    plt.close(fig)


def make_fig5_hybrid_pareto(t3: dict, hw: dict) -> None:
    hyb = t3["hybrid_compression_pareto"]
    fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.0))

    # (a) Hybrid Attention Compression Pareto Frontier
    ax = axes[0]
    fcm_pts = ["FCM_Pure_16_to_0", "FCM_Hybrid_15_to_1", "FCM_Hybrid_7_to_1", "FCM_Hybrid_3_to_1"]
    gdn_pts = ["GDN_Pure_16_to_0", "GDN_Hybrid_15_to_1", "GDN_Hybrid_3_to_1"]

    fx = [hyb[k]["equiv_340M_64k_B16_cache_gb"] for k in fcm_pts]
    fy = [hyb[k]["ruler_aggregate_score"] for k in fcm_pts]
    gx = [hyb[k]["equiv_340M_64k_B16_cache_gb"] for k in gdn_pts]
    gy = [hyb[k]["ruler_aggregate_score"] for k in gdn_pts]

    ax.plot(fx, fy, "-o", color=COLORS["fcm"], lw=2.7, ms=5.5, label="CDA Family (Pure $\\to$ 15:1 $\\to$ 7:1 $\\to$ 3:1)")
    ax.plot(gx, gy, "--s", color=COLORS["gdn"], lw=2.3, ms=5.0, label="GDN Family (Pure $\\to$ 15:1 $\\to$ 3:1)")
    ax.scatter(
        [hyb["Full_Attn_0_to_1"]["equiv_340M_64k_B16_cache_gb"]],
        [hyb["Full_Attn_0_to_1"]["ruler_aggregate_score"]],
        marker="*", s=110, color=COLORS["attn"], zorder=5, label="Full Attention (0:1)",
    )

    for k, short, ofs in [
        ("FCM_Pure_16_to_0", "Pure", (5, 4)),
        ("FCM_Hybrid_15_to_1", "15:1", (-16, 5)),
        ("FCM_Hybrid_7_to_1", "7:1", (5, -9)),
        ("FCM_Hybrid_3_to_1", "3:1", (-8, 5)),
    ]:
        ax.annotate(short, (hyb[k]["equiv_340M_64k_B16_cache_gb"], hyb[k]["ruler_aggregate_score"]),
                    textcoords="offset points", xytext=ofs, fontsize=7.0, color=COLORS["fcm"])
    for k, short, ofs in [
        ("GDN_Pure_16_to_0", "Pure", (5, -10)),
        ("GDN_Hybrid_15_to_1", "15:1", (5, -6)),
        ("GDN_Hybrid_3_to_1", "3:1", (4, -10)),
    ]:
        ax.annotate(short, (hyb[k]["equiv_340M_64k_B16_cache_gb"], hyb[k]["ruler_aggregate_score"]),
                    textcoords="offset points", xytext=ofs, fontsize=7.0, color=COLORS["gdn"])

    ax.set_xlim(0.06, 150)
    ax.set_ylim(21, 82)
    ax.set_xscale("log")
    ax.set_xlabel("340M-Scale Inference Cache @ 64K, Batch=16 (GB, log)")
    ax.set_ylabel("RULER Multi-Hop Aggregate Score (%)")
    ax.set_title("(a) Hybrid KV-Cache Pareto Frontier")
    ax.legend(loc="lower left", bbox_to_anchor=(0.01, 0.02), fontsize=5.8, framealpha=0.92)

    # (b) Fused Single-Step Decode & Prefill Throughput Bar Summary
    ax = axes[1]
    dec = hw["decode_B64"]
    pf = hw["prefill_fwd_bwd_tok_s"]
    cats = ["Prefill 8K\n(Fwd+Bwd)", "Prefill 32K\n(Fwd+Bwd)", "Fused Decode\n(B=64, ÷10)"]
    gdn_b = [pf["N=8192_B2"]["gdn_c64"] / 1000.0, pf["N=32768_B1"]["gdn_c64"] / 1000.0, dec["gdn_decode_tok_s"] / 10000.0]
    fcm_b = [pf["N=8192_B2"]["fcm_c32"] / 1000.0, pf["N=32768_B1"]["fcm_c32"] / 1000.0, dec["fcm_decode_tok_s"] / 10000.0]
    x = np.arange(len(cats))
    w = 0.34
    ax.bar(x - w / 2, gdn_b, width=w, color=COLORS["gdn"], label="Gated DeltaNet")
    ax.bar(x + w / 2, fcm_b, width=w, color=COLORS["fcm"], label="CDA (Ours)")
    ax.set_xticks(x)
    ax.set_xticklabels(cats)
    ax.set_ylabel("Throughput ($10^3$ tok/s; Decode in $10^4$ tok/s)")
    ax.set_title("(b) Measured GPU Prefill & Fused Metal Decode")
    ax.legend(loc="upper left", fontsize=7.2)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig5_hybrid_pareto.pdf", bbox_inches="tight")
    plt.close(fig)


def make_fig6_monodromy_and_scale(r2: dict, hw: dict, br8_32: dict) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.05))

    # (a) Mechanistic Head Specialization Heatmap: P(2 |m_t| s_t > r_t) & Mean Rotation Angle
    ax = axes[0]
    layers = r2["fcm_monodromy_head_specialization"]["layers"]
    n_l = len(layers)
    n_h = len(layers[0]["heads"])
    mat_c = np.zeros((n_l, n_h))
    mat_deg = np.zeros((n_l, n_h))
    for l_rec in layers:
        li = l_rec["layer"]
        for h_rec in l_rec["heads"]:
            hi = h_rec["head"]
            mat_c[li, hi] = h_rec["complex_monodromy_frac"]
            mat_deg[li, hi] = h_rec["mean_rotation_deg"]

    im = ax.imshow(mat_c, cmap="Blues", vmin=0.0, vmax=100.0, aspect="auto")
    for li in range(n_l):
        for hi in range(n_h):
            txt_col = "white" if mat_c[li, hi] >= 55.0 else "#1a1a1a"
            ax.text(
                hi, li, f"{mat_c[li, hi]:.0f}%\n({mat_deg[li, hi]:.1f}°)",
                ha="center", va="center", fontsize=6.8, color=txt_col, fontweight="bold" if mat_c[li, hi] >= 70.0 else "normal"
            )
    ax.set_xticks(range(n_h))
    ax.set_xticklabels([f"Head {i}" for i in range(n_h)])
    ax.set_yticks(range(n_l))
    ax.set_yticklabels([f"Layer {i}" for i in range(n_l)])
    ax.grid(False)
    ax.spines["top"].set_visible(True)
    ax.spines["right"].set_visible(True)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cbar.ax.tick_params(labelsize=6.5)
    cbar.set_label("$\\mathbb{P}(2|m_t|s_t > r_t)$ (%)", fontsize=7.0)
    ax.set_title("(a) Learned Complex-Rotation Heads")

    # (b) Fused Single-Step Decode Throughput Across 340M (H=8), 8B (H=32), and 32B (H=40) Widths
    ax = axes[1]
    p8 = r2["production_8b_32b_benchmarks"]["8B_Llama3_Qwen3"]["decode_B16_interleaved_tok_s"]
    p32 = r2["production_8b_32b_benchmarks"]["32B_Qwen25_Qwen3"]["decode_B16_interleaved_tok_s"]
    p340 = hw["decode_B64"]
    cats = ["340M Width\n(H=8, B=64)", "8B Width\n(H=32, B=16)", "32B Width\n(H=40, B=16)"]
    gdn_vals = [p340["gdn_decode_tok_s"] / 1000.0, p8["gdn_tok_s"] / 1000.0, p32["gdn_tok_s"] / 1000.0]
    fcm_vals = [p340["fcm_decode_tok_s"] / 1000.0, p8["fcm_tok_s"] / 1000.0, p32["fcm_tok_s"] / 1000.0]
    ratios = [100.0 * f / g for f, g in zip(fcm_vals, gdn_vals)]

    x = np.arange(len(cats))
    w = 0.34
    ax.bar(x - w / 2, gdn_vals, width=w, color=COLORS["gdn"], label="Gated DeltaNet")
    bars_f = ax.bar(x + w / 2, fcm_vals, width=w, color=COLORS["fcm"], label="CDA (State Rotation)")
    for bx, rat in zip(bars_f, ratios):
        ax.text(bx.get_x() + bx.get_width() / 2.0, bx.get_height() + 3.0, f"{rat:.1f}%", ha="center", va="bottom", fontsize=6.8, color=COLORS["fcm"], fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontsize=7.2)
    ax.set_ylim(0, max(gdn_vals) * 1.15)
    ax.set_ylabel("Fused BF16 Decode ($10^3$ tok/s)")
    ax.set_title("(b) Fused Decode Parity (340M $\\to$ 32B)")
    ax.legend(loc="upper right", fontsize=6.8)

    # (c) 8B & 32B 128K-Context Max Concurrent Sequences on 1x H100 80GB
    ax = axes[2]
    b8 = br8_32["8B_Llama3_Qwen3"]["max_concurrent_128k_seqs_on_1xH100_80GB"]
    b32 = br8_32["32B_Qwen25_Qwen3"]["max_concurrent_128k_seqs_on_1xH100_80GB"]
    scheds = ["full_gqa8_0_1", "hybrid_3_1_fcm", "hybrid_15_1_fcm", "pure_16_0_fcm"]
    slabs = ["Full\nGQA-8", "3:1\nHybrid", "15:1\nCDA", "Pure\n16:0 CDA"]
    v8 = [max(0.4, float(b8[k])) for k in scheds]
    v32 = [max(0.4, float(b32[k])) for k in scheds]
    x = np.arange(len(scheds))
    w = 0.35
    ax.bar(x - w / 2, v8, width=w, color="#56B4E9", label="8B Model (14.0 GiB Wts)")
    ax.bar(x + w / 2, v32, width=w, color=COLORS["fcm"], label="32B Model (59.6 GiB Wts)")
    for xi, raw8, raw32 in zip(x, [b8[k] for k in scheds], [b32[k] for k in scheds]):
        ax.text(xi - w / 2, max(0.5, raw8) * 1.15, f"{raw8}", ha="center", va="bottom", fontsize=6.5, color="#1f6391")
        lab32 = "OOM" if raw32 == 0 else f"{raw32}"
        col32 = COLORS["unsplit"] if raw32 == 0 else COLORS["fcm"]
        ax.text(xi + w / 2, max(0.5, raw32) * 1.15, lab32, ha="center", va="bottom", fontsize=6.5, color=col32, fontweight="bold")
    ax.set_yscale("log")
    ax.set_ylim(0.35, 4200)
    ax.set_xticks(x)
    ax.set_xticklabels(slabs, fontsize=7.2)
    ax.set_ylabel("Max 128K Seqs on 1x H100-80G (log)")
    ax.set_title("(c) 8B & 32B 128K Rollout Concurrency")
    ax.legend(loc="upper left", fontsize=6.6)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig6_monodromy_and_scale.pdf", bbox_inches="tight")
    plt.close(fig)


def make_fig7_foundation_8b_32b(hybrid_data: dict) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.15))

    # (a) Real NVIDIA L4 CUDA Triton Single-Launch Fused Decode Throughput (8B H=32 & 32B H=40)
    ax = axes[0]
    g8 = hybrid_data["exp_c1_triton_8b_32b_kernels"]["geometries"]["8B_Geometry_H32_D4096"]
    g32 = hybrid_data["exp_c1_triton_8b_32b_kernels"]["geometries"]["32B_Geometry_H40_D5120"]
    cats = ["8B (H=32)\nB=16", "32B (H=40)\nB=16", "8B (H=32)\nB=64", "32B (H=40)\nB=64"]
    gdn_v = [
        g8["decode_B16"]["gdn_tok_s"] / 1000.0,
        g32["decode_B16"]["gdn_tok_s"] / 1000.0,
        g8["decode_B64"]["gdn_tok_s"] / 1000.0,
        g32["decode_B64"]["gdn_tok_s"] / 1000.0,
    ]
    fcm_v = [
        g8["decode_B16"]["fcm_tok_s"] / 1000.0,
        g32["decode_B16"]["fcm_tok_s"] / 1000.0,
        g8["decode_B64"]["fcm_tok_s"] / 1000.0,
        g32["decode_B64"]["fcm_tok_s"] / 1000.0,
    ]
    ratios = [100.0 * f / g for f, g in zip(fcm_v, gdn_v)]
    x = np.arange(len(cats))
    w = 0.35
    ax.bar(x - w / 2, gdn_v, width=w, color=COLORS["gdn"], label="GDN (CUDA Triton)")
    bars_f = ax.bar(x + w / 2, fcm_v, width=w, color=COLORS["fcm"], label="CDA (CUDA Triton)")
    for bx, rat in zip(bars_f, ratios):
        ax.text(
            bx.get_x() + bx.get_width() * 0.58,
            bx.get_height() + 12.0,
            f"{rat:.1f}%",
            ha="center",
            va="bottom",
            fontsize=6.5,
            color=COLORS["fcm"],
            fontweight="bold",
        )
    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontsize=7.0)
    ax.set_ylim(0, max(gdn_v) * 1.16)
    ax.set_ylabel("Fused Triton Decode ($10^3$ tok/s)")
    ax.set_title("(a) NVIDIA L4 CUDA Triton Decode")
    ax.legend(loc="upper right", fontsize=6.6)

    # (b) Real Pretrained 8B (Qwen3-8B-Base, QK-Norm) vs 32B (Qwen2.5-32B) Wild Key Collinearity
    ax = axes[1]
    c8 = hybrid_data["exp_7b_8b_foundation_model"]["collinearity_audit"]
    c32 = hybrid_data["exp_30b_32b_foundation_model"]["collinearity_audit"]
    m_cats = ["Qwen3-8B-Base\n(With QK-Norm)", "Qwen2.5-32B\n(No QK-Norm)"]
    pre_f = [c8["content_keys_pre_rope"]["frac_below_fitting_tau_pct"], c32["content_keys_pre_rope"]["frac_below_fitting_tau_pct"]]
    post_f = [c8["post_rope_keys"]["frac_below_fitting_tau_pct"], c32["post_rope_keys"]["frac_below_fitting_tau_pct"]]
    xm = np.arange(len(m_cats))
    ax.bar(xm - w / 2, pre_f, width=w, color="#8C564B", label="Pre-RoPE Content Keys")
    bars_pr = ax.bar(xm + w / 2, post_f, width=w, color=COLORS["unsplit"], label="Post-RoPE Keys")
    for idx_m, (v_pre, v_post) in enumerate(zip(pre_f, post_f)):
        ax.text(xm[idx_m] - w / 2, v_pre + 0.05, f"{v_pre:.2f}%", ha="center", va="bottom", fontsize=6.8, color="#5c3730")
        ax.text(xm[idx_m] + w / 2, v_post + 0.05, f"{v_post:.2f}%", ha="center", va="bottom", fontsize=6.8, color=COLORS["unsplit"], fontweight="bold")
    ax.annotate(
        "$6.5\\times$ higher w/ QK-Norm\n(Unsplit Jac: $252.1$ vs CDA $11.3$)",
        xy=(0 + w * 0.72, post_f[0] * 0.86),
        xytext=(0.42, 1.38),
        fontsize=6.5,
        color="#222222",
        arrowprops={"arrowstyle": "->", "lw": 0.75, "color": "#444444"},
    )
    ax.set_xticks(xm)
    ax.set_xticklabels(m_cats, fontsize=7.2)
    ax.set_ylim(0, 3.05)
    ax.set_ylabel("Pairs with $\\sin\\theta_t < \\tau = 2^{-3.5}$ (%)")
    ax.set_title("(b) Wild Key Collinearity ($65.3\\text{K}$ Pairs)")
    ax.legend(loc="upper right", fontsize=6.6)

    # (c) Zero-LoRA 8B & 32B Attention-to-Linear Hybrid WikiText-2 Perplexity (3:1 & 15:1)
    ax = axes[2]
    h8 = hybrid_data["exp_7b_8b_foundation_model"]["hybrid_linearization"]
    h32 = hybrid_data["exp_30b_32b_foundation_model"]["hybrid_linearization"]
    hcats = ["8B 3:1\n(2.3 GiB)", "8B 15:1\n(0.53 GiB)", "32B 3:1\n(4.1 GiB)", "32B 15:1\n(1.07 GiB)"]
    gla_p = [h8["3_to_1"]["gla"]["val_ppl"], h8["15_to_1"]["gla"]["val_ppl"], h32["3_to_1"]["gla"]["val_ppl"], h32["15_to_1"]["gla"]["val_ppl"]]
    gdn_p = [h8["3_to_1"]["gdn"]["val_ppl"], h8["15_to_1"]["gdn"]["val_ppl"], h32["3_to_1"]["gdn"]["val_ppl"], h32["15_to_1"]["gdn"]["val_ppl"]]
    fcm_p = [h8["3_to_1"]["fcm"]["val_ppl"], h8["15_to_1"]["fcm"]["val_ppl"], h32["3_to_1"]["fcm"]["val_ppl"], h32["15_to_1"]["fcm"]["val_ppl"]]
    xh = np.arange(len(hcats))
    wh = 0.25
    ax.bar(xh - wh, gla_p, width=wh, color=COLORS["gla"], label="GLA")
    ax.bar(xh, gdn_p, width=wh, color=COLORS["gdn"], label="GDN")
    bars_fp = ax.bar(xh + wh, fcm_p, width=wh, color=COLORS["fcm"], label="CDA (Ours)")
    for bx, fp in zip(bars_fp, fcm_p):
        ax.text(
            bx.get_x() + bx.get_width() / 2.0,
            fp * 1.08,
            f"{fp:.1f}",
            ha="center",
            va="bottom",
            fontsize=6.3,
            color=COLORS["fcm"],
            fontweight="bold",
        )
    ax.set_yscale("log")
    ax.set_ylim(8.0, 420.0)
    ax.set_xticks(xh)
    ax.set_xticklabels(hcats, fontsize=6.9)
    ax.set_ylabel("WikiText-2 Val PPL (log, $\\downarrow$)")
    ax.set_title("(c) Zero-LoRA 8B & 32B Hybrid PPL")
    ax.legend(loc="upper right", fontsize=6.5, ncol=3, columnspacing=0.7, handletextpad=0.3)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig7_foundation_8b_32b.pdf", bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    hw = load_json("hardware_benchmarks.json")
    t1 = load_json("tier1_microscopes.json")
    t2 = load_json("tier2_lm_scaling.json")
    t3 = load_json("tier3_diagnostics.json")
    r2 = load_json("round2_upgrades.json")
    br8_32 = load_json("budget_roofline_8b_32b.json")
    hybrid_data = load_json("hybrid_7b_32b_results.json")

    make_fig1_overview(hw, t3)
    make_fig2_tier1(t1)
    make_fig5_hybrid_pareto(t3, hw)
    make_fig6_monodromy_and_scale(r2, hw, br8_32)
    make_fig7_foundation_8b_32b(hybrid_data)
    print("Generated active vector PDF figures in:", FIG_DIR)
    for p in sorted(FIG_DIR.glob("*.pdf")):
        print(f"  - {p.name} ({p.stat().st_size:,} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
