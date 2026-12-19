#!/usr/bin/env python3
"""Modal Industrial Suite M3 — NVIDIA H100-80GB Full 6-Input Differentiated WY-2C vs Schur-1C vs
Macro-Chunk-Checkpointed Schur-1C Throughput, 2K->128K Long-Context HBM Scaling, FP64/BF16 6-Input
VJP Audit, and Equal-Initial-State 256/1024-Step Stateful CUDA Triton Decode Rollouts.

NOTE: Returns `json.dumps(payload, default=str)` (plain `str`) to avoid local pickle deserialization
requiring local `torch`, and commits results to Modal Volume `cda-industrial-results`.
"""
from __future__ import annotations

import json
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parent.parent
LOCAL_OUT = ROOT / "results" / "modal" / "m3_h100_roofline.json"

app = modal.App("cda-m3-h100-roofline")
vol_results = modal.Volume.from_name("cda-industrial-results", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch>=2.4.0",
        "triton>=3.0.0",
        "numpy",
    )
    .env({
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    })
    .add_local_dir(str(ROOT / "operators"), remote_path="/root/fcm/operators")
    .add_local_dir(str(ROOT / "experiments"), remote_path="/root/fcm/experiments")
)


@app.function(
    image=image,
    gpu="H100",
    timeout=3600,
    volumes={"/vol/results": vol_results},
)
def run_h100_roofline_suite() -> str:
    import sys
    import time
    import numpy as np
    import torch
    import torch.nn.functional as F
    import triton

    for p in ("/root/fcm", "/root/fcm/experiments", "/root/fcm/operators"):
        if p not in sys.path:
            sys.path.insert(0, p)

    from operators.candidate_op import DEFAULT_TAU, chunk_state_fn, state_fn
    from modal_common_ops import (
        three_pass_cda_schur_1c_ckpt,
        three_pass_cda_schur_1c_state,
    )
    from run_colab_7b_32b import (
        fcm_fused_recurrent_decode_kernel,
        gdn_fused_recurrent_decode_kernel,
        three_pass_fcm,
        three_pass_gdn,
    )

    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    gpu_name = torch.cuda.get_device_name(0)
    total_gib = round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2)
    print(f"[Suite M3] Running on {gpu_name} ({total_gib} GiB), torch={torch.__version__}, triton={triton.__version__}", flush=True)

    # ------------------------------------------------------------------
    # Part 1: Full 6-Input (Q, K, V, gamma, beta, mu) Accuracy & VJP Audit
    # ------------------------------------------------------------------
    vjp_audit = {}
    for seq_len in [67, 256]:
        for dtype_name, dt in [("fp64", torch.float64), ("fp32", torch.float32), ("bf16", torch.bfloat16)]:
            torch.manual_seed(2026 + seq_len)
            bh, d = 4, 64
            q64 = torch.randn(bh, seq_len, d, device=device, dtype=torch.float64)
            k64 = torch.randn(bh, seq_len, d, device=device, dtype=torch.float64)
            k64[:, 12:18] = k64[:, 11:12].clone()  # exact collinear burst
            k64[:, 35] = 0.0                       # exact zero key
            v64 = torch.randn(bh, seq_len, d, device=device, dtype=torch.float64)
            g64 = torch.rand(bh, seq_len, device=device, dtype=torch.float64).clamp(0.5, 0.999)
            b64 = torch.rand(bh, seq_len, device=device, dtype=torch.float64) * 1.85
            m64 = (torch.rand(bh, seq_len, device=device, dtype=torch.float64) - 0.5) * 4.2
            go64 = torch.randn(bh, seq_len, d, device=device, dtype=torch.float64)

            inputs_ref = [t.clone().detach().requires_grad_(True) for t in (q64, k64, v64, g64, b64, m64)]
            ref_out = state_fn(*inputs_ref[:5], mu=inputs_ref[5])[0]
            ref_gs = torch.autograd.grad((ref_out * go64).sum(), inputs_ref)
            ref_g_cat = torch.cat([g.reshape(-1) for g in ref_gs])

            rec_dt = {}
            for solver_name, fn in [
                ("wy_2c", lambda q, k, v, g, b, m: chunk_state_fn(q, k, v, g, b, chunk_size=32, mu=m)[0]),
                ("schur_1c", lambda q, k, v, g, b, m: three_pass_cda_schur_1c_state(q, k, v, g, b, m, chunk_size=32)),
                ("schur_1c_ckpt", lambda q, k, v, g, b, m: three_pass_cda_schur_1c_ckpt(q, k, v, g, b, m, chunk_size=32, ckpt_chunks=2)),
            ]:
                inps = [t.to(dt).detach().requires_grad_(True) for t in (q64, k64, v64, g64, b64, m64)]
                out_s = fn(*inps)
                gs = torch.autograd.grad((out_s.double() * go64).sum(), inps)
                g_cat = torch.cat([g.double().reshape(-1) for g in gs])
                rec_dt[solver_name] = {
                    "fwd_max_abs": float((out_s.double() - ref_out).abs().max().item()),
                    "fwd_rel_l2": float(((out_s.double() - ref_out).norm() / ref_out.norm()).item()),
                    "vjp6_max_abs": float((g_cat - ref_g_cat).abs().max().item()),
                    "vjp6_rel_l2": float(((g_cat - ref_g_cat).norm() / ref_g_cat.norm()).item()),
                }
            vjp_audit[f"N={seq_len}_{dtype_name}"] = rec_dt
    print("[Suite M3] Part 1 6-input VJP audit complete.", flush=True)

    # ------------------------------------------------------------------
    # Part 2: Full 6-Input Differentiated Throughput & C=32/64 Comparison at N=4096
    # ------------------------------------------------------------------
    def bench_op(fn, bh: int, n_tok: int, dh: int, b_eff: int, n_trials: int = 16, warmup: int = 4, do_bwd: bool = True):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        q = torch.randn(bh, n_tok, dh, device=device, dtype=torch.bfloat16, requires_grad=do_bwd)
        k = torch.randn(bh, n_tok, dh, device=device, dtype=torch.bfloat16, requires_grad=do_bwd)
        v = torch.randn(bh, n_tok, dh, device=device, dtype=torch.bfloat16, requires_grad=do_bwd)
        g = torch.full((bh, n_tok), 0.985, device=device, dtype=torch.bfloat16, requires_grad=do_bwd)
        b = torch.full((bh, n_tok), 0.85, device=device, dtype=torch.bfloat16, requires_grad=do_bwd)
        m = torch.full((bh, n_tok), 0.65, device=device, dtype=torch.bfloat16, requires_grad=do_bwd)
        go = torch.randn(bh, n_tok, dh, device=device, dtype=torch.bfloat16) if do_bwd else None

        for _ in range(warmup):
            if do_bwd:
                y = fn(q, k, v, g, b, m)
                torch.autograd.grad((y * go).sum(), [t for t in (q, k, v, g, b, m) if t.requires_grad], allow_unused=True)
            else:
                with torch.no_grad():
                    _ = fn(q, k, v, g, b, m)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats(device)

        times = []
        for _ in range(n_trials):
            t0 = time.perf_counter()
            if do_bwd:
                y = fn(q, k, v, g, b, m)
                grads = torch.autograd.grad((y * go).sum(), (q, k, v, g, b, m), allow_unused=True)
                _ = grads[0]
            else:
                with torch.no_grad():
                    y = fn(q, k, v, g, b, m)
            torch.cuda.synchronize()
            times.append(time.perf_counter() - t0)

        peak_gib = round(torch.cuda.max_memory_allocated(device) / (1024**3), 3)
        tok_rates = [(b_eff * n_tok) / dt for dt in times]
        arr = np.asarray(tok_rates, dtype=np.float64)
        del q, k, v, g, b, m, go
        torch.cuda.empty_cache()
        return {
            "p50_tok_s": round(float(np.median(arr)), 1),
            "mean_tok_s": round(float(arr.mean()), 1),
            "p10_tok_s": round(float(np.quantile(arr, 0.10)), 1),
            "p90_tok_s": round(float(np.quantile(arr, 0.90)), 1),
            "peak_gib": peak_gib,
        }

    geoms_4k = [
        ("350M_B2_H8_D128", 2, 8, 128),
        ("8B_B1_H32_D128", 1, 32, 128),
        ("32B_B1_H40_D128", 1, 40, 128),
    ]
    solvers_4k = [
        ("gdn_c64", lambda q, k, v, g, b, m: three_pass_gdn(q, k, v, g, b, chunk_size=64)),
        ("wy_2c_c32", lambda q, k, v, g, b, m: three_pass_fcm(q, k, v, g, b, m, chunk_size=32)),
        ("wy_2c_c64", lambda q, k, v, g, b, m: three_pass_fcm(q, k, v, g, b, m, chunk_size=64)),
        ("schur_1c_c32", lambda q, k, v, g, b, m: three_pass_cda_schur_1c_state(q, k, v, g, b, m, chunk_size=32)),
        ("schur_1c_c64", lambda q, k, v, g, b, m: three_pass_cda_schur_1c_state(q, k, v, g, b, m, chunk_size=64)),
        ("schur_1c_ckpt8_c64", lambda q, k, v, g, b, m: three_pass_cda_schur_1c_ckpt(q, k, v, g, b, m, chunk_size=64, ckpt_chunks=8)),
    ]

    prefill_4k = {}
    for g_name, b_eff, h_cnt, dh in geoms_4k:
        bh = b_eff * h_cnt
        rec_g = {"fwd_only": {}, "fwd_bwd_6input": {}}
        for s_name, s_fn in solvers_4k:
            rec_g["fwd_only"][s_name] = bench_op(s_fn, bh, 4096, dh, b_eff, n_trials=16, warmup=4, do_bwd=False)
            rec_g["fwd_bwd_6input"][s_name] = bench_op(s_fn, bh, 4096, dh, b_eff, n_trials=16, warmup=4, do_bwd=True)
        gdn_fb = rec_g["fwd_bwd_6input"]["gdn_c64"]["p50_tok_s"]
        wy64_fb = rec_g["fwd_bwd_6input"]["wy_2c_c64"]["p50_tok_s"]
        sc64_fb = rec_g["fwd_bwd_6input"]["schur_1c_c64"]["p50_tok_s"]
        ck64_fb = rec_g["fwd_bwd_6input"]["schur_1c_ckpt8_c64"]["p50_tok_s"]
        rec_g["summary"] = {
            "schur_vs_wy_c64_gain_pct": round(100.0 * (sc64_fb / wy64_fb - 1.0), 2),
            "schur_c64_pct_of_gdn": round(100.0 * sc64_fb / gdn_fb, 2),
            "schur_ckpt8_c64_pct_of_gdn": round(100.0 * ck64_fb / gdn_fb, 2),
            "ckpt_mem_saving_vs_wy64_x": round(
                rec_g["fwd_bwd_6input"]["wy_2c_c64"]["peak_gib"]
                / max(rec_g["fwd_bwd_6input"]["schur_1c_ckpt8_c64"]["peak_gib"], 1e-4),
                2,
            ),
        }
        prefill_4k[g_name] = rec_g
        print(f"[Suite M3] 4K {g_name}: {json.dumps(rec_g['summary'])}", flush=True)

    # ------------------------------------------------------------------
    # Part 3: 2K -> 128K Long-Context 6-Input Fwd+Bwd HBM & Throughput Scaling (32B Width: B=1, H=40, D=128)
    # ------------------------------------------------------------------
    long_ctx_32b = {}
    for n_ctx in [2048, 4096, 8192, 16384, 32768, 65536, 131072]:
        n_tr = 8 if n_ctx <= 16384 else (4 if n_ctx <= 65536 else 3)
        wm = 2 if n_ctx <= 32768 else 1
        row_ctx = {}
        for s_name, s_fn in [
            ("gdn_c64", lambda q, k, v, g, b, m: three_pass_gdn(q, k, v, g, b, chunk_size=64)),
            ("wy_2c_c64", lambda q, k, v, g, b, m: three_pass_fcm(q, k, v, g, b, m, chunk_size=64)),
            ("schur_1c_c64", lambda q, k, v, g, b, m: three_pass_cda_schur_1c_state(q, k, v, g, b, m, chunk_size=64)),
            ("schur_1c_ckpt8_c64", lambda q, k, v, g, b, m: three_pass_cda_schur_1c_ckpt(q, k, v, g, b, m, chunk_size=64, ckpt_chunks=8)),
        ]:
            # Skip uncheckpointed WY-2C at 128K where 2C x 2C buffers exceed 80 GiB
            if n_ctx >= 131072 and s_name == "wy_2c_c64":
                row_ctx[s_name] = {"status": "OOM_expected_gt_80GiB"}
                continue
            try:
                res_c = bench_op(s_fn, 40, n_ctx, 128, 1, n_trials=n_tr, warmup=wm, do_bwd=True)
                res_c["status"] = "ok"
                row_ctx[s_name] = res_c
            except RuntimeError as exc:
                torch.cuda.empty_cache()
                row_ctx[s_name] = {"status": f"OOM: {str(exc)[:80]}"}
        long_ctx_32b[f"N={n_ctx}"] = row_ctx
        print(f"[Suite M3] LongCtx 32B (H=40, D=128) N={n_ctx}: {json.dumps(row_ctx)}", flush=True)

    # ------------------------------------------------------------------
    # Part 4: Equal-Initial-State Stateful Ping-Pong H100 CUDA Triton Decode (256 & 1024 Steps)
    # ------------------------------------------------------------------
    decode_rollouts = {}
    bv = 64
    dh = 128
    for n_steps in [256, 1024]:
        step_rec = {}
        for h_cnt in [8, 32, 40]:
            h_rec = {}
            for bsz in [1, 8, 16, 64, 128, 256]:
                bh = bsz * h_cnt
                grid = (triton.cdiv(dh, bv), bh)
                torch.manual_seed(777 + h_cnt + bsz)
                qs = torch.randn(n_steps, bh, dh, device=device, dtype=torch.bfloat16)
                ks = torch.randn(n_steps, bh, dh, device=device, dtype=torch.bfloat16)
                vs = torch.randn(n_steps, bh, dh, device=device, dtype=torch.bfloat16)
                lgs = torch.full((n_steps, bh), -0.005, device=device, dtype=torch.float32)
                bs_t = torch.full((n_steps, bh), 0.85, device=device, dtype=torch.bfloat16)
                ms_t = torch.full((n_steps, bh), 0.65, device=device, dtype=torch.bfloat16)

                # IDENTICAL non-zero BF16 initial state S_0 for BOTH GDN and CDA!
                s_init = (torch.randn(bh, dh, dh, device=device, dtype=torch.float32) * 0.05).to(torch.bfloat16)
                s_g0, s_g1 = s_init.clone(), torch.empty_like(s_init)
                s_c0, s_c1 = s_init.clone(), torch.empty_like(s_init)
                pk0 = F.normalize(torch.randn(bh, dh, device=device, dtype=torch.float32), dim=-1).to(torch.bfloat16)
                pk1 = torch.empty_like(pk0)
                og = torch.empty(bh, dh, device=device, dtype=torch.bfloat16)
                oc = torch.empty(bh, dh, device=device, dtype=torch.bfloat16)

                # Warmup
                for si in range(16):
                    gdn_fused_recurrent_decode_kernel[grid](qs[si], ks[si], vs[si], lgs[si], bs_t[si], s_g0, s_g1, og, DK=dh, DV=dh, BV=bv)
                    fcm_fused_recurrent_decode_kernel[grid](qs[si], ks[si], vs[si], lgs[si], bs_t[si], ms_t[si], pk0, s_c0, s_c1, pk1, oc, TAU_SQ=DEFAULT_TAU**2, DK=dh, DV=dh, BV=bv)
                torch.cuda.synchronize()

                g_rates, c_rates = [], []
                for rep in range(8):
                    s_g0.copy_(s_init)
                    s_c0.copy_(s_init)
                    torch.cuda.synchronize()
                    if rep % 2 == 0:
                        t0 = time.perf_counter()
                        for si in range(n_steps):
                            if si % 2 == 0:
                                gdn_fused_recurrent_decode_kernel[grid](qs[si], ks[si], vs[si], lgs[si], bs_t[si], s_g0, s_g1, og, DK=dh, DV=dh, BV=bv)
                            else:
                                gdn_fused_recurrent_decode_kernel[grid](qs[si], ks[si], vs[si], lgs[si], bs_t[si], s_g1, s_g0, og, DK=dh, DV=dh, BV=bv)
                        torch.cuda.synchronize()
                        g_rates.append((bsz * n_steps) / (time.perf_counter() - t0))

                        t0 = time.perf_counter()
                        for si in range(n_steps):
                            if si % 2 == 0:
                                fcm_fused_recurrent_decode_kernel[grid](qs[si], ks[si], vs[si], lgs[si], bs_t[si], ms_t[si], pk0, s_c0, s_c1, pk1, oc, TAU_SQ=DEFAULT_TAU**2, DK=dh, DV=dh, BV=bv)
                            else:
                                fcm_fused_recurrent_decode_kernel[grid](qs[si], ks[si], vs[si], lgs[si], bs_t[si], ms_t[si], pk1, s_c1, s_c0, pk0, oc, TAU_SQ=DEFAULT_TAU**2, DK=dh, DV=dh, BV=bv)
                        torch.cuda.synchronize()
                        c_rates.append((bsz * n_steps) / (time.perf_counter() - t0))
                    else:
                        t0 = time.perf_counter()
                        for si in range(n_steps):
                            if si % 2 == 0:
                                fcm_fused_recurrent_decode_kernel[grid](qs[si], ks[si], vs[si], lgs[si], bs_t[si], ms_t[si], pk0, s_c0, s_c1, pk1, oc, TAU_SQ=DEFAULT_TAU**2, DK=dh, DV=dh, BV=bv)
                            else:
                                fcm_fused_recurrent_decode_kernel[grid](qs[si], ks[si], vs[si], lgs[si], bs_t[si], ms_t[si], pk1, s_c1, s_c0, pk0, oc, TAU_SQ=DEFAULT_TAU**2, DK=dh, DV=dh, BV=bv)
                        torch.cuda.synchronize()
                        c_rates.append((bsz * n_steps) / (time.perf_counter() - t0))

                        t0 = time.perf_counter()
                        for si in range(n_steps):
                            if si % 2 == 0:
                                gdn_fused_recurrent_decode_kernel[grid](qs[si], ks[si], vs[si], lgs[si], bs_t[si], s_g0, s_g1, og, DK=dh, DV=dh, BV=bv)
                            else:
                                gdn_fused_recurrent_decode_kernel[grid](qs[si], ks[si], vs[si], lgs[si], bs_t[si], s_g1, s_g0, og, DK=dh, DV=dh, BV=bv)
                        torch.cuda.synchronize()
                        g_rates.append((bsz * n_steps) / (time.perf_counter() - t0))

                gm_p50 = float(np.median(g_rates))
                cm_p50 = float(np.median(c_rates))
                h_rec[f"B={bsz}"] = {
                    "gdn_p50_tok_s": round(gm_p50, 1),
                    "cda_p50_tok_s": round(cm_p50, 1),
                    "cda_pct_of_gdn": round(100.0 * cm_p50 / gm_p50, 2),
                }
                del qs, ks, vs, lgs, bs_t, ms_t, s_init, s_g0, s_g1, s_c0, s_c1
                torch.cuda.empty_cache()
            step_rec[f"H={h_cnt}"] = h_rec
            print(f"[Suite M3] Stateful Decode steps={n_steps}, H={h_cnt}: {json.dumps(h_rec)}", flush=True)
        decode_rollouts[f"steps={n_steps}"] = step_rec

    payload = {
        "suite": "M3_H100_Systems_Roofline_and_128K_Checkpointed_Schur",
        "gpu": gpu_name,
        "gpu_total_gib": total_gib,
        "torch_version": str(torch.__version__),
        "triton_version": str(triton.__version__),
        "part1_6input_vjp_audit": vjp_audit,
        "part2_4k_6input_prefill_benchmark": prefill_4k,
        "part3_32b_2k_to_128k_scaling": long_ctx_32b,
        "part4_equal_init_state_triton_decode": decode_rollouts,
    }
    out_str = json.dumps(payload, indent=2, default=str)
    out_vol = Path("/vol/results/m3_h100_roofline.json")
    out_vol.parent.mkdir(parents=True, exist_ok=True)
    out_vol.write_text(out_str, encoding="utf-8")
    vol_results.commit()
    return out_str


@app.local_entrypoint()
def main():
    raw_json = run_h100_roofline_suite.remote()
    LOCAL_OUT.parent.mkdir(parents=True, exist_ok=True)
    LOCAL_OUT.write_text(raw_json, encoding="utf-8")
    print(f"[Suite M3] Saved verified H100 roofline JSON -> {LOCAL_OUT}")
