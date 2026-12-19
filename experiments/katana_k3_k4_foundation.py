#!/usr/bin/env python3
"""UNSW Katana Suite K3 & K4 — Multi-Family 0.5B->32.8B Additive Fast-Weight Bottleneck Profiler,
Wild Consecutive-Key Collinearity Fleet Audit, and Two-Stage LoLCATs End-to-End QLoRA Hybrid
Linearization + GSM8K Mathematical Reasoning Preservation (with 95% Bootstrap CIs).

Modes:
  1. `--mode stage_downloads` : Run on `kdm` (Data Mover) to pre-stage datasets (`Salesforce/wikitext`,
       `openai/gsm8k`) and multi-family open-weight checkpoints (`0.5B`..`32.8B`) into `HF_HOME`.
  2. `--mode fleet_audit`     : Suite K3 — Audits wild pre-RoPE & post-RoPE consecutive-key collinearity
       AND computes the Exact Additive Fast-Weight Bottleneck Decomposition:
         e(GLA) = Delta_erasure + Delta_rotation + G_pigeonhole
       across layers on general web/encyclopedic tokens vs. multi-hop variable-tracking query tokens.
  3. `--mode two_stage_hybrid`: Suite K4 — Executes Stage-1 per-head attention transfer + orthogonal
       ridge calibration, evaluates Stage-1 Zero-LoRA hybrids (`3:1` and `15:1`), then executes Stage-2
       End-to-End Cross-Layer LoRA + Linear-Adapter Teacher-KL Alignment (`r=16, alpha=32`) and evaluates
       on WikiText-2 PPL, FineWeb-Edu PPL, Multi-Hop RULER-VT (`1/2/4-hop`), and 4-shot GSM8K math
       reasoning exact-match accuracy with 1,000-resample 95% bootstrap confidence intervals.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_colab_7b_32b import (
    DEFAULT_TAU,
    FastDepthwiseConv1d,
    LinearizedAttentionWrapper,
    _apply_rope,
    _summarize_sin_angles,
    atomic_save_json,
    build_natural_ruler_vt_prompts,
)


DEFAULT_FLEET_MODELS = [
    "Qwen/Qwen2.5-0.5B",
    "Qwen/Qwen3-1.7B-Base",
    "Qwen/Qwen2.5-3B",
    "Qwen/Qwen2.5-7B",
    "Qwen/Qwen3-8B-Base",
    "allenai/OLMo-2-1124-7B",
    "mistralai/Mistral-7B-v0.3",
    "Qwen/Qwen2.5-32B",
]


# ==============================================================================
# 1. Universal QK-Norm-Aware Base QKV Extractor (Supports Qwen3, OLMo-2, Qwen2.5, Mistral, Llama)
# ==============================================================================

def apply_universal_qknorm(norm_mod: Optional[nn.Module], x_4d: torch.Tensor) -> torch.Tensor:
    """Applies either per-head RMSNorm `[Dh]` (Qwen3) or full-projection RMSNorm `[H*Dh]` (OLMo-2)."""
    if norm_mod is None:
        return x_4d
    b, n, h, dh = x_4d.shape
    w = getattr(norm_mod, "weight", None)
    if w is not None and w.numel() == h * dh:
        return norm_mod(x_4d.reshape(b, n, h * dh)).view(b, n, h, dh)
    return norm_mod(x_4d)


def extract_universal_qkv(
    base_attn: nn.Module,
    hidden_states: torch.Tensor,
    pos_emb: Optional[Tuple[torch.Tensor, torch.Tensor]],
    n_heads: int,
    n_kv_heads: int,
    d_head: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    bsz, seq_len, _ = hidden_states.shape
    n_rep = n_heads // n_kv_heads
    q = base_attn.q_proj(hidden_states).view(bsz, seq_len, n_heads, d_head)
    k = base_attn.k_proj(hidden_states).view(bsz, seq_len, n_kv_heads, d_head)
    v = base_attn.v_proj(hidden_states).view(bsz, seq_len, n_kv_heads, d_head)
    q = apply_universal_qknorm(getattr(base_attn, "q_norm", None), q)
    k = apply_universal_qknorm(getattr(base_attn, "k_norm", None), k)
    q_t, k_t = _apply_rope(q.transpose(1, 2), k.transpose(1, 2), pos_emb)
    q_out = q_t.transpose(1, 2)
    k_out = k_t.transpose(1, 2)
    if n_rep > 1:
        k_out = k_out.repeat_interleave(n_rep, dim=2)
        v = v.repeat_interleave(n_rep, dim=2)
    return q_out, k_out, v


class UniversalLinearizedAttentionWrapper(LinearizedAttentionWrapper):
    """Extends `LinearizedAttentionWrapper` with universal Qwen3 + OLMo-2 QK-Norm compatibility."""

    def forward(self, hidden_states: torch.Tensor, *args, **kwargs):
        pos_emb = kwargs.get("position_embeddings", None)
        if pos_emb is None and len(args) > 0 and isinstance(args[0], tuple) and len(args[0]) == 2:
            pos_emb = args[0]
        q0, k0, v0 = extract_universal_qkv(
            self.base_attn, hidden_states, pos_emb, self.n_heads, self.n_kv_heads, self.d_head
        )
        pre_o = self.forward_pre_oproj_from_qkv(hidden_states, q0, k0, v0)
        merged = pre_o.reshape(hidden_states.shape[0], hidden_states.shape[1], self.n_heads * self.d_head).to(hidden_states.dtype)
        out = self.base_attn.o_proj(merged)
        if getattr(self, "_returns_tuple", True):
            return (out, None)
        return out


class LoRALinear(nn.Module):
    """Zero-overhead LoRA wrapper around frozen BF16 `nn.Linear` or 4-bit `Linear4bit`.
    Initialized with `lora_B = 0` so Step 0 of Stage-2 reproduces Stage-1 outputs to 0.0 bitwise error,
    while preserving full-rank `W_base^T` input Jacobians `dL/dx` across deep layers from Step 1 onward!
    """

    def __init__(self, base: nn.Module, r: int = 16, alpha: float = 32.0):
        super().__init__()
        object.__setattr__(self, "base", base)
        in_f = int(base.in_features)
        out_f = int(base.out_features)
        self.r = r
        self.scaling = alpha / float(r)
        self.lora_A = nn.Parameter(torch.empty(r, in_f, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros(out_f, r, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base(x)
        delta = F.linear(F.linear(x.float(), self.lora_A), self.lora_B) * self.scaling
        return base_out + delta.to(base_out.dtype)


# ==============================================================================
# 2. Bootstrap CIs & GSM8K 4-Shot Mathematical Reasoning Evaluator
# ==============================================================================

def bootstrap_mean_ci(binary_or_float: List[float], n_boot: int = 1000, seed: int = 2026) -> Dict[str, float]:
    arr = np.asarray(binary_or_float, dtype=np.float64)
    if arr.size == 0:
        return {"mean": 0.0, "ci95_low": 0.0, "ci95_high": 0.0, "half_width": 0.0}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    means = arr[idx].mean(axis=1)
    lo, hi = float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))
    m = float(arr.mean())
    return {
        "mean": round(m, 2),
        "ci95_low": round(lo, 2),
        "ci95_high": round(hi, 2),
        "half_width": round(0.5 * (hi - lo), 2),
    }


GSM8K_FEWSHOT_PREFIX = (
    "Solve each math word problem step by step and end with '#### <final_number>'.\n\n"
    "Question: Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in May. How many clips did Natalia sell altogether in April and May?\n"
    "Answer: Natalia sold 48 / 2 = 24 clips in May. Altogether she sold 48 + 24 = 72 clips. #### 72\n\n"
    "Question: Weng earns $12 an hour for babysitting. Yesterday, she just did 50 minutes of babysitting. How much did she earn?\n"
    "Answer: Weng earns 12 / 60 = $0.2 per minute. Working 50 minutes, she earned 0.2 * 50 = $10. #### 10\n\n"
    "Question: Betty is saving money for a new wallet which costs $100. Betty has only half of the money she needs. Her parents decided to give her $15 for that purpose, and her grandparents twice as much as her parents. How much more money does Betty need to buy the wallet?\n"
    "Answer: Betty currently has 100 / 2 = $50. Her grandparents gave her 15 * 2 = $30. In total she has 50 + 15 + 30 = $95, so she needs 100 - 95 = $5 more. #### 5\n\n"
    "Question: Julie is reading a 120-page book. Yesterday, she was able to read 12 pages and today, she read twice as many pages as yesterday. If she wants to read half of the remaining pages tomorrow, how many pages should she read?\n"
    "Answer: Today Julie read 12 * 2 = 24 pages, so she has read 12 + 24 = 36 pages. Remaining pages: 120 - 36 = 84. Half of 84 is 42. #### 42\n\n"
)


def extract_gsm8k_number(text: str) -> Optional[str]:
    if "####" in text:
        lines = text.split("####", 1)[1].strip().splitlines()
        after = lines[0] if lines else ""
        m = re.search(r"-?\d[\d,]*(?:\.\d+)?", after)
        if m:
            return m.group(0).replace(",", "")
    # Fallback: last number before next "Question:"
    clipped = text.split("Question:")[0]
    nums = re.findall(r"-?\d[\d,]*(?:\.\d+)?", clipped)
    return nums[-1].replace(",", "") if nums else None


@torch.no_grad()
def evaluate_gsm8k_4shot(
    model: nn.Module,
    tok: Any,
    gsm_test_items: List[Tuple[str, str]],
    device: torch.device,
    max_new_tokens: int = 144,
    batch_size: int = 1,
) -> Dict[str, Any]:
    """Padding-free exact greedy decoding on GSM8K (`batch_size=1` avoids left-pad state/RoPE corruption on recurrent layers!)."""
    model.eval()
    eos_id = tok.eos_token_id

    scores: List[float] = []
    for q, gold_ans in gsm_test_items:
        prompt = GSM8K_FEWSHOT_PREFIX + f"Question: {q.strip()}\nAnswer:"
        ids = tok.encode(prompt, add_special_tokens=False)
        cur = torch.tensor([ids], dtype=torch.long, device=device)
        gen_tokens: List[int] = []

        for _ in range(max_new_tokens):
            out = model(input_ids=cur, use_cache=False)
            tid = int(out.logits[0, -1, :].argmax(dim=-1).item())
            gen_tokens.append(tid)
            if eos_id is not None and tid == eos_id:
                break
            if len(gen_tokens) >= 6:
                tail_txt = tok.decode(gen_tokens[-8:])
                if "Question:" in tail_txt or ("\n" in tail_txt and "####" in tok.decode(gen_tokens)):
                    break
            cur = torch.cat([cur, torch.tensor([[tid]], dtype=torch.long, device=device)], dim=1)

        pred_txt = tok.decode(gen_tokens)
        pred_num = extract_gsm8k_number(pred_txt)
        gold_num = extract_gsm8k_number(gold_ans)
        ok = (pred_num is not None) and (gold_num is not None) and (pred_num == gold_num)
        scores.append(100.0 if ok else 0.0)

    ci = bootstrap_mean_ci(scores, n_boot=1000)
    return {"num_problems": len(scores), **ci}


# ==============================================================================
# 3. Suite K3: Stage 1 Additive Fast-Weight Bottleneck Profiler & Collinearity Audit
# ==============================================================================

def universal_collinearity_audit(model: nn.Module, input_ids: torch.Tensor, max_layers_probe: int = 16) -> Dict[str, Any]:
    layers = model.model.layers
    step = max(1, len(layers) // max_layers_probe)
    probed_indices = list(range(0, len(layers), step))[:max_layers_probe]

    cfg = model.config
    n_heads = cfg.num_attention_heads
    n_kv = getattr(cfg, "num_key_value_heads", n_heads)
    dh = getattr(cfg, "head_dim", cfg.hidden_size // n_heads)

    captured_content: Dict[int, torch.Tensor] = {}
    captured_post_rope: Dict[int, torch.Tensor] = {}
    handles = []
    for idx in probed_indices:
        attn = layers[idx].self_attn
        base = attn.base_attn if isinstance(attn, LinearizedAttentionWrapper) else attn

        def _make_hk(i: int, b_mod: nn.Module):
            def _hk(_mod, args, kwargs, _out):
                h_in = args[0] if len(args) > 0 else kwargs.get("hidden_states")
                pos_emb = kwargs.get("position_embeddings", None)
                bsz, slen, _ = h_in.shape
                with torch.no_grad():
                    k_c = b_mod.k_proj(h_in).view(bsz, slen, n_kv, dh)
                    k_c = apply_universal_qknorm(getattr(b_mod, "k_norm", None), k_c)
                    captured_content[i] = k_c.detach().cpu()
                    _, k_rot = _apply_rope(k_c.transpose(1, 2), k_c.transpose(1, 2), pos_emb)
                    captured_post_rope[i] = k_rot.transpose(1, 2).detach().cpu()
            return _hk

        handles.append(attn.register_forward_hook(_make_hk(idx, base), with_kwargs=True))

    with torch.no_grad():
        _ = model(input_ids, use_cache=False)
    for h in handles:
        h.remove()

    reports: Dict[str, Any] = {}
    for label, store in [("content_keys_pre_rope", captured_content), ("post_rope_keys", captured_post_rope)]:
        s_list: List[np.ndarray] = []
        danger = 0
        fcm_max = 0.0
        for _, k_ten in store.items():
            kh = k_ten.float().permute(0, 2, 1, 3)
            k_hat = F.normalize(kh, p=2, dim=-1, eps=1e-12)
            cos_th = (k_hat[:, :, 1:, :] * k_hat[:, :, :-1, :]).sum(dim=-1).clamp(-1.0, 1.0).abs()
            sin_th = torch.sqrt(torch.clamp(1.0 - cos_th * cos_th, min=0.0))
            sin_np = sin_th.numpy().reshape(-1)
            s_list.append(sin_np)
            min_sin = float(sin_np.min())
            if min_sin < (2.0**-7):
                danger += 1
            fcm_max = max(fcm_max, 1.0 / math.sqrt(DEFAULT_TAU**2 + min_sin**2))
        all_s = np.concatenate(s_list) if s_list else np.array([1.0])
        reports[label] = _summarize_sin_angles(all_s, danger, fcm_max, len(probed_indices))

    has_qknorm = hasattr(layers[0].self_attn, "k_norm") and getattr(layers[0].self_attn, "k_norm") is not None
    return {
        "has_qk_norm": bool(has_qknorm),
        "content_keys_pre_rope": reports["content_keys_pre_rope"],
        "post_rope_keys": reports["post_rope_keys"],
    }


def profile_additive_fastweight_bottleneck(
    model: nn.Module,
    packed_calib: List[Tuple[torch.Tensor, torch.Tensor, bool]],  # (ids [1,L], weights [1,L], is_ruler)
    device: torch.device,
    steps: int = 120,
    lr: float = 4e-3,
    num_probed_layers: int = 8,
) -> Dict[str, Any]:
    """Stage 1 Additive Fast-Weight Bottleneck Profiler:
       e(GLA) = Delta_erasure + Delta_rotation + G_pigeonhole
    Evaluated separately on general web tokens vs. multi-hop RULER-VT query readout positions!
    """
    layers = model.model.layers
    n_layers = len(layers)
    probed = sorted(list({min(n_layers - 1, int(round(i * (n_layers - 1) / max(1, num_probed_layers - 1)))) for i in range(num_probed_layers)}))

    cfg = model.config
    d_model = cfg.hidden_size
    n_heads = cfg.num_attention_heads
    n_kv = getattr(cfg, "num_key_value_heads", n_heads)
    d_head = getattr(cfg, "head_dim", d_model // n_heads)

    n_calib = len(packed_calib)
    calib_len = packed_calib[0][0].shape[1]
    all_ids = torch.cat([x[0] for x in packed_calib], dim=0).to(device)  # [M, L]
    w_all = torch.cat([x[1] for x in packed_calib], dim=0).to(device)
    is_ruler_mask = torch.tensor([x[2] for x in packed_calib], dtype=torch.bool, device=device)

    in_cache: Dict[int, torch.Tensor] = {}
    pre_o_cache: Dict[int, torch.Tensor] = {}
    pos_emb_holder: List[Tuple[torch.Tensor, torch.Tensor]] = []
    hooks = []

    for li in probed:
        def _mk_in(idx: int):
            def _fn(_m, args, kwargs):
                h_in = args[0] if len(args) > 0 else kwargs.get("hidden_states")
                in_cache[idx] = h_in.detach()
                if len(pos_emb_holder) == 0:
                    pe = kwargs.get("position_embeddings", None)
                    if pe is not None:
                        bsz_c = h_in.shape[0]
                        pos_emb_holder.append((pe[0].detach().expand(bsz_c, -1, -1).contiguous(), pe[1].detach().expand(bsz_c, -1, -1).contiguous()))
            return _fn

        def _mk_out(idx: int):
            def _fn(_m, args):
                pre_o_cache[idx] = args[0].detach()
            return _fn

        hooks.append(layers[li].self_attn.register_forward_pre_hook(_mk_in(li), with_kwargs=True))
        hooks.append(layers[li].self_attn.o_proj.register_forward_pre_hook(_mk_out(li)))

    with torch.no_grad():
        _ = model(all_ids, use_cache=False)
    for h in hooks:
        h.remove()

    shared_pe = pos_emb_holder[0] if pos_emb_holder else None
    layer_records = []
    agg_all = {"gla": [], "gdn": [], "fcm": []}
    agg_ptr = {"gla": [], "gdn": [], "fcm": []}

    for li in probed:
        h_all = in_cache[li]
        targ = pre_o_cache[li].view(n_calib, calib_len, n_heads, d_head).float()
        q0, k0, v0 = extract_universal_qkv(layers[li].self_attn, h_all, shared_pe, n_heads, n_kv, d_head)

        errs_all: Dict[str, float] = {}
        errs_ptr: Dict[str, float] = {}
        for kind in ["gla", "gdn", "fcm"]:
            torch.manual_seed(2026 + li)
            wrap = UniversalLinearizedAttentionWrapper(
                layers[li].self_attn, kind=kind, d_model=d_model, n_heads=n_heads, n_kv_heads=n_kv, d_head=d_head, chunk_size=32
            ).to(device)
            params = [p for p in wrap.parameters() if p.requires_grad]
            opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.1)
            bsz_s = min(8, n_calib)
            g_rng = torch.Generator(device=device)
            g_rng.manual_seed(2026 + li)

            for _ in range(steps):
                idx_b = torch.randperm(n_calib, generator=g_rng, device=device)[:bsz_s]
                pred_b = wrap.forward_pre_oproj_from_qkv(h_all[idx_b], q0[idx_b], k0[idx_b], v0[idx_b])
                tb = targ[idx_b]
                wb = w_all[idx_b].unsqueeze(-1).unsqueeze(-1)
                sq = (pred_b - tb).pow(2).mean(dim=-1, keepdim=True)
                en = tb.pow(2).mean(dim=-1, keepdim=True).clamp(min=1e-4)
                loss = ((sq / en) * wb).mean()
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                sched.step()

            with torch.no_grad():
                pred_f = wrap.forward_pre_oproj_from_qkv(h_all, q0, k0, v0)
                wf = w_all.unsqueeze(-1).unsqueeze(-1)
                num = (pred_f * targ * wf).sum(dim=(0, 1), keepdim=True)
                den = (pred_f.pow(2) * wf).sum(dim=(0, 1), keepdim=True) + 1e-5
                wrap.out_scale.mul_(torch.clamp(num / den, min=0.0, max=4.0))
                pred_f = wrap.forward_pre_oproj_from_qkv(h_all, q0, k0, v0)

                # General web tokens normalized MSE
                gen_m = ~is_ruler_mask
                e_gen = float(((pred_f[gen_m] - targ[gen_m]).pow(2).sum() / (targ[gen_m].pow(2).sum() + 1e-6)).item())
                # Multi-hop pointer readout tokens (final 8 tokens of RULER sequences) normalized MSE
                p_pred, p_targ = pred_f[is_ruler_mask][:, -8:, :, :], targ[is_ruler_mask][:, -8:, :, :]
                e_ptr = float(((p_pred - p_targ).pow(2).sum() / (p_targ.pow(2).sum() + 1e-6)).item())
                errs_all[kind] = e_gen
                errs_ptr[kind] = e_ptr
                agg_all[kind].append(e_gen)
                agg_ptr[kind].append(e_ptr)
            del wrap

        layer_records.append({
            "layer": li,
            "general_nmse": {k: round(v, 5) for k, v in errs_all.items()},
            "pointer_query_nmse": {k: round(v, 5) for k, v in errs_ptr.items()},
            "pointer_delta_erasure": round(max(0.0, errs_ptr["gla"] - errs_ptr["gdn"]), 5),
            "pointer_delta_rotation": round(max(0.0, errs_ptr["gdn"] - errs_ptr["fcm"]), 5),
            "pointer_pigeonhole_floor": round(errs_ptr["fcm"], 5),
        })

    def _summarize_decomp(d: Dict[str, List[float]]) -> Dict[str, float]:
        eg, ed, ef = float(np.mean(d["gla"])), float(np.mean(d["gdn"])), float(np.mean(d["fcm"]))
        d_erase = max(0.0, eg - ed)
        d_rot = max(0.0, ed - ef)
        tot_recov = max(1e-8, d_erase + d_rot)
        return {
            "nmse_gla": round(eg, 5),
            "nmse_gdn": round(ed, 5),
            "nmse_fcm": round(ef, 5),
            "delta_erasure": round(d_erase, 5),
            "delta_rotation": round(d_rot, 5),
            "pigeonhole_floor": round(ef, 5),
            "rotation_share_of_recovered_gap_pct": round(100.0 * d_rot / tot_recov, 2),
            "rel_reduction_over_gdn_pct": round(100.0 * (ed - ef) / max(ed, 1e-8), 2),
        }

    return {
        "probed_layers": probed,
        "general_tokens_summary": _summarize_decomp(agg_all),
        "multihop_pointer_tokens_summary": _summarize_decomp(agg_ptr),
        "per_layer": layer_records,
    }


# ==============================================================================
# 4. Suite K4: Two-Stage LoLCATs Hybrid Conversion (Stage 1 + Stage 2 End-to-End QLoRA + GSM8K)
# ==============================================================================

@torch.no_grad()
def evaluate_full_suite(
    model: nn.Module,
    tok: Any,
    wiki_eval_ids: List[torch.Tensor],
    fineweb_eval_ids: List[torch.Tensor],
    ruler_eval_batches: Dict[str, List[Tuple[torch.Tensor, int, List[int]]]],
    gsm_test_items: List[Tuple[str, str]],
    device: torch.device,
    eval_gsm8k: bool = True,
) -> Dict[str, Any]:
    model.eval()

    def _ppl_on(chunks: List[torch.Tensor]) -> float:
        if not chunks:
            return -1.0
        nll, ntok = 0.0, 0
        for start in range(0, len(chunks), 4):
            sub = chunks[start : start + 4]
            ids = torch.cat(sub, dim=0).to(device)
            logits = model(ids, use_cache=False).logits[:, :-1, :].float()
            tgts = ids[:, 1:]
            nll += float(F.cross_entropy(logits.reshape(-1, logits.shape[-1]), tgts.reshape(-1), reduction="sum").item())
            ntok += int(tgts.numel())
        return round(math.exp(min(nll / max(ntok, 1), 15.0)), 3)

    wiki_ppl = _ppl_on(wiki_eval_ids)
    fw_ppl = _ppl_on(fineweb_eval_ids)

    ruler_out: Dict[str, Any] = {}
    for tag, items in ruler_eval_batches.items():
        hits: List[float] = []
        by_len: Dict[int, List[Tuple[torch.Tensor, int, List[int]]]] = {}
        for it in items:
            by_len.setdefault(int(it[0].shape[1]), []).append(it)
        for _, grp in by_len.items():
            for s in range(0, len(grp), 8):
                sub = grp[s : s + 8]
                pb = torch.cat([x[0] for x in sub], dim=0).to(device)
                ll = model(pb, use_cache=False).logits[:, -1, :].float()
                for bi, (_, gid, cands) in enumerate(sub):
                    ct = torch.tensor(cands, device=ll.device, dtype=torch.long)
                    pred = int(ct[ll[bi][ct].argmax()].item())
                    hits.append(100.0 if pred == gid else 0.0)
        ruler_out[tag] = bootstrap_mean_ci(hits, n_boot=1000)

    res: Dict[str, Any] = {
        "wikitext2_ppl": wiki_ppl,
        "fineweb_edu_ppl": fw_ppl,
        "ruler_vt": ruler_out,
    }
    if eval_gsm8k and gsm_test_items:
        res["gsm8k_4shot"] = evaluate_gsm8k_4shot(model, tok, gsm_test_items, device, max_new_tokens=160, batch_size=8)
    return res


def load_foundation_model(model_id: str, vram_gb: float) -> Tuple[nn.Module, Any, bool]:
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    is_30b = any(t in model_id.lower() for t in ["30b", "32b", "34b", "70b"])
    load_4bit = is_30b and (vram_gb < 72.0)
    if load_4bit:
        bnb = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
        model = AutoModelForCausalLM.from_pretrained(
            model_id, quantization_config=bnb, device_map={"": 0}, dtype=torch.bfloat16, trust_remote_code=True, use_kernels=False
        )
    else:
        model = AutoModelForCausalLM.from_pretrained(
            model_id, dtype=torch.bfloat16, device_map={"": 0}, trust_remote_code=True, use_kernels=False
        )
    for p in model.parameters():
        p.requires_grad_(False)
    model.eval()
    return model, tok, load_4bit


def run_two_stage_hybrid(args: argparse.Namespace) -> int:
    from datasets import load_dataset

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
    vram_gb = (torch.cuda.get_device_properties(0).total_memory / (1024**3)) if device.type == "cuda" else 0.0
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else str(device)

    print("=" * 80, flush=True)
    print(f" [Katana K4 Two-Stage Hybrid] Model={args.model} | GPU={gpu_name} ({vram_gb:.1f} GiB)", flush=True)
    print("=" * 80, flush=True)

    model, tok, used_4bit = load_foundation_model(args.model, vram_gb)
    cfg = model.config
    layers = model.model.layers
    n_layers = len(layers)
    d_model = cfg.hidden_size
    n_heads = cfg.num_attention_heads
    n_kv = getattr(cfg, "num_key_value_heads", n_heads)
    d_head = getattr(cfg, "head_dim", d_model // n_heads)

    ds_wiki = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1")
    ds_gsm = load_dataset("openai/gsm8k", "main")

    train_txt = "\n".join([t for t in ds_wiki["train"]["text"][:3000] if len(t.strip()) > 40])
    val_txt = "\n".join([t for t in ds_wiki["validation"]["text"][:900] if len(t.strip()) > 40])
    code_burst = "\n" + ("    " * 24 + "x_0 = x_0\n") * 12
    wiki_train_toks = tok(code_burst + "\n" + train_txt, return_tensors="pt").input_ids[0]
    wiki_val_toks = tok(val_txt, return_tensors="pt").input_ids[0]

    eval_len = 512
    wiki_eval_ids = [wiki_val_toks[i * eval_len : (i + 1) * eval_len].unsqueeze(0) for i in range(min(16, len(wiki_val_toks) // eval_len))]

    fineweb_eval_ids: List[torch.Tensor] = []
    if args.fineweb_val_bin and Path(args.fineweb_val_bin).is_file():
        fw_mm = np.memmap(args.fineweb_val_bin, dtype=np.uint16, mode="r")
        import tiktoken
        gpt2_enc = tiktoken.get_encoding("gpt2")
        fw_text = gpt2_enc.decode([int(x) for x in fw_mm[:25000] if int(x) < 50257])
        fw_ids = tok(fw_text, return_tensors="pt").input_ids[0]
        fineweb_eval_ids = [fw_ids[i * eval_len : (i + 1) * eval_len].unsqueeze(0) for i in range(min(16, len(fw_ids) // eval_len))]

    rng = np.random.default_rng(2026)
    ruler_eval_batches: Dict[str, List[Tuple[torch.Tensor, int, List[int]]]] = {}
    for hop in [1, 2, 4]:
        prompts, c_ids = build_natural_ruler_vt_prompts(rng, tok, num_samples=64, num_hops=hop, num_distractors=10)
        ruler_eval_batches[f"{hop}hop"] = [
            (tok(p, return_tensors="pt").input_ids, tok.encode(a, add_special_tokens=False)[0], c_ids)
            for p, a in prompts
        ]

    gsm_test_items = [(ex["question"], ex["answer"]) for ex in list(ds_gsm["test"])[: args.gsm8k_samples]]

    # 1. Wild Collinearity Audit & Full Softmax (0:1) Teacher Baseline
    probe_ids = torch.cat([wiki_train_toks[i * 256 : (i + 1) * 256].unsqueeze(0) for i in range(4)], dim=0).to(device)
    collin = universal_collinearity_audit(model, probe_ids)
    print("  [Collinearity Post-RoPE]:", json.dumps(collin["post_rope_keys"]), flush=True)

    teacher_metrics = evaluate_full_suite(
        model, tok, wiki_eval_ids, fineweb_eval_ids, ruler_eval_batches, gsm_test_items, device, eval_gsm8k=True
    )
    teacher_metrics["cache_64k_B1_gib"] = round((n_layers * (2 * 65536 * n_kv * d_head * 2)) / (1024**3), 4)
    print(f"  [Teacher 0:1] WikiPPL={teacher_metrics['wikitext2_ppl']} | GSM8K={teacher_metrics['gsm8k_4shot']['mean']}% | RULER 4h={teacher_metrics['ruler_vt']['4hop']['mean']}%", flush=True)

    # 2. Build Calibration & Stage-2 End-to-End Teacher-KL Dataset (Phase-A Top-64 Teacher Log-Probs Cached Once!)
    s1_len = 256
    s1_wiki = [wiki_train_toks[i * s1_len : (i + 1) * s1_len].unsqueeze(0) for i in range(20)]
    r_tr_p, _ = build_natural_ruler_vt_prompts(rng, tok, num_samples=20, num_hops=4, num_distractors=9)
    s1_ruler = [tok(p + a, return_tensors="pt").input_ids for p, a in r_tr_p]

    packed_s1: List[Tuple[torch.Tensor, torch.Tensor]] = []
    eos_fill = int(tok.eos_token_id if tok.eos_token_id is not None else 0)
    for cid in s1_wiki:
        packed_s1.append((cid, torch.ones((1, s1_len), dtype=torch.float32)))
    for rid in s1_ruler:
        rt = rid[:, -s1_len:]
        rl = rt.shape[1]
        w = torch.zeros((1, s1_len), dtype=torch.float32)
        if rl < s1_len:
            # RIGHT-pad so causal prefix `0..rl-1` never sees synthetic pad tokens!
            pad_t = torch.full((1, s1_len - rl), eos_fill, dtype=rt.dtype)
            rt = torch.cat([rt, pad_t], dim=1)
            w[:, :rl] = 1.0
        else:
            w[:, :] = 1.0
        w[:, max(0, rl - 8) : rl] = 6.0
        packed_s1.append((rt, w))

    # Stage-2 End-to-End sequences (RIGHT-padded WikiText + Multi-Hop RULER + GSM8K train CoT!)
    s2_len = 384
    s2_seqs: List[torch.Tensor] = []
    s2_loss_weights: List[torch.Tensor] = []
    for i in range(min(96, len(wiki_train_toks) // s2_len)):
        s2_seqs.append(wiki_train_toks[i * s2_len : (i + 1) * s2_len].unsqueeze(0))
        s2_loss_weights.append(torch.ones((1, s2_len - 1), dtype=torch.float32))
    for hop_tr in [1, 2, 3, 4]:
        rp2, _ = build_natural_ruler_vt_prompts(rng, tok, num_samples=20, num_hops=hop_tr, num_distractors=10)
        for p, a in rp2:
            ids = tok(p + a, return_tensors="pt").input_ids[:, -s2_len:]
            L = ids.shape[1]
            w = torch.zeros((1, s2_len - 1), dtype=torch.float32)
            if L < s2_len:
                pad_t = torch.full((1, s2_len - L), eos_fill, dtype=ids.dtype)
                ids = torch.cat([ids, pad_t], dim=1)
            valid_pred = max(1, min(L - 1, s2_len - 1))
            w[:, :valid_pred] = 1.0
            w[:, max(0, valid_pred - 4) : valid_pred] = 8.0  # Strong weight on exact multi-hop answer token!
            s2_seqs.append(ids)
            s2_loss_weights.append(w)
    for ex in list(ds_gsm["train"])[:48]:
        txt = GSM8K_FEWSHOT_PREFIX.splitlines()[0] + f"\nQuestion: {ex['question'].strip()}\nAnswer: {ex['answer'].strip()}"
        ids = tok(txt, return_tensors="pt").input_ids[:, -s2_len:]
        L = ids.shape[1]
        w = torch.zeros((1, s2_len - 1), dtype=torch.float32)
        if L < s2_len:
            pad_t = torch.full((1, s2_len - L), eos_fill, dtype=ids.dtype)
            ids = torch.cat([ids, pad_t], dim=1)
        valid_pred = max(1, min(L - 1, s2_len - 1))
        w[:, :valid_pred] = 1.5
        s2_seqs.append(ids)
        s2_loss_weights.append(w)

    s2_ids_cpu = torch.cat(s2_seqs, dim=0)         # [M2, s2_len]
    s2_w_cpu = torch.cat(s2_loss_weights, dim=0)   # [M2, s2_len - 1]
    n_s2 = s2_ids_cpu.shape[0]

    # Phase A: Cache frozen Teacher Top-64 logits/indices on CPU (~55 MiB total!) so zero duplicate 32B model needed!
    topk_k = 64
    teacher_topk_idx = torch.empty((n_s2, s2_len - 1, topk_k), dtype=torch.int32)
    teacher_topk_logp = torch.empty((n_s2, s2_len - 1, topk_k), dtype=torch.float16)
    print(f"  [Phase A] Caching frozen teacher Top-{topk_k} log-probs across {n_s2} Stage-2 sequences (L={s2_len})...", flush=True)
    with torch.no_grad():
        for s in range(0, n_s2, 8):
            e = min(n_s2, s + 8)
            logits_t = model(s2_ids_cpu[s:e].to(device), use_cache=False).logits[:, :-1, :].float()
            logp_t = F.log_softmax(logits_t, dim=-1)
            vals, idxs = torch.topk(logp_t, k=topk_k, dim=-1)
            teacher_topk_idx[s:e] = idxs.to(torch.int32).cpu()
            teacher_topk_logp[s:e] = vals.to(torch.float16).cpu()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # Probe return tuple convention & cache Stage-1 per-layer teacher activations
    ret_tuple = [True]
    hp = layers[0].self_attn.register_forward_hook(lambda _m, _i, o: ret_tuple.__setitem__(0, isinstance(o, tuple)))
    with torch.no_grad():
        _ = model(packed_s1[0][0][:, :16].to(device), use_cache=False)
    hp.remove()

    n_s1 = len(packed_s1)
    s1_w_gpu = torch.cat([w for _, w in packed_s1], dim=0).to(device)
    layer_in_cache: List[List[torch.Tensor]] = [[] for _ in range(n_layers)]
    layer_pre_o_cache: List[List[torch.Tensor]] = [[] for _ in range(n_layers)]
    pe_cos, pe_sin = [], []
    hooks = []
    for li in range(n_layers):
        def _mk_in(i: int):
            def _fn(_m, args, kwargs):
                hin = args[0] if len(args) > 0 else kwargs.get("hidden_states")
                layer_in_cache[i].append(hin.detach().cpu())
                if i == 0 and kwargs.get("position_embeddings") is not None:
                    pe = kwargs["position_embeddings"]
                    b_c = hin.shape[0]
                    pe_cos.append(pe[0].detach().expand(b_c, -1, -1).contiguous().cpu())
                    pe_sin.append(pe[1].detach().expand(b_c, -1, -1).contiguous().cpu())
            return _fn

        def _mk_op(i: int):
            def _fn(_m, args):
                layer_pre_o_cache[i].append(args[0].detach().cpu())
            return _fn

        hooks.append(layers[li].self_attn.register_forward_pre_hook(_mk_in(li), with_kwargs=True))
        hooks.append(layers[li].self_attn.o_proj.register_forward_pre_hook(_mk_op(li)))

    all_s1_ids = [x[0] for x in packed_s1]
    with torch.no_grad():
        for s in range(0, n_s1, 8):
            _ = model(torch.cat(all_s1_ids[s : s + 8], dim=0).to(device), use_cache=False)
    for h in hooks:
        h.remove()
    shared_pe_s1 = (torch.cat(pe_cos, dim=0).to(device), torch.cat(pe_sin, dim=0).to(device)) if pe_cos else None

    orig_attns = [layers[i].self_attn for i in range(n_layers)]
    orig_qprojs = [layers[i].self_attn.q_proj for i in range(n_layers)]
    orig_kprojs = [layers[i].self_attn.k_proj for i in range(n_layers)]
    orig_vprojs = [layers[i].self_attn.v_proj for i in range(n_layers)]
    orig_oprojs = [layers[i].self_attn.o_proj for i in range(n_layers)]
    orig_downs = [layers[i].mlp.down_proj for i in range(n_layers)]

    schedules = [
        ("3_to_1", lambda i, L: (i % 4 == 3)),
        ("15_to_1", lambda i, L: (i % 16 == 15) or (L < 16 and i == L - 1)),
    ]
    keep_in_both = lambda i, L: (i % 4 == 3) and ((i % 16 == 15) or (L < 16 and i == L - 1))

    report: Dict[str, Any] = {
        "model_id": args.model,
        "gpu": gpu_name,
        "vram_gib": round(vram_gb, 2),
        "quantized_4bit": used_4bit,
        "num_layers": n_layers,
        "hidden_size": d_model,
        "num_attention_heads": n_heads,
        "num_key_value_heads": n_kv,
        "collinearity_audit": collin,
        "teacher_full_softmax_0_to_1": teacher_metrics,
        "stage1_zero_lora": {"3_to_1": {}, "15_to_1": {}},
        "stage2_end_to_end_qlora": {"3_to_1": {}, "15_to_1": {}},
        "status": "running",
    }
    atomic_save_json(args.out, report)

    active_kinds = [k.strip() for k in args.kinds.split(",") if k.strip()]

    for kind in active_kinds:
        # ---- STAGE 1: Per-Head Layerwise Attention Transfer ----
        t_s1 = time.perf_counter()
        s1_state_dicts: Dict[int, Dict[str, torch.Tensor]] = {}
        for li in range(n_layers):
            if keep_in_both(li, n_layers):
                continue
            wrap = UniversalLinearizedAttentionWrapper(
                orig_attns[li], kind=kind, d_model=d_model, n_heads=n_heads, n_kv_heads=n_kv, d_head=d_head, chunk_size=32
            ).to(device)
            wrap._returns_tuple = ret_tuple[0]

            h_all = torch.cat(layer_in_cache[li], dim=0).to(device)
            t_all = torch.cat(layer_pre_o_cache[li], dim=0).to(device).view(n_s1, s1_len, n_heads, d_head).float()
            with torch.no_grad():
                q0, k0, v0 = extract_universal_qkv(orig_attns[li], h_all, shared_pe_s1, n_heads, n_kv, d_head)

            params = [p for p in wrap.parameters() if p.requires_grad]
            opt = torch.optim.AdamW(params, lr=4e-3, weight_decay=0.0)
            sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.stage1_steps, eta_min=4e-4)
            gr = torch.Generator(device=device)
            gr.manual_seed(2026 + li)
            bsz1 = min(8, n_s1)

            for _ in range(args.stage1_steps):
                ib = torch.randperm(n_s1, generator=gr, device=device)[:bsz1]
                pb = wrap.forward_pre_oproj_from_qkv(h_all[ib], q0[ib], k0[ib], v0[ib])
                tb = t_all[ib]
                wb = s1_w_gpu[ib].unsqueeze(-1).unsqueeze(-1)
                sq = (pb - tb).pow(2).mean(dim=-1, keepdim=True)
                en = tb.pow(2).mean(dim=-1, keepdim=True).clamp(min=1e-4)
                cos_l = ((1.0 - F.cosine_similarity(pb, tb, dim=-1, eps=1e-6)).unsqueeze(-1) * wb).mean()
                loss = ((sq / en) * wb).mean() + 0.25 * cos_l
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                sch.step()

            with torch.no_grad():
                num = torch.zeros((1, 1, n_heads, d_head), dtype=torch.float32, device=device)
                den = torch.full((1, 1, n_heads, d_head), 1e-5, dtype=torch.float32, device=device)
                for s in range(0, n_s1, bsz1):
                    e = min(n_s1, s + bsz1)
                    ps = wrap.forward_pre_oproj_from_qkv(h_all[s:e], q0[s:e], k0[s:e], v0[s:e])
                    ws = s1_w_gpu[s:e].unsqueeze(-1).unsqueeze(-1)
                    num = num + (ps * t_all[s:e] * ws).sum(dim=(0, 1), keepdim=True)
                    den = den + (ps.pow(2) * ws).sum(dim=(0, 1), keepdim=True)
                wrap.out_scale.mul_(torch.clamp(num / den, min=0.0, max=4.0))

            s1_state_dicts[li] = {k: v.detach().cpu().clone() for k, v in wrap.state_dict().items()}
            del wrap, h_all, t_all, q0, k0, v0
        if device.type == "cuda":
            torch.cuda.empty_cache()
        print(f"  [{kind.upper()}] Stage-1 distilled {len(s1_state_dicts)} layers in {time.perf_counter() - t_s1:.1f}s.", flush=True)

        # ---- Evaluate Stage-1 & Run Stage-2 End-to-End Cross-Layer LoRA per Hybrid Schedule ----
        for sched_name, keep_full_fn in schedules:
            # Instantiate fresh wrappers from Stage-1 state dicts
            active_wrappers: List[UniversalLinearizedAttentionWrapper] = []
            for li in range(n_layers):
                orig_attns[li].q_proj = orig_qprojs[li]
                orig_attns[li].k_proj = orig_kprojs[li]
                orig_attns[li].v_proj = orig_vprojs[li]
                orig_attns[li].o_proj = orig_oprojs[li]
                layers[li].mlp.down_proj = orig_downs[li]
                if keep_full_fn(li, n_layers):
                    layers[li].self_attn = orig_attns[li]
                else:
                    w_mod = UniversalLinearizedAttentionWrapper(
                        orig_attns[li], kind=kind, d_model=d_model, n_heads=n_heads, n_kv_heads=n_kv, d_head=d_head, chunk_size=32
                    ).to(device)
                    w_mod._returns_tuple = ret_tuple[0]
                    w_mod.load_state_dict(s1_state_dicts[li])
                    layers[li].self_attn = w_mod
                    active_wrappers.append(w_mod)

            n_full = sum(1 for i in range(n_layers) if keep_full_fn(i, n_layers))
            n_lin = n_layers - n_full
            cache_gib = round(
                (n_full * (2 * 65536 * n_kv * d_head * 2) + n_lin * (n_heads * d_head * (d_head + (1 if kind == "fcm" else 0)) * 2))
                / (1024**3),
                4,
            )

            s1_ev = evaluate_full_suite(
                model, tok, wiki_eval_ids, fineweb_eval_ids, ruler_eval_batches, gsm_test_items, device, eval_gsm8k=False
            )
            s1_ev["full_attn_layers"] = n_full
            s1_ev["linear_layers"] = n_lin
            s1_ev["cache_64k_B1_gib"] = cache_gib
            report["stage1_zero_lora"][sched_name][kind] = s1_ev
            atomic_save_json(args.out, report)
            print(f"  [Stage-1 {sched_name} | {kind.upper()}] WikiPPL={s1_ev['wikitext2_ppl']} | RULER 4h={s1_ev['ruler_vt']['4hop']['mean']}%", flush=True)

            # ---- STAGE 2: LoLCATs End-to-End Cross-Layer LoRA Teacher-KL Alignment ----
            if args.stage2_steps > 0:
                t_s2 = time.perf_counter()
                # Freeze Stage-1 ridge-calibrated out_scale; gently co-adapt gate projections while training QKVO+MLP LoRAs!
                for wm in active_wrappers:
                    for pname, p in wm.named_parameters():
                        p.requires_grad_(False)

                lora_mods: List[LoRALinear] = []
                for li in range(n_layers):
                    lo_q = LoRALinear(orig_qprojs[li], r=16, alpha=32.0).to(device)
                    lo_k = LoRALinear(orig_kprojs[li], r=16, alpha=32.0).to(device)
                    lo_v = LoRALinear(orig_vprojs[li], r=16, alpha=32.0).to(device)
                    lo_o = LoRALinear(orig_oprojs[li], r=16, alpha=32.0).to(device)
                    lo_d = LoRALinear(orig_downs[li], r=16, alpha=32.0).to(device)
                    orig_attns[li].q_proj = lo_q
                    orig_attns[li].k_proj = lo_k
                    orig_attns[li].v_proj = lo_v
                    orig_attns[li].o_proj = lo_o
                    layers[li].mlp.down_proj = lo_d
                    lora_mods.extend([lo_q, lo_k, lo_v, lo_o, lo_d])

                lora_params: List[nn.Parameter] = []
                for lm in lora_mods:
                    for p in lm.parameters():
                        p.requires_grad_(True)
                        lora_params.append(p)

                gate_params: List[nn.Parameter] = []
                for wm in active_wrappers:
                    for pname, p in wm.named_parameters():
                        if "out_scale" not in pname:
                            p.requires_grad_(True)
                            gate_params.append(p)

                trainable_s2 = lora_params + gate_params
                need_ckpt = (n_layers >= 48) or (vram_gb < 55.0)
                if need_ckpt and hasattr(model, "gradient_checkpointing_enable"):
                    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
                if need_ckpt and hasattr(model, "enable_input_require_grads"):
                    model.enable_input_require_grads()

                base_lr2 = min(args.stage2_lr, 8e-5)
                opt2 = torch.optim.AdamW(
                    [
                        {"params": lora_params, "lr": base_lr2},
                        {"params": gate_params, "lr": base_lr2 * 0.25},
                    ],
                    betas=(0.9, 0.95),
                    weight_decay=0.0,
                )
                warmup2 = max(15, int(0.12 * args.stage2_steps))
                gr2 = torch.Generator()
                gr2.manual_seed(7777)
                micro2 = 2 if n_layers >= 48 else 4
                accum2 = 2 if n_layers >= 48 else 1

                model.train()
                for st2 in range(1, args.stage2_steps + 1):
                    if st2 <= warmup2:
                        lr_mult = float(st2) / float(warmup2)
                    else:
                        prog2 = float(st2 - warmup2) / float(max(1, args.stage2_steps - warmup2))
                        lr_mult = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog2))
                    opt2.param_groups[0]["lr"] = base_lr2 * lr_mult
                    opt2.param_groups[1]["lr"] = (base_lr2 * 0.25) * lr_mult

                    opt2.zero_grad(set_to_none=True)
                    step_l2 = 0.0
                    for _ in range(accum2):
                        ib2 = torch.randperm(n_s2, generator=gr2)[:micro2]
                        inp2 = s2_ids_cpu[ib2].to(device)
                        w2 = s2_w_cpu[ib2].to(device)  # [B, L-1]
                        t_idx = teacher_topk_idx[ib2].to(device=device, dtype=torch.long)
                        t_lp = teacher_topk_logp[ib2].to(device=device, dtype=torch.float32)

                        logits_s = model(inp2, use_cache=False).logits[:, :-1, :].float()
                        # Exact renormalized Top-64 Teacher-Student KL (0.0 at teacher logits!) + Full-Vocab CE
                        p_t_top = F.softmax(t_lp, dim=-1)
                        logp_t_top = F.log_softmax(t_lp, dim=-1)
                        logp_s_top = F.log_softmax(torch.gather(logits_s, dim=-1, index=t_idx), dim=-1)
                        kl_tok = (p_t_top * (logp_t_top - logp_s_top)).sum(dim=-1)  # [B, L-1] >= 0

                        logp_s_full = F.log_softmax(logits_s, dim=-1)
                        ce_tok = F.nll_loss(
                            logp_s_full.reshape(-1, logp_s_full.shape[-1]), inp2[:, 1:].reshape(-1), reduction="none"
                        ).view_as(w2)
                        loss2 = (((0.65 * kl_tok + 0.35 * ce_tok) * w2).sum() / (w2.sum() + 1e-6)) / accum2
                        loss2.backward()
                        step_l2 += float(loss2.detach().item())

                    torch.nn.utils.clip_grad_norm_(trainable_s2, 1.0)
                    opt2.step()
                    if st2 in (1, 50, 100, 150, args.stage2_steps):
                        print(f"    [Stage-2 {sched_name} | {kind.upper()} step {st2}/{args.stage2_steps}] loss={step_l2:.4f}", flush=True)

                if need_ckpt and hasattr(model, "gradient_checkpointing_disable"):
                    model.gradient_checkpointing_disable()
                model.eval()

                s2_ev = evaluate_full_suite(
                    model, tok, wiki_eval_ids, fineweb_eval_ids, ruler_eval_batches, gsm_test_items, device, eval_gsm8k=True
                )
                s2_ev["full_attn_layers"] = n_full
                s2_ev["linear_layers"] = n_lin
                s2_ev["cache_64k_B1_gib"] = cache_gib
                s2_ev["stage2_wall_sec"] = round(time.perf_counter() - t_s2, 1)
                report["stage2_end_to_end_qlora"][sched_name][kind] = s2_ev
                atomic_save_json(args.out, report)
                print(
                    f"  >>> [Stage-2 {sched_name} | {kind.upper()}] WikiPPL={s2_ev['wikitext2_ppl']} | "
                    f"RULER 1/2/4h={s2_ev['ruler_vt']['1hop']['mean']}/{s2_ev['ruler_vt']['2hop']['mean']}/{s2_ev['ruler_vt']['4hop']['mean']}% | "
                    f"GSM8K={s2_ev['gsm8k_4shot']['mean']}±{s2_ev['gsm8k_4shot']['half_width']}% ({s2_ev['stage2_wall_sec']}s)",
                    flush=True,
                )
                del lora_mods, opt2, trainable_s2, lora_params, gate_params

            # Restore clean frozen backbone modules before next schedule/operator
            for li in range(n_layers):
                orig_attns[li].q_proj = orig_qprojs[li]
                orig_attns[li].k_proj = orig_kprojs[li]
                orig_attns[li].v_proj = orig_vprojs[li]
                orig_attns[li].o_proj = orig_oprojs[li]
                layers[li].mlp.down_proj = orig_downs[li]
                layers[li].self_attn = orig_attns[li]
            del active_wrappers
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

        del s1_state_dicts
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    report["status"] = "completed"
    atomic_save_json(args.out, report)
    print(f" [Katana K4] ALL DONE -> {args.out}", flush=True)
    return 0


def run_fleet_audit(args: argparse.Namespace) -> int:
    from datasets import load_dataset

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
    vram_gb = (torch.cuda.get_device_properties(0).total_memory / (1024**3)) if device.type == "cuda" else 0.0
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else str(device)

    ds_wiki = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1")
    train_txt = "\n".join([t for t in ds_wiki["train"]["text"][:1600] if len(t.strip()) > 40])
    code_burst = "\n" + ("    " * 24 + "x_0 = x_0\n") * 12

    models_list = [m.strip() for m in args.models.split(",") if m.strip()]
    fleet_out: Dict[str, Any] = {"gpu": gpu_name, "vram_gib": round(vram_gb, 2), "models": {}, "status": "running"}

    for mid in models_list:
        print("\n" + "=" * 78, flush=True)
        print(f" [Katana K3 Fleet Audit] {mid}", flush=True)
        print("=" * 78, flush=True)
        t0 = time.perf_counter()
        model, tok, used_4bit = load_foundation_model(mid, vram_gb)
        cfg = model.config

        toks = tok(code_burst + "\n" + train_txt, return_tensors="pt").input_ids[0]
        slen = 256
        wiki_chunks = [toks[i * slen : (i + 1) * slen].unsqueeze(0) for i in range(12)]
        rng = np.random.default_rng(2026)
        rp, _ = build_natural_ruler_vt_prompts(rng, tok, num_samples=12, num_hops=3, num_distractors=8)
        packed: List[Tuple[torch.Tensor, torch.Tensor, bool]] = []
        for wc in wiki_chunks:
            packed.append((wc, torch.ones((1, slen), dtype=torch.float32), False))
        for p, a in rp:
            rid = tok(p + a, return_tensors="pt").input_ids[:, -slen:]
            rl = rid.shape[1]
            w = torch.zeros((1, slen), dtype=torch.float32)
            if rl < slen:
                pad_t = torch.full((1, slen - rl), int(rid[0, 0].item()), dtype=rid.dtype)
                rid = torch.cat([pad_t, rid], dim=1)
                w[:, slen - rl :] = 1.0
            else:
                w[:, :] = 1.0
            w[:, -8:] = 6.0
            packed.append((rid, w, True))

        probe_b = torch.cat(wiki_chunks[:4], dim=0).to(device)
        collin = universal_collinearity_audit(model, probe_b, max_layers_probe=min(16, int(cfg.num_hidden_layers)))
        profiler = profile_additive_fastweight_bottleneck(model, packed, device=device, steps=100, num_probed_layers=8)

        fleet_out["models"][mid] = {
            "num_layers": int(cfg.num_hidden_layers),
            "hidden_size": int(cfg.hidden_size),
            "num_attention_heads": int(cfg.num_attention_heads),
            "num_key_value_heads": int(getattr(cfg, "num_key_value_heads", cfg.num_attention_heads)),
            "quantized_4bit": used_4bit,
            "collinearity_audit": collin,
            "additive_bottleneck_profiler": profiler,
            "wall_sec": round(time.perf_counter() - t0, 1),
        }
        print(f"  [{mid}] Post-RoPE <tau={collin['post_rope_keys']['frac_below_fitting_tau_pct']}% | Pointer RotShare={profiler['multihop_pointer_tokens_summary']['rotation_share_of_recovered_gap_pct']}%", flush=True)
        atomic_save_json(args.out, fleet_out)

        del model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    fleet_out["status"] = "completed"
    atomic_save_json(args.out, fleet_out)
    print(f" [Katana K3 Fleet Audit] ALL DONE -> {args.out}", flush=True)
    return 0


def run_stage_downloads(args: argparse.Namespace) -> int:
    from datasets import load_dataset
    from huggingface_hub import snapshot_download

    hf_home = os.environ.get("HF_HOME", "./scratch_fcm_arch/hf_cache")
    print(f" [KDM Data Mover] Pre-staging datasets & models into HF_HOME={hf_home}", flush=True)
    _ = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1")
    _ = load_dataset("openai/gsm8k", "main")
    print("  Datasets Salesforce/wikitext and openai/gsm8k cached!", flush=True)

    for mid in [m.strip() for m in args.models.split(",") if m.strip()]:
        t0 = time.perf_counter()
        print(f"  Downloading {mid} ...", flush=True)
        snapshot_download(
            repo_id=mid,
            ignore_patterns=["*.msgpack", "*.h5", "*.ot", "original/*"],
        )
        print(f"  Cached {mid} in {time.perf_counter() - t0:.1f}s.", flush=True)
    print(" [KDM Data Mover] ALL MODELS & DATASETS STAGED!", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["stage_downloads", "fleet_audit", "two_stage_hybrid", "smoke_test"])
    ap.add_argument("--model", default="Qwen/Qwen3-8B-Base")
    ap.add_argument("--models", default=",".join(DEFAULT_FLEET_MODELS))
    ap.add_argument("--kinds", default="gla,gdn,fcm")
    ap.add_argument("--stage1-steps", type=int, default=100)
    ap.add_argument("--stage2-steps", type=int, default=200)
    ap.add_argument("--stage2-lr", type=float, default=2e-4)
    ap.add_argument("--gsm8k-samples", type=int, default=100)
    ap.add_argument("--fineweb-val-bin", default="./scratch_fcm_arch/data/fineweb_val.bin")
    ap.add_argument("--out", default="k3_k4_out.json")
    args = ap.parse_args()

    if args.mode == "stage_downloads":
        return run_stage_downloads(args)
    if args.mode == "fleet_audit":
        return run_fleet_audit(args)
    if args.mode == "two_stage_hybrid":
        return run_two_stage_hybrid(args)

    # Local offline smoke test of LoRALinear, universal QK-Norm, and bootstrap CI
    lin = nn.Linear(32, 32, bias=False)
    lora = LoRALinear(lin, r=4, alpha=8.0)
    x = torch.randn(2, 8, 32)
    assert torch.allclose(lin(x), lora(x), atol=1e-7), "Step-0 LoRA must equal base Linear identically!"
    loss = lora(x).pow(2).mean()
    loss.backward()
    assert lora.lora_B.grad is not None and lora.lora_A.grad is not None
    ci = bootstrap_mean_ci([100.0, 0.0, 100.0, 100.0])
    assert extract_gsm8k_number("Step 1... #### 1,248") == "1248"
    print("K3/K4 Smoke Test PASSED! CI:", ci)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
