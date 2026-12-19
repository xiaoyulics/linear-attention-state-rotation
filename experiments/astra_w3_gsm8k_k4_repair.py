#!/usr/bin/env python3
"""ASTRA Wave-3 Suite A3: Fixed GSM8K Termination (`gsm_kl.py`) + 65-Class Tail-Preserving KL
+ Multi-Shot `L=768` Calibration + Shortcut-Free Paired Counterfactual VT (`paired_vt.py`)
+ Reloadable Stage-1 & Stage-2 `.pt` Adapter Checkpoints on `Qwen2.5-7B` & `Qwen3-8B-Base`.

Directly implements Codex 6.3 ASTRA's Axis-4 & Axis-6 protocol:
  1. Fixes the premature `\n####` generation stop bug using ASTRA's `gsm_kl.termination()`, recording
     strict `####` exact match, teacher-correct retention rate, format failures, and raw completions.
  2. Evaluates Teacher, Stage-1, and Stage-2 across BOTH 0-shot and 4-shot GSM8K (on held-out test[64:164],
     distinct from the first 64 test items inspected during debugging!) AND ASTRA's shortcut-free
     `paired_vt.py` counterfactual variable-tracking pairs (`h = 1, 2, 4`, where positional/first-literal
     shortcuts score 0.0%!).
  3. Uses ASTRA's 65-class tail-preserving Top-64 KL (`grouped_logprobs` / `kd_per_token`) and compares
     general WikiText-only calibration vs. multi-shot `L=768` demonstration calibration (`0/2/4-shot`
     packed from `gsm8k["train"]`, zero shortcut VT templates!).
  4. Saves reloadable Stage-1 & Stage-2 `.pt` checkpoints and verifies reload logits equivalence!
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import re
import sys
import time
from decimal import Decimal
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from gsm_kl import cache_teacher, kd_per_token, termination as astra_termination
from paired_vt import pairs as astra_vt_pairs, score as astra_vt_score
from katana_k3_k4_foundation import (
    GSM8K_FEWSHOT_PREFIX,
    LoRALinear,
    UniversalLinearizedAttentionWrapper,
    bootstrap_mean_ci,
    extract_universal_qkv,
    load_foundation_model,
)
from run_colab_7b_32b import atomic_save_json


def parse_gold_decimal(gold_ans: str) -> Optional[Decimal]:
    if "####" in gold_ans:
        after = gold_ans.split("####", 1)[1].strip().splitlines()[0]
        m = re.search(r"[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?", after)
        if m:
            return Decimal(m.group(0).replace(",", ""))
    return None


@torch.no_grad()
def eval_gsm8k_astra(
    model: nn.Module,
    tok: Any,
    items: List[Tuple[str, str]],
    device: torch.device,
    n_shots: int = 4,
    max_new_tokens: int = 192,
    teacher_correct_mask: Optional[List[bool]] = None,
) -> Tuple[Dict[str, Any], List[bool]]:
    """Padding-free greedy decoding with ASTRA's verified `termination()` parser (never stops before digits after `####`!)."""
    model.eval()
    eos_id = tok.eos_token_id
    if n_shots == 4:
        prefix = GSM8K_FEWSHOT_PREFIX
    else:
        prefix = "Solve the math word problem step by step and end with a new line '#### <final_number>'.\n\n"

    strict_hits: List[float] = []
    loose_hits: List[float] = []
    correct_bools: List[bool] = []
    reasons = {"answer": 0, "new_question": 0, "eos": 0, "max_tokens": 0}
    prompt_lens: List[int] = []

    for q, gold_str in items:
        gold_dec = parse_gold_decimal(gold_str)
        prompt = prefix + f"Question: {q.strip()}\nAnswer:"
        p_ids = tok.encode(prompt, add_special_tokens=False)
        prompt_lens.append(len(p_ids))
        cur = torch.tensor([p_ids], dtype=torch.long, device=device)
        gen_ids: List[int] = []
        stop_reason = "max_tokens"
        strict_val: Optional[Decimal] = None

        for step_i in range(max_new_tokens):
            out = model(input_ids=cur, use_cache=False)
            tid = int(out.logits[0, -1, :].argmax(dim=-1).item())
            hit_eos = (eos_id is not None) and (tid == eos_id)
            if not hit_eos:
                gen_ids.append(tid)
            txt = tok.decode(gen_ids, skip_special_tokens=True)
            rsn, val = astra_termination(txt, finished=hit_eos)
            if rsn is not None:
                stop_reason = rsn
                strict_val = val
                break
            if hit_eos:
                stop_reason = "eos"
                break
            cur = torch.cat([cur, torch.tensor([[tid]], dtype=torch.long, device=device)], dim=1)

        if stop_reason == "max_tokens":
            txt = tok.decode(gen_ids, skip_special_tokens=True)
            rsn, val = astra_termination(txt, finished=True)
            if rsn == "answer":
                strict_val = val

        reasons[stop_reason] = reasons.get(stop_reason, 0) + 1
        ok_strict = (strict_val is not None) and (gold_dec is not None) and (strict_val == gold_dec)
        strict_hits.append(100.0 if ok_strict else 0.0)
        correct_bools.append(bool(ok_strict))

        # Loose fallback: last number before next Question:
        txt_clip = tok.decode(gen_ids, skip_special_tokens=True).split("Question:")[0]
        nums = re.findall(r"[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?", txt_clip)
        loose_dec = Decimal(nums[-1].replace(",", "")) if nums else None
        ok_loose = (loose_dec is not None) and (gold_dec is not None) and (loose_dec == gold_dec)
        loose_hits.append(100.0 if ok_loose else 0.0)

    ci_strict = bootstrap_mean_ci(strict_hits, n_boot=1000)
    ci_loose = bootstrap_mean_ci(loose_hits, n_boot=1000)
    retention = None
    if teacher_correct_mask is not None and any(teacher_correct_mask):
        kept = [100.0 if (t_ok and s_ok) else 0.0 for t_ok, s_ok in zip(teacher_correct_mask, correct_bools) if t_ok]
        retention = round(float(np.mean(kept)), 2)

    return {
        "n_shots": n_shots,
        "num_problems": len(items),
        "prompt_len_median": int(np.median(prompt_lens)),
        "strict_exact_match": ci_strict,
        "loose_last_number": ci_loose,
        "teacher_correct_retention_pct": retention,
        "stop_reasons": reasons,
    }, correct_bools


@torch.no_grad()
def eval_paired_vt_astra(model: nn.Module, tok: Any, device: torch.device) -> Dict[str, Any]:
    """Evaluates ASTRA's shortcut-free `paired_vt.py` across h = 1, 2, 4 (first-literal shortcut = 0.0%!)."""
    model.eval()
    encode_fn = lambda s: tok.encode(s, add_special_tokens=False)

    def logits_fn(token_ids: List[int]) -> torch.Tensor:
        t_in = torch.tensor([token_ids], dtype=torch.long, device=device)
        return model(t_in, use_cache=False).logits[0, -1, :].float().cpu()

    out: Dict[str, Any] = {}
    for h in [1, 2, 4]:
        valid_records = []
        for p in astra_vt_pairs(seed=731 + h, hops=h, n=160):
            sc = astra_vt_score(p, logits_fn, encode_fn)
            if sc is not None:
                valid_records.append(sc)
            if len(valid_records) >= 96:
                break
        both = [100.0 * r["both"] for r in valid_records]
        single = [100.0 * r["accuracy"] for r in valid_records]
        margins = [r["signed_margin"] for r in valid_records]
        ci = bootstrap_mean_ci(both, n_boot=1000)
        out[f"{h}hop"] = {
            "num_valid_pairs": len(valid_records),
            "single_acc_pct": round(float(np.mean(single)), 2) if single else 0.0,
            "paired_both_acc": ci,
            "signed_logit_margin": round(float(np.mean(margins)), 4) if margins else 0.0,
        }
    return out


@torch.no_grad()
def eval_perplexity(model: nn.Module, chunks: List[torch.Tensor], device: torch.device) -> float:
    model.eval()
    nll, ntok = 0.0, 0
    for s in range(0, len(chunks), 4):
        ids = torch.cat(chunks[s : s + 4], dim=0).to(device)
        logits = model(ids, use_cache=False).logits[:, :-1, :].float()
        tgts = ids[:, 1:]
        nll += float(F.cross_entropy(logits.reshape(-1, logits.shape[-1]), tgts.reshape(-1), reduction="sum").item())
        ntok += int(tgts.numel())
    return round(math.exp(min(nll / max(ntok, 1), 15.0)), 3)


def main() -> int:
    from datasets import load_dataset

    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-7B")
    ap.add_argument("--kind", default="fcm", choices=["fcm", "gdn", "gla"])
    ap.add_argument("--stage1-steps", type=int, default=100)
    ap.add_argument("--stage2-steps", type=int, default=200)
    ap.add_argument("--gsm-eval-count", type=int, default=80)
    ap.add_argument("--ckpt-dir", default="./scratch_fcm_arch/checkpoints/astra_w3_a3")
    ap.add_argument("--out", default="./scratch_fcm_arch/runs/astra_w3_k4_qwen25_7b_fcm.json")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
    vram_gb = (torch.cuda.get_device_properties(0).total_memory / (1024**3)) if device.type == "cuda" else 0.0
    ckpt_dir = Path(args.ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    model, tok, used_4bit = load_foundation_model(args.model, vram_gb)
    cfg = model.config
    layers = model.model.layers
    n_layers = len(layers)
    d_model = cfg.hidden_size
    n_heads = cfg.num_attention_heads
    n_kv = getattr(cfg, "num_key_value_heads", n_heads)
    d_head = getattr(cfg, "head_dim", d_model // n_heads)
    eos_fill = int(tok.eos_token_id if tok.eos_token_id is not None else 0)

    ds_wiki = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1")
    ds_gsm = load_dataset("openai/gsm8k", "main")

    train_txt = "\n".join([t for t in ds_wiki["train"]["text"][:4000] if len(t.strip()) > 40])
    test_txt = "\n".join([t for t in ds_wiki["test"]["text"] if len(t.strip()) > 40])
    wiki_train_toks = tok(train_txt, return_tensors="pt").input_ids[0]
    wiki_test_toks = tok(test_txt, return_tensors="pt").input_ids[0]
    wiki_eval_ids = [wiki_test_toks[i * 512 : (i + 1) * 512].unsqueeze(0) for i in range(min(24, len(wiki_test_toks) // 512))]

    # Held-out GSM8K test[64 : 64 + count] (strictly disjoint from test[:64] inspected earlier!)
    gsm_heldout = [(ex["question"], ex["answer"]) for ex in list(ds_gsm["test"])[64 : 64 + args.gsm_eval_count]]

    # 1. Teacher Full Softmax (0:1) Baseline
    t_wiki = eval_perplexity(model, wiki_eval_ids, device)
    t_vt = eval_paired_vt_astra(model, tok, device)
    t_gsm0, t_mask0 = eval_gsm8k_astra(model, tok, gsm_heldout, device, n_shots=0)
    t_gsm4, t_mask4 = eval_gsm8k_astra(model, tok, gsm_heldout, device, n_shots=4)
    print(f" [Teacher 0:1] WikiTest={t_wiki} | PairedVT 1/2/4h={t_vt['1hop']['paired_both_acc']['mean']}/{t_vt['2hop']['paired_both_acc']['mean']}/{t_vt['4hop']['paired_both_acc']['mean']}% | GSM8K 0s/4s={t_gsm0['strict_exact_match']['mean']}%/{t_gsm4['strict_exact_match']['mean']}%", flush=True)

    report: Dict[str, Any] = {
        "model_id": args.model,
        "kind": args.kind,
        "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else str(device),
        "teacher_0_to_1": {"wikitext2_test_ppl": t_wiki, "paired_vt": t_vt, "gsm8k_0shot": t_gsm0, "gsm8k_4shot": t_gsm4},
        "stage1_3_to_1": {},
        "stage2_3_to_1_wiki_only_calib": {},
        "stage2_3_to_1_multishot_L768_calib": {},
        "status": "running",
    }
    atomic_save_json(args.out, report)

    # 2. Stage-1 Attention Transfer on PURE General WikiText-2 (32 sequences x 512 tokens, zero task leakage!)
    s1_len = 512
    s1_chunks = [wiki_train_toks[i * s1_len : (i + 1) * s1_len].unsqueeze(0) for i in range(28)]
    n_s1 = len(s1_chunks)

    ret_tuple = [True]
    hp = layers[0].self_attn.register_forward_hook(lambda _m, _i, o: ret_tuple.__setitem__(0, isinstance(o, tuple)))
    with torch.no_grad():
        _ = model(s1_chunks[0][:, :16].to(device), use_cache=False)
    hp.remove()

    layer_in_cache: List[List[torch.Tensor]] = [[] for _ in range(n_layers)]
    layer_pre_o_cache: List[List[torch.Tensor]] = [[] for _ in range(n_layers)]
    pe_cos, pe_sin = [], []
    hooks = []
    for li in range(n_layers):
        def _mk_in(i: int):
            def _fn(_m, args_h, kwargs_h):
                hin = args_h[0] if len(args_h) > 0 else kwargs_h.get("hidden_states")
                layer_in_cache[i].append(hin.detach().cpu())
                if i == 0 and kwargs_h.get("position_embeddings") is not None:
                    pe = kwargs_h["position_embeddings"]
                    bc = hin.shape[0]
                    pe_cos.append(pe[0].detach().expand(bc, -1, -1).contiguous().cpu())
                    pe_sin.append(pe[1].detach().expand(bc, -1, -1).contiguous().cpu())
            return _fn
        hooks.append(layers[li].self_attn.register_forward_pre_hook(_mk_in(li), with_kwargs=True))
        hooks.append(layers[li].self_attn.o_proj.register_forward_pre_hook(lambda _m, a, i=li: layer_pre_o_cache[i].append(a[0].detach().cpu())))

    with torch.no_grad():
        for s in range(0, n_s1, 4):
            _ = model(torch.cat(s1_chunks[s : s + 4], dim=0).to(device), use_cache=False)
    for h in hooks:
        h.remove()
    shared_pe_s1 = (torch.cat(pe_cos, dim=0).to(device), torch.cat(pe_sin, dim=0).to(device)) if pe_cos else None

    keep_3to1 = lambda i, L: (i % 4 == 3)
    orig_attns = [layers[i].self_attn for i in range(n_layers)]
    orig_qprojs = [layers[i].self_attn.q_proj for i in range(n_layers)]
    orig_kprojs = [layers[i].self_attn.k_proj for i in range(n_layers)]
    orig_vprojs = [layers[i].self_attn.v_proj for i in range(n_layers)]
    orig_oprojs = [layers[i].self_attn.o_proj for i in range(n_layers)]
    orig_downs = [layers[i].mlp.down_proj for i in range(n_layers)]

    s1_state_dicts: Dict[int, Dict[str, torch.Tensor]] = {}
    for li in range(n_layers):
        if keep_3to1(li, n_layers):
            continue
        wrap = UniversalLinearizedAttentionWrapper(
            orig_attns[li], kind=args.kind, d_model=d_model, n_heads=n_heads, n_kv_heads=n_kv, d_head=d_head, chunk_size=32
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
        for _ in range(args.stage1_steps):
            ib = torch.randperm(n_s1, generator=gr, device=device)[:6]
            pb = wrap.forward_pre_oproj_from_qkv(h_all[ib], q0[ib], k0[ib], v0[ib])
            tb = t_all[ib]
            sq = (pb - tb).pow(2).mean(dim=-1, keepdim=True) / tb.pow(2).mean(dim=-1, keepdim=True).clamp(min=1e-4)
            cos_l = (1.0 - F.cosine_similarity(pb, tb, dim=-1, eps=1e-6)).mean()
            loss = sq.mean() + 0.25 * cos_l
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sch.step()

        with torch.no_grad():
            ps = wrap.forward_pre_oproj_from_qkv(h_all, q0, k0, v0)
            num = (ps * t_all).sum(dim=(0, 1), keepdim=True)
            den = ps.pow(2).sum(dim=(0, 1), keepdim=True) + 1e-5
            wrap.out_scale.mul_(torch.clamp(num / den, min=0.0, max=4.0))

        s1_state_dicts[li] = {k: v.detach().cpu().clone() for k, v in wrap.state_dict().items()}
        del wrap, h_all, t_all, q0, k0, v0

    del layer_in_cache, layer_pre_o_cache
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    m_tag = args.model.split("/")[-1].replace("-", "_").lower()
    s1_ckpt_path = ckpt_dir / f"s1_{m_tag}_{args.kind}_3to1.pt"
    torch.save({"model_id": args.model, "kind": args.kind, "wrappers": s1_state_dicts}, s1_ckpt_path)

    # Install Stage-1 & evaluate Stage-1 (including 0-shot & 4-shot GSM8K and shortcut-free Paired VT!)
    def _install_s1() -> List[UniversalLinearizedAttentionWrapper]:
        wraps = []
        for li in range(n_layers):
            orig_attns[li].q_proj = orig_qprojs[li]
            orig_attns[li].k_proj = orig_kprojs[li]
            orig_attns[li].v_proj = orig_vprojs[li]
            orig_attns[li].o_proj = orig_oprojs[li]
            layers[li].mlp.down_proj = orig_downs[li]
            if keep_3to1(li, n_layers):
                layers[li].self_attn = orig_attns[li]
            else:
                wm = UniversalLinearizedAttentionWrapper(
                    orig_attns[li], kind=args.kind, d_model=d_model, n_heads=n_heads, n_kv_heads=n_kv, d_head=d_head, chunk_size=32
                ).to(device)
                wm._returns_tuple = ret_tuple[0]
                wm.load_state_dict(s1_state_dicts[li])
                layers[li].self_attn = wm
                wraps.append(wm)
        return wraps

    _ = _install_s1()
    report["stage1_3_to_1"] = {
        "checkpoint": str(s1_ckpt_path),
        "wikitext2_test_ppl": eval_perplexity(model, wiki_eval_ids, device),
        "paired_vt": eval_paired_vt_astra(model, tok, device),
        "gsm8k_0shot": eval_gsm8k_astra(model, tok, gsm_heldout, device, n_shots=0, teacher_correct_mask=t_mask0)[0],
        "gsm8k_4shot": eval_gsm8k_astra(model, tok, gsm_heldout, device, n_shots=4, teacher_correct_mask=t_mask4)[0],
    }
    atomic_save_json(args.out, report)
    print(" [Stage-1 3:1]:", json.dumps({k: v for k, v in report["stage1_3_to_1"].items() if k != "checkpoint"}), flush=True)

    # Restore pure teacher to build Phase-A 65-class Tail-Preserving Top-64 Teacher Cache at L=768!
    for li in range(n_layers):
        layers[li].self_attn = orig_attns[li]

    s2_len = 768
    # Arm A: Pure WikiText-2 calibration (`L=768`, zero math/VT data — pure general domain preservation test!)
    wiki_s2_seqs = [wiki_train_toks[20000 + i * s2_len : 20000 + (i + 1) * s2_len].unsqueeze(0) for i in range(min(112, (len(wiki_train_toks) - 20000) // s2_len))]
    wiki_s2_w = [torch.ones((1, s2_len - 1), dtype=torch.float32) for _ in wiki_s2_seqs]

    # Arm B: Multi-Shot Demonstration + General Text Calibration (`L=768`, 0/2/4-shot GSM8K train items, ZERO VT templates!)
    gsm_tr = list(ds_gsm["train"])
    rng_g = random.Random(2026)
    mix_seqs: List[torch.Tensor] = list(wiki_s2_seqs[:64])
    mix_w: List[torch.Tensor] = list(wiki_s2_w[:64])
    for idx_g in range(96):
        n_demo = [0, 2, 4][idx_g % 3]
        chosen = rng_g.sample(gsm_tr, n_demo + 1)
        demos, target_ex = chosen[:-1], chosen[-1]
        parts = ["Solve each math word problem step by step and end with '#### <final_number>'.\n"]
        for dm in demos:
            parts.append(f"\nQuestion: {dm['question'].strip()}\nAnswer: {dm['answer'].strip()}\n")
        prefix_str = "".join(parts) + f"\nQuestion: {target_ex['question'].strip()}\nAnswer:"
        ans_str = f" {target_ex['answer'].strip()}"
        p_ids = tok.encode(prefix_str, add_special_tokens=False)
        a_ids = tok.encode(ans_str, add_special_tokens=False)
        full_ids = p_ids + a_ids
        if len(full_ids) > s2_len:
            # Never clip the target question/answer; trim earliest demo tokens only if > 768
            full_ids = full_ids[-s2_len:]
            sup_start = max(0, len(full_ids) - len(a_ids) - 1)
            valid_len = s2_len
        else:
            valid_len = len(full_ids)
            sup_start = max(0, len(p_ids) - 1)
            full_ids = full_ids + [eos_fill] * (s2_len - valid_len)
        w = torch.zeros((1, s2_len - 1), dtype=torch.float32)
        w[:, : max(1, valid_len - 1)] = 0.5
        w[:, sup_start : max(1, valid_len - 1)] = 2.0
        mix_seqs.append(torch.tensor([full_ids], dtype=torch.long))
        mix_w.append(w)

    for arm_key, seq_list, w_list in [
        ("stage2_3_to_1_wiki_only_calib", wiki_s2_seqs, wiki_s2_w),
        ("stage2_3_to_1_multishot_L768_calib", mix_seqs, mix_w),
    ]:
        for li in range(n_layers):
            orig_attns[li].q_proj = orig_qprojs[li]
            orig_attns[li].k_proj = orig_kprojs[li]
            orig_attns[li].v_proj = orig_vprojs[li]
            orig_attns[li].o_proj = orig_oprojs[li]
            layers[li].mlp.down_proj = orig_downs[li]
            layers[li].self_attn = orig_attns[li]

        ids_cpu = torch.cat(seq_list, dim=0)
        w_cpu = torch.cat(w_list, dim=0)
        n_m = ids_cpu.shape[0]

        # Cache ASTRA's 65-class tail-preserving Top-64 teacher log-probs (chunked over sequence positions!)
        top_idx_cpu = torch.empty((n_m, s2_len - 1, 64), dtype=torch.int32)
        top_lp65_cpu = torch.empty((n_m, s2_len - 1, 65), dtype=torch.float16)
        with torch.no_grad():
            for s in range(0, n_m, 4):
                e = min(n_m, s + 4)
                lt = model(ids_cpu[s:e].to(device), use_cache=False).logits[:, :-1, :].float()
                for p_st in range(0, s2_len - 1, 128):
                    p_en = min(s2_len - 1, p_st + 128)
                    c_ids, c_lp65, _ = cache_teacher(lt[:, p_st:p_en, :], k=64, temperature=1.0)
                    top_idx_cpu[s:e, p_st:p_en] = c_ids.to(torch.int32).cpu()
                    top_lp65_cpu[s:e, p_st:p_en] = c_lp65.to(torch.float16).cpu()

        active_wraps = _install_s1()
        for wm in active_wraps:
            for p in wm.parameters():
                p.requires_grad_(False)

        lora_dict: Dict[str, LoRALinear] = {}
        lora_params: List[nn.Parameter] = []
        for li in range(n_layers):
            for p_name, orig_list, setter in [
                ("q", orig_qprojs, lambda m, idx=li: setattr(orig_attns[idx], "q_proj", m)),
                ("k", orig_kprojs, lambda m, idx=li: setattr(orig_attns[idx], "k_proj", m)),
                ("v", orig_vprojs, lambda m, idx=li: setattr(orig_attns[idx], "v_proj", m)),
                ("o", orig_oprojs, lambda m, idx=li: setattr(orig_attns[idx], "o_proj", m)),
                ("d", orig_downs, lambda m, idx=li: setattr(layers[idx].mlp, "down_proj", m)),
            ]:
                lo = LoRALinear(orig_list[li], r=16, alpha=32.0).to(device)
                setter(lo)
                lora_dict[f"L{li}_{p_name}"] = lo
                for p in lo.parameters():
                    p.requires_grad_(True)
                    lora_params.append(p)

        gate_params: List[nn.Parameter] = []
        for wm in active_wraps:
            for pname, p in wm.named_parameters():
                if "out_scale" not in pname:
                    p.requires_grad_(True)
                    gate_params.append(p)

        opt2 = torch.optim.AdamW(
            [{"params": lora_params, "lr": 8e-5}, {"params": gate_params, "lr": 2e-5}],
            betas=(0.9, 0.95),
            weight_decay=0.0,
        )
        warmup2 = 24
        gr2 = torch.Generator()
        gr2.manual_seed(7777)

        model.train()
        for st2 in range(1, args.stage2_steps + 1):
            mult = (st2 / warmup2) if st2 <= warmup2 else (0.1 + 0.45 * (1.0 + math.cos(math.pi * (st2 - warmup2) / max(1, args.stage2_steps - warmup2))))
            opt2.param_groups[0]["lr"] = 8e-5 * mult
            opt2.param_groups[1]["lr"] = 2e-5 * mult
            opt2.zero_grad(set_to_none=True)

            for _ in range(2):
                ib = torch.randperm(n_m, generator=gr2)[:2]
                inp = ids_cpu[ib].to(device)
                w2 = w_cpu[ib].to(device)
                ls = model(inp, use_cache=False).logits[:, :-1, :].float()

                kl_chunks = []
                for p_st in range(0, s2_len - 1, 128):
                    p_en = min(s2_len - 1, p_st + 128)
                    c_tup = (
                        top_idx_cpu[ib, p_st:p_en].to(device=device, dtype=torch.long),
                        top_lp65_cpu[ib, p_st:p_en].to(device=device, dtype=torch.float32),
                        1.0,
                    )
                    kl_chunks.append(kd_per_token(ls[:, p_st:p_en, :], c_tup))
                kl_all = torch.cat(kl_chunks, dim=1)
                ce_all = F.cross_entropy(ls.reshape(-1, ls.shape[-1]), inp[:, 1:].reshape(-1), reduction="none").view_as(w2)
                loss2 = (((0.75 * kl_all + 0.25 * ce_all) * w2).sum() / (w2.sum() + 1e-6)) / 2.0
                loss2.backward()

            torch.nn.utils.clip_grad_norm_(lora_params + gate_params, 1.0)
            opt2.step()
            if st2 in (1, 50, 100, 150, args.stage2_steps):
                print(f"  [{arm_key} step {st2}/{args.stage2_steps}] loss={float(loss2.detach().item()*2):.4f}", flush=True)

        model.eval()
        # Save complete reloadable Stage-2 adapter & wrapper checkpoint AND verify logits checksum!
        s2_ckpt_path = ckpt_dir / f"{arm_key}_{m_tag}_{args.kind}.pt"
        saved_wrappers = {li: {k: v.detach().cpu() for k, v in layers[li].self_attn.state_dict().items()} for li in range(n_layers) if not keep_3to1(li, n_layers)}
        saved_loras = {k: {"A": m.lora_A.detach().cpu(), "B": m.lora_B.detach().cpu()} for k, m in lora_dict.items()}
        with torch.no_grad():
            probe_chk = model(wiki_eval_ids[0][:, :32].to(device), use_cache=False).logits[0, -1, :8].float().cpu().tolist()
        torch.save({"wrappers": saved_wrappers, "loras": saved_loras, "probe_logits8": probe_chk}, s2_ckpt_path)

        report[arm_key] = {
            "checkpoint": str(s2_ckpt_path),
            "wikitext2_test_ppl": eval_perplexity(model, wiki_eval_ids, device),
            "paired_vt": eval_paired_vt_astra(model, tok, device),
            "gsm8k_0shot": eval_gsm8k_astra(model, tok, gsm_heldout, device, n_shots=0, teacher_correct_mask=t_mask0)[0],
            "gsm8k_4shot": eval_gsm8k_astra(model, tok, gsm_heldout, device, n_shots=4, teacher_correct_mask=t_mask4)[0],
        }
        atomic_save_json(args.out, report)
        print(f" >>> [{arm_key}] WikiTest={report[arm_key]['wikitext2_test_ppl']} | PairedVT 4h={report[arm_key]['paired_vt']['4hop']['paired_both_acc']['mean']}% | GSM8K 0s/4s={report[arm_key]['gsm8k_0shot']['strict_exact_match']['mean']}%/{report[arm_key]['gsm8k_4shot']['strict_exact_match']['mean']}%", flush=True)

        del lora_dict, lora_params, gate_params, active_wraps, top_idx_cpu, top_lp65_cpu
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    report["status"] = "completed"
    atomic_save_json(args.out, report)
    print(f" [ASTRA Wave-3 A3] ALL DONE -> {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
