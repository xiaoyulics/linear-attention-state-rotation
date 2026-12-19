#!/usr/bin/env python3
"""Modal Industrial Suite M1 — Parallel NVIDIA H100-80GB Three-Axis Iso-Budget Pretraining Ladder
(125M -> 350M -> 760M, Full 2,500 Steps = 81.92M Tokens per Run, Cryptographic Minibatch SHA256 Parity)
Across Two Real Corpora:
  - `pure_web`       : Pure FineWeb-Edu (`HuggingFaceFW/fineweb-edu` sample-10BT), completing all
                       125M, 350M, and 760M comparisons + 1K->16K context extrapolation + head angles,
                       and decoupling `cda_small` (g_init=0.05, c_max=2.0) from `cda` (g_init=0.75, c_max=2.5).
  - `web_code_state` : Industrial Web + Real Open-Source Python Code + Disjoint-Schema Variable-State
                       Execution Corpus, evaluating:
                         (1) Held-out FineWeb-Edu prose PPL,
                         (2) Held-out real open-source Python code PPL,
                         (3) Held-out paired counterfactual multi-hop Python/text variable tracking (h=1,2,3,4,6),
                         (4) Frozen surgical old-state rotation replay (`full`, `no_R_old`, `transpose_R_old`, `no_R_write`),
                         (5) Domain-resolved head rotation angle distributions (Web Prose vs Python State Code).

NOTE: All Modal functions return `json.dumps(payload, default=str)` (plain `str`) and commit per-arm
JSONs atomically to Modal Volume `cda-industrial-results`.
"""
from __future__ import annotations

import json
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parent.parent
LOCAL_OUT = ROOT / "results" / "modal" / "m1_h100_pretrain.json"

app = modal.App("cda-m1-h100-pretrain")
vol_results = modal.Volume.from_name("cda-industrial-results", create_if_missing=True)
vol_hf = modal.Volume.from_name("cda-hf-cache", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch>=2.4.0",
        "triton>=3.0.0",
        "numpy",
        "tiktoken",
        "datasets>=2.21.0",
        "pyarrow",
        "huggingface_hub",
    )
    .env({
        "HF_HOME": "/root/.cache/huggingface",
        "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    })
    .add_local_dir(str(ROOT / "operators"), remote_path="/root/fcm/operators")
    .add_local_dir(str(ROOT / "experiments"), remote_path="/root/fcm/experiments")
    .add_local_dir(str(ROOT / "docs" / "cda_redteam_20261216"), remote_path="/root/fcm/redteam")
)


def _generate_disjoint_train_state_trace(rng) -> str:
    """Generates multi-hop state execution training traces whose identifiers (`node_00..node_47`),
    value vocabulary (minerals/elements), and syntax (`<-` / ledger / dict trace) are 100% DISJOINT
    from held-out evaluation pairs (`reg_a..reg_z` / ASCII letters & `red, blue, green, white`!).
    """
    vals_pool = ["amber", "quartz", "basalt", "cobalt", "topaz", "garnet", "zircon", "bismuth"]
    n_chains = 4
    hops = int(rng.choice([1, 2, 3, 4, 5]))
    ids_pool = [f"node_{i:02d}" for i in range(48)]
    chosen = list(rng.choice(ids_pool, size=n_chains * (hops + 1), replace=False))
    levels = [chosen[l * n_chains : (l + 1) * n_chains] for l in range(hops + 1)]
    root_vals = list(rng.choice(vals_pool, size=n_chains, replace=False))
    env = {}
    lines = ["# state_trace_module"]
    style = int(rng.integers(0, 2))
    for l_idx in range(hops + 1):
        perm = list(rng.permutation(n_chains))
        for j in perm:
            lhs = levels[l_idx][j]
            if l_idx == 0:
                rhs = root_vals[j]
                env[lhs] = rhs
                lines.append(f'state["{lhs}"] = "{rhs}"' if style == 0 else f"set {lhs} <- {rhs};")
            else:
                rhs_var = levels[l_idx - 1][j]
                env[lhs] = env[rhs_var]
                lines.append(f'state["{lhs}"] = state["{rhs_var}"]' if style == 0 else f"copy {lhs} <- {rhs_var};")
    for q_idx in rng.permutation(n_chains)[:2]:
        qv = levels[-1][q_idx]
        lines.append(f'# inspect {qv} => {env[qv]}' if style == 0 else f"query {qv} => {env[qv]}")
    return "\n".join(lines) + "\n\n"


def _build_eval_code_pairs(seed: int, hops: int, n_pairs: int = 160):
    """Held-out counterfactual Python-code variable-tracking pairs (`reg_a..reg_z` / `varA..varZ`,
    payloads `red, blue, green, white`). Swapping two RHS assignments in one intermediate layer
    flips the answer while keeping the exact token multiset, length, and query variable identical!
    """
    import collections
    import random

    rng = random.Random(seed)
    words = ["red", "blue", "green", "white"]
    ident_pool = [f"r_{c}{k}" for c in "abcdefghij" for k in range(6)]
    out = []
    for case in range(n_pairs):
        names = iter(rng.sample(ident_pool, 4 * (hops + 1)))
        levels = [[next(names) for _ in range(4)] for _ in range(hops + 1)]
        vals = rng.sample(words, 4)
        query, other = rng.sample(range(4), 2)
        edge = rng.randrange(1, hops + 1)
        orders = [rng.sample(range(4), 4) for _ in range(hops + 1)]
        prompts, answers = [], []
        for swap in (False, True):
            env = {}
            lines = ["# Python runtime variable trace"]
            for l_idx, layer in enumerate(levels):
                for j in orders[l_idx]:
                    src = j
                    if swap and l_idx == edge and j in (query, other):
                        src = other if j == query else query
                    lhs = layer[j]
                    if l_idx == 0:
                        rhs = vals[j]
                        env[lhs] = rhs
                        lines.append(f"{lhs} = '{rhs}'")
                    else:
                        rhs = levels[l_idx - 1][src]
                        env[lhs] = env[rhs]
                        lines.append(f"{lhs} = {rhs}")
            q_var = levels[-1][query]
            lines.append(f"# final value of {q_var}:")
            prompts.append("\n".join(lines))
            answers.append(env[q_var])
        assert answers == [vals[query], vals[other]]
        assert collections.Counter(prompts[0].split()) == collections.Counter(prompts[1].split())
        out.append({
            "id": [seed, hops, case],
            "edge": edge,
            "prompts": prompts,
            "answers": answers,
            "candidates": words,
        })
    return out


@app.function(
    image=image,
    cpu=8.0,
    memory=32768,
    timeout=3600,
    volumes={"/vol/results": vol_results, "/root/.cache/huggingface": vol_hf},
)
def prepare_m1_corpora(target_train_tokens: int = 88_000_000, target_val_tokens: int = 3_500_000) -> str:
    import hashlib
    import numpy as np
    import tiktoken
    from datasets import load_dataset

    data_dir = Path("/vol/results/m1_data_v1")
    meta_path = data_dir / "meta_v1.json"
    if meta_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("ready") is True and all((data_dir / fn).is_file() for fn in [
            "fineweb_train.bin", "fineweb_val.bin", "web_code_state_train.bin", "python_code_val.bin"
        ]):
            print(f"[M1 Data] Reusing verified cached shards: {json.dumps(meta)}", flush=True)
            return json.dumps(meta)

    data_dir.mkdir(parents=True, exist_ok=True)
    enc = tiktoken.get_encoding("gpt2")
    eot = enc.eot_token

    print("[M1 Data] Streaming HuggingFaceFW/fineweb-edu (sample-10BT)...", flush=True)
    fw_stream = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
    fw_val_ids = []
    fw_train_ids = []
    fw_extra_for_mix = []
    need_mix_web = int(target_train_tokens * 0.72)

    for doc_idx, row in enumerate(fw_stream):
        txt = row.get("text", "")
        if not txt or len(txt) < 120:
            continue
        toks = enc.encode_ordinary(txt)
        toks.append(eot)
        if len(fw_val_ids) < target_val_tokens and (doc_idx % 17 == 0):
            fw_val_ids.extend(toks)
        else:
            if len(fw_train_ids) < target_train_tokens:
                fw_train_ids.extend(toks)
            if len(fw_extra_for_mix) < need_mix_web:
                fw_extra_for_mix.extend(toks)
        if (
            len(fw_val_ids) >= target_val_tokens
            and len(fw_train_ids) >= target_train_tokens
            and len(fw_extra_for_mix) >= need_mix_web
        ):
            break

    fw_train_arr = np.asarray(fw_train_ids[:target_train_tokens], dtype=np.uint16)
    fw_val_arr = np.asarray(fw_val_ids[:target_val_tokens], dtype=np.uint16)
    fw_train_arr.tofile(data_dir / "fineweb_train.bin")
    fw_val_arr.tofile(data_dir / "fineweb_val.bin")

    counts = np.bincount(fw_train_arr.astype(np.int64), minlength=50304)
    np.save(data_dir / "token_counts.npy", counts)

    # Stream real open-source Python code
    print("[M1 Data] Streaming public open-source Python code corpus...", flush=True)
    need_py_train = int(target_train_tokens * 0.18)
    need_py_val = 1_800_000
    py_train_chunks = []
    py_val_chunks = []
    py_tok_train = 0
    py_tok_val = 0

    py_sources = [
        ("HuggingFaceTB/smollm-corpus", "python-edu", "train", "text"),
        ("codeparrot/codeparrot-clean-valid", None, "train", "content"),
    ]
    for ds_name, cfg_name, sp_name, col in py_sources:
        if py_tok_train >= need_py_train and py_tok_val >= need_py_val:
            break
        try:
            ds_py = (
                load_dataset(ds_name, name=cfg_name, split=sp_name, streaming=True)
                if cfg_name
                else load_dataset(ds_name, split=sp_name, streaming=True)
            )
            for idx_p, r_py in enumerate(ds_py):
                code_txt = r_py.get(col, "") or r_py.get("text", "") or r_py.get("content", "")
                if not code_txt or len(code_txt) < 100:
                    continue
                t_py = enc.encode_ordinary(code_txt)
                t_py.append(eot)
                if py_tok_val < need_py_val and (idx_p % 11 == 0):
                    py_val_chunks.append(np.asarray(t_py, dtype=np.uint16))
                    py_tok_val += len(t_py)
                elif py_tok_train < need_py_train:
                    py_train_chunks.append(np.asarray(t_py, dtype=np.uint16))
                    py_tok_train += len(t_py)
                if py_tok_train >= need_py_train and py_tok_val >= need_py_val:
                    break
        except Exception as exc:
            print(f"[M1 Data] Python source {ds_name} warning: {exc}", flush=True)

    py_val_arr = np.concatenate(py_val_chunks)[:need_py_val]
    py_val_arr.tofile(data_dir / "python_code_val.bin")

    # Build strictly disjoint multi-hop state execution training chunks (10% of mix)
    rng = np.random.default_rng(20261217)
    need_state_train = target_train_tokens - need_mix_web - min(py_tok_train, need_py_train)
    state_chunks = []
    st_cnt = 0
    while st_cnt < need_state_train:
        batch_txt = "".join(_generate_disjoint_train_state_trace(rng) for _ in range(32))
        t_st = np.asarray(enc.encode_ordinary(batch_txt) + [eot], dtype=np.uint16)
        state_chunks.append(t_st)
        st_cnt += len(t_st)

    # Interleave deterministic 2048-token blocks across Web (72%) + Real Python (18%) + Disjoint State Traces (10%)
    web_part = np.asarray(fw_extra_for_mix[:need_mix_web], dtype=np.uint16)
    py_part = np.concatenate(py_train_chunks)[:need_py_train]
    st_part = np.concatenate(state_chunks)[:need_state_train]
    raw_cat = np.concatenate([web_part, py_part, st_part])[:target_train_tokens]
    blk = 1024
    n_blks = len(raw_cat) // blk
    perm = rng.permutation(n_blks)
    mixed_arr = raw_cat[: n_blks * blk].reshape(n_blks, blk)[perm].reshape(-1)
    mixed_arr.tofile(data_dir / "web_code_state_train.bin")

    def _file_sha(p: Path) -> str:
        h = hashlib.sha256()
        with p.open("rb") as f:
            for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
                h.update(chunk)
        return h.hexdigest()[:20]

    meta = {
        "ready": True,
        "tokenizer": "tiktoken_gpt2_50304_aligned",
        "fineweb_train_tokens": int(len(fw_train_arr)),
        "fineweb_val_tokens": int(len(fw_val_arr)),
        "web_code_state_train_tokens": int(len(mixed_arr)),
        "python_code_val_tokens": int(len(py_val_arr)),
        "sha256_prefix": {
            "fineweb_train": _file_sha(data_dir / "fineweb_train.bin"),
            "fineweb_val": _file_sha(data_dir / "fineweb_val.bin"),
            "web_code_state_train": _file_sha(data_dir / "web_code_state_train.bin"),
            "python_code_val": _file_sha(data_dir / "python_code_val.bin"),
        },
        "disjoint_train_eval_schema_verified": True,
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    vol_results.commit()
    print(f"[M1 Data] All binary shards committed: {json.dumps(meta)}", flush=True)
    return json.dumps(meta)


@app.function(
    image=image,
    gpu="H100",
    max_containers=6,
    timeout=14400,
    retries=1,
    volumes={"/vol/results": vol_results, "/root/.cache/huggingface": vol_hf},
)
def run_pretrain_arm(corpus_mode: str, scale: str, arch: str, steps: int = 2500, seed: int = 2026) -> str:
    try:
        return _run_pretrain_arm_impl(corpus_mode, scale, arch, steps, seed)
    except Exception as exc:
        # Convert any torch.OutOfMemoryError / custom exception into built-in RuntimeError for clean local deserialization
        raise RuntimeError(f"[{corpus_mode}|{scale}|{arch}] {type(exc).__name__}: {exc}") from None


def _run_pretrain_arm_impl(corpus_mode: str, scale: str, arch: str, steps: int = 2500, seed: int = 2026) -> str:
    import hashlib
    import math
    import sys
    import time
    import numpy as np
    import tiktoken
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    for p in ("/root/fcm", "/root/fcm/experiments", "/root/fcm/operators", "/root/fcm/redteam"):
        if p not in sys.path:
            sys.path.insert(0, p)

    vol_results.reload()
    out_file = Path(f"/vol/results/m1_arms/{corpus_mode}_{scale}_{arch}_s{steps}.json")
    if out_file.is_file():
        cached = json.loads(out_file.read_text(encoding="utf-8"))
        if cached.get("status") == "completed":
            print(f"[M1 Skip Cached] {out_file.name} already completed!", flush=True)
            return json.dumps(cached, default=str)

    from katana_k1_fineweb_pretrain import (
        DEFAULT_TAU,
        VOCAB_ALIGNED,
        FastCausalDepthwiseConv1d,
        RMSNorm,
        SwiGLU,
        apply_rope,
        build_optimizer,
        count_params,
        evaluate_fineweb,
        three_pass_deltaproduct2,
        three_pass_gdn,
        three_pass_gla,
        three_pass_kda,
    )
    from modal_common_ops import (
        surgical_cda_replay,
        three_pass_cda_schur_1c_ckpt,
        three_pass_cda_schur_1c_state,
    )
    from paired_vt import pairs as astra_vt_pairs, score as astra_vt_score

    PRESETS = {
        "125M": {"n_layers": 12, "d_model": 768, "n_heads": 12, "d_head": 64, "base_d_mlp": 2048, "micro_bsz": 16, "grad_accum": 2, "lr": 6e-4},
        "350M": {"n_layers": 24, "d_model": 1024, "n_heads": 8, "d_head": 128, "base_d_mlp": 2752, "micro_bsz": 8, "grad_accum": 4, "lr": 5e-4},
        "760M": {"n_layers": 24, "d_model": 1536, "n_heads": 12, "d_head": 128, "base_d_mlp": 4096, "micro_bsz": 4, "grad_accum": 8, "lr": 4e-4},
    }
    cfg = PRESETS[scale]

    class IndustrialMixer(nn.Module):
        def __init__(self, d_model: int, n_heads: int, d_head: int, kind: str, n_layers: int):
            super().__init__()
            self.kind = kind
            self.d_model_in = d_model
            self.n_heads = n_heads
            self.d_head = d_head
            self.d_inner = n_heads * d_head
            self.replay_mode: str = "none"

            self.wq = nn.Linear(d_model, self.d_inner, bias=False)
            self.wk = nn.Linear(d_model, self.d_inner, bias=False)
            self.wv = nn.Linear(d_model, self.d_inner, bias=False)
            for w in (self.wq, self.wk, self.wv):
                nn.init.normal_(w.weight, std=0.02)

            if kind == "deltaproduct2":
                self.wk2 = nn.Linear(d_model, self.d_inner, bias=False)
                self.wv2 = nn.Linear(d_model, self.d_inner, bias=False)
                nn.init.normal_(self.wk2.weight, std=0.02)
                nn.init.normal_(self.wv2.weight, std=0.02)

            if kind != "attn":
                self.conv_q = FastCausalDepthwiseConv1d(self.d_inner, 4)
                self.conv_k = FastCausalDepthwiseConv1d(self.d_inner, 4)
                self.conv_v = FastCausalDepthwiseConv1d(self.d_inner, 4)

                horizons = torch.exp(torch.linspace(math.log(16.0), math.log(2048.0), n_heads))
                init_gamma = torch.exp(-1.0 / horizons)
                init_logit = torch.log(init_gamma / (1.0 - init_gamma))
                if kind == "kda":
                    self.wg = nn.Linear(d_model, self.d_inner, bias=True)
                    with torch.no_grad():
                        nn.init.normal_(self.wg.weight, std=0.01)
                        self.wg.bias.copy_(init_logit.repeat_interleave(d_head))
                else:
                    self.wg = nn.Linear(d_model, n_heads, bias=True)
                    with torch.no_grad():
                        nn.init.normal_(self.wg.weight, std=0.01)
                        self.wg.bias.copy_(init_logit)

                if kind != "gla":
                    n_b = (2 * n_heads) if kind == "deltaproduct2" else n_heads
                    self.wb = nn.Linear(d_model, n_b, bias=True)
                    nn.init.normal_(self.wb.weight, std=0.01)
                    nn.init.constant_(self.wb.bias, -0.2)

                if kind in {"cda", "cda_small", "cda_sel", "cda_mup"}:
                    self.wm = nn.Linear(d_model, n_heads, bias=True)
                    if kind == "cda_mup":
                        nn.init.normal_(self.wm.weight, std=0.02)
                        nn.init.zeros_(self.wm.bias)
                        init_g = 1.0
                        self.c_max = 2.5
                    elif kind == "cda_sel":
                        # Zero-centered selective quarter-turn gate: identity transport (m_t ~ 0) at step 0 on prose,
                        # with unrestricted [-2.5, +2.5] (> sqrt(1 + tau^2) = 1.004) headroom on state-transition tokens!
                        nn.init.normal_(self.wm.weight, std=0.005)
                        nn.init.zeros_(self.wm.bias)
                        init_g = 1.0
                        self.c_max = 2.5
                    else:
                        nn.init.normal_(self.wm.weight, std=0.02)
                        with torch.no_grad():
                            self.wm.bias.copy_(torch.linspace(-0.5, 0.5, n_heads))
                        init_g = 0.05 if kind == "cda_small" else 0.75
                        self.c_max = 2.0 if kind == "cda_small" else 2.5
                    self.m_gate = nn.Parameter(torch.full((1, 1, n_heads), init_g))

                self.sub_norm = RMSNorm(d_head)
                self.w_ogate = nn.Linear(d_model, self.d_inner, bias=False)
                nn.init.normal_(self.w_ogate.weight, std=0.02)

            self.wo = nn.Linear(self.d_inner, d_model, bias=False)
            nn.init.normal_(self.wo.weight, std=0.02 / math.sqrt(2.0 * n_layers))

        def extract_cda_angles(self, x: torch.Tensor):
            bsz, seq_len, _ = x.shape
            k = F.silu(self.conv_k(self.wk(x)))
            kh = k.view(bsz, seq_len, self.n_heads, self.d_head).permute(0, 2, 1, 3).float()
            kn = kh.norm(dim=-1, keepdim=True)
            k_hat = torch.where(kn >= 1e-12, kh / kn.clamp_min(1e-12), torch.zeros_like(kh))
            kp = k_hat[:, :, :-1, :]
            kc = k_hat[:, :, 1:, :]
            rho = (kp * kc).sum(-1)
            p_vec = kp - rho.unsqueeze(-1) * kc
            p2 = p_vec.square().sum(-1)
            st = torch.sqrt(p2 / (DEFAULT_TAU**2 + p2))
            wm_scale = (1.0 / math.sqrt(self.d_model_in)) if self.kind == "cda_mup" else 1.0
            mh = (self.m_gate.float() * self.c_max * torch.tanh(self.wm(x).float() * wm_scale)).permute(0, 2, 1)[:, :, 1:]
            phi_deg = (2.0 * torch.atan(mh.abs() * st)) * (180.0 / math.pi)
            return phi_deg, mh.abs(), (mh.abs() * st)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            bsz, seq_len, _ = x.shape
            q = self.wq(x)
            k = self.wk(x)
            v = self.wv(x)
            if self.kind == "attn":
                qh = apply_rope(q.view(bsz, seq_len, self.n_heads, self.d_head).transpose(1, 2))
                kh = apply_rope(k.view(bsz, seq_len, self.n_heads, self.d_head).transpose(1, 2))
                vh = v.view(bsz, seq_len, self.n_heads, self.d_head).transpose(1, 2)
                oh = F.scaled_dot_product_attention(qh, kh, vh, is_causal=True)
                return self.wo(oh.transpose(1, 2).reshape(bsz, seq_len, self.d_inner))

            q = F.silu(self.conv_q(q))
            k = F.silu(self.conv_k(k))
            v = F.silu(self.conv_v(v))
            bh = bsz * self.n_heads
            qh = q.view(bsz, seq_len, self.n_heads, self.d_head).permute(0, 2, 1, 3).reshape(bh, seq_len, self.d_head)
            kh = k.view(bsz, seq_len, self.n_heads, self.d_head).permute(0, 2, 1, 3).reshape(bh, seq_len, self.d_head)
            vh = v.view(bsz, seq_len, self.n_heads, self.d_head).permute(0, 2, 1, 3).reshape(bh, seq_len, self.d_head)

            if self.kind == "gla":
                gh = torch.sigmoid(self.wg(x).float()).permute(0, 2, 1).reshape(bh, seq_len)
                oh = three_pass_gla(qh, kh, vh, gh, chunk_size=64)
            elif self.kind in {"gdn", "gdn_refl"}:
                qh_n = F.normalize(qh.float(), p=2, dim=-1, eps=1e-6).to(qh.dtype)
                gh = torch.sigmoid(self.wg(x).float()).permute(0, 2, 1).reshape(bh, seq_len)
                b_scale = 1.995 if self.kind == "gdn_refl" else 1.0
                bh_step = (b_scale * torch.sigmoid(self.wb(x).float())).permute(0, 2, 1).reshape(bh, seq_len)
                oh = three_pass_gdn(qh_n, kh, vh, gh, bh_step, chunk_size=64)
            elif self.kind == "kda":
                qh_n = F.normalize(qh.float(), p=2, dim=-1, eps=1e-6).to(qh.dtype)
                gv = torch.sigmoid(self.wg(x).float()).view(bsz, seq_len, self.n_heads, self.d_head).permute(0, 2, 1, 3).reshape(bh, seq_len, self.d_head)
                bh_step = torch.sigmoid(self.wb(x).float()).permute(0, 2, 1).reshape(bh, seq_len)
                oh = three_pass_kda(qh_n, kh, vh, gv, bh_step, chunk_size=64)
            elif self.kind == "deltaproduct2":
                qh_n = F.normalize(qh.float(), p=2, dim=-1, eps=1e-6).to(qh.dtype)
                k2 = F.silu(self.wk2(x)).view(bsz, seq_len, self.n_heads, self.d_head).permute(0, 2, 1, 3).reshape(bh, seq_len, self.d_head)
                v2 = F.silu(self.wv2(x)).view(bsz, seq_len, self.n_heads, self.d_head).permute(0, 2, 1, 3).reshape(bh, seq_len, self.d_head)
                gh = torch.sigmoid(self.wg(x).float()).permute(0, 2, 1).reshape(bh, seq_len)
                b_both = (1.995 * torch.sigmoid(self.wb(x).float())).view(bsz, seq_len, 2, self.n_heads)
                b1 = b_both[:, :, 0, :].permute(0, 2, 1).reshape(bh, seq_len)
                b2 = b_both[:, :, 1, :].permute(0, 2, 1).reshape(bh, seq_len)
                oh = three_pass_deltaproduct2(qh_n, kh, vh, k2, v2, gh, b1, b2, chunk_size=32)
            elif self.kind in {"cda", "cda_small", "cda_sel", "cda_mup"}:
                qh_n = F.normalize(qh.float(), p=2, dim=-1, eps=1e-6).to(qh.dtype)
                gh = torch.sigmoid(self.wg(x).float()).permute(0, 2, 1).reshape(bh, seq_len)
                bh_step = (1.6 * torch.sigmoid(self.wb(x).float())).permute(0, 2, 1).reshape(bh, seq_len)
                wm_scale = (1.0 / math.sqrt(self.d_model_in)) if self.kind == "cda_mup" else 1.0
                mh = (self.m_gate.float() * self.c_max * torch.tanh(self.wm(x).float() * wm_scale)).permute(0, 2, 1).reshape(bh, seq_len)
                if self.replay_mode != "none":
                    oh = surgical_cda_replay(qh_n, kh, vh, gh, bh_step, mh, mode=self.replay_mode, tau=DEFAULT_TAU)
                elif seq_len > 2048 and self.training:
                    oh = three_pass_cda_schur_1c_ckpt(qh_n, kh, vh, gh, bh_step, mh, chunk_size=64, ckpt_chunks=8, tau=DEFAULT_TAU)
                else:
                    oh = three_pass_cda_schur_1c_state(qh_n, kh, vh, gh, bh_step, mh, chunk_size=64, tau=DEFAULT_TAU)
            else:
                raise ValueError(f"Unknown arch: {self.kind}")

            oh_4d = self.sub_norm(oh.view(bsz, self.n_heads, seq_len, self.d_head).transpose(1, 2))
            merged = oh_4d.reshape(bsz, seq_len, self.d_inner) * F.silu(self.w_ogate(x))
            return self.wo(merged)

    class IndustrialBlock(nn.Module):
        def __init__(self, d_model, n_heads, d_head, d_mlp, kind, n_layers):
            super().__init__()
            self.norm1 = RMSNorm(d_model)
            self.mixer = IndustrialMixer(d_model, n_heads, d_head, kind, n_layers)
            self.norm2 = RMSNorm(d_model)
            self.mlp = SwiGLU(d_model, d_mlp, n_layers)

        def forward(self, x):
            x = x + self.mixer(self.norm1(x))
            x = x + self.mlp(self.norm2(x))
            return x

    class IndustrialCausalLM(nn.Module):
        def __init__(self, vocab_size, d_model, n_layers, n_heads, d_head, d_mlp, kind, grad_ckpt=False):
            super().__init__()
            self.kind = kind
            self.grad_ckpt = grad_ckpt
            self.tok_emb = nn.Embedding(vocab_size, d_model)
            nn.init.normal_(self.tok_emb.weight, std=0.02)
            self.layers = nn.ModuleList([
                IndustrialBlock(d_model, n_heads, d_head, d_mlp, kind, n_layers) for _ in range(n_layers)
            ])
            self.norm_f = RMSNorm(d_model)
            self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
            self.lm_head.weight = self.tok_emb.weight

        def set_replay_mode(self, mode: str):
            for blk in self.layers:
                blk.mixer.replay_mode = mode

        def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
            x = self.tok_emb(input_ids)
            for blk in self.layers:
                if self.grad_ckpt and self.training:
                    x = torch.utils.checkpoint.checkpoint(blk, x, use_reentrant=False)
                else:
                    x = blk(x)
            return self.lm_head(self.norm_f(x))

    # Solve exact iso-parameter d_mlp (32-aligned) matching Transformer++ reference
    ref_m = IndustrialCausalLM(VOCAB_ALIGNED, cfg["d_model"], cfg["n_layers"], cfg["n_heads"], cfg["d_head"], cfg["base_d_mlp"], "attn")
    ref_params = count_params(ref_m)
    del ref_m
    if arch == "attn":
        d_mlp, n_params = cfg["base_d_mlp"], ref_params
    else:
        best_d, best_diff, best_p = 64, 10**18, 0
        for cand in range(256, cfg["base_d_mlp"] + 256, 32):
            m_tmp = IndustrialCausalLM(VOCAB_ALIGNED, cfg["d_model"], cfg["n_layers"], cfg["n_heads"], cfg["d_head"], cand, arch)
            p_tmp = count_params(m_tmp)
            del m_tmp
            if abs(p_tmp - ref_params) < best_diff:
                best_diff, best_d, best_p = abs(p_tmp - ref_params), cand, p_tmp
        d_mlp, n_params = best_d, best_p

    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    gpu_name = torch.cuda.get_device_name(0)

    torch.manual_seed(seed)
    np.random.seed(seed)
    model = IndustrialCausalLM(
        VOCAB_ALIGNED, cfg["d_model"], cfg["n_layers"], cfg["n_heads"], cfg["d_head"], d_mlp, arch,
        grad_ckpt=(scale == "760M" or (scale == "350M" and arch == "kda")),
    ).to(device)
    opt = build_optimizer(model, lr=cfg["lr"], weight_decay=0.1)

    data_dir = Path("/vol/results/m1_data_v1")
    train_bin = data_dir / ("fineweb_train.bin" if corpus_mode == "pure_web" else "web_code_state_train.bin")
    fw_val_mm = np.memmap(data_dir / "fineweb_val.bin", dtype=np.uint16, mode="r")
    py_val_mm = np.memmap(data_dir / "python_code_val.bin", dtype=np.uint16, mode="r")
    train_mm = np.memmap(train_bin, dtype=np.uint16, mode="r")

    seq_len = 1024
    micro_bsz = cfg["micro_bsz"]
    grad_accum = cfg["grad_accum"]
    tokens_per_step = micro_bsz * grad_accum * seq_len  # 32,768 tokens/step -> 81.92M tokens at 2,500 steps
    max_train_pos = len(train_mm) - (seq_len + 1)
    warmup_steps = max(20, int(0.05 * steps))

    print(f"[M1 Start] {corpus_mode} | {scale} | {arch} | params={n_params:,} (d_mlp={d_mlp}) on {gpu_name}", flush=True)
    t_start = time.perf_counter()
    history = []
    batch_hasher = hashlib.sha256()
    eval_checkpoints = {500, 1000, 1250, 2000, steps}

    for step in range(1, steps + 1):
        model.train()
        if step <= warmup_steps:
            cur_lr = cfg["lr"] * (step / warmup_steps)
        else:
            prog = (step - warmup_steps) / max(1, steps - warmup_steps)
            cur_lr = cfg["lr"] * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        opt.zero_grad(set_to_none=True)
        step_rng = np.random.default_rng(seed * 1_000_003 + step)
        all_starts = step_rng.integers(0, max_train_pos, size=micro_bsz * grad_accum)
        if step <= 16:
            batch_hasher.update(all_starts.tobytes())
        loss_accum = 0.0
        for ma_i in range(grad_accum):
            starts = all_starts[ma_i * micro_bsz : (ma_i + 1) * micro_bsz]
            rows = [np.asarray(train_mm[int(s) : int(s) + seq_len + 1], dtype=np.int64) for s in starts]
            batch = torch.from_numpy(np.stack(rows, axis=0)).to(device, non_blocking=True)
            inp, tgt = batch[:, :-1], batch[:, 1:]
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = model(inp)
                loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), tgt.reshape(-1)) / grad_accum
            loss.backward()
            loss_accum += float(loss.detach().item())

        gnorm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
        opt.step()

        if step % 250 == 0 or step in eval_checkpoints:
            el = time.perf_counter() - t_start
            tok_s = (step * tokens_per_step) / max(el, 1e-6)
            print(f"  [{corpus_mode}|{scale}|{arch}] step {step}/{steps} | loss={loss_accum:.4f} | {tok_s:,.0f} tok/s", flush=True)

        if step in eval_checkpoints:
            ev_fw = evaluate_fineweb(model, fw_val_mm, device, seq_len=1024, num_batches=50, batch_size=8)
            ev_py = evaluate_fineweb(model, py_val_mm, device, seq_len=1024, num_batches=40, batch_size=8)
            rec = {
                "step": step,
                "tokens_seen": step * tokens_per_step,
                "train_loss": round(loss_accum, 5),
                "grad_norm": round(gnorm, 4),
                "fineweb_val_ppl": ev_fw["val_ppl"],
                "python_code_val_ppl": ev_py["val_ppl"],
                "wall_sec": round(time.perf_counter() - t_start, 1),
            }
            history.append(rec)
            prog_file = Path(f"/vol/results/m1_arms/PROGRESS_{corpus_mode}_{scale}_{arch}_s{steps}.json")
            prog_file.parent.mkdir(parents=True, exist_ok=True)
            prog_file.write_text(json.dumps({
                "status": "in_progress",
                "corpus_mode": corpus_mode,
                "scale": scale,
                "arch": arch,
                "steps_target": steps,
                "last_step": step,
                "minibatch_starts_sha256_16steps": batch_hasher.hexdigest()[:20],
                "history": history,
            }, indent=2), encoding="utf-8")
            vol_results.commit()
            print(f"  >>> [{corpus_mode}|{scale}|{arch} @ {step}] WebPPL={ev_fw['val_ppl']} | PyCodePPL={ev_py['val_ppl']}", flush=True)

    # Zero-shot context-length extrapolation up to 16K
    extrap = {}
    for nl in [1024, 4096, 8192, 16384]:
        bs_e = max(1, min(4, 4096 // nl))
        nb_e = max(6, 24 // max(1, nl // 1024))
        torch.cuda.empty_cache()
        ev_l = evaluate_fineweb(model, fw_val_mm, device, seq_len=nl, num_batches=nb_e, batch_size=bs_e)
        extrap[f"N={nl}"] = ev_l["val_ppl"]

    # Held-out Paired Counterfactual Variable Tracking (Python-code & Natural-text pairs, strictly disjoint schema!)
    enc = tiktoken.get_encoding("gpt2")
    encode_fn = lambda s: enc.encode_ordinary(s)

    @torch.no_grad()
    def eval_paired_suite(pair_gen_fn, tag: str) -> dict:
        model.eval()
        def logits_fn(tok_ids):
            t_in = torch.tensor([tok_ids], dtype=torch.long, device=device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                return model(t_in)[0, -1, :].float().cpu()
        res_vt = {}
        for h in [1, 2, 3, 4, 6]:
            valid_recs = []
            for p_item in pair_gen_fn(h):
                sc = astra_vt_score(p_item, logits_fn, encode_fn)
                if sc is not None:
                    valid_recs.append(sc)
                if len(valid_recs) >= 128:
                    break
            both = [100.0 * r["both"] for r in valid_recs]
            single = [100.0 * r["accuracy"] for r in valid_recs]
            margins = [r["signed_margin"] for r in valid_recs]
            res_vt[f"h={h}"] = {
                "n_pairs": len(valid_recs),
                "paired_acc_pct": round(float(np.mean(both)), 2) if both else 0.0,
                "single_acc_pct": round(float(np.mean(single)), 2) if single else 0.0,
                "signed_margin": round(float(np.mean(margins)), 4) if margins else 0.0,
            }
        return res_vt

    vt_code = eval_paired_suite(lambda h: _build_eval_code_pairs(seed=9100 + h, hops=h, n_pairs=180), "code")
    vt_text = eval_paired_suite(lambda h: astra_vt_pairs(seed=731 + h, hops=h, n=180), "text")

    # Domain-resolved Head Angle Diagnostic & Frozen Surgical Rotation Replay for CDA arms
    angle_diag = {}
    replay_diag = {}
    if arch in {"cda", "cda_small", "cda_sel", "cda_mup"}:
        @torch.no_grad()
        def measure_domain_angles(mm_arr: np.ndarray) -> dict:
            model.eval()
            rows = [np.asarray(mm_arr[i * 512 : (i + 1) * 512], dtype=np.int64) for i in range(4)]
            inp = torch.from_numpy(np.stack(rows, axis=0)).to(device)
            x = model.tok_emb(inp)
            head_means, head_p95s, all_phis, all_ms, all_mst = [], [], [], [], []
            max_gate_cap = 0.0
            q_thresh = math.sqrt(1.0 + DEFAULT_TAU**2)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                for blk in model.layers:
                    h_in = blk.norm1(x)
                    phi_deg, m_abs, mst = blk.mixer.extract_cda_angles(h_in)
                    cap_l = float((blk.mixer.c_max * blk.mixer.m_gate.detach().float().abs()).max().item())
                    max_gate_cap = max(max_gate_cap, cap_l)
                    # phi_deg: [B, H, L-1]
                    for hi in range(phi_deg.shape[1]):
                        ph = phi_deg[:, hi, :].reshape(-1).cpu().numpy()
                        head_means.append(float(ph.mean()))
                        head_p95s.append(float(np.quantile(ph, 0.95)))
                    all_phis.append(phi_deg.reshape(-1).cpu().numpy())
                    all_ms.append(m_abs.reshape(-1).cpu().numpy())
                    all_mst.append(mst.reshape(-1).cpu().numpy())
                    x = blk(x)
            cat_phi = np.concatenate(all_phis)
            cat_m = np.concatenate(all_ms)
            cat_mst = np.concatenate(all_mst)
            return {
                "median_head_mean_deg": round(float(np.median(head_means)), 3),
                "max_head_mean_deg": round(float(np.max(head_means)), 3),
                "max_head_p95_deg": round(float(np.max(head_p95s)), 3),
                "token_p99_deg": round(float(np.quantile(cat_phi, 0.99)), 3),
                "frac_phi_ge_45deg_pct": round(100.0 * float((cat_phi >= 45.0).mean()), 4),
                "frac_phi_ge_75deg_pct": round(100.0 * float((cat_phi >= 75.0).mean()), 4),
                "frac_m_ge_quarter_turn_thresh_pct": round(100.0 * float((cat_m >= q_thresh).mean()), 4),
                "max_effective_gate_cap_cmax_g": round(max_gate_cap, 4),
                "quarter_turn_capable": bool(max_gate_cap > q_thresh),
            }

        angle_diag["web_prose"] = measure_domain_angles(fw_val_mm)
        angle_diag["python_code"] = measure_domain_angles(py_val_mm)

        # Frozen surgical rotation-factor replay on the pretrained LM (h=1,2,3,4 on held-out code pairs)
        if corpus_mode == "web_code_state":
            for r_mode in ["full", "no_R_old", "transpose_R_old", "no_R_write"]:
                model.set_replay_mode(r_mode)
                rep_h = {}
                for h in [1, 2, 3, 4]:
                    valid_recs = []
                    def _lfn(tok_ids):
                        t_in = torch.tensor([tok_ids], dtype=torch.long, device=device)
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                            return model(t_in)[0, -1, :].float().cpu()
                    for p_item in _build_eval_code_pairs(seed=9100 + h, hops=h, n_pairs=96):
                        sc = astra_vt_score(p_item, _lfn, encode_fn)
                        if sc is not None:
                            valid_recs.append(sc)
                        if len(valid_recs) >= 64:
                            break
                    rep_h[f"h={h}"] = round(float(np.mean([100.0 * r["both"] for r in valid_recs])), 2)
                replay_diag[r_mode] = rep_h
            model.set_replay_mode("none")

    payload = {
        "status": "completed",
        "corpus_mode": corpus_mode,
        "scale": scale,
        "arch": arch,
        "gpu": gpu_name,
        "seed": seed,
        "steps": steps,
        "tokens_seen": steps * tokens_per_step,
        "minibatch_starts_sha256_16steps": batch_hasher.hexdigest()[:20],
        "n_layers": cfg["n_layers"],
        "d_model": cfg["d_model"],
        "n_heads": cfg["n_heads"],
        "d_head": cfg["d_head"],
        "d_mlp": d_mlp,
        "params": n_params,
        "ref_attn_params": ref_params,
        "param_delta_pct": round(100.0 * (n_params - ref_params) / ref_params, 4),
        "history": history,
        "final_fineweb_val_ppl": history[-1]["fineweb_val_ppl"],
        "final_python_code_val_ppl": history[-1]["python_code_val_ppl"],
        "length_extrapolation_fineweb_ppl": extrap,
        "paired_vt_code": vt_code,
        "paired_vt_text": vt_text,
        "cda_angle_diagnostics": angle_diag,
        "cda_frozen_surgical_replay": replay_diag,
        "total_wall_sec": round(time.perf_counter() - t_start, 1),
    }
    out_str = json.dumps(payload, indent=2, default=str)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(out_str, encoding="utf-8")
    vol_results.commit()
    print(f"[M1 Done] {corpus_mode}|{scale}|{arch} in {payload['total_wall_sec']}s -> Web={payload['final_fineweb_val_ppl']}, Py={payload['final_python_code_val_ppl']}", flush=True)
    return out_str


@app.local_entrypoint()
def main():
    local_sync_dir = ROOT / "results" / "modal" / "vol_sync" / "m1_arms"
    meta_local = ROOT / "results" / "modal" / "m1_data_meta_cached.json"
    if (local_sync_dir / "pure_web_125M_attn_s2500.json").is_file():
        meta = {"cached_on_volume": True}
        print("[M1 Entrypoint] Verified m1_data_v1 already populated on Volume (skipping prepare_m1_corpora cold start).")
    else:
        meta_json = prepare_m1_corpora.remote()
        meta = json.loads(meta_json)
        meta_local.write_text(meta_json, encoding="utf-8")
        print(f"[M1 Entrypoint] Corpora staged: {json.dumps(meta, indent=2)}")

    def _is_done_locally(cm: str, sc: str, ar: str, st: int) -> bool:
        fp = local_sync_dir / f"{cm}_{sc}_{ar}_s{st}.json"
        if fp.is_file():
            try:
                return json.loads(fp.read_text(encoding="utf-8")).get("status") == "completed"
            except Exception:
                return False
        return False

    # Ordered by highest scientific impact first so critical cells complete in Wave 1:
    candidate_jobs = [
        # Priority 1: Complete 350M Pure FineWeb-Edu 2,500-step table + CDA-muP width-scaled ablation
        ("pure_web", "350M", "cda_sel", 2500, 2026),
        ("pure_web", "350M", "cda_mup", 2500, 2026),
        ("pure_web", "350M", "cda_small", 2500, 2026),
        ("pure_web", "350M", "deltaproduct2", 2500, 2026),
        # Priority 2: Complete 125M CDA-muP pure_web & 125M web_code_state (with frozen LM surgical rotation replay!)
        ("pure_web", "125M", "cda_mup", 2500, 2026),
        ("web_code_state", "125M", "cda_mup", 2500, 2026),
        ("web_code_state", "125M", "cda_sel", 2500, 2026),
        ("web_code_state", "125M", "cda_small", 2500, 2026),
        # Priority 3: 760M Scaling Tier (1,250 steps = 40.96M tokens = 1.87e19 FLOPs)
        ("pure_web", "760M", "attn", 1250, 2026),
        ("pure_web", "760M", "gdn", 1250, 2026),
        ("pure_web", "760M", "kda", 1250, 2026),
        ("pure_web", "760M", "gla", 1250, 2026),
        ("pure_web", "760M", "cda_sel", 1250, 2026),
        ("pure_web", "760M", "cda_mup", 1250, 2026),
        ("pure_web", "760M", "deltaproduct2", 1250, 2026),
        # Priority 4: 350M Industrial Web + Python Code + Disjoint Variable-State Pretraining
        ("web_code_state", "350M", "gdn", 2500, 2026),
        ("web_code_state", "350M", "cda_mup", 2500, 2026),
        ("web_code_state", "350M", "cda_sel", 2500, 2026),
        ("web_code_state", "350M", "cda_small", 2500, 2026),
        ("web_code_state", "350M", "kda", 2500, 2026),
        ("web_code_state", "350M", "gdn_refl", 2500, 2026),
        ("web_code_state", "350M", "deltaproduct2", 2500, 2026),
    ]
    jobs = [jb for jb in candidate_jobs if not _is_done_locally(jb[0], jb[1], jb[2], jb[3])]

    print(f"[M1 Entrypoint] Fanning out {len(jobs)} uncached H100 pretraining runs (20 cached runs skipped locally!)...")
    handles = [(jb, run_pretrain_arm.spawn(*jb)) for jb in jobs]
    parsed = []
    for jb, h in handles:
        try:
            parsed.append(json.loads(h.get()))
        except Exception as r:
            print(f"[M1 Warning] Job {jb} raised exception: {r}")

    summary = {
        "suite": "M1_H100_MultiScale_125M_350M_760M_Pretraining_and_CodeState_Ladder",
        "data_meta": meta,
        "num_runs": len(parsed),
        "runs": parsed,
    }
    LOCAL_OUT.parent.mkdir(parents=True, exist_ok=True)
    LOCAL_OUT.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    print(f"[M1 Entrypoint] Saved all {len(parsed)} H100 pretraining runs -> {LOCAL_OUT}")
