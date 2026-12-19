# Linear Attention Needs State Rotation

<p align="center">
  <a href="arxiv_paper/main.pdf"><img src="https://img.shields.io/badge/Monograph-50%20Pages%20(PDF)-b31b1b?style=flat-square&logo=adobeacrobatreader&logoColor=white" alt="Monograph PDF"></a>
  <a href="paper/main.pdf"><img src="https://img.shields.io/badge/Conference%20Edition-45%20Pages%20(PDF)-1f4e78?style=flat-square" alt="Conference PDF"></a>
  <a href="operators/triton_fcm_kernels.py"><img src="https://img.shields.io/badge/Kernels-PyTorch%20%26%20CUDA%20Triton-ee4c2c?style=flat-square&logo=pytorch&logoColor=white" alt="PyTorch & Triton"></a>
  <a href="results/modal/"><img src="https://img.shields.io/badge/Benchmarks-H100%20%26%202xH100%20Verified-76b900?style=flat-square&logo=nvidia&logoColor=white" alt="H100 Verified"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-0f6d5c?style=flat-square" alt="MIT License"></a>
</p>
<!-- Once alphaXiv / arXiv / Hugging Face URLs are live, uncomment and replace XXXX.XXXXX:
<p align="center">
  <a href="https://arxiv.org/abs/XXXX.XXXXX"><img src="https://img.shields.io/badge/arXiv-XXXX.XXXXX-b31b1b?style=flat-square&logo=arxiv" alt="arXiv"></a>
  <a href="https://alphaxiv.org/abs/XXXX.XXXXX"><img src="https://img.shields.io/badge/alphaXiv-Discussion-6b4fbb?style=flat-square" alt="alphaXiv"></a>
  <a href="https://huggingface.co/papers/XXXX.XXXXX"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Paper-ffd21e?style=flat-square" alt="Hugging Face Paper"></a>
</p>
-->

<p align="center">
  <b>Xiaoyu Li</b><br>
  University of New South Wales &nbsp;·&nbsp; <a href="mailto:xiaoyu.li2@unsw.edu.au"><code>xiaoyu.li2@unsw.edu.au</code></a>
</p>

<p align="center">
  <a href="#1-structural-bottlenecks-across-prior-linear-attention-families">Taxonomy</a> &nbsp;·&nbsp;
  <a href="#2-cayley-delta-attention-cda--arithmetic-tensor-geometry-bridge">CDA Operator &amp; ATG Bridge</a> &nbsp;·&nbsp;
  <a href="#3-headline-empirical-results">H100 Results (125M–760M &amp; 7B–32.8B)</a> &nbsp;·&nbsp;
  <a href="#4-quickstart-pytorch-reference-c--c-schur-prefill--o1-stateful-decode">Quickstart</a> &nbsp;·&nbsp;
  <a href="#5-reproducing-theorems-benchmarks--building-the-monograph">Reproduction</a> &nbsp;·&nbsp;
  <a href="#7-citation">Citation</a>
</p>

<p align="center">
  <img src="assets/fig1_whiteboard_sketchnote.png" width="100%" alt="Cayley Delta Attention Overview">
</p>

> **TL;DR — Why Linear Attention Needs State Rotation:**
> 1. **Mathematical Necessity (`Theorem 2.2`):** Every local symmetric positive-semidefinite (`PSD`) fast-weight rule (`DeltaNet`, `Longhorn`, `Gated DeltaNet`) loses $\ge 75\%$ of squared pointer signal energy per orthogonal hop ($\eta_h \le 4^{-h}$). A single Householder reflection moves *one* ray, yet remains symmetric and fails every two-value oriented exchange $(X,Y) \mapsto (-Y,X)$ with $\mathrm{NMSE} \ge 1$. Under $\|T\|_{\mathrm{op}} \le 1$, zero swap error forces a **$90^\circ$ quarter-turn rotation** in $\mathrm{SO}(d_k)$.
> 2. **Cayley Delta Attention (`CDA`, `Theorem 3.1`):** Motivated by symmetric-plus-skew fiber transport and dyadic Fitting scale damping in [OpenAI's Arithmetic Tensor Geometry trilogy](https://github.com/openai/math), **CDA** caches **one previous unit key per head** ($+0.78\%$ state at $d_v = 128$), damps the two-key residual at $\tau = 2^{-b/2}$ (capping `BF16` single-key Jacobians at $\tau^{-1} \approx 11.31$), and factors each token update into **one tilted delta step followed by an $\mathrm{SO}(d_k)$ planar rotation**.
> 3. **$8\times$ Smaller Chunk Triangular Solve & `128K` `H100` Scaling (`Theorem 3.4`):** Adjacent two-key planes $(\hat{k}_{t-1}, \hat{k}_t)$ and $(\hat{k}_t, \hat{k}_{t+1})$ share $\hat{k}_t$, confining $C$ rank-$2$ updates to $C+1$ unit keys and collapsing the chunkwise solve from $2C \times 2C$ back to $C \times C$ via a scalar affine scan (`Schur-1C`). Macro-chunk boundary checkpointing (`Ckpt-8`) runs `32B`-width six-input forward+backward at **`128K` context in `19.47 GiB` peak HBM** on `H100-80GB`, while `1,024`-step stateful Triton decode sustains **`87.3%–94.3%` of Gated DeltaNet speed** (up to `4.49M tok/s`).

---

## 1. Structural Bottlenecks Across Prior Linear Attention Families

Stripping away MLPs, residual norms, and short convolutions exposes how one recurrent token update transforms old fast-weight memory $S_{t-1} \in \mathbb{R}^{d_k \times d_v}$:

| Class | Representative Families | Homogeneous Old-State Action $T_t$ | $h$-Hop Local Orthogonal Energy $\eta_h$ | Oriented 2-Slot Swap Error $\mathcal{L}_{\mathrm{swap}}$ | State Bytes / Head (`BF16`, $d_k{=}d_v{=}d$) | State FLOPs / Token |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| **I. Diagonal Decay** | `Linear Attn`, `RetNet`, `Mamba-2`, `GLA`, `HGRN2` | $\gamma_t I$ or $\operatorname{Diag}(g_t)$, $g_{t,i} \in [0,1]$ | $0$ (coord. axes); $\le 4^{-h}$ (local) | $\ge 1$ | $2d^2$ | $2d^2$–$4d^2$ |
| **II. Symmetric PSD Delta** | `DeltaNet`, `Longhorn`, `TTT-Linear`, `GDN` ($\beta_t \le 1$) | $\gamma_t(I - \beta_t \hat{k}_t \hat{k}_t^\top)$ | $\le 4^{-h}$ ($\mathrm{SNR} = \Theta(4^{-h})$) | $\ge 1$ | $2d^2$ | $6d^2$ |
| **III. Single Reflection / Axis Sign** | `Householder-Delta` ($\beta_t \in (1,2]$), real `Signed KDA` | $\gamma_t(I - \beta_t \hat{k}_t \hat{k}_t^\top)$ or $(I - \beta_t \hat{k}_t \hat{k}_t^\top)\operatorname{Diag}(s_t)$ | $1$ (single ray); basis-tied for axis sign | $\ge 1$ (single refl.) | $2d^2$ | $6d^2$ |
| **IV. Nonsymmetric Rank-1 / RLS** | Positive-gate `KDA`, `RWKV-7`, `MesaNet / RLS` | $(I - \beta_t \hat{k}_t \hat{k}_t^\top)D$ or $D + u_t v_t^\top$ ($0 \preceq D \preceq I$) | $\le 4^{-h}$ (pos. `KDA` coord.) | $\ge \tfrac{3-\sqrt{5}}{4}$ ($\ge 1$ at $D{=}I$) | $2d^2$ (`4d^2` RLS) | $6d^2$–$12d^2$ |
| **V. Multi-Factor Reflections** | `DeltaProduct-2` | $\gamma_t \prod_{j=1}^2 (I - \beta_{t,j} \hat{k}_{t,j}\hat{k}_{t,j}^\top)$ | $1$ attainable ($+1$ key/value proj.) | $0$ attainable | $2d^2$ | $10d^2$ |
| **CDA (Ours)** | **Cayley Delta Attention** | $\gamma_t R_t(I - b_t n_{-,t} n_{-,t}^\top)$, $R_t \in \mathrm{SO}(d_k)$ | $\to 1$ as $r_t \downarrow 0, m_t = \sqrt{1+\tau^2}$ | **$0$ attainable** | **$2d(d+1)$ (`+0.78%` at $d{=}128$)** | **$(6 + 4/C)d^2$ (chunk)** |

---

## 2. Cayley Delta Attention (`CDA`) & Arithmetic Tensor Geometry Bridge

### 2.1 Damped Midpoint Cayley Recurrence & Exact Factorization

Given unit-normalized current and cached keys $\hat{k}_t, \hat{k}_{t-1} \in \mathbb{S}^{d_k - 1}$, three per-head scalar gates $(\gamma_t \in (0,1], \beta_t \in [0,2), m_t \in \mathbb{R})$ with $r_t = \beta_t / (2 - \beta_t)$, and precision-matched Fitting damping $\tau = 2^{-b/2}$ ($\tau = 2^{-3.5} \approx 0.0884$ for `BF16`, $b = 7$), **CDA** extracts the damped perpendicular direction

$$p_t = (I - \hat{k}_t \hat{k}_t^\top)\hat{k}_{t-1}, \qquad u_t = \frac{p_t}{\sqrt{\tau^2 + \|p_t\|_2^2}}, \qquad s_t = \|u_t\|_2 < 1,$$

and advances $S_t \in \mathbb{R}^{d_k \times d_v}$ via the Crank–Nicolson midpoint recurrence $(I + G_t)S_t = (I - G_t)\gamma_t S_{t-1} + 2r_t \hat{k}_t v_t^\top$ with $G_t = r_t \hat{k}_t \hat{k}_t^\top + m_t(\hat{k}_t u_t^\top - u_t \hat{k}_t^\top)$. Because $G_t$ has rank at most $2$, $(I + G_t)^{-1}$ resolves in division-free closed form with scalar denominator $\Delta_t = 1 + r_t + m_t^2 s_t^2 \ge 1$:

$$S_t = \gamma_t S_{t-1} - \frac{2}{\Delta_t}\Bigl[\bigl((r_t + m_t^2 s_t^2)\hat{k}_t - m_t u_t\bigr)\bigl(\gamma_t \hat{k}_t^\top S_{t-1} - r_t v_t^\top\bigr) + m_t\bigl(\hat{k}_t + (1 + r_t)m_t u_t\bigr)\bigl(\gamma_t u_t^\top S_{t-1}\bigr)\Bigr], \qquad o_t = S_t^\top q_t.$$

- **Exact Rotation–Delta Factorization (`Theorem 3.1`):** Every homogeneous transition $Q_t = (I + G_t)^{-1}(I - G_t)$ decomposes uniquely as $Q_t = R_t(I - b_t n_{-,t} n_{-,t}^\top)$ where $I - b_t n_{-,t} n_{-,t}^\top$ is a rank-$1$ tilted delta step and $R_t \in \mathrm{SO}(d_k)$ is an exact planar rotation by angle $\phi_t$ with $\cos\phi_t = \frac{1 - m_t^2 s_t^2}{\sqrt{(1 + m_t^2 s_t^2)^2 + 4 r_t^2 m_t^2 s_t^2}}$.
- **Exact Degeneration (`Proposition 3.3`):** Setting $m_t \equiv 0$ recovers **Gated DeltaNet** identically; setting $m_t \equiv 0, \gamma_t \equiv 1$ recovers **DeltaNet**; setting $\beta_t \equiv 0, m_t \equiv 0$ recovers scalar-decay **Linear Attention**.

### 2.2 Conceptual Bridge from OpenAI's Arithmetic Tensor Geometry (`Section 3.1`, `Table 2`)

| Arithmetic Tensor Geometry Concept | Fast-Weight Pathology Exposed | Self-Contained Real-Matrix Construction in CDA |
| :--- | :--- | :--- |
| **1. Pairwise flattening (`cut-rank`) vs. multi-terminal shared-index binding** (*Paper I*) | Full-rank $d_k \times d_v$ state storage still decays as $4^{-h}$ across $h$ local symmetric projections (`Theorem 2.2`) | Oriented transport from cached fiber $\hat{k}_{t-1}$ onto current fiber $\hat{k}_t$, enabling zero-error two-slot exchange $(X,Y)\mapsto(-Y,X)$ |
| **2. Oriented energy-plus-skew functional $J = \mathcal{E} + \beta$ & parallel-transport monodromy** (*Papers II–III*) | Pure symmetric key-value regression ($\nabla_S \frac{1}{2}\|S^\top\hat{k}_t - v_t\|_2^2$) generates only symmetric / reflection updates | Crank–Nicolson midpoint coupling with skew generator $\Omega_t \in \mathfrak{so}(d_k)$, yielding $Q_t = R_t(I - b_t n_{-,t}n_{-,t}^\top)$ (`Theorem 3.1`) |
| **3. Two-error rank on finite grids $2^{-b}\mathbb{Z}$ & active/dormant Fitting scale split** (*Papers I–III*) | Undamped two-key normalization has a $(\sin\theta_t)^{-1}$ Jacobian pole near collinearity, causing `BF16` step-1 `NaN`s (`Theorem 2.4`) | Mantissa-calibrated Fitting damping $\tau_{\mathrm{def}}(b) = 2^{-b/2}$ (`2^{-3.5}` in `BF16`), capping single-key Jacobians at $\tau^{-1} \approx 11.31$ |
| **4. Overlapping interval window generators** (*Paper III, Sec. 12*) | Naive rank-$2$ WY representation inflates intra-chunk triangular inversion to $(2C) \times (2C)$ ($8\times$ cubic GEMM cost) | Shared $(C+1)$-key chunk basis $\widetilde{K}_c$ + scalar-scan $C \times C$ Schur elimination (`Theorem 3.4`, `Algorithm 1`) |

---

## 3. Headline Empirical Results

### 3.1 Causal Proof of Rotational Transport (`SHA256`-Matched Pointer Chains & Frozen Surgical Replay)

<p align="center">
  <img src="assets/fig_causal_pointer_replay.png" width="96%" alt="Matched Multi-Chain Pointer Transport and Frozen Surgical Rotation Replay">
</p>

Under cryptographically matched minibatch streams (`3` seeds, zero short convolution) across `4` interleaved pointer chains (`depths 1–4` trained, `depths 6, 8` zero-shot extrapolated):

| Arm / Surgical Replay on Frozen CDA | Params | 2-Slot Swap NMSE ($\downarrow$) | $h = 1$ (%) | $h = 2$ (%) | $h = 3$ (%) | $h = 4$ (%) | $h = 6$ (0-shot) | $h = 8$ (0-shot) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `GLA` | 3,180 | 1.001591 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| `GDN-PSD` ($\beta \le 1$) | 3,228 | 1.001434 | 43.10 | 10.16 | 3.26 | 1.56 | 1.95 | 1.04 |
| `KDA` (positive diagonal gate) | 4,470 | 0.693966 | 41.41 | 10.55 | 3.12 | 1.82 | 1.69 | 1.17 |
| `Signed KDA` (real $\tanh$ gate + refl.) | 4,470 | 0.001729 | 94.53 | 82.29 | 59.25 | 38.67 | 15.23 | 5.21 |
| `GDN-Refl` ($\beta \in (0, 2)$) | 3,228 | 1.001496 | 94.79 | 82.29 | 59.77 | 40.11 | 14.71 | 5.08 |
| `DeltaProduct-2` (2-factor reflection) | 4,482 | 0.000453 | 98.57 | 92.84 | 82.68 | 68.49 | 39.84 | 22.92 |
| **CDA (Ours)** | **3,234** | **0.000054** | **99.48** | **97.92** | **89.58** | **79.30** | **53.13** | **28.25** |
| *Frozen CDA — Query-path old-state rotation OFF* | 3,234 | — | *6.25* | *7.68* | *9.50* | ***8.21*** | *8.33* | *7.68* |
| *Frozen CDA — Spectator-chain rotations OFF* | 3,234 | — | *99.87* | *100.00* | *100.00* | ***99.87*** | *99.09* | *94.66* |

### 3.2 Matched-`H100` Multi-Scale Pretraining (`125M` $\to$ `350M` $\to$ `760M`) & Zero-Shot Python Code Transfer

<p align="center">
  <img src="assets/fig_h100_scaling.png" width="98%" alt="Matched H100 Language, 128K Peak HBM, and BF16 GSM8K Scaling">
</p>

All runs share matched parameter counts, state sizes, `NVIDIA H100-80GB` GPUs, and deterministic minibatch order (`SHA256` `ffd95572588fcd1bbdcc`):

| Architecture | `125M` Web / `16K` / **Py (0-sh)** | `350M` Web / `16K` / **Py (0-sh)** | `760M` Web / `16K` / **Py (0-sh)** | Learned Median Head Angle (`125M` $\to$ `350M` $\to$ `760M`) |
| :--- | :---: | :---: | :---: | :---: |
| `Transformer++` (Full Softmax) | **61.38** / 237.71 / **46.71** | **55.60** / 135.73 / **65.61** | 90.57 / 169.76 / **230.47** | — |
| **CDA-muP** ($d_{\mathrm{model}}^{-1/2}$, $b_0{=}0$) | 67.08 / 69.07 / 263.93 | **57.32** / **58.88** / 94.01 | 85.89 / 89.66 / 371.57 | $4.16^\circ \to 5.68^\circ \to 5.84^\circ$ |
| `KDA` | 65.19 / 67.39 / **79.57** | 57.61 / 59.13 / 125.78 | 82.39 / **86.26** / 260.54 | — |
| `DeltaProduct-2` | 66.02 / 68.49 / 281.28 | 57.80 / 60.02 / 226.59 | 83.00 / 87.10 / 1047.67 | — |
| `Gated DeltaNet` | **64.73** / **66.83** / 131.92 | 58.16 / 59.76 / 123.20 | 83.77 / 87.45 / 301.17 | — |
| **CDA-Sel** ($b_0{=}0$, full capacity) | 65.50 / 67.69 / 93.35 | 58.20 / 59.64 / **75.75**\* | 91.20 / 95.16 / **230.82** | **$76.90^\circ \to 107.61^\circ \to 114.07^\circ$** |
| `GLA` | 70.54 / 74.06 / 302.31 | 63.28 / 66.38 / 317.81 | **81.77** / 86.32 / 548.67 | — |

*\*At step `2,000`, `350M` **CDA-Sel** reaches **`72.15`** zero-shot Python code perplexity, outperforming full-attention `Transformer++` (`76.93`). On `350M` mixed `FineWeb-Edu + Python Code + Variable-State` pretraining (`SHA256` `baa341fb139914888afb`), **CDA-muP** (`67.77 / 6.43`) and **CDA-Small** (`67.37 / 6.44`) also rank #1 and #2 among all sub-quadratic architectures on in-domain Python perplexity (ahead of `GDN` `6.444`, `KDA` `6.64`, `GDN-Refl` `6.75`, `DeltaProduct-2` `7.20`, and `GLA` `8.83`).*

### 3.3 `7B` $\to$ `8B` $\to$ `32.8B` Matched-`BF16` Hybrid Foundation Models & `128K` `H100` Roofline

<p align="center">
  <img src="assets/fig_systems_conversion.png" width="96%" alt="Decode Parity, Schur Speedup, and Hybrid Conversion Perplexity">
</p>

- **Matched-`BF16` Hybrid Foundation Models (`3:1` & `15:1` linear-to-attention ratios, $3.9\times$–$23.6\times$ `64K` cache reduction, $O(1)$ stateful GSM8K decoding):**
  - **`Qwen2.5-7B BF16` (`1,319` GSM8K items):** **CDA-muP** reaches **`21.08%`** 4-shot / **`29.26%`** 0-shot GSM8K (ahead of `GDN-PSD` `20.24% / 28.20%` and `KDA` `18.88% / 29.04%`; `GDN-Refl` `21.99%`) and **#1 Python Code Variable Tracking (`10.42%` vs. `6.25%` GDN, `4.17%` KDA)**; **CDA-Small** achieves the lowest `3:1` & `15:1` perplexities (`8.10 / 12.90` and `9.43 / 15.16`).
  - **`Qwen3-8B-Base BF16` (`1,319` GSM8K items):** **CDA-Small** ranks **#1 overall on 4-shot GSM8K (`21.76%`**, vs. `21.15%` `KDA`, `20.55%` `GDN-PSD`, `18.20%` `GDN-Refl`, `4.47%` `GLA`).
  - **`Qwen2.5-32B BF16` (`2×H100`, `300` GSM8K items):** **CDA-Small (`20.00%`, #1)** and **CDA-muP (`18.33%`, #2)** lead all converted operators on 4-shot GSM8K (vs. `16.67%` `GDN-Refl`, `15.00%` `GDN-PSD`, `3.67%` `GLA`), while taking #1 and #2 on `15:1` (`60/4`, `1.074 GiB` `64K` cache) FineWeb-Edu perplexity (**`11.86` / `11.91`** vs. `12.00` `GDN-Refl`, `18.91` `GDN-PSD`, `18.22` `GLA`).

---

## 4. Quickstart (PyTorch Reference, `C × C` Schur Prefill & $O(1)$ Stateful Decode)

```bash
pip install -r requirements.txt
```

```python
import torch
from experiments.modal_common_ops import (
    three_pass_cda_schur_1c_ckpt,
    three_pass_cda_schur_1c_state,
    step_cda_one,
)

device = "cuda" if torch.cuda.is_available() else "cpu"
dtype = torch.bfloat16 if device == "cuda" else torch.float32

B_H, N, D = 8, 4096, 128  # (batch * heads, seq_len, head_dim)
q = torch.randn(B_H, N, D, device=device, dtype=dtype, requires_grad=True)
k = torch.randn(B_H, N, D, device=device, dtype=dtype, requires_grad=True)
v = torch.randn(B_H, N, D, device=device, dtype=dtype, requires_grad=True)

# 3 scalar gates per head and token: retention gamma in (0,1], delta beta in [0,2), rotation mu in R
gamma = torch.sigmoid(torch.randn(B_H, N, device=device, dtype=torch.float32) + 2.0)
beta  = 1.6 * torch.sigmoid(torch.randn(B_H, N, device=device, dtype=torch.float32))
mu    = 2.5 * torch.tanh(0.02 * torch.randn(B_H, N, device=device, dtype=torch.float32))

# 1. Long-context training (macro-chunk-checkpointed C x C Schur scan; 19.47 GiB at 128K on H100 32B width)
out = three_pass_cda_schur_1c_ckpt(q, k, v, gamma, beta, mu, chunk_size=64, ckpt_chunks=8)
out.sum().backward()

# 2. Prefill -> O(1) single-token stateful autoregressive decode
with torch.no_grad():
    prefill_out, state, prev_k = three_pass_cda_schur_1c_state(
        q[:, :-1], k[:, :-1], v[:, :-1],
        gamma[:, :-1], beta[:, :-1], mu[:, :-1],
        chunk_size=64, return_state=True,
    )
    next_tok_out, state, prev_k = step_cda_one(
        q[:, -1], k[:, -1], v[:, -1],
        gamma[:, -1], beta[:, -1], mu[:, -1],
        state, prev_k,
    )
```

---

## 5. Reproducing Theorems, Benchmarks & Building the Monograph

```bash
# 1. Machine-precision (FP64, < 1e-13) verification of all theorems, Jacobians & WY/Schur equivalence
python operators/verify_theorems.py
python operators/verify_harness2_theorems.py

# 2. Matched-SHA256 8-arm multi-chain pointer transport & frozen surgical rotation-factor replay
python experiments/astra_w4_mech_matched.py

# 3. Regenerate pure-vector Figure 1 (0 bitmaps) & all empirical vector figures
python experiments/astra_vector_handdrawn_fig1.py
python experiments/render_round4_data_figures.py --install

# 4. Modal H100 / 2xH100 industrial suites (125M–760M pretraining, 7B–32.8B BF16 hybrids, 128K roofline)
modal run experiments/modal_m3_roofline.py
modal run experiments/modal_m1_pretrain.py
modal run experiments/modal_m2_foundation.py

# 5. Build the 50-page arXiv Monograph & synchronized Conference Manuscript
cd arxiv_paper && pdflatex main.tex && bibtex main && pdflatex main.tex && pdflatex main.tex
cd .. && python experiments/sync_conference_paper.py
```

---

## 6. Repository Structure

```text
├── arxiv_paper/                  # 50-page Flagship arXiv Monograph (LaTeX source, pure-vector figures & main.pdf)
├── paper/                        # 45-page Single-source synchronized Conference Manuscript & main.pdf
├── assets/                       # 240-DPI rendered solid-white figures for README & documentation
├── operators/
│   ├── candidate_op.py           # Reference token-level & shared-(C+1)-key chunkwise CDA operator
│   ├── triton_fcm_kernels.py     # Fused CUDA Triton stateful decode & value-tiled Pass-B state scan kernels
│   ├── benchmark_hardware.py     # Cross-device kernel microbenchmark driver
│   ├── verify_theorems.py        # FP64 numerical verification of Theorems 2.2, 2.4, 3.1 & 3.4
│   └── verify_harness2_theorems.py
├── experiments/
│   ├── modal_common_ops.py       # C x C Schur-1C, Ckpt-8 128K solver, O(1) decode & surgical rotation replay
│   ├── modal_m1_pretrain.py      # Suite M1: Matched-H100 125M / 350M / 760M pretraining & zero-shot code transfer
│   ├── modal_m2_foundation.py    # Suite M2: Matched-BF16 7B / 8B / 32.8B hybrid distillation & full GSM8K
│   ├── modal_m3_roofline.py      # Suite M3: 6-input FP64/BF16 VJP audit, 128K HBM scaling & 1,024-step decode
│   ├── astra_w4_mech_matched.py  # Matched-SHA256 8-arm pointer chains & counterfactual surgical replay
│   ├── astra_w4_num_schur.py     # 6-input Jacobian / BF16 damping & WY-2C vs Schur-1C sweep
│   ├── astra_vector_handdrawn_fig1.py
│   └── render_round4_data_figures.py
└── results/                      # Machine-readable JSON provenance logs for all H100/A100/H200/L40S runs
```

---

## 7. Citation

```bibtex
@article{li2026linear,
  title   = {Linear Attention Needs State Rotation},
  author  = {Li, Xiaoyu},
  journal = {arXiv preprint},
  year    = {2026}
}
```
