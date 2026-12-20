<h1 align="center">
  <img src="assets/state-rotation.svg" width="100%" alt="Linear Attention Needs State Rotation — Cayley Delta Attention">
</h1>

<p align="center">
  <a href="mailto:xiaoyu.li2@unsw.edu.au"><strong>Xiaoyu Li</strong></a> &nbsp;·&nbsp; University of New South Wales
</p>
<p align="center">
  <a href="arxiv_paper/main.pdf" title="Full paper · 50 pages"><strong>Paper PDF</strong></a> ·
  <a href="paper/main.pdf" title="Conference version · 45 pages">Conference PDF</a> ·
  <a href="#quickstart">Quickstart</a> ·
  <a href="#method">Method</a> ·
  <a href="#results">Results</a> ·
  <a href="#reproduction">Reproduce</a> ·
  <a href="#citation">Cite</a>
</p>

<!-- Add the arXiv and alphaXiv links here once public identifiers are available. -->

**Why rotate memory?** A reflection can swap two values stored at orthogonal addresses. What if one value must also change sign? A quarter-turn gives **(*X*, *Y*) → (−*Y*, *X*)** in one step.

**Cayley Delta Attention (CDA)** learns a rotation at each token. Caching one key per head adds **0.78%** to the state at value width 128 and shrinks the chunk solve from **2C×2C** to **C×C**.

[![Paired four-hop accuracy on frozen CDA. All rotations on, 79.30%. Queried chain off, 8.21%. Other three chains off, 99.87%.](assets/rotation-replay.svg)](results/pointer_chains.json)

Four pointer chains share one memory. Disabling rotation **on the queried chain** drops paired accuracy from **79.30% to 8.21%**, close to the 6.25% chance level. Disabling it only on the other chains raises accuracy to 99.87%. This diagnostic uses the known query path. [See the controls →](#pointer-chains)

## Quickstart

Run the quarter-turn on CPU from the repository root with PyTorch 2.2+ and NumPy 1.26+.

```bash
python -m pip install torch numpy
```

The two addresses start with values **3** and **4**. Set retention (`gamma`) to one and the write gate (`beta`) to zero. For orthogonal keys, the choice of `mu` below rotates the state to **(−4, 3)**.

```python
import torch
from operators.cda import DEFAULT_TAU, cda_step

state = torch.tensor(
    [[[3.0], [4.0]]], dtype=torch.float64,
)
a, b = torch.eye(2, dtype=state.dtype).split(1)
one = state.new_ones(1)
zero = state.new_zeros(1)

# The cached key is A. Rotate toward B and read B.
out, rotated, _ = cda_step(
    q=b, k=b, v=zero[:, None],
    gamma=one, beta=zero,
    mu=-one * (1 + DEFAULT_TAU**2)**0.5,
    state=state, prev_key=a,
)
torch.testing.assert_close(
    rotated.flatten(),
    state.new_tensor([-4.0, 3.0]),
)
print(out.item())  # Address B now holds 3.0
```

<details>
<summary><strong>Prefill, decode one token and check all six gradients</strong></summary>

This example compares a full sequence with a 128-token prefill followed by one recurrent step. Use `[batch × heads, tokens, width]` for queries, keys and values, and `[batch × heads, tokens]` for each gate. The decoder carries the state matrix and the last normalized key. Their size stays fixed as the context grows.

```python
import torch
from operators.cda import cda_prefill, cda_step, cda_train

torch.manual_seed(7)
bh, n, d = 2, 129, 32  # batch × heads, tokens, head width
q, k, v = torch.randn(3, bh, n, d, dtype=torch.float64)
g, b, m = torch.randn(3, bh, n, dtype=torch.float64)
inputs = (q, k, v, (g + 2).sigmoid(), 1.6 * b.sigmoid(), 0.1 * m.tanh())
for x in inputs:
    x.requires_grad_()

full = cda_train(*inputs, chunk_size=32, ckpt_chunks=2)
full.square().mean().backward()
assert all(x.grad is not None and x.grad.isfinite().all() for x in inputs)

with torch.no_grad():
    prefix, state, key = cda_prefill(
        *(x[:, :-1] for x in inputs), chunk_size=32, return_state=True,
    )
    last, state, key = cda_step(*(x[:, -1] for x in inputs), state, key)
    joined = torch.cat((prefix, last[:, None]), dim=1)
    torch.testing.assert_close(joined, full, rtol=0, atol=1e-12)
```

</details>

[PyTorch implementation](operators/cda.py) · [Triton kernels](operators/triton_fcm_kernels.py) · [GPU benchmarks](experiments/benchmark_kernels.py)

## Method

**What forces a rotation?** A symmetric update sends equal amounts of signal in both directions between two addresses. The signed exchange requires opposite signs. For independent, centered, unit-energy values, a fixed linear contraction with an independent write can achieve zero exchange error only by rotating the address plane by 90°. [Theorem 2.2](arxiv_paper/sections/2_pathology.tex)

**How does CDA implement it?** The current key and the previous key define a plane. After scalar decay, CDA makes a rank-one delta update along a tilted direction and rotates the result in this plane. Setting the rotation gate to zero recovers Gated DeltaNet (GDN). Near parallel keys, damping smoothly reduces the turn.

<details>
<summary><strong>Recurrence and exact factorization</strong></summary>

Let $k$ and $k_-$ be the current and previous unit keys. Write $p=k_- - (k^\top k_-)k$ and $u=p/\sqrt{\tau^2+\lVert p\rVert^2}$. Use $u=0$ when either key is missing. The default BF16 damping is $\tau=2^{-3.5}$. With retention $\gamma$, write rate $r=\beta/(2-\beta)$ and rotation gate $m$, the update is

```math
G=rkk^\top + m(ku^\top-uk^\top),
```

```math
(I+G)S_t=(I-G)\gamma S_{t-1}+2rkv^\top.
```

The action on old memory factors as

```math
(I+G)^{-1}(I-G)=R(I-bn_-n_-^\top).
```

Here $n_-=(k-mu)/\sqrt{1+m^2\lVert u\rVert^2}$, $b=2r/(1+r+m^2\lVert u\rVert^2)$ and $R\in\mathrm{SO}(d_k)$. With orthogonal keys, $\gamma=1$, $r=0$ and $m=-\sqrt{1+\tau^2}$ give the forward quarter-turn in the example.

[Derivation](arxiv_paper/sections/3_method.tex) · [Proofs](arxiv_paper/sections/B_proofs.tex) · [Reference implementation](operators/candidate_op.py)

</details>

<details>
<summary><strong>How five update families move old memory</strong></summary>

| Family | Examples | What one step can do |
| :-- | :-- | :-- |
| Diagonal decay | RetNet, GLA | Rescale coordinates independently. |
| Symmetric positive semidefinite | DeltaNet, GDN with β ≤ 1 | Transfer at most half the amplitude between orthogonal addresses under contraction. |
| Reflection or signed gates | Householder, signed KDA | A single reflection can move one value exactly. Channel signs depend on the coordinate system. |
| Rank-one corrections | Positive-gate KDA, RWKV-7 | A rank-one correction to positive diagonal decay leaves nonzero signed exchange error. |
| Multiple factors | DeltaProduct-2 | Two reflections can achieve the signed exchange using two key projections. |
| **CDA** | **Cayley Delta Attention** | **Rotate within the adjacent-key plane with one new key projection.** |

Under the paper’s locality assumptions, symmetric positive semidefinite contractions retain at most $4^{-h}$ of the squared target signal after $h$ orthogonal hops. This bound concerns the old-state path of a single head. Additional layers or convolutions can route values through other paths.

[Full taxonomy and assumptions](arxiv_paper/sections/2_pathology.tex) · [State size and routing limits](arxiv_paper/sections/5_boundaries.tex)

</details>

<details>
<summary><strong>From Arithmetic Tensor Geometry to the chunk solver</strong></summary>

Section 3.1 draws four connections to [OpenAI’s Arithmetic Tensor Geometry](https://github.com/openai/math). The proofs in the paper use real linear algebra.

| Motivation | Design choice in CDA |
| :-- | :-- |
| Cut rank and shared indices | Test whether a stored value survives repeated address changes. |
| Symmetric energy and skew transport | Couple a delta write to a skew generator in the two-key plane. |
| Finite precision and Fitting scales | Damp the perpendicular residual at a scale set by mantissa precision. |
| Overlapping windows | Reuse the boundary key between consecutive steps. |

A chunk of *C* updates touches only *C + 1* keys. A scalar affine scan eliminates one set of unknowns, leaving a **C × C** triangular system. Halving its dimension reduces the cubic inversion work by **8×**. [Measured throughput](#h100-kernels) includes the other operations in the step.

![From a single orthogonal hop through the damped Cayley update to the shared-key chunk scan](assets/fig1_whiteboard_sketchnote.png)

[Algorithm and pseudocode](arxiv_paper/sections/D_algorithms.tex) · [Full-size vector figure](arxiv_paper/figures/fig_whiteboard_sketchnote.pdf)

</details>

## Results

### Pointer chains

Training covers one to four hops. At **six unseen hops**, CDA solves **53.13%** of pairs, compared with **39.84%** for DeltaProduct-2 and **14.71%** for reflection GDN. Both answers in a pair must be correct. Random guessing gives 6.25%.

![Paired accuracy over chain depth, frozen rotation interventions, and the effect of removing one edge at six hops](assets/fig_causal_pointer_replay.png)

<details>
<summary><strong>All eight operators and frozen replay controls</strong></summary>

Mean paired accuracy (%) across three matched seeds and 256 pairs per depth. The last two columns are held out.

| Operator | 1 | 2 | 3 | 4 | 6 | 8 |
| :-- | --: | --: | --: | --: | --: | --: |
| **CDA** | **99.48** | **97.92** | **89.58** | **79.30** | **53.13** | **28.25** |
| DeltaProduct-2 | 98.57 | 92.84 | 82.68 | 68.49 | 39.84 | 22.92 |
| GDN-Refl | 94.79 | 82.29 | 59.77 | 40.11 | 14.71 | 5.08 |
| Signed KDA | 94.53 | 82.29 | 59.25 | 38.67 | 15.23 | 5.21 |
| Two-step PSD | 90.49 | 64.97 | 32.16 | 14.58 | 5.34 | 3.12 |
| GDN-PSD | 43.10 | 10.16 | 3.26 | 1.56 | 1.95 | 1.04 |
| KDA | 41.41 | 10.55 | 3.12 | 1.82 | 1.69 | 1.17 |
| Fixed GLA | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

The replay holds the learned weights fixed. Removing rotation on just one unrelated chain matches the number of interventions on the queried chain. Removing it on all three unrelated chains uses an oracle mask.

| Frozen CDA | 4 hops | 6 hops | 8 hops |
| :-- | --: | --: | --: |
| Unmodified | 79.30 | 53.13 | 28.25 |
| Write rotation off | 79.29 | 53.39 | 28.12 |
| Queried chain off | 8.21 | 8.33 | 7.68 |
| One other chain off | 89.19 | 70.70 | 47.92 |
| All other chains off | 99.87 | 99.09 | 94.66 |

On the separate 10,000-sample signed exchange test, CDA achieves **0.000054** normalized mean squared error, compared with 0.000453 for DeltaProduct-2 and 1.001496 for GDN-Refl.

[All seeds and swap errors](results/pointer_chains.json) · [Training and replay code](experiments/pointer_chains.py)

</details>

### Language modeling

At 350M parameters, **CDA-muP** has the lowest recurrent perplexity on FineWeb-Edu, including at 16K. **CDA-Sel** leads the recurrent models on zero-shot Python. Transformer++ scores best on short-context web text and Python.

| 350M | Web ↓ | 16K ↓ | Python ↓ |
| :-- | --: | --: | --: |
| Transformer++ | 55.60 | 135.73 | 65.61 |
| **CDA-muP** | **57.32** | **58.88** | 94.01 |
| KDA | 57.61 | 59.13 | 125.78 |
| DeltaProduct-2 | 57.80 | 60.02 | 226.59 |
| Gated DeltaNet | 58.16 | 59.76 | 123.20 |
| **CDA-Sel** | 58.20 | 59.64 | **75.75** |
| CDA-Small | 58.54 | 60.37 | 94.31 |
| GLA | 63.28 | 66.38 | 317.81 |

<details>
<summary><strong>125M and 760M runs, gate settings and training budget</strong></summary>

CDA-muP scales the rotation projection by inverse square root of model width. CDA-Sel starts with a zero bias and retains the full gate range. The 125M and 350M runs use 2,500 steps each. The 760M runs use 1,250 steps. Compare architectures within each budget.

Each cell gives perplexity on **FineWeb-Edu / 16K context / zero-shot Python**. Lower is better.

| Model | 125M | 760M |
| :-- | :-- | :-- |
| Transformer++ | 61.38 / 237.71 / 46.71 | 90.57 / 169.76 / 230.47 |
| CDA-muP | 67.08 / 69.07 / 263.93 | 85.89 / 89.66 / 371.57 |
| KDA | 65.19 / 67.39 / 79.57 | 82.39 / 86.26 / 260.54 |
| DeltaProduct-2 | 66.02 / 68.49 / 281.28 | 83.00 / 87.10 / 1047.67 |
| Gated DeltaNet | 64.73 / 66.83 / 131.92 | 83.77 / 87.45 / 301.17 |
| CDA-Sel | 65.50 / 67.69 / 93.35 | 91.20 / 95.16 / 230.82 |
| CDA-Small | 66.05 / 68.39 / 94.82 | — |
| GLA | 70.54 / 74.06 / 302.31 | 81.77 / 86.32 / 548.67 |
| CDA-Biased | 80.42 / 83.50 / 174.14 | — |

[Pretraining logs](results/h100/m1_h100_pretrain.json) · [Training code](experiments/pretrain.py)

</details>

### H100 kernels

- **Prefill and backward.** At 4,096 tokens and chunk size 64, the Schur implementation improves throughput by **3.63–9.65%** over the two-key WY implementation across three layer widths.
- **Long context.** At 131,072 tokens, checkpointing every eight chunks gives **19.47 GiB** peak allocation for the forward and backward pass of a 40-head operator with head width 128. This measures one operator at 32B-model width and excludes the rest of the model.
- **Decode.** Over 1,024 recurrent steps, the Triton kernel reaches **87.3–94.3%** of GDN throughput across the tested batch sizes and head counts.

[H100 measurements](results/h100/m3_h100_roofline.json) · [Triton kernels](operators/triton_fcm_kernels.py) · [Cross-device comparisons](assets/fig_systems_conversion.png)

### Hybrid models

The BF16 hybrids replace three of every four attention layers. On four-shot GSM8K, CDA-Small reaches **21.76%** on Qwen3-8B-Base and **20.00%** on Qwen2.5-32B. The full-attention teachers retain a substantial accuracy lead.

![H100 experiments showing 350M Python perplexity, memory at 32B layer width and four-shot GSM8K accuracy for converted models](assets/fig_h100_scaling.png)

<details>
<summary><strong>GSM8K scores, teacher baselines and sample sizes</strong></summary>

Four-shot strict exact match (%). The 7B and 8B evaluations use all 1,319 questions. The 32B evaluation uses a 300-question subset.

| Model | Qwen2.5-7B | Qwen3-8B-Base | Qwen2.5-32B |
| :-- | --: | --: | --: |
| Full-attention teacher | 80.52 | 85.75 | 83.00 |
| CDA-Small | 16.15 | **21.76** | **20.00** |
| CDA-muP | 21.08 | 16.00 | 18.33 |
| GDN-Refl | **21.99** | 18.20 | 16.67 |
| GDN-PSD | 20.24 | 20.55 | 15.00 |
| KDA | 18.88 | 21.15 | — |
| GLA | 5.08 | 4.47 | 3.67 |

The synthetic pointer gains have limited transfer after short distillation. On paired text and code tracking, the paper reports 0–2.08% accuracy beyond one hop for the 3:1 hybrids.

[Hybrid logs and confidence intervals](results/h100/m2_h100_foundation.json) · [Conversion code](experiments/convert_hybrid.py) · [Experimental protocol](arxiv_paper/sections/4_experiments.tex)

</details>

## Reproduction

[Operators](operators/) · [Experiments](experiments/) · [Raw results](results/) · [Paper sources](arxiv_paper/sections/) · [MIT license](LICENSE)

Print the launch commands for **41 pretraining runs** and **23 hybrid conversions** from the archived settings. This works offline with the Python standard library.

```bash
python -m experiments.list_runs pretrain
python -m experiments.list_runs hybrids
```

<details>
<summary><strong>Local numerical checks and the eight-operator pointer experiment</strong></summary>

Run these commands from the repository root. The checks write to `runs/`. Use a fresh checkpoint directory and output file for each pointer run.

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests
python operators/verify_theorems.py
python operators/verify_harness2_theorems.py
python experiments/pointer_chains.py \
  --ckpt-dir runs/pointers --out runs/pointers.json
```

The default run trains eight operators for 750 steps per seed with three seeds. To compare paired accuracy and minibatch digests against the [archived run](results/pointer_chains.json), use the following command. Different PyTorch versions or devices can change the trained weights.

```bash
python -m experiments.compare_pointers runs/pointers.json
```

</details>

<details>
<summary><strong>GPU benchmarks, pretraining and hybrid conversion</strong></summary>

Use a Linux machine with a CUDA build of PyTorch, BF16-capable hardware and Triton. The recorded benchmarks used 80 GB H100s, with two GPUs for the 32B hybrid. Set `CUDA_VISIBLE_DEVICES` to select devices. Each command runs one experiment on the visible GPUs.

```bash
python -m pip install -r requirements-gpu.txt
python -m experiments.benchmark_kernels --max-context 131072
```

For language modeling and hybrid conversion, prepare the shared data once. This downloads tokenization assets and streams FineWeb-Edu and Python examples. The hybrid run also downloads the chosen Qwen checkpoint, WikiText-2 and GSM8K.

```bash
python -m experiments.pretrain --prepare-only
python -m experiments.pretrain --scale 350M --arch cda_mup
python -m experiments.convert_hybrid --model Qwen/Qwen3-8B-Base --arch cda_small
python -m experiments.summarize_runs
```

The default output directory is `runs/`. Use the same `--run-dir` for data preparation, training, conversion and aggregation. The kernel benchmark accepts `--out`. Check the recorded GPU and token counts, and compare the dataset digests in `runs/data/meta_v1.json` across reruns. Dataset revisions and hardware can affect results.

</details>

<details>
<summary><strong>Regenerate figures and build both papers</strong></summary>

The PDFs build with the included figures and a LaTeX installation with `latexmk` and BibTeX. To regenerate figures first, use the following commands with the project dependencies installed. The overview uses Chalkboard SE when available and falls back to DejaVu Sans.

```bash
python experiments/draw_overview.py
python experiments/plot_results.py --install
```

To build both papers, run the following from the repository root. The synchronization script rewrites the conference sources from the long version.

```bash
latexmk -cd -pdf arxiv_paper/main.tex
python experiments/sync_conference_paper.py
latexmk -cd -pdf paper/main.tex
```

</details>

## Citation

```bibtex
@misc{li2026linear,
  title  = {Linear Attention Needs State Rotation},
  author = {Li, Xiaoyu},
  year   = {2026},
  note   = {Manuscript}
}
```
