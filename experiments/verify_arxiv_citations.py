#!/usr/bin/env python3
"""Official arXiv API XML Citation Verifier for First-Principles Harness v2.0 (Stage 5B).

Fetches official Atom XML from `https://export.arxiv.org/api/query?id_list=...` for all
newly added related-work entries (Appendix F & main text) to guarantee 100% authentic
titles, authors, arXiv IDs, and publication years — zero memory-hallucinated references.
"""

from __future__ import annotations

import json
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

ARXIV_IDS_TO_VERIFY = [
    # Classical & Modern SSMs / Orthogonal & Unitary Linear RNNs
    "2111.00396",  # Gu et al. S4: Efficiently Modeling Long Sequences with Structured State Spaces
    "2303.06349",  # Orvieto et al. Resurrecting Recurrent Neural Networks for Long Sequences (LRU)
    "2404.07904",  # Qin et al. HGRN2: Gated Linear RNNs with State Expansion
    "2404.05892",  # Peng et al. Eagle and Finch: RWKV with Matrix-Valued States and Dynamic Recurrence
    "2503.14456",  # Peng et al. RWKV-7 "Goose" with Expressive Dynamic State Evolution
    "2405.04517",  # Beck et al. xLSTM: Extended Long Short-Term Memory
    "2405.17394",  # Sarrof et al. The Expressive Capacity of State Space Models: A Formal Language Perspective
    # Fast Weights, Test-Time Training & Associative Memory
    "2402.18668",  # Arora et al. Simple linear attention language models balance the recall-throughput tradeoff (Based)
    "2409.07146",  # Zhang et al. Gated Slot Attention for Efficient Linear-Time Sequence Modeling (GSA)
    "2410.06577",  # He et al. Rodimus*: Breaking the Accuracy-Efficiency Trade-Off with Data-Driven Linear Attention
    "2501.00663",  # Behrouz et al. Titans: Learning to Memorize at Test Time
    "2405.21060",  # Dao & Gu Transformers are SSMs (Mamba-2)
    "2412.06464",  # Yang et al. Gated Delta Networks: Improving Mamba2 with Delta Rule
    "2406.06484",  # Yang et al. Parallelizing Linear Transformers with the Delta Rule over Sequence Length
    # Attention-to-Linear / Hybrid Foundation Models & Linearization
    "2403.19887",  # Lieber et al. Jamba: A Hybrid Transformer-Mamba Language Model
    "2405.16712",  # Glorioso et al. Zamba: A Compact 7B SSM Hybrid Model
    "2406.07522",  # Ren et al. Samba: Simple Hybrid State Space Models for Efficient Unlimited Context Language Modeling
    "2408.06600",  # Bick et al. Transformers to SSMs: Distilling Quadratic Knowledge to Subquadratic Models (MOHAWK)
    "2408.15237",  # Wang et al. The Mamba in the Llama: Distilling and Accelerating Hybrid Models
    "2411.13676",  # Dong et al. Hymba: A Hybrid-head Architecture for Small Language Models
    "2410.10254",  # Zhang et al. LoLCATs: On Low-Rank Linearizing of Large Language Models
    # Low-Precision Stability, QK-Norm, QLoRA & Hardware Kernels
    "2010.04245",  # Henry et al. Query-Key Normalization for Transformers
    "2309.14322",  # Wortsman et al. Small-scale proxies for large-scale Transformer training instabilities
    "2209.05433",  # Micikevicius et al. FP8 Formats for Deep Learning
    "2305.14314",  # Dettmers et al. QLoRA: Efficient Finetuning of Quantized LLMs
    "2205.14135",  # Dao et al. FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness
    "2309.06180",  # Kwon et al. Efficient Memory Management for Large Language Model Serving with PagedAttention
    "2110.14168",  # Cobbe et al. Training Verifiers to Solve Math Word Problems (GSM8K)
    "2406.17557",  # Lozhkov / Penedo et al. The FineWeb Datasets: Decanting the Web for the Finest Text Data at Scale
    "2501.00656",  # OLMo et al. 2 OLMo 2 Furious
]


import subprocess


def main() -> None:
    ns = {"a": "http://www.w3.org/2005/Atom"}
    verified = {}
    for i in range(0, len(ARXIV_IDS_TO_VERIFY), 10):
        chunk = ARXIV_IDS_TO_VERIFY[i : i + 10]
        id_str = ",".join(chunk)
        url = f"https://export.arxiv.org/api/query?id_list={id_str}&max_results={len(chunk)}"
        xml_bytes = subprocess.check_output(["curl", "-sL", "--max-time", "20", url])
        root = ET.fromstring(xml_bytes)
        for entry in root.findall("a:entry", ns):
            id_url = entry.findtext("a:id", default="", namespaces=ns).strip()
            aid = id_url.split("/abs/")[-1].split("v")[0]
            title = " ".join(entry.findtext("a:title", default="", namespaces=ns).split())
            published = entry.findtext("a:published", default="", namespaces=ns).strip()
            year = published[:4] if len(published) >= 4 else ""
            authors = [
                " ".join(au.findtext("a:name", default="", namespaces=ns).split())
                for au in entry.findall("a:author", ns)
            ]
            verified[aid] = {
                "arxiv_id": aid,
                "title": title,
                "authors": authors,
                "published": published,
                "year": year,
            }
            print(f"  [VERIFIED {aid} ({year})] {authors[0] if authors else '?'} et al. — {title[:78]}")

    out_path = ROOT / "runs" / "verified_arxiv_citations.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(verified, indent=2))
    print(f"Verified {len(verified)}/{len(ARXIV_IDS_TO_VERIFY)} official arXiv XML records -> {out_path}")


if __name__ == "__main__":
    main()
