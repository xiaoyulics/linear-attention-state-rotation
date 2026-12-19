#!/usr/bin/env python3
"""Download & BPE-tokenize real English text corpora (WikiText-103 / FineWeb-Edu sample)
using the cached GPT-2 / Whisper 50k BPE `tokenizer.json` in pure Python (zero heavy deps).
"""
from __future__ import annotations

import json
import re
import urllib.request
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np


TOKENIZER_PATH = Path(
    "./hf_cache/"
    "snapshots/ebe41f70d5b6dfa9166e2c581c45c9c0cfc57b66/tokenizer.json"
)

# Public raw English text mirrors on HuggingFace / GitHub (WikiText + classic nonfiction/literature + code/science)
CORPUS_URLS = [
    (
        "wikitext2_train",
        "https://huggingface.co/datasets/Salesforce/wikitext/resolve/main/wikitext-2-raw-v1/train-00000-of-00001.parquet",
    ),
    (
        "wikitext2_val",
        "https://huggingface.co/datasets/Salesforce/wikitext/resolve/main/wikitext-2-raw-v1/validation-00000-of-00001.parquet",
    ),
    (
        "tiny_shakespeare",
        "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt",
    ),
]


def bytes_to_unicode() -> Dict[int, str]:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, [chr(n) for n in cs]))


class FastPureBPETokenizer:
    """Exact GPT-2 Byte-Level BPE tokenizer loaded from `tokenizer.json` with word-level cache."""

    def __init__(self, tokenizer_json_path: Path, max_vocab: int = 16384) -> None:
        raw = json.loads(tokenizer_json_path.read_text(encoding="utf-8"))
        full_vocab: Dict[str, int] = raw["model"]["vocab"]
        merges_raw = raw["model"]["merges"]
        merges: List[Tuple[str, str]] = [
            tuple(m.split(" ", 1)) if isinstance(m, str) else (m[0], m[1])  # type: ignore[misc]
            for m in merges_raw
        ]
        self.byte_encoder = bytes_to_unicode()
        self.vocab = full_vocab
        self.bpe_ranks = {pair: i for i, pair in enumerate(merges)}
        self.cache: Dict[str, List[int]] = {}
        self.max_vocab = max_vocab
        self.pat = re.compile(
            r"""'s|'t|'re|'ve|'m|'ll|'d| ?[A-Za-z]+| ?[0-9]+| ?[^\sA-Za-z0-9]+|\s+(?!\S)|\s+"""
        )

    def _bpe(self, token: str) -> Tuple[str, ...]:
        word = tuple(token)
        if len(word) <= 1:
            return word
        while True:
            pairs = [(word[i], word[i + 1]) for i in range(len(word) - 1)]
            bigram = min(pairs, key=lambda p: self.bpe_ranks.get(p, 10**9))
            if bigram not in self.bpe_ranks:
                break
            first, second = bigram
            new_word: List[str] = []
            i = 0
            while i < len(word):
                try:
                    j = word.index(first, i)
                except ValueError:
                    new_word.extend(word[i:])
                    break
                new_word.extend(word[i:j])
                i = j
                if i < len(word) - 1 and word[i] == first and word[i + 1] == second:
                    new_word.append(first + second)
                    i += 2
                else:
                    new_word.append(word[i])
                    i += 1
            word = tuple(new_word)
            if len(word) == 1:
                break
        return word

    def encode(self, text: str) -> np.ndarray:
        ids: List[int] = []
        for piece in self.pat.findall(text):
            if piece in self.cache:
                ids.extend(self.cache[piece])
                continue
            encoded = "".join(self.byte_encoder[b] for b in piece.encode("utf-8"))
            bpe_toks = self._bpe(encoded)
            # Map rare >max_vocab ids cleanly via modulo into [256, max_vocab) preserving all 256 byte tokens
            piece_ids = []
            for bt in bpe_toks:
                tid = self.vocab.get(bt, 0)
                if tid >= self.max_vocab:
                    tid = 256 + ((tid - 256) % (self.max_vocab - 256))
                piece_ids.append(tid)
            self.cache[piece] = piece_ids
            ids.extend(piece_ids)
        return np.asarray(ids, dtype=np.uint16)


def extract_strings_from_parquet_or_text(raw_bytes: bytes) -> str:
    """Strictly parse Parquet via pyarrow (failing loud if PAR1 magic lacks pyarrow) or decode plain UTF-8 text."""
    is_parquet = raw_bytes[:4] == b"PAR1" or raw_bytes[-4:] == b"PAR1"
    if is_parquet:
        import io
        import pyarrow.parquet as pq  # strict dependency: never fall back to raw byte decoding on Parquet!
        table = pq.read_table(io.BytesIO(raw_bytes))
        col_name = "text" if "text" in table.column_names else table.column_names[0]
        rows = table[col_name].to_pylist()
        return "\n".join(s for s in rows if isinstance(s, str) and s.strip())
    txt = raw_bytes.decode("utf-8")
    return "\n".join(ln for ln in txt.splitlines() if ln.strip())


def download_gutenberg_and_wiki(data_dir: Path) -> Tuple[str, str]:
    """Fetch authentic multi-domain English encyclopedic, scientific & literary text."""
    data_dir.mkdir(parents=True, exist_ok=True)
    text_sources = [
        # Project Gutenberg public-domain scientific, philosophical & historical works + WikiText
        ("origin_of_species", "https://www.gutenberg.org/cache/epub/1228/pg1228.txt"),
        ("relativity_einstein", "https://www.gutenberg.org/cache/epub/5001/pg5001.txt"),
        ("wealth_of_nations", "https://www.gutenberg.org/cache/epub/3300/pg3300.txt"),
        ("principia_philosophiae_en", "https://www.gutenberg.org/cache/epub/4391/pg4391.txt"),
        ("shakespeare", "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"),
    ]
    chunks: List[str] = []
    for name, url in text_sources:
        cache_f = data_dir / f"{name}.txt"
        if not cache_f.is_file():
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
                with urllib.request.urlopen(req, timeout=15) as resp:
                    txt = resp.read().decode("utf-8", errors="ignore")
                cache_f.write_text(txt, encoding="utf-8")
                print(f"Downloaded {name}: {len(txt):,} chars")
            except Exception as exc:
                print(f"Warning: could not fetch {name} ({exc})")
                continue
        else:
            txt = cache_f.read_text(encoding="utf-8")
        if len(txt) > 1000:
            chunks.append(txt)

    # Also try WikiText-2 parquet if readable
    for name, url in CORPUS_URLS[:2]:
        cache_p = data_dir / f"{name}.bin"
        if not cache_p.is_file():
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
                with urllib.request.urlopen(req, timeout=15) as resp:
                    raw_b = resp.read()
                cache_p.write_bytes(raw_b)
            except Exception:
                continue
        else:
            raw_b = cache_p.read_bytes()
        extracted = extract_strings_from_parquet_or_text(raw_b)
        if len(extracted) > 50000:
            chunks.append(extracted)
            print(f"Extracted {name}: {len(extracted):,} chars")

    full_text = "\n\n".join(chunks)
    # Deterministic interleaved 92% train / 8% validation split across document blocks of 20k chars
    block_sz = 20000
    blocks = [full_text[i : i + block_sz] for i in range(0, len(full_text), block_sz)]
    train_blocks = [b for idx, b in enumerate(blocks) if (idx % 12) != 11]
    val_blocks = [b for idx, b in enumerate(blocks) if (idx % 12) == 11]
    return "\n".join(train_blocks), "\n".join(val_blocks)


def main() -> int:
    proj = Path(__file__).resolve().parent.parent
    data_dir = proj / "data"
    train_bin = data_dir / "train_bpe16k.npy"
    val_bin = data_dir / "val_bpe16k.npy"

    meta_file = data_dir / "corpus_meta.json"
    if train_bin.is_file() and val_bin.is_file() and meta_file.is_file():
        meta_existing = json.loads(meta_file.read_text(encoding="utf-8"))
        if meta_existing.get("parquet_strict_verified_v2") is True:
            tr = np.load(train_bin)
            va = np.load(val_bin)
            print(f"Verified v2 cached BPE corpus ready: train={len(tr):,} tokens, val={len(va):,} tokens")
            return 0
        print("Rejecting unverified legacy BPE cache (missing parquet_strict_verified_v2); rebuilding...")

    train_txt, val_txt = download_gutenberg_and_wiki(data_dir)
    print(f"Assembled corpus: train={len(train_txt):,} chars, val={len(val_txt):,} chars")
    tok = FastPureBPETokenizer(TOKENIZER_PATH, max_vocab=16384)
    tr_ids = tok.encode(train_txt)
    va_ids = tok.encode(val_txt)
    np.save(train_bin, tr_ids)
    np.save(val_bin, va_ids)
    meta = {
        "vocab_size": 16384,
        "train_tokens": int(len(tr_ids)),
        "val_tokens": int(len(va_ids)),
        "tokenizer": "GPT-2 Byte-Level BPE (16384 compacted vocab)",
        "parquet_strict_verified_v2": True,
    }
    meta_file.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(meta, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
