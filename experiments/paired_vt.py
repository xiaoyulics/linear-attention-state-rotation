"""Paired alias diagnostic, no training or cluster dependencies.
Use pairs(seed=..., hops=...) for generation. score(p, logits, encode) expects
logits(list_of_token_ids) -> 1-D last-position logits and encode(text) -> list[int]
without special tokens. Filter consistently per tokenizer before evaluation.
"""

import collections
import random
import string
import statistics


def pairs(seed=731, hops=4, n=512, roots=4, gap=0, template=0):
    """Two matched prompts per item. Swap RHS of two assignments in one layer.
    Query name, prefixes before swap, length in words and word counts stay fixed.
    gap is the number of irrelevant comment lines between complete edge layers.
    """
    assert 1 <= hops <= 8 and 2 <= roots <= 5 and gap >= 0
    rng = random.Random(seed)
    words = "red blue green white black".split()[:roots]
    for case in range(n):
        names = iter(rng.sample(string.ascii_letters, roots * (hops + 1)))
        levels = [[next(names) for _ in words] for _ in range(hops + 1)]
        vals = rng.sample(words, roots)
        query, other = rng.sample(range(roots), 2)
        edge = rng.randrange(1, hops + 1)
        order = [rng.sample(range(roots), roots) for _ in levels]
        prompts = []
        answers = []
        for swap in [False, True]:
            env = {}
            lines = []
            for l, layer in enumerate(levels):
                if l:
                    lines.extend(["# continue"] * gap)
                for j in order[l]:
                    src = j
                    if swap and l == edge and j in (query, other):
                        src = other if j == query else query
                    rhs = levels[l - 1][src] if l else vals[j]
                    lhs = layer[j]
                    env[lhs] = env[rhs] if l else rhs
                    lines.append(
                        ("Let {} = {}." if template == 0 else "{} := {}").format(
                            lhs, rhs
                        )
                    )
            q = levels[-1][query]
            question = (
                "What is the final value of {}?\nAnswer:"
                if template == 0
                else "Value of {} ="
            ).format(q)
            prompts.append("\n".join(lines + [question]))
            answers.append(env[q])
        assert answers == [vals[query], vals[other]]
        assert collections.Counter(prompts[0].split()) == collections.Counter(
            prompts[1].split()
        )
        assert sum(x != y for x, y in zip(*map(str.split, prompts))) == 2
        yield dict(
            id=[seed, hops, roots, gap, template, case],
            edge=edge,
            prompts=prompts,
            answers=answers,
            candidates=words,
            first=vals[order[0][0]],
        )


def score(p, logits, encode):
    """Use only prompts as model inputs. Return None for non-matched encodings.
    For GPT-2 BPE use enc.encode. For HF use lambda s: tok.encode(s, add_special_tokens=False).
    """
    tokens = [list(encode(prompt)) for prompt in p["prompts"]]
    if collections.Counter(tokens[0]) != collections.Counter(tokens[1]):
        return None
    ids = []
    for prompt, prefix in zip(p["prompts"], tokens):
        variants = [list(encode(prompt + " " + v)) for v in p["candidates"]]
        if any(len(z) != len(prefix) + 1 or z[:-1] != prefix for z in variants):
            return None
        ids.append([z[-1] for z in variants])
    if ids[0] != ids[1] or len(set(ids[0])) != len(ids[0]):
        return None
    predictions = []
    margins = []
    for j, x in enumerate(tokens):
        out = logits(x)
        row = {v: float(out[i]) for v, i in zip(p["candidates"], ids[j])}
        predictions.append(max(row, key=row.get))
        margins.append(row[p["answers"][j]] - row[p["answers"][1 - j]])
    hits = [int(a == b) for a, b in zip(predictions, p["answers"])]
    return dict(
        id=p["id"],
        edge=p["edge"],
        length=len(tokens[0]),
        gold=p["answers"],
        pred=predictions,
        accuracy=sum(hits) / 2,
        both=int(all(hits)),
        signed_margin=statistics.mean(margins),
    )
