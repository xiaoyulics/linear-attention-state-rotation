"""GSM8K answer parsing and per-token distillation loss.
Use decoded completion only, skip special tokens. Mark finished=True at EOS.
A max-length truncation does not count as EOS. Retain raw strings and stop reason.
"""

from decimal import Decimal
import re
import torch

NEXT = re.compile(r"(?:^|\n)[ \t]*Question[ \t]*:")
NUMBER = r"[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"
ANSWER = re.compile(r"####[ \t]*(" + NUMBER + r")[ \t]*(?:\r?\n|\Z)")


def termination(text, finished=False):
    """Return (reason, strict answer). Neither a prior newline nor a partial digit stops."""
    q = NEXT.search(text)
    s = text[: q.start()] if q else text
    for m in ANSWER.finditer(s):
        if m.group().endswith("\n") or finished or q:
            return "answer", Decimal(m[1].replace(",", ""))
    if q:
        return "new_question", None
    if finished:
        return "eos", None
    return None, None


def grouped_logprobs(logits, ids, temperature):
    """Reference, materializes one full-vocabulary masked copy. Chunk over positions.
    Compute log mass of the actual tail, never subtract nearly equal probabilities.
    """
    x = (
        logits.to(torch.float64 if logits.dtype == torch.float64 else torch.float32)
        / temperature
    )
    top = x.gather(-1, ids)
    rest = x.scatter(-1, ids, -torch.inf).logsumexp(-1, keepdim=True)
    return torch.cat([top, rest], dim=-1).log_softmax(dim=-1)


@torch.no_grad()
def cache_teacher(teacher_logits, k=64, temperature=1.0):
    assert 0 < k < teacher_logits.size(-1) and temperature > 0
    ids = teacher_logits.topk(k, dim=-1).indices
    return ids, grouped_logprobs(teacher_logits, ids, temperature), temperature


def kd_per_token(student_logits, cache):
    ids, lp, t = cache
    lq = grouped_logprobs(student_logits, ids, t)
    return t * t * (lp.exp() * (lp - lq)).sum(-1)


if __name__ == "__main__":
    assert termination("earlier 13\n####") == (None, None)
    assert termination("earlier 13\n#### 4") == (None, None)
    assert termination("earlier 13\n#### 42\n") == ("answer", Decimal("42"))
    assert termination("so #### -1,234.50", True) == ("answer", Decimal("-1234.5"))
    assert termination("first 5\nQuestion: alias #### 44\n") == ("new_question", None)
    assert termination("#### 1,2\n", True) == ("eos", None)
    torch.manual_seed(71)
    p = torch.randn(2, 5, 127, dtype=torch.float64)
    q = torch.randn_like(p, requires_grad=True)
    for t in (1.0, 2.0):
        c = cache_teacher(p, 64, t)
        assert kd_per_token(p, c).abs().max() < 1e-12
        z = kd_per_token(q, c)
        full = (
            (
                (p / t).softmax(-1)
                * ((p / t).log_softmax(-1) - (q / t).log_softmax(-1))
            ).sum(-1)
            * t
            * t
        )
        assert (z >= -1e-12).all() and (z <= full + 1e-12).all()
        assert torch.isfinite(torch.autograd.grad(z.mean(), q)[0]).all()
        assert torch.allclose(
            kd_per_token(q, cache_teacher(p, 126, t)), full, atol=1e-12
        )
    top = torch.arange(5.0, 0.0, -1)
    p = torch.cat([top, torch.tensor([-8.0, -8.0])])
    q = torch.cat([top, torch.tensor([6.0, 6.0])])
    print(
        "Same top-set conditional distribution, different tail mass. KL with tail",
        kd_per_token(q, cache_teacher(p, 5)).item(),
    )
    print("Parsing and grouped KL tests passed on CPU.")
