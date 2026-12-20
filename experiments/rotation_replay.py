"""Diagnostic for recording one head's response under matched interventions.
Same shapes as K1 three_pass_fcm. No padding, use after projection/conv.
For best comparability replay ALL arms in this implementation including full.
Returns (output, state, last_normalized_key). Slow reference, not a GPU benchmark.
"""

import torch as t


def replay(
    q, k, v, gamma, beta, mu, mode="full", mask=None, tau=2**-3.5, state=None, prev=None
):
    """mask[batch_heads, time] True selects steps where mode is applied.
    full: original CDA. zero_m: set m=0, changing the effective step and address.
    no_R: remove the final rotation, retain pre-rotation delta direction and step.
    no_R_old: remove rotation of the old state while retaining original write.
    no_R_write: rotate only the old state, leave the new write unrotated.
    """
    assert mode in {"full", "zero_m", "no_R", "no_R_old", "no_R_write"}
    assert tau > 0
    n, l, d = k.shape
    dtype = t.float64 if q.dtype == t.float64 else t.float32
    if mask is None:
        mask = t.ones_like(mu, dtype=t.bool)
    assert (
        mask.shape == mu.shape == gamma.shape == beta.shape == (n, l)
        and mask.dtype == t.bool
    )
    with t.autocast(q.device.type, enabled=False):
        q0, k0, v0, g, be, m = [a.to(dtype) for a in (q, k, v, gamma, beta, mu)]
        norm = k0.norm(dim=-1, keepdim=True)
        ok = norm >= 1e-12
        kh = t.where(ok, k0 / norm.clamp_min(1e-12), 0.0)
        if prev is None:
            prev = kh.new_zeros(n, d)
        if state is None:
            state = kh.new_zeros(n, d, v.size(-1))
        assert l > 0
        state = state.to(dtype)
        kp = t.cat((prev.to(dtype)[:, None], kh[:, :-1]), dim=1)
        p = kp - (kp * kh).sum(-1, keepdim=True) * kh
        u = p / (tau * tau + p.square().sum(-1, keepdim=True)).sqrt()
        if mode == "zero_m":
            m = t.where(mask, 0.0, m)
        z = u * m[..., None] * ok
        ell2 = 1 + z.square().sum(-1, keepdim=True)
        be = be.clamp(0.0, 1.999)[..., None]
        r = be / (2 - be) * ok
        b = 2 * r / (r + ell2)
        y = []

        def outer(a, b):
            return a[:, :, None] * b[:, None, :]

        def read(a, S):
            return (a[:, :, None] * S).sum(1)

        for i in range(l):
            a, h = kh[:, i], z[:, i]
            nn = a - h
            old = state * g[:, i, None, None]
            old = old - outer(nn, (b[:, i] / ell2[:, i]) * read(nn, old))
            # Cayley factor R, z = m u. No division by ||z||.
            c = read(a, old)
            f = read(h, old)
            rotated = (
                old
                + 2
                * (outer(h, c - f) - outer(a, (ell2[:, i] - 1) * c + f))
                / ell2[:, i, :, None]
            )
            if mode in {"no_R_old", "no_R"}:
                rotated = t.where(mask[:, i, None, None], old, rotated)
            write = a + h
            if mode in {"no_R_write", "no_R"}:
                write = t.where(mask[:, i, None], nn, write)
            state = rotated + outer(write, b[:, i] * v0[:, i])
            y.append(read(q0[:, i], state))
        return t.stack(y, 1).to(q.dtype), state, kh[:, -1]
