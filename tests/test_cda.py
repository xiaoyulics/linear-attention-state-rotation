"""CPU checks of the public API against the sequential recurrence."""
import unittest

import torch

from operators.candidate_op import state_fn
from operators.cda import DEFAULT_TAU, cda_prefill, cda_step, cda_train


def example_inputs():
    rng = torch.Generator().manual_seed(11)
    # Include a partial chunk, a zero key and a repeated key at the chunk boundary.
    q, k = torch.randn(2, 2, 35, 8, generator=rng, dtype=torch.float64)
    k[:, 4] = 0
    k[:, 16] = k[:, 15]
    v = torch.randn(2, 35, 5, generator=rng, dtype=torch.float64)
    g, b, m = torch.rand(3, 2, 35, generator=rng, dtype=torch.float64)
    return q, k, v, 0.8 + 0.2 * g, 1.6 * b, 2 * m - 1


class TestCDA(unittest.TestCase):
    def test_quarter_turn(self):
        state = torch.tensor([[[3.0], [4.0]]], dtype=torch.float64)
        a, b = torch.eye(2, dtype=state.dtype).split(1)
        one = state.new_ones(1)
        read, memory, key = cda_step(
            q=b, k=b, v=state.new_zeros(1, 1), gamma=one, beta=one * 0,
            mu=-one * (1 + DEFAULT_TAU**2)**0.5, state=state, prev_key=a,
        )
        torch.testing.assert_close(memory, state.new_tensor([[[-4.0], [3.0]]]))
        torch.testing.assert_close(read, state.new_tensor([[3.0]]))
        torch.testing.assert_close(key, b)

    def test_resume_and_decode(self):
        xs = example_inputs()
        ref = state_fn(*xs, return_prev_k=True)
        prefix, memory, key = cda_prefill(*(x[:, :15] for x in xs), chunk_size=8, return_state=True)
        middle, memory, key = cda_prefill(
            *(x[:, 15:-1] for x in xs), init_state=memory, init_prev_k=key,
            chunk_size=8, return_state=True,
        )
        last, memory, key = cda_step(*(x[:, -1] for x in xs), memory, key)
        output = torch.cat([prefix, middle, last[:, None]], dim=1)
        for actual, expected in zip((output, memory, key), ref):
            torch.testing.assert_close(actual, expected, atol=1e-11, rtol=1e-11)

    def test_checkpointed_gradients(self):
        xs = [x.clone().requires_grad_() for x in example_inputs()]
        ref = state_fn(*xs)[0]
        out = cda_train(*xs, chunk_size=8, ckpt_chunks=2)
        torch.testing.assert_close(out, ref, atol=1e-11, rtol=1e-11)
        expected = torch.autograd.grad(ref.square().sum(), xs)
        actual = torch.autograd.grad(out.square().sum(), xs)
        for a, b in zip(actual, expected):
            torch.testing.assert_close(a, b, atol=1e-10, rtol=1e-10)


if __name__ == "__main__":
    unittest.main()
