"""Runtime checks for the GPU experiments. The core PyTorch API also runs on CPU."""


def require_cuda():
    import torch

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise SystemExit(
            "This experiment requires CUDA with BF16 support. "
            "For the CPU checks, run python -m operators.cda."
        )
