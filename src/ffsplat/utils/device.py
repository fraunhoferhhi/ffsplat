import torch


def default_device() -> str:
    """Device used when none is given: the GPU if torch finds one, else the CPU."""
    return "cuda" if torch.cuda.is_available() else "cpu"
