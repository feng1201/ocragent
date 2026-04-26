#!/usr/bin/env python3
"""
Small runtime helpers shared by the OCR utility scripts.
"""

import torch


def configure_torch_runtime(device: torch.device) -> None:
    """
    Prefer stable SDPA backends on consumer GPUs.

    DeepSeek-OCR's vision encoder can hit unsupported cuDNN SDPA execution
    plans on some RTX cards. Disabling only the cuDNN backend keeps the other
    optimized kernels available while avoiding that runtime failure.
    """
    if device.type != "cuda":
        return

    torch.backends.cuda.enable_cudnn_sdp(False)
    torch.backends.cuda.enable_flash_sdp(True)
    torch.backends.cuda.enable_mem_efficient_sdp(True)
    torch.backends.cuda.enable_math_sdp(True)

