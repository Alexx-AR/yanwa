"""3.5.2 - load AI models ONE AT A TIME.

transformers' from_pretrained(dtype=float16) temporarily switches PyTorch's GLOBAL default number type
to float16 and switches it back afterwards. When two models load at the same moment in two threads,
one can "switch back" to the other's temporary value, and PyTorch stays in float16 for the rest of
the session. Then models that expect float32 fail with "mat1 and mat2 must have the same dtype,
but got Float and Half" (that was the enricher error). Loading one at a time and resetting the
default to float32 afterwards prevents it.
"""
from __future__ import annotations

import threading
from contextlib import contextmanager

LOCK = threading.Lock()


def fix_default_dtype() -> None:
    try:
        import torch
        if torch.get_default_dtype() != torch.float32:
            torch.set_default_dtype(torch.float32)
            print("[models] PyTorch default dtype was left at float16 by a model load - reset to float32", flush=True)
    except Exception:
        pass


@contextmanager
def loading():
    with LOCK:
        try:
            yield
        finally:
            fix_default_dtype()
