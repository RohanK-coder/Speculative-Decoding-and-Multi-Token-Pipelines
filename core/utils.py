import time
import torch


def pick_device(preferred: str = "mps") -> str:
    if preferred == "cuda" and torch.cuda.is_available():
        return "cuda"
    if preferred == "mps" and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def sync() -> None:
    """Wait for queued GPU work so wall-clock timings are real. No-op on CPU."""
    if torch.cuda.is_available():
        torch.cuda.synchronize()


class Timer:
    """Wall-clock timer. Synchronizes CUDA on entry and exit so GPU work is counted."""

    def __enter__(self):
        sync()
        self.start = time.perf_counter()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        sync()
        self.end = time.perf_counter()
        self.elapsed = self.end - self.start
