"""Experiment 1: what does a dot product / matrix-vector product actually cost?

Compares pure Python, NumPy (BLAS on CPU) and PyTorch on CUDA (if available).
Writes a CSV and a log-log plot next to this file under outputs/.

    uv run python 00-mathematical-foundations/01-vectors-and-matrices/experiments/e1_speed.py

Before running: WRITE DOWN YOUR PREDICTIONS (exercises.md, Part D1).
"""

from __future__ import annotations

import csv
import platform
import time
from pathlib import Path

import numpy as np

try:
    import torch
    HAS_CUDA = torch.cuda.is_available()
except ImportError:  # pragma: no cover
    torch, HAS_CUDA = None, False

OUT = Path(__file__).parent / "outputs"
SEED = 0


def bench(fn, min_time: float = 0.2, max_reps: int = 10_000) -> float:
    """Median seconds per call. Repeats until min_time has elapsed (at least 3 calls)."""
    fn()  # warm-up
    times = []
    t_start = time.perf_counter()
    while (time.perf_counter() - t_start < min_time or len(times) < 3) and len(times) < max_reps:
        t0 = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t0)
    return float(np.median(times))


def py_dot(a: list[float], b: list[float]) -> float:
    s = 0.0
    for x, y in zip(a, b):
        s += x * y
    return s


def py_matvec(A: list[list[float]], x: list[float]) -> list[float]:
    return [py_dot(row, x) for row in A]


def run_dot(rng: np.random.Generator) -> list[dict]:
    rows = []
    for n in [10**k for k in range(2, 8)]:
        a = rng.standard_normal(n).astype(np.float32)
        b = rng.standard_normal(n).astype(np.float32)
        r = {"op": "dot", "n": n}
        if n <= 10**6:
            al, bl = a.tolist(), b.tolist()
            r["python_s"] = bench(lambda: py_dot(al, bl))
        r["numpy_s"] = bench(lambda: a @ b)
        if HAS_CUDA:
            ta, tb = torch.from_numpy(a).cuda(), torch.from_numpy(b).cuda()
            def gpu():
                ta @ tb
                torch.cuda.synchronize()          # GPU calls are async: you MUST sync to time them
            r["cuda_s"] = bench(gpu)
        rows.append(r)
        print(r)
    return rows


def run_matvec(rng: np.random.Generator) -> list[dict]:
    rows = []
    for n in [64, 256, 1024, 4096, 8192, 16384]:
        A = rng.standard_normal((n, n)).astype(np.float32)
        x = rng.standard_normal(n).astype(np.float32)
        r = {"op": "matvec", "n": n, "bytes": A.nbytes}
        if n <= 1024:
            Al, xl = A.tolist(), x.tolist()
            r["python_s"] = bench(lambda: py_matvec(Al, xl))
        r["numpy_s"] = bench(lambda: A @ x)
        if HAS_CUDA and A.nbytes < 2.5e9:          # 4 GB card: leave headroom
            tA, tx = torch.from_numpy(A).cuda(), torch.from_numpy(x).cuda()
            def gpu():
                tA @ tx
                torch.cuda.synchronize()
            r["cuda_s"] = bench(gpu)
            del tA, tx
            torch.cuda.empty_cache()
        # Effective bandwidth: matvec must read all of A once.
        for k in ("numpy_s", "cuda_s"):
            if k in r:
                r[k.replace("_s", "_GBps")] = A.nbytes / r[k] / 1e9
        rows.append(r)
        print({k: (f"{v:.3g}" if isinstance(v, float) else v) for k, v in r.items()})
    return rows


def plot(rows: list[dict], path: Path) -> None:
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, op in zip(axes, ["dot", "matvec"]):
        sub = [r for r in rows if r["op"] == op]
        for key, label in [("python_s", "pure Python"), ("numpy_s", "NumPy (CPU BLAS)"), ("cuda_s", "PyTorch CUDA")]:
            pts = [(r["n"], r[key]) for r in sub if key in r]
            if pts:
                ax.loglog(*zip(*pts), "o-", label=label)
        ax.set_xlabel("n" + (" (matrix is n x n)" if op == "matvec" else ""))
        ax.set_ylabel("seconds per call (median)")
        ax.set_title(op)
        ax.grid(True, which="both", alpha=0.3)
        ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=130)


def main() -> None:
    OUT.mkdir(exist_ok=True)
    rng = np.random.default_rng(SEED)
    print(f"numpy {np.__version__} | torch {getattr(torch, '__version__', '-')} | CUDA: {HAS_CUDA}"
          + (f" ({torch.cuda.get_device_name(0)})" if HAS_CUDA else "") + f" | {platform.processor()}")
    rows = run_dot(rng) + run_matvec(rng)
    keys = sorted({k for r in rows for k in r}, key=lambda k: (k not in ("op", "n"), k))
    with open(OUT / "e1_speed.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    plot(rows, OUT / "e1_speed.png")
    print(f"\nwrote {OUT / 'e1_speed.csv'} and {OUT / 'e1_speed.png'}")


if __name__ == "__main__":
    main()
