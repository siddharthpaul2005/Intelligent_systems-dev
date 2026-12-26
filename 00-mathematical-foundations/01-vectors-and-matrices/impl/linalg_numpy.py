"""The same operations in NumPy, checked against the scratch implementation, plus a
look at what an ndarray actually is in memory (shape, dtype, strides, views).

    uv run python 00-mathematical-foundations/01-vectors-and-matrices/impl/linalg_numpy.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from linalg_scratch import Matrix, Vector  # noqa: E402


# ---- NumPy versions --------------------------------------------------------------------------
def cosine_similarity(a: np.ndarray, b: np.ndarray, eps: float = 1e-12) -> float:
    return float(a @ b / max(np.linalg.norm(a) * np.linalg.norm(b), eps))


def project_onto(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return (a @ b) / (b @ b) * b


def pairwise_cosine(X: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """All-pairs cosine similarity of the rows of X (N x d) -> (N x N), with no Python loops.
    Normalise the rows, then one matrix product computes every dot product at once."""
    Xn = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), eps)
    return Xn @ Xn.T


# ---- Consistency with the scratch implementation ----------------------------------------------
def check_against_scratch(seed: int = 0) -> None:
    rng = np.random.default_rng(seed)
    for _ in range(100):
        m, n = rng.integers(1, 20, size=2)
        A = rng.standard_normal((m, n))
        x = rng.standard_normal(n)
        y_np = A @ x
        y_sc = Matrix(A.tolist()) @ Vector(x.tolist())
        assert np.allclose(y_np, y_sc.data, rtol=1e-12, atol=1e-12)
        assert np.isclose(x @ x, Vector(x).dot(Vector(x)))
        assert np.isclose(np.linalg.norm(x), Vector(x).norm())
    print("  PASS  scratch matvec / dot / norm agree with NumPy on 100 random cases")


# ---- What an ndarray is ----------------------------------------------------------------------
def anatomy() -> None:
    A = np.arange(12, dtype=np.float32).reshape(3, 4)
    print("\nndarray anatomy")
    print(f"  A.shape={A.shape} dtype={A.dtype} itemsize={A.itemsize}B strides={A.strides}  (row-major: (4*n, 4))")
    At = A.T
    print(f"  A.T.shape={At.shape} strides={At.strides}  (strides swapped, nothing copied)")
    print(f"  A.T shares memory with A: {np.shares_memory(A, At)};  C-contiguous: {At.flags['C_CONTIGUOUS']}")
    col = A[:, 1]
    print(f"  A[:,1] strides={col.strides}  (a strided view: each step jumps one full row)")
    At_c = np.ascontiguousarray(At)
    print(f"  np.ascontiguousarray(A.T).strides={At_c.strides}  (now a real copy)")
    # Embedding lookup = one-hot matvec
    E = np.random.default_rng(0).standard_normal((5, 10))     # d=5, |V|=10
    t = 7
    onehot = np.zeros(10)
    onehot[t] = 1.0
    print(f"  embedding: E @ onehot(7) == E[:, 7]: {np.allclose(E @ onehot, E[:, t])}")


if __name__ == "__main__":
    print("linalg_numpy")
    check_against_scratch()
    a, b = np.array([3.0, 4.0]), np.array([4.0, -3.0])
    print(f"  cos(a,b)={cosine_similarity(a, b):.3f}  proj([2,3] onto [1,0])={project_onto(np.array([2., 3.]), np.array([1., 0.]))}")
    X = np.random.default_rng(1).standard_normal((4, 64))
    print("  pairwise cosine of 4 random 64-d vectors:\n", np.round(pairwise_cosine(X), 3))
    anatomy()
