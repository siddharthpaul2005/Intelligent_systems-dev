"""Vectors and matrices in pure Python: no NumPy, every loop written by hand.

The point is to have implemented every operation once, so that nothing in NumPy or PyTorch
is a black box. These classes are slow on purpose, and Experiment 1 measures how slow.

Methods marked `raise NotImplementedError` are exercises (see exercises.md, Part C).
Run this file to run the self-tests:

    uv run python 00-mathematical-foundations/01-vectors-and-matrices/impl/linalg_scratch.py
"""

from __future__ import annotations

import math
import random
from typing import Iterable, Sequence


class Vector:
    """A column vector in R^n, stored as a Python list of floats."""

    __slots__ = ("data",)

    def __init__(self, data: Iterable[float]):
        self.data = [float(x) for x in data]

    # ---- basics -------------------------------------------------------------------------
    @property
    def dim(self) -> int:
        return len(self.data)

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, i: int) -> float:
        return self.data[i]

    def __repr__(self) -> str:
        inner = ", ".join(f"{x:.4g}" for x in self.data[:8])
        return f"Vector([{inner}{', ...' if self.dim > 8 else ''}])"

    def _check_same_dim(self, other: "Vector") -> None:
        if self.dim != other.dim:
            raise ValueError(f"dimension mismatch: {self.dim} vs {other.dim}")

    # ---- vector space operations ----------------------------------------------------------
    def __add__(self, other: "Vector") -> "Vector":
        self._check_same_dim(other)
        return Vector(a + b for a, b in zip(self.data, other.data))

    def __sub__(self, other: "Vector") -> "Vector":
        self._check_same_dim(other)
        return Vector(a - b for a, b in zip(self.data, other.data))

    def __mul__(self, alpha: float) -> "Vector":          # v * alpha
        return Vector(alpha * a for a in self.data)

    __rmul__ = __mul__                                      # alpha * v

    def __neg__(self) -> "Vector":
        return self * -1.0

    # ---- inner product and norms ------------------------------------------------------------
    def dot(self, other: "Vector") -> float:
        """a . b = sum_i a_i b_i  (naive left-to-right accumulation)."""
        self._check_same_dim(other)
        s = 0.0
        for a, b in zip(self.data, other.data):
            s += a * b
        return s

    def norm(self, p: float = 2) -> float:
        """p-norm. p=2 Euclidean, p=1 Manhattan, p=math.inf max-norm."""
        if p == math.inf:
            return max((abs(x) for x in self.data), default=0.0)
        if p == 1:
            return sum(abs(x) for x in self.data)
        if p == 2:
            # Scale by the max to avoid overflow and underflow in sum of squares (see notes §6.4).
            m = self.norm(math.inf)
            if m == 0.0:
                return 0.0
            return m * math.sqrt(sum((x / m) ** 2 for x in self.data))
        return sum(abs(x) ** p for x in self.data) ** (1.0 / p)

    def normalized(self, eps: float = 1e-12) -> "Vector":
        return self * (1.0 / max(self.norm(), eps))

    # ---- EXERCISES (Part C1) --------------------------------------------------------------------
    def cosine_similarity(self, other: "Vector", eps: float = 1e-12) -> float:
        """cos(theta) = a.b / (||a|| ||b||). Guard against zero vectors with eps."""
        raise NotImplementedError("Exercise C1")

    def project_onto(self, b: "Vector") -> "Vector":
        """Orthogonal projection of self onto the line spanned by b (notes §5.4)."""
        raise NotImplementedError("Exercise C1")

    def angle(self, other: "Vector") -> float:
        """Angle in radians in [0, pi]. Clamp cos to [-1, 1]: why is that needed numerically?"""
        raise NotImplementedError("Exercise C1")


class Matrix:
    """An m x n matrix stored row-major as one flat list, like a real tensor library.

    Element (i, j) lives at offset i * n + j. Storing a list of lists would hide the
    memory-layout ideas in notes §6.1.
    """

    __slots__ = ("m", "n", "buf")

    def __init__(self, rows: Sequence[Sequence[float]]):
        self.m = len(rows)
        self.n = len(rows[0]) if rows else 0
        if any(len(r) != self.n for r in rows):
            raise ValueError("ragged rows")
        self.buf = [float(x) for r in rows for x in r]

    @classmethod
    def from_flat(cls, m: int, n: int, buf: list[float]) -> "Matrix":
        obj = cls.__new__(cls)
        obj.m, obj.n, obj.buf = m, n, buf
        return obj

    @classmethod
    def identity(cls, n: int) -> "Matrix":
        return cls([[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)])

    @property
    def shape(self) -> tuple[int, int]:
        return (self.m, self.n)

    def __getitem__(self, ij: tuple[int, int]) -> float:
        i, j = ij
        return self.buf[i * self.n + j]

    def row(self, i: int) -> Vector:
        return Vector(self.buf[i * self.n:(i + 1) * self.n])      # contiguous slice

    def col(self, j: int) -> Vector:
        return Vector(self.buf[j::self.n])                          # strided slice

    def __repr__(self) -> str:
        rows = [", ".join(f"{self[i, j]:.4g}" for j in range(min(self.n, 6))) for i in range(min(self.m, 6))]
        return "Matrix([\n  [" + "],\n  [".join(rows) + "]\n])" + f"  # shape {self.shape}"

    def transpose(self) -> "Matrix":
        """Materialised transpose (NumPy's .T is a stride-swapping view instead; see linalg_numpy.py)."""
        out = [0.0] * (self.m * self.n)
        for i in range(self.m):
            for j in range(self.n):
                out[j * self.m + i] = self.buf[i * self.n + j]
        return Matrix.from_flat(self.n, self.m, out)

    @property
    def T(self) -> "Matrix":
        return self.transpose()

    # ---- matrix-vector product: two loop orders --------------------------------------------------
    def matvec_rows(self, x: Vector) -> Vector:
        """Row view: y_i = row_i . x. Inner loop walks memory contiguously."""
        if x.dim != self.n:
            raise ValueError(f"shape mismatch: {self.shape} @ ({x.dim},)")
        y = [0.0] * self.m
        for i in range(self.m):
            s = 0.0
            base = i * self.n
            for j in range(self.n):
                s += self.buf[base + j] * x.data[j]
            y[i] = s
        return Vector(y)

    def matvec_cols(self, x: Vector) -> Vector:
        """Column view: y = sum_j x_j * col_j. Inner loop strides by n through memory.

        EXERCISE C2: implement this WITHOUT calling self.col(); index self.buf directly
        so you see the stride.
        """
        raise NotImplementedError("Exercise C2")

    def __matmul__(self, x: Vector) -> Vector:
        return self.matvec_rows(x)


# ------------------------------------------------------------------------------------------------
# Self-tests
# ------------------------------------------------------------------------------------------------
def _close(a: float, b: float, tol: float = 1e-9) -> bool:
    return abs(a - b) <= tol * max(1.0, abs(a), abs(b))


def _run(name: str, fn) -> None:
    try:
        fn()
        print(f"  PASS  {name}")
    except NotImplementedError as e:
        print(f"  TODO  {name}  ({e})")
    except AssertionError as e:
        print(f"  FAIL  {name}  {e}")


def _tests() -> None:
    rng = random.Random(0)
    a = Vector([3, 4])
    b = Vector([4, -3])

    def t_basic():
        assert (a + b).data == [7, 1]
        assert (2 * a).data == [6, 8]
        assert a.dot(b) == 0                      # perpendicular
        assert a.norm() == 5.0 and a.norm(1) == 7 and a.norm(math.inf) == 4

    def t_cauchy_schwarz():
        for _ in range(1000):
            u = Vector(rng.gauss(0, 1) for _ in range(10))
            v = Vector(rng.gauss(0, 1) for _ in range(10))
            assert abs(u.dot(v)) <= u.norm() * v.norm() + 1e-12

    def t_cosine():
        assert _close(a.cosine_similarity(b), 0.0)
        assert _close(a.cosine_similarity(a * 7), 1.0)
        assert _close(a.cosine_similarity(-a), -1.0)
        assert _close(a.angle(b), math.pi / 2)

    def t_projection():
        p = Vector([2, 3]).project_onto(Vector([1, 0]))
        assert _close(p[0], 2) and _close(p[1], 0)
        u, v = Vector([1, 2, 3]), Vector([-1, 0, 2])
        r = u - u.project_onto(v)
        assert _close(r.dot(v), 0.0), "residual must be orthogonal to v"

    def t_matvec():
        A = Matrix([[1, 2, 3], [4, 5, 6]])
        x = Vector([1, 0, -1])
        assert (A @ x).data == [-2, -2]
        assert A.T.shape == (3, 2) and A.T[2, 1] == 6
        I = Matrix.identity(3)
        assert (I @ x).data == x.data

    def t_matvec_cols():
        A = Matrix([[rng.gauss(0, 1) for _ in range(7)] for _ in range(5)])
        x = Vector(rng.gauss(0, 1) for _ in range(7))
        y1, y2 = A.matvec_rows(x), A.matvec_cols(x)
        assert all(_close(p, q, 1e-12) for p, q in zip(y1.data, y2.data))

    def t_transpose_identity():  # (Ax).y == x.(A^T y), notes §5.8
        A = Matrix([[rng.gauss(0, 1) for _ in range(4)] for _ in range(3)])
        x = Vector(rng.gauss(0, 1) for _ in range(4))
        y = Vector(rng.gauss(0, 1) for _ in range(3))
        assert _close((A @ x).dot(y), x.dot(A.T @ y))

    def t_rotation_preserves_dot():
        phi = 0.7
        R = Matrix([[math.cos(phi), -math.sin(phi)], [math.sin(phi), math.cos(phi)]])
        u, v = Vector([1.5, -2]), Vector([0.3, 4])
        assert _close((R @ u).dot(R @ v), u.dot(v))

    print("linalg_scratch self-tests")
    for name, fn in [("basic ops & norms", t_basic), ("Cauchy-Schwarz (1000 random)", t_cauchy_schwarz),
                     ("cosine / angle [C1]", t_cosine), ("projection [C1]", t_projection),
                     ("matvec rows & transpose", t_matvec), ("matvec cols == rows [C2]", t_matvec_cols),
                     ("(Ax).y == x.(A^T y)", t_transpose_identity), ("rotation preserves dot", t_rotation_preserves_dot)]:
        _run(name, fn)


if __name__ == "__main__":
    _tests()
