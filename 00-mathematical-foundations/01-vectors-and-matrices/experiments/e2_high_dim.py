"""Experiment 2: geometry of random vectors in high dimensions.

For x, y ~ N(0, I_d) independently, measure as d grows:
  * ||x||                 -> concentrates; around what value, and with what spread?
  * cos(x, y)             -> concentrates around 0; with what standard deviation?
  * x . y                 -> what variance?  (Why attention divides by sqrt(d_k).)
  * softmax of N scores q.k_j, with and without 1/sqrt(d) scaling -> how peaked?

    uv run python 00-mathematical-foundations/01-vectors-and-matrices/experiments/e2_high_dim.py

Derive your predictions FIRST (exercises.md, Part B5-B6), then compare.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

OUT = Path(__file__).parent / "outputs"
SEED = 0
DIMS = [2, 8, 32, 128, 512, 2048, 8192]
SAMPLES = 4000


def softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=-1, keepdims=True)        # numerically stable: subtract the max first
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def main() -> None:
    OUT.mkdir(exist_ok=True)
    rng = np.random.default_rng(SEED)
    stats = []
    print(f"{'d':>6} | {'mean||x||':>9} {'std||x||':>8} {'sqrt(d)':>8} | {'mean cos':>8} {'std cos':>8} "
          f"{'1/sqrt(d)':>9} | {'var(x.y)':>9} | {'max softmax raw':>15} {'scaled':>7}")
    for d in DIMS:
        X = rng.standard_normal((SAMPLES, d))
        Y = rng.standard_normal((SAMPLES, d))
        nx = np.linalg.norm(X, axis=1)
        dots = np.einsum("ij,ij->i", X, Y)
        cos = dots / (nx * np.linalg.norm(Y, axis=1))

        # Attention-like: one query against 64 keys
        q = rng.standard_normal((500, 1, d))
        K = rng.standard_normal((500, 64, d))
        scores = (q * K).sum(-1)                              # (500, 64)
        p_raw = softmax(scores).max(-1).mean()
        p_scaled = softmax(scores / np.sqrt(d)).max(-1).mean()

        s = dict(d=d, norm_mean=nx.mean(), norm_std=nx.std(), cos_mean=cos.mean(), cos_std=cos.std(),
                 dot_var=dots.var(), max_p_raw=p_raw, max_p_scaled=p_scaled, cos_samples=cos)
        stats.append(s)
        print(f"{d:>6} | {s['norm_mean']:9.3f} {s['norm_std']:8.3f} {np.sqrt(d):8.3f} | {s['cos_mean']:8.4f} "
              f"{s['cos_std']:8.4f} {1/np.sqrt(d):9.4f} | {s['dot_var']:9.1f} | {p_raw:15.3f} {p_scaled:7.3f}")

    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for s in stats:
        axes[0].hist(s["cos_samples"], bins=80, density=True, histtype="step", label=f"d={s['d']}")
    axes[0].set_title("cosine of two random Gaussian vectors")
    axes[0].set_xlabel("cos θ")
    axes[0].legend(fontsize=7)
    ds = np.array([s["d"] for s in stats])
    axes[1].loglog(ds, [s["cos_std"] for s in stats], "o-", label="measured std(cos)")
    axes[1].loglog(ds, 1 / np.sqrt(ds), "k--", label="1/sqrt(d)")
    axes[1].loglog(ds, [s["norm_std"] for s in stats], "s-", label="measured std(||x||)")
    axes[1].set_xlabel("d")
    axes[1].legend()
    axes[1].set_title("concentration")
    axes[2].semilogx(ds, [s["max_p_raw"] for s in stats], "o-", label="softmax(q·k)")
    axes[2].semilogx(ds, [s["max_p_scaled"] for s in stats], "s-", label="softmax(q·k/√d)")
    axes[2].axhline(1 / 64, color="k", ls=":", label="uniform (1/64)")
    axes[2].set_xlabel("d")
    axes[2].set_ylabel("mean max attention weight")
    axes[2].legend()
    axes[2].set_title("why attention scales by 1/√d")
    fig.tight_layout()
    fig.savefig(OUT / "e2_high_dim.png", dpi=130)
    print(f"\nwrote {OUT / 'e2_high_dim.png'}")


if __name__ == "__main__":
    main()
