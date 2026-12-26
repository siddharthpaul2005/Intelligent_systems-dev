# Exercises: Vectors, Dot Products, Matrices

**Rules:** do Parts A and B on paper first, then type the solutions in a `solutions/`
folder next to this file (Markdown + LaTeX). Show every step. For Part C, edit the code in
`impl/` until all self-tests pass. For Part D, write your **prediction before running**, then
record what you measured in `notes.md` §8.

Evidence required to move this topic to **IMPLEMENTED**: C1–C3 pass. To move it to
**EXPERIMENTED**: D1–D3 recorded with conclusions. Moving it to **MASTERED** also needs
B1–B6 checked in review and the oral questions in `revision.md` answered without notes.

---

## Part A: Computation (warm-up, by hand)

**A1.** Let $\mathbf{a}=(2,-1,3)$ and $\mathbf{b}=(1,4,-2)$. Compute $\mathbf{a}+\mathbf{b}$,
$3\mathbf{a}-2\mathbf{b}$, $\mathbf{a}\cdot\mathbf{b}$, $\|\mathbf{a}\|_1$, $\|\mathbf{a}\|_2$,
$\|\mathbf{a}\|_\infty$, the angle between them in degrees, and
$\operatorname{proj}_{\mathbf{b}}\mathbf{a}$. Verify that the residual is orthogonal to
$\mathbf{b}$.

**A2.** Let $A=\begin{bmatrix}1&2&0\\-1&0&3\end{bmatrix}$ and $\mathbf{x}=(2,1,-1)$. Compute
$A\mathbf{x}$ **twice**: once with the row view and once with the column view. Write out
what each view computes at each step.

**A3.** Find the $2\times 2$ matrix that (a) reflects across the line $y=x$; (b) rotates by
$90^\circ$ clockwise; (c) projects onto the line spanned by $(1,1)$. Use the
"columns = images of basis vectors" method from notes §5.6 for each, and check (c) against
$\mathbf{u}\mathbf{u}^\top$.

**A4.** What are the shapes of $A^\top A$, $AA^\top$, $\mathbf{x}^\top\mathbf{x}$ and
$\mathbf{x}\mathbf{x}^\top$ for $A\in\mathbb{R}^{5\times 3}$ and $\mathbf{x}\in\mathbb{R}^3$?
Which of these products are undefined: $A\mathbf{x}$, $\mathbf{x}A$, $\mathbf{x}^\top A^\top$,
$A^\top\mathbf{x}$?

---

## Part B: Derivations and proofs

**B1.** Prove from the definition that the dot product is bilinear and symmetric. Then prove
the **polarisation identity**
$\mathbf{a}\cdot\mathbf{b} = \tfrac14\left(\|\mathbf{a}+\mathbf{b}\|^2-\|\mathbf{a}-\mathbf{b}\|^2\right)$.
What does this identity tell you? (Hint: if you can measure lengths, you can recover the
inner product.)

**B2.** Re-prove Cauchy–Schwarz by **minimising** $q(t)=\|\mathbf{a}-t\mathbf{b}\|^2$:
find $t^*$, substitute, and use $q(t^*)\ge0$. Explain why $t^*$ is the same coefficient as
in the projection formula.

**B3.** Prove that a rotation matrix $R_\phi$ preserves dot products, and hence lengths and
angles. Then show that $R_\phi^\top R_\phi = I$. What does $R_\alpha R_\beta$ equal? (Compute
it, and use trig identities.)

**B4.** Show that $P=\mathbf{u}\mathbf{u}^\top$ (with $\|\mathbf{u}\|=1$) satisfies
$P^2=P$ and $P^\top=P$. Explain geometrically why projecting twice is the same as projecting
once. Is $P$ invertible? Explain why or why not, both geometrically and algebraically.

**B5.** *(High-dimensional geometry: derive before running Experiment 2.)* Let
$\mathbf{x},\mathbf{y}\in\mathbb{R}^d$ have i.i.d. $\mathcal{N}(0,1)$ entries, all independent.
Using only $\mathbb{E}[x_i]=0$, $\mathbb{E}[x_i^2]=1$, $\mathbb{E}[x_i^4]=3$ and independence:
  1. Compute $\mathbb{E}\|\mathbf{x}\|^2$ and $\operatorname{Var}\|\mathbf{x}\|^2$.
  2. Argue that $\|\mathbf{x}\|\approx\sqrt d$ and that the *relative* spread
     $\operatorname{std}(\|\mathbf{x}\|)/\sqrt d \to 0$. (Heuristic is fine; we will make it
     rigorous in the probability topics.)
  3. Compute $\mathbb{E}[\mathbf{x}\cdot\mathbf{y}]$ and $\operatorname{Var}(\mathbf{x}\cdot\mathbf{y})$.
  4. Combine the results: what is the approximate standard deviation of $\cos\theta$?

**B6.** *(Attention preview.)* Using B5.3, explain why raw scores $\mathbf{q}\cdot\mathbf{k}$
make softmax increasingly peaked as $d$ grows, and why dividing by $\sqrt{d}$ fixes the scale.
State precisely what assumption about $\mathbf{q}$ and $\mathbf{k}$ this argument needs. Is
the assumption true in a trained network? (Vaswani et al. 2017, §3.2.1, footnote 4 makes
this argument. Read just that paragraph.)

**B7.** *(Challenge.)* Prove that $\|\mathbf{x}\|_\infty\le\|\mathbf{x}\|_2\le\|\mathbf{x}\|_1\le\sqrt{n}\,\|\mathbf{x}\|_2$.
For each inequality, find a vector that achieves equality.

---

## Part C: Implementation

**C1.** In `impl/linalg_scratch.py`, implement `cosine_similarity`, `project_onto` and
`angle`. In a comment in the code, answer: why must `angle` clamp the cosine to
$[-1,1]$ before calling `acos`? Construct an input where *not* clamping crashes.

**C2.** Implement `matvec_cols` by indexing `self.buf` directly (no `self.col()`). All
self-tests must pass: `uv run python .../impl/linalg_scratch.py`.

**C3.** Run `impl/linalg_numpy.py` and read its output carefully. In a few sentences, explain
what `strides` are, why `A.T` is free, and why `A[:, 1]` is a strided view. Then implement
`pairwise_cosine` **yourself** in a new function, without looking at the provided one, and
check that it agrees.

**C4.** *(Loop order matters.)* Time `matvec_rows` vs `matvec_cols` in the scratch
implementation for $n=500$. Then, in NumPy, time `A @ x` vs `np.asfortranarray(A) @ x` vs
`A.T.T @ x` at $n=8000$. Report the numbers and explain them using notes §6.1. (Be honest
if the difference is small, and explain *why* it might be.)

**C5.** *(Floating point.)* Write three float32 dot-product functions: naive left-to-right
accumulation; pairwise / tree summation (recursive halves); and Kahan compensated summation.
Compare each against a float64 reference on $n=10^6$ random vectors, and on an adversarial
case (large positive and negative terms that nearly cancel). Report the relative errors. Which
is best, which is fastest, and what does `np.dot` do?

---

## Part D: Experiments

**D1.** Before running `experiments/e1_speed.py`, write down predictions: the Python-vs-NumPy
speedup at $n=10^6$; the $n$ at which CUDA starts beating NumPy for the dot product; and the
memory bandwidth you expect the matvec to reach on CPU and on GPU. (Look up your laptop's
RAM type and the RTX 3050 Laptop's memory spec. Cite the source.) Then run it, paste the
plot into `notes.md` §8, and explain every discrepancy from your predictions.

**D2.** Run `experiments/e2_high_dim.py`. Do the measurements match your derivations in
B5–B6? Paste the plot and table into `notes.md` §8, and state the conclusion in one sentence
that a researcher could quote.

**D3.** *(Open-ended: design your own.)* Pick one question and design a controlled
experiment for it: hypothesis, independent and dependent variables, controls, seeds,
results. Some ideas:
- Does cosine similarity between random vectors behave differently for **uniform** $[-1,1]$
  entries, or for **sparse** vectors (90% zeros)? Predict first.
- How does the float16 dot product's error grow with $n$ compared to float32? At what $n$
  does it become useless? What changes if you accumulate in float32?
- At what matrix size does your GPU's matvec reach 80% of its peak achieved bandwidth?
