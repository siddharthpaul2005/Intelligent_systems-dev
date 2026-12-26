# Vectors, Dot Products, Matrices, and Matrix–Vector Multiplication

> **Phase 0 · Topic 01** · Prerequisites: none · Next: matrix multiplication and linear maps
>
> **Why this comes first.** A GPT forward pass is almost entirely matrix multiplication.
> Embeddings are vectors. Attention scores are dot products. A linear layer is a
> matrix–vector product. Everything later in this curriculum assumes these operations are
> second nature, both on paper and in memory.

---

## 1. Problem statement

A computer can only operate on numbers. To learn anything about words, images, users or
molecules, we need:

1. a **representation**: a way to turn each object into a list of numbers, chosen so that
   *geometric* relations between the lists (distance, angle, direction) reflect
   *semantic* relations between the objects; and
2. a family of **transformations** on those lists that is expressive, cheap to compute, and
   easy to optimise.

Vectors answer the first need. Linear maps, written as matrices, are the basic answer to the
second. This topic covers both, together with the one operation that connects them: the
**dot product**.

---

## 2. Historical background

- **Geometry turns into algebra (1600s).** Descartes and Fermat attached coordinates to
  points, so geometric questions became questions about lists of numbers.
- **Abstract vectors (1844).** Hermann Grassmann's *Ausdehnungslehre* defined linear
  combinations, linear independence and dimension in an abstract n-dimensional setting,
  decades ahead of its time. Hamilton's quaternions (1843) motivated the dot and cross
  products, which **Gibbs** and **Heaviside** separated out as modern vector analysis in the
  1880s.
- **Matrices (1850–1858).** Sylvester coined the term "matrix" (1850). **Cayley's** *A Memoir
  on the Theory of Matrices* (1858) treated matrices as algebraic objects with their own
  multiplication, defined so that it composes linear substitutions.
- **Numerical linear algebra (1940s–1990s).** Von Neumann and Goldstine (1947) analysed
  rounding error in matrix computations. **BLAS** (Basic Linear Algebra Subprograms, Lawson
  et al., 1979) standardised vector and matrix kernels so that hardware vendors could optimise
  them once for everyone. LINPACK, and later **LAPACK** (1992), built on top of BLAS. NumPy,
  PyTorch and cuBLAS are direct descendants of this lineage.
- **Vectors as meaning.** Rosenblatt's perceptron (1958) is a dot product followed by a
  threshold. The distributional hypothesis (Harris 1954; Firth 1957: words are characterised
  by the company they keep) led to *learned* word vectors: Bengio et al., *A Neural
  Probabilistic Language Model* (2003), and Mikolov et al., *word2vec* (2013). In word2vec,
  directions in embedding space carry meaning. Every modern LLM begins by mapping tokens to
  vectors.
- **Hardware.** GPUs (CUDA, 2007) made dense linear algebra extremely cheap. Much of the
  history of deep learning since 2012 is the history of turning more of the problem into
  large matrix multiplications.

---

## 3. Intuitive explanation

There are three equivalent ways to see a vector $\mathbf{x} \in \mathbb{R}^n$:

| View | Picture | Where it is used |
|---|---|---|
| **Array** (CS) | `[x1, x2, ..., xn]`, n numbers in contiguous memory | implementation |
| **Arrow / point** (geometry) | an arrow from the origin, or a point in n-dimensional space | reasoning about similarity and distance |
| **Element of a vector space** (algebra) | anything you can add and scale | proofs; generalises to functions and polynomials |

**The dot product** $\mathbf{a}\cdot\mathbf{b}$ measures how much two vectors *point the same
way*, scaled by their lengths. It is large and positive when they are aligned, zero when they
are perpendicular, and negative when they point in opposite directions. Equivalently, it is
the length of $\mathbf{a}$'s shadow on $\mathbf{b}$, multiplied by $\|\mathbf{b}\|$.

**A matrix** $A \in \mathbb{R}^{m\times n}$ is best thought of as a *function*: it takes
vectors in $\mathbb{R}^n$ to vectors in $\mathbb{R}^m$. There are two ways to compute
$A\mathbf{x}$, and you need both:

- **Row view:** each output entry is a dot product, $y_i = (\text{row } i)\cdot \mathbf{x}$.
  Row $i$ is a "detector", and $y_i$ says how strongly $\mathbf{x}$ matches it. *This is a
  neuron: a layer of neurons is a stack of detectors.*
- **Column view:** the output is a weighted mix of the columns,
  $A\mathbf{x} = x_1\mathbf{a}_1 + \dots + x_n\mathbf{a}_n$. The columns are where the basis
  vectors land, and $\mathbf{x}$ says how much of each to take. *An embedding lookup is
  exactly this, with $\mathbf{x}$ one-hot.*

Analogy (useful, but not a replacement for the mathematics): a matrix is a recipe book. Its
columns are ingredients, and $\mathbf{x}$ says how much of each ingredient goes in.

---

## 4. Mathematical foundations

### 4.1 Vectors and the space ℝⁿ

$\mathbb{R}^n$ is the set of ordered $n$-tuples of real numbers. By convention a vector is a
**column**:
$$
\mathbf{x} = \begin{bmatrix} x_1 \\ \vdots \\ x_n \end{bmatrix} \in \mathbb{R}^n,
\qquad \mathbf{x}^\top = [x_1, \dots, x_n] \text{ (a row vector).}
$$
The two basic operations are defined componentwise:
$$
(\mathbf{x}+\mathbf{y})_i = x_i + y_i, \qquad (\alpha\mathbf{x})_i = \alpha x_i,\quad \alpha\in\mathbb{R}.
$$
With these operations $\mathbb{R}^n$ is a **vector space**: addition is associative and
commutative, there is a zero vector $\mathbf{0}$, every $\mathbf{x}$ has an inverse
$-\mathbf{x}$, and scalar multiplication distributes over vector addition and over scalar
addition, with $1\cdot\mathbf{x}=\mathbf{x}$. (Topic 03 treats abstract vector spaces in
general.)

A **linear combination** of $\mathbf{v}_1,\dots,\mathbf{v}_k$ is
$\sum_j c_j \mathbf{v}_j$. The **standard basis** vectors $\mathbf{e}_1,\dots,\mathbf{e}_n$
($\mathbf{e}_i$ has a 1 in position $i$ and zeros elsewhere) give
$\mathbf{x} = \sum_i x_i \mathbf{e}_i$. The coordinates of a vector *are* its coefficients
in the standard basis.

### 4.2 Norms: measuring size

A **norm** is a function $\|\cdot\|:\mathbb{R}^n\to\mathbb{R}$ satisfying, for all
$\mathbf{x},\mathbf{y}$ and $\alpha$:

1. $\|\mathbf{x}\|\ge 0$, with equality iff $\mathbf{x}=\mathbf{0}$ (positive definiteness);
2. $\|\alpha\mathbf{x}\| = |\alpha|\,\|\mathbf{x}\|$ (homogeneity);
3. $\|\mathbf{x}+\mathbf{y}\|\le\|\mathbf{x}\|+\|\mathbf{y}\|$ (triangle inequality).

The norms you will use constantly are the $p$-norms $\|\mathbf{x}\|_p = \left(\sum_i |x_i|^p\right)^{1/p}$:
$$
\|\mathbf{x}\|_2 = \sqrt{\textstyle\sum_i x_i^2}, \qquad
\|\mathbf{x}\|_1 = \textstyle\sum_i |x_i|, \qquad
\|\mathbf{x}\|_\infty = \max_i |x_i|.
$$
$\ell_2$ is Euclidean length. $\ell_1$ underlies sparsity (Lasso). $\ell_\infty$ shows up in
adversarial robustness and in gradient clipping by value. In ML, "$\|\mathbf{x}\|$" with no
subscript means $\ell_2$. The **distance** between two vectors is
$\|\mathbf{x}-\mathbf{y}\|$. A **unit vector** has $\|\mathbf{u}\|=1$, and
**normalising** a nonzero vector means $\hat{\mathbf{x}} = \mathbf{x}/\|\mathbf{x}\|$.

### 4.3 The dot product (inner product)

**Algebraic definition.**
$$
\mathbf{a}\cdot\mathbf{b} \;=\; \mathbf{a}^\top\mathbf{b} \;=\; \sum_{i=1}^n a_i b_i .
$$

**Properties.** These follow directly from the definition; check each one yourself.

- Symmetry: $\mathbf{a}\cdot\mathbf{b}=\mathbf{b}\cdot\mathbf{a}$.
- Linearity in each argument: $(\alpha\mathbf{a}+\beta\mathbf{c})\cdot\mathbf{b} = \alpha\,\mathbf{a}\cdot\mathbf{b}+\beta\,\mathbf{c}\cdot\mathbf{b}$.
- Positive definiteness: $\mathbf{a}\cdot\mathbf{a}=\|\mathbf{a}\|_2^2 \ge 0$, with equality iff $\mathbf{a}=\mathbf{0}$.

Any function with these three properties is called an **inner product**
$\langle\cdot,\cdot\rangle$. The dot product is the standard one on $\mathbb{R}^n$.

**Geometric form** (derived in §5.1):
$$
\mathbf{a}\cdot\mathbf{b} = \|\mathbf{a}\|\,\|\mathbf{b}\|\cos\theta,
$$
where $\theta\in[0,\pi]$ is the angle between the vectors. It follows that:

- **Orthogonality:** $\mathbf{a}\perp\mathbf{b} \iff \mathbf{a}\cdot\mathbf{b}=0$.
- **Cosine similarity:** $\cos\theta = \dfrac{\mathbf{a}\cdot\mathbf{b}}{\|\mathbf{a}\|\|\mathbf{b}\|}\in[-1,1]$.
  This compares directions while ignoring magnitudes, and it is the standard similarity
  measure for embeddings.
- **Scalar projection** of $\mathbf{a}$ onto $\mathbf{b}$: $\dfrac{\mathbf{a}\cdot\mathbf{b}}{\|\mathbf{b}\|}$.
  **Vector projection:** $\operatorname{proj}_{\mathbf{b}}\mathbf{a} = \dfrac{\mathbf{a}\cdot\mathbf{b}}{\mathbf{b}\cdot\mathbf{b}}\,\mathbf{b}$ (derived in §5.4).

**Cauchy–Schwarz inequality** (proved in §5.2):
$$
|\mathbf{a}\cdot\mathbf{b}| \le \|\mathbf{a}\|\,\|\mathbf{b}\|,
$$
with equality iff one vector is a scalar multiple of the other. This inequality is what
guarantees $|\cos\theta|\le1$, so the "angle" in $n$ dimensions is well defined. It is also
the *definition* of angle in spaces you cannot draw.

### 4.4 Matrices

A matrix $A\in\mathbb{R}^{m\times n}$ has $m$ rows and $n$ columns, with entry $A_{ij}$ in
row $i$, column $j$. We write its columns as $\mathbf{a}_j\in\mathbb{R}^m$ and its rows as
$\tilde{\mathbf{a}}_i^\top$ (with $\tilde{\mathbf{a}}_i\in\mathbb{R}^n$):
$$
A = \begin{bmatrix} | & & | \\ \mathbf{a}_1 & \cdots & \mathbf{a}_n \\ | & & | \end{bmatrix}
  = \begin{bmatrix} \text{—}\; \tilde{\mathbf{a}}_1^\top \;\text{—} \\ \vdots \\ \text{—}\; \tilde{\mathbf{a}}_m^\top \;\text{—} \end{bmatrix}.
$$
The **transpose** is defined by $(A^\top)_{ij} = A_{ji}$. A matrix is **square** if $m=n$,
**symmetric** if $A=A^\top$, and **diagonal** if $A_{ij}=0$ for $i\ne j$. The **identity**
$I_n$ is diagonal with ones on the diagonal.

### 4.5 Matrix–vector multiplication

For $A\in\mathbb{R}^{m\times n}$ and $\mathbf{x}\in\mathbb{R}^n$, the product $A\mathbf{x}\in\mathbb{R}^m$ is defined as
$$
(A\mathbf{x})_i = \sum_{j=1}^{n} A_{ij}\,x_j, \qquad i = 1,\dots,m.
$$
Shape rule: $(m\times n)(n\times 1) \to (m\times 1)$. **The inner dimensions must match.**

**Row view:** $(A\mathbf{x})_i = \tilde{\mathbf{a}}_i\cdot\mathbf{x}$, giving $m$ dot products.
**Column view:** $A\mathbf{x} = \sum_j x_j\,\mathbf{a}_j$, a linear combination of the columns.
§5.5 proves the two views agree.

**Linearity.** $A(\alpha\mathbf{x}+\beta\mathbf{y}) = \alpha A\mathbf{x}+\beta A\mathbf{y}$.
Conversely, *every* linear map $\mathbb{R}^n\to\mathbb{R}^m$ is multiplication by some
matrix, and that matrix's columns are the images of the basis vectors (§5.6). So "matrix"
and "linear map" are the same concept seen through two lenses.

### 4.6 Geometric zoo in ℝ²

| Matrix | Effect |
|---|---|
| $\begin{bmatrix} s_1 & 0 \\ 0 & s_2 \end{bmatrix}$ | scale the axes by $s_1$ and $s_2$ (a negative $s$ reflects) |
| $\begin{bmatrix} \cos\phi & -\sin\phi \\ \sin\phi & \cos\phi \end{bmatrix}$ | rotate counter-clockwise by $\phi$ (§5.7) |
| $\begin{bmatrix} 1 & k \\ 0 & 1 \end{bmatrix}$ | shear: horizontal shift proportional to $y$ |
| $\begin{bmatrix} 1 & 0 \\ 0 & 0 \end{bmatrix}$ | project onto the $x$-axis; a dimension is destroyed and cannot be undone |
| $\mathbf{u}\mathbf{u}^\top$ with $\|\mathbf{u}\|=1$ | project onto the line spanned by $\mathbf{u}$ |

Every linear map sends the origin to the origin, keeps lines straight, keeps parallel lines
parallel, and keeps grid lines evenly spaced. A *translation* $\mathbf{x}\mapsto\mathbf{x}+\mathbf{b}$
is **not** linear, which is why a neural layer is written $W\mathbf{x}+\mathbf{b}$: an
**affine** map.

### 4.7 Connections to ML (to be developed in later topics)

- **Linear layer:** $\mathbf{y}=W\mathbf{x}+\mathbf{b}$ with $W\in\mathbb{R}^{d_\text{out}\times d_\text{in}}$. Each output unit computes a dot product between its weight row and the input.
- **Embedding lookup:** $E\in\mathbb{R}^{d\times |V|}$, and token $t$ has embedding $E\mathbf{e}_t$, which is column $t$. (Implementations index the column directly instead of multiplying, but mathematically it is a matrix–vector product with a one-hot vector.)
- **Attention score:** $s_{ij} = \mathbf{q}_i\cdot\mathbf{k}_j/\sqrt{d_k}$. Experiment 2 shows where the $\sqrt{d_k}$ comes from.
- **Logits:** the output layer computes $\mathbf{h}\cdot\mathbf{w}_v$ for every vocabulary item $v$. The predicted next token is the one whose output vector is most aligned with the hidden state.

---

## 5. Detailed derivations

### 5.1 Geometric form: a·b = ‖a‖‖b‖ cos θ

Consider the triangle with sides $\mathbf{a}$, $\mathbf{b}$ and $\mathbf{a}-\mathbf{b}$. The
**law of cosines** (plane geometry) gives
$$
\|\mathbf{a}-\mathbf{b}\|^2 = \|\mathbf{a}\|^2 + \|\mathbf{b}\|^2 - 2\|\mathbf{a}\|\|\mathbf{b}\|\cos\theta.
$$
Expand the left-hand side using only bilinearity and symmetry of the dot product:
$$
\|\mathbf{a}-\mathbf{b}\|^2 = (\mathbf{a}-\mathbf{b})\cdot(\mathbf{a}-\mathbf{b})
= \mathbf{a}\cdot\mathbf{a} - 2\,\mathbf{a}\cdot\mathbf{b} + \mathbf{b}\cdot\mathbf{b}
= \|\mathbf{a}\|^2 - 2\,\mathbf{a}\cdot\mathbf{b} + \|\mathbf{b}\|^2 .
$$
Setting the two expressions equal and cancelling $\|\mathbf{a}\|^2+\|\mathbf{b}\|^2$:
$$
-2\,\mathbf{a}\cdot\mathbf{b} = -2\|\mathbf{a}\|\|\mathbf{b}\|\cos\theta
\quad\Longrightarrow\quad \mathbf{a}\cdot\mathbf{b} = \|\mathbf{a}\|\|\mathbf{b}\|\cos\theta. \qquad\blacksquare
$$
*Comment.* This argument works in 2D and 3D, where the law of cosines is available. In
$\mathbb{R}^n$ we turn it around and **define**
$\cos\theta := \mathbf{a}\cdot\mathbf{b}/(\|\mathbf{a}\|\|\mathbf{b}\|)$. Cauchy–Schwarz
(§5.2) is exactly what makes this definition legitimate.

### 5.2 Cauchy–Schwarz

If $\mathbf{b}=\mathbf{0}$, both sides are 0. Otherwise, for every real $t$,
$$
0 \le \|\mathbf{a}-t\mathbf{b}\|^2 = \|\mathbf{a}\|^2 - 2t\,(\mathbf{a}\cdot\mathbf{b}) + t^2\|\mathbf{b}\|^2 =: q(t).
$$
$q$ is a quadratic in $t$ with positive leading coefficient, and it is never negative, so it
has at most one real root. Its discriminant is therefore $\le 0$:
$$
4(\mathbf{a}\cdot\mathbf{b})^2 - 4\|\mathbf{a}\|^2\|\mathbf{b}\|^2 \le 0
\quad\Longrightarrow\quad |\mathbf{a}\cdot\mathbf{b}|\le\|\mathbf{a}\|\|\mathbf{b}\|.
$$
Equality holds iff the discriminant is $0$, iff $q(t^*)=0$ for some $t^*$, iff
$\mathbf{a}=t^*\mathbf{b}$. $\blacksquare$

(An alternative proof: minimise $q$ at $t^*=\mathbf{a}\cdot\mathbf{b}/\|\mathbf{b}\|^2$ and
substitute. Do this in the exercises. That $t^*$ is the projection coefficient from §5.4,
which is no coincidence.)

### 5.3 Triangle inequality for ℓ₂ (from Cauchy–Schwarz)

$$
\|\mathbf{a}+\mathbf{b}\|^2 = \|\mathbf{a}\|^2 + 2\,\mathbf{a}\cdot\mathbf{b} + \|\mathbf{b}\|^2
\le \|\mathbf{a}\|^2 + 2\|\mathbf{a}\|\|\mathbf{b}\| + \|\mathbf{b}\|^2 = (\|\mathbf{a}\|+\|\mathbf{b}\|)^2 .
$$
Take square roots, since both sides are nonnegative. $\blacksquare$ This proves that $\ell_2$
really is a norm.

### 5.4 Orthogonal projection onto a line

We want the point $\mathbf{p}=t\mathbf{b}$ on the line through $\mathbf{b}$ that is closest
to $\mathbf{a}$. Minimise $f(t)=\|\mathbf{a}-t\mathbf{b}\|^2 = \|\mathbf{a}\|^2 - 2t\,\mathbf{a}\cdot\mathbf{b} + t^2\|\mathbf{b}\|^2$:
$$
f'(t) = -2\,\mathbf{a}\cdot\mathbf{b} + 2t\|\mathbf{b}\|^2 = 0 \;\Longrightarrow\; t^* = \frac{\mathbf{a}\cdot\mathbf{b}}{\mathbf{b}\cdot\mathbf{b}},
\qquad \operatorname{proj}_{\mathbf{b}}\mathbf{a} = \frac{\mathbf{a}\cdot\mathbf{b}}{\mathbf{b}\cdot\mathbf{b}}\,\mathbf{b}.
$$
($f''=2\|\mathbf{b}\|^2>0$, so this is a minimum.) **Check:** the residual
$\mathbf{r}=\mathbf{a}-t^*\mathbf{b}$ is orthogonal to $\mathbf{b}$:
$\mathbf{r}\cdot\mathbf{b} = \mathbf{a}\cdot\mathbf{b} - t^*\|\mathbf{b}\|^2 = 0$. Rewriting,
$\operatorname{proj}_{\mathbf{b}}\mathbf{a} = \frac{\mathbf{b}\mathbf{b}^\top}{\mathbf{b}^\top\mathbf{b}}\mathbf{a}$,
so the projection is itself a matrix, $P=\mathbf{b}\mathbf{b}^\top/\mathbf{b}^\top\mathbf{b}$.
This is the one-dimensional case of least squares (topic 04 and linear regression).

### 5.5 Row view = column view

Entry $i$ of the column-view vector $\sum_j x_j\mathbf{a}_j$ is
$\sum_j x_j (\mathbf{a}_j)_i = \sum_j x_j A_{ij}$. Entry $i$ of the row view is
$\tilde{\mathbf{a}}_i\cdot\mathbf{x} = \sum_j A_{ij}x_j$. These are the same finite sum with
the multiplication commuted. $\blacksquare$ The two views are two **loop orders** of the
same double loop (over $i$ then $j$, versus over $j$ then $i$). Which order is faster on real
hardware depends on memory layout; see §6.

### 5.6 Every linear map is a matrix

Let $T:\mathbb{R}^n\to\mathbb{R}^m$ be linear. Write $\mathbf{x}=\sum_j x_j\mathbf{e}_j$. By linearity,
$$
T(\mathbf{x}) = T\Big(\sum_j x_j \mathbf{e}_j\Big) = \sum_j x_j\,T(\mathbf{e}_j).
$$
Define $A$ as the matrix whose $j$-th column is $T(\mathbf{e}_j)$. Then by the column view
$T(\mathbf{x}) = A\mathbf{x}$ for all $\mathbf{x}$. $A$ is unique, because any $A'$ with the
same action must satisfy $A'\mathbf{e}_j = T(\mathbf{e}_j)$, and $A'\mathbf{e}_j$ is the
$j$-th column of $A'$. $\blacksquare$

**Engineering consequence.** To find the matrix of any linear operation, feed in the basis
vectors and record the outputs as columns. You will use this to build rotation matrices, to
derive Jacobians, and to understand what each attention head "writes".

### 5.7 The 2D rotation matrix

Rotating by $\phi$ counter-clockwise sends $\mathbf{e}_1=(1,0)$ to $(\cos\phi,\sin\phi)$
(the unit circle), and sends $\mathbf{e}_2=(0,1)$, which sits at angle $\pi/2$, to
$(\cos(\phi+\tfrac{\pi}{2}), \sin(\phi+\tfrac{\pi}{2})) = (-\sin\phi,\cos\phi)$. Rotation is
linear (it preserves parallelograms, hence sums, and it preserves scaling). By §5.6:
$$
R_\phi = \begin{bmatrix} \cos\phi & -\sin\phi \\ \sin\phi & \cos\phi \end{bmatrix}.
$$
Rotations preserve dot products: $(R\mathbf{a})\cdot(R\mathbf{b})=\mathbf{a}\cdot\mathbf{b}$
(an exercise). Keep this in mind: **RoPE** (phase 9) rotates query and key vectors by
position-dependent angles so that the dot product depends only on *relative* position.

### 5.8 The transpose moves a matrix across a dot product

$$
(A\mathbf{x})\cdot\mathbf{y} = \sum_i \Big(\sum_j A_{ij}x_j\Big) y_i = \sum_j x_j \Big(\sum_i A_{ij} y_i\Big) = \sum_j x_j (A^\top\mathbf{y})_j = \mathbf{x}\cdot(A^\top\mathbf{y}).
$$
The middle step swaps the order of two finite sums. This identity is the heart of
**backpropagation through a linear layer**: if $\mathbf{y}=W\mathbf{x}$, the gradient
flowing back to $\mathbf{x}$ is $W^\top$ times the gradient arriving at $\mathbf{y}$ (phase 2).

---

## 6. Architecture and algorithm: how this runs on a machine

### 6.1 Memory layout

A matrix is stored as a **flat 1-D buffer** plus metadata (shape, dtype, strides). NumPy and
PyTorch default to **row-major** (C order): $A_{ij}$ sits at offset $i\cdot n + j$. The
**stride** of an axis is the number of bytes to skip to move one step along it. For a
float32 $m\times n$ row-major array, the strides are $(4n, 4)$ bytes.

- `A.T` copies nothing. It swaps the strides, giving $(4, 4n)$: a *view*. This is why `.T`
  is $O(1)$, and why the result is non-contiguous (`x.is_contiguous()` returns False in
  PyTorch).
- Caches load **cache lines** (typically 64 bytes, i.e. 16 float32 values). Walking along a
  row in row-major order is sequential and cache-friendly. Walking down a column jumps $4n$
  bytes per step, so each access can miss the cache.
- For $A\mathbf{x}$ in row-major order, the **row view** (an inner loop over $j$) reads $A$
  sequentially. The column view reads it with stride $n$. This is the same arithmetic with a
  different speed. Measure it in exercise C4.

### 6.2 Operation counts

| Operation | FLOPs (multiply + add) | Memory traffic | Arithmetic intensity |
|---|---|---|---|
| $\mathbf{a}\cdot\mathbf{b}$, $n$-dim | $2n-1\approx 2n$ | read $2n$ values | $\approx 1$ FLOP / value |
| $A\mathbf{x}$, $A\in\mathbb{R}^{m\times n}$ | $\approx 2mn$ | read $mn+n$, write $m$ | $\approx 2$ FLOP / matrix element |
| $AB$, $n\times n$ by $n\times n$ | $\approx 2n^3$ | $3n^2$ values | $\sim n$ (grows with $n$) |

**Arithmetic intensity** (FLOPs per byte moved) decides whether an operation is
**compute-bound** or **memory-bound**. A GPU can do tens of TFLOPs but moves only hundreds
of GB/s. Matrix–vector products do about one multiply-add per matrix element loaded, so they
are **memory-bound**: their speed is set by bandwidth, not by FLOPs. Matrix–matrix products
reuse each element $\sim n$ times, so they can be compute-bound. This one distinction
explains a lot of LLM engineering:

- **Training and prefill** process many tokens at once (matrix–matrix), so they are compute-bound.
- **Autoregressive decoding** generates one token at a time, so each layer does a
  matrix–vector product against all the weights. It is memory-bandwidth-bound. That is why
  quantisation (fewer bytes per weight), batching (turning matvecs back into matmuls), and
  speculative decoding work (phases 8 and 10).

### 6.3 Why vectorise

A Python `for` loop pays interpreter overhead on every element: boxing floats, dynamic
dispatch, reference counting. That costs tens of nanoseconds per element. `numpy.dot` hands
one contiguous buffer to compiled BLAS code that uses SIMD instructions (AVX2 on your Ryzen:
8 float32 values per instruction), multiple cores, and cache blocking. Expect speedups of
**100–1000×** on large vectors. You will measure this in Experiment 1. The lesson, which
holds for the whole curriculum: **express computation as whole-array operations** and let
optimised kernels do the loops. On a GPU the same principle is even stronger, because launch
overhead is around 5–10 μs per kernel.

### 6.4 Numerical considerations

- **Floating point is not real arithmetic.** float32 has a 24-bit significand (about 7
  decimal digits, unit roundoff $u\approx 6\times10^{-8}$). Addition is **not associative**:
  `(a+b)+c != a+(b+c)` in general. The order of the sum therefore changes the result, and two
  correct dot-product implementations can disagree in the last few digits.
- **Accumulation error.** Naive left-to-right summation of $n$ terms has a worst-case error
  bound that grows like $n\,u\sum|a_ib_i|$. **Pairwise (tree) summation** grows like
  $\log_2 n\cdot u\sum|a_ib_i|$. NumPy uses pairwise summation for `sum`. Compare the methods
  against a float64 reference in exercise C5.
- **Catastrophic cancellation.** When $\mathbf{a}\cdot\mathbf{b}\approx 0$ but the individual
  terms are large, the relative error of the result can be huge.
- **Low precision.** float16 has a 10-bit mantissa and overflows above 65504. bfloat16 has
  float32's exponent range but only 8 bits of mantissa (about 2–3 digits). GPUs therefore
  multiply in bf16/fp16 and **accumulate in fp32**. Your RTX 3050 (Ampere) has Tensor Cores
  that do exactly this. Mixed-precision training (phase 10) rests on this point.
- **Normalising safely:** compute $\mathbf{x}/\max(\|\mathbf{x}\|,\varepsilon)$ to avoid
  dividing by zero. For extreme magnitudes, scale by $\max_i|x_i|$ first to avoid overflow
  in $\sum x_i^2$ (this is what `hypot` / BLAS `nrm2` do).

---

## 7. Implementation

Two layers of implementation:

1. **[`impl/linalg_scratch.py`](impl/linalg_scratch.py)**: pure Python, no NumPy. `Vector`
   and `Matrix` classes with addition, scaling, dot product, norms, cosine similarity,
   projection, transpose, and matrix–vector multiplication in both row and column form. The
   point is to have written every loop yourself once.
2. **[`impl/linalg_numpy.py`](impl/linalg_numpy.py)**: the same operations in NumPy, plus
   tests that check the scratch implementation against NumPy on random inputs, and a
   demonstration of strides and views.

Run them:
```powershell
uv run python 00-mathematical-foundations/01-vectors-and-matrices/impl/linalg_scratch.py
uv run python 00-mathematical-foundations/01-vectors-and-matrices/impl/linalg_numpy.py
```

Some methods in `linalg_scratch.py` are deliberately left as `raise NotImplementedError`.
**Implementing them is part of the exercises.** The self-test at the bottom of the file will
fail until you do.

---

## 8. Experimental results

*To be filled in by the student after running the experiments. Record hardware, library
versions, seeds, plots, and conclusions. Separate what you **measured** from what you
**expected**.*

### Experiment 1: the cost of a dot product and a matvec ([`experiments/e1_speed.py`](experiments/e1_speed.py))
Pure Python vs NumPy vs PyTorch-CUDA for $n$ from $10^2$ to $10^7$ (dot product) and for
square matvecs. Hypotheses to test: (a) Python grows linearly with a large constant; (b)
NumPy has a fixed overhead that dominates at small $n$; (c) the GPU loses at small $n$
because of launch and transfer overhead and wins at large $n$; (d) the achieved matvec
throughput, in GB/s, is close to the memory bandwidth of the device that ran it.

*Results:* —

### Experiment 2: geometry in high dimensions ([`experiments/e2_high_dim.py`](experiments/e2_high_dim.py))
For random Gaussian vectors in $\mathbb{R}^d$: how does the norm behave as $d$ grows? The
cosine between two independent vectors? The spread of the dot product? Hypotheses, to be
**derived** in the exercises and then **measured**: $\|\mathbf{x}\|\approx\sqrt d$;
$\cos\theta\approx 0$ with standard deviation $\approx 1/\sqrt d$; and
$\operatorname{Var}(\mathbf{q}\cdot\mathbf{k}) = d$, which motivates the $1/\sqrt{d_k}$ in
attention.

*Results:* —

---

## 9. Limitations

- **Linear maps are weak on their own.** A composition of linear maps is still linear (topic
  02), and no linear classifier solves XOR. Depth only helps when nonlinearities sit between
  the layers (phase 2).
- **The dot product mixes magnitude and direction.** A large-norm vector can dominate
  similarity scores. Cosine similarity throws magnitude away entirely, even when magnitude
  carries information (for example frequency or confidence).
- **High-dimensional geometry is counter-intuitive.** Random vectors are nearly orthogonal,
  and distances concentrate (Experiment 2), so nearest-neighbour search and distance-based
  intuitions from 2D/3D can mislead.
- **Finite precision.** Every result in §4–5 is exact over $\mathbb{R}$. Machines compute in
  floating point, so identities hold only approximately, and order of operations matters.
- **The standard basis is arbitrary.** Learned representations have no reason to align
  meaning with coordinate axes. Interpretability research (phase 11) studies which
  *directions* matter, not which coordinates.

---

## 10. Research references

**Primary curriculum:** this note plus `exercises.md`.

**Supplementary, at the point of use:**

- *Visual intuition, watch first:* 3Blue1Brown, **Essence of Linear Algebra**, chapters 1–4
  (Vectors; Linear combinations, span, and basis vectors; Linear transformations and
  matrices; Matrix multiplication as composition) and chapter 9 (Dot products and duality).
  About 60 minutes in total.
- *University lectures:* MIT OCW **18.06 Linear Algebra** (Gilbert Strang, Spring 2010),
  Lecture 1 "The geometry of linear equations" (row picture vs column picture, which is
  exactly §5.5).
- *Textbook:* Deisenroth, Faisal & Ong, **Mathematics for Machine Learning** (free PDF),
  §2.1–2.2 (systems of equations, matrices) and §3.1–3.4 (norms, inner products, lengths
  and distances, angles and orthogonality).
- *Stanford:* **CS229 section handout, "Linear Algebra Review and Reference"** (Zico Kolter,
  updated by Chuong Do, 2015), <https://cs229.stanford.edu/section/cs229-linalg.pdf>.
  Read **§1 Basic Concepts and Notation**, **§2.1 Vector-Vector Products**, **§2.2
  Matrix-Vector Products**, and from §3 only **3.1 Identity and Diagonal Matrices**, **3.2
  The Transpose**, **3.3 Symmetric Matrices** and **3.5 Norms**. Skip §2.3 for now; it is the
  next topic. Afterwards, check that you can reproduce the handout's four views of
  matrix–vector products in your own notation. *Verified 2026-12-26: the PDF is live and the
  section numbers above match its table of contents. CS229's current course pages (Summer
  2026 offering) are Stanford-login only, so public handouts like this one are what we can
  use.*

**Historical and primary sources:**
- A. Cayley, "A Memoir on the Theory of Matrices," *Phil. Trans. R. Soc.*, 1858.
- C. L. Lawson, R. J. Hanson, D. R. Kincaid, F. T. Krogh, "Basic Linear Algebra Subprograms
  for Fortran Usage," *ACM TOMS*, 1979.
- Y. Bengio, R. Ducharme, P. Vincent, C. Jauvin, "A Neural Probabilistic Language Model,"
  *JMLR*, 2003.
- T. Mikolov, K. Chen, G. Corrado, J. Dean, "Efficient Estimation of Word Representations in
  Vector Space," arXiv:1301.3781, 2013.
- N. J. Higham, *Accuracy and Stability of Numerical Algorithms*, 2nd ed., SIAM, 2002,
  ch. 3–4 (summation error), for reference only.

---

## 11. Further questions

1. The dot product is one inner product on $\mathbb{R}^n$. Is $\langle\mathbf{x},\mathbf{y}\rangle_M = \mathbf{x}^\top M\mathbf{y}$ an inner product for every matrix $M$? What conditions on $M$ are needed? (Leads to positive-definite matrices, topic 05.)
2. Attention uses $\mathbf{q}^\top\mathbf{k} = (W_Q\mathbf{x})^\top(W_K\mathbf{y}) = \mathbf{x}^\top (W_Q^\top W_K)\mathbf{y}$. What does this mean for which bilinear forms attention can represent, and what rank can $W_Q^\top W_K$ have when $d_k < d$?
3. If $\cos\theta\approx 0$ for random vectors in high dimensions, how many *nearly* orthogonal directions can $\mathbb{R}^d$ contain? (Johnson–Lindenstrauss; superposition in mechanistic interpretability.)
4. Why does GPU matvec throughput fall below peak bandwidth at small sizes? What sets the crossover point?
5. Why does every learned-embedding system end up using cosine similarity, or normalising its vectors, even though the model was trained with plain dot products?
