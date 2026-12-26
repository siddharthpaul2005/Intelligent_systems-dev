# Revision: Vectors, Dot Products, Matrices

??? question "Give the two formulas for the dot product, and say which one is the definition in $\mathbb{R}^n$."
    Algebraic: $\mathbf{a}\cdot\mathbf{b}=\sum_i a_ib_i$. Geometric: $\|\mathbf{a}\|\|\mathbf{b}\|\cos\theta$.
    In $\mathbb{R}^n$ the algebraic form is the definition, and the angle is *defined* by
    $\cos\theta = \mathbf{a}\cdot\mathbf{b}/(\|\mathbf{a}\|\|\mathbf{b}\|)$. Cauchy–Schwarz guarantees that this lies in $[-1,1]$.

??? question "State Cauchy–Schwarz and sketch a proof in two lines."
    $|\mathbf{a}\cdot\mathbf{b}|\le\|\mathbf{a}\|\|\mathbf{b}\|$. The quadratic $q(t)=\|\mathbf{a}-t\mathbf{b}\|^2\ge0$
    has discriminant $\le 0$, so $4(\mathbf{a}\cdot\mathbf{b})^2-4\|\mathbf{a}\|^2\|\mathbf{b}\|^2\le0$.
    Equality holds iff $\mathbf{a}$ and $\mathbf{b}$ are parallel.

??? question "Derive the projection of $\mathbf{a}$ onto $\mathbf{b}$. What property does the residual have?"
    Minimise $\|\mathbf{a}-t\mathbf{b}\|^2$ to get $t^*=\mathbf{a}\cdot\mathbf{b}/\mathbf{b}\cdot\mathbf{b}$, so
    $\operatorname{proj}=t^*\mathbf{b}=\frac{\mathbf{b}\mathbf{b}^\top}{\mathbf{b}^\top\mathbf{b}}\mathbf{a}$.
    The residual $\mathbf{a}-t^*\mathbf{b}$ is orthogonal to $\mathbf{b}$.

??? question "Describe $A\mathbf{x}$ in two ways. Which one describes a layer of neurons, and which one describes an embedding lookup?"
    Row view: $y_i=\tilde{\mathbf{a}}_i\cdot\mathbf{x}$, a stack of dot-product detectors. This is neurons.
    Column view: $\sum_j x_j\mathbf{a}_j$, a combination of the columns. With one-hot $\mathbf{x}$ it selects
    one column, which is an embedding lookup.

??? question "Why is every linear map $\mathbb{R}^n\to\mathbb{R}^m$ a matrix, and how do you find that matrix?"
    By linearity, $T(\mathbf{x})=\sum_j x_jT(\mathbf{e}_j)$. Put $T(\mathbf{e}_j)$ in column $j$. The
    matrix is unique, because its columns are forced.

??? question "Prove $(A\mathbf{x})\cdot\mathbf{y}=\mathbf{x}\cdot(A^\top\mathbf{y})$. Where does it show up in deep learning?"
    Write out the double sum and swap the order of summation. It is the backward pass of a linear layer:
    the gradient with respect to the input is $W^\top$ times the upstream gradient.

??? question "How many FLOPs does a matvec of an $m\times n$ matrix take? Is it compute-bound or memory-bound, and what does that imply for LLM decoding?"
    About $2mn$ FLOPs, reading $mn$ values: roughly 1 multiply-add per element loaded. It is memory-bound.
    Decoding one token at a time is a series of matvecs against all the weights, so it is limited by memory
    bandwidth. That is why quantisation, batching and speculative decoding help.

??? question "What are strides? Why is `A.T` $O(1)$ in NumPy and PyTorch?"
    The number of bytes to step along each axis in the flat buffer. Transposing only swaps the strides
    (and the shape), producing a view without copying. The result is non-contiguous.

??? question "Why is floating-point addition not associative, and what does that mean for dot products?"
    Each addition rounds to the nearest representable value, so the order of operations changes the rounding.
    Different summation orders (naive, pairwise, BLAS blocked, GPU tree) give slightly different results.
    The naive error bound grows like $O(nu)$, and pairwise summation like $O(u\log n)$.

??? question "For random $\mathbf{x},\mathbf{y}\sim\mathcal{N}(0,I_d)$: what are $\|\mathbf{x}\|$, $\cos\theta$, and $\operatorname{Var}(\mathbf{x}\cdot\mathbf{y})$?"
    $\|\mathbf{x}\|\approx\sqrt d$ (and its relative spread shrinks); $\cos\theta\approx0$ with standard deviation $\approx1/\sqrt d$;
    $\operatorname{Var}(\mathbf{x}\cdot\mathbf{y})=d$. Hence attention uses $\mathbf{q}\cdot\mathbf{k}/\sqrt{d_k}$, to keep the score
    variance around 1 so that softmax does not saturate.

??? question "Why is a neural layer $W\mathbf{x}+\mathbf{b}$ and not just $W\mathbf{x}$?"
    Linear maps fix the origin. A translation is affine, not linear. The bias lets the decision boundary
    $\mathbf{w}\cdot\mathbf{x}+b=0$ avoid passing through the origin.

??? question "What is the difference between float16 and bfloat16, and why do GPUs accumulate in fp32?"
    fp16 has 5 exponent bits and 10 mantissa bits (narrow range, max 65504). bf16 has 8 exponent bits
    (float32's range) and 7 mantissa bits (low precision). Long dot-product sums lose accuracy in low
    precision, so Tensor Cores multiply in fp16/bf16 and accumulate in fp32.
