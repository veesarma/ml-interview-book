# Derivations: mathematics

Every entry restates its setup, so you can read one without reading the others.
Row-major convention throughout: $X \in \R^{N \times d}$ holds one example per row, so
a linear layer is $XW + b$.

## The SVD, and what the singular values mean {#d-svd}

**Setup.** $A \in \R^{m \times n}$, any real matrix. Claim: $A = U \Sigma V^\top$ with
$U \in \R^{m \times m}$ and $V \in \R^{n \times n}$ orthogonal and $\Sigma$ diagonal
with non-negative entries $\sigma_1 \ge \sigma_2 \ge \dots \ge 0$.

**Derivation.** $A^\top A \in \R^{n \times n}$ is symmetric and positive semi-definite,
since $x^\top A^\top A x = \norm{Ax}^2 \ge 0$. The spectral theorem (below) gives an
orthonormal eigenbasis $v_1, \dots, v_n$ with eigenvalues $\lambda_i \ge 0$. Order them
decreasing and set $\sigma_i = \sqrt{\lambda_i}$.

For every $i$ with $\sigma_i > 0$ define

$$
u_i = \frac{1}{\sigma_i} A v_i.
$$

These are orthonormal, because

$$
u_i^\top u_j = \frac{1}{\sigma_i \sigma_j} v_i^\top A^\top A v_j
            = \frac{\lambda_j}{\sigma_i \sigma_j} v_i^\top v_j
            = \delta_{ij}.
$$

Extend $\{u_i\}$ to an orthonormal basis of $\R^m$. Then $A v_i = \sigma_i u_i$ for
every $i$, which written in matrix form is $AV = U\Sigma$, and right-multiplying by
$V^\top$ gives the claim. $\square$

**What it means.** Every linear map is a rotation, then an axis-aligned scaling, then
another rotation. The singular values are the scaling factors, so

$$
\boxed{\;\norm{A}_2 = \sigma_1, \qquad \norm{A}_F^2 = \sum_i \sigma_i^2\;}
$$

and the rank is the number of non-zero $\sigma_i$. Truncating after $k$ terms is the
best rank-$k$ approximation in both norms, which is the Eckart-Young theorem and the
reason SVD is what you reach for when compressing an embedding table.

**Used by**: [Linear algebra](../part01-math/01-linear-algebra.md).

## Eigendecomposition and the spectral theorem {#d-eigen}

**Setup.** $S \in \R^{n \times n}$ symmetric. Claim: $S = Q \Lambda Q^\top$ with $Q$
orthogonal and $\Lambda$ real diagonal.

**Derivation.** First, eigenvalues are real. If $Sv = \lambda v$ with $v \ne 0$
possibly complex, then

$$
\bar{v}^\top S v = \lambda \,\bar{v}^\top v, \qquad
\overline{\bar{v}^\top S v} = \bar{\lambda}\, \bar{v}^\top v,
$$

and the left sides are equal because $S$ is real and symmetric, so
$\lambda = \bar\lambda$.

Second, eigenvectors for distinct eigenvalues are orthogonal:

$$
\lambda_1 v_1^\top v_2 = (Sv_1)^\top v_2 = v_1^\top S v_2 = \lambda_2 v_1^\top v_2,
$$

so $(\lambda_1 - \lambda_2)\, v_1^\top v_2 = 0$, and with $\lambda_1 \ne \lambda_2$ the
inner product vanishes.

Third, induct on dimension. Take a unit eigenvector $v_1$, let $W = v_1^\perp$, and
note $S$ maps $W$ into $W$: for $w \in W$, $v_1^\top S w = (S v_1)^\top w =
\lambda_1 v_1^\top w = 0$. Apply the inductive hypothesis to $S$ restricted to $W$,
which is symmetric on an $(n-1)$-dimensional space. Collecting the resulting
orthonormal eigenvectors as columns of $Q$ gives $SQ = Q\Lambda$. $\square$

**What it means.** A symmetric matrix does nothing but stretch along $n$ orthogonal
directions. For a covariance matrix those directions are the principal components and
the eigenvalues are the variances along them, so the eigenvalue gap tells you how much
of an embedding you can throw away before the reconstruction stops being faithful.

**Used by**: [Linear algebra](../part01-math/01-linear-algebra.md).

## The softmax Jacobian and the cross-entropy gradient {#d-softmax-gradient}

**Setup.** Logits $z \in \R^{K}$, probabilities $p_i = e^{z_i} / \sum_j e^{z_j}$,
one-hot label $y$, loss $L = -\sum_k y_k \log p_k$.

**Derivation.** The Jacobian of softmax first. For $i = j$,

$$
\frac{\partial p_i}{\partial z_i}
= \frac{e^{z_i}\sum_j e^{z_j} - e^{z_i}e^{z_i}}{\left(\sum_j e^{z_j}\right)^2}
= p_i (1 - p_i),
$$

and for $i \ne j$,

$$
\frac{\partial p_i}{\partial z_j}
= \frac{-e^{z_i} e^{z_j}}{\left(\sum_k e^{z_k}\right)^2}
= -p_i p_j .
$$

Both cases are $\partial p_i / \partial z_j = p_i(\delta_{ij} - p_j)$.

Now the chain rule through the loss:

$$
\frac{\partial L}{\partial z_j}
= -\sum_k y_k \frac{1}{p_k} \frac{\partial p_k}{\partial z_j}
= -\sum_k y_k \frac{1}{p_k} p_k(\delta_{kj} - p_j)
= -\sum_k y_k (\delta_{kj} - p_j)
= -y_j + p_j \sum_k y_k .
$$

With $y$ one-hot, $\sum_k y_k = 1$, so

$$
\boxed{\;\frac{\partial L}{\partial z} = p - y\;}
$$

$\square$

**What it means.** The gradient is the error itself. Every wrong class is pushed down
in proportion to how much probability it stole, and the true class is pushed up by how
much it was missing. Note the cancellation of $1/p_k$ against $p_k$: that is why you
fuse softmax with cross-entropy in one kernel rather than composing them, since the
separate backward pass would compute and then cancel a term that explodes as
$p_k \to 0$.

**Used by**: [Information theory](../part01-math/05-information-theory.md),
[Neural networks](../part03-neural-nets/index.md).

## Gradient descent on a quadratic: the convergence condition {#d-gd-convergence}

**Setup.** $f(w) = \tfrac12 w^\top H w$ with $H$ symmetric positive definite,
eigenvalues $0 < \lambda_{\min} \le \dots \le \lambda_{\max} = L$. Update
$w_{t+1} = w_t - \eta \nabla f(w_t) = (I - \eta H) w_t$.

**Derivation.** Diagonalise $H = Q\Lambda Q^\top$ and change coordinates to
$u = Q^\top w$. The update decouples completely:

$$
u_{t+1,i} = (1 - \eta \lambda_i)\, u_{t,i}
\qquad\Longrightarrow\qquad
u_{t,i} = (1 - \eta\lambda_i)^t\, u_{0,i}.
$$

Each coordinate is a geometric sequence, so it converges to zero exactly when
$|1 - \eta\lambda_i| < 1$, which rearranges to $0 < \eta < 2/\lambda_i$. Every
coordinate must converge, so the binding constraint is the largest eigenvalue:

$$
\boxed{\;0 < \eta < \frac{2}{\lambda_{\max}} = \frac{2}{L}\;}
$$

The rate is set by the slowest coordinate. The optimal step balances the extremes at
$\eta^\star = 2/(\lambda_{\min} + \lambda_{\max})$, giving a contraction factor per step
of

$$
\left|\frac{\lambda_{\max} - \lambda_{\min}}{\lambda_{\max} + \lambda_{\min}}\right|
= \frac{\kappa - 1}{\kappa + 1}, \qquad \kappa = \frac{\lambda_{\max}}{\lambda_{\min}},
$$

so reaching accuracy $\epsilon$ takes $O(\kappa \log 1/\epsilon)$ steps. $\square$

**What it means.** One learning rate has to serve every direction, the steepest
direction caps it, and the flattest direction then decides how long you wait. That
gap, the condition number $\kappa$, is what normalisation and adaptive optimisers both
attack, which is why they help for different reasons and compose.

**Used by**: [Optimization](../part01-math/06-optimization.md).

## Adam's bias correction {#d-adam-bias}

**Setup.** $m_t = \beta_1 m_{t-1} + (1-\beta_1) g_t$ with $m_0 = 0$, and the same shape
for $v_t$ with $\beta_2$ and $g_t^2$.

**Derivation.** Unroll the recursion:

$$
m_t = (1-\beta_1)\sum_{i=1}^{t} \beta_1^{\,t-i} g_i .
$$

Take expectations and assume the gradient distribution is roughly stationary over the
window, $\E[g_i] \approx \E[g]$:

$$
\E[m_t] \approx \E[g]\,(1-\beta_1)\sum_{i=1}^{t}\beta_1^{\,t-i}
       = \E[g]\,(1-\beta_1)\,\frac{1-\beta_1^{\,t}}{1-\beta_1}
       = \E[g]\,(1 - \beta_1^{\,t}).
$$

So the running average is shrunk by the factor $(1-\beta_1^t)$, which is severe early:
at $t=1$ with $\beta_1 = 0.9$ the estimate is a tenth of its target. Dividing it out,

$$
\boxed{\;\hat m_t = \frac{m_t}{1 - \beta_1^{\,t}}, \qquad
        \hat v_t = \frac{v_t}{1 - \beta_2^{\,t}}\;}
$$

$\square$

**What it means.** The correction exists only because the buffers start at zero. It
matters most in the first few hundred steps and vanishes as $\beta^t \to 0$. The
asymmetry is the dangerous part: $\beta_2 = 0.999$ decays far more slowly than
$\beta_1 = 0.9$, so without correction the denominator is under-estimated for much
longer than the numerator, the ratio blows up, and the first steps are enormous. That
is the same failure warmup protects against, which is why both exist and why removing
one makes the other matter more.

**Used by**: [Optimization](../part01-math/06-optimization.md).

## Why AdamW is not Adam plus L2 {#d-adamw}

**Setup.** Compare adding $\lambda \theta$ to the gradient (L2 inside Adam) with
subtracting $\eta\lambda\theta$ from the weights (decoupled decay).

**Derivation.** With L2 folded into the gradient, $g_t \leftarrow g_t + \lambda\theta$,
and the Adam step for one coordinate is

$$
\Delta\theta = -\eta\,\frac{\hat m_t}{\sqrt{\hat v_t} + \epsilon}
\quad\text{where } \hat m_t \text{ now contains } \lambda\theta .
$$

The decay term is therefore divided by $\sqrt{\hat v_t}$, the running
root-mean-square of that coordinate's gradients. A weight with consistently large
gradients has large $\sqrt{\hat v_t}$, so *its* decay is scaled down the most.

Decoupled decay applies the term outside the adaptive denominator:

$$
\boxed{\;\theta \leftarrow \theta - \eta\left(\frac{\hat m_t}{\sqrt{\hat v_t}+\epsilon}
  + \lambda\theta\right)\;}
$$

so every coordinate decays at the same relative rate. $\square$

**What it means.** L2 inside Adam regularises least exactly where the gradients are
largest, which is backwards from what you want, and it makes the effective
regularisation strength depend on the gradient scale, so $\lambda$ stops being
comparable across runs. Decoupling restores both properties, and it is why
every large-model recipe reports AdamW rather than Adam with weight decay.

**Used by**: [Optimization](../part01-math/06-optimization.md).
