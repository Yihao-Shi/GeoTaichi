# Newton and Augmented-Lagrangian Optimization for Local Nonlinear Problems

`src/optimizer` contains small Taichi-native Newton and augmented-Lagrangian
optimizers used as local numerical building blocks. These classes are distinct
from the global Newton, line-search, and contact solvers implemented inside
FEM, IGA, MPM, and coupled engines.

## Components

- `Newton`: unconstrained Newton iterations with a gradient-descent fallback
  and Armijo-style backtracking.
- `AugmentedLagrangianNewton`: inequality-constrained optimization for
  constraints written as `g_i(x) <= 0`, with projected augmented terms and
  optional analytic constraint Hessians.

Both classes are `@ti.data_oriented`, and their solve routines are `@ti.func`
methods intended to be called from a Taichi kernel. Objective, gradient,
Hessian, and constraint callbacks must therefore be Taichi-compatible
functions.

## Mathematical problem and assumptions

A local solve seeks a stationary point of a twice differentiable scalar
objective. An inequality-constrained solve additionally requires feasibility
and complementary nonnegative multipliers. The local unknowns are distinct
from the global coordinates and accepted-state history of a mechanical solver.

```math
\min_{\boldsymbol x} f(\boldsymbol x)\quad\text{subject to}\quad g_i(\boldsymbol x)\leq0 \tag{OPT-1}
```

Here $`\boldsymbol x\in\mathbb R^n`$ contains local unknowns, $`f`$ is the objective and $`g_i`$ constraint $`i`$. The unconstrained case omits the $`g_i`$. Constraint scaling fixes the units of their multipliers and penalties.

```math
\nabla f(\boldsymbol x)+\sum_i\lambda_i\nabla g_i(\boldsymbol x)=\boldsymbol0 \tag{OPT-2}
```

Here $`\lambda_i`$ is the Lagrange multiplier and gradients differentiate in $`\boldsymbol x`$. This stationarity equation must be combined with (OPT-2a)–(OPT-2c).

```math
g_i(\boldsymbol x)\leq0 \tag{OPT-2a}
```

Here $`g_i`$ is the feasibility function from (OPT-1).

```math
\lambda_i\geq0 \tag{OPT-2b}
```

Here $`\lambda_i`$ is the multiplier in (OPT-2); its sign follows the less-than-or-equal constraint convention.

```math
\lambda_i g_i(\boldsymbol x)=0 \tag{OPT-2c}
```

Here the zero product expresses complementary slackness between each constraint value and its multiplier.

## Derivative model and Newton correction

Taylor-expand the stationarity residual at the current iterate and set its
linearization to zero. For an unconstrained objective this gives (OPT-3).

```math
\boldsymbol H_k\boldsymbol p_k=-\boldsymbol g_k \tag{OPT-3}
```

Here $`\boldsymbol g_k=\nabla f(\boldsymbol x_k)`$, $`\boldsymbol H_k=\nabla^2 f(\boldsymbol x_k)`$, $`k`$ the iteration index and $`\boldsymbol p_k`$ the Newton direction. A positive-definite Hessian gives a descent direction; a merely nonzero Hessian does not.

```math
\boldsymbol p_k=-0.1\boldsymbol g_k \tag{OPT-4}
```

Here $`\boldsymbol p_k`$ is the implemented small-Hessian fallback. Its factor is an algorithmic scale in the chosen local variable units, not a physical material parameter.

```math
\boldsymbol x_{k+1}=\boldsymbol x_k+\alpha_k\boldsymbol p_k \tag{OPT-5}
```

Here $`\alpha_k`$ is the selected step length and $`\boldsymbol p_k`$ comes from (OPT-3) or (OPT-4).

```math
f(\boldsymbol x_k+\alpha\boldsymbol p_k)\leq f(\boldsymbol x_k)+c_1\alpha\boldsymbol g_k^T\boldsymbol p_k,\qquad c_1=10^{-4} \tag{OPT-6}
```

Here $`c_1`$ is the Armijo sufficient-decrease coefficient and $`\alpha`$ a trial step length. The scalar path uses ordinary multiplication for the directional derivative; a vector formulation requires the stated inner product.

```math
\|\nabla f(\boldsymbol x_k)\|_2^2<\varepsilon \tag{OPT-7}
```

Here $`\varepsilon`$ is the implemented squared-gradient threshold. Its units are the square of gradient units; it is not a relative residual or feasibility tolerance.

## Inequality penalty and outer iteration

The projected augmented term below is the Powell–Hestenes–Rockafellar primal
objective up to a constant independent of the primal unknown. Holding the
multipliers and penalty fixed, differentiation gives (OPT-10)–(OPT-11).

```math
\mathcal L_\rho(\boldsymbol x,\boldsymbol\lambda)=f(\boldsymbol x)+\frac{\rho}{2}\sum_i\left\langle g_i(\boldsymbol x)+\frac{\lambda_i}{\rho}\right\rangle_+^2,\qquad\rho>0 \tag{OPT-8}
```

Here $`\rho`$ is penalty strength, $`\langle a\rangle_+=\max(a,0)`$, and $`\boldsymbol\lambda`$ the multiplier vector. The omitted constant does not affect a fixed-multiplier primal minimization.

```math
q_i=g_i(\boldsymbol x)+\lambda_i/\rho \tag{OPT-9}
```

Here $`q_i`$ is the shifted constraint; the active set $`\mathcal A`$ consists of indices with positive $`q_i`$.

```math
\nabla\mathcal L_\rho=\nabla f+\rho\sum_{i\in\mathcal A}q_i\nabla g_i \tag{OPT-10}
```

Here derivatives hold $`\rho,\boldsymbol\lambda`$ fixed and $`\mathcal A`$ is defined after (OPT-9). Inactive projected terms contribute zero.

```math
\nabla^2\mathcal L_\rho=\nabla^2 f+\rho\sum_{i\in\mathcal A}\left(\nabla g_i\nabla g_i^T+q_i\nabla^2g_i\right) \tag{OPT-11}
```

Here $`\nabla^2g_i`$ is the constraint Hessian. This derivative is taken away from active-set switching surfaces; an omitted analytic constraint Hessian is an approximation unless that constraint is affine.

Insert (OPT-10)–(OPT-11) into the Newton system (OPT-3) for the inner primal
solve. Its returned iterate then supplies the multiplier update:

```math
\lambda_i^{k+1}=\max\left(0,\lambda_i^k+\rho_k g_i(\boldsymbol x_{k+1})\right) \tag{OPT-12}
```

Here $`k`$ now indexes outer augmented-Lagrangian iterations; $`\boldsymbol x_{k+1}`$ is the current primal result. Projection preserves nonnegative multipliers.

```math
v_{k+1}=\max_i\langle g_i(\boldsymbol x_{k+1})\rangle_+ \tag{OPT-13}
```

Here $`v_{k+1}`$ is the largest positive constraint violation. It has constraint units and is distinct from the squared-gradient measure (OPT-7).

```math
\rho_{k+1}=\min(10^5,\gamma_\rho\rho_k),\qquad v_{k+1}>0.25v_k \tag{OPT-14}
```

Here $`\gamma_\rho`$ is the configured penalty multiplier. If the stated insufficient-reduction test is false, the penalty is retained.

```math
\|\boldsymbol x_{k+1}-\boldsymbol x_k\|_2^2<\varepsilon \tag{OPT-15}
```

Here the iterate-change test uses the implementation threshold $`\varepsilon`$ together with $`v_{k+1}<\varepsilon`$. Sharing a numerical threshold does not make their physical units identical; scaling of the local problem remains necessary.

## Computational sequence and acceptance limits

| Stage / operation | Read and evaluate | Write and next consumer |
| --- | --- | --- |
| 1. Local model | `Newton.solve` evaluates objective gradient/Hessian at the current local unknown and tests (OPT-7). | Current stationarity residual and Hessian; a passed gradient test returns this iterate. |
| 2. Direction | Solve (OPT-3), or use (OPT-4) when the implemented Hessian-magnitude guard is small. | Search direction; the magnitude guard is not a positive-definiteness or descent proof. |
| 3. Trial and backtracking | Form (OPT-5), evaluate the objective at the trial and compare (OPT-6); halve the step while the backtracking conditions permit. | New local iterate. A minimum-step/iteration-budget exit can still return a candidate, so return alone does not prove sufficient decrease or convergence. |
| Constrained 1: fixed outer data | `augmented_lagrangian` forms (OPT-8)–(OPT-9) at fixed multipliers and penalty; its gradient/Hessian callbacks evaluate (OPT-10)–(OPT-11). | The inner primal model, including supplied constraint Hessians; omitting them is an approximation for nonlinear constraints. |
| Constrained 2: `newton_method` | Repeat the direction/trial sequence for that fixed outer model. The implemented trial-coordinate guard is not a general feasibility proof. | Primal candidate for the outer constraint update. It must not update multipliers during each inner Hessian evaluation. |
| Constrained 3: outer `solve` | Using the returned primal candidate, project multipliers (OPT-12), measure violation (OPT-13), check iterate change/feasibility (OPT-15), and increase penalty by (OPT-14) only when needed. | Next outer multipliers/penalty and primal start, or a returned candidate at the stopping/budget condition. |
| Consumer acceptance | Check the required stationarity/feasibility/complementarity (OPT-2), (OPT-2a)–(OPT-2c), plus any physical domain conditions. | The owning application accepts or rejects the result; this utility does not accept a mechanical timestep automatically. |

## Usage pattern

```python
import taichi as ti
from src.optimizer.Newton import Newton

def energy(x):
    return 0.5 * (x - 2.0) * (x - 2.0)

def gradient(x):
    return x - 2.0

def hessian(x):
    return 1.0

solver = Newton(energy, gradient, hessian, n_vars=1)
result = ti.field(dtype=ti.f64, shape=128)

@ti.kernel
def solve_local_problems():
    for i in result:
        result[i] = solver.solve(0.0)

solve_local_problems()
```

Initialize Taichi before constructing fields or compiling a calling kernel.
`Newton` wraps the three plain Python callbacks with `ti.func`, so do not
decorate the callbacks separately. The solver is a local operation: call it
inside the kernel's outer particle, node, element, or constraint loop. This
also keeps the Newton loop containing `break` nested after `ti.func` is
inlined, as required by Taichi.

## Scope and limitations

- The variable count is limited to at most 20.
- Small dense systems are solved locally; these classes do not assemble or
  solve global sparse matrices.
- Do not call `solve()` as the only operation in a kernel with no enclosing
  loop. After `ti.func` inlining, its Newton loop would become the kernel's
  outermost loop, where Taichi does not allow `break`.
- Callers are responsible for scaling, feasible initial states, and checking
  returned solutions.
- The augmented-Lagrangian implementation stores host-side multiplier state;
  do not treat it as a replacement for the persistent device contact state in
  `src/fem/contact` or the fully coupled IPC solvers.

There is currently no dedicated optimizer test directory. Production uses of
these utilities should be covered by the owning module's tests.
