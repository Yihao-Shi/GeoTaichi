# Sparse Block Assembly and Krylov–Multigrid Solvers for Nonlinear Mechanics

`src/linear_solver` provides the sparse-matrix and Krylov infrastructure
shared by FEM, IGA, MPM, DEM affine bodies, and coupled IPC systems. The
default production paths operate on Taichi fields across CPU, Metal, and CUDA
backends. `device_reduction=False` is rejected on every architecture; NumPy/SciPy
reduction references and validation-matrix generators live in `tests/helpers/`.


`BuildTriplet.install_fixed_pattern()` reserves permanent reduced off-diagonal
slots for immutable topology. Device scatter adds directly to those slots;
dynamic raw sources may overlap them. Reset clears their values, while pattern
rebuilds preserve their coordinates and defer stale-entry compaction until the
next assembly. Symmetric matrices store the strict upper block triangle, with
mirrored matvec and constraint elimination. Finalization is idempotent; reset is
required before appending another assembly. This path requires dense blocks and
device hash reduction; dynamic contact can still use bucket reduction upstream.

## Available representations

| Component | Purpose |
| --- | --- |
| `CoordinateSparseMatrix` | Scalar COO triplets with device matvec and optional conversion |
| `CompressedSparseRow` | CSR storage and row-oriented operators |
| `BuildTriplet` | Device block-triplet assembly, hash reduction, block Jacobi, and Krylov solve |
| `EquilibratedSolve` | Device diagonal scaling of a nonsymmetric solve, verified against its unchanged physical matrix |
| `HashReduction` | Duplicate block reduction and reusable sparsity patterns |
| `MatrixFreeCG`, `MatrixFreePCG` | Symmetric matrix-free Krylov methods |
| `MatrixFreeBICGSTAB`, `MatrixFreePBICGSTAB` | Nonsymmetric matrix-free methods |
| `MultiGridPCG*` | Geometric multigrid pressure/Poisson solvers |

`MatrixFreeKrylovKernel.py` shares reductions and vector kernels across CG, PCG,
BiCGSTAB, and preconditioned BiCGSTAB. Algorithm-specific initialization and the
fused PCG update remain separate within that module. CSR, COO, and legacy
row-major CG kernels stay with their respective matrix representations.

`BuildTriplet` keeps its reduced block-triplet values in place. Its Taichi
matvec uses a cached row adjacency containing only signed indices into those
blocks; pattern version, active prefix, and transpose mode invalidate the
cache. CUDA assigns a warp to each block row, while CPU/Metal use one thread.
The adjacency is allocated on the first matvec, so assembly-only matrices do
not reserve it. This is independent of SciPy and does not change assembly.
BiCGSTAB fuses direction/preconditioning and vector/dot-product updates.
Its reference path returns four scalar reductions per ordinary iteration. It
preserves the shadow residual and recurrence until prospective convergence, then checks
`b - A*x`. A failed check restarts with the true residual and `p = r`;
termination also reports the true residual. Frequent periodic restarts can
destabilize the recurrence of strongly scaled nonsymmetric IPC systems.

Lagged forward solves in `AffineBodyEngine` retain all 12 degrees of freedom
of each body's four control points in its principal block: HashTriplet uses
`preconditioner_group_size=4`, and COO (including the legacy MatrixFree selection)
uses the same device `BlockJacobi` factorization. FEM--ABD (HashTriplet and COO) and finite-strain MPM--ABD
use the same device `BlockJacobi`: the affine-control prefix has complete
12-DOF body blocks and the remaining grid nodes have 3-DOF blocks.
`preconditioner_group_nodes` marks that prefix in block rows; omitting it
groups the entire active matrix. Blocks are extracted after all contact terms,
constraint elimination and sparse reduction, so mixed-contact stiffness is
included while the complete coupled matrix remains the Krylov operator.
Other matrices retain their default single-block preconditioner.

Continuum plastic MPM--ABD forward solves additionally solve `D A D z = D b`,
then recover `x = D z`, with `D_ii = 1 / sqrt(abs(A_ii))` for nonzero diagonal
entries and one otherwise. The scaled device copy retains block Jacobi;
the original matrix remains unchanged for physical residual checks and adjoints.
Scaled targets are refined when needed within the original Krylov iteration
budget. Acceptance always uses `norm(b - A x)` and the original absolute/relative
tolerance. No matrix or numerical state is transferred to the host for this solve.

Reordered raw contact stencils probe the existing device hash table in parallel
before inserting new coordinates. `last_mapping_misses` counts raw entries
forwarded to the serial insertion pass. Stable raw slots retain their direct
mapping; eviction, duplicate reduction and overflow checks keep the same rules.

PCG uses scaled Cholesky with positive finite pivot checks. BiCGSTAB uses
scaled LU with partial row pivoting, including the transposed preconditioner
for nonsymmetric adjoints. `DeviceKrylov` applies these factors through the
existing `LinearOperator` interface; scalar COO PCG/BiCGSTAB also accept that
interface on device and reference dispatch paths. Invalid/singular factors
are failures. An exact adjoint explicitly requesting PCG-to-BiCGSTAB fallback
also takes that fallback if its principal blocks are not positive definite;
LU still uses the unchanged exact tangent. The requested true-residual test
is preserved. Standalone exact ABD adjoints retain their previous
single-block preconditioner and BiCGSTAB fallback.

Failure types are defined in `src/utils/errors.py`. `BlockJacobiError`
identifies invalid principal-block factorizations and is a subtype of
`LinearSolveError`; FEM sparse solves and checked SciPy Krylov solves raise
`LinearSolveError` on convergence or true-residual failure. Catch the specific
type when selecting recovery, and preserve the requested fallback and
true-residual checks.

CUDA CG/PCG and (preconditioned) BiCGSTAB use `DeviceKrylov`: inner products,
alpha/beta/omega and breakdown guards stay on device. Ordinary CG/PCG iterations
read one small status vector; BiCGSTAB reads two to retain its early alpha-step
convergence check. True-residual checks and final diagnostics add boundary reads.
Status vectors explicitly use FP64. CPU/Metal keep the reference paths;
`GEOTAICHI_KRYLOV_DEVICE=0` selects those paths on CUDA for comparison.
Reduction loops use a power-of-two bound above the active prefix, with inactive
entries excluded. This limits empty CUDA blocks without specializing a kernel
for every active-node count; recurrence equations and true-residual tests stay
the same.
Both mixture MGPCG variants reuse the graph dispatch while retaining their
own stencils, signed pressure operators and breakdown thresholds.

<a id="matching-linear-and-newton-tolerances"></a>

## Mathematical problem and assumptions

The linear subproblem is algebraic. Its matrix comes from the owning spatial
and time discretization; Krylov iteration count is not physical time. Strong
Dirichlet constraints must be eliminated consistently from both matrix and
right-hand side before a symmetric solve is claimed.

```math
\boldsymbol A\boldsymbol x=\boldsymbol b \tag{LIN-1}
```

Here $`\boldsymbol A`$ is the assembled or matrix-free linear operator, $`\boldsymbol x`$ the unknown increment/field, and $`\boldsymbol b`$ its right-hand side. Their units are determined by the consuming mechanical or pressure equation.

```math
\boldsymbol r(\boldsymbol x)=\boldsymbol b-\boldsymbol A\boldsymbol x \tag{LIN-2}
```

Here $`\boldsymbol r`$ is the true physical residual of (LIN-1). A preconditioned residual or an equilibrated residual is a different quantity.

PCG requires a symmetric positive-definite operator on the free unknowns and
a symmetric positive-definite preconditioner. BiCGSTAB admits nonsymmetry but
still requires well-defined, nonsingular preconditioning and nonzero recurrence
denominators. Neither method turns an inconsistent or singular model into a
well-posed problem.

## Spatial assembly and preconditioning

Assembly substitutes each local-to-global unknown map into the element/contact
bilinear form and sums contributions. This gives:

```math
\boldsymbol A_{IJ}=\sum_e\sum_{a,b}[\mathcal I_e(a)=I][\mathcal I_e(b)=J]\boldsymbol A^e_{ab} \tag{LIN-3}
```

Here $`e`$ indexes an element/contact stencil, $`a,b`$ local block indices, $`I,J`$ global block indices, $`\mathcal I_e`$ the local-to-global map and brackets an indicator. $`\boldsymbol A^e_{ab}`$ is a local matrix block.

```math
\boldsymbol b_I=\sum_e\sum_a[\mathcal I_e(a)=I]\boldsymbol b_a^e \tag{LIN-4}
```

Here $`\boldsymbol b_a^e`$ is a local right-hand-side block; all index maps are those of (LIN-3). This additive reduction must include duplicate coordinates.

```math
(\boldsymbol A\boldsymbol x)_I=\sum_J\boldsymbol A_{IJ}\boldsymbol x_J \tag{LIN-5}
```

Here $`\boldsymbol x_J`$ is block $`J`$ of the vector. COO, CSR, reduced block triplets and matrix-free evaluation must represent this same operator action.

A stored strict upper-triangular block contributes to both rows through the
block and its transpose. This reduction is valid only for an actually symmetric
operator. In particular, a nonsymmetric friction or plastic tangent cannot be
made exact merely by mirroring its upper triangle.

```math
\boldsymbol M^{-1}=\operatorname{blockdiag}(\boldsymbol A_{B_1B_1}^{-1},\ldots,\boldsymbol A_{B_mB_m}^{-1}) \tag{LIN-6}
```

Here $`B_j`$ is a chosen group of degrees of freedom and $`\boldsymbol M^{-1}`$ the block-Jacobi inverse action. A body block can include several vector nodes. Blocks are taken from the final constrained operator, including contact terms.

Positive blocks may use Cholesky; nonsymmetric blocks need a suitable LU
solve. A singular or invalid factor is a failure, not a zero correction.
Diagonal equilibration changes coordinates, not the physical system:

```math
D_{ii}=\begin{cases}|A_{ii}|^{-1/2},&A_{ii}\neq0,\\1,&A_{ii}=0,\end{cases} \tag{LIN-7}
```

Here $`\boldsymbol D`$ is a positive diagonal scale and $`A_{ii}`$ a scalar diagonal entry of the unscaled matrix. The unit fallback avoids dividing by a zero diagonal; it does not repair singularity.

```math
(\boldsymbol D\boldsymbol A\boldsymbol D)\boldsymbol z=\boldsymbol D\boldsymbol b \tag{LIN-8}
```

Here $`\boldsymbol z`$ is the equilibrated unknown and $`\boldsymbol D`$ is (LIN-7). This equation is obtained by substituting $`\boldsymbol x=\boldsymbol D\boldsymbol z`$ into (LIN-1) and multiplying by $`\boldsymbol D`$.

```math
\boldsymbol x=\boldsymbol D\boldsymbol z \tag{LIN-9}
```

Here $`\boldsymbol x`$ is the recovered physical unknown. Convergence is verified with (LIN-2), not only with the residual of (LIN-8).

## Iterative solution

### Preconditioned conjugate gradients

Initialize the residual by (LIN-2), then apply the preconditioner:

```math
\boldsymbol z_0=\boldsymbol M^{-1}\boldsymbol r_0 \tag{LIN-10}
```

Here subscript $`0`$ denotes the initial iterate, $`\boldsymbol r_0=\boldsymbol r(\boldsymbol x_0)`$ and $`\boldsymbol z_0`$ its preconditioned residual.

```math
\boldsymbol p_0=\boldsymbol z_0 \tag{LIN-11}
```

Here $`\boldsymbol p_0`$ is the initial search direction; $`\boldsymbol z_0`$ comes from (LIN-10).

For an SPD operator, (LIN-1) is stationarity of the quadratic objective:

```math
\mathcal E(\boldsymbol x)=\tfrac12\boldsymbol x^T\boldsymbol A\boldsymbol x-\boldsymbol b^T\boldsymbol x \tag{LIN-D1}
```

Here $`\mathcal E`$ is an algebraic objective, $`\boldsymbol A\succ0`$ the constrained operator and $`\boldsymbol b`$ its right-hand side. Its negative gradient is the true residual (LIN-2).

Set the derivative along the current search direction to zero:

```math
-\boldsymbol p_k^T\boldsymbol r_k+\alpha_k\boldsymbol p_k^T\boldsymbol A\boldsymbol p_k=0 \tag{LIN-D2}
```

Here $`\alpha_k`$ is the line minimizer and $`\boldsymbol p_k`$ the PCG direction. The conjugate-direction recurrence gives $`\boldsymbol p_k^T\boldsymbol r_k=\boldsymbol z_k^T\boldsymbol r_k`$; substitute that identity and divide by the positive directional curvature to obtain (LIN-12).

Each recurrence uses the preceding line's updated values; $`k`$ is an algebraic iteration index.

```math
\alpha_k=\frac{\boldsymbol r_k^T\boldsymbol z_k}{\boldsymbol p_k^T\boldsymbol A\boldsymbol p_k} \tag{LIN-12}
```

Here $`\alpha_k`$ is the line coefficient, $`\boldsymbol r_k`$ residual, $`\boldsymbol z_k`$ preconditioned residual and $`\boldsymbol p_k`$ search direction. SPD assumptions make the denominator positive for a nonzero direction.

```math
\boldsymbol x_{k+1}=\boldsymbol x_k+\alpha_k\boldsymbol p_k \tag{LIN-13}
```

Here $`\boldsymbol x_{k+1}`$ is the updated unknown; $`\alpha_k,\boldsymbol p_k`$ are those of (LIN-12).

```math
\boldsymbol r_{k+1}=\boldsymbol r_k-\alpha_k\boldsymbol A\boldsymbol p_k \tag{LIN-14}
```

Here $`\boldsymbol r_{k+1}`$ is the recursively updated residual. Substituting (LIN-13) into (LIN-2) proves the relation in exact arithmetic.

```math
\boldsymbol z_{k+1}=\boldsymbol M^{-1}\boldsymbol r_{k+1} \tag{LIN-15}
```

Here $`\boldsymbol z_{k+1}`$ is the newly preconditioned residual; $`\boldsymbol M`$ is held fixed during the standard PCG recurrence.

Choose the next direction to satisfy $`\boldsymbol p_k^T\boldsymbol A\boldsymbol p_{k+1}=0`$. Substitute (LIN-17), then use the residual update (LIN-14) and fixed-preconditioner residual orthogonality; collecting the coefficient gives (LIN-16):

```math
\beta_k=\frac{\boldsymbol r_{k+1}^T\boldsymbol z_{k+1}}{\boldsymbol r_k^T\boldsymbol z_k} \tag{LIN-16}
```

Here $`\beta_k`$ is the conjugacy coefficient, distinct from any Newmark integration parameter.

```math
\boldsymbol p_{k+1}=\boldsymbol z_{k+1}+\beta_k\boldsymbol p_k \tag{LIN-17}
```

Here $`\boldsymbol p_{k+1}`$ is the next conjugate direction, using the values from (LIN-15)–(LIN-16).

### BiCGSTAB for nonsymmetric systems

Choose a fixed shadow residual, initialize the first search direction with the
residual, and apply the recurrence below. With right preconditioning, an
operator product means applying the matrix to the preconditioned direction;
the physical iterate is updated with that same preconditioned direction.

```math
\rho_k=\widehat{\boldsymbol r}^{T}\boldsymbol r_{k-1} \tag{LIN-18}
```

Here $`\widehat{\boldsymbol r}`$ is the fixed shadow residual, usually the initial residual, and $`\rho_k`$ an iteration scalar, not material density.

```math
\beta_k=\frac{\rho_k\alpha_{k-1}}{\rho_{k-1}\omega_{k-1}} \tag{LIN-19}
```

Here $`\alpha_{k-1},\omega_{k-1}`$ are the previous BiCGSTAB coefficients and $`\beta_k`$ its direction coefficient. Zero denominators are breakdowns.

```math
\boldsymbol p_k=\boldsymbol r_{k-1}+\beta_k(\boldsymbol p_{k-1}-\omega_{k-1}\boldsymbol v_{k-1}) \tag{LIN-20}
```

Here $`\boldsymbol p_k`$ is the unpreconditioned search direction and $`\boldsymbol v_{k-1}`$ the previous matrix product. For the first iteration use $`\boldsymbol p_1=\boldsymbol r_0`$.

```math
\boldsymbol y_k=\boldsymbol M^{-1}\boldsymbol p_k \tag{LIN-21}
```

Here $`\boldsymbol y_k`$ is the right-preconditioned direction; taking $`\boldsymbol M=\boldsymbol I`$ gives unpreconditioned BiCGSTAB.

```math
\boldsymbol v_k=\boldsymbol A\boldsymbol y_k \tag{LIN-22}
```

Here $`\boldsymbol v_k`$ is the matrix action used in the first stage of iteration $`k`$.

The first stage imposes $`\widehat{\boldsymbol r}^{T}\boldsymbol s_k=0`$. Insert (LIN-24), replace the old shadow product by (LIN-18), and solve for the step coefficient:

```math
\alpha_k=\frac{\rho_k}{\widehat{\boldsymbol r}^{T}\boldsymbol v_k} \tag{LIN-23}
```

Here $`\alpha_k`$ is the first-stage correction coefficient; the shadow residual and $`\rho_k`$ are (LIN-18).

```math
\boldsymbol s_k=\boldsymbol r_{k-1}-\alpha_k\boldsymbol v_k \tag{LIN-24}
```

Here $`\boldsymbol s_k`$ is the intermediate residual. If it already meets the true-residual criterion after updating the physical iterate, the second stage is unnecessary.

```math
\boldsymbol z_k=\boldsymbol M^{-1}\boldsymbol s_k \tag{LIN-25}
```

Here $`\boldsymbol z_k`$ is the preconditioned intermediate residual, distinct from PCG notation in (LIN-10).

```math
\boldsymbol t_k=\boldsymbol A\boldsymbol z_k \tag{LIN-26}
```

Here $`\boldsymbol t_k`$ is the second-stage matrix product.

The second stage minimizes $`\|\boldsymbol s_k-\omega\boldsymbol t_k\|_2^2/2`$. Setting its scalar derivative $`-\boldsymbol t_k^T\boldsymbol s_k+\omega\boldsymbol t_k^T\boldsymbol t_k`$ to zero gives:

```math
\omega_k=\frac{\boldsymbol t_k^T\boldsymbol s_k}{\boldsymbol t_k^T\boldsymbol t_k} \tag{LIN-27}
```

Here $`\omega_k`$ minimizes the intermediate residual along $`\boldsymbol t_k`$. A zero squared norm is a breakdown unless convergence has already been established.

```math
\boldsymbol x_k=\boldsymbol x_{k-1}+\alpha_k\boldsymbol y_k+\omega_k\boldsymbol z_k \tag{LIN-28}
```

Here $`\boldsymbol x_k`$ is the physical iterate and $`\boldsymbol y_k,\boldsymbol z_k`$ are (LIN-21), (LIN-25).

```math
\boldsymbol r_k=\boldsymbol s_k-\omega_k\boldsymbol t_k \tag{LIN-29}
```

Here $`\boldsymbol r_k`$ is the recursive residual. Substituting (LIN-28) into (LIN-2) gives this relation in exact arithmetic.

### Multigrid and stopping conditions

A multigrid V-cycle approximately solves the residual equation by smoothing
high-frequency error and transferring the remaining defect to coarser levels.

```math
\boldsymbol A_\ell\boldsymbol e_\ell=\boldsymbol b_\ell-\boldsymbol A_\ell\boldsymbol x_\ell \tag{LIN-30}
```

Here $`\ell`$ is a grid level, $`\boldsymbol e_\ell`$ its unknown error correction, and $`\boldsymbol A_\ell,\boldsymbol b_\ell,\boldsymbol x_\ell`$ its operator, right-hand side and current iterate.

```math
\boldsymbol r_{\ell+1}=\boldsymbol R_\ell(\boldsymbol b_\ell-\boldsymbol A_\ell\boldsymbol x_\ell) \tag{LIN-31}
```

Here $`\boldsymbol R_\ell`$ restricts a fine-level residual to the next coarse level and $`\boldsymbol r_{\ell+1}`$ is the coarse right-hand side.

```math
\boldsymbol x_\ell\leftarrow\boldsymbol x_\ell+\boldsymbol P_\ell\boldsymbol e_{\ell+1} \tag{LIN-32}
```

Here $`\boldsymbol P_\ell`$ prolongates the coarse correction. Pre/post smoothing and transfer choices must preserve the SPD preconditioner requirements when the V-cycle is used inside PCG.

```math
\boldsymbol x^{m+1}=\boldsymbol x^m+\omega\boldsymbol D^{-1}(\boldsymbol b-\boldsymbol A\boldsymbol x^m) \tag{LIN-33}
```

Here $`m`$ is a Jacobi smoothing iteration, $`\boldsymbol D`$ the matrix diagonal and $`\omega`$ its damping factor. This $`\boldsymbol D`$ is not the equilibration scale in (LIN-7). Red–black Gauss–Seidel instead updates the two grid colors successively.

```math
\|\boldsymbol b-\boldsymbol A\boldsymbol x_k\|_2\leq\max(\varepsilon_{\mathrm{abs}},\varepsilon_{\mathrm{rel}}\|\boldsymbol r_0\|_2) \tag{LIN-34}
```

Here $`\varepsilon_\mathrm{abs}\geq0`$ has residual units, $`\varepsilon_\mathrm{rel}\geq0`$ is dimensionless and $`\boldsymbol r_0`$ is the initial true residual. At least one effective tolerance is required. Both thresholds remain fixed during the solve.

Roundoff can separate recursive and true residuals. Recompute (LIN-2) before
acceptance; an unsuccessful check requires continued iteration or a checked
restart, not a relaxed tolerance. A preconditioned squared-norm ratio is not
the Euclidean relative tolerance in (LIN-34).

For a conservative dynamic subproblem with positive inertial matrix and a
positive-semidefinite projected stiffness, an inner residual can be related
to a represented velocity error:

```math
\boldsymbol A=\boldsymbol M+\boldsymbol K,\qquad \boldsymbol M\succ0,\ \boldsymbol K\succeq0 \tag{LIN-35}
```

Here $`\boldsymbol M`$ is the inertial matrix in the assembled system and $`\boldsymbol K`$ its remaining PSD contribution. They need not be unscaled physical mass/stiffness matrices; the consuming time discretization fixes their scaling.

Since (LIN-35) implies $`\boldsymbol A^{-1}\preceq\boldsymbol M^{-1}`$, apply Cauchy–Schwarz in the inverse-operator metric:

```math
|\boldsymbol B_i\boldsymbol A^{-1}\boldsymbol r|\leq\sqrt{\boldsymbol B_i\boldsymbol A^{-1}\boldsymbol B_i^T}\sqrt{\boldsymbol r^T\boldsymbol A^{-1}\boldsymbol r} \tag{LIN-D3}
```

Here $`\boldsymbol B_i`$ maps unknown error to one represented displacement component. Bound the first factor by $`\sqrt{\boldsymbol B_i\boldsymbol M^{-1}\boldsymbol B_i^T}`$ and the second by $`\|\boldsymbol r\|_2/\sqrt{\lambda_{min}(\boldsymbol M)}`$, then divide by the backward-Euler step to obtain (LIN-36).

```math
\frac{|\boldsymbol B_i\boldsymbol A^{-1}\boldsymbol r|}{\Delta t}\leq\frac{1}{\Delta t}\sqrt{\frac{\boldsymbol B_i\boldsymbol M^{-1}\boldsymbol B_i^T}{\lambda_{\min}(\boldsymbol M)}}\,\|\boldsymbol r\|_2 \tag{LIN-36}
```

Here $`\boldsymbol B_i`$ maps unknown error to one physical displacement component, $`\Delta t`$ is the backward-Euler displacement-to-velocity scale and $`\lambda_{\min}`$ the smallest eigenvalue. The bound follows from (LIN-35), the inverse-order inequality and Cauchy–Schwarz. Other integrators use their actual displacement-to-velocity factor; static, nonsymmetric or unprojected systems do not satisfy these assumptions automatically.

## Computational sequence and equation correspondence

| Stage / actual operation | Read and evaluate | Write and next consumer |
| --- | --- | --- |
| 1. `reset_system` and assembly | Clear transient values; scatter local blocks/RHS through (LIN-3)–(LIN-4), using the current local-to-global maps and optional installed fixed pattern. | Raw additive blocks; duplicate coordinates are not yet distinct physical interactions. |
| 2. Constraints and `finalize_taichi_assembly` | Impose prescribed components consistently in matrix and RHS, reduce duplicate blocks and finalize active coordinates. | The physical operator for (LIN-1), shared by `matvec` (LIN-5) and the final residual check. Symmetric mirroring is used only for a truly symmetric operator. |
| 3. Coordinate/preconditioner setup | Extract final constrained principal blocks (LIN-6). If equilibration is selected, form (LIN-7)–(LIN-8) while retaining the original operator. | Preconditioner factors and optional scaled unknown. Singular/invalid factors fail instead of returning zero correction. |
| 4. Krylov iteration | `solve` dispatches PCG (LIN-10)–(LIN-17) or BiCGSTAB (LIN-18)–(LIN-29), using the same operator action and supported preconditioner. | New algebraic vector and recursive residual; breakdown scalars are checked before dividing. CUDA's fused graph changes dispatch, not these recurrences. |
| 5. Optional V-cycle action | For the preconditioner application, smooth by (LIN-33), restrict defect (LIN-30)–(LIN-31), solve/coarsen and prolong correction (LIN-32), then post-smooth. | Approximate inverse action returned to Krylov; the coarse solution is not an independently accepted physical pressure state. |
| 6. Physical recovery/check | Undo coordinate scaling by (LIN-9), compute original `b - A*x` (LIN-2) and enforce (LIN-34). A failed prospective convergence check continues or uses a checked true-residual restart. | Verified physical correction or failure at the iteration budget. A small scaled/preconditioned residual alone is insufficient. |
| 7. Return to owner | Leave the verified solution in its field or selected explicit output boundary. | The owning Newton/projection loop separately checks its motion/force/divergence/friction criteria; (LIN-35)–(LIN-36) calibrate only their stated conservative case. |

Matrix-free evaluation and stored assembly represent (LIN-5). An explicitly selected SciPy solve uses the same physical residual and convergence criteria.

## HashTriplet example

```python
import numpy as np
import taichi as ti
from src.linear_solver.BuildTriplet import BuildTriplet

ti.init(arch=ti.cpu, default_fp=ti.f64)

matrix = BuildTriplet(
    dim=2,
    max_pairs_num=16,
    max_nonzeros=16,
    max_active_nodes=2,
    symmetric=False,
    matrix_symmetric=False,
    solver="PCG",
    device_reduction=True,
)
matrix.reset_system()
matrix.assemble_scalar_triplets(
    np.array([0, 1, 2, 3], dtype=np.int32),
    np.array([0, 1, 2, 3], dtype=np.int32),
    np.array([4.0, 3.0, 2.0, 5.0]),
)
matrix.finalize_taichi_assembly()
result = matrix.solve(
    rhs=np.array([[1.0, 0.0], [0.0, 1.0]]),
    active_nodes=2,
    tol=1.0e-12,
    rel_tol=1.0e-8,
    maxiter=100,
)
solution = result["x"]
```

Solvers normally scatter directly from element/contact kernels rather than
passing NumPy triplets. `append_raw_from()` combines compatible device block
systems without a host round trip and is used by fully coupled coupling.
`tol` is the absolute residual floor and `rel_tol` scales with the initial
true residual; Krylov convergence uses
`max(tol, rel_tol * initial_residual)`. The returned dictionary also contains
`converged`, `iterations`, `residual`, `initial_residual`, and
`convergence_tolerance`; `x` is included when `return_solution=True`.

HashTriplet PCG fuses the solution/residual update, block-Jacobi application,
and the two reductions $`r^Tz`$ and $`r^Tr`$ into one kernel with one scalar-pair
return. Initialization and true-residual restarts use the same fused reduction
layout. Each workspace is overwritten before use, avoiding a full reset of
unused BiCGSTAB vectors. Prospective convergence still requires a fresh $`b-Ax`$.

## Symmetry and solver selection

- PCG requires a symmetric positive-definite or projected positive-semidefinite
  operator with sufficient constraints to remove null modes.
- BiCGSTAB supports nonsymmetric and indefinite systems.
- `solve(..., transpose=True)` and `solve_flat_system(..., transpose=True)`
  apply the transposed block operator and transposed block-Jacobi
  preconditioner without materializing a host matrix.
- `matrix_symmetric=True` stores one off-diagonal block triangle and applies
  the transpose contribution during matvec.
- `full_symmetric_input=True` accepts both raw triangles and canonicalizes
  them before symmetric elimination/reduction.
- Block sizes `1`, `2`, `3`, and dense nonsymmetric `4` are supported by
  `BuildTriplet`; compact symmetric block storage is limited to dimensions 2
  and 3.

## Host boundaries

`to_scipy()`, `_to_scipy()`, and NumPy solution adapters are explicit output
or host-solver boundaries. They are not used by the default device Krylov
path. Pattern caching and device reduction are enabled in production
assemblers to avoid rebuilding or downloading sparse systems each iteration.

## Tests

Backend equivalence, duplicate reduction, block Jacobi, dimensions 1-4,
matrix-free contracts, CSR, and multigrid tests are under
`tests/unit/linear_solver/`.
