# Isogeometric Analysis (IGA): NURBS Solids, Dynamics, and MPM Contact Coupling

`src/iga` implements explicit and implicit isogeometric analysis on NURBS
curves, surfaces, and volumes. The public `IGA` facade mirrors the FEM
workflow while retaining NURBS control points, knot vectors, weights, and
patch topology as the geometric representation.

[Theory log and derivations](#iga-theory-log) | [Examples](../../examples/)

## Example-backed capabilities

- NURBS-based isogeometric analysis (IGA): [2D elastic beam](../../examples/iga/elastic_beam2d/elastic_beam2d.py) and [3D cantilever](../../examples/iga/explicit_cantilever_3d/explicit_cantilever_3d.py) (explicit by default; `--solver implicit` selects implicit Newmark).
- Prescribed finite rotation: [fixed-base square column with a rotating top](../../examples/iga/twisting_column_3d/README.md), including CPU run commands and problem size.
- Axisymmetric NURBS solids: [annulus](../../examples/iga/axisymmetric_annulus/axisymmetric_annulus.py).
- Independent IGA structures coupled to MPM continua: [implicit point–NURBS IPC](../../examples/igampm/iga_mpm_barrier_contact/iga_mpm_barrier_contact.py), [explicit DEM-law contact](../../examples/igampm/iga_mpm_explicit_dem_contact/iga_mpm_explicit_dem_contact.py), and [axisymmetric CPT](../../examples/igampm/cpt_dp/cpt_dp.py).

Implicit HashTriplet assembly caches reference basis values, gradients, physical
quadrature weights and radii until `precompute()` refreshes reference geometry.
Gauss contributions share one raw block per element/node pair. In IGA--MPM the
same blocks accumulate directly into permanent reduced slots; moving contact and
MPM mappings remain dynamic. Axisymmetric weights include the reference radius $`R`$ per radian.
Direct fixed-slot assembly skips absent off-diagonal slots before computing the
local Hessian block; diagonal blocks and every represented slot remain unchanged.

Multi-patch initialization uses separate element-span and knot-vector offsets;
each patch owns its reference-quadrature cache range.

## Package layout

| Path | Responsibility |
| --- | --- |
| `generator/` | NURBS primitives, patch collections, refinement, and preprocessing |
| `elements/` | Basis evaluation, quadrature, local operators, and interpolation |
| `engines/` | Explicit and implicit solvers, sparse assembly, state fields, and output |
| `boundaries/` | Dirichlet and Neumann control-point constraints |
| `mainIGA.py` | Public `IGA` facade |

The lower-level NURBS geometry implementation is shared with `src/nurbs`.
Patch geometry/state remains in `elements/Patch.py`; contact sampling and
surface ownership are isolated in `elements/ContactSurface.py`. This keeps
contact lifecycle out of the general NURBS patch container while preserving
the public element imports.

## IGA theory log

### 1. Continuum balance and boundary data

The body is a finite-deformation continuum with a fixed material reference
configuration. Mass is conserved and admissible maps have positive determinant.
Stress is tension-positive. Initial position, velocity, acceleration and any
material history are specified consistently with constraints and loads.

```math
\boldsymbol F=\partial\boldsymbol x/\partial\boldsymbol X \tag{IGA-2}
```

Here $`\boldsymbol F`$ is deformation gradient, mapping reference line elements to current ones; its determinant $`J>0`$ is the local volume ratio.

```math
\rho_0\ddot{\boldsymbol x}=\operatorname{Div}_0\boldsymbol P+\rho_0\boldsymbol b \tag{IGA-1}
```

Here $`\boldsymbol X`$ is reference coordinate, $`\boldsymbol x(\boldsymbol X,t)`$ current position, $`\rho_0`$ reference mass density, $`\boldsymbol P`$ first Piola stress and $`\boldsymbol b`$ body acceleration. The divergence differentiates reference coordinates.

```math
\boldsymbol P\boldsymbol N=\overline{\boldsymbol t}_0\quad\text{on }\Gamma_0^t \tag{IGA-3}
```

Here $`\boldsymbol N`$ is outward reference normal and $`\overline{\boldsymbol t}_0`$ traction per reference area. Position/displacement is prescribed on the essential boundary $`\Gamma_0^u`$; these are distinct boundary data.

Prescribed positions restrict admissible maps and make the test displacement vanish on the essential boundary. Multiply momentum balance by that test and integrate by parts to obtain:

```math
\int_{\Omega_0}\rho_0\boldsymbol w\cdot\ddot{\boldsymbol x}\,dV_0+\int_{\Omega_0}\nabla_0\boldsymbol w:\boldsymbol P\,dV_0=\int_{\Omega_0}\rho_0\boldsymbol w\cdot\boldsymbol b\,dV_0+\int_{\Gamma_0^t}\boldsymbol w\cdot\overline{\boldsymbol t}_0\,dA_0 \tag{IGA-4}
```

Here $`\boldsymbol w`$ is an admissible test displacement vanishing on $`\Gamma_0^u`$, $`\Omega_0`$ the reference body and $`dV_0,dA_0`$ reference measures. Multiply the strong momentum equation by $`\boldsymbol w`$, integrate, integrate the Piola divergence by parts and insert the traction condition to obtain this weak form.

A hyperelastic material returns the derivative of stored energy with respect
to the deformation gradient. An incremental plastic material instead returns
its integrated stress, algorithmic tangent and trial history. The
[constitutive equations](../physics_model/constitutive_model/README.md)
specify these closures. A nonassociated update need not possess an energy
whose gradient is its physical force residual.

### 2. Rational approximation and reference geometry

Positive NURBS weights and a regular reference parameter map are assumed.
B-spline recursion and rational first/second derivatives are derived in the
[NURBS basis theory](../nurbs/README.md). Knot spans are integration elements;
control points are coefficients, not generally interpolated mesh vertices.

```math
R_A(\boldsymbol\xi)=\frac{w_AB_A(\boldsymbol\xi)}{\sum_Bw_BB_B(\boldsymbol\xi)} \tag{IGA-5}
```

Here $`A,B`$ label control points, $`w_A>0`$ rational weights and $`B_A`$ tensor-product B-spline shapes. The denominator is positive on supported knot spans; degrees and knot multiplicities set continuity.

```math
\sum_AR_A=1 \tag{SPAN-6}
```

Here $`R_A`$ nonnegative rational basis with positive weights. Differentiating this identity makes the sum of basis derivatives zero; knot multiplicity sets continuity as derived in the NURBS theory.

```math
\boldsymbol X_h(\boldsymbol\xi)=\sum_AR_A(\boldsymbol\xi)\boldsymbol P_A^0 \tag{IGA-6}
```

Here $`\boldsymbol P_A^0`$ are reference control points and $`\boldsymbol\xi`$ parameter coordinate. The current position and displacement use the same rational space. In subsequent equations $`N_a`$ denotes $`R_A`$ and $`a`$ denotes a control index.

```math
\boldsymbol x_h=\sum_aN_a\boldsymbol x_a \tag{IGA-7}
```

Here $`\boldsymbol x_a`$ are current nodal/control positions. Partition of unity ensures rigid translation is exactly represented.

The rational basis reproduces constants, hence rigid translations. Reference and current maps use the same coefficients and basis. Geometry-preserving knot insertion or degree elevation operates on homogeneous control points:

```math
\widetilde{\boldsymbol P}_A=[w_A\boldsymbol P_A,w_A] \tag{SPAN-4}
```

Here $`\widetilde{\boldsymbol P}_A`$ homogeneous control coordinates. Knot insertion/degree elevation acts on these weighted coordinates before dehomogenization; refining unweighted positions alone would change rational geometry.

Refinement changes the approximation space and quadrature, not the continuum balance. Build the reference cache after refinement. Multi-patch constraints act on actual trace/control relations; coincident physical points alone do not identify independent coefficients.

### 3. Span quadrature and discrete momentum terms

Map each nonzero knot span from the standard quadrature cell. The span scale and reference geometry Jacobian are distinct factors:

```math
\xi(\widehat\xi)=\tfrac12[(\xi_b-\xi_a)\widehat\xi+\xi_a+\xi_b] \tag{SPAN-1}
```

Here $`[\xi_a,\xi_b]`$ nonzero knot span and $`\widehat\xi\in[-1,1]`$ Gauss parent coordinate. This affine map has derivative half the span length.

```math
j_\xi=\prod_{k=1}^d\frac{\xi_b^k-\xi_a^k}{2} \tag{SPAN-2}
```

Here $`d`$ parameter dimension and each superscript $`k`$ identifies one tensor-product knot-span direction. Multiply this factor by parameter-to-physical Jacobian and parent Gauss weight in (IGA-11).

```math
\boldsymbol J_0=\partial\boldsymbol X_h/\partial\boldsymbol\xi \tag{IGA-8}
```

Here $`\boldsymbol J_0`$ is reference parameter-to-material Jacobian; it is distinct from the deformation gradient. Full-dimensional integration requires a consistent positive orientation.

```math
\boldsymbol G_a=\boldsymbol J_0^{-T}\nabla_\xi N_a \tag{IGA-9}
```

Here $`\boldsymbol G_a=\nabla_0N_a`$ is reference basis gradient (inverse length). The inverse-transpose follows directly from the gradient chain rule.

Apply the chain rule to the current map to obtain the deformation gradient, then combine the two Jacobians with the quadrature weight:

```math
\boldsymbol F_q=\boldsymbol I+\sum_a(\boldsymbol x_a-\boldsymbol X_a)\boldsymbol G_{a,q}^{T} \tag{IGA-10}
```

Here $`q`$ labels an integration point, $`\boldsymbol I`$ is identity and $`\boldsymbol X_a`$ denotes its reference coefficient. Substituting the interpolated position into the deformation-gradient definition and using linear completeness gives this displacement form. An initially prestrained configuration must use its independent reference geometry.

```math
W_q=w_qj_\xi\det\boldsymbol J_{0,q} \tag{IGA-11}
```

Here $`j_\xi`$ is the product of half knot-span lengths and $`w_q`$ parent Gauss weight and $`W_q`$ reference volume weight. Integrals below are sums over quadrature points of all elements, with shared global indices assembled additively.

Substitute that map into the reference energy. Differentiating through the deformation gradient gives internal force and tangent; the acceleration and traction terms of the weak balance give mass and boundary load:

```math
U_h=\sum_qW_q\Psi(\boldsymbol F_q) \tag{IGA-12}
```

Here $`\Psi`$ is stored energy per reference volume and $`U_h`$ discrete elastic energy. This expression applies to potential materials; plastic state integration additionally depends on accepted history.

```math
\boldsymbol f_a^{int}=\sum_qW_q\boldsymbol P_q\boldsymbol G_{a,q} \tag{IGA-13}
```

Here $`\boldsymbol f_a^{int}`$ is the energy-gradient convention for internal force, placed on the left of momentum balance. Insert the basis expansion of the test displacement into the weak form and apply quadrature to obtain this expression.

```math
(K_{ab})_{ik}=\sum_qW_q\mathbb A_{iJkL,q}G_{aJ,q}G_{bL,q} \tag{IGA-14}
```

Here $`\mathbb A=\partial\boldsymbol P/\partial\boldsymbol F`$ is the material/algorithmic tangent, $`i,k`$ spatial components and $`J,L`$ reference components summed over. Differentiating internal force through the discrete deformation map yields this tangent block.

```math
M_{ab}=\sum_q\rho_{0,q}W_qN_{a,q}N_{b,q} \tag{IGA-15}
```

Here $`M_{ab}`$ is consistent scalar mass, acting on each spatial component. This follows from the acceleration term of the weak form; its row sum defines lumped nodal/control mass $`m_a`$.

```math
\boldsymbol f_A^\Gamma=\int_{\Gamma_0^t}R_A\overline{\boldsymbol t}_0\,dA_0 \tag{SPAN-3}
```

Here $`\Gamma_0^t`$ loaded reference boundary and $`\overline{\boldsymbol t}_0`$ prescribed reference traction. The trace basis and surface Jacobian, rather than volume weights, discretize this term.

For axisymmetric no-swirl solids, retain the circumferential stretch in the constitutive map and the reference radius in the one-radian integration measure. The span Jacobian remains part of that measure:

```math
F_{\theta\theta}=r/R \tag{IGA-17}
```

Here $`r,R`$ are current/reference radial coordinates. The meridional block is the ordinary material displacement gradient; hoop shear is zero. Differentiating this stretch adds the radial hoop-force contribution to internal work.

```math
\boldsymbol F_{axi}=\begin{bmatrix}\partial_Rr&\partial_Zr&0\\\partial_Rz&\partial_Zz&0\\0&0&r/R\end{bmatrix} \tag{SPAN-5}
```

Here $`R,Z`$ reference radial/axial coordinates and $`r,z`$ current coordinates, each represented by the NURBS basis and corresponding controls. No-swirl axisymmetry retains hoop stretch with zero hoop shear.

```math
W_q^{axi}=w_qj_\xi\det\boldsymbol J_{0,q}R_q \tag{IGA-16}
```

Here $`R_q>0`$ is reference distance to the axis and $`j_\xi`$ the parent-to-knot-span Jacobian from (SPAN-2). The measure is per radian; full-revolution integrated totals require a factor $`2\pi`$. Density, stress and displacement do not.

### 4. Time integration and nonlinear solve

Assembly gives a semidiscrete momentum system. Apply essential constraints to its free components. Explicit integration advances the force-based velocity and applies the selected damping before updating position:

```math
\boldsymbol M\ddot{\boldsymbol x}+\boldsymbol f^{int}+\boldsymbol f^c=\boldsymbol f^{ext} \tag{IGA-18}
```

Here $`\boldsymbol M`$ is assembled mass, $`\boldsymbol f^c`$ contact energy-gradient/resistance contribution and $`\boldsymbol f^{ext}`$ body and boundary loads. Static balance removes the inertia term, not the material or contact terms.

```math
\boldsymbol v^{n+1}=\boldsymbol v^n+\Delta t\,\boldsymbol a^n \tag{IGA-19}
```

Here $`\Delta t`$ is the physical step and $`\boldsymbol a^n`$ the lumped-mass force acceleration. Selected damping modifies this force/velocity stage; constrained components use prescribed data.

```math
\boldsymbol v^{n+1}=\max(0,1-\zeta\Delta t)(\boldsymbol v^n+\Delta t\boldsymbol a_n) \tag{IGATIME-1}
```

Here $`\zeta`$ explicit velocity-decay rate and $`\boldsymbol a_n`$ force acceleration. Apply this decay before the position update; it differs from subtracting a viscous force at an arbitrary other stage.

```math
\boldsymbol x^{n+1}=\boldsymbol x^n+\Delta t\boldsymbol v^{n+1} \tag{IGA-20}
```

Here superscripts are physical time levels. This is the symplectic explicit position update; its stability still depends on element size, wave speed and contact stiffness.

Implicit integration starts from the accepted-state Newmark predictor. Eliminate endpoint acceleration and velocity using the kinematic relations:

```math
\widetilde{\boldsymbol x}=\boldsymbol x^n+\Delta t\boldsymbol v^n+\alpha(1-2\beta)\Delta t^2\boldsymbol a^n \tag{IGA-21}
```

Here $`\alpha,\beta,\gamma`$ are the implemented three Newmark coefficients, with positive $`\alpha\beta`$. The conventional average-acceleration choice is $`(0.5,0.25,0.5)`$.

```math
\boldsymbol a^{n+1}=(\boldsymbol x^{n+1}-\widetilde{\boldsymbol x})/(2\alpha\beta\Delta t^2) \tag{IGA-22}
```

Here $`\widetilde{\boldsymbol x}`$ is the predictor and $`\boldsymbol x^{n+1}`$ the nonlinear position unknown. This relation converts the discrete acceleration term into a position residual.

```math
\boldsymbol v^{n+1}=\boldsymbol v^n+\Delta t[(1-\gamma)\boldsymbol a^n+\gamma\boldsymbol a^{n+1}] \tag{IGA-23}
```

Here $`\gamma`$ weights endpoint acceleration. Its derivative with respect to endpoint position is required when damping/friction depends on endpoint velocity.

Substitution into momentum balance yields the physical displacement residual. For conservative loads and an energy-based material it is also the derivative of the incremental potential below:

```math
\boldsymbol r=\frac{\boldsymbol M(\boldsymbol x-\widetilde{\boldsymbol x})}{2\alpha\beta\Delta t^2}+\boldsymbol f^{int}(\boldsymbol x)+\boldsymbol f^c(\boldsymbol x)-\boldsymbol f^{ext} \tag{IGA-24}
```

Here $`\boldsymbol r`$ is physical force residual. Substitute the Newmark acceleration into the semidiscrete momentum equation to obtain it. For conservative loads and potential materials it is the gradient of the corresponding incremental potential.

```math
\Phi(\boldsymbol x)=U(\boldsymbol x)-\boldsymbol f^{ext}\cdot\boldsymbol x+\frac{(\boldsymbol x-\widetilde{\boldsymbol x})^TM(\boldsymbol x-\widetilde{\boldsymbol x})}{4\alpha\beta\Delta t^2} \tag{IGATIME-2}
```

Here $`U`$ potential material energy, $`\widetilde{\boldsymbol x}`$ Newmark predictor, $`M`$ selected mass and $`\boldsymbol f^{ext}`$ dead load. Differentiate to recover the time-discrete residual; expanding the square gives the displacement-increment form up to an irrelevant constant.

Differentiate the residual to obtain the effective stiffness, solve the constrained Newton equation and evaluate a feasible trial. Recompute material and contact at that trial; nonassociated material updates retain their physical residual instead of an artificial potential.

Hold the accepted predictor and reference mass fixed. Differentiating (IGA-22) gives $`\partial\boldsymbol a^{n+1}/\partial\boldsymbol x^{n+1}=\boldsymbol I/(2\alpha\beta\Delta t^2)`$ on free components. Multiplication by mass gives the inertial term below; the remaining derivative is the bulk/contact tangent.

```math
K_{eff}=K+M/(2\alpha\beta\Delta t^2) \tag{IGATIME-3}
```

Here $`K`$ internal/contact tangent. Differentiate inertial residual to obtain this undamped effective operator; velocity-dependent terms require their own additional derivative.

```math
\boldsymbol K\Delta\boldsymbol x=-\boldsymbol r \tag{IGA-25}
```

Here $`\boldsymbol K=\partial\boldsymbol r/\partial\boldsymbol x`$ includes inertia, material, contact and any velocity-dependent resistance. Trial material history is computed from the accepted state, not repeatedly accumulated during Newton iterations.

```math
\boldsymbol x^{k+1}=\boldsymbol x^k+\eta\Delta\boldsymbol x \tag{IGA-26}
```

Here $`k`$ is nonlinear iteration and $`0<\eta\leq1`$ is restricted by collision/material feasibility and the selected line-search merit. Non-potential constitutive laws require force-residual convergence in addition to a small correction.

### Computational sequence and equation correspondence

Reference quadrature is cached; trial control motion changes the deformation gradient.

| Stage / actual operation | Read and evaluate | Write and next consumer |
| --- | --- | --- |
| 1. `precompute` | Refined reference controls/weights and knots define (IGA-5)–(IGA-9), (SPAN-1)–(SPAN-2), (IGA-11), and mass (IGA-15). | Reference basis derivatives, integration weights and mechanical mass. Rebuild this cache after geometry-preserving refinement (SPAN-4), not during each Newton trial. |
| 2. Explicit `assemble_force` | Current controls determine (IGA-10); `assemble_internal_force` calls the material stress derivative and evaluates (IGA-13). Add body force and Neumann work (SPAN-3). | Net force `rhs` at the old/current explicit position. Mass remains the reference mass. |
| 3. Explicit `advance` | Divide force by lumped mass, evaluate (IGA-19), apply selected damping (IGATIME-1), then update position (IGA-20) and prescribed components. | New control position/velocity for the next step; sample endpoint diagnostics through the owning schedule. |
| 4. Begin implicit `_substep_once` | Save accepted controls/motion, clear the displacement correction and construct the Newmark reference (IGA-21). | Trial control displacement plus fixed accepted predictor. Boundary data belong to this attempted endpoint. |
| 5. `assemble_body_matrix` | Each quadrature point evaluates trial (IGA-10), material stress/tangent and (IGA-13)–(IGA-14); add time terms (IGA-24), (IGATIME-3) and loads. COO/HashTriplet reduce these same contributions. | Constrained residual and matrix for the current trial, including actual axisymmetric radius/hoop map (SPAN-5), (IGA-16). |
| 6. Newton and `line_search` | Solve (IGA-25), test the feasible trial (IGA-26), reassemble at that trial and compare the actual energy/force merit. Material history for every trial starts from the accepted state. | Accepted nonlinear iterate or a reduced line-search fraction; check nonlinear convergence separately. |
| 7. Endpoint recovery | After nonlinear convergence use (IGA-22)–(IGA-23), then commit history and time. | One accepted endpoint. Restore the saved controls/motion/history if the attempted step fails. |

For an energy-based material, (IGATIME-2) is the merit of the same assembled
problem. Nonassociated or other nonconservative material paths use their
physical residual instead. The coupling engine assembles coupled contact.

## Minimal example

```python
import geotaichi as gt
from src.iga import Cube, DirichletBoundary, Primitives

gt.init(arch="gpu", default_fp="float64", log=False)

patch = Cube()
patch.set_parameters(start_point=[0, 0, 0], size=[2, 1, 0.2])
patch.generate_knot_u(degree=2, num_ctrlpts=9)
patch.generate_knot_v(degree=2, num_ctrlpts=5)
patch.generate_knot_w(degree=2, num_ctrlpts=3)
patch.generate_ctrlpts()
patch.generate_weights()

primitives = Primitives()
primitives.append(patch, "beam")
primitives.finialize()

fixed = [0, 1, 2]
boundary = DirichletBoundary()
boundary.append([fixed], [0.0] * len(fixed))

iga = gt.IGA(log=False)
iga.set_configuration(dimension=3, solver_type="Implicit")
iga.add_primitives(primitives)
iga.add_boundary_condition(dirichlet=boundary)
iga.add_element(degree=[2, 2, 2])
iga.add_material(
    young_modulus=1.0e6,
    poisson_ratio=0.3,
    density=1000.0,
    gravity=[0.0, 0.0, -9.81],
)
iga.set_solver(
    dt=1.0e-3,
    step=100,
    project_hessian_to_psd=True,
    assemble_type="Hash",
    linear_solver="PCG",
)
result = iga.run()
```

Implicit IGA accepts the bounded retry keys `enable_step_retry`,
`step_retry_max_retries`, `step_retry_reduction`, and
`step_retry_minimum_timestep`. A linear, Newton, or line-search failure occurs
before control-point state is advanced, so a reduced timestep can be retried
transactionally. Explicit IGA rejects an enabled policy. Both engines expose
accepted time/step history through the facade's `diagnostics_snapshot()`.

`iga.set_solver(...)` accepts `linear_solver_tolerance` (absolute, default
`1e-10`), `linear_solver_relative_tolerance` (default `0`), and
`linear_solver_max_iters`. Hash PCG/BiCGSTAB and COO PCG use the fixed true-residual
target `max(atol, rtol * initial_residual)`. Tolerances must be finite and
non-negative, with at least one positive value. `residual` and `max_iters`
continue to control the outer Newton solve independently.
Setting only `linear_solver_tolerance` selects absolute-only stopping; supply
both tolerance keys in the same call to use both branches.

See `examples/iga/` for complete boundary selection and output setup.

For axisymmetric analysis, configure `dimension=2`, `axisymmetric=True`, and
one finite `axis_offset`.  The material map remains three-dimensional with
`F_theta_theta=r/R`, while inertia, internal energy, residual and Hessian use
the per-radian `R` quadrature measure.  All participating quadrature points
must have `R > 0`.  Both integrators are exercised by
`examples/iga/axisymmetric_annulus/axisymmetric_annulus.py --solver explicit|implicit`.

## Rest shape and initial pre-strain

The optional `rest_shape` contains material reference control points. When it
is omitted, each patch uses a copy of its current control points. When it is
provided, the initial current geometry is preserved while preprocessing uses
the rest shape to compute reference Jacobians, quadrature volumes, nodal
masses, and initial deformation gradients.

Rest control points may be supplied by primitive name:

```python
rest = patch.control_points.copy()
rest[:, 0] *= 0.5
iga.add_primitives(primitives, rest_shape={"beam": rest})

engine = iga.build()
engine.precompute()
F0 = engine.initial_deformation_gradients.to_numpy()
```

They may also be attached when a primitive is appended:

```python
primitives.append(patch, "beam", rest_shape=rest)
```

`patch.rest_control_points` stores the material reference shape, while
`patch.initial_control_points` stores the initial current shape used by
displacement boundary conditions. This separation prevents a zero
displacement condition from removing user-defined initial pre-strain.

All reference patch Jacobians must be finite and positive at quadrature
points. `precompute()` records this condition in a device status field and
raises `ValueError` after the kernel batch if a patch is folded, singular, or
orientation-reversed; invalid patches are never accepted as negative mass or
energy.

`NeumannBoundary.append(dof_id, dof_val)` stores already-integrated generalized
forces at control-point degrees of freedom. It does not integrate a traction
density over a NURBS boundary. In axisymmetric analysis the supplied value must
therefore already contain any required `R` boundary measure.

Implicit `DirichletBoundary.append_velocity(dof_id, velocity)` prescribes a
constant velocity. The solver converts it to `velocity * current_dt` whenever
the timestep changes, including retries and shortened output steps. Ordinary
`append` retains its prescribed-increment semantics. Explicit IGA rejects
`append_velocity`.

Standalone implicit steps initialize constrained displacement increments from
the boundary values before Newton iteration. Line search then changes only
free degrees of freedom; prescribed motion may do positive work without being
rejected as an uphill unconstrained energy step. Explicit `append` values are
total displacements from the initial control points. The
[450-degree column example](../../examples/iga/twisting_column_3d/README.md)
demonstrates both conventions and keeps saved-state evaluation in a separate
`draw/evaluate_twisting_column_3d.py` script.

## Sparse systems and runtime boundary

Implicit IGA supports coordinate and hash assembly. PCG requires
`project_hessian_to_psd=True`; use BiCGSTAB for an unprojected tangent. The
default numerical path keeps state, assembly, matrix-vector products,
preconditioning, and Krylov iterations in Taichi. Host arrays are used for
NURBS preprocessing, explicit output, and user-selected SciPy solves only.
After an explicitly selected SciPy solve, the uploaded correction's Newton
convergence norm is reduced on device. Non-finite corrections raise
`LinearSolveError`.
Material CCD dispatches each patch with the element count owned by that patch;
the prefix table is not interpreted as a previous-patch count.

## Tests

IGA geometry, assembly, solver, contact-coupling, and output tests are grouped
under `tests/unit/iga/`. End-to-end examples are available in `examples/iga/`
and `examples/igampm/`.
