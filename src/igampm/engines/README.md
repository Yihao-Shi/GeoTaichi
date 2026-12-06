# Nonlinear Solution Algorithms for Coupled Isogeometric–Material Point Mechanics

This package separates explicit DEM-law stepping from the composed implicit
IPC engine. Consumers import the implementation module of each engine.

## Nonlinear problem and assumptions

The complete bulk/contact derivation is maintained in the
[IGA–MPM theory](../README.md#iga--mpm-coupling-theory-log). This package solves
its time-discrete force balance with accepted child histories held fixed.
Potential and non-potential constitutive paths use their actual physical
residual; the latter may have a nonsymmetric Jacobian.

At a fixed attempted step, expand the common force residual as $`\boldsymbol r(\boldsymbol q^k+\Delta\boldsymbol q)\approx\boldsymbol r(\boldsymbol q^k)+K(\boldsymbol q^k)\Delta\boldsymbol q`$. Setting this linearized balance to zero gives the Newton correction below; child time integration and contact contributions are those derived in the parent theory.

```math
K(\boldsymbol q^k)\Delta\boldsymbol q=-\boldsymbol r(\boldsymbol q^k) \tag{ENG-1}
```

Here $`\boldsymbol q`$ collects IGA control and MPM grid increments, $`\boldsymbol r`$ their constrained physical force residual, $`K`$ its assembled Jacobian and $`k`$ nonlinear iteration. Bulk, inertia, contact and mixed blocks belong to the same system.

```math
\boldsymbol q^{k+1}=\boldsymbol q^k+\eta\Delta\boldsymbol q \tag{ENG-2}
```

Here $`\eta`$ is a line-search fraction bounded by both child material admissibility and moving point–NURBS clearance. Newton iteration is not another physical time advance.

## Spatial, temporal and acceptance sequence

| Driver stage | Reads / evaluated formulation | Writes / next decision |
| --- | --- | --- |
| `begin_implicit_ipc_step` | Accepted child geometry, motion and histories; UL rebuilds MPM mass/support/active unknowns, TL reuses reference support. Establish starting barrier feasibility. | Fixed attempted-step supports, inertial predictors and rollback snapshot. |
| `assemble_monolithic_newton_system` | Current trial displacements, closest NURBS feature and returned material stress/tangent; evaluate the bulk and interface formulas in the parent theory. | Physical residual and complete child/mixed matrix for (ENG-1), with both child constraints imposed. |
| Newton linear solve | Current constrained system (ENG-1). | Split direction in IGA/control and MPM/grid coordinates; no child state is physically advanced yet. |
| Feasible line search | Current direction and shared swept trajectory; material bounds plus point–moving-NURBS ACCD limit (ENG-2). Reassemble at every trial. | Accepted nonlinear iterate only after physical merit decrease; otherwise shorten or fail. |
| Friction/material outer refresh | After inner equilibrium refresh lagged frame/load and any material predictors, then assemble/probe the resulting physical correction. Fully implicit friction instead differentiates its current cache inside each Newton assembly. | Continue inner/outer iteration unless both force and represented motion satisfy acceptance. |
| `accept_implicit_ipc_step` / `abort_implicit_ipc_step` | Converged common displacements or a failed attempted step. | Endpoint velocities/acceleration and committed histories on success; original geometry/motion/history on failure before retry. |

`ExplicitEngine.step` assembles IGA force, prepares MPM, resolves finite-radius contact, advances MPM, then advances IGA under the explicit stability bound.

## Implementation correspondence

| Module | Responsibility |
| --- | --- |
| `ExplicitEngine.py` | Explicit IGA/MPM force exchange, CFL gate, and synchronized advancement |
| `CoupledEngine.py` | Engine composition, configuration validation, and persistent Taichi fields |
| `ContactEngine.py` | Point--NURBS closest-point kernels, barrier blocks, and contact energy |
| `ImplicitEngine.py` | Coupled COO/HashTriplet assembly, point--NURBS ACCD, material CCD, Newton, and Armijo search |
| `FrictionEngine.py` | Lagged and fully implicit friction assembly and nonlinear orchestration |
| `FullyImplicitFriction.py` | Reusable exact Taichi friction derivative functions |
| `TimeIntegration.py` | Host validation of scalar time-integration coefficients |

All production per-contact calculations and reductions execute in Taichi.
IPC queries rebuild current positive-weight control-hull AABBs. A bulk
screen stores near candidates per surface; projection, barrier assembly, and
friction initialization traverse those candidates. The complete pair table
still stores conservative distance bounds for inactive pairs and rollback.
Explicit contact rebuilds NURBS bounds, projects points, updates history, and
scatters DEM-law forces through device kernels.

For CCD, bounds enclose both current control points and their proposed
endpoints. Each swept-query preparation rebuilds the global surface BVH on device;
3D candidates also traverse the surface's swept knot-span BVH. Clearance and
a floating-point guard expand overlap tests. Remaining pairs pass through the
relative-motion certificate and then the existing moving NURBS ACCD query.
Only compact CCD candidates advance and contribute to the global minimum;
noncandidate entries of `contact_accd_toc` are not initialized or meaningful.
One kernel advances one ACCD iteration. Python dispatches degree groups and
reads the unfinished-pair count between iterations; pair geometry remains on
the device. This avoids Taichi's expensive compilation of the closest-point
search inside an additional kernel-level ACCD loop.
finite-strain ULMPM plastic materials reuse the owning MPM residual/tangent kernels;
this package adds only the coupled acceptance snapshot for material-owned
history. Elastic MPM therefore allocates no plastic rollback field.
An explicitly selected SciPy linear solve is the only permitted numerical
host boundary; NumPy reference laws belong under `tests/helpers`.

Both lagged and fully implicit friction accept residual-only assembly. For
lagged friction, curve/surface kernels share the full assembly's force formula;
a static `need_matrix` flag skips Hessian work and leaves sparse values intact.

Newton and lagged-friction device probes share a represented-motion/strain
norm: IGA control motion, MPM particle interpolation, grid-spacing-scaled
displacement gradients, and the axisymmetric hoop increment, each divided
by the corresponding timestep. Nonassociated DP requires force balance as
well as this correction criterion, retaining the first force reference
through the attempted step's friction loops and resetting it on retry.
An inexact terminal correction is verified with the configured Krylov accuracy.

The explicit, barrier, friction, and implicit capabilities are validated and
bound when the coupled engine is built. Hot loops call the selected capability
directly; they do not repeatedly probe mixins with `hasattr`. Contact rebuild,
CCD feasibility, nonlinear convergence, and accepted-state decisions remain
dynamic because they depend on the current physical state.

The historical internal `*_cuda` method names are retained temporarily for
test and downstream compatibility. They dispatch Taichi kernels and are not
an alternative NumPy backend; availability is determined by Taichi device
fields rather than by reimplementing the algorithm in Python.
