# Level-Set Transport, Redistancing, and Interface Geometry

`src/levelset` implements structured-grid signed-distance and interface
advection tools. The package is shared by fluid MPM, level-set rigid bodies,
and deforming soft-particle workflows.

## Capabilities

- Two- and three-dimensional signed-distance fields on regular grids.
- Fast marching and fast sweeping redistancing.
- WENO/ENO spatial reconstruction and Hamilton-Jacobi fluxes.
- Semi-Lagrangian advection.
- High-order interpolation and finite-difference derivatives.
- Fluid free-surface sampling, normals, curvature, and smoothed Heaviside
  functions.
- Periodic, extrapolated, and constant boundary treatments.

## Mathematical problem and assumptions

A level set represents a moving interface on a fixed Cartesian grid. The field
is negative in the represented phase; the transport velocity is supplied by the
owning solver. Redistancing evolves an auxiliary field, not physical mass.

```math
\Gamma(t)=\{\boldsymbol x:\phi(\boldsymbol x,t)=0\} \tag{LS-1}
```

Here $`\phi`$ is the level-set field, $`\boldsymbol x`$ position, $`t`$ physical time and $`\Gamma`$ the phase boundary. The negative and positive signs distinguish the two sides.

Differentiate the zero value following a material interface trajectory. With no independent normal propagation this gives transport; requiring unit gradient instead defines the separate redistancing target:

```math
\partial_t\phi+\boldsymbol u\cdot\nabla\phi=0 \tag{LS-2}
```

Here $`\boldsymbol u`$ is the prescribed material/interface velocity (length/time). This equation assumes that the interface moves with that velocity and has no additional normal propagation speed.

```math
\|\nabla d\|=1,\qquad d|_{\Gamma}=0 \tag{LS-3}
```

Here $`d`$ is signed distance (length). This Eikonal problem is the redistancing target; a transported $`\phi`$ need not remain a distance field.

The initial implicit field and prescribed velocity come from the owning solver. Periodic, extrapolated or constant boundary extensions must supply every interpolation and derivative stencil consistently; a narrow band additionally needs sufficient support along the traced characteristics.

## Spatial transport and interface geometry

The characteristic method evaluates an old field at an off-grid departure point. On a Cartesian cell use multilinear interpolation:

```math
\mathcal I[\phi](\boldsymbol x)=\sum_{\boldsymbol a\in\{0,1\}^{d}}\left[\prod_{k=1}^{d}\xi_k^{a_k}(1-\xi_k)^{1-a_k}\right]\phi_{\boldsymbol i+\boldsymbol a} \tag{LS-4}
```

Here $`d`$ is dimension, $`\boldsymbol i`$ the lower cell index, $`\xi_k\in[0,1]`$ the local cell coordinate and $`\boldsymbol a`$ a corner offset. $`\mathcal I`$ is the interpolant, not an additional evolution law.

An Eulerian method instead substitutes one-sided ENO/WENO derivatives into the advective term, choosing the upwind side from the velocity sign:

```math
L_h(\phi)_i=-\sum_k\left[\max(u_{i,k},0)D_k^-\phi_i+\min(u_{i,k},0)D_k^+\phi_i\right] \tag{LS-5}
```

Here $`L_h`$ is the discrete transport operator, $`i`$ a grid sample, $`u_{i,k}`$ velocity in direction $`k`$, and $`D_k^-`$/$`D_k^+`$ left/right reconstructed derivatives. Boundary extensions must supply the stencil without changing the selected sign convention.

Geometric diagnostics use a centered gradient. Normalizing it and taking the discrete divergence gives the outward normal and signed curvature:

```math
(\nabla_h\phi)_{i,k}=(\phi_{i+\boldsymbol e_k}-\phi_{i-\boldsymbol e_k})/(2h_k) \tag{LSDIFF-2}
```

Here $`\boldsymbol e_k`$ unit grid index offset and $`h_k`$ directional spacing. This centered gradient supplies the stated normal/curvature samples; ghost values must match the selected boundary policy.

```math
\boldsymbol n_i=\frac{\nabla_h\phi_i}{\|\nabla_h\phi_i\|},\qquad \|\nabla_h\phi_i\|>0 \tag{LS-6}
```

Here $`\boldsymbol n_i`$ is the outward normal of the negative phase and $`\nabla_h`$ the grid gradient. A zero gradient has no defined geometric normal.

```math
\kappa_i=\sum_k\frac{n_{i+\boldsymbol e_k,k}-n_{i-\boldsymbol e_k,k}}{2h_k} \tag{LS-7}
```

Here $`\kappa_i`$ is signed mean curvature (inverse length), $`\boldsymbol e_k`$ one grid-index step, $`h_k`$ spacing, and $`n_{i,k}`$ component $`k`$ of (LS-6). The same central difference defines the components of $`\nabla_h\phi`$.

For regularized phase-volume sampling, replace the sharp negative-phase indicator by a smooth transition of specified half-width:

```math
H_{\varepsilon}(\phi)=\begin{cases}1,&\phi\leq-\varepsilon,\\ \tfrac12-\tfrac34(\phi/\varepsilon)+\tfrac14(\phi/\varepsilon)^3,&|\phi|<\varepsilon,\\0,&\phi\geq\varepsilon,\end{cases} \tag{LS-9}
```

Here $`H_\varepsilon`$ approximates the negative-phase indicator and $`\varepsilon>0`$ is its smoothing half-width in the same units as $`\phi`$. This regularization changes a sharp indicator into a transition band.

## Physical-time transport

Along a characteristic the transported field remains constant. Approximate its backward trajectory with the midpoint velocity and evaluate the old interpolant at that departure point:

```math
\boldsymbol x_d=\boldsymbol x_i-\Delta t\,\boldsymbol u\!\left(\boldsymbol x_i-\tfrac12\Delta t\,\boldsymbol u(\boldsymbol x_i)\right) \tag{LS-10}
```

Here $`\boldsymbol x_i`$ is the arrival grid position, $`\boldsymbol x_d`$ the departure point and $`\Delta t`$ the physical step. Velocity is frozen as sampled by the selected backtrace; a higher-order backtrace replaces this approximation.

```math
\phi_i^{n+1}=\mathcal I[\phi^n](\boldsymbol x_d) \tag{LS-11}
```

Here $`n`$ and $`n+1`$ are physical time levels and $`\mathcal I`$ is (LS-4). Interpolation introduces diffusion; it is not exact characteristic transport.

The Eulerian alternative advances the semidiscrete transport operator with its selected explicit time integrator. Spatial WENO order alone does not determine temporal order:

```math
\frac{\mathrm d\phi_i}{\mathrm dt}=L_h(\phi)_i \tag{LS-12}
```

Here $`L_h`$ is (LS-5). The physical CFL restriction depends on the velocity, grid spacing and chosen explicit integrator.

## Subcell boundary data and redistancing

After transport the gradient need not have unit magnitude. Locate a sign-changing edge by linear interpolation; multiplying its crossing fraction by edge length fixes the signed subcell distance seed:

```math
\theta=\frac{\phi_i}{\phi_i-\phi_j},\qquad \phi_i\phi_j<0 \tag{LS-8}
```

Here $`i,j`$ are adjacent samples on opposite sides of the interface and $`\theta\in(0,1)`$ the linear zero-crossing fraction measured from $`i`$. The signed seed distance is the edge length times $`\theta`$, with the sign of $`\phi_i`$.

```math
d_i=\operatorname{sgn}(\phi_i)\theta h \tag{LSDIFF-1}
```

Here $`\theta`$ sign-changing edge fraction from (LS-8), $`h`$ edge length and $`d_i`$ signed interface seed distance. Linear interpolation of the crossing fixes this subcell boundary value.

PDE redistancing freezes the pre-redistancing sign. Define its regularization before inserting it into the artificial-time Eikonal relaxation:

```math
S_{\varepsilon}(\phi_0)=\frac{\phi_0}{\sqrt{\phi_0^2+h^2\|\nabla\phi_0\|^2}} \tag{LS-14}
```

Here $`h`$ is the grid scale used to smooth the sign near the zero contour. The zero contour is held as the reference during redistancing.

```math
\partial_{\tau}\phi=S_{\varepsilon}(\phi_0)(1-\|\nabla\phi\|) \tag{LS-13}
```

Here $`\tau`$ is artificial redistancing time, $`\phi_0`$ the field before redistancing and $`S_\varepsilon`$ its frozen regularized sign. This is separate from physical transport (LS-2).

This artificial time does not advance the physical interface. Fast marching/sweeping instead solves the static Eikonal problem directly: substitute upwind differences of accepted neighbor distances and choose the causal positive root:

```math
\sum_{k=1}^{m}(d-a_k)^2=h^2,\qquad d\geq a_m \tag{LS-15}
```

Here $`a_1\leq\cdots\leq a_m`$ are unsigned accepted neighbor distances in $`m`$ contributing directions, $`h`$ isotropic spacing and $`d`$ the unsigned distance to update. The inequality enforces causality.

For two contributing directions, expand (LS-15) into a scalar quadratic and take its larger root. Requiring that root to be at least $`a_2`$ gives $`a_2-a_1\leq h`$; equality coincides with the one-direction update. The strict two-direction branch is:

```math
d=\tfrac12\left[a_1+a_2+\sqrt{2h^2-(a_2-a_1)^2}\right],\qquad a_2-a_1<h \tag{LS-16}
```

Here $`a_1,a_2,h`$ have the meanings in (LS-15). This is its admissible two-direction root; otherwise only the first direction contributes and the update is $`a_1+h`$. In 3D another direction is included only if its root remains causal.

Additional dimensions contribute only when the resulting root remains causal. Fast methods propagate unsigned distance and restore the original phase sign; finite stencil errors can still move the sampled zero contour, so the owning solver checks any required volume constraint.

## Computational sequence

| Branch / stage | Read and evaluate | Write and next consumer |
| --- | --- | --- |
| Semi-Lagrangian transport | `advect_quantity` reads the old field and interpolated velocity, evaluates its selected characteristic trace, e.g. midpoint (LS-10), then samples (LS-4), (LS-11). | A complete temporary destination field. `run` copies it to the current field only after the old-field reads finish. |
| Eulerian transport alternative | Form sign-selected spatial RHS (LS-5), (LS-12) from the current stage, then apply the selected physical-time integrator. | Transported field; a spatial WENO name does not identify its time stages. The soft-particle SSP-RK3 path has explicit stages (EVOLT-4)–(EVOLT-7) in the owning MPM theory. |
| Redistance initialization | `target_surface` classifies sign-changing edges, computes crossings (LS-8), fixes subcell seeds (LSDIFF-1) and initializes unaccepted distance nodes. | Frozen zero-contour data, signs, validity marks and temporary distances. These seeds are the boundary data for the Eikonal solve. |
| Fast sweeping | `propagate` traverses its selected directional sweeps; `update_from_neighbor` orders neighbor distances and solves the admissible local equation (LS-15)–(LS-16). | A smaller causal unsigned distance with the original sign. Repeat the configured sweeps, then copy the temporary field in `redistance`. |
| Fast marching alternative | Initialize the priority queue from interface seeds, repeatedly accept the smallest trial distance and update its neighboring trials by the same Eikonal equation. | Accepted signed distance field, ordered by causality rather than sweep count. |
| PDE redistance alternative | Freeze the pre-redistance field/sign (LS-14), discretize (LS-13) with the selected upwind derivative and pseudo-step. The soft-particle interface-locked version uses (REINIT-1)–(REINIT-2). | Redistanced current field with the owning path's interface/support safeguards. |
| Geometry refresh | Evaluate centered gradient (LSDIFF-2), then normalize (LS-6), take divergence (LS-7), and sample phase indicator (LS-9). | Current normals, curvature and smoothed phase fraction for contact, surface tension or volume sampling; zero gradients remain geometrically undefined. |

## Main classes and files

| Path | Responsibility |
| --- | --- |
| `LevelSet.py` | Base field layout, interface initialization, Eikonal update, and smoothing |
| `FastMarchingLevelSet.py` | Priority-queue fast marching redistance |
| `FastSweepingLevelSet.py` | Directional fast sweeping redistance |
| `WENO.py`, `WENOFlux.py` | ENO/WENO interpolation and Hamilton-Jacobi operators |
| `SemiLagrangian.py` | Characteristic backtracing and advection |
| `FluidLevelSetKernel.py` | Device free-surface, normal, curvature, and sampling helpers |
| `BoundaryConditions.py` | Ghost-cell and stencil boundary policies |

## Redistancing example

```python
import numpy as np
import taichi as ti
from src.levelset.FastSweepingLevelSet import FastSweepingLevelSet

ti.init(arch=ti.cpu, default_fp=ti.f64)

resolution = (128, 128)
level_set = FastSweepingLevelSet(
    dimension=2,
    grid_size=1.0 / resolution[0],
    resolution=resolution,
    iteration_num=2,
    ghost_cell=3,
)

# Fill `level_set.distance_field` with an initial implicit field, then:
level_set.redistance()
phi = level_set.distance_field.to_numpy()
```

The exact field-upload method depends on whether the caller owns a dense
field, an MPM grid, or a level-set body. In production solvers the fields are
normally shared directly and are not downloaded between advection and
redistancing steps.

## Runtime conventions

The base grid layout, Eikonal propagation, WENO fluxes, normals, and curvature
are implemented as Taichi kernels/functions. NumPy routines in this package
serve coefficient construction, standalone interpolation utilities, and test
oracles. Callers must provide enough ghost cells for the selected high-order
stencil and must respect each function's sign convention.

## Tests

WENO accuracy and boundary behavior are tested under `tests/unit/levelset/`.
Level-set transport, redistancing, and volume safeguards are additionally
covered by DEM and MPM tests.
