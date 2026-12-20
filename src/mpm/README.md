# Material Point Method (MPM): Solid Mechanics, Incompressible Flow, Two-Phase Coupling, and Contact

`src/mpm` provides GeoTaichi's material-point solvers and the public `MPM`
facade. It includes updated- and total-Lagrangian formulations, explicit and
implicit time integration, single- and two-phase materials, incompressible
flow, sparse/adaptive grids, and soft-particle
contact modes.

Native and soft-particle body, particle and grid-node scalar fields use the same
`GEOTAICHI_REAL_DTYPE` as their vector fields. Set it before importing GeoTaichi;
later `ti.init(default_fp=...)` does not change an imported structure's field
types. This keeps mass, volume and pressure from inheriting an unrelated
Taichi default during module import.

[Theory log and derivations](#mpm-theory-log) | [Examples](../../examples/)

## Example-backed capabilities

- Explicit solid MPM: [column collapse](../../examples/mpm/column_collapse/DPmaterial.py) and [total-Lagrangian bar](../../examples/mpm/ElasticBar/TLBar.py).
- Implicit solid MPM: [Column collapse](../../examples/mpm/column_collapse2D/DPmaterial2DImplicit.py), [finite-strain FEM–MPM contact](../../examples/fempm/implicit_ipc_elastic_contact/implicit_ipc_elastic_contact.py), and [elastic bar](../../examples/mpm/ElasticBar/ImplicitBar.py).
- Semi-implicit incompressible flow: [lid-driven cavity](../../examples/mpm/IncompressibleFluid/lid_driven_cavity_2d/lid_driven_cavity_2d.py), [Taylor–Green vortex](../../examples/mpm/IncompressibleFluid/taylor_green_vortex_2d/taylor_green_vortex_2d.py), and [3D wavemaker](../../examples/mpm/IncompressibleFluid/wavemaker_tank_3d/wavemaker_tank_3d.py).
  Taylor–Green uses four alternating vortices on `[0, 2π]²` with free-slip outer
  walls; its default 128 cells per side preserve the spacing of the earlier
  64-cell single-vortex `[0, π]²` case.
- Two-phase porous-media MPM: [porous-column dam break](../../examples/mmpm/DamBreakPorousElastic2D/double_point_dam_break_porous_elastic.py) and [U-tube flow](../../examples/mmpm/UTubeFlow2D/u_tube_flow_2d.py).
- Sparse and adaptive grids: [sparse flume](../../examples/mpm/FlumeTest/flume_test.py) and [adaptive slope](../../examples/mpm/random_field/flat_slope.py).
- Soft-particle MPM/LSDEM contact: [mixed rigid–soft drop](../../examples/mpdem/LevelSet/SoftRigid/rigid_soft_sphere_drop_box.py).

Implicit FEM--MPM and IGA--MPM may prepare a finite-strain ULMPM trial response once
and reuse its deformation and finite-strain plastic spectral response for the
force and tangent. Reuse is limited to the same displacement and frozen material
history/lagged flow state; each new trial or outer iteration prepares it again.
Standalone assembly remains self-contained by default.

For Particle-coordinate MPM, `mpm.create_ground().append(pos, norm, vel=None)` defaults to a
zero velocity with the same dimension as `pos`. Ground construction may precede
engine initialization and its import-sensitive dimension setup.

Finite-strain implicit single-phase MPM accepts `initial_deformation_gradient` in
`MPM.set_solver(...)`. Supply one total deformation gradient per particle in
insertion order, with shape `(particle_count, material_dimension, material_dimension)`.
Each matrix must be finite with a positive determinant. The default is identity.
The option seeds the first output and solve without changing particle positions,
masses, or the material's default internal history.

Particle-coordinate MPM--IPC lagged friction, energy and ground CCD read the current
`TIdt` field inside their kernels. Step retries and timestep updates therefore
use the current timestep without recompiling these kernels. Supported
trajectory adjoints retain their fixed-timestep contract.

Finite-strain implicit ULMPM accepts `MPM.set_solver({"small_mass_ratio": alpha})`,
default zero (disabled), with a finite `0 <= alpha < 1`. After P2G, it removes
nodes at or below `max(1e-12, alpha * mean_grid_mass)`; the mean includes every
background node. Particle support is compacted consistently for force, tangent,
contact and G2P, and a particle losing all support is an error. Diagnostics
report removed grid mass and momentum. Particle masses remain unchanged, but
this optional cutoff loses transferred momentum and partition of unity; compare
thresholds before using it. It applies to the shared finite-strain ULMPM child of
FEM–MPM, IGA–MPM and Particle-coordinate MPM–ABD, without changing Native or explicit MPM.

## Explicit adaptive contact

Native explicit grid resets clear every positive-mass deposit, including nodes below
the solve mass cutoff. The cutoff controls which nodes enter kinematics and
contact; it must not let small masses, momenta or forces accumulate between
assemblies. This applies to dense and adaptive grids and to TL work fields;
ordinary BlockScan already clears its compact storage independently.

Native explicit AdaptiveGrid supports MPMContact and GeoContact in 2D/3D,
and polygon DEMContact in 2D, with either `sparse_grid=True` or `False`.
Adaptive GeoContact normalizes the rigid barycentre distance by that same
body's mass-weighted stencil spacing. Using the smaller spacing of the two
bodies can turn the contact coefficient negative when rigid GIMP support
mixes coarse and fine particles, even at a node surrounded by refined cells.
This geometric distance scale is separate from the pair's contact cutoff.
GeoContact accepts `cut_off`; the misspelling `cutoff` raises an error instead
of silently selecting the default 1.5. Examples prescribing 0.8 use that value
explicitly.
Both settings use AdaptiveGrid's compact node map; they do not select the
ordinary BlockScan backend.
For AdaptiveGrid, toggling `sparse_grid` does not change the node storage layout
or add block-level compaction; BlockScan capacity and block-size settings do not
control adaptive storage. Adaptive node fields use a dense array sized to the
compact-node capacity, while the logical-to-compact lookup still spans the
finest logical grid. This is not fully sparse storage of every grid structure.
Register contact before materials and elements.

Ordinary BlockScan (without AdaptiveGrid) also supports native explicit solid
MPMContact and GeoContact in 2D/3D, and polygon DEMContact in 2D. Contact uses
remapped particle support IDs; GeoContact reconstructs physical node coordinates
from the active block map. Velocity and reflection contact constraints remap
their physical boundary IDs on each application and skip inactive blocks.
DEMContact applies those constraints before assembling its nodal force.
In `Normal` mode, axisymmetric BlockScan supports native explicit ULMPM with GIMP, with either
no stabilization or B-Bar Method, including MPMContact, GeoContact and polygon
DEMContact. Other axisymmetric shape functions/stabilizations and implicit
BlockScan contact remain unsupported. BlockScan
requires the Taichi CPU or CUDA backend. The CPU regression compares dense and
sparse results for ULMPM/TLMPM with USL/USF/MUSL, including active-block changes
and boundary constraints. The axisymmetric regression additionally compares
all three mappings with and without B-Bar and each contact type (or no contact);
it does not validate CUDA execution.
See [BlockScan contact tests](../../tests/integration/mpm/test_blockscan_contact_matches_dense.py).

With contact enabled, omitted/Auto `HangingConstraintMode` selects
`ShapeFunction`. Explicit `Penalty` and `BridgingDomain=True` are rejected.
USL, USF and MUSL retain the constrained interpolation through contact and
particle splitting. GeoContact requires a rigid body and uses physical node
coordinates and local support lengths at coarse/fine interfaces. Multiple
material IDs are refined using each material's configured criterion.

DEMContact's radius is `0.75 * mean(coarse_grid_size) / 2**particle_split_level`.
Particle splitting distributes stored contact force by child volume fraction
(including the axisymmetric radial factor). Tangential history is projected
onto the current contact tangent and limited by Coulomb friction. The supplied
normal/tangential spring stiffnesses retain their original units and values;
check timestep stability and refinement convergence for the chosen stiffness.
A moving contact polygon advances once per step, regardless of material count.

Implicit contact and 3D DEMContact are not enabled by this support.

The [strip-footing comparison](../../examples/mpm/Footing/strip_footing_adaptive/README.md)
uses the `StripFootingMC` section and loading for
three serial runs: uniform 0.1 m, adaptive 0.2/0.1 m and adaptive
0.4/0.2/0.1 m. All use particle integration. Soil starts with four particles
per coarse-cell direction and splits one-to-four as the grid refines; the
rigid footing retains identical fine sampling. The current refinement indicator
is accumulated plastic deviatoric strain (`PlasticDevStrain`, threshold 0.01),
rather than the earlier 500 Pa equivalent-stress trigger that refined most soil.
Its independent evaluator checks
force--settlement curves against both the uniform rerun and the saved
normal `FootingLargeStrain` thin-layer result, divided by its thickness.
Missing or failed historical agreement does not count as an adaptive validation.

## Adaptive refinement scope and verification

`MaxLevel=1` and `MaxLevel=2` are supported. Level zero is the background grid,
so `MaxLevel=2` contains levels 0/1/2 with a finest spacing of one quarter of
the original spacing. `MaxLevel=3` remains rejected. `BridgingDomain` supports
only `MaxLevel=1`. The `u8` particle support count is retained: a configured
support capacity above 255 raises an error before stepping. In particular,
the automatic 3D ShapeFunction capacity for cubic B-splines exceeds this limit;
contact/implicit configurations using that automatic capacity remain unsupported.

Both levels use the same `RefineThreshold`. At each refinement check a
qualifying original coarse cell advances by one level, capped by `MaxLevel`;
L2 therefore requires another qualifying check, not a separate higher
threshold. Buffer dilation and 2:1 neighbor balancing may also raise levels.
`BufferCells` expands material-indicator seeds only. With
`FollowRefinedParticles=True`, a split particle entering a coarser cell raises
that cell to its particle level, followed by the same 2:1 balancing; migration
does not create another indicator buffer. Buffering migrated particles would
split their otherwise unmarked neighbors, allowing those children to spread
refinement again on later crossings even below the material threshold.
Before splitting, all proposed child centers must lie in cells whose levels
are at least the proposed child level. A parent at a coarse/fine interface
waits until this holds; its mass, volume, position and history remain intact.
Creating children across that interface would otherwise trigger migration
refinement and further splitting without any particle advection. The same
device eligibility check governs 2D capacity counts, traction counts and
splitting, and 3D split-parent collection. Boundary cells may temporarily
retain coarse parents rather than maintain an exact particles-per-cell count.
Levels apply to the region covered by an original coarse cell, and never
decrease. There is no independent second-level error estimator or coarsening.

AdaptiveGrid is validated for Native solid MPM in Normal mode. MLS,
Lightweight, two-phase/fluid material modes and virtual-stress particle traction
are rejected because their adaptive transfers, refinement state or boundary
searches are not implemented. Existing restrictions on affine/Taylor projection,
periodicity, Gauss integration and 3D particle splitting with traction also apply.

Runtime refinement is device-resident in both dimensions. The shared
`elements/AdaptiveTopologyKernel.py` allocates only missing support nodes for
newly refined levels, preserves existing compact IDs, resolves hanging masters,
and builds bridging weights. Refinement metrics and particle material regrouping
also run in kernels. Portable device block scans append new nodes in logical
order and keep particle order stable inside each material group, preserving
locality for subsequent interpolation and transfers. Only scalar capacity/status
counts and per-material launch bounds return to Python; no particle or topology arrays pass through NumPy during
refinement. Array-based node-map helpers and lazy snapshots remain available for
initialization, reference tests, inspection and output. Constraint workspaces are
bounded by the configured compact-node capacity, and only nodes touched by actual
constraints enter the penalty update list.
One-level grids omit the unused constraint-expansion buffer, and strong
constraints omit penalty-impulse storage. In 3D, parent split workspaces reserve
at most `max_particle_number // 8` entries (further limited by
`ParticleSplitBatch`), since each parent must fit with seven appended children;
grid-only refinement reserves no full particle split workspace.

Regression coverage is divided by the behavior being checked:

| Test | Coverage |
| --- | --- |
| [Multilevel invariants](../../tests/unit/mpm/test_adaptive_multilevel.py) | Mixed 0/1/2 levels; shape partition and affine reproduction; indicator filtering; migration and splitting; capacity errors and stable IDs; device topology/bridging parity against the host reference with bulk transfers forbidden; device material regrouping; traction conservation. |
| [Solver steps](../../tests/integration/mpm/test_adaptive_solver_steps.py) | 2D/3D UL/TL explicit USL/USF/MUSL; implicit COO/MatrixFree/HashTriplet; sparse flag on/off; particle splitting on/off; pressure smoothing; B-Bar/F-Bar; axisymmetry; one-level bridging; two-level particle traction through following physical steps. |
| [Contact steps](../../tests/integration/mpm/test_adaptive_contact_steps.py) | Multimaterial MPMContact/GeoContact and 2D DEMContact through two successive refinements, with sparse on/off, Cartesian/axisymmetric and UL/TL cases. |
| [Solver invariants](../../tests/unit/mpm/test_adaptive_solver_regressions.py) | Reference volume, material/contact history, pressure, independent hanging masters and COO assembly against a dense oracle. |
| [Penalty/output](../../tests/unit/mpm/test_adaptive_penalty_and_output.py) | Hanging/bridging penalties and multilevel leaf mesh output. |

Grid vector arguments follow `GEOTAICHI_REAL_DTYPE`, avoiding an implicit f32
conversion when particle fields use f64. Split eligibility is checked again at
each particle split interval, including after a previous empty pass. Softening
strain indicators use the same equivalent deviatoric strain as the constitutive
model. Particle traction splitting divides the parent's existing load area,
preserving total applied force and its deformation history across refinements.

These tests exercise supported features and representative combinations, not
every Cartesian product of settings or engineering convergence. GPU validation
and full constitutive-model benchmarks are separate from this CPU suite.

## Formulations and example selection

MPM is organized here by physical model, Lagrangian configuration, time integration, and contact formulation—not by internal software backend. The implementations share the same MPM balance laws and interpolation principles; their input APIs and supported options differ for engineering reasons. Use the configuration in the linked example rather than treating an implementation name as a different numerical method.

| Formulation | Concrete examples | Scope |
| --- | --- | --- |
| Explicit solid ULMPM/TLMPM | [Column collapse](../../examples/mpm/column_collapse/DPmaterial.py), [TL elastic bar](../../examples/mpm/ElasticBar/TLBar.py) | Solid dynamics and formulation-specific constitutive response |
| Implicit solid mechanics | [Column collapse](../../examples/mpm/column_collapse2D/DPmaterial2DImplicit.py), [finite-strain contact](../../examples/fempm/implicit_ipc_elastic_contact/implicit_ipc_elastic_contact.py), [Elastic bar](../../examples/mpm/ElasticBar/ImplicitBar.py) | Newton equilibrium; the finite-strain plastic examples use ULMPM |
| Semi-implicit incompressible flow | [Cavity](../../examples/mpm/IncompressibleFluid/lid_driven_cavity_2d/lid_driven_cavity_2d.py), [Wavemaker](../../examples/mpm/IncompressibleFluid/wavemaker_tank_3d/wavemaker_tank_3d.py) | MAC pressure projection and particle transport |
| Two-phase porous media | [Porous-column dam break](../../examples/mmpm/DamBreakPorousElastic2D/double_point_dam_break_porous_elastic.py), [U-tube](../../examples/mmpm/UTubeFlow2D/u_tube_flow_2d.py) | Solid/fluid field exchange and semi-implicit pressure solve |
| Soft-particle and cross-solver contact | [Rigid–soft drop](../../examples/mpdem/LevelSet/SoftRigid/rigid_soft_sphere_drop_box.py), [MPM–ABD impact](../../examples/mpdem/AffineBody/ABDImpactDP/direct_mpm_abd_impact.py) | Body-attached soft-particle grids or continuum contact; explicit level-set forces and implicit IPC are distinct contact formulations |

Material equations remain in the [shared constitutive theory](../physics_model/constitutive_model/README.md). Fluid and continuum-solid MPM–ABD configurations are compared in the [coupling route guide](../mpdem/README.md#mpm-affinebody-route-selection).

## Package layout

| Path | Responsibility |
| --- | --- |
| `generator/` | Regions, particle bodies, file input, and sampling |
| `elements/` | Background grids, shape functions, quadrature, and adaptivity |
| `structs/` | Taichi particle, grid, material, and boundary fields |
| `engines/` | Explicit, implicit, incompressible, and two-phase operators |
| `engines/SoftParticleEngine.py` | LSMPM/SDF-specific explicit stepping mixin |
| `ParticleScene.py` | Particle-coordinate input and body-grid state |
| `engines/FiniteStrainImplicitOperator.py`, `engines/ULFiniteStrainOperator.py` | Finite-strain state, constitutive response and HashTriplet assembly used by implicit MPM and coupled solvers |
| `engines/TLImplicitEngine.py` | Total-Lagrangian finite-strain implicit integration and assembly |
| `engines/ULIPCEngine.py`, `engines/TLIPCEngine.py`, `engines/IPCOperator.py` | IPC integration, contact assembly, friction and adjoints |
| `engines/ULStaticTwoPhaseEngine.py` | Static/dynamic displacement-pressure two-phase Newton integration |
| `MPMBase.py` | Common solver scheduling, callbacks, output and accepted-step bookkeeping |
| `sparse_grid/` | Block-sparse grid storage and compaction |
| `soft_particle/` | Explicit level-set soft-particle mechanics |
| `boundaries/` | Device boundary constraints |
| `mainMPM.py` | Public facade and backend selection |

Constitutive models are selected from `src/physics_model`. Their elastic,
plastic, and fluid equations are collected in the
[shared constitutive-model theory](../physics_model/constitutive_model/README.md).
Scalar penalty, DEM, and IPC contact laws are collected in the
[shared contact-model theory](../physics_model/contact_model/README.md).

Engine selection is automatic. Region/template input uses `SceneManager`;
`create_body()`, a `Body` passed to `add_body`, particle-coordinate material
arguments, or particle solver options select body-grid state. IPC, static
two-phase and TL implicit configurations select their matching operators.
Both input styles use the engines in `engines/` and the `MPMBase.Solver`
lifecycle.
Create body-grid input before allocating region/template materials or grids;
mixing already allocated state layouts is rejected.

Explicit UL/TL input uses the configured USL, USF, MUSL or Affine dispatch.
Implicit UL uses `ImplicitEngine`: the ordinary material path uses MatrixFree,
COO and HashTriplet, while finite-strain energy assembly uses its HashTriplet
operator. MatrixFree/COO are unsupported for the finite-strain material/state schema.

Finite-strain arrays and assembly methods are owned by
`mpm.enginer.particle_scene` (also the engine's `iterator`); coupled FEM/IGA
solvers consume this object directly. IPC engines retain their `mpm` and `ipc`
state handles for trajectory adjoints and coupled contact.
Set `src.mpm.config.DIM` before importing dimension-specialized particle operators.
The public `MPM` builder sets it before constructing those operators.

## MPM theory log

### 1. Model, configurations and balance laws

The solid problem is a continuum represented by moving material quadrature
points on a background grid. Mass belongs to particles; grid fields are
reconstructed during transfers. Cauchy stress is tension-positive. A prescribed
traction acts on the current boundary with its outward normal. Reference and
current volumes must not be interchanged. Constitutive history is part of the
accepted material state.

```math
\frac{D\rho}{Dt}+\rho\nabla\cdot\boldsymbol v=0 \tag{MPM-1}
```

Here $`\rho`$ is current mass density, $`\boldsymbol v`$ material velocity, $`t`$ physical time and $`D/Dt=\partial_t+\boldsymbol v\cdot\nabla`$ the material derivative.

```math
\rho\frac{D\boldsymbol v}{Dt}=\nabla\cdot\boldsymbol\sigma+\rho\boldsymbol b \tag{MPM-2}
```

Here $`\boldsymbol\sigma`$ is Cauchy stress (force/area) and $`\boldsymbol b`$ body acceleration. Equation (MPM-2) is the current-configuration momentum balance.

```math
\dot{\boldsymbol F}=\boldsymbol L\boldsymbol F \tag{MPM-3}
```

Here $`\boldsymbol F=\partial\boldsymbol x/\partial\boldsymbol X`$ is the deformation gradient from reference coordinate $`\boldsymbol X`$ to current position $`\boldsymbol x`$, and $`\boldsymbol L=\nabla\boldsymbol v`$ is the velocity gradient (inverse time).

```math
\boldsymbol P=J\boldsymbol\sigma\boldsymbol F^{-T}\quad(J>0) \tag{MPM-4}
```

Here $`\boldsymbol P`$ is first Piola stress (force/reference area), $`J`$ the local volume ratio and $`\boldsymbol F^{-T}`$ the inverse transpose. Positive determinant is the admissibility condition for the material map.

```math
\boldsymbol\sigma\boldsymbol n=\overline{\boldsymbol t}\quad\text{on }\Gamma_t \tag{MPM-5}
```

Here $`\boldsymbol n`$ is the outward normal, $`\overline{\boldsymbol t}`$ prescribed traction and $`\Gamma_t`$ the traction boundary. Velocity/displacement is instead prescribed on the complementary essential boundary. Initial position, velocity and material history complete the evolution problem.

A hyperelastic closure obtains stress from stored energy; an incremental
plastic closure also solves its yield, flow and hardening relations. The
[shared constitutive theory](../physics_model/constitutive_model/README.md)
defines these measures and updates. The same material response must be used
in force, tangent and accepted history; changing a solver does not change the
constitutive law.

Multiplying (MPM-2) by an admissible test velocity and integrating the stress
divergence by parts yields (MPM-6). The surface term becomes prescribed
traction through (MPM-5); the test velocity vanishes on essential boundaries.

```math
\int_{\Omega_t}\rho\boldsymbol w\cdot\boldsymbol a\,\mathrm dV=\int_{\Omega_t}\rho\boldsymbol w\cdot\boldsymbol b\,\mathrm dV+\int_{\Gamma_t}\boldsymbol w\cdot\overline{\boldsymbol t}\,\mathrm dA-\int_{\Omega_t}\nabla\boldsymbol w:\boldsymbol\sigma\,\mathrm dV \tag{MPM-6}
```

Here $`\Omega_t`$ is the current body, $`\boldsymbol w`$ test velocity, $`\boldsymbol a=D\boldsymbol v/Dt`$ acceleration, and $`\mathrm dV,\mathrm dA`$ current volume/area measures. The negative internal-force sign follows from integration by parts.

### 2. Spatial discretization and transfer

#### 2.1 Particle quadrature and background basis

Replace the integrals in (MPM-6) by material-point quadrature, then insert the
grid expansion of test velocity. This gives the mass and force equations below.
A particle label is $`p`$; a grid-node label is $`i`$. Time levels use superscripts
$`n,n+1`$, so they are distinct from particle and phase indices.

```math
\int_{\Omega_t}q\,\mathrm dV\approx\sum_pV_pq_p \tag{MPM-7}
```

Here $`q`$ is an integrand, $`V_p`$ current particle quadrature volume and $`q_p`$ its particle value. Particle mass $`m_p=\rho_pV_p`$ is conserved unless an explicitly modeled source changes it.

```math
N_{pi}=N_i(\boldsymbol x_p) \tag{MPM-8}
```

Here $`N_i`$ is a grid basis function and $`\boldsymbol x_p`$ the current particle position. $`N_{pi}`$ is a dimensionless particle-to-node interpolation weight.

```math
\boldsymbol G_{pi}=\nabla N_i(\boldsymbol x_p) \tag{MPM-9}
```

Here $`\boldsymbol G_{pi}`$ is the current-configuration basis gradient (inverse length). TL interpolation instead evaluates the corresponding reference gradient at the particle reference position.

```math
N_i(\boldsymbol x)=\prod_{k=1}^{d}S\!\left(\frac{x_k-x_{i,k}}{h_k}\right) \tag{MPM-10}
```

Here $`d`$ is dimension, $`h_k`$ grid spacing, $`x_{i,k}`$ node coordinate and $`S`$ a one-dimensional shape. This tensor product is differentiated to obtain (MPM-9).

```math
G_{pi,k}=h_k^{-1}S^{\prime}(q_k)\prod_{j\ne k}S(q_j) \tag{BAS-1}
```

Here $`q_k=(x_{p,k}-x_{i,k})/h_k`$, $`k,j`$ coordinate directions and $`S`$ the selected one-dimensional basis. Differentiate the tensor product (MPM-10) by the spatial chain rule to obtain this component gradient.

Choose the one-dimensional shape before building its tensor-product gradient. Linear and spline choices evaluate points; GIMP instead averages over a finite particle domain. Smoothed linear interpolation averages only its gradient, so it is a distinct discrete choice.

```math
S_{\mathrm{linear}}(q)=\max(1-|q|,0) \tag{MPM-11}
```

Here $`q`$ is dimensionless signed distance to a node. The support extends one grid spacing in each direction.

```math
S_2(q)=\begin{cases}\tfrac34-q^2,&|q|<\tfrac12,\\\tfrac12(\tfrac32-|q|)^2,&\tfrac12\leq|q|<\tfrac32,\\0,&\text{otherwise},\end{cases} \tag{MPM-13}
```

Here $`S_2`$ is the interior quadratic B-spline shape and $`q`$ is as in (MPM-11). Boundary-corrected spline branches must be used where this interior support is truncated.

```math
S_3(q)=\begin{cases}\tfrac12|q|^3-q^2+\tfrac23,&|q|<1,\\\tfrac16(2-|q|)^3,&1\leq|q|<2,\\0,&\text{otherwise},\end{cases} \tag{MPM-14}
```

Here $`S_3`$ is the interior cubic B-spline shape; $`q`$ has the same dimensionless meaning. The smoothness and support differ from the linear and GIMP choices.

```math
\overline N_{pi}=V_p^{-1}\int_{\Omega_p}N_i\,dV \tag{BAS-2}
```

Here $`\Omega_p`$ is the finite particle domain, $`V_p`$ its volume and $`\overline N_{pi}`$ domain-averaged GIMP value. Tensor-product intervals reduce this to (MPM-12).

```math
\overline N_i(x_p)=\frac{1}{2\ell_p}\int_{x_p-\ell_p}^{x_p+\ell_p}N_i(x)\,\mathrm dx,\qquad\ell_p>0 \tag{MPM-12}
```

Here $`\ell_p`$ is particle-domain half length and $`\overline N_i`$ the one-dimensional GIMP average of the linear basis. The spatial derivative follows by differentiating the integral endpoints; tensor products give the multidimensional shape.

```math
\overline{\boldsymbol G}_{pi}=V_p^{-1}\int_{\Omega_p}\nabla N_i\,dV \tag{BAS-3}
```

Here $`\overline{\boldsymbol G}_{pi}`$ is the matching averaged gradient. The smoothed-linear option retains point-evaluated $`N_i(\boldsymbol x_p)`$ but uses this averaged gradient; it is not identical to GIMP averaging of both.

A reproducing/MLS basis solves a local weighted polynomial fit. Form its moment matrix, evaluate the fit at the particle, and differentiate that same reconstruction for force gradients. Partition of unity and linear completeness are the transfer invariants to retain on any selected support.

```math
\mathcal M_p=\sum_iw_{pi}\boldsymbol p(\boldsymbol x_i)\boldsymbol p(\boldsymbol x_i)^T \tag{BAS-4}
```

Here $`\boldsymbol p`$ is a polynomial basis vector, $`w_{pi}`$ compact reconstruction weights and $`\mathcal M_p`$ their moment matrix. The symbol is distinct from physical mass.

```math
\Phi_{pi}=\boldsymbol p(\boldsymbol x_p)^T\mathcal M_p^{-1}w_{pi}\boldsymbol p(\boldsymbol x_i) \tag{BAS-5}
```

Here $`\Phi_{pi}`$ is the reproducing/MLS shape on a full-rank support. Solving the weighted polynomial normal equations and evaluating the fit at the particle gives this basis; its derivative must include moment-matrix dependence.

```math
\sum_iN_{pi}=1 \tag{MPM-15}
```

Here the sum covers the complete active interpolation support of particle $`p`$. This partition-of-unity identity is needed to reproduce constant fields.

```math
\sum_iN_{pi}\boldsymbol x_i=\boldsymbol x_p \tag{MPM-16}
```

Here $`\boldsymbol x_i`$ are grid positions. Linear completeness, together with consistent gradients, is required for affine-field reproduction. A cutoff that removes interpolation support can destroy these identities.

```math
\sum_i\boldsymbol G_{pi}=\boldsymbol0 \tag{BAS-6}
```

Here $`\boldsymbol G_{pi}`$ are gradients over the complete particle support. Differentiate partition of unity to derive this identity; it makes a constant stress produce no spurious interior resultant.

#### 2.2 Weak-form force assembly and particle–grid transfer

Insert the selected basis into the test field of (MPM-6) and replace continuum integrals by (MPM-7). The acceleration term gives lumped mass; integration-by-parts signs fix the internal and external force terms.

```math
m_i=\sum_pN_{pi}m_p \tag{MPM-17}
```

Here $`m_i`$ is lumped grid mass and $`m_p`$ particle mass. Summing this equation over nodes and using (MPM-15) proves mass conservation of transfer.

```math
\boldsymbol f_i^{\mathrm{int}}=-\sum_pV_p\boldsymbol\sigma_p\boldsymbol G_{pi} \tag{MPM-18}
```

Here $`\boldsymbol f_i^\mathrm{int}`$ is the grid internal force; $`V_p,\boldsymbol\sigma_p,\boldsymbol G_{pi}`$ are current particle volume, Cauchy stress and basis gradient. This is the discrete stress term of (MPM-6).

```math
\boldsymbol f_i^{\mathrm{ext}}=\sum_pN_{pi}m_p\boldsymbol b_p+\sum_aN_i(\boldsymbol x_a)A_a\overline{\boldsymbol t}_a \tag{MPM-19}
```

Here $`a`$ indexes traction quadrature samples, $`A_a`$ their current area weights and $`\boldsymbol x_a`$ their positions. Both terms have force units; a nodal force is not a pressure without an area measure.

Affine transfer enriches a particle's translational velocity by a local linear
field. Setting that affine matrix to zero recovers ordinary momentum transfer.

```math
m_i\boldsymbol v_i^0=\sum_pN_{pi}m_p\left[\boldsymbol v_p+\boldsymbol C_p(\boldsymbol x_i-\boldsymbol x_p)\right] \tag{MPM-20}
```

Here $`\boldsymbol v_i^0`$ is the normalized grid velocity before the force update, $`\boldsymbol v_p`$ particle velocity and $`\boldsymbol C_p`$ its affine velocity matrix (inverse time). A positive-mass interpolation node must be normalized consistently even when excluded from force acceleration.

After a grid force/constraint update, interpolation gives PIC velocity while the saved normalized grid increment gives FLIP. Their blend updates particle velocity; the position update uses the stated advective stage in the time-discrete equations below.

```math
\boldsymbol v_p^{PIC}=\sum_iN_{pi}\boldsymbol v_i^{n+1} \tag{TR-1}
```

Here $`\boldsymbol v_p^{PIC}`$ is interpolated updated grid velocity, with $`N_{pi}`$ the same transfer weights as mass deposition.

```math
\boldsymbol v_p^{FLIP}=\boldsymbol v_p^n+\Delta t\sum_iN_{pi}\boldsymbol a_i \tag{TR-2}
```

Here $`\boldsymbol a_i`$ is the force-stage grid acceleration. For a more general constrained update, use the actual normalized grid velocity difference in (MPM-24), so boundary impulses are retained.
Native explicit Normal/Lightweight single-phase transfers save the normalized
P2G velocity and use the final grid velocity difference for FLIP, including
prescribed-velocity and contact impulses. The grid scratch field is rebuilt at
each transfer and is not restart history. `alphaPIC` can still change after
setup. Pure APIC (`Affine`, `alphaPIC=1`) uses its existing affine reconstruction.


```math
\boldsymbol v_p^{n+1}=(1-\alpha_{\mathrm{PIC}})\left[\boldsymbol v_p^n+\sum_iN_{pi}(\boldsymbol v_i^{n+1}-\boldsymbol v_i^0)\right]+\alpha_{\mathrm{PIC}}\sum_iN_{pi}\boldsymbol v_i^{n+1} \tag{MPM-24}
```

Here $`\alpha_\mathrm{PIC}\in[0,1]`$ blends incremental FLIP with PIC. $`\boldsymbol v_i^0`$ is the saved normalized velocity from (MPM-20), not momentum or an already overwritten increment.

For affine reconstruction, compute support moment and velocity–position moment using the same geometry. Solving the moment fit gives the affine matrix. The centered form is equivalent only when the weighted offset vanishes; the strain gradient is its own basis-gradient interpolation.

```math
\boldsymbol D_p=\sum_iN_{pi}\boldsymbol r_{pi}\boldsymbol r_{pi}^T \tag{MPM-21}
```

Here $`\boldsymbol r_{pi}=\boldsymbol x_i-\boldsymbol x_p`$ is the node offset and $`\boldsymbol D_p`$ the particle support second moment (length squared) and $`\boldsymbol r_{pi}`$ a node offset evaluated at the transfer position. TL affine transfer uses its reference reconstruction rather than an inconsistent current offset.

```math
\boldsymbol B_p=\sum_iN_{pi}\boldsymbol v_i^{n+1}\boldsymbol r_{pi}^T \tag{MPM-22}
```

Here $`\boldsymbol B_p`$ is the velocity-position moment and $`\boldsymbol v_i^{n+1}`$ the final grid velocity. Its offsets and weights must be those of (MPM-21).

```math
\boldsymbol B_p^c=\sum_iN_{pi}(\boldsymbol v_i^{n+1}-\boldsymbol v_p^{PIC})\boldsymbol r_{pi}^T \tag{TR-3}
```

Here $`\boldsymbol B_p^c`$ is the centered affine moment. Linear completeness gives zero weighted offset, so it equals the uncentered (MPM-22) on complete support; cutoff/truncated supports need their actual reconstruction policy.

```math
\boldsymbol C_p=\boldsymbol B_p\boldsymbol D_p^{-1} \tag{MPM-23}
```

Here $`\boldsymbol C_p`$ reconstructs the affine field from (MPM-21)–(MPM-22), on a support where the inverse is well defined. The implemented regularization/pseudoinverse policy controls a degenerate support.

```math
\boldsymbol L_p=\sum_i\boldsymbol v_i\boldsymbol G_{pi}^T \tag{MPM-25}
```

Here $`\boldsymbol L_p`$ is the interpolated velocity gradient, with the grid time/stage chosen by USL, USF, MUSL or Affine integration. It is distinct from the moment-fit matrix (MPM-23) on general supports.

#### 2.3 Reference and axisymmetric spaces

TL quadrature applies the same weak-form argument in reference coordinates.
It freezes the reference basis and uses Piola stress from (MPM-4):

```math
\boldsymbol f_{i,0}^{\mathrm{int}}=-\sum_pV_{p0}\boldsymbol P_p\nabla_0N_{pi} \tag{MPM-26}
```

Here $`V_{p0}`$ is reference particle volume and $`\nabla_0N_{pi}`$ its reference basis gradient. Reference mass is assembled once; current Cauchy stress/current volume cannot be substituted into this expression without the pullback (MPM-4).

In no-swirl axisymmetry the volume measure is per radian. Insert the meridional/hoop velocity gradient into weak internal work to obtain radial and axial forces; a radial displacement also changes hoop stretch.

```math
\mathrm dV=r\,\mathrm dr\,\mathrm dz \tag{MPM-27}
```

Here $`r>0`$ is distance from the symmetry axis, $`z`$ the axial coordinate and $`\mathrm dV`$ volume per radian in no-swirl axisymmetry. Multiply integrated mass, energy and force by $`2\pi`$ for full-revolution totals, not stress or velocity.

```math
\boldsymbol L=\begin{bmatrix}\partial_rv_r&\partial_zv_r&0\\\partial_rv_z&\partial_zv_z&0\\0&0&v_r/r\end{bmatrix} \tag{MPM-28}
```

Here the matrix order is radial, axial, circumferential. $`v_r,v_z`$ are meridional velocities and $`v_r/r`$ is the hoop strain rate, retained in the three-dimensional constitutive update.

```math
f_{i,r}^{\mathrm{int}}=-\sum_pV_p\left(\sigma_{rr,p}N_{i,r,p}+\sigma_{rz,p}N_{i,z,p}+\sigma_{\theta\theta,p}N_{pi}/r_p\right) \tag{MPM-29}
```

Here $`f_{i,r}^\mathrm{int}`$ is radial force per radian, $`N_{i,r,p},N_{i,z,p}`$ basis derivatives, and $`\sigma_{\theta\theta}`$ hoop stress. This follows by inserting (MPM-28) into internal virtual work with measure (MPM-27); the axial force uses its radial/axial stress-gradient terms without a hoop test-velocity term.

```math
f_{i,z}^{int}=-\sum_pV_p(\sigma_{zr,p}N_{i,r,p}+\sigma_{zz,p}N_{i,z,p}) \tag{AXI-1}
```

Here $`V_p`$ is per-radian particle volume and $`\sigma_{zr},\sigma_{zz}`$ meridional Cauchy components. Insert an axial test velocity into (MPM-6) with axisymmetric measure to obtain this counterpart of (MPM-29).

```math
f_{\theta\theta}=1+u_r/r_n \tag{AXI-2}
```

Here $`f_{\theta\theta}`$ incremental hoop stretch, $`u_r`$ trial radial displacement and $`r_n>0`$ accepted radius. It is the current/accepted radius ratio, multiplying the accepted total hoop stretch in (MPM-40).

#### 2.4 Sparse supports and hanging-node constraints

Identify the represented support before eliminating dependent nodes. Substitute the slave relation into field interpolation, then into virtual work; differentiating the reduced residual gives the constrained tangent. The same map must act in transfer, forces and matrix-free products.

```math
\mathcal A=\bigcup_p\{i:N_{pi}\ne0\} \tag{ADAPT-4}
```

Here $`\mathcal A`$ is the sparse active-support node set. Allocation must cover full represented support; sparse indexing does not change physical interpolation.

```math
\boldsymbol u_s=\sum_mC_{sm}\boldsymbol u_m \tag{MPM-30}
```

Here $`s`$ labels a hanging/slave node, $`m`$ an independent/master node, $`C_{sm}`$ a hanging-node constraint coefficient and $`\boldsymbol u`$ a nodal field. These node labels are unrelated to the solid/fluid phase labels used later.

```math
N_m^{\mathrm{eff}}=N_m+\sum_sN_sC_{sm} \tag{MPM-31}
```

Here $`N_m^\mathrm{eff}`$ is the constrained basis on independent nodes. Substituting (MPM-30) into the interpolated field gives this expression; its derivative must also be used in forces and tangents.

```math
\boldsymbol u=P\widehat{\boldsymbol u} \tag{ADAPT-1}
```

Here $`\widehat{\boldsymbol u}`$ contains independent adaptive-grid unknowns and $`P`$ the full constraint/prolongation map, including hanging nodes.

```math
\widehat{\boldsymbol R}=P^T\boldsymbol R \tag{ADAPT-2}
```

Here $`\widehat{\boldsymbol R}`$ is residual on independent unknowns. Substitution of the constrained test displacement into virtual work gives this transpose reduction.

```math
\widehat K=P^TKP \tag{ADAPT-3}
```

Here $`K`$ full tangent and $`\widehat K`$ its constrained operator. Differentiate the reduced residual with fixed constraints to obtain this product; use it for assembled and matrix-free actions alike.

Adaptive refinement changes the support geometry, not the balance law.
Particle splitting must preserve summed child mass, volume-weighted state and
applied resultant load. Compact/sparse node IDs are storage indices; they do
not change the physical coordinates in (MPM-10), (MPM-16) or (MPM-21).

### 3. Solid time integration and nonlinear equilibrium

#### 3.1 Explicit UL and TL steps

Evaluate the weak-form forces at the selected stress stage and add any selected local damping. Dividing by supported mass gives acceleration; the explicit velocity update then determines particle advection and deformation.

```math
f_{i,k}^{damp}=-\zeta|f_{i,k}|\operatorname{sgn}(v_{i,k})\quad(v_{i,k}f_{i,k}>0) \tag{DAMP-1}
```

Here $`i,k`$ label node/component, $`f_{i,k}`$ current force, $`v_{i,k}`$ its velocity and $`\zeta`$ selected local damping coefficient. This additional component force is zero outside the branch; it modifies the numerical force update, not the constitutive stress.

```math
\boldsymbol a_i=\frac{\boldsymbol f_i^{\mathrm{ext}}+\boldsymbol f_i^{\mathrm{int}}}{m_i},\qquad m_i>m_{\mathrm{cut}} \tag{MPM-32}
```

Here $`\boldsymbol a_i`$ is grid acceleration and $`m_\mathrm{cut}`$ the force-solve mass threshold. Resetting all positive deposits and retaining valid interpolation support are separate from selecting this force-solve set.

```math
\boldsymbol v_i^{n+1}=\boldsymbol v_i^0+\Delta t\,\boldsymbol a_i \tag{MPM-33}
```

Here $`\Delta t`$ is the physical timestep and $`\boldsymbol v_i^0`$ the pre-force velocity from (MPM-20). Apply prescribed kinematic boundaries at the algorithm's stated stages.

```math
\boldsymbol x_p^{n+1}=\boldsymbol x_p^n+\Delta t\sum_iN_{pi}\boldsymbol v_i^{n+1} \tag{MPM-34}
```

Here $`\boldsymbol x_p^{n+1}`$ is the advanced particle position. Particle velocity is separately updated by (MPM-24); PIC position advection and a FLIP velocity are not the same update.

```math
\boldsymbol F_p^{n+1}\approx(\boldsymbol I+\Delta t\boldsymbol L_p)\boldsymbol F_p^n \tag{MPM-35}
```

Here $`\boldsymbol I`$ is the identity and $`\boldsymbol L_p`$ the selected stage gradient from (MPM-25). This is forward integration of (MPM-3); the material update determines its associated volume and internal-history update.

```math
V_p^{n+1}=V_p^n\det(\boldsymbol I+\Delta t\boldsymbol L_p) \tag{TR-4}
```

Here $`V_p`$ current particle volume and $`\boldsymbol L_p`$ selected explicit velocity gradient. Taking determinants of the finite-strain map update and conserving particle mass gives this volume relation. Rate/infinitesimal material branches retain their own stated volume approximation.

```math
(\boldsymbol\sigma_p^{n+1},\boldsymbol\alpha_p^{n+1})=\mathcal C(\boldsymbol\sigma_p^n,\boldsymbol L_p,\boldsymbol\alpha_p^n,\Delta t) \tag{MPM-36}
```

Here $`\mathcal C`$ is the chosen objective constitutive integration and $`\boldsymbol\alpha_p`$ its internal history. For finite-strain models it also uses the deformation map (MPM-35); an infinitesimal update must not be relabeled as a finite-strain energy law.

USF evaluates the velocity gradient (MPM-25) and material update (MPM-36)
from the initial constrained grid velocity before force assembly. USL first advances the grid/particles and then updates stress.
MUSL additionally remaps the new particle velocity before evaluating its stress
gradient. Affine integration updates stress from final grid velocities before
particle motion so that the fitted transfer matrix uses the same geometry.
These are different temporal orderings of the same discrete balance.

#### 3.2 Implicit displacement problem

The displacement unknown induces either the multiplicative UL trial map or the additive TL trial map. Hold its interpolation and accepted constitutive history fixed during each attempted step.

```math
\boldsymbol F_p(\boldsymbol u)=\left(\boldsymbol I+\sum_i\boldsymbol u_i\boldsymbol G_{pi}^T\right)\boldsymbol F_p^n \tag{MPM-40}
```

Here $`\boldsymbol u_i`$ are trial grid increments and $`\boldsymbol F_p^n`$ the accepted deformation gradient. UL support and gradients are frozen during the trial solve; axisymmetry adds the radial-increment-over-radius hoop component.

```math
\boldsymbol F_p(\boldsymbol u)=\boldsymbol F_p^n+\sum_i\boldsymbol u_i(\nabla_0N_{pi})^T \tag{MPM-41}
```

Here reference gradients are fixed and $`\boldsymbol F_p^n`$ already contains the accepted total deformation. This is the TL trial map, distinct from the multiplicative UL increment (MPM-40).

The finite-strain Newmark family below includes an additional coefficient
$`\alpha_N`$. Setting it to one half recovers the ordinary two-parameter
Newmark relations. The predictor and acceleration are written in displacement
increments measured from the accepted grid configuration.

```math
\widetilde{\boldsymbol u}=\Delta t\boldsymbol v^n+\alpha_N(1-2\beta_N)\Delta t^2\boldsymbol a^n \tag{MPM-37}
```

Here $`\widetilde{\boldsymbol u}`$ is the displacement predictor and $`\alpha_N,\beta_N>0`$ Newmark-family parameters. Superscript $`n`$ denotes accepted velocity/acceleration.

```math
\boldsymbol a^{n+1}=\frac{\boldsymbol u-\widetilde{\boldsymbol u}}{2\alpha_N\beta_N\Delta t^2} \tag{MPM-38}
```

Here $`\boldsymbol u`$ is the trial displacement increment. For $`\alpha_N=1/2`$, the denominator becomes $`\beta_N\Delta t^2`$.

```math
\boldsymbol v^{n+1}=\boldsymbol v^n+\Delta t\left[(1-\gamma_N)\boldsymbol a^n+\gamma_N\boldsymbol a^{n+1}\right] \tag{MPM-39}
```

Here $`\gamma_N`$ is the velocity-update coefficient and $`\boldsymbol a^{n+1}`$ comes from (MPM-38). A displacement solve therefore fixes both velocity and acceleration once it converges.

For a conservative material response, substitute (MPM-38) and the appropriate
trial map into inertia plus stored energy minus external work. Differentiating
that incremental potential gives the equilibrium residual and tangent.

```math
\Pi(\boldsymbol u)=\frac12\sum_i\frac{m_i}{2\alpha_N\beta_N\Delta t^2}\|\boldsymbol u_i-\widetilde{\boldsymbol u}_i\|^2+\sum_pV_{p0}\Psi_p(\boldsymbol F_p(\boldsymbol u))-\boldsymbol f_{\mathrm{ext}}^T\boldsymbol u \tag{MPM-42}
```

Here $`\Psi_p`$ is stored/incremental material energy per reference volume and $`\boldsymbol f_\mathrm{ext}`$ a dead external load vector. A lagged plastic incremental potential holds its designated history fixed during an inner solve. Extra damping/contact terms must use their own consistent residuals.

```math
\boldsymbol R=\boldsymbol f_{\mathrm{ext}}+\boldsymbol f_{\mathrm{int}}-\boldsymbol M\boldsymbol a^{n+1} \tag{MPM-43}
```

Here $`\boldsymbol R`$ is force imbalance and $`\boldsymbol M`$ lumped mass. In the conservative case it is $`-\nabla\Pi`$; quasi-static equilibrium omits inertia.

Linearize this physical force imbalance in displacement. The ordinary material tangent below shows the strain–displacement contraction and inertia; finite-strain geometry follows the selected trial/stress map. Solve the correction and restrict its update by material/contact feasibility.

```math
K_{ij}=\sum_pV_pB_{pi}^T\mathbb C_p^{alg}B_{pj}+\frac{m_i}{\beta_N\Delta t^2}\delta_{ij}\boldsymbol I \tag{IMP-1}
```

Here $`B_{pi}`$ is the strain–displacement operator, $`\mathbb C_p^{alg}`$ its algorithmic stress tangent and $`\delta_{ij}`$ Kronecker identity. This is the ordinary small-strain/material part with conventional Newmark inertia; finite-strain stress linearization additionally includes its required geometric terms.

```math
\boldsymbol K^{(k)}\Delta\boldsymbol u^{(k)}=\boldsymbol R^{(k)} \tag{MPM-44}
```

Here $`\boldsymbol K=-\partial\boldsymbol R/\partial\boldsymbol u`$ is the force-imbalance tangent, $`k`$ a Newton iteration and $`\Delta\boldsymbol u^{(k)}`$ its correction. The tangent includes the constitutive/geometric terms implied by the chosen stress measure and the inertial coefficient from (MPM-38). Matrix-free, COO and HashTriplet must represent their stated tangent, not different balance laws.

```math
\boldsymbol u^{(k+1)}=\boldsymbol u^{(k)}+\eta\Delta\boldsymbol u^{(k)},\qquad0<\eta\leq1 \tag{MPM-45}
```

Here $`\eta`$ is a line-search length. Material CCD restricts it to keep every determinant in (MPM-40) or (MPM-41) positive. Accepted plastic history is committed only after the physical convergence and feasibility checks.

For a conservative inner potential, a selected local spectral projection changes the search matrix and Armijo tests the actual potential. Neither operation changes the physical residual.

```math
H_p^+=Q_p\operatorname{diag}(\max(\lambda_{p,a},0))Q_p^T \tag{IMP-2}
```

Here $`H_p=Q_p\operatorname{diag}(\lambda_{p,a})Q_p^T`$ is a symmetric local Hessian eigendecomposition. Clamping eigenvalues defines the PSD search operator, leaving the physical gradient unchanged.

```math
\Pi(\boldsymbol u+\eta\Delta\boldsymbol u)\leq\Pi(\boldsymbol u)+c\eta\nabla\Pi(\boldsymbol u)^T\Delta\boldsymbol u \tag{IMP-3}
```

Here $`0<c<1`$ is Armijo factor, $`\eta`$ feasible step length and $`\Pi`$ the actual conservative/frozen inner potential. This energy test is not the merit function for a non-potential physical residual.

A PSD-projected local Hessian is a search matrix, not the exact constitutive
Hessian. For nonassociated plasticity or fully implicit velocity-dependent
friction, use the physical residual and its generally nonsymmetric Jacobian;
a scalar potential is not implied by (MPM-43). Those residuals use residual-merit
acceptance rather than an unjustified energy-decrease claim.

#### 3.3 Volumetric projection and state regularization

B-bar replaces the volumetric part of strain evaluation. Average the basis gradient over the projection cell, interpolate its volume rate, and insert that rate in the modified gradient. Apply the same split to virtual work to obtain the compatible strain–displacement operator.

```math
\overline{\boldsymbol G}_{pi}=V_c^{-1}\int_{\Omega_c}\nabla N_i\,dV \tag{VOL-1}
```

Here $`\Omega_c,V_c`$ are the projection cell/domain and its volume. This cell-averaged gradient defines the volumetric part used by B-bar.

```math
\overline\ell_p=\sum_i\boldsymbol v_i\cdot\overline{\boldsymbol G}_{pi} \tag{VOL-2}
```

Here $`\overline\ell_p`$ is the projected volume rate used in (MPM-46); $`\boldsymbol v_i`$ is the selected grid velocity stage.

```math
\boldsymbol L_p^{B}=\boldsymbol L_p+\frac{\overline\ell_p-\operatorname{tr}\boldsymbol L_p}{d}\boldsymbol I \tag{MPM-46}
```

Here $`\overline\ell_p`$ is the cell-projected volumetric velocity rate, $`d`$ spatial dimension and $`\boldsymbol L_p`$ the unmodified gradient. Its deviatoric part is unchanged.

```math
B_{pi}^{B}=\operatorname{dev}B_{pi}+d^{-1}\boldsymbol m\overline{\boldsymbol G}_{pi}^{T} \tag{VOL-3}
```

Here $`B_{pi}`$ is the Voigt strain–displacement operator, $`\boldsymbol m`$ the selector of normal strain components and $`d`$ dimension. Substitute the deviatoric/volumetric split into virtual work to obtain this compatible B-bar operator.

Native explicit ULMPM uses the cumulative-history F-bar projection of
[Zhao, Jiang and Choo](https://arxiv.org/abs/2209.02466) for both solids and
single-phase fluids, in Normal and Lightweight execution. Let
$`j_p=\det(\boldsymbol I+\Delta t\boldsymbol L_p)`$ and
$`J_p^*=\bar J_p^n j_p`$. Project with the old physical particle volumes:

```math
\overline J_i=\frac{\sum_pN_{pi}V_p^n J_p^*}{\sum_pN_{pi}V_p^n} \tag{MPM-47}
```

Every positive projection weight and volume participates, independently of
the grid mass cutoff. Interpolation is normalized by the supported weight sum.

```math
\bar J_p^{n+1}=\eta_F\frac{\sum_iN_{pi}\overline J_i}{\sum_iN_{pi}}+(1-\eta_F)J_p^* \tag{MPM-48}
```

Here $`\eta_F=\mathtt{fbar\_fraction}`$ is finite and in $`[0,1]`$;
the default is 1 (full Zhao projection). This projects cumulative volume
history, rather than averaging only the current increment.

```math
\Delta\overline{\boldsymbol F}_p=\lambda_p(\boldsymbol I+\Delta t\boldsymbol L_p),\qquad
\lambda_p=\left(\frac{\bar J_p^{n+1}}{J_p^*}\right)^{1/d} \tag{MPM-49}
```

The assumed determinant satisfies
$`\det(\Delta\overline{\boldsymbol F}_p)\bar J_p^n=\bar J_p^{n+1}`$.
Use $`d=3`$ for axisymmetric gradients (including hoop stretch).

```math
\overline{\boldsymbol L}_p=\boldsymbol L_p+(\lambda_p-1)(\boldsymbol L_p+\boldsymbol I/\Delta t) \tag{VOL-4}
```

The material receives this corrected gradient, including its deformation
history update, exactly once. Physical particle volume instead uses
$`V_p^{n+1}=V_p^n j_p`$; fluid density uses $`\rho_p^{n+1}=\rho_p^n/j_p`$.
The assumed history is stored independently as `fbar_volume_change` ($`\bar J-1`$),
projecting this small quantity and rationalizing $`\lambda-1`$ to reduce
cancellation near unity. Nonpositive/nonfinite Jacobians or volumes fail the
step; no Jacobian or pressure clamp is applied. Explicit failure stops the run;
it does not roll back all particles.

Stress smoothing is a separate projection. Extract spherical stress, mass-average it at nodes, interpolate it back and replace only the spherical part. A full tensor smoother uses its own volume-weighted operator.

```math
p_p^\sigma=\operatorname{tr}\boldsymbol\sigma_p/d \tag{VOL-5}
```

Here $`p_p^\sigma`$ is tension-positive spherical stress, distinct from compression-positive pore pressure.

```math
p_i^\sigma=\frac{\sum_pN_{pi}m_pp_p^\sigma}{\sum_pN_{pi}m_p} \tag{VOL-6}
```

Here $`p_i^\sigma`$ is mass-weighted spherical-stress projection on positive-mass nodes.

```math
\boldsymbol\sigma_p^{sm}=\operatorname{dev}\boldsymbol\sigma_p+\left(\sum_iN_{pi}p_i^\sigma\right)\boldsymbol I \tag{VOL-7}
```

Here $`\boldsymbol\sigma_p^{sm}`$ replaces only the spherical stress by its grid-projected interpolation, retaining the original deviator.

```math
\overline{\boldsymbol\sigma}_g=\frac{\sum_pW_{gp}V_p\boldsymbol\sigma_p}{\sum_pW_{gp}V_p} \tag{VOL-8}
```

Here $`W_{gp}`$ are volume-smoothing weights and $`g`$ a smoothing location. This full-tensor smoother is different from spherical-only projection and requires positive supported volume.

Pressure smoothing changes only spherical stress after a mass/volume-weighted
projection; it must not overwrite deviatoric stress or constitutive history.

`Displacement F-Bar Method` is now an input alias for `F-Bar Method`, for both
solids and fluids. The former lower-order trace and force-pressure double
projection has been retired; the alias no longer reproduces that algorithm.
`pressure_smoothing` remains a separate opt-in operation.

F-bar fluid pressure passes the finite assumed-volume increment
$`\det(\boldsymbol I+\Delta t\overline{\boldsymbol L})-1`$ to the material's existing
`thermodynamic_pressure` relation. Using $`\Delta t\operatorname{tr}\overline{\boldsymbol L}`$
instead is inconsistent with the assumed map at finite increments and can
accumulate severe pressure errors with stiff fluids. Physical density continues
to use the raw map. This retains the native density-scaled EOS; it does not
select the constant-bulk logarithmic EOS used by the independent paper benchmark.

Newtonian artificial viscosity remains the material's existing implementation. `cL`, `cQ`, and `ElementLength` retain their units and behavior;
artificial pressure contributes to force stress, not EOS pressure history.
The linear coefficient has velocity units (multiply a dimensionless paper
coefficient by sound speed before passing it as `cL`). Unifying F-bar does not
replace the native EOS with a different paper's constitutive law.

Particle splitting copies the assumed history, and F-bar checkpoints save
`fbar_volume_change`. A F-bar restart without this field is rejected because
old checkpoints cannot reliably reconstruct the projected history. Ordinary
non-F-bar checkpoints remain readable. This explicit algorithm does not provide
an implicit tangent or a total-Lagrangian variant; those configurations are
rejected. Solid/fluid 2D/3D history, physical volume and artificial-viscosity
regressions are in `tests/unit/mpm/test_fbar_history.py`.
A smooth pressure trace alone does not establish reference-solution accuracy.


Newtonian EOS updates retain negative gauge pressure during expansion; there
is no unconditional zero-pressure clamp. The two-phase axisymmetric particle
increment likewise has no hard-coded -15 kPa floor. Explicitly configured
minimum-pressure constraints in the separate semi-implicit two-phase solvers
remain their own cavitation model and are not removed by these changes.

For native Newtonian artificial viscosity, `ElementLength=0` disables both
terms. The implemented linear coefficient `cL` has velocity units: to reproduce
this paper's dimensionless coefficient $`c_L^*`$, use
$`cL=c_L^*\sqrt{K/\rho_0}`$ and `ElementLength` equal to the grid spacing.
`cQ` is dimensionless. Existing keys and coefficient semantics are unchanged;
using `cL=1` without the sound-speed factor is a different viscosity choice.

<a id="12-incompressible-mac-projection"></a>

### 4. Single-fluid incompressible MAC projection

#### 4.1 Governing problem and boundary conditions

Consider a Newtonian fluid of constant intrinsic density. Particles carry
advection and material samples; face-centered velocities and cell-centered
pressure enforce incompressibility. Pressure is a constraint multiplier, not
an equation-of-state update. The viscosity stage below is explicit.

```math
\nabla\cdot\boldsymbol u=0 \tag{MPM-50}
```

Here $`\boldsymbol u`$ is fluid velocity. The equation constrains current volume change, with no acoustic bulk modulus.

```math
\rho_f D_t\boldsymbol u=-\nabla p+\mu_f\nabla^2\boldsymbol u+\rho_f\boldsymbol g+\boldsymbol f_c \tag{MPM-51}
```

Here $`\rho_f`$ is constant fluid density, $`p`$ compression-positive pressure, $`\mu_f`$ dynamic viscosity, $`\boldsymbol g`$ gravity and $`\boldsymbol f_c`$ coupling force per fluid volume. $`D_t`$ is the fluid material derivative.

```math
p_f-p_a=\gamma\kappa \tag{MPM-52}
```

Here $`p_f,p_a`$ are fluid/ambient pressures at a free surface, $`\gamma`$ surface tension and $`\kappa`$ curvature with the normal directed from negative fluid level set to air. Solid boundaries prescribe normal wall velocity; tangential velocity obeys the selected wall condition.

#### 4.2 Interface geometry and staggered operators

Integrating incompressibility over each cell gives the flux divergence below.
For a cut face, open fluid flux and moving-wall flux must both be included.
The same oriented face flux is shared by its adjacent cells.

```math
(D_h\boldsymbol u)_c=\frac{1}{V_c}\sum_{f\in\partial c}A_f\left[\alpha_f u_f+(1-\alpha_f)u_{w,f}\right]s_{cf} \tag{MPM-53}
```

Here $`c`$ labels a cell, $`f`$ a face, $`V_c`$ cell volume, $`A_f`$ face area, $`\alpha_f`$ open fraction, $`u_f,u_{w,f}`$ fluid/wall normal component in the global face direction and $`s_{cf}=\pm1`$ its outward orientation. Fixed-wall closed flux is zero.

```math
(G_hp)_f=(p_R-p_L)/h_f \tag{MPM-54}
```

Here $`L,R`$ are the cells on either side of a regular fluid face and $`h_f`$ their center distance. The pressure difference has units of pressure, so this gradient has units of force/volume.

```math
\theta_f=\operatorname{clip}\left(\frac{\phi_F}{\phi_F-\phi_A},0.01,1\right) \tag{MPM-55}
```

Here $`\phi_F<0,\phi_A\geq0`$ are fluid/air level-set values. At a free surface, the prescribed interface pressure replaces the air pressure and the gradient distance becomes $`\theta_f h_f`$. This is the ghost-fluid shortening, not a physical negative-pressure load on solid matter.

When an immersed solid is represented by a volume fraction, integrate its occupancy first and approximate that integral with the dimension-specific geometry sampling. Density and solid mass fraction then define the IBM predictor source; the [MPDEM force exchange](../mpdem/README.md) specifies the returned solid reaction.

```math
\phi_{s,c}=V_c^{-1}\int_{C_c}\boldsymbol1_{\{\psi<0\}}\,dV \tag{IBM-1}
```

Here $`C_c`$ fluid cell, $`V_c`$ its volume and $`\psi`$ solid negative-inside field. This exact volume fraction is approximated by geometric sampling, not by changing fluid density alone.

```math
\phi_{s,c}^{b}=\operatorname{clip}\left(\frac{\sum_{a=1}^8\max[-\psi_b(\boldsymbol x_{c,a}),0]}{\sum_{a=1}^8|\psi_b(\boldsymbol x_{c,a})|},0,1\right) \tag{IBM-2}
```

Here $`a`$ labels eight 3D cell corners and $`b`$ a solid body. Uniform/zero-field cases need classified limits. Body contributions are summed and capped at one.

```math
\phi_{s,c}=\operatorname{clip}\left(\tfrac12-\psi(\boldsymbol x_c)/(2\delta),0,1\right) \tag{IBM-3}
```

Here this is the 2D center-band estimate, $`\boldsymbol x_c`$ cell center and $`\delta=0.75\min(h_x,h_y)`$ half-band. It is distinct from the 3D corner formula.

```math
\boldsymbol f_{IBM}=\rho_m\varphi_s(\boldsymbol u_s-\boldsymbol u_f^*)/\Delta t \tag{IBM-4}
```

Here $`\rho_m=(1-\phi_s)\rho_f+\phi_s\rho_s`$ mixture density, $`\varphi_s=\phi_s\rho_s/\rho_m`$ solid mass fraction and $`\boldsymbol u_s`$ solid velocity. The force-density source uses mass fraction; the [MPDEM reaction derivation](../mpdem/README.md) supplies its stress compensation.

For (IBM-4), $`\boldsymbol u_f^*`$ denotes a pressure-balanced cell sample: average the two face velocities per component and add the temporary $`\Delta t\boldsymbol a^p(p^n)`$ from stored pressure. The source-to-face transfer and its returned load use (MDIBM-D2)–(MDIBM-D6) in the MPDEM derivation. The temporary old-pressure term affects source slip only; the projection below applies the new absolute pressure once.

#### 4.3 Predictor, pressure constraint and particle advection

Particle transport carries convection. On the staggered grid, apply gravity, evaluate all explicit viscous increments from one stage, add the selected coupling/IBM source and impose boundary values to obtain the predictor.

```math
\boldsymbol u^g=\boldsymbol u^0+\Delta t\boldsymbol g \tag{MPM-56}
```

Here $`\boldsymbol u^0`$ is normalized particle-to-face velocity and $`\boldsymbol u^g`$ the gravity predictor. Advection is carried by particle motion rather than a second Eulerian convective update.

```math
\boldsymbol u^v=\boldsymbol u^g+\Delta t(\mu_f/\rho_f)\mathcal L_h\boldsymbol u^g \tag{MPM-57}
```

Here $`\mathcal L_h`$ is the selected discrete viscous operator and $`\boldsymbol u^v`$ the viscous predictor. Coupled viscosity evaluates all component increments from the same stage before applying them.

```math
\boldsymbol u^*=\boldsymbol u^v+\Delta t\boldsymbol a_c \tag{MPM-58}
```

Here $`\boldsymbol a_c`$ contains selected fluid-particle and immersed-boundary source accelerations. Boundary enforcement completes the predictor before pressure assembly.

Introduce the pressure-gradient velocity correction and substitute it into the cell flux constraint (MPM-53). Collecting the unknown pressure terms gives the pressure system; its boundary coefficients and gauge are those of the same flux/gradient pair. Correct velocities before midpoint particle advection.

```math
\boldsymbol u^{n+1}=\boldsymbol u^*-\Delta t R_\rho G_hp \tag{MPM-59}
```

Here $`R_\rho`$ is reciprocal density on active faces and $`p`$ the new cell pressure. The correction has velocity units and is applied with the same boundary/free-surface coefficients used by the pressure operator.

Separate the linear unknown-dependent maps from prescribed boundary data before collecting pressure terms:

```math
D_h\boldsymbol u=D_h^0\boldsymbol u+\boldsymbol b_w \tag{MAC-D1}
```

Here $`D_h^0`$ is the open-face velocity part of (MPM-53), and $`\boldsymbol b_w`$ is its known moving-wall flux divided by cell volume. Boundary geometry and wall motion are fixed during this pressure solve.

```math
G_hp=G_h^0p+\boldsymbol g_\Gamma \tag{MAC-D2}
```

Here $`p`$ contains unknown fluid-cell pressures, $`G_h^0`$ their linear gradient map, and $`\boldsymbol g_\Gamma`$ the known contribution of prescribed boundary/free-surface pressures. The interface distance factors in (MPM-55), (IBM-3) belong to these same maps.

Insert (MPM-59) into zero flux, using these two decompositions. The wall term appears once in $`D_h\boldsymbol u^*`$; only $`D_h^0`$ acts on the velocity correction:

```math
(-D_h^0R_\rho G_h^0)p=-D_h\boldsymbol u^*/\Delta t+D_h^0R_\rho\boldsymbol g_\Gamma \tag{MAC-D3}
```

Here $`R_\rho`$ multiplies face gradients by reciprocal density. This is the assembled system including known pressure data. For zero known gradient contribution this reduces to (MPM-60); nonzero prescribed pressures retain the last term.

```math
A_hp=-D_h\boldsymbol u^*/\Delta t \tag{MPM-60}
```

Here $`A_h=-D_h^0R_\rho G_h^0`$ is the positive pressure operator after boundary elimination; this compact form assumes zero $`\boldsymbol g_\Gamma`$. Nonzero known pressure gradients require the full right-hand side in (MAC-D3). Moving-wall flux is already included in (MPM-53). A closed pure-Neumann region additionally needs compatible total flux and a pressure gauge.

```math
\boldsymbol x_p^{n+1}=\boldsymbol x_p^n+\Delta t\,\boldsymbol u_h\!\left(\boldsymbol x_p^n+\tfrac12\Delta t\,\boldsymbol u_h(\boldsymbol x_p^n)\right) \tag{MPM-61}
```

Here $`\boldsymbol u_h`$ is the final interpolated MAC velocity and $`\boldsymbol x_p`$ a fluid particle position. This midpoint advection follows projection; PIC/FLIP velocity transfer uses a consistently saved pre-force field.

#### 4.4 Density correction and particle sampling shifts

Density projection and shifting, when selected, are auxiliary sampling
regularizations. They do not replace the physical incompressibility solve:

Convert density error into an auxiliary Poisson source, then use its potential gradient to shift samples. This potential is distinct from physical pressure.

```math
e_c=\rho_c/(\rho_0\chi_c)-1 \tag{MPM-62}
```

Here $`\rho_c`$ is sampled cell density, $`\rho_0`$ target intrinsic density and $`\chi_c`$ target fluid fraction. Only supported cells are used; the implementation applies configured clamping/deadband to this dimensionless error.

```math
-\nabla_h^2q_c=\rho_0\chi_c e_c/\Delta t^2 \tag{MPM-63}
```

Here $`q_c`$ is an auxiliary density-correction potential with pressure units. Its boundary constraints are those of the sampling correction, not automatically those of physical pressure.

```math
\delta\boldsymbol x_p=-\Delta t^2\nabla_hq_p/\rho_0 \tag{MPM-64}
```

Here $`\delta\boldsymbol x_p`$ is the sampling-position correction obtained from the auxiliary potential. It must respect free surfaces and solid boundaries; it is not an additional physical momentum impulse.

An alternative overfill shift begins with deposited volume and a squared capacity-error objective. Differentiate deposited weights with respect to particle position, choose a gradient step from the linearized objective and cap its displacement by local grid scale.

```math
V_i=\sum_pN_{pi}V_p \tag{SHIFT-1}
```

Here $`V_i`$ deposited particle volume; the target $`V_i^{ref}`$ is the integral of $`N_i`$ over the available sampling domain.

```math
E_V=\sum_i[\max(0,V_i-V_i^{ref})]^2 \tag{SHIFT-2}
```

Here $`E_V`$ is an overfilled-support sampling objective, with volume-squared units. It is not mechanical strain energy.

```math
\nabla_{x_p}E_V=2V_p\sum_i\max(0,V_i-V_i^{ref})\boldsymbol G_{pi} \tag{SHIFT-3}
```

Here particle volume is held fixed during this positional derivative. Differentiate deposited volume with respect to particle position and substitute it into the objective derivative.

```math
\Delta\boldsymbol x_p^*=-\frac{E_V}{\sum_q\|\nabla_{x_q}E_V\|^2}\nabla_{x_p}E_V \tag{SHIFT-4}
```

Here $`q`$ labels all shifted particles. Linearizing the objective along its gradient and targeting zero gives this step on nonzero gradient support; zero objective/gradient needs no shift.

```math
\Delta\boldsymbol x_p=\min(1,\eta_sh_{min}/\|\Delta\boldsymbol x_p^*\|)\Delta\boldsymbol x_p^* \tag{SHIFT-5}
```

Here $`\eta_s`$ shift cap and $`h_{min}`$ minimum grid spacing. Zero proposed shift is retained as zero without evaluating its quotient; boundary/interface restrictions can further limit it.

#### 4.5 Particle free-surface reconstruction

The optional particle surface detector uses support loss, rather than the MAC pressure equation, to identify candidate interface samples. A corrected kernel gradient supplies normals; differences of those normals supply curvature and its continuum-surface-force approximation. Retain the kernel’s stated sign and measure convention when choosing this representation.

```math
\rho_p^{MPM}/\rho_0\leq0.76 \tag{SURF-1}
```

Here $`\rho_p^{MPM}`$ reconstructed particle sampling density and $`\rho_0`$ reference density. This implemented low-support criterion flags potential free-surface samples; it is a geometric detection heuristic, not a fluid EOS.

```math
M_p=\sum_qV_q\nabla W_{pq}(\boldsymbol x_q-\boldsymbol x_p)^T \tag{SURF-2}
```

Here $`W_{pq}`$ spatial kernel, $`q`$ neighboring particle and $`M_p`$ gradient-correction moment matrix. Invertibility requires adequate local support.

```math
\boldsymbol b_p=\sum_qV_q\nabla W_{pq} \tag{SURF-3}
```

Here $`\boldsymbol b_p`$ is the uncorrected support-gradient sum used for the particle surface normal.

```math
\boldsymbol n_p=-M_p^{-1}\boldsymbol b_p/\|M_p^{-1}\boldsymbol b_p\| \tag{SURF-4}
```

Here $`\boldsymbol n_p`$ reconstructed outward particle normal. The nonzero corrected vector and nonsingular moment matrix are required; deficient support uses its explicit failure/regularization policy.

```math
\kappa_p=-\frac{\sum_qV_q(\boldsymbol n_q-\boldsymbol n_p)\cdot\nabla W_{pq}}{\sum_qV_qW_{pq}} \tag{SURF-5}
```

Here $`\kappa_p`$ particle curvature and the denominator kernel support normalization. It approximates negative normal divergence in this kernel-gradient convention; retain the same orientation in surface force.

```math
\boldsymbol f_{\gamma,p}=\gamma\kappa_p\boldsymbol n_p\delta_{\Gamma,p} \tag{SURF-6}
```

Here $`\gamma`$ surface tension and $`\delta_{\Gamma,p}`$ smoothed interfacial inverse-thickness weight. The result is the corresponding interfacial force-density quantity before particle quadrature/transfer.

### 5. Saturated solid–fluid mixture and drag closures

#### 5.1 Phase mass and momentum balances

The saturated extension has incompressible grains, porosity strictly between zero and one, intrinsic phase densities and a shared pressure. Effective skeleton stress is tension-positive; pore pressure is compression-positive. Incompressible projection neglects intrinsic fluid compressibility; explicit EOS and storage branches retain the compressibility identified below.

```math
m_{s,p}=(1-\epsilon_p)\rho_sV_p \tag{MPM-65}
```

Here $`\epsilon_p`$ is porosity, $`\rho_s`$ intrinsic solid density, $`V_p`$ representative mixture volume and $`m_{s,p}`$ skeleton mass.

```math
m_{f,p}=\epsilon_p\rho_fV_p \tag{MPM-66}
```

Here $`m_{f,p}`$ is fluid mass and $`\rho_f`$ intrinsic fluid density. These are phase masses, not densities obtained by dividing each by its own phase volume.

```math
\partial_t[(1-\epsilon)\rho_s]+\nabla\cdot[(1-\epsilon)\rho_s\boldsymbol v_s]=0 \tag{MPM-66a}
```

Here $`\epsilon`$ is porosity, $`\rho_s`$ intrinsic grain density and $`\boldsymbol v_s`$ skeleton velocity. No mass exchange between phases is assumed.

```math
\partial_t(\epsilon\rho_f)+\nabla\cdot(\epsilon\rho_f\boldsymbol v_f)=0 \tag{MPM-66b}
```

Here $`\rho_f`$ is intrinsic fluid density and $`\boldsymbol v_f`$ fluid velocity. Adding this balance divided by intrinsic density to the solid counterpart gives the incompressible mixture constraint when both intrinsic densities are constant.

```math
\boldsymbol\sigma=\boldsymbol\sigma^{\prime}-p\boldsymbol I \tag{MPM-67}
```

Here $`\boldsymbol\sigma^{\prime}`$ is skeleton effective stress, $`\boldsymbol\sigma`$ total mixture stress and $`\boldsymbol I`$ the identity. Skeleton constitutive evolution uses its own velocity gradient.

Specify partial phase stresses and pressure exchange before reducing the two momenta. Their equal/opposite exchange cancels in mixture balance; adding the incompressible phase mass balances gives the mixture-volume constraint.

```math
(1-\epsilon)\rho_sD_s\boldsymbol v_s/Dt=\nabla\cdot\boldsymbol T_s+(1-\epsilon)\rho_s\boldsymbol g+\boldsymbol d+\boldsymbol i_p \tag{MPM-66c}
```

Here $`\boldsymbol T_s=\boldsymbol\sigma^{\prime}-(1-\epsilon)p\boldsymbol I`$ is solid partial stress, $`D_s/Dt`$ follows the skeleton, $`\boldsymbol d`$ drag and $`\boldsymbol i_p`$ interfacial pressure-exchange density. All terms have force/mixture-volume units.

```math
\epsilon\rho_fD_f\boldsymbol v_f/Dt=\nabla\cdot\boldsymbol T_f+\epsilon\rho_f\boldsymbol g-\boldsymbol d-\boldsymbol i_p \tag{MPM-66d}
```

Here $`\boldsymbol T_f=-\epsilon p\boldsymbol I`$ is fluid partial stress and $`D_f/Dt`$ follows the fluid. Viscous phase stress, if selected, is additional. Equal/opposite exchange cancels when the two momentum balances are added.

```math
\nabla\cdot\left[(1-\epsilon)\boldsymbol v_s+\epsilon\boldsymbol v_f\right]=0 \tag{MPM-68}
```

Here $`\boldsymbol v_s,\boldsymbol v_f`$ are solid/fluid velocities. Adding the two incompressible phase mass balances gives this mixture-volume constraint, including spatial variation of porosity.

A common resolved-pressure closure uses interfacial exchange opposite to
pressure times the porosity gradient on the skeleton; substituting it into the
partial-stress divergence produces phase-fraction times pressure-gradient
acceleration. The classical collocated explicit stencil below instead directly
assembles the partial-pressure weak terms without that separate resolved
porosity-gradient exchange. These coincide for locally uniform porosity, but
they are not identical at varying-porosity interfaces. Each branch’s pressure
operator and force split below state the implemented discretization.

#### 5.2 Interphase drag and local time discretization

Define drag force density on one phase and its opposite on the other. Select one conductivity/grain-scale closure in consistent units: Darcy, Ergun or Beetstra. The Reynolds and dimensionless correlation functions below are intermediates of the Beetstra coefficient, not additional forces.

```math
\boldsymbol d=K_d(\boldsymbol v_f-\boldsymbol v_s) \tag{MPM-69}
```

Here $`\boldsymbol d`$ is drag force density on the skeleton and $`-\boldsymbol d`$ the fluid reaction. $`K_d\geq0`$ has units mass/(volume time), and slip $`\boldsymbol w=\boldsymbol v_f-\boldsymbol v_s`$ has velocity units.

```math
K_d^{D}=\epsilon^2\gamma_f/k \tag{MPM-70}
```

Here $`k`$ is hydraulic conductivity (length/time), $`\gamma_f`$ fluid unit weight (force/volume) and $`K_d^D`$ the Darcy drag coefficient. The classical single-layer explicit path fixes reference fluid unit weight at 9800 force/volume (water at density 1000 and gravity 9.8); its internal conductivity field is historically named permeability. Intrinsic permeability (length squared) cannot be substituted for $`k`$.

```math
K_d^{E}=150\mu_f(1-\epsilon)^2/(\epsilon d_g^2)+1.75\rho_f(1-\epsilon)\|\boldsymbol w\|/d_g \tag{MPM-71}
```

Here $`K_d^E`$ is the Ergun closure and $`d_g>0`$ representative grain diameter. The first term is viscous and the second inertial; the closure assumes a locally averaged porous bed.

```math
\mathrm{Re}=\rho_fd_g\|\boldsymbol w\|/\mu_f \tag{MPM-72}
```

Here $`\mathrm{Re}`$ is particle Reynolds number for the Beetstra closure, with dynamic viscosity $`\mu_f>0`$. Its zero-slip branch uses the finite viscous limit.

```math
f_0=10(1-\epsilon)/\epsilon^2+\epsilon^2\left(1+1.5\sqrt{1-\epsilon}\right) \tag{MPM-73}
```

Here $`f_0`$ is the dimensionless viscous part of the Beetstra correlation and $`0<\epsilon<1`$ is porosity.

```math
f_R=\frac{0.413\mathrm{Re}}{24\epsilon^2}\frac{\epsilon^{-1}+3(1-\epsilon)\epsilon+8.4\mathrm{Re}^{-0.343}}{1+10^{3(1-\epsilon)}\mathrm{Re}^{-(5-4\epsilon)/2}} \tag{MPM-74}
```

Here $`f_R`$ is the finite-Reynolds correction, evaluated for positive Reynolds number. It has no physical units.

```math
K_d^{B}=18\mu_f\epsilon(1-\epsilon)(f_0+f_R)/d_g^2 \tag{MPM-75}
```

Here $`K_d^B`$ is the Beetstra drag coefficient. Equations above define the correlation completely; the material/configuration selects the closure rather than summing the Darcy, Ergun and Beetstra coefficients.

Freeze the chosen coefficient over the local predictor step, subtract the two phase velocity equations and solve the backward-Euler slip equation. The phase increments must also preserve barycentric momentum.

```math
\boldsymbol w^{n+1}=\frac{\boldsymbol w^*}{1+\Delta tK_d\left[(\rho_s(1-\epsilon))^{-1}+(\rho_f\epsilon)^{-1}\right]} \tag{MPM-76}
```

Here $`\boldsymbol w^*`$ is predictor slip and $`K_d`$ is frozen over this backward-Euler drag step. Subtracting the two phase momentum equations gives this scalar damping factor; the phase increments must also preserve their mass-weighted total momentum.

#### 5.3 From a slip identity to phase accelerations

Freeze porosity, intrinsic densities and the selected drag coefficient over
one local predictor step. Let the old phase velocities be known and the two
coupled accelerations be unknown. Their velocity updates are:

```math
\boldsymbol v_\alpha^*=\boldsymbol v_\alpha^0+\Delta t\,\boldsymbol A_\alpha\quad(\alpha\in\{s,f\}) \tag{DRSTEP-5}
```

Here $`\boldsymbol v_\alpha^*`$ is a pre-pressure phase velocity; it is not the final accepted velocity. The acceleration is also retained for FLIP transfer. Pressure corrections are applied later.

Insert the drag density (MPM-69) into the two phase momentum equations
(MPM-66c)–(MPM-66d). Divide by each phase's mass per mixture volume and group
all non-drag acceleration into its known input. Backward Euler evaluates drag
at the end of this predictor, giving:

```math
\boldsymbol A_s=\boldsymbol c_s+a\boldsymbol z \tag{DRDER-1}
```

Here $`\boldsymbol A_s`$ is unknown skeleton acceleration, $`\boldsymbol c_s`$ its known non-drag input and $`a=K_d/[\rho_s(1-\epsilon)]`$ the frozen skeleton drag rate. $`\boldsymbol z=\boldsymbol v_f^*-\boldsymbol v_s^*`$ is the unknown end-of-predictor slip. The skeleton receives positive drag for fluid-minus-solid slip.

```math
\boldsymbol A_f=\boldsymbol c_f-b\boldsymbol z \tag{DRDER-2}
```

Here $`\boldsymbol A_f`$ is unknown fluid acceleration, $`\boldsymbol c_f`$ its known non-drag input and $`b=K_d/(\rho_f\epsilon)`$ its frozen drag rate. The minus sign is the opposite drag reaction. $`\rho_s,\rho_f>0`$ are intrinsic densities and $`0<\epsilon<1`$ is porosity.

Subtract the two velocity updates (DRSTEP-5) to express this unknown slip in terms of the two acceleration unknowns:

```math
\boldsymbol z=\boldsymbol w^0+\Delta t(\boldsymbol A_f-\boldsymbol A_s) \tag{DRDER-3}
```

Here $`\boldsymbol w^0=\boldsymbol v_f^0-\boldsymbol v_s^0`$ is known mapped old slip. It differs from $`\boldsymbol z`$ because forcing and drag change both velocities during the predictor.

Substitute (DRDER-3) into each phase equation. Move all unknown accelerations to the left and leave old slip and known inputs on the right:

```math
(1+\Delta t\,a)\boldsymbol A_s-\Delta t\,a\boldsymbol A_f=\boldsymbol c_s+a\boldsymbol w^0 \tag{DRDER-4}
```

Here the diagonal $`1+\Delta t\,a`$ results from moving $`-\Delta t\,a\boldsymbol A_s`$ to the left of (DRDER-1); the off-diagonal retains the negative of its fluid-acceleration term.

```math
-\Delta t\,b\boldsymbol A_s+(1+\Delta t\,b)\boldsymbol A_f=\boldsymbol c_f-b\boldsymbol w^0 \tag{DRDER-5}
```

Here the fluid row follows from (DRDER-2) with the opposite drag sign. All coefficients multiply vector components independently; there is no matrix coupling between spatial directions in this frozen scalar-drag model.

Stack these two rows to obtain (DRSTEP-1):

```math
\begin{bmatrix}1+\Delta t\,a&-\Delta t\,a\\-\Delta t\,b&1+\Delta t\,b\end{bmatrix}\begin{bmatrix}\boldsymbol A_s\\\boldsymbol A_f\end{bmatrix}=\begin{bmatrix}\boldsymbol c_s+a\boldsymbol w^0\\\boldsymbol c_f-b\boldsymbol w^0\end{bmatrix} \tag{DRSTEP-1}
```

Here $`\boldsymbol w^0=\boldsymbol v_f^0-\boldsymbol v_s^0`$ is the old mapped slip, $`\boldsymbol c_s,\boldsymbol c_f`$ non-drag accelerations, $`\boldsymbol A_s,\boldsymbol A_f`$ the coupled accelerations and $`a=K_d/[\rho_s(1-\epsilon)]`$, $`b=K_d/(\rho_f\epsilon)`$ frozen drag rates. The block determinant is $`D=1+\Delta t(a+b)`$.

Subtract (DRDER-1) from (DRDER-2) and substitute their acceleration difference into (DRDER-3). Collecting the slip terms gives:

```math
[1+\Delta t(a+b)]\boldsymbol z=\boldsymbol w^0+\Delta t(\boldsymbol c_f-\boldsymbol c_s) \tag{DRDER-6}
```

Here the coefficient is $`D`$ defined after (DRSTEP-1). For nonnegative drag and a nonnegative step it is positive, so division is well-defined on supported two-phase states.

Divide by that coefficient, then insert the slip into the two phase equations to obtain the form evaluated by the kernel:

```math
\boldsymbol z=\frac{\boldsymbol w^0+\Delta t(\boldsymbol c_f-\boldsymbol c_s)}{D} \tag{DRSTEP-2}
```

Here $`\boldsymbol z`$ is slip after the frozen-coefficient predictor. The numerator is the pressure-free forced predictor slip $`\boldsymbol w^*`$ in (MPM-76), rather than necessarily the old slip $`\boldsymbol w^0`$.

```math
\boldsymbol A_s=\boldsymbol c_s+a\boldsymbol z \tag{DRSTEP-3}
```

Here $`\boldsymbol A_s`$ is skeleton acceleration including drag. The non-drag input $`\boldsymbol c_s`$ must not already contain that drag force.

```math
\boldsymbol A_f=\boldsymbol c_f-b\boldsymbol z \tag{DRSTEP-4}
```

Here $`\boldsymbol A_f`$ is fluid acceleration including the opposite drag reaction. Both outputs use the same frozen local state and differential forcing.

The double-layer helper `_implicit_phase_accelerations` evaluates
(DRSTEP-2)–(DRSTEP-4). It is called at solid nodes and fluid faces with their
own sampled inputs. The single-layer engine instead solves the equivalent
nodal mass block directly, as described below. Equal gravity in both inputs
cancels from differential forcing; different external loads do not. No local
iteration updates a nonlinear drag coefficient within this predictor.

### 6. Single-layer mixture discretizations

#### 6.1 Explicit phase momentum

Both phases share particle locations and a background support. Insert the
split stress and drag into the weak phase/mixture balances:

```math
\boldsymbol f_i^{tot}=-\sum_pV_p(\boldsymbol\sigma_p^{\prime}-p_p\boldsymbol I)\boldsymbol G_{pi}+\boldsymbol f_i^{ext} \tag{MPM-77}
```

Here $`\boldsymbol f_i^{tot}`$ is the total mixture force, excluding internal drag since its two reactions cancel. External force includes both phase weights and prescribed loads.

```math
\boldsymbol f_{f,i}=\sum_pV_p\epsilon_pp_p\boldsymbol G_{pi}-\sum_pN_{pi}V_pK_{d,p}\boldsymbol w_p+\boldsymbol f_{f,i}^{ext} \tag{MPM-78}
```

Here $`\boldsymbol f_{f,i}`$ is the fluid force, with weak pressure term, opposing drag and fluid external load. This shared-support split must be paired with the mixture force above.

Divide fluid force by fluid grid mass, then recover skeleton acceleration from total mixture force so that drag cancels in total momentum. After transferring phase motion, grain-volume conservation gives porosity and the selected explicit compressibility closure gives pressure.

```math
\boldsymbol a_{f,i}=\boldsymbol f_{f,i}/m_{f,i} \tag{MPM-79}
```

Here $`m_{f,i}`$ is deposited fluid mass on a supported node and $`\boldsymbol a_{f,i}`$ fluid acceleration.

```math
\boldsymbol a_{s,i}=(\boldsymbol f_i^{tot}-m_{f,i}\boldsymbol a_{f,i})/m_{s,i} \tag{MPM-80}
```

Here $`m_{s,i}`$ is nodal skeleton mass. Substituting the fluid acceleration proves that the phase momenta sum to the mixture momentum update.

```math
\epsilon_p^{n+1}=1-(1-\epsilon_p^n)/J_{s,p}^{\Delta} \tag{MPM-81}
```

Here $`J_{s,p}^{\Delta}>0`$ is the skeleton incremental volume ratio. Conservation of incompressible grain volume in the changing mixture volume gives this porosity relation.

```math
p_p^{n+1}=p_p^n-\frac{K_f}{\epsilon_p^n}\left[(1-\epsilon_p^n)(J_{s,p}^{\Delta}-1)+\epsilon_p^n(J_{f,p}^{\Delta}-1)\right] \tag{MPM-82}
```

Here $`K_f`$ is fluid bulk modulus and $`J_{f,p}^{\Delta}`$ the fluid incremental volume ratio. This explicit compressibility update linearizes the phase-volume closure; it is not used as the pressure constraint in an incompressible projection.

#### 6.2 Incompressible collocated semi-implicit pressure

The single-layer incompressible branch uses a particle-quadrature pressure
system. Its predictor mobility is the phase-density-weighted coefficient
below. It must not be identified with the transferred double-layer operator.

Insert the density-weighted phase pressure correction into weak mixture divergence. Particle quadrature gives the pressure stiffness; evaluating predictor divergence supplies its load without discarding porosity-gradient terms.

```math
\mathcal M_p=\epsilon_p/\rho_f+(1-\epsilon_p)/\rho_s \tag{MPM-83}
```

Here $`\mathcal M_p`$ is reciprocal-density pressure mobility. It corresponds to separate phase pressure accelerations before assembling the shared pressure correction.

```math
L_{ij}=\sum_pV_p\Delta t\,\mathcal M_p\boldsymbol G_{pi}\cdot\boldsymbol G_{pj} \tag{MPM-84}
```

Here $`L_{ij}`$ is the collocated pressure matrix, with $`i,j`$ pressure-node indices. It follows from the pressure correction inserted into the weak mixture divergence constraint.

```math
b_i=-\sum_pV_pN_{pi}\left[\nabla_h\cdot\boldsymbol v_s^*+\nabla_h\cdot\left(\epsilon_h(\boldsymbol v_f^*-\boldsymbol v_s^*)\right)\right]_p \tag{MPM-85}
```

Here $`b_i`$ is the assembled predictor divergence load and stars denote velocities before projection. Skeleton divergence is evaluated in this strong form; differentiating the relative flux retains nodal porosity gradients. Pressure boundary conditions supply any additional constrained rows/load terms.

```math
\sum_jL_{ij}p_j=b_i \tag{MPM-86}
```

Here $`p_j`$ are unknown grid pressures. Correct both phase velocities with the same discrete gradients, then enforce velocity constraints again; a small algebraic residual alone cannot compensate for inconsistent operators.

##### Executed single-layer predictor and pressure correction

`compute_nodal_kinematics` deposits both phase masses and momenta with the
same particle support; `compute_grid_velcity` divides each by its phase mass.
After this normalization, the fields named `momentums` and `momentumf` hold
velocities. Old-pressure and effective-stress forces are assembled separately
from a nodal drag coefficient:

```math
q_i=\sum_pN_{pi}V_pK_{d,p} \tag{SLSTEP-1}
```

Here $`q_i`$ is the nodal drag coefficient, stored as `dragval`, with mass/time units. This single-layer path uses Darcy (MPM-70) with reference unit weight 9800; $`K_{d,p}`$ is evaluated from the current particle porosity and conductivity.

Let the deposited total force be the sum of both phase forces, while the
separate fluid force excludes the drag still to be solved. The predictor
kernel first subtracts old-slip drag from the fluid right-hand side, then
inverts the coupled mass block:

```math
\mathcal D_i=m_{s,i}(m_{f,i}+\Delta t\,q_i)+\Delta t\,q_i m_{f,i} \tag{SLSTEP-2}
```

Here $`\mathcal D_i`$ is the nodal mass-block determinant, $`m_{s,i},m_{f,i}`$ mapped phase masses and $`q_i`$ (SLSTEP-1). Both phase masses must exceed the supported-node cutoff.

```math
\boldsymbol A_{s,i}=\frac{(m_{f,i}+\Delta t\,q_i)\boldsymbol F_i^{tot}-m_{f,i}\boldsymbol R_{f,i}}{\mathcal D_i} \tag{SLSTEP-3}
```

Here $`\boldsymbol F_i^{tot}`$ is the assembled total force and $`\boldsymbol R_{f,i}=\boldsymbol F_{f,i}^{0}-q_i(\boldsymbol v_{f,i}^{0}-\boldsymbol v_{s,i}^{0})`$ the fluid right-hand side; $`\boldsymbol F_{f,i}^{0}`$ excludes drag. Selected old pressure, body loads and tractions enter the force inputs before this solve.

```math
\boldsymbol A_{f,i}=\frac{\Delta t\,q_i\boldsymbol F_i^{tot}+m_{s,i}\boldsymbol R_{f,i}}{\mathcal D_i} \tag{SLSTEP-4}
```

Here $`\boldsymbol A_{f,i}`$ is the fluid predictor acceleration. These two expressions are the componentwise solve in `kernel_compute_grid_kinematic_semitwophase`; use (DRSTEP-5) for both pre-pressure velocities and retain their accelerations.

The stage sequence in `usf_updating`/`usl_updating` is:

| Stage | Read and evaluate | Write and next consumer |
| --- | --- | --- |
| 1. Map and normalize | Current particle positions, both masses/velocities, (MPM-17), (MPM-20) applied per phase; classify the pressure domain from occupied volume. | Nodal phase masses, old velocities and reconstructed old pressure. Apply prescribed velocity before force/strain evaluation. |
| 2. Stress and force | USF evaluates (MPM-25), (MPM-36), (MPM-81) now; USL postpones this until after pressure correction. Assemble effective stress, selected old-pressure fraction, gravity/tractions and (SLSTEP-1). | `force` holds total force, `forcef` the non-drag fluid force, `dragval` the coefficient; none is yet a phase acceleration. |
| 3. Drag predictor | `compute_prediction_grid_kinematic` evaluates (SLSTEP-2)–(SLSTEP-4), then (DRSTEP-5). | `forces`/`forcef` now hold phase accelerations; `momentums`/`momentumf` hold predictor velocities. Enforce kinematic constraints and predictor contact. |
| 4. Pressure increment | The particle-quadrature branch assembles (MPM-83)–(MPM-86) from those predictor velocities. With a selected old-pressure fraction, its unknown is the missing increment, not a second full old pressure. | Nodal pressure increment for the particle-gradient correction. The MGPCG alternative instead has cell pressure increments and its own finite-difference face gradient; do not interchange these representations. |
| 5. Correct both phases | `compute_correction_grid_kinematics` evaluates the phase pressure accelerations with the selected pressure gradient and adds their time-scaled increments. | Corrected phase velocities and accumulated accelerations; apply kinematic/contact conditions again. This single-layer correction does not apply the transferred drag remixture (MPM-99)–(MPM-100). |
| 6. Transfer and update | For USL, integrate skeleton strain/stress here; for USF, retain stage 2 history. PIC/FLIP acts separately on the final phase fields; pressure is reconstructed from old-pressure fraction plus increment. | Particle phase velocities, skeleton-advected shared position, pressure and porosity for the next step. APIC additionally reconstructs the affine map before G2P. |

The cell MGPCG branch must use its own cell classification, free-surface
shortening, face-to-node weights and constrained flux in both pressure assembly
and correction. Equations (MPM-84)–(MPM-85) specifically describe the
particle-quadrature alternative, not an entrywise description of that MG matrix.

##### Cartesian cell-MGPCG pressure representation

For the non-FIC Cartesian cell-pressure branch, `build_b` interpolates nodal
predictor velocities to each fluid cell center with the selected cell basis.
It holds cell porosity fixed inside this local differentiation:

```math
b_c^{MG}=\sum_i\nabla N_i(\boldsymbol x_c)\cdot[(1-\epsilon_c)\boldsymbol v_{s,i}^*+\epsilon_c\boldsymbol v_{f,i}^*] \tag{SLMG-1}
```

Here $`c`$ is an active fluid cell, $`\boldsymbol x_c`$ its center, $`N_i`$ the local node-to-cell interpolation basis and $`\epsilon_c`$ reconstructed cell porosity. This is the actual `kernel_assemble_bc_map` right-hand side, with positive predictor divergence; it is distinct from (MPM-85).

At the fine grid, `kernel_assemble_a` stores a negative diagonal and shared
forward axial coefficients. Diagonal assembly uses row-local mobility; an
air neighbor contributes a shortened Dirichlet diagonal, while a solid or
outside neighbor contributes no pressure flux:

```math
A_{cc}^{MG}=-\Delta t\,\mathcal M_c\left[\sum_{j\in\mathcal F_c}h_{k(c,j)}^{-2}+\sum_{j\in\mathcal A_c}(\theta_{cj}h_{k(c,j)}^2)^{-1}\right] \tag{SLMG-2}
```

Here $`\mathcal M_c=(1-\epsilon_c)/\rho_s+\epsilon_c/\rho_f`$, $`\mathcal F_c`$ and $`\mathcal A_c`$ are fluid/air axial neighbors, $`k(c,j)`$ their coordinate direction, $`h_k`$ its spacing and $`\theta_{cj}`$ the fine-grid free-surface fraction. This states the fine-level stored diagonal; axisymmetric/FIC branches use their own operators.

```math
A_{c,k}^{+}=\Delta t\,\mathcal M_c/h_k^2\quad(c+\boldsymbol e_k\in\mathcal F_c) \tag{SLMG-3}
```

Here $`A_{c,k}^{+}`$ is the stored positive-direction coefficient and $`\boldsymbol e_k`$ one cell-index step. The reverse row reads that same stored slot; its coefficient is not independently recomputed from the reverse row's porosity.

The solver's `neighbor_sum` reads forward slots from the current cell and
backward slots from its lower-index neighbors. Consequently the actual action is:

```math
(A^{MG}\delta p)_c=A_{cc}^{MG}\delta p_c+\sum_k[A_{c,k}^{+}\delta p_{c+\boldsymbol e_k}+A_{c-\boldsymbol e_k,k}^{+}\delta p_{c-\boldsymbol e_k}] \tag{SLMG-5}
```

Here terms outside the pressure array are omitted and unassembled directional slots are zero. At variable porosity, this shared-slot action and row-local diagonal must be retained as written; they are not an assumed face-averaged conservative mobility stencil. The stored signs pair with (SLMG-1), rather than the positive matrix convention in (MPM-84).

Solve the cell system for the pressure increment. With its active-cell,
solid-wall and ghost-fluid classification unchanged, form each axial pressure
gradient and scatter its phase acceleration to participating mechanical nodes:

```math
\delta v_{\alpha,i,k}=-\frac{\Delta t}{\rho_\alpha}\sum_{f\ni i}\lambda_{if}(G_h\delta p)_{f,k}\quad(\alpha\in\{s,f\}) \tag{SLMG-4}
```

Here $`\lambda_{if}`$ is the selected face-to-node correction weight, $`G_h\delta p`$ the cell increment difference over the regular or ghost-fluid-shortened spacing, and $`\rho_\alpha`$ phase intrinsic density. In the 2D Cartesian kernel the ordinary two-node share is one half, with the stated solid-neighbor branches increasing the corresponding share to one; the 3D kernel uses its own four-node shares.

The same phase acceleration is accumulated in the fields used by FLIP.
After the solve, cell increments are also mapped back to nodal increments for
particle pressure reconstruction. The 2D Cartesian MG corrector reads cell
increments directly; the particle-quadrature corrector reads nodal increments
through its particle gradient. Neither of these single-layer paths applies
the double-layer transferred drag correction (MPM-99)–(MPM-100).

#### 6.3 Compressible-storage displacement–pressure branch

In the u–p reduction, fluid relative inertia is neglected. The skeleton is
incompressible at grain scale and fluid has finite bulk modulus. Pressure
storage follows the skeleton, neglecting relative advective compressibility.
The fluid velocity is recovered from Darcy flux, rather than advanced by a
second inertial momentum equation.

```math
\boldsymbol q=\epsilon(\boldsymbol v_f-\boldsymbol v_s)=-(k/\gamma_f)(\nabla p-\rho_f\boldsymbol g) \tag{MPM-87}
```

Here $`\boldsymbol q`$ is Darcy discharge per total area, $`k`$ hydraulic conductivity and $`\gamma_f`$ fluid unit weight. This relation follows from quasi-static relative fluid momentum with the Darcy coefficient above.

```math
\frac{\epsilon}{K_f}D_sp/Dt+\nabla\cdot\boldsymbol v_s+\nabla\cdot\boldsymbol q=0 \tag{MPM-88}
```

Here $`D_s/Dt`$ follows the skeleton. The storage coefficient $`\epsilon/K_f`$ has inverse-pressure units. Zero flux and drained pressure are different boundary conditions; a prescribed normal discharge contributes to the weak boundary load.

```math
p_h^{n+1}=\beta_Pp_h^n+\delta p_h \tag{MPM-89}
```

Here $`\beta_P`$ weights the reconstructed old grid pressure and $`\delta p_h`$ is the solved pressure increment. This parameter is unrelated to solid Newmark parameters.

Substitute Darcy flux, the skeleton pressure correction and the old-pressure/increment split into storage. Integrate the flux divergence by parts, retaining its prescribed boundary flux. Collect unknown increments into the matrix and all accepted/predictor terms into the load; after solving, recover fluid velocity from the same Darcy relation.

```math
A_{ij}=\sum_pV_p\left[\left(k_p/\gamma_f+\Delta t/\rho_{m,p}\right)\boldsymbol G_{pi}\cdot\boldsymbol G_{pj}+\frac{\epsilon_p}{K_f\Delta t}N_{pi}N_{pj}\right] \tag{MPM-90}
```

Here $`\rho_{m,p}=(1-\epsilon_p)\rho_s+\epsilon_p\rho_f`$ is mixture density. Substituting Darcy discharge and skeleton pressure correction into storage, integrating flux divergence by parts, and inserting the pressure split gives this matrix.

```math
b_i=\sum_pV_p\left[-N_{pi}\nabla_h\cdot\boldsymbol v_s^*+\frac{\epsilon_pN_{pi}}{K_f\Delta t}(p_p^n-\beta_Pp_h^n(\boldsymbol x_p))-\frac{k_p}{\gamma_f}\boldsymbol G_{pi}\cdot(\beta_P\nabla_hp_h^n-\rho_f\boldsymbol g)\right] \tag{MPM-91}
```

Here $`p_p^n`$ is accepted particle pressure, distinct from reconstructed grid pressure $`p_h^n`$. These are the remaining known terms after the substitutions above; imposed discharge adds its boundary integral.

```math
\boldsymbol v_f^{n+1}=\boldsymbol v_s^{n+1}-\frac{k}{\epsilon\gamma_f}(\nabla_hp^{n+1}-\rho_f\boldsymbol g) \tag{MPM-92}
```

Here $`\boldsymbol v_f^{n+1}`$ is Darcy-recovered fluid velocity after solving $`A\delta p=b`$ and correcting skeleton velocity. Fluid-pressure and porosity interpolation must use the same physical phase state.

##### Executed u–p sequence

The u–p driver uses one mixture/skeleton momentum predictor and a storage
pressure increment. It does not call the inertial two-phase drag inverse.

| Stage / actual operation | Read and evaluate | Write and next consumer |
| --- | --- | --- |
| 1. Shared-support transfer | `_u_p_updating` maps current particle mass, mixture momentum and old pressure, normalizes, classifies the pressure domain and applies prescribed velocity. | Old grid motion/pressure and phase state for the stress and load stage. |
| 2. Stress/load/predict | Evaluate skeleton strain/stress from the old grid motion, assemble effective/old-pore-pressure forces with the selected old-pressure fraction, then `compute_prediction_grid_kinematic` advances the mixture predictor. | Pressure-free correction stage's predicted skeleton motion, with physical boundary conditions enforced before storage assembly. |
| 3. Pressure increment | `compute_Poisson_equation_implicit` assembles storage and Darcy terms (MPM-87)–(MPM-91) using particle old pressure separately from its reconstructed grid value. | Solved nodal increment and constrained/drained/cavitation handling for that selected branch. |
| 4. Motion and pressure transfer | `compute_correction_grid_kinematic` corrects the momentum field; enforce kinematic constraints again. Particle transfer recovers skeleton motion and old-pressure fraction plus increment (MPM-89). | Final particle pressure and skeleton velocity; clamp pressure before using it to recover fluid velocity. |
| 5. Darcy recovery | `kernel_recover_darcy_fluid_velocity_2d` evaluates (MPM-92) from the same final grid pressure gradient, conductivity, fluid unit weight and current porosity. | Fluid particle velocity for the next physical step. It is recovered algebraically rather than advanced through another inertial fluid solve. |

### 7. Double-layer semi-implicit coupling

Solid and fluid now have separate particles. Solid momentum is nodal; fluid
momentum is on MAC faces. Fluid particles are advected once at the beginning
of the step using the previously accepted velocity, then constrained against
solids. The later transfer updates velocity without a second advection.

Map solid volume fraction and use fluid particle mass divided by intrinsic density and porosity for representative mixture volume. Wall images extend only supported classification neighborhoods.

```math
\varphi_{s,c}=V_c^{-1}\sum_{p\in s}N_{cp}V_p(1-\epsilon_p) \tag{MPM-93}
```

Here $`\varphi_{s,c}`$ is cell solid fraction, $`N_{cp}`$ particle-to-cell sampling weight and $`V_c`$ cell volume. Cell porosity is its complement; unsupported gaps must not be filled merely to connect pressure regions.

```math
V_{f,p}=m_{f,p}/(\rho_f\epsilon_p) \tag{MPM-94}
```

Here $`V_{f,p}`$ is fluid-particle representative mixture volume. It differs from intrinsic fluid volume $`m_{f,p}/\rho_f`$ and is used consistently in porosity/remapping.

```math
\widetilde m_c^f=m_c^f+\sum_{\widetilde p\in f}N_c(\widetilde{\boldsymbol x}_p)m_p^f \tag{MIX-4}
```

Here $`\widetilde{\boldsymbol x}_p`$ are wall-reflected image locations and $`\widetilde m_c^f`$ support mass used for wall-adjacent classification. Images do not add real material particles.

```math
\widetilde\epsilon_c=\epsilon_c-V_c^{-1}\sum_{\widetilde p\in s}N_c(\widetilde{\boldsymbol x}_p)V_p(1-\epsilon_p) \tag{MIX-5}
```

Here the image solid support reduces effective cell porosity consistently with reflected fluid support. Reflection is limited to supported static-wall neighborhoods and does not bridge unsupported phase gaps.

#### 7.1 Predictor inputs on the two grids

The nonlinear coefficient is sampled before either velocity component is
advanced. The drag inverse uses intrinsic phase-volume porosity reconstructed
from mapped inertial masses, not geometrical underfill interpreted as water:

```math
\epsilon_D=\frac{m_f/\rho_f}{m_s/\rho_s+m_f/\rho_f} \tag{DLSTEP-1}
```

Here $`m_s,m_f`$ are phase masses on the node or face where drag is evaluated, $`\rho_s,\rho_f`$ the locally sampled intrinsic densities and $`\epsilon_D`$ the drag porosity before its implemented safe-range clamp. Face occupancy/porosity used by mixture flux remains a separate geometric field.

On the mechanical grid the non-drag skeleton acceleration is effective-stress
force divided by skeleton mass plus gravity. On the fluid grid the non-drag
acceleration contains explicit viscosity, selected damping and gravity:

```math
\boldsymbol c_{s,i}=\boldsymbol F_{s,i}^{eff+ext}/m_{s,i}+\boldsymbol g \tag{DLSTEP-2}
```

Here $`\boldsymbol F_{s,i}^{eff+ext}`$ is the assembled skeleton force excluding pore pressure, drag and the separately added body gravity. The fluid input at this solid node samples the frozen viscous/damping face field.

```math
c_{f,f}=\nu_f(\mathcal L_h\boldsymbol v_f^0)_f-\zeta v_{f,f}^{0}+g_f \tag{DLSTEP-3}
```

Here the second subscript $`f`$ denotes a MAC face component, $`\nu_f=\mu_f/\rho_f`$ kinematic viscosity and $`\zeta`$ inverse-time damping rate. The skeleton force input at that face is sampled from the original nodal force per mass, not from an already drag-coupled acceleration.

`kernel_predict_double_layer2d/3d` first evaluates all viscous components from
the old MAC velocity. It then calls the forced inverse (DRSTEP-1) at solid
nodes and at MAC faces, sampling the other grid at each location. The face
calls may add common gravity after the inverse, which is equivalent because
equal phase gravity does not create slip. All face accelerations are formed
before the face velocities are advanced; overwriting x velocity before
evaluating y/z would change nonlinear drag. The resulting fields are the
pre-pressure velocities and cached drag weights (MPM-95)–(MPM-96).

For a pressure increment, set old-slip forcing to zero in (DRSTEP-1) and
use the raw pressure accelerations as its two inputs. The first row of the
inverse weights the skeleton input by one minus (MPM-95) and the transferred
fluid input by (MPM-95); the second row gives (MPM-96). Multiplying the two
outputs by the step gives (MPM-99)–(MPM-100). These transfers preserve the two
distinct raw gradients rather than assuming they coincide.

The frozen local drag inversion supplies both mixing weights. Compute raw skeleton and MAC pressure accelerations independently, then insert them into both transferred drag-coupled corrections without overwriting either raw field.

```math
\omega_s=\frac{\Delta t\,a}{1+\Delta t(a+b)} \tag{MPM-95}
```

Here $`a=K_d/[\rho_s(1-\epsilon)]`$ and $`b=K_d/(\rho_f\epsilon)`$ are drag rates. $`\omega_s`$ is the dimensionless skeleton mixing coefficient from inversion of the local backward-Euler two-phase drag block.

```math
\omega_f=\frac{\Delta t\,b}{1+\Delta t(a+b)} \tag{MPM-96}
```

Here $`\omega_f`$ is the corresponding fluid mixing coefficient. Both coefficients use the same frozen drag state and denominator.

```math
\boldsymbol r_{s,i}=-\frac{1}{m_{s,i}}\sum_{p\in s}N_{pi}V_p(1-\epsilon_p)\sum_jp_j\boldsymbol G_{pj} \tag{MPM-97}
```

Here $`\boldsymbol r_{s,i}`$ is raw skeleton pressure acceleration. Air pressure is physical ambient pressure; ghost extrapolation for the fluid gradient is not applied as tensile skeleton loading.

```math
\boldsymbol r_f=-G_{\mathrm{MAC}}p/\rho_f \tag{MPM-98}
```

Here $`\boldsymbol r_f`$ is raw fluid pressure acceleration on faces, using the MAC gradient and its free-surface shortening.

```math
\delta\boldsymbol v_s=\Delta t\left[\boldsymbol r_s+\omega_s(T_{f\to s}\boldsymbol r_f-\boldsymbol r_s)\right] \tag{MPM-99}
```

Here $`T_{f\to s}`$ transfers face acceleration to the solid grid. This correction follows from the same drag-block inversion used in the predictor.

```math
\delta\boldsymbol v_f=\Delta t\left[\boldsymbol r_f+\omega_f(T_{s\to f}\boldsymbol r_s-\boldsymbol r_f)\right] \tag{MPM-100}
```

Here $`T_{s\to f}`$ is the reverse sampling map. Both raw acceleration fields must remain unchanged until both corrections have been evaluated.

Substitute those two corrected velocities into the shared-face mixture-volume constraint. This defines the actual coupled pressure equation; its acceptance quantity is corrected mixture divergence.

```math
D_h\left[(1-\epsilon_f)(\boldsymbol v_s^*+\delta\boldsymbol v_s)+\epsilon_f(\boldsymbol v_f^*+\delta\boldsymbol v_f)\right]=0 \tag{MPM-101}
```

Here $`\epsilon_f`$ is face porosity and $`D_h`$ the conservative mixture-flux divergence. This is the actual coupled pressure equation after the two pressure corrections are inserted. Adjacent cells use identical shared-face flux with opposite orientations.

When both transfer maps resolve a common gradient, the phase corrections reduce to scalar mobilities. Their mixture weighting provides the compact pressure preconditioner, not a substitute for the transferred operator.

```math
\mu_s^p=(1-\omega_s)/\rho_s+\omega_s/\rho_f \tag{MIX-1}
```

Here $`\mu_s^p`$ is skeleton pressure mobility only when both transfer maps resolve the same gradient. It is not dynamic viscosity.

```math
\mu_f^p=(1-\omega_f)/\rho_f+\omega_f/\rho_s \tag{MIX-2}
```

Here $`\mu_f^p`$ is the corresponding fluid pressure mobility in that common-gradient limit.

```math
\mathcal M=(1-\epsilon)\mu_s^p+\epsilon\mu_f^p \tag{MIX-3}
```

Here $`\mathcal M`$ is mixture mobility for the compact pressure preconditioner. Substitute the common-gradient phase corrections into mixture flux to obtain it; the transferred actual operator remains (MPM-101).

A five-/seven-point mobility approximation preconditions this equation;
it is not the full operator after grid-to-face transfer. Pressure acceptance
checks the divergence of the corrected phase velocities. Solid-wall normal
flux, free-surface pressure and active-cell wet fractions must therefore be
identical in prediction, pressure evaluation and final correction.

#### 7.2 Executed pressure defect-correction loop

The actual pressure operator includes grid transfers and boundary restoration.
The compact five-/seven-point MG matrix is used in a repeated defect correction,
not accepted as the exact action of (MPM-101). Define the current divergence
defect and the solved pressure increment separately:

```math
\boldsymbol b^{(k)}=-D_h[(1-\epsilon_f)\boldsymbol v_s^{(k)}+\epsilon_f\boldsymbol v_f^{(k)}] \tag{DLSTEP-4}
```

Here $`k`$ counts pressure corrections, $`\boldsymbol v_s^{(k)},\boldsymbol v_f^{(k)}`$ are the currently corrected velocities with prescribed face values restored, and $`\boldsymbol b^{(k)}`$ is the actual cell mixture-divergence defect. The mechanical solid velocity is first projected to MAC faces.

```math
P_h\,\delta\boldsymbol p^{(k)}=\boldsymbol b^{(k)} \tag{DLSTEP-5}
```

Here $`P_h`$ is the compact time-scaled pressure matrix built from (MIX-1)–(MIX-3), and $`\delta\boldsymbol p^{(k)}`$ one correction pressure. MGPCG solves this auxiliary system; its algebraic residual is not the outer acceptance quantity.

```math
\boldsymbol p_{acc}^{(k+1)}=\boldsymbol p_{acc}^{(k)}+\delta\boldsymbol p^{(k)} \tag{DLSTEP-6}
```

Here $`\boldsymbol p_{acc}`$ accumulates the already applied pressure. Each increment first produces raw phase accelerations (MPM-97)–(MPM-98), then velocity/acceleration increments (MPM-99)–(MPM-100). Never reapply the accumulated pressure to already corrected velocities.

The driver `_project_coupled_pressure` initially applies the previous
accepted pressure once to the new predictor and initializes the accumulator
with that warm start. At each subsequent correction it recomputes the actual
defect from the current velocities. The implemented stopping test is:

```math
\|\boldsymbol b^{(k)}\|_2^2\leq\max\!\left(10^{-20},\min(10^{-10},\varepsilon_p)\|\boldsymbol b_{pred}\|_2^2\right) \tag{DLSTEP-7}
```

Here $`\boldsymbol b_{pred}`$ is the defect before the warm-start pressure is applied and $`\varepsilon_p`$ the configured residual parameter. The norm sums active cell defects. This is the current squared-divergence test; it is distinct from the inner MGPCG criterion.

Exhausting the correction budget is a failed step. On success the accumulated
pressure becomes the pressure sampled to particles and the next warm start.
External post-pressure forcing, including a partial IBM impulse, executes only
at its owning final boundary stage, not once per pressure correction.

#### 7.3 One executed double-layer step

| Stage and owning operation | Input and evaluated equations | Output and required ordering |
| --- | --- | --- |
| 1. Advect fluid | `_semi_implicit_update_2d/3d` first uses accepted fluid velocity to move fluid particles and constrain them against solid regions. | Updated fluid positions; the final fluid G2P must not advect them again. Solid positions have not yet advanced. |
| 2. Mechanical transfer | `kernel_p2g_double_layer_mass2d/3d` maps phase mass/momentum; normalization supplies old velocities. Recover representative fluid volume (MPM-94) if needed, then repeat the affected transfer. | Consistent support and masses for both drag and mechanics; constrain the skeleton grid before strain evaluation. |
| 3. Solid state and forces | `kernel_update_double_layer_solid_state2d/3d` evaluates the strain/constitutive stage; effective-stress force follows (MPM-18), with particle/nodal tractions. | Current skeleton effective stress, volume/porosity and `node.force`; these precede the fluid predictor. |
| 4. Staggered transfer and classify | MAC P2G maps phase component velocities; normalize, accumulate local material data, classify wet cells and wall-supported images by (MPM-93)–(MPM-94), (MIX-4)–(MIX-5). | Old MAC velocities, face/cell porosity, phase densities and material coefficients. Empty unsupported gaps remain outside the pressure domain. |
| 5. Forced drag predictor | `kernel_predict_double_layer2d/3d` evaluates (DLSTEP-1)–(DLSTEP-3), (DRSTEP-1)–(DRSTEP-5), and saves (MPM-95)–(MPM-96). | Predicted solid-node velocity/acceleration, fluid-face velocity/acceleration and frozen pressure drag weights. Viscous and nonlinear slip inputs all use the old velocity stage. |
| 6. Project solid velocity and save boundaries | Project the predicted skeleton node field to faces, apply external MAC conditions, capture prescribed solid-face values, then enforce solid-cell faces. | One common face flux for the initial defect and all later corrections; saved prescribed values must survive reprojection. |
| 7. Pressure correction loop | `_project_coupled_pressure` performs the warm start and (DLSTEP-4)–(DLSTEP-7). `_apply_coupled_pressure_increment` samples pressure to solid particles, builds both raw accelerations (MPM-97)–(MPM-98), and applies (MPM-99)–(MPM-100). | Both raw fields remain unchanged while the two transferred corrections are evaluated. Reapply node constraints, project solid velocity to faces, restore prescribed values and reevaluate actual divergence before each acceptance test. |
| 8. Final transfer | Extrapolate supported ghost faces; `kernel_g2p_double_layer2d/3d` uses final phase velocities and accumulated accelerations for PIC/FLIP and samples the accepted pressure. | Updated particle velocities; solid particles advance here, fluid advection is disabled because stage 1 already moved them. |
| 9. Sampling and constraints | Optional (SHIFT-6)–(SHIFT-8) correct water-volume sampling, then constrain fluid particles to admissible solid/domain regions. | Next accepted particle geometry and interface state. These sampling shifts are distinct from pressure and physical advection. |

For optional water-volume sampling correction, first subtract porosity times available moving-solid capacity. Differentiate those errors with fixed phase volume, then minimize their linearized square along the gradient to obtain the sampling shift.

```math
e_i=\sum_{p\in f}N_{pi}\epsilon_pV_p-\epsilon_iC_i(t) \tag{SHIFT-6}
```

Here $`e_i`$ two-phase water-volume sampling error, $`C_i(t)`$ integral of $`N_i`$ over the domain excluding moving solid and $`\epsilon_i`$ target porosity. Finite moving-solid capacity must be included.

```math
J_{i,p}=\epsilon_pV_p\nabla N_{pi} \tag{SHIFT-7}
```

Here $`J`$ is the sampling-error positional Jacobian, not a deformation determinant; phase volume and capacity are held fixed during the positional linearization.

```math
\Delta\boldsymbol x^*=-s\frac{g^Tg}{2\|Jg\|^2}g \tag{SHIFT-8}
```

Here $`g`$ is the gradient of the corresponding squared sampling-error objective and $`s`$ selected relaxation. Substitute the linearized errors along the negative gradient and minimize the resulting quadratic to obtain this step; degenerate denominator gives no step.

### 8. Mixed displacement–pressure consolidation

The static two-phase branch solves skeleton equilibrium and a Darcy volume
constraint simultaneously, rather than advancing an independent fluid inertia.
Incompressible grains give porosity from total skeleton volume; prescribed
pressure and zero/distributed discharge are distinct boundary conditions.

Grain conservation determines current porosity. Insert effective-minus-pore stress into skeleton equilibrium; integrate logarithmic volume change and Darcy discharge over the same step for the pressure residual. The unresolved pressure projection adds its stated stabilization.

```math
\epsilon=1-(1-\epsilon_0)/J \tag{ST-1}
```

Here $`\epsilon_0`$ reference porosity, $`J`$ total positive skeleton determinant and $`\epsilon`$ current porosity. The branch requires admissible phase fractions as well as positive total volume.

```math
r_{u,i}=\sum_pV_p[-(\boldsymbol\sigma_p^{\prime}-p_p\boldsymbol I)\boldsymbol g_{pi}+N_{pi}\rho_{m,p}\boldsymbol g] \tag{ST-2}
```

Here $`r_{u,i}`$ is static nodal force imbalance, $`V_p`$ current volume, $`\boldsymbol g_{pi}`$ the branch’s mapped stencil gradient, $`\rho_{m,p}`$ phase-weighted mixture density and $`\boldsymbol g`$ gravity. The dynamic option subtracts particle-quadrature inertia and damping with the Newmark endpoint values.

```math
r_{p,i}=\sum_pV_p[N_{pi}\ln(J_p^{n+1}/J_p^n)+\Delta t\,\mathcal K\boldsymbol g_{pi}\cdot\nabla_hp_p^{n+1}]+s_i \tag{ST-3}
```

Here $`r_{p,i}`$ integrated volume-balance residual, $`\mathcal K`$ configured Darcy mobility and $`s_i`$ pressure-projection stabilization. Integrate volume rate over the step, substitute Darcy flux and integrate its divergence by parts to obtain this logarithmic-volume approximation. This implemented Darcy term contains no gravitational hydraulic-head correction.

```math
s_i=\sum_p\frac{V_p}{2\mu}(N_{pi}-\overline N_{pi})[(p_p-\overline p_p)^{n+1}-(p_p-\overline p_p)^n] \tag{ST-4}
```

Here $`\overline N_{pi}`$ is the cell-averaged pressure basis and $`\overline p_p`$ its pressure projection; $`\mu`$ shear modulus. This static pressure-projection stabilization penalizes only unresolved pressure increments. The dynamic variant uses the corresponding endpoint pressure-rate difference instead.

The branch computes its mapped gradient by applying the inverse incremental
map to its stored gradient vector. For column-vector physical gradients the
continuum chain rule instead requires the inverse transpose, as used in the
general spatial derivation above; the static stencil should therefore not be
read as a general proof of finite-shear covariance. The mixed matrix is the
Jacobian of the actual residuals, including changing volume, porosity, gradients
and stabilization. Newton solves both displacement and pressure corrections,
then commits their histories together; it does not substitute a MAC projection.

### 9. Grid contact and outer boundary conditions

Construct a multi-body grid normal from deposited volume gradients and a reduced mass from both body masses. The closing normal impulse removes relative normal velocity; a tangential trial removes the remaining slip and Coulomb return limits it.

```math
\boldsymbol g_i^a=\sum_{p\in a}V_p\boldsymbol G_{pi} \tag{GRIDC-1}
```

Here $`a=1,2`$ labels contacting grid bodies and $`\boldsymbol g_i^a`$ their volume-gradient sums.

```math
\boldsymbol n_i=(\boldsymbol g_i^1-\boldsymbol g_i^2)/\|\boldsymbol g_i^1-\boldsymbol g_i^2\| \tag{GRIDC-2}
```

Here $`\boldsymbol n_i`$ grid contact normal; its orientation is paired with the closing test below. A vanishing difference cannot define a direction.

```math
m_i^*=m_i^1m_i^2/(m_i^1+m_i^2) \tag{GRIDC-3}
```

Here $`m_i^1,m_i^2>0`$ deposited body masses and $`m_i^*`$ reduced grid-contact mass.

```math
\boldsymbol f_{n,i}=\frac{m_i^*}{\Delta t}[(\boldsymbol v_i^1-\boldsymbol v_i^2)\cdot\boldsymbol n_i]\boldsymbol n_i\quad((\boldsymbol v_i^1-\boldsymbol v_i^2)\cdot\boldsymbol n_i>0) \tag{GRIDC-4}
```

Here $`\boldsymbol v_i^a`$ body-grid velocities; the stated orientation makes a positive relative normal component closing. Equal/opposite normal impulses remove that component; opening contact gives zero.

```math
\boldsymbol f_{t,i}^{tr}=\frac{m_i^*}{\Delta t}(\boldsymbol v_i^1-\boldsymbol v_i^2)-\boldsymbol f_{n,i} \tag{GRIDC-5}
```

Here $`\boldsymbol f_{t,i}^{tr}`$ full tangential sticking-force proposal after removing the normal part.

```math
\boldsymbol f_{t,i}=\min\left(1,\frac{\mu\|\boldsymbol f_{n,i}\|}{\|\boldsymbol f_{t,i}^{tr}\|}\right)\boldsymbol f_{t,i}^{tr} \tag{GRIDC-6}
```

Here $`\mu`$ friction coefficient. Zero tangential proposal gives zero force directly; otherwise this return enforces the Coulomb limit.

The geometric-contact variant modifies its local response by a dimensionless distance function and correction factor. Absorbing boundaries instead split motion into normal/tangential components and prescribe outgoing-wave traction; periodic boundaries identify translated copies. These are separate boundary models.

```math
d^*=\begin{cases}|1-2[-d_e/(1.25h)]^{0.58}|,&d_e\leq0,\\|2[d_e/(1.25h)]^{0.58}-1|,&d_e>0,\end{cases} \tag{GRIDC-7}
```

Here $`d_e`$ signed local geometric-contact distance, $`h`$ grid spacing and $`d^*`$ dimensionless geometric scaling argument used by the geometric grid-contact variant.

```math
\chi_g=[1-\alpha_g(d^*)^{\beta_g}]/[1+\alpha_g(d^*)^{\beta_g}] \tag{GRIDC-8}
```

Here $`\alpha_g,\beta_g`$ geometric-contact parameters and $`\chi_g`$ its selected correction factor. This branch is separate from the plain impulse/Coulomb rule.

```math
\boldsymbol v_n=(\boldsymbol v\cdot\boldsymbol n)\boldsymbol n \tag{BOUND-2}
```

Here $`\boldsymbol n`$ boundary unit normal. The complementary tangential velocity is the full vector minus this projection; displacement uses the same decomposition.

```math
\boldsymbol t_{abs}=-\rho[a c_p\boldsymbol v_n+b c_s\boldsymbol v_t+(c_p^2/\delta)\boldsymbol u_n+(c_s^2/\delta)\boldsymbol u_t] \tag{BOUND-1}
```

Here $`\rho`$ boundary density, $`c_p,c_s`$ compression/shear wave speeds, $`a,b`$ damping weights, $`\delta`$ boundary layer length and subscripts $`n,t`$ normal/tangential components of velocity/displacement. This absorbing traction assumes the local outgoing-wave approximation, rather than a traction-free surface.

```math
\boldsymbol x^+=\boldsymbol x^-+L_a\boldsymbol e_a \tag{BOUND-3}
```

Here $`L_a`$ periodic domain length in direction $`\boldsymbol e_a`$. Periodic copies retain the same velocity; paired boundary force/momentum contributions add before normalized transfer.

<a id="15-soft-particle-lsmpm-and-level-set-transport"></a>

### 10. Soft-particle mechanics and moving level-set surface

#### 10.1 Material motion and interface evolution

A soft body uses reference-gradient mechanical quadrature and a separate contact surface representation. Assemble bulk and contact forces, advance the additive reference material map with mechanical-grid velocity, and evaluate accepted kinetic, elastic and gravity energies.

```math
\boldsymbol f_i=\sum_p[N_{pi}m_p\boldsymbol g-V_{p0}\boldsymbol P_p\nabla_0N_{pi}+N_{pi}\boldsymbol f_p^{contact}+N_{pi}\boldsymbol f_p^{ext}] \tag{SOFTMECH-1}
```

Here $`i,p`$ reference-grid node/material sample, $`m_p,V_{p0}`$ fixed mass/reference volume, $`\boldsymbol P_p`$ first Piola stress and $`\boldsymbol f_p^{contact},\boldsymbol f_p^{ext}`$ particle force resultants. Reference lumped mass is (MPM-17) with reference weights.

```math
\dot{\boldsymbol F}_p=\sum_i\boldsymbol v_i(\nabla_0N_{pi})^T \tag{SOFTMECH-2}
```

Here $`\boldsymbol v_i`$ current mechanical-grid velocity and $`\nabla_0N_{pi}`$ fixed template-reference gradient. Differentiating the TL position map in physical time gives this additive rate.

```math
\boldsymbol F_p^{n+1}=\boldsymbol F_p^n+\Delta t\dot{\boldsymbol F}_p \tag{SOFTMECH-3}
```

Here the selected explicit velocity stage determines the rate. The update is additive in the reference map; it is not the multiplicative UL rate evaluated with reference gradients.

```math
T=\tfrac12\sum_pm_p\|\boldsymbol v_p\|^2 \tag{SOFTMECH-4}
```

Here $`T`$ total particle kinetic energy and $`\boldsymbol v_p`$ accepted particle velocity, not auxiliary SDF-grid transport velocity.

```math
U=\sum_pV_{p0}\Psi(\boldsymbol F_p) \tag{SOFTMECH-5}
```

Here $`U`$ elastic body energy and $`\Psi`$ reference-volume density. Each particle contribution uses its own positive material map and constitutive law.

```math
\Pi_g=-\sum_pm_p\boldsymbol g\cdot\boldsymbol x_p \tag{SOFTMECH-6}
```

Here $`\Pi_g`$ gravitational potential under constant gravity and $`\boldsymbol x_p`$ current accepted position. Its negative position derivative is the gravitational force.

```math
E_{mech}=T+U+\Pi_g+E_{damp} \tag{SOFTMECH-7}
```

Here $`E_{damp}`$ accumulated dissipated-energy diagnostic under the recorder’s sign convention. Including it is an energy-accounting diagnostic; damping is not recoverable elastic storage and contact/external work remains separately accounted.

The material surface is the zero contour of a negative-inside field. Requiring that contour to move with the reconstructed material velocity gives physical level-set transport. Its two numerical representations below approximate this same motion; they do not add a second momentum update.

```math
\Gamma(t)=\{\boldsymbol x:\phi(\boldsymbol x,t)=0\} \tag{EVOL-1}
```

Here $`\Gamma(t)`$ deformable material surface, $`\phi`$ its negative-inside level-set field and $`t`$ physical time. The current field is distinct from immutable initial template data.

```math
\partial_t\phi+\boldsymbol u\cdot\nabla\phi=0 \tag{EVOL-2}
```

Here $`\boldsymbol u`$ the mechanically reconstructed surface transport velocity. Differentiate the zero level along a moving material point to derive this advection equation. It is the incremental alternative to total inverse-map reconstruction, not an additional deformation solve.

#### 10.2 Total inverse-map reconstruction

Use immutable initial SDF data instead of repeatedly resampling the previous
transported field. The following local projection is evaluated after an
accepted mechanical step; it introduces no second momentum integration.

Express initial and accepted particle positions in their body frames. A first-order inverse material patch follows from the accepted deformation inverse. Project those patches and their gradients to the SDF grid, then sample the immutable initial field and apply inverse-normal-stretch distance scaling.

```math
\boldsymbol X_p=R_0^T(\boldsymbol x_{p0}-\boldsymbol c_0)/s_b \tag{SOFTMPM-1}
```

Here $`R_0,\boldsymbol c_0`$ initial body frame/center, $`s_b>0`$ fixed template scale and $`\boldsymbol x_{p0}`$ initial material-point position. $`\boldsymbol X_p`$ is unscaled initial template coordinate.

```math
\boldsymbol x_p^{loc}=R^T(\boldsymbol x_p-\boldsymbol c)/s_b \tag{SOFTMPM-2}
```

Here $`R,\boldsymbol c`$ current body frame/center and $`\boldsymbol x_p`$ accepted current position. This coordinate has the same template scaling as the initial coordinate.

```math
B_p=R_0^T\boldsymbol F_p^{-1}R \tag{SOFTMPM-3}
```

Here $`\boldsymbol F_p`$ total material deformation gradient and $`B_p`$ its inverse map in initial/current local frames. The common constant template scale cancels.

```math
\boldsymbol X_g=\frac{\sum_p\omega_{gp}[\boldsymbol X_p+B_p(\boldsymbol x_g-\boldsymbol x_p^{loc})]}{\sum_p\omega_{gp}} \tag{SOFTMPM-4}
```

Here $`\boldsymbol x_g`$ current local SDF-grid coordinate and $`\omega_{gp}=m_pN_{gp}`$ projection weight. First-order Taylor expansion of each inverse material patch, followed by mass-weighted projection, gives the reconstructed initial coordinate.

```math
B_g=\frac{\sum_p\omega_{gp}B_p}{\sum_p\omega_{gp}} \tag{SOFTMPM-5}
```

Here $`B_g`$ is the projected inverse-gradient estimate on positive support. It need not equal the derivative of the interpolated inverse-coordinate field under nonuniform deformation.

```math
\phi_g=\frac{\phi_{init}(\boldsymbol X_g)}{\|B_g^T\boldsymbol n_0(\boldsymbol X_g)\|} \tag{SOFTMPM-6}
```

Here $`\phi_{init}`$ immutable initial template SDF and $`\boldsymbol n_0`$ its normalized initial gradient. The denominator is inverse normal stretch from the pullback chain rule. The correction is exact for affine deformation of a plane with exact reference data; curved/nonuniform fields retain approximation error.

Extend supported inverse-map patches into the required halo before sampling.
Unsupported exterior values use their classified positive cap; the far field
is not guaranteed to be Euclidean distance. Invalid particle/inverse maps and
an interior cut by the support halo are failures. Optional redistance and
uniform volume shifts modify the reconstructed current field, never the
immutable initial template. Normal evaluation differentiates the reconstructed
field, rather than assuming the projected inverse gradient is exact.

#### 10.3 Incremental physical-time transport

The incremental alternative integrates (EVOL-2) with mechanically projected
velocity held fixed over the transport interval. Coordinates, velocity and
spacing use the same unscaled body frame. The [level-set spatial operators](../levelset/README.md)
provide multilinear sampling and sign-selected derivatives; the soft-body
transport stages are as follows.

For MacCormack, let $`\mathcal A_{\Delta t}`$ denote the midpoint-backtraced
interpolant (LS-10)–(LS-11), and reverse its signed duration for the forward
trace. First predict the transported field, then transport that prediction
backward in physical time to estimate round-trip interpolation error:

```math
\phi^*=\mathcal A_{\Delta t}[\phi^n] \tag{EVOLT-1}
```

Here $`n`$ is the old transport level, $`\Delta t`$ the accumulated physical transport interval, $`\phi^*`$ the semi-Lagrangian prediction and $`\mathcal A`$ the stated frozen-velocity interpolation operator.

```math
\phi^{back}=\mathcal A_{-\Delta t}[\phi^*] \tag{EVOLT-2}
```

Here $`\phi^{back}`$ is the reverse-transported prediction. Both traces use the same projected velocity; the negative duration reverses transport without reversing mechanics.

Add half the round-trip error to the prediction, then clamp to the old departure-cell range. This bounds interpolation overshoot; the clamp can reduce formal order near extrema.

```math
\phi_i^{n+1}=\operatorname{clip}\!\left[\phi_i^*+\tfrac12(\phi_i^n-\phi_i^{back}),m_i^n,M_i^n\right] \tag{EVOLT-3}
```

Here $`i`$ is an arrival grid node and $`m_i^n,M_i^n`$ the minimum/maximum old-field values at corners of its backtraced departure cell. Both forward and backward queries require valid supported grid bounds.

For WENO5, substitute its sign-selected reconstructed derivatives into the operator (LS-5). Full stencils use fifth-order reconstruction; near the stored grid edge the implemented derivative becomes a first-order one-sided difference. Nodes without positive projected velocity support have zero transport right-hand side. Advance this operator with SSP-RK3 on each physical substep:

```math
\phi^{(1)}=\phi^n+\delta t\,L_h(\phi^n) \tag{EVOLT-4}
```

Here $`L_h`$ is the upwind transport operator using the current body-frame projected velocity, $`\delta t`$ one physical substep and $`\phi^{(1)}`$ its first stage. The superscript $`n`$ now labels the beginning of that substep.

```math
\phi^{(2)}=\tfrac34\phi^n+\tfrac14[\phi^{(1)}+\delta t\,L_h(\phi^{(1)})] \tag{EVOLT-5}
```

Here $`\phi^{(2)}`$ is the second stage and $`\phi^n`$ the unchanged beginning-of-substep reference field. Evaluate the spatial operator on the first-stage field before combining.

```math
\phi^{n+1}=\tfrac13\phi^n+\tfrac23[\phi^{(2)}+\delta t\,L_h(\phi^{(2)})] \tag{EVOLT-6}
```

Here $`\phi^{n+1}`$ is the completed substep. The third operator evaluation uses the second-stage field, while velocity and its support remain frozen.

Choose an integer number of substeps from the largest supported directional Courant sum, then divide the accumulated interval equally among them:

```math
N_{sub}=\max\!\left(1,\left\lceil\frac{\Delta t}{C_{max}}\max_i\frac{\sum_k|u_{i,k}|}{h_i}\right\rceil\right) \tag{EVOLT-7}
```

Here $`N_{sub}`$ is the substep count, $`C_{max}>0`$ the selected Courant cap, $`u_{i,k}`$ projected velocity component and $`h_i>0`$ body-frame grid spacing. Set $`\delta t=\Delta t/N_{sub}`$ and repeat the three stages; this transport subcycling does not advance mechanical state again.

#### 10.4 Distance maintenance and represented volume

Optional redistancing follows either total reconstruction or incremental transport. Freeze the current pre-redistance sign and evolve a separate pseudo-time PDE:

```math
\partial_\tau\phi+S(\phi_0)(\|\nabla\phi\|-1)=0 \tag{EVOL-3}
```

Here $`\tau`$ auxiliary redistancing time and $`\phi_0`$ current field frozen before redistance. It restores distance scaling; it does not advance material momentum or constitutive time.

```math
S(\phi_0)=\phi_0/\sqrt{\phi_0^2+h^2\|\nabla\phi_0\|^2} \tag{EVOL-4}
```

Here $`h`$ local level-set spacing and $`S`$ the frozen regularized sign. Use the same frozen field in numerator and gradient denominator.

The soft-particle PDE redistance uses sign-selected one-sided ENO2
derivatives rather than the centered geometric normal. Insert those derivatives
into a Godunov gradient norm and advance pseudo-time explicitly:

```math
G_i^2=\sum_k\begin{cases}\max\!\left([\max(D_k^-\phi_i,0)]^2,[\min(D_k^+\phi_i,0)]^2\right),&\phi_{0,i}\geq0,\\\max\!\left([\min(D_k^-\phi_i,0)]^2,[\max(D_k^+\phi_i,0)]^2\right),&\phi_{0,i}<0,\end{cases} \tag{REINIT-1}
```

Here $`G_i\geq0`$ is the upwind gradient magnitude, $`i`$ a level-set node, $`k`$ a Cartesian direction and $`D_k^-,D_k^+`$ the ENO2 left/right derivatives of the current pseudo-time field. The sign branch uses frozen pre-redistance data $`\phi_0`$.

```math
\phi_i^{\ell+1}=\phi_i^\ell+\Delta\tau\,S(\phi_{0,i})(1-G_i)\quad(\Delta\tau=c_\tau h) \tag{REINIT-2}
```

Here $`\ell`$ counts pseudo-time iterations, $`c_\tau>0`$ is the selected dimensionless pseudo-step factor, $`h`$ level-set spacing and $`S`$ is (EVOL-4) evaluated from the frozen field and its reference gradient. This is forward Euler applied to (EVOL-3), not another physical-time transport.

Only the selected narrow band is updated. Nodes on a frozen sign-changing edge keep their original values, near-zero reference nodes remain zero, and a trial that changes phase sign restores the reference value. These interface-locking rules constrain the PDE discretization; they are distinct from a subsequent uniform volume shift.

If volume correction is selected, impose the represented-volume target through one uniform field shift. Differentiate that volume in the shift to obtain interface sensitivity, then insert the negative sensitivity in Newton’s root update. Redistance and shifts modify current geometry only; initial template data and constitutive history remain unchanged.

```math
V(c)=\int H_\varepsilon[-(\phi+c)]\,dV=V_{target} \tag{EVOL-5}
```

Here $`c`$ uniform field shift, $`H_\varepsilon`$ regularized positive Heaviside, $`\varepsilon`$ smoothing width and $`V_{target}`$ prescribed represented volume. Negative-inside occupancy is selected by the negated field.

```math
A_\Gamma(c)=\int\delta_\varepsilon(\phi+c)\,dV \tag{EVOL-6}
```

Here $`\delta_\varepsilon`$ derivative of the regularized Heaviside and $`A_\Gamma`$ the positive interface sensitivity. Differentiating represented volume with respect to the uniform shift gives its negative.

```math
c_{k+1}=c_k+[V(c_k)-V_{target}]/A_\Gamma(c_k) \tag{EVOL-7}
```

Here $`k`$ volume-correction iteration. Insert the preceding volume derivative into Newton’s scalar root update to obtain the plus sign; safeguard the step on supported nonzero interface area.

### 11. Implicit surface contact

Interpolate each contact site from the frozen step support before composing the continuum incremental potential with barrier and lagged friction. Differentiate the full composition to obtain the grid Newton system. The [shared contact law](../physics_model/contact_model/README.md) supplies scalar derivatives and the [collision theory](../contact_detection/README.md) supplies swept clearance; physical nonassociated/friction paths retain their residual formulation.

```math
\boldsymbol x_s(\boldsymbol u)=\boldsymbol x_s^n+\sum_iN_{si}\boldsymbol u_i \tag{MPIPC-1}
```

Here $`s`$ implicit contact sample, $`N_{si}`$ fixed step support and $`\boldsymbol u_i`$ grid displacement. Its linear map pulls shared contact derivatives into grid unknowns.

```math
\Pi_{IPC}=\Pi_{MPM}+\sum_cA_cb(d_c^2-d_{min}^2)+\Pi_f \tag{MPIPC-2}
```

Here $`c`$ contact stencil, $`A_c`$ geometric measure, $`b`$ shifted barrier and $`\Pi_f`$ frozen-frame friction potential. This expression applies to the potential inner solve; physical nonassociated/friction residuals retain their own force formulation.

```math
(H_{MPM}+H_{IPC}+H_f)\Delta\boldsymbol u=-(g_{MPM}+g_{IPC}+g_f) \tag{MPIPC-3}
```

Here $`g`$ and $`H`$ are gradient and tangent contributions of the preceding potential terms. Differentiate the composed potential and linearize stationarity to obtain this Newton equation, with material/contact feasible line search.

### 12. Explicit step restrictions and implicit admissibility

After selecting the physical model and discretization, combine the wave, advection and diffusion restrictions with any contact/drag/capillary restriction. A common timestep must satisfy every active explicit restriction. Implicit integration still requires positive material maps, collision clearance and actual convergence.

```math
\Delta t\leq C\min_p\frac{h_p}{c_p+\|\boldsymbol v_p\|} \tag{MPM-102}
```

Here $`C\in(0,1)`$ is a chosen explicit stability factor, $`h_p`$ local grid scale and $`c_p`$ the relevant elastic/acoustic wave speed. This bound applies to explicit wave propagation, not incompressible pressure propagation.

```math
\Delta t_{adv}\leq C_{CFL}h_{min}/\max_p\|\boldsymbol v_p\| \tag{STEP-1}
```

Here $`C_{CFL}`$ selected advection factor, $`h_{min}`$ grid scale and $`\boldsymbol v_p`$ material velocity. Stationary advection gives no finite restriction of this form.

```math
\Delta t\lesssim C_\nu h^2/\nu \tag{MPM-103}
```

Here $`\nu=\mu_f/\rho_f`$ is kinematic viscosity and $`C_\nu`$ depends on dimension and the explicit viscous stencil. Explicit drag, contact, capillarity and prescribed motion can impose additional smaller limits. Implicit stepping still requires convergence, collision clearance and positive material determinants.

```math
\Delta t_\nu\leq h_{min}^2/(2d\nu_{max}) \tag{STEP-2}
```

Here $`d`$ dimension and $`\nu_{max}`$ maximum kinematic viscosity. This is the standard centered-Laplacian forward-Euler diffusion bound; the selected viscous stencil may require a tighter restriction.

### 13. Computational sequence and equation correspondence

The two-phase stages are expanded in sections 6 and 7.

| Branch / actual stage | Read and evaluate | Write and next consumer |
| --- | --- | --- |
| Explicit solid 1: transfer | `usl_updating`, `usf_updating`, `musl_updating` or `affine_updating` builds UL current/TL reference support (MPM-8)–(MPM-16), applies hanging constraints (MPM-30)–(MPM-31), (ADAPT-1)–(ADAPT-4), and maps mass/momentum (MPM-17), (MPM-20). | Normalized old grid velocity and saved pre-force field for PIC/FLIP. APIC includes the particle affine velocity term in P2G. |
| Explicit solid 2: stress ordering | USF integrates strain/stress (MPM-25), (MPM-36) before force; USL does so after its updated grid motion. MUSL remaps updated particle momentum for its strain stage. | The stress stage required by the selected scheme; these are different schedules, not aliases for always using old stress. |
| Explicit solid 3: force/grid motion | Assemble UL (MPM-18) or TL (MPM-26), external/traction force, damping (DAMP-1), and selected contact/boundary impulses (GRIDC-1)–(GRIDC-8), (BOUND-1)–(BOUND-3); advance (MPM-32)–(MPM-33). | Updated constrained grid velocity and acceleration, ready for particle transfer and the scheme's remaining strain stage. |
| Explicit solid 4: transfer/geometry | PIC/FLIP uses (TR-2)–(TR-3); affine reconstruction uses (MPM-21)–(MPM-23). Advance particle position (MPM-34), map/volume (MPM-35), (TR-4), and selected volumetric regularization (VOL-1)–(VOL-8). | New particle motion, volume and material state for the next step. The selected UL or reference-gradient TL update determines the actual map formula. |
| Implicit solid 1: prepare trial | Save accepted particle/material state, map grid mass/motion, fix attempted-step support and build Newmark reference (MPM-37)–(MPM-39). | Trial grid displacement; UL/TL trial maps are (MPM-40)/(MPM-41). |
| Implicit solid 2: assemble/solve | Reevaluate material from accepted history at each trial; assemble actual inertia/material/load residual (MPM-43), tangent and optional interface composition (MPIPC-1)–(MPIPC-3). Solve (MPM-44), test feasible trials (MPM-45) and reevaluate physical residual/merit. | A nonlinear iterate, not an accepted particle step. MatrixFree/COO/HashTriplet choices must represent their selected material operator without changing its force definition. |
| Implicit solid 3: acceptance | Check force, represented correction and any friction/material outer consistency; recover endpoint motion from Newmark and transfer to particles once. | Commit position, velocity and constitutive/contact history together, or restore the complete accepted state before retry. |
| Single-fluid MAC 1: geometry | `fdm_discretization_pcg/mgpcg` updates solid face/IBM geometry, performs particle-to-face transfer and reconstructs fluid SDF/cut-cell data (MPM-53)–(MPM-55), (IBM-1)–(IBM-3). | Old MAC velocities, active fluid geometry and prescribed solid face motion for both prediction and projection. |
| Single-fluid MAC 2: predictor | Apply gravity (MPM-56), evaluate all viscous component increments from one stage (MPM-57), execute the external fluid-particle callback, then apply IBM source (IBM-4), (MPM-58) and predictor boundaries. | Final pre-pressure face velocity. Coupled force callbacks execute at this stage, not after particle advection. |
| Single-fluid MAC 3: pressure | Assemble the selected regular/cut/coupled operator for (MPM-60), solve/check its linear system, apply the matching correction (MPM-59), then restore final face conditions. | Final pressure/velocity and accumulated returned coupling load. Boundary coefficients in assembly and correction must match. |
| Single-fluid MAC 4: particle update | `compute_particle_kinematics` transfers final velocity/acceleration and advects particles (MPM-61). Optional density projection (MPM-62)–(MPM-64) and shifting (SHIFT-1)–(SHIFT-5) follow, then particle boundary constraints. | Accepted fluid particles for the next step; sampling shifts do not repeat physical advection. |
| Single-layer two-phase | Execute the nodal drag/pressure stages in 6.2, or the storage/Darcy stages in 6.3. | Particle phase velocities, pressure and skeleton-advected shared position. |
| Double-layer two-phase | Execute the forced predictor, pressure defect correction and G2P stages in 7.1–7.3. | Final phase fields; fluid advection occurs once at step start. |
| Mixed consolidation | `solve_current_step` builds trial volume/porosity (ST-1), both residuals (ST-2)–(ST-3) and pressure stabilization (ST-4), differentiates that actual mixed system, solves a common displacement/pressure increment and tests admissibility/convergence. | Commit both fields/history together in `commit_step`; this branch does not invoke a MAC or independent fluid-inertia projection. Its mapped-gradient limitation remains as stated in section 8. |
| Soft mechanics | Assemble reference-grid force (SOFTMECH-1), advance velocity/material map (SOFTMECH-2)–(SOFTMECH-3), and evaluate accepted energy (SOFTMECH-4)–(SOFTMECH-7). | Current mechanical particles and contact trace for the scheduled surface update. Mechanical and SDF grids are distinct. |
| Soft surface: `advance_soft_levelset_transport` | Accumulate elapsed physical interval. When the surface schedule is due, reconstruct the total inverse map (SOFTMPM-1)–(SOFTMPM-6), or project velocity and apply MacCormack (EVOLT-1)–(EVOLT-3)/SSP-RK3 (EVOLT-4)–(EVOLT-7); check support/departure bounds. | Updated current field; reset the elapsed transport counter after that update. No second momentum solve occurs. |
| Soft distance/volume maintenance | Test redistance need and apply (EVOL-3)–(EVOL-4), (REINIT-1)–(REINIT-2) on its frozen reference. If due, solve uniform volume shift (EVOL-5)–(EVOL-7). | Final current surface, leaving immutable template and material history untouched by these geometric corrections. |

Output reads accepted state. Invalid geometry, nonfinite response, exhausted
capacity and failed pressure/nonlinear convergence remain failures under the
selected engine's checks, rather than alternative converged material states.

## Grid-based example

```python
import geotaichi as gt

gt.init(dim=2, arch="gpu", default_fp="float32", log=False)

mpm = gt.MPM(log=False)
mpm.set_configuration(
    dimension=2,
    domain=[1.0, 0.6],
    gravity=[0.0, -9.81],
    mapping="MUSL",
    shape_function="Linear",
    solver_type="Implicit",
    configuration="ULMPM",
    material_type="Solid",
    visualize=False,
    log=False,
)
mpm.set_implicit_solver_parameters(
    assemble_type="HashTriplet",
    quasi_static=False,
    max_iteration_number=20,
    residual_tolerance=1.0e-6,
)
mpm.set_solver(
    solver={
        "Timestep": 1.0e-4,
        "SimulationTime": 0.1,
        "SaveInterval": 1.0e-2,
        "SavePath": "OutputData/mpm_case",
    },
    log=False,
)
mpm.memory_allocate(
    memory={
        "max_material_number": 1,
        "max_particle_number": 100000,
        "max_constraint_number": {"max_displacement_constraint": 10000},
    },
    log=False,
)
mpm.add_material(
    model="DruckerPrager",
    material={
        "MaterialID": 1,
        "Density": 2500.0,
        "YoungModulus": 1.0e6,
        "PoissonRatio": 0.3,
        "Friction": 30.0,
        "Cohesion": 0.0,
        "Dilation": 0.0,
    },
)
mpm.add_element({"ElementType": "Q4N2D", "ElementSize": [0.02, 0.02]})
# Add a region, particle body, and boundary conditions before running.
mpm.run()
```

The dictionary input format is retained for compatibility with existing
GeoTaichi cases. The linked Python examples demonstrate the supported solver configurations; tests are separate verification and integration checks.

Explicit infinitesimal-strain `DruckerPrager`, `MohrCoulomb`, and
`ModifiedCamClay` accept `RateDependent=True` with the granular $`\mu(I)`$ law:

```python
material.update(
    RateDependent=True,
    StaticFriction=30.0,
    DynamicFriction=45.0,
    AverageDiameter=0.002,
    GrainDensity=2650.0,
    InertialNumber=0.03,
    eps=0.0,
)
```

The constitutive update solves for the plastic shear rate and updated pressure
together. MCC applies the rate increment through its critical stress ratio;
this extension requires calibration for the intended material. An implicit
global solver and other solids without this extension reject the flag.
See the [rate-dependent material contract](../physics_model/constitutive_model/README.md#regularized-granular-mui-rheology)
for the equations, defaults, supported local integrators and state variables.

## Particle construction and implicit examples

Particle-coordinate models construct material points through `create_body()` and
pass the populated body to `add_body()`. The solver infers the required state
and engine from that input; no implementation selector is needed. Region/template
models retain their existing construction lifecycle.

The example-backed implicit ULMPM materials include Neo-Hookean elasticity, finite-strain Drucker–Prager, and von Mises plasticity. The [implicit elastic bar](../../examples/mpm/ElasticBar/ImplicitBar.py) uses linear elasticity. Cross-solver contact is documented under [FEM–MPM](../fempm/README.md), [IGA–MPM](../igampm/README.md), and [MPM–ABD](../mpdem/README.md).

MPM IPC reserves particle--particle matrix blocks only for multiple MPM
bodies and ground blocks only when planes exist. It creates the standalone
system matrix on first use, so coupled assembly can use the MPM sources alone.

Finite-strain nonassociated Drucker–Prager accepts independent `DilationAngle`.
Standalone lagged IPC, FEM--MPM, IGA--MPM, and Particle-coordinate MPM--ABD enable the
physical nonsymmetric Newton map, including
the trial plastic-volume derivative, with BiCGSTAB and residual Armijo; they
do not use a material-consistency outer loop. Standalone lagged IPC uses the
free-force bound `1e-10 + 1e-8 * max(first_force_norm, 1)` in addition to its
configured correction-velocity tolerance; the first force reference persists
through all friction refreshes of the attempted step. Other finite-strain MPM consumers
retain their symmetric PCG contract by freezing the flow correction in each inner
potential. The outer material convergence test compares physical and inner
Kirchhoff stress, together with predicted plastic volume, rather than changes
of the correction alone.
Particle-local Aitken relaxation damps predictor updates; acceptance still
checks their unrelaxed physical mismatch. See the
[shared constitutive theory](../physics_model/constitutive_model/README.md#nonassociated-drucker--prager-and-symmetric-inner-solves).

The [axisymmetric annulus](../../examples/mpm/AxisyExample/axisymmetric_annulus.py) selects explicit or implicit time integration with `--solver explicit|implicit`. Its coordinates are `(r,z)` and require `radius > axis_offset`.

The standalone `ULIPCEngine` and `TLIPCEngine` wrappers default to inner
`residual=1e-8`, outer `friction_tolerance=1e-7`, and absolute
`linear_solver_tolerance=1e-12`. The outer default no longer inherits the
inner threshold. Explicit values take precedence; ordinary non-IPC MPM
defaults are unchanged.

Native implicit MPM forwards `linear_solver_relative_tolerance` to all three
device assembly routes: MatrixFree, COO, and HashTriplet. The linear threshold
is fixed at `max(residual_tolerance, linear_solver_relative_tolerance * initial_residual)`
for each solve; both tolerances retain their existing defaults.

Finite-strain implicit MPM accepts `linear_solver_tolerance` (absolute, default `1e-10`)
and `linear_solver_relative_tolerance` (default `0`) in `MPM.set_solver({...})`.
The IPC wrappers retain their absolute default `1e-12`; the relative keyword
also reaches IPC and Particle-coordinate MPM--ABD forward/adjoint solves. Explicit relative
values passed through `set_implicit_solver_parameters(...)` reach the finite-strain
child as well. Zero selects the other branch; both values cannot be zero.
`linear_solver_max_iters`, outer `residual`/`max_iters`, and IPC
`friction_tolerance`/`friction_max_iterations` remain independent controls.
An explicit absolute linear threshold without a relative key in the same call
selects absolute-only stopping, replacing any earlier relative setting. This
uses `residual_tolerance` for ordinary-material MPM and `linear_solver_tolerance` for finite-strain
MPM. Particle-coordinate MPM's outer `residual_tolerance` does not reset linear controls.

The linked implicit IPC examples describe accepted-state rollback and bounded timestep retry controls. These are solver-specific runtime options, not additional MPM formulations.

### Mixed finite-strain MPM (Newton Q1–P0 path)

`set_configuration(solver_type="Implicit", mixed=True)` selects a separate
velocity/stress formulation following [Daviet (2026)](https://research.nvidia.com/labs/prl/mixed_mpm/)
and [Newton implicit_mpm](https://github.com/newton-physics/newton/tree/679cd47d954ad42f6e04c2e0fa5b1024382afac5/newton/_src/solvers/implicit_mpm).
Use particle-coordinate bodies, Cartesian 2D plane strain or 3D, Q1 velocities
and P0 cell stresses. See the [finite-strain DP example](../../examples/mpm/MixedMPM/finite_strain_dp.py).
The material remains `FiniteStrainDruckerPragerModel`; its
`initialize_mixed_from_kwargs` and `integrate_mixed_stress` implement the
mixed Cauchy stress/plastic rate contract independently of its existing
multiplicative return mapping.

`MPM.add_material(material="DruckerPrager", young_modulus=..., density=...,
poisson_ratio=..., friction_angle=..., dilation_angle=..., cohesion=...)`
accepts angles in degrees, `0 <= dilation_angle <= friction_angle < 90`.
Dilation defaults to zero. Young's modulus may be positive infinity and
Poisson's ratio may equal 0.5 because this path uses compliance.
The DP law has no compressive cap, viscosity, softening or hardening.
`cohesion` is the physical geotechnical cohesion (Pa), not Newton's raw
`yield_stress` shear intercept. Friction and dilation use the same conversion
as the existing standard DP material. `yield_surface_type` (or `dpType`)
accepts `Circumscribed` (default), `MiddleCircumscribed` and `Inscribed`;
these select the existing Mohr–Coulomb-to-DP cone fit.
For the default circumscribed fit:

```math
f(\sigma)=\sqrt{J_2}+q_\phi I_1/3-k_\phi \leq 0 \tag{MIX-DP1}
```

Here `I1=tr(sigma)` is tension-positive and `J2=dev(sigma):dev(sigma)/2`.

```math
g(\sigma)=\sqrt{J_2}+q_\psi I_1/3 \tag{MIX-DP2}
```

Here `g` defines the nonassociated plastic flow direction on the smooth cone.

```math
q_\theta=\frac{6\sin\theta}{\sqrt{3}(3-\sin\theta)},\qquad \theta\in\{\phi,\psi\} \tag{MIX-DP3}
```

Here `phi` and `psi` are the physical friction and dilation angles.

```math
k_\phi=\frac{6c\cos\phi}{\sqrt{3}(3-\sin\phi)} \tag{MIX-DP4}
```

Here `c` is the physical cohesion in Pa. The corresponding hydrostatic tensile
apex is `c*cot(phi)` when `phi>0`. This retains the standard cohesive cone
instead of Newton's default zero-pressure tension cutoff. For `phi=0` the
model has no normal-stress bound and reduces to the standard frictionless DP
limit. The mixed compliance and local solver remain Newton's formulation;
the physical parameter conversion and cohesive apex are intentional choices.

Set `assemble_type="COO"` or `"HashTriplet"` in `set_solver`, or through
`set_implicit_solver_parameters`. HashTriplet is the default. Both store the
same stress Delassus operator; six stress components use two dense 3×3 blocks
per cell in HashTriplet. They use colored Gauss–Seidel, the spherical/deviatoric
majorizer, and the anisotropic local scalar root from Newton. There is no
Krylov/Newmark solve on this path. `max_iters=250` and `residual=1e-4` default
to Newton's iteration budget and maximum nodal strain-residual threshold.
Unlike Newton's capped-iteration acceptance, nonconvergence rejects the step.

APIC transfers are enabled by default; `set_solver({"velocity_projection": False})`
selects PIC. Particle quadrature volumes and masses stay fixed, as in Newton;
the tracked total deformation gradient does not rescale quadrature.
The Hencky compliance approximation, elastic-gradient update and spin match
Newton's `carry_residual_strain="none"` branch. Particle fields, total/elastic
gradients, APIC gradients and stress are committed only after a valid trial.
Invalid geometry or a particle leaving the background grid rejects the step;
this path does not copy Newton's strain/velocity clamping policies.
`initial_deformation_gradient` has shape `(particles, 3, 3)`, including in
2D, where it must preserve the out-of-plane plane-strain embedding.

The runtime engine is `engines/MixedImplicitEngine.py`. Tensor conversions
are the shared `tensor_to_db16` / `db16_to_tensor` in constitutive
`MaterialKernel.py`, not the ordinary Voigt conversions.
With compression-positive stress coordinates, the assembled equations are:

```math
\boldsymbol W=\boldsymbol C+\Delta t^2\boldsymbol B\boldsymbol M^{-1}\boldsymbol B^T \tag{MIX-1}
```

Here `M` is lumped nodal mass, `B` integrates symmetric velocity gradients
against cell stresses, and `C` integrates elastic compliance using particle
volumes. DB16 vector dots equal half tensor contractions, so both `B` and `C`
include the corresponding factor of two.

```math
\boldsymbol b=2\sum_p V_p\,\mathcal M(\log U_p^e)+\Delta t\,\boldsymbol B\boldsymbol v^\star \tag{MIX-2}
```

Here `M` in calligraphic notation is the DB16 mapping, `U_p^e` is the left
elastic stretch at the start of the step, and `v*` is the external-force
velocity predictor, including prescribed nodal velocities.

```math
\boldsymbol\varepsilon_{\mathrm p}^{\,\mathrm{int}}=\boldsymbol W\boldsymbol\tau+\boldsymbol b \tag{MIX-3}
```

Here `tau` represents minus the tension-positive Cauchy stress; the integrated
plastic increment satisfies the local DP complementarity/flow law.

```math
\boldsymbol v=\boldsymbol v^\star+\Delta t\,\boldsymbol M^{-1}\boldsymbol B^T\boldsymbol\tau \tag{MIX-4}
```

Constrained inverse-mass components are zero; prescribed values enter `v*`
before assembly. Direct `DirichletBoundary.value` therefore means velocity
(m/s) on this mixed path, while `NeumannBoundary.value` is force (N).
Particle pressure/traction records use the existing fixed reference areas.

Contact/coupling, adaptive/BlockScan grids, GIMP/B-spline bases, FLIP blending,
background damping, axisymmetry and quasi-static solves are not implemented.
The numerical loops and sparse assembly remain in Taichi fields. No Newton or
Warp runtime dependency is added.

Evidence: [local law tests](../../tests/unit/physics_model/materials/test_mixed_drucker_prager.py)
and [integration tests](../../tests/integration/mpm/test_mixed_mpm.py) cover
DB16, anisotropic nonassociated flow, dense assembly/matvec oracles,
COO/HashTriplet, changing active-cell counts, free fall, finite deformation,
incompressibility and rollback.
[Newton reference data](../../tests/data/mpm/newton_implicit_mpm.json) record
revision `679cd47d`, CPU/Warp 1.20.0 float32 outputs from six upstream test
functions (seven local inputs), nine additional physical-cohesion/angle inputs
run through Newton with equivalent yield parameters, and a two-step 3D APIC trajectory. GeoTaichi
CPU float64 agrees within the tests' float32 comparison tolerances; this does
not establish CUDA correctness or reproduce the paper's large benchmarks.

### State-dependent DP in coupled implicit ULMPM

Select the independent finite-strain model on the Particle-coordinate MPM child:

```python
mpm.add_material(
    model="StateDependentDruckerPrager",
    Density=1600.0, YoungModulus=60e6, PoissonRatio=0.3, Cohesion=3000.0,
    fai_c=30.0, e0=0.62, e_Tao=0.9, lambda_c=0.119, ksi=0.23,
    nd=1.7, nf=2.68, dpType="MiddleCircumscribed",
)
```

`fai_c` is the critical friction angle in degrees (`FrictionAngle` is an
alias). The other state-law parameters are dimensionless and each defaults
to 0.3; specify calibrated values. `e0` must be in [0.1, 1.5], `e_Tao` and
`ksi` positive, and `lambda_c`, `nd`, and `nf` nonnegative. Friction and
dilation evolve from void ratio and previous pressure; a constant
`DilationAngle` does not control this model. `MiddleCircumscribed` is its
default cone, matching the state-dependent small-strain model.

This model requires FEM--MPM, IGA--MPM, or 3D MPM--ABD IPC with Finite-strain implicit
ULMPM and the physical residual/BiCGSTAB route. Standalone stepping, TLMPM,
Native MPM, LSMPM, and parameter/history adjoints are unsupported. Accepted
history includes void ratio, total Jacobian, and frozen previous pressure;
VTU files include `void_ratio`. See the
[state law and consistent tangent](../physics_model/constitutive_model/README.md#state-dependent-finite-strain-drucker--prager).
Ordinary `DruckerPrager` retains its current defaults.

## Sensitive-clay paper validation

[Progressive sensitive-clay failure](../../examples/mpm/sensitive_clay/README.md)
uses a uniform 0.2 m 2D plane-strain grid for the current DP validation; no
`AdaptiveGrid` is configured in either initialization or failure. The paper
parameters are E=1 MPa, nu=0.33, density=2000 kg/m³, cohesion 20→4 kPa with
slope -50 kPa. Zero-friction/dilation `Inscribed` DP has sqrt(J2)=c, preserving
the pure-shear strength; its accumulated strain endpoint is 0.32. The paper
uses Tresca, so the general yield surfaces differ.
The `--material mc` control uses corrected zero-angle MC with Tresca shear
yield, its native smoothed potential and residual strain endpoint 0.32/sqrt(2),
on the same uniform grid and boundaries as DP. No adaptive switch is exposed.
Simulation, evaluation, comparison and ParaView rendering are separate scripts.
The example retains one DP and one MC main case at ground friction mu=0.3
in its own `OutputData/`; low-friction and superseded trials were removed.

Native axis-aligned `FrictionConstraint` projects the free grid velocity onto
a stationary unilateral wall, using the Coulomb normal impulse to bound the
tangential impulse. A separating node is unchanged; sticking does not reverse
tangential velocity. Both ordinary and contact grid nodes use the same
projection. `boundary.Norm` is the outward normal (e.g. `[0,-1]` for a 2D
floor). Velocity constraints applied afterwards override the corresponding
components. See `tests/unit/mpm/test_grid_wall_friction.py` for analytical
sliding, sticking, normal-axis and separation checks.

## Sparse and adaptive grids

Block-sparse storage is configured through `sparse_grid={...}`. Lightweight
supports BlockScan for explicit solids on regular 2D and 3D Cartesian grids
and on 2D axisymmetric grids. Use Linear, GIMP, or quadratic or cubic B-splines
with PIC/FLIP, Taylor, or Affine transfer. B-Bar is available with Linear and
GIMP. F-Bar is available with all four shape functions. Each step marks blocks
from the particle support without allocating per-particle shape or gradient
arrays. Adaptive elements rebuild
topology on device only when refinement changes. Level balance
uses at most `MaxLevel - 1` neighbor propagation passes. Node allocation visits
new refinement levels rather than enumerating every previously refined support;
unchanged topology retains its node and constraint tables. Particle marking,
counting, splitting, material regrouping, transfers and constitutive updates
remain device operations. Sparse capacity and adaptive constraint options should
be chosen before the engine is built.

Use `python tools/benchmarks/mpm/adaptive_topology_benchmark.py --cells 128 64`
for a warmed topology-only comparison with the retained host reference; use
`--cells 20 20 12` for 3D or `--mode bridging --max-level 1` for bridging.
The benchmark excludes JIT and the host reference's field transfers, and must
not be interpreted as a speedup for the entire simulation. Select the actual
backend with `--arch cpu|cuda|metal` and a supported `--fp f32|f64`.

### Multi-GPU MPM

Call `gt.init(arch="gpu", distributed=True)` before using CUDA in each process
launched by `torchrun`, then call `mpm.run()`. Initialization binds the process
to one CUDA GPU using `LOCAL_RANK` and starts an NCCL process group through
PyTorch with CUDA/NCCL support. If set, `CUDA_VISIBLE_DEVICES` determines the
GPU order. With `log=True`, rank 0 writes the daily log file. Call
`torch.distributed.destroy_process_group()` after the final run on each rank.
The explicit `run(distributed=True)` argument remains available for callers
that initialize the CUDA/NCCL runtime themselves. Each solver validates its
configuration at `run()`. Give each rank a disjoint, nonempty subset of the
initial particles and a distinct `SavePath`. Replicate the grid, solver settings,
materials, and grid boundary conditions. Use consistent body IDs and rigidity flags across shards. GIMP
and SmoothLinear require a uniform particle size per body. Particle data,
particle-local loads, and constitutive history stay on the owning rank.

| Path | Distributed options |
| --- | --- |
| `Normal` Cartesian UL | 2D and 3D. USL, USF, MUSL, Taylor and Affine. Standard integration, B-Bar, F-Bar, pressure smoothing, MLS, and Gauss quadrature. F-Bar uses Zhao cumulative-history projection for solids and single-phase fluids; Displacement F-Bar is an alias. |
| `Normal` Cartesian TL | 2D and 3D. Reference-grid mass, USL, USF, MUSL, Taylor and Affine. MLS, Gauss quadrature, B-Bar and F-Bar are unavailable on this path. |
| `Normal` axisymmetric UL | Standard integration, B-Bar, F-Bar and pressure smoothing. Axisymmetric Affine, MLS and Gauss quadrature are unavailable. |
| `Lightweight` UL | 2D Cartesian, 2D axisymmetric and 3D solid MPM. Grid contact, MLS, Gauss quadrature and F-Bar (including the displacement-name alias) is unavailable in distributed Lightweight. |

`Normal` supports MPMContact and GeoContact in 2D and 3D, and DEMContact in 2D.
Replicate the contact parameters and the moving DEMContact polygon. The
[MPDEM guide](../mpdem/README.md#runtime-and-ownership) covers 3D LSDEM coupling.
The usual single-device restrictions on basis, materials, and scheme
combinations still apply. MLS uses a quadratic or cubic B-spline.

Each rank stores the full dense grid. The ranks sum particle contributions
before grid normalization and integrate identical grid states. For TL, the
reference mass is assembled and summed once per run. Contact, MUSL remapping,
and stabilization exchange their additive fields at the corresponding stages.
The starting and adaptive time steps use the minimum across ranks. Grid output
contains a replica of the grid. Axisymmetric runs check particle radii on every
rank. Grid memory per rank and communication both grow with grid size.

Use `sparse_grid=False` on a regular grid. BlockScan, adaptive grids, THB,
implicit and Particle-coordinate MPM, free-surface detection, virtual particle traction,
dynamic insertion and interactive visualization are outside this mode.

Fixed-step solid ULMPM can resume with either `Normal` or `Lightweight`.
Recreate the model on the original set of ranks, set the original effective
step and a fresh per-rank `SavePath`, and call
`mpm.read_restart(index, shard_dir)` before `mpm.run()`.
Each rank reads its original shard at the same checkpoint index. Supply
`current_step=` for old files without a saved step count. The configured
`SimulationTime` is the absolute end time. Distributed restart currently
excludes adaptive time stepping, TLMPM, fluids, Gauss quadrature and DEMContact.


## Numerical backend

Native particle NPZ snapshots keep visualization fields in `state_vars` and
raw material history in `constitutive_state`, including all vector and tensor
components. Restart prefers raw history and validates every history field before
uploading it. Legacy snapshots with expanded symmetric tensors remain readable;
a scalar visualization invariant cannot reconstruct a lost strain tensor and
raises `ValueError`. Loading history never silently skips an incompatible field.
Equivalent-strain output is computed on device before download.
Native single- and two-phase restart validates particle arrays, sizes, time and material
history before committing. It replaces the saved size array and preserves
the prior particles, history, boundary tractions, restart caches and clocks if the commit
fails. Restart-file handles close on both success and failure.
The public `read_restart` entry also preserves the output sequence and
continuation flag when loading fails.

Particle-grid transfers, stress updates, force assembly, grid solves, state
updates, IPC contact, and default implicit Krylov iterations execute in
Taichi kernels. SciPy is available only when an API explicitly selects a host
linear solver or requests sparse output. Mesh/particle import, topology
preprocessing, recording, and diagnostics remain host-side boundaries.

Every public `MPM` facade exposes `diagnostics_snapshot()`. Implicit engines add
accepted-step/retry/contact details; native engines still report common time,
step, timestep, target, and terminal task diagnostics.

Particle-coordinate MPM IPC retains the scalar energy of an accepted Armijo trial instead
of evaluating the same trial again for logging. Incompressible MPM reapplies
particle boundary projection after particle shifting only when shifting is
enabled; the disabled callback adds no extra grid/particle traversal.

### Incompressible immersed boundaries

- `ibm_field_function` supplies solid fraction, density, and velocity for a
  fixed SDF-derived immersed rigid body; see the
  [cell-fraction construction](#12-incompressible-mac-projection).
  Moving LSDEM and AffineBody couplers populate the same fields internally.
  Fictitious fluid remains inside these bodies. Legacy aliases are
  `ibm_source_function` and `ibm_function`.
- `cut_cell_function` updates the SDF or face velocity of an irregular wall
  and requires `solid_sdf_cut_cell=True`. Its legacy alias is
  `solid_sdf_function`.
- IBM and cut-cell may coexist for different geometry, but the same physical
  surface must not be represented by both. Before initial particle removal and
  each PCG/MGPCG step, the engine rejects fully occupied IBM cells whose centers
  are also inside the cut-cell SDF. Partial fractions may share a cell where
  distinct surfaces touch; dry IBM cells remain air. This check does not change
  fluid classification or the mass cutoff.

## Tests

Unit coverage is under `tests/unit/mpm/`; integration and verification cases
are under `tests/integration/mpm/` and `tests/verification/mpm/`.
