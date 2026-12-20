# Constitutive and Contact Mechanics: Shared Material and Interface Models

`src/physics_model` is the shared physics-law layer for GeoTaichi solvers. It
contains continuum constitutive responses and pair/contact potentials, while
solver modules own discretization, topology, state integration, and global
assembly.

Constitutive implementations are under `constitutive_model`; low-level imports
use that package. Users select material laws through the solver facades.

## Mathematical contracts and assumptions

The continuum solver owns mass/momentum balance, spatial quadrature and the
physical time scheme. A local constitutive law closes stress; a contact law
closes an interface force. Their measures and histories must match the caller.

```math
\boldsymbol P=\partial\Psi/\partial\boldsymbol F \tag{PHY-1}
```

Here $`\boldsymbol F`$ is deformation gradient, $`\Psi`$ hyperelastic energy per reference volume and $`\boldsymbol P`$ first Piola stress. Positive determinant and the chosen material dimensional embedding are required. Plastic laws replace this simple energy derivative by their integrated stress response.

Reference and current surface tractions represent the same force. For an
invertible orientation-preserving deformation, Nanson's area relation is:

```math
\boldsymbol n\,da=J\boldsymbol F^{-T}\boldsymbol N\,dA \tag{PHY-D1}
```

Here $`\boldsymbol N,dA`$ are outward unit normal and area in the reference configuration, $`\boldsymbol n,da`$ their current counterparts, $`\boldsymbol F`$ the deformation gradient and $`J=\det\boldsymbol F>0`$.

```math
\boldsymbol P\boldsymbol N\,dA=\boldsymbol\sigma\boldsymbol n\,da \tag{PHY-D2}
```

Here $`\boldsymbol P\boldsymbol N`$ and $`\boldsymbol\sigma\boldsymbol n`$ are traction per reference and current area, respectively. Substitute (PHY-D1), cancel $`dA`$ and use arbitrary $`\boldsymbol N`$ to get $`\boldsymbol P=J\boldsymbol\sigma\boldsymbol F^{-T}`$; multiplying by $`\boldsymbol F^T/J`$ gives (PHY-2).

```math
\boldsymbol\sigma=J^{-1}\boldsymbol P\boldsymbol F^T \tag{PHY-2}
```

Here $`\boldsymbol\sigma`$ is tension-positive Cauchy stress and $`J=\det\boldsymbol F>0`$ current/reference volume ratio. This conversion must precede force assembly in a different configuration.

```math
\boldsymbol f_c=-\nabla_qE_c \tag{PHY-3}
```

Here $`E_c`$ contact energy with its geometric measure and $`\boldsymbol q`$ the consumer’s generalized coordinates. Damping and friction may instead supply dissipative force directly; an arbitrary dissipative response is not automatically an energy gradient.

The [constitutive theory](constitutive_model/README.md) derives strain measures,
yield/flow laws, local time integration and algorithmic tangents. The
[contact theory](contact_model/README.md) derives gap laws, drag-like no-slip
impulses, barriers and friction. Porous/sphere hydrodynamic drag belongs to the
owning [MPM mixture](../mpm/README.md) or [MPDEM coupling](../mpdem/README.md),
where phase balances and force-density conventions are available.

## Local computation and state sequence

| Stage | Read and evaluate | Write and next consumer |
| --- | --- | --- |
| 1. Solver interpolation | Current trial deformation or velocity gradient, accepted history, local physical step and dimensional embedding. | A material-point input in one declared stress/reference measure; no global coordinate is advanced in this layer. |
| 2. Constitutive response | Hyperelastic callbacks evaluate a common density/stress/tangent (PHY-1); plastic callbacks first solve their local return and differentiate that same response. | Physical stress and algorithmic tangent, plus trial history. Convert stress by (PHY-2) only when the caller assembles in the other configuration. |
| 3. Interface response | The contact consumer supplies current gap/derivatives, relative velocity, area and effective mass to the selected law; use (PHY-3) for an energy-based contact. | Local force/couple or energy derivatives and trial contact history. A dissipative force is supplied directly with its actual Jacobian when needed. |
| 4. Solver pullback | The consumer multiplies by the declared volume/area once and applies its basis/site map to the returned local response. | Nodal/grid/control residual and tangent for that solver's time-discrete equation. The shared law does not assemble another global momentum solve. |
| 5. Physical acceptance | The solver tests its force/motion/divergence and material/contact feasibility. | Commit local history only for an accepted physical step; rejected trials restore accepted history. Output reads this committed state. |

## Package layout

| Path | Responsibility |
| --- | --- |
| [`constitutive_model/`](constitutive_model/README.md) | Shared constitutive theory and material-model implementations |
| `constitutive_model/finite_strain/` | Hyperelastic and multiplicative finite-strain plastic models |
| `constitutive_model/cloth_model/` | Cloth ARAP and Neo-Hookean membranes, quadratic and dihedral bending laws |
| `constitutive_model/infinitesimal_strain/` | Elasticity, plasticity, critical-state, and granular models |
| `constitutive_model/strain_rate/` | Newtonian and Bingham fluid responses |
| [`contact_model/`](contact_model/README.md) | Shared DEM and IPC contact theory and implementations |
| `contact_model/ipc/` | IPC barrier, friction, closest-point derivatives, mollifiers, measures, PSD projection, and NURBS/affine contact helpers |

## Constitutive families

Finite-strain models include St. Venant-Kirchhoff, compressible Neo-Hookean,
Hencky elasticity, Mooney-Rivlin, Gent, hydrogel, cloth ARAP/Neo-Hookean,
classical associated Drucker--Prager, associated von Mises, and finite-strain
Modified Cam--Clay responses. The
plastic models use multiplicative Hencky return mapping and expose indexed
energy, first Piola stress, analytic tangent, elastic projection, and device
state-commit functions. Drucker--Prager and von Mises are parallel material
classes over a shared internal Hencky-plasticity base. Drucker--Prager is
currently perfect plastic and
associated; von Mises optionally uses linear isotropic hardening.
All finite-strain plastic classes require a 3-by-3 deformation gradient.
Finite-strain Cartesian 2D solvers provide it through plane-strain embedding, while
finite-strain axisymmetric solvers provide the full no-swirl map.

Infinitesimal-strain and elastoplastic models include linear elasticity,
Drucker-Prager, Mohr-Coulomb variants, Modified Cam-Clay, NorSand, SANISAND,
elastic-perfectly-plastic, granular, softening, and rate-dependent responses.
State-variable layout and stress integration are selected by the MPM material
manager.

Rate-based fluid models include Newtonian and Bingham behavior.

## Solver-level use

Users normally select a model through a solver facade:

```python
fem.add_material(
    "NeoHookean",
    young_modulus=1.0e6,
    poisson_ratio=0.3,
    density=1000.0,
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
```

Direct low-level use is intended for material development and unit tests:

```python
from src.physics_model.constitutive_model.finite_strain.NeoHookean import NeoHookeanModel

model = NeoHookeanModel(
    material_type="Solid", configuration="TL", solver_type="Implicit"
)
model.model_initialize(
    {"Density": 1000.0, "YoungModulus": 1.0e6, "PoissonRatio": 0.3}
)
```

## IPC building blocks

`contact_model/ipc` separates scalar barrier/friction laws, closest-point
geometry, distance derivatives, mollifiers, geometric measures, local matrix
assembly, affine/level-set mappings, and NURBS contact. Reuse these shared
functions when adding a new IPC consumer so coefficients, friction smoothing,
and PSD projection remain consistent across FEM, MPM, DEM, and IGA-MPM.
The NURBS geometry helpers also accept virtual linear control-point motion
`P_i(alpha) = P_i0 + alpha*dP_i`; point--NURBS ACCD uses this path to rebuild
closest points inside per-contact Taichi loops without mutating shared geometry.

Near-parallel edge classification and closest coordinates use cross-product
identities instead of subtracting nearly equal Gram products. This keeps finite
segment gaps consistent across ABD, FEM, FEM--ABD, friction frames, and CCD/ACCD;
an intersection of the supporting lines outside the segments is not contact.

## Runtime conventions

Production stress updates and contact evaluations are `@ti.func` or
`@ti.kernel` operations. Python/NumPy reference responses belong under `tests/`;
production model changes should expose device numerical implementations.
Output adapters download device results rather than recomputing constitutive
responses on the host. Python owns configuration validation and preprocessing.
Native MPM keeps raw restart history separate from visualization invariants;
`ConstitutiveBase.reload_state_variables` validates field names, particle counts,
components and finite values before uploading any material history.
A constitutive implementation should keep energy, stress, and tangent
formulas mutually consistent and document any regularization or PSD projection
that changes the Newton path.
Shared failure types are defined in `src/utils/errors.py`. Import
`InvertedElementError` directly from there when handling invalid element maps;
constitutive modules do not define or re-export their own copy.

## Tests

Material invariants, finite-strain tangents, elastoplastic integration, and
fluid models are tested under `tests/unit/physics_model/materials/`. IPC laws
and geometry are tested under `tests/unit/physics_model/contact/` and by each
owning solver's contact tests.
