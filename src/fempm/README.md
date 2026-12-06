# Finite Element Method–Material Point Method (FEM–MPM) Coupling with IPC

`src/fempm` provides two-way contact between MPM material points and deforming
FEM boundaries. It has an explicit DEM-law path and a fully coupled
implicit IPC path. The child solvers retain their constitutive state, while
FEMPM owns surface topology, broad-phase storage, contact assembly,
synchronized time, and coupled output.

[Theory log and derivations](#fem--mpm-coupling-theory-log) | [Examples](../../examples/)

## Example-backed capabilities

- Explicit finite element method–material point method (FEM–MPM) contact: [point–membrane example](../../examples/fempm/explicit_point_membrane/explicit_point_membrane.py).
- Fully coupled implicit FEM–MPM incremental potential contact (IPC): [elastic/Drucker–Prager contact](../../examples/fempm/implicit_ipc_elastic_contact/implicit_ipc_elastic_contact.py) and [von Mises contact](../../examples/fempm/implicit_ipc_von_mises_contact/implicit_ipc_von_mises_contact.py).
- Axisymmetric FEM–MPM soil–structure interaction: [Drucker–Prager CPT](../../examples/fempm/cpt_dp/cpt_dp.py).
- Three-dimensional solid structures with DP soil: [flexible barrier](../../examples/fempm/flexible_barrier/flexible_barrier.py) and [upper-clamped wavy plate](../../examples/fempm/wavy_plate_collapse/wavy_plate_collapse.py).
- The linked implicit examples use elastic FEM and ULMPM, with finite-radius barrier contact, coupled assembly, and lagged friction where enabled.

The CPT and flexible-barrier scripts keep their model setup in their own case
directories. Their default output directory is `<case>/OutputData`.

## Package layout

finite-strain MPM children selecting `ShapeFunction="QuadBSpline"` use the shared
finite-grid boundary polynomials described in [MPM](../mpm/README.md).
Values, gradients and IPC position Hessians use the same basis; each grid
axis requires at least four nodes. This applies to Cartesian and axisymmetric
FEM–MPM IPC without changing the material or contact measure.

The finite-strain implicit ULMPM child also supports the optional
`MPM.set_solver({"small_mass_ratio": alpha})` cutoff described in
[MPM](../mpm/README.md). Its default is zero; enabling it discards weak grid
nodes and their transferred momentum, and consistently removes their particle
connections from material, contact and G2P operations.

| Path | Responsibility |
| --- | --- |
| mainFEMPM.py | Public FEMPM facade and coupled lifecycle |
| Engine.py | Explicit FEM--MPM stepping and force exchange |
| ImplicitEngine.py | Fully coupled Barrier IPC Newton solve |
| ContactManager.py | Contact properties, capacities, and model selection |
| Patch.py | Deforming FEM contact surface |
| contact/ | Explicit laws and implicit IPC pullback |
| neighbor/ | Dynamic linked-cell and BVH broad phases |
| Recorder.py | Coupled FEM, MPM, and contact output |

## FEM--MPM coupling theory log

### 1. Interface balance and child continua

Each child retains its mass balance, constitutive law and bulk discretization:
[FEM](../fem/README.md), [MPM](../mpm/README.md) and
[rigid/affine DEM](../dem/README.md). Coupling adds interface traction and its
reaction, not a second bulk material. Contact is unilateral, with the normal
pointing from the target surface towards the contacting sample. Initial gaps
must satisfy the selected penalty or strictly feasible IPC model. Prescribed
boundary motion is applied consistently with the child’s time discretization.

```math
\boldsymbol t_A+\boldsymbol t_B=\boldsymbol0 \tag{FEMPM-1}
```

Here $`\boldsymbol t_A,\boldsymbol t_B`$ are the two interface tractions in one spatial frame, per common interface measure. Integrating with compatible interpolation gives discrete action–reaction; external walls instead supply an external reaction.

### 2. Explicit sphere–triangle geometry and force transfer

A finite-radius sample contacts the current FEM boundary. Deforming faces
must remain nondegenerate and consistently oriented. The face-plane model
below uses overlap area to account for a finite triangle; it is different
from closest-feature point IPC.

```math
\boldsymbol n_f=\frac{(\boldsymbol x_1-\boldsymbol x_0)\times(\boldsymbol x_2-\boldsymbol x_0)}{\|(\boldsymbol x_1-\boldsymbol x_0)\times(\boldsymbol x_2-\boldsymbol x_0)\|} \tag{FEMPM-2}
```

Here $`\boldsymbol x_0,\boldsymbol x_1,\boldsymbol x_2`$ are current FEM face vertices and $`\boldsymbol n_f`$ its outward unit normal. The face area is half the denominator.

```math
d=(\boldsymbol x_p-\boldsymbol x_f)\cdot\boldsymbol n_f \tag{FEMPM-3}
```

Here $`\boldsymbol x_p`$ is sample center and $`\boldsymbol x_f`$ the face centroid; $`d`$ is signed center-to-plane distance.

```math
g=d-R_p \tag{FEMPM-4}
```

Here $`R_p`$ is sample radius and $`g`$ surface gap, negative in penalty penetration. MPM samples have no independent rigid contact rotation; DEM spheres do.

```math
\boldsymbol x_q=\boldsymbol x_p-d\boldsymbol n_f \tag{FEMPM-5}
```

Here $`\boldsymbol x_q`$ is the projection onto the supporting face plane. Its barycentric coordinates are used for FEM reaction distribution when the projection is interior.

```math
r_c=\sqrt{R_p^2-d^2}\quad(0<d<R_p) \tag{FEMPM-6}
```

Here $`r_c`$ is sphere–plane intersection-disk radius. This geometric branch is only defined in its stated range.

```math
\chi=\frac{\operatorname{area}(\mathcal D(\boldsymbol x_q,r_c)\cap\triangle_f)}{\pi r_c^2} \tag{FEMPM-7}
```

Here $`\mathcal D`$ is the disk in the face plane and $`\triangle_f`$ the finite triangle. $`\chi\in[0,1]`$ multiplies the scalar contact-law resultant; it is a geometric overlap fraction.

The overlap fraction scales the selected force law. Before evaluating its relative velocity, locate the contact point on the normal segment and the FEM reaction weights:

```math
\boldsymbol x_c=\boldsymbol x_q+\tfrac12g\boldsymbol n_f \tag{FEMPMX-1}
```

Here $`\boldsymbol x_q`$ projected sphere center, $`g`$ signed surface gap and $`\boldsymbol n_f`$ face normal. This common point determines the rigid force arm where the sample has rotation.

```math
\lambda_a=\frac{\operatorname{area}\triangle(\boldsymbol x_q,\boldsymbol x_b,\boldsymbol x_c)}{A_f} \tag{FEMPMX-2}
```

Here $`a,b,c`$ are distinct face-vertex labels and $`A_f`$ current triangle area; the vertex with label $`c`$ in this formula is unrelated to the contact-point subscript. Cyclic permutation gives all three area coordinates. They sum to one for an interior projection.

```math
\boldsymbol v_{rel}=\boldsymbol v_p+\boldsymbol\omega_p\times(\boldsymbol x_c-\boldsymbol x_p)-\tfrac13\sum_{a=0}^2\boldsymbol v_a \tag{FEMPM-8}
```

Here $`\boldsymbol x_c`$ is the selected common contact point, $`\boldsymbol v_a`$ FEM vertex velocity and $`\boldsymbol v_p,\boldsymbol\omega_p`$ sample translational/angular velocity. Set the angular term to zero for an MPM point. This explicit branch uses face-centroid velocity, not barycentric velocity.

```math
\boldsymbol F_p=\chi(\boldsymbol F_n+\boldsymbol F_t) \tag{FEMPM-9}
```

Here $`\boldsymbol F_n,\boldsymbol F_t`$ are the shared normal and tangential law forces on the sample, evaluated from gap and relative velocity. Their closures and history return are derived in the [contact-law theory](../physics_model/contact_model/README.md).

```math
\boldsymbol f_a^F=-\lambda_a\boldsymbol F_p \tag{FEMPM-10}
```

Here $`\lambda_a`$ is the projected point’s triangle area coordinate and $`\boldsymbol f_a^F`$ the FEM reaction. For an interior projection the weights sum to one, so reactions sum to the opposite sample force. Exterior disk overlap uses the implemented absolute-area extension without renormalization; that extension does not have the same partition-of-unity guarantee.

```math
\boldsymbol f_i^M=N_{pi}\boldsymbol F_p \tag{FEMPM-11}
```

Here $`N_{pi}`$ is MPM particle-to-grid weight and $`\boldsymbol f_i^M`$ the contact force deposited on grid node $`i`$. Partition of unity preserves the particle resultant; no independent particle torque is introduced.

Sum the transferred forces to check the interface resultant:

```math
\sum_i\boldsymbol f_i^{sample}+\sum_a\boldsymbol f_a^F=\boldsymbol0 \tag{FEMPMX-3}
```

Here the sample force is either deposited to MPM grid nodes or retained on a rigid child. This identity follows from the two interpolation partitions for interior projections; the exterior absolute-area extension has the limitation stated above.

<a id="3-exact-mpm-grid-pullback"></a>

<a id="implicit-contact-geometry-and-spatial-pullback"></a>

### 3. Implicit geometry, interface energy and spatial pullback

For implicit contact, point–triangle/edge–edge geometry in three dimensions or finite-edge geometry in two dimensions defines the closest feature. During a Newton step the geometric sites depend affinely on the coupled unknowns:

```math
\boldsymbol z=\boldsymbol z_0+\boldsymbol B\boldsymbol q \tag{FEMPM-12}
```

Here $`\boldsymbol q`$ collects child nodal/control displacements and $`\boldsymbol z`$ the contact primitive sites. FEM nodes have identity support, MPM samples have frozen grid weights and affine-body vertices have four fixed affine weights. $`\boldsymbol B`$ is their block interpolation map, fixed within the step.

```math
\boldsymbol x_p=\boldsymbol x_{p,n}+\sum_iN_{pi}\boldsymbol u_i^M \tag{FM-1}
```

Here $`N_{pi}`$ frozen MPM support and $`\boldsymbol u_i^M`$ grid displacement. The local point–triangle relative vector subtracts the closest barycentric combination of FEM vertices; in 2D it subtracts the closest edge interpolation.

```math
\boldsymbol r_{PT}=\boldsymbol x_p-\sum_{a=0}^2\beta_a\boldsymbol x_a^F \tag{FM-A1}
```

Here $`\boldsymbol x_p`$ trial MPM sample, $`\boldsymbol x_a^F`$ current FEM face vertices and $`\beta_a\geq0`$ closest triangle coordinates summing to one. Squared distance is the dot product of this relative vector with itself.

```math
\boldsymbol r_{PE}=\boldsymbol x_p-(1-\xi)\boldsymbol x_0^F-\xi\boldsymbol x_1^F \tag{FM-A2}
```

Here $`\xi\in[0,1]`$ closest finite-edge coordinate in two dimensions. Endpoint/interior classification determines the distance derivative branch.

```math
s=d^2-d_{min}^2 \tag{FEMPM-13}
```

Here $`d`$ is exact closest-feature distance and $`d_{min}\geq0`$ prescribed complete clearance. This branch uses shifted squared distance; its activation value is computed with the same shift.

```math
\widehat s=(d_{min}+\widehat d)^2-d_{min}^2 \tag{FEMPM-14}
```

Here $`\widehat d>0`$ is activation thickness beyond clearance and $`\widehat s`$ the scalar barrier activation. The [shared barrier](../physics_model/contact_model/README.md#incremental-potential-contact) specifies its derivatives and normalization.

The shifted squared-distance barrier must use the same clearance in its argument and activation range. Axisymmetry supplies contact measure per radian before forming the energy:

```math
\omega_p^{axi}=R_p\omega_p^{mer} \tag{FM-6}
```

Here $`R_p>0`$ reference radial coordinate and $`\omega_p^{mer}`$ meridional measure. Contact energy uses this per-radian measure, consistently with both children’s mass and hoop stretch $`r/R`$.

```math
E_c=\omega_c\widehat d\,b(s) \tag{FEMPM-15}
```

Here $`\omega_c`$ is the consumer’s geometric contact measure and $`b`$ the configured scalar barrier. Its coefficient must have the units required for $`E_c`$ to be an energy; do not multiply a unit-normalized law by an additional area or thickness twice.

```math
E_p^{c,axi}=R_p\omega_p^{mer}\widehat d\,b(s) \tag{FM-A5}
```

Here $`R_p`$ reference radial coordinate, $`\omega_p^{mer}`$ meridional measure, $`\widehat d`$ activation thickness and $`b(s)`$ consistently normalized shifted barrier. Substituting (FM-6) into (FEMPM-15) gives the per-radian contact energy.

Differentiate the local energy with respect to its geometric sites, then apply the transpose site map to obtain the coupled residual and both sides of the tangent:

At fixed attempted-step support, $`\delta\boldsymbol z=\boldsymbol B\delta\boldsymbol q`$ and $`\delta\boldsymbol B=0`$. Insert this variation into $`\delta E_c=(\nabla_zE_c)^T\delta\boldsymbol z`$ and read off the coefficient of arbitrary free $`\delta\boldsymbol q`$ to get the residual below. Differentiate once more to obtain its tangent; no second derivative of the affine site map remains.

```math
\boldsymbol r^c=\boldsymbol B^T\nabla_zE_c \tag{FEMPM-16}
```

Here $`\boldsymbol r^c`$ is contact energy-gradient contribution in coupled coordinates. Substitute the site map into the first variation to obtain this pullback; the physical force has the opposite sign.

```math
\boldsymbol K^c=\boldsymbol B^T\boldsymbol H_c\boldsymbol B \tag{FEMPM-17}
```

Here $`\boldsymbol H_c=\nabla_z^2E_c`$ is the exact or selected PSD-projected full local Hessian. Differentiating the previous pullback gives this tangent because the site map is affine. Mixed child blocks are retained.

Expanding this pullback gives the MPM residual and every diagonal/mixed tangent family. The reverse mixed block comes from the same local Hessian:

```math
r_i^{M,c}=N_{pi}g_p \tag{FM-2}
```

Here $`g_p=\partial E_c/\partial\boldsymbol x_p`$ is point-site energy gradient. A FEM site gradient enters its own node directly.

```math
K_{ij}^{MM,c}=N_{pi}N_{pj}H_{pp} \tag{FM-3}
```

Here $`H_{pp}`$ point–point local contact Hessian block. Differentiate the point residual with fixed support to obtain this block.

```math
K_{ia}^{MF,c}=N_{pi}H_{pa} \tag{FM-4}
```

Here $`H_{pa}`$ local point/FEM-site block and $`a`$ FEM vertex index. The reverse block uses the reverse local Hessian block with the same MPM weight.

```math
K_{ai}^{FM,c}=N_{pi}H_{ap} \tag{FM-A4}
```

Here $`i`$ MPM grid index and $`a`$ FEM site. This reverse mixed block follows from the same local Hessian as (FM-4); both directions must be assembled.

```math
K_{ab}^{FF,c}=H_{ab} \tag{FM-5}
```

Here $`H_{ab}`$ full local FEM-site Hessian, including closest-feature derivatives. The identity FEM support map leaves this block unchanged.

Translation invariance gives a zero resultant in local site coordinates. Partition of unity carries that identity to the grid:

```math
\boldsymbol g_p+\sum_a\boldsymbol g_a^F=\boldsymbol0 \tag{FM-A3}
```

Here $`\boldsymbol g_p,\boldsymbol g_a^F`$ local energy gradients with respect to the sample and FEM sites. Translating every site leaves distance unchanged, proving this local null mode and its grid-transferred counterpart.

The same map must transfer trial motion and virtual work. This guarantees work-conjugate forces; projecting a contact Hessian, when selected, acts on the full local operator before assembly so mixed child response is retained:

```math
(\boldsymbol r^c)^T\delta\boldsymbol q=(\nabla_zE_c)^T\delta\boldsymbol z \tag{FEMPMW-1}
```

Here $`\delta\boldsymbol z=B\delta\boldsymbol q`$ is the variation of contact sites and $`\boldsymbol r^c=B^T\nabla_zE_c`$ its global pullback. Substitute the site variation to prove equality of local and global virtual work.

```math
\boldsymbol z(\eta)=\boldsymbol z_0+B(\boldsymbol q+\eta\Delta\boldsymbol q) \tag{FEMPMW-2}
```

Here $`\eta\in[0,1]`$ trial fraction and $`\Delta\boldsymbol q`$ Newton direction. FEM nodes, frozen-weight MPM points and affine vertices all follow this same induced linear trajectory during CCD.

### 4. Time discretization and coupled acceptance

Each child supplies its own inertial predictor and bulk residual. All blocks
are expressed in physical force units; a time-scaled affine incremental
potential is divided by its inertia scale before composition.

When both bulk models and the frozen-friction inner problem admit potentials, sum their consistently scaled terms and differentiate to obtain the coupled Newton system. Otherwise compose the physical residual and algorithmic tangent directly:

```math
\Pi(\boldsymbol q)=\Pi_A(\boldsymbol q_A)+\Pi_B(\boldsymbol q_B)+\sum_cE_c(\boldsymbol q)+D_f(\boldsymbol q;\widehat{\boldsymbol q}) \tag{FEMPMW-3}
```

Here $`\Pi_A,\Pi_B`$ are force-unit-compatible child inertial/material potentials and $`D_f`$ lagged-frame friction. Their stationarity yields the coupled Newton system below only where the material/interface response has this potential.

```math
\begin{bmatrix}\boldsymbol K_{AA}+\boldsymbol K_{AA}^c&\boldsymbol K_{AB}^c\\\boldsymbol K_{BA}^c&\boldsymbol K_{BB}+\boldsymbol K_{BB}^c\end{bmatrix}\begin{bmatrix}\Delta\boldsymbol q_A\\\Delta\boldsymbol q_B\end{bmatrix}=-\begin{bmatrix}\boldsymbol r_A+\boldsymbol r_A^c\\\boldsymbol r_B+\boldsymbol r_B^c\end{bmatrix} \tag{FEMPM-18}
```

Here $`A,B`$ denote the two child systems, $`\boldsymbol r_A,\boldsymbol r_B`$ their bulk/inertial residuals and $`\boldsymbol K_{AB}^c`$ mixed contact blocks from the pullback. Linearizing both force balances together yields this system. Essential conditions constrain the actual child unknowns.

Limit the common trial by both material domains and mixed collision clearance. For nonconservative force balance use a free-component residual merit, rather than an artificial elastic energy:

```math
\eta_{max}=\min(1,\eta_A,\eta_B,\eta_c) \tag{FEMPM-19}
```

Here $`\eta_A,\eta_B`$ limit child material/orientation admissibility and $`\eta_c`$ mixed-contact continuous collision clearance along the same trial trajectory. The line search only evaluates steps within this bound.

```math
\mathcal M(\boldsymbol q)=\tfrac12\|\boldsymbol R_{free}(\boldsymbol q)\|^2 \tag{FM-7}
```

Here $`\boldsymbol R_{free}`$ physical unconstrained force residual on free rows. Nonassociated material paths use this residual merit rather than treating physical stress as an arbitrary energy derivative.

Refresh lagged friction after the inner solve and measure the remaining physical motion in velocity units:

```math
\varepsilon_f=\|\Delta\boldsymbol x_{probe}\|_\infty/\Delta t \tag{FEMPM-20}
```

Here $`\Delta\boldsymbol x_{probe}`$ is the unapplied correction represented as physical child/contact-site motion after refreshing a lagged friction frame. $`\varepsilon_f`$ has velocity units; affine coefficient norms alone do not measure physical motion.

Lagged Coulomb friction freezes normal force, closest-feature weights and
frame during an inner solve, then recomputes the frame and checks equilibrium
again. Both force balance and physical correction must converge. Plastic trial
updates always start from accepted history; nonassociated material force is
not replaced by the derivative of an artificial elastic energy. A failed
inner solve, friction refresh or feasible search restores both children and
interface history before retrying.

### Computational sequence and equation correspondence

| Branch / owning stage | Read and evaluate | Write and next consumer |
| --- | --- | --- |
| Explicit 1: `reset_message`, `update_verlet_tables` | Clear transient MPM/contact accumulators and load FEM external force. Update the FEM boundary from its current positions, rebuild candidates if their skin is exhausted, and execute any coupling-owned MPM transfer. | Current sample/triangle candidates and phase/grid support. Existing tangential history is carried to surviving pairs. |
| Explicit 2: `system_resolve` | `contactor.resolve` computes (FEMPM-2)–(FEMPM-8), (FEMPMX-1)–(FEMPMX-2), evaluates the shared law and scatters (FEMPM-9)–(FEMPM-11). | MPM sample/grid force and FEM nodal reaction before either child advances. Exterior absolute-area weights retain the limitation stated above; (FEMPMX-3) applies on its partition-of-unity domain. |
| Explicit 3: `integration` | Advance MPM through its selected `compute` path with the existing interface force. Then integrate FEM material state, assemble internal force and call its explicit state update with the same interface reaction. | Both children reach the same endpoint; update FEM prescribed motion and inspect its Jacobian. |
| Implicit 1: `_prepare_mpm_step` | Save both children, clear trial displacements, map MPM mass/velocity/acceleration and form child Newmark predictors. | Fixed step supports and trial unknown blocks. Contact begins from feasible accepted geometry. |
| Implicit 2: `assemble_system` | Evaluate the two bulk physical residuals/tangents at the same trial; contact constructs (FEMPM-12), (FM-1), closest vectors (FM-A1)–(FM-A2), shifted energy (FEMPM-13)–(FEMPM-15) and pullbacks (FEMPM-16)–(FEMPM-17). | One residual and matrix with all MM/MF/FM/FF blocks (FM-2)–(FM-5), (FM-A4). Axisymmetric measure is (FM-6), (FM-A5); constraints are eliminated on the composed system. |
| Implicit 3: solve and feasible trial | Solve (FEMPM-18), split its single correction into child fields, restrict by (FEMPM-19), move sites on (FEMPMW-2) and reassemble. Use (FM-7) for physical force merit when a conservative composition (FEMPMW-3) does not apply. | A new common nonlinear iterate. All residual blocks use that trial. |
| Implicit 4: friction and material acceptance | Refresh lagged geometry/load/frame after inner convergence and measure the resulting unapplied physical correction (FEMPM-20). Reevaluate plastic response from accepted history on each probe. | Only converged force, motion and refreshed friction allow endpoint Newmark recovery and constitutive/contact commit. Otherwise continue or restore both children for retry. |

Use the same site map in geometry, force transfer and trial motion to preserve (FEMPMW-1).

## Lifecycle

```python
import geotaichi as gt

gt.init(dim=3, arch="gpu", default_fp="float64")
fem = gt.FEM(log=False)
mpm = gt.MPM(log=False)
coupling = gt.FEMPM(fem=fem, mpm=mpm, log=False)

# Configure, allocate, and populate coupling.mpm and coupling.fem first.
coupling.set_configuration(
    domain=[2.0, 2.0, 2.0],
    gravity=[0.0, 0.0, -9.81],
    search="BVH",  # or "LinkedCell"
)
coupling.set_solver(
    {
        "Timestep": 1.0e-5,
        "SimulationTime": 0.1,
        "SaveInterval": 1.0e-3,
        "SavePath": "OutputData/fempm",
    }
)
coupling.add_surface(
    body_ids=[0],
    modifier={"Orientation": "Parallel", "Direction": [0, 0, 1]},
)
coupling.memory_allocate(
    {
        "contact_coordination_number": 32,
        "max_contact_pairs": 32000,
        # LinkedCell only; BVH does not allocate triangle/cell memberships.
        "max_facet_cell_pairs": 200000,
        "verlet_distance_multiplier": 0.1,
    }
)
coupling.choose_contact_model("Linear")
coupling.add_property(
    MPMmaterial=1,
    FEMbody=0,
    property={
        "NormalStiffness": 1.0e6,
        "TangentialStiffness": 5.0e5,
        "Friction": 0.3,
        "NormalViscousDamping": 0.1,
        "TangentialViscousDamping": 0.1,
    },
)
coupling.run()
```

Use `add_surface`, `choose_contact_model`, and `add_property`.

## Implicit IPC lifecycle

Set `contact_coordination_number` (default 16) in `memory_allocate`.
The IPC pair capacity is `max(1, ceil(selected_facets * contact_coordination_number))`.
Selected facets are boundary edges in 2D and triangles in 3D. The explicit
DEM-law route retains its particle-based allocation and `compaction_ratio`.
Each implicit barrier or friction term reserves at most `s * (s - 1)` raw
blocks, where `s` is the maximum MPM support size plus the number of facet
nodes. Diagonal contributions use separate storage.

The implicit branch uses particle-coordinate MPM input and implicit FEM/MPM solvers,
elastic FEM, and either elastic or supported associated finite-strain MPM
plasticity. `MPMmaterial` in the historical `add_property` signature denotes
the MPM body id on this branch; the clearer
`add_ipc_property(MPMbody, FEMbody, ...)` alias is preferred.

For a planar solve, configure both children with `dimension=2`. For an
axisymmetric meridian solve, additionally configure both children and the
coupling with `axisymmetric=True` and the same finite `axis_offset`. Coordinate
component zero is the radius and component one is the axial coordinate. TRI3
FEM geometry must therefore lie in the stored `(r,z)` plane. The axisymmetric
constitutive update is no-swirl three-dimensional kinematics with
`F_theta_theta=r/R`; FEM/MPM volume and contact measures include `R`.
For Cartesian 2D DP or von Mises MPM, the material update instead uses the
classical 3D plane-strain embedding: the incremental total map has `F_33=1`,
the elastic state and tangent are 3-by-3, and contact/grid unknowns remain
two-dimensional. Passing `plane_strain=False` with these plastic laws is
rejected; no intrinsic-2D DP/J2 approximation is used.
The explicitly stored third FEM component is automatically constrained, and
the fully coupled coupling embeds each two-component MPM block into its physical
top-left block. Explicit DEM-law FEMPM remains three-dimensional.
MPM and FEM nodal Neumann data are resultant forces. FEM
`add_traction` performs the axisymmetric boundary integration, whereas a raw
resultant supplied at a degree of freedom must already include the desired
per-radian measure.

```python
# ULMPM examples use NeoHookean, DruckerPrager, and VonMises.
# For associated Drucker--Prager, set DilationAngle to
# equal FrictionAngle. VonMises optionally accepts HardeningModulus.
mpm.add_material(
    model="VonMises",
    density=7800.0,
    young_modulus=2.0e5,
    poisson_ratio=0.3,
    YieldStress=1.2e3,
    HardeningModulus=5.0e3,
)
model.set_solver(
    {
        "Timestep": 1.0e-3,
        "SimulationTime": 0.1,
        "assemble_type": "HashTriplet",  # or "COO"
        "linear_solver": "PCG",          # or explicit "Scipy"
        "project_pd": True,
        # Optional bounded retry for recoverable Newton/linear/line-search failures.
        "enable_step_retry": True,
        "step_retry_max_retries": 2,
        "step_retry_reduction": 0.5,
        "step_retry_minimum_timestep": 1.0e-5,
    }
)
model.add_surface(body_ids=[0])
model.memory_allocate({})
model.choose_contact_model(
    "BarrierIPC",
    dhat=2.0e-2,
    dmin=0.0,
    kappa=1.0e5,
    friction_coefficient=0.3,
    epsv=1.0e-3,
    friction_mode="lagged",
    friction_iterations=-1,
    friction_tolerance=1.0e-7,
    friction_max_iterations=50,
)
model.run()
```

With `friction_iterations=-1`, each complete frozen-friction Newton solve is
followed by a cache refresh and an unapplied updated-system correction probe.
The step is accepted only when `||delta x||_inf / dt <= friction_tolerance`;
the maximum count is a safety cap, not a convergence substitute.

FEM nodes precede compact active MPM grid nodes in the fully coupled unknown.
The FEM internal energy is Total Lagrangian: its rest-shape gradients and
reference quadrature weights remain fixed and `F = dx/dX`. The MPM
side is Updated Lagrangian and advances total `F_n`; its shared plastic
material state owns `F_p,n^{-1}` and forms `F_e,tr = F_tr F_p,n^{-1}`. IPC distance, friction, and
CCD are evaluated in the current spatial configuration. The coupled method is
therefore TL FEM + UL MPM + spatial IPC, not a single shared kinematic update.
Each coupled step is transactional: a failed nonlinear solve or post-solve
device update restores FEM nodal state, MPM particles, grid velocity and
acceleration, `F0`, and plastic history before the exception is propagated.
Bounded step retry is disabled by default. When enabled, only
`NewtonConvergenceError` failures are retried with a geometrically smaller
timestep; capacity, configuration, and other runtime errors are never retried.
An accepted reduced timestep becomes the synchronized child/coupling timestep.
If all attempts fail, the configured entry timestep is restored and structured
failure data remains available through `diagnostics_snapshot()`.
An all-zero MPM `F0` field is initialized to identity; otherwise every
particle must provide a finite positive-determinant map in the full material
dimension.
The Cartesian/axisymmetric 2D branch pulls back the analytic point--edge
6-by-6 Hessian, while the 3D branch pulls back the point--triangle analytic
12-by-12 Hessian, to
the MPM grid with the current particle shape weights. Both body tangents and
the IPC Hessian are projected for PCG with associated materials.
Nonassociated DP retains the exact unprojected Jacobian for BiCGSTAB.
Candidate lists are rebuilt on every
Newton/trial/CCD query without a Verlet multiplier.

## Broad phase and capacities

`LinkedCell` counts every cell overlapped by each expanded, deforming edge or triangle,
runs a prefix sum, and fills compact cell memberships at every rebuild. It
therefore does not assume a fixed number of triangles per cell.

Explicit `BVH` searches maintain a Morton-code tree over current primitive
AABBs and query it with each expanded material-point sphere. Set the positive
integer `bvh_rebuild_interval` in `coupling.memory_allocate({...})` (default
`1000`). The first query builds; later queries refit until the elapsed solver
steps reach the interval, then rebuild at the next query. This also covers
soft-particle FEM boundary surfaces. Implicit IPC rebuilds on every new query.
Both searches perform
the same exact point–edge (2D) or point–triangle (3D) distance cull and feed
the same compact contact list and narrow phase. A rebuild occurs when either the material-point motion
or FEM surface motion exceeds half the coupling skin. Capacity overflow raises
an error instead of dropping contacts.

## Contact and compatibility

The contact equations and circular sphere-section/triangle area fraction match
the DEM-style FEDEM laws. MPM points have no rotational degree of freedom, so
their contact-point velocity is translational; otherwise the normal, damping,
tangential-history, and Coulomb branches are identical. FEM reactions retain
the FEDEM subtriangle-area distribution.

- The explicit branch requires 3D explicit MPM with the particle/grid backend,
  and it must be constructed
  with Lagrangian coupling before its particle field is allocated. The public
  `FEMPM` factory configures this automatically.
- The explicit branch requires explicit FEM. Standalone FEM Barrier IPC is not
  combined with this penalty-contact path.
- Elastic volume/TRI3 and cloth TRI3 FEM may
  supply the coupled triangular boundary. Cloth TRI3 uses its device
  membrane/bending assembler in the fully coupled line search.
- Search, distance culling, contact response, and force exchange run in Taichi.
  Python is restricted to setup, validation, time-loop orchestration, and I/O.
- Implicit IPC requires elastic implicit FEM and implicit ULMPM.
  Supported MPM laws are Neo-Hookean elasticity, perfect Drucker--Prager,
  and associated von Mises with optional linear isotropic
  hardening, with coupled history updates. The
  plastic laws use their shared finite-strain updates and consistent tangents.
  FEM elastoplasticity, TLMPM plasticity, and standalone child FEM/MPM
  IPC are rejected on this coupled path.
- FEMPM IPC requires continuum-solid MPM, including when the FEM child is cloth.
- Finite-strain Drucker--Prager supports independent `DilationAngle`
  (defaulting to `FrictionAngle`), uses no dilation evolution or hardening,
  and interprets `Cohesion` as a stress. Zero-dilation hydrostatic tension
  uses the cone apex as a tensile cap, without a separate cutoff parameter.
  `dpType` selects
  `Circumscribed`, `MiddleCircumscribed`, or `Inscribed` Mohr--Coulomb cone
  matching. Associated plastic MPM defaults to `project_pd=True`; the coupled
  nonassociated DP route overrides material projection and selects BiCGSTAB.
  This route also applies to continuum-solid MPM coupled to cloth FEM. It
  removes the material consistency outer loop while retaining the lagged
  friction fixed point and contact/deformation CCD.
- Implicit friction is currently the symmetric lagged IPC potential. Fully
  implicit nonsymmetric friction remains available in IGAMPM but is not yet
  implemented for FEM triangle-to-MPM-grid pullback.
- Implicit `save_data()` records the synchronized FEM and MPM states and the
  run history reports contact diagnostics. The explicit persistent-contact
  NPZ schema has not yet been extended to IPC candidates and frozen friction
  frames.
- Implicit LinkedCell/BVH rebuild current or swept candidates every query and
  do not use `verlet_distance` or `verlet_distance_multiplier`.
- In axisymmetric IPC, a meridional MPM contact sample represents one radian of its
  reference ring. Its fixed IPC weight is the configured meridional measure
  times `R`; the contact search and CCD remain two-dimensional in `(r,z)`.

Focused coverage is under `tests/integration/fempm/`.
