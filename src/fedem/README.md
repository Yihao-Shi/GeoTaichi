# FEM–DEM, FEM–Level-Set DEM, and FEM–Affine Body Dynamics (ABD) Contact Coupling

`src/fedem` is the documentation home for soft-particle contact and provides
two-way contact between deforming FEM boundary triangles and GeoTaichi DEM
bodies. Its ownership and lifecycle follow `src/mpdem`:
existing child facades retain their state, while the coupling module owns
surface topology, candidate lists, contact history or IPC stencils, exchange
forces, synchronized stepping, and coupled output.

The FEM body is a volume or membrane mesh and never needs its own SDF. A
classical volume soft particle uses TET4/HEX8 elements internally and exposes
its TRI3 boundary for contact. Only the rigid LSDEM side owns an SDF. The
FEM--LSDEM branch samples that existing rigid SDF at current FEM boundary
nodes; the FEM--AffineBody IPC branch uses direct point--triangle and
edge--edge distances and therefore uses no SDF on either side.

[Theory log and derivations](#fedem-coupling-theory-log) | [Examples](../../examples/)

## Example-backed capabilities

- DEM sphere–FEM membrane contact: [sphere–membrane example](../../examples/fedem/ExplicitSphereMembrane/explicit_sphere_membrane.py).
- Explicit deformable-particle contact: [Hertz contact](../../examples/fedem/HertzContact/hertz_contact.py), [mixed funnel](../../examples/fedem/MixedFunnel/mixed_funnel.py), and [isotropic compaction](../../examples/fedem/IsotropicCompaction/isotropic_compaction.py).
- FEM–LSDEM signed-distance contact: [rigid level-set/soft-particle example](../../examples/fedem/ExplicitLevelSetSoftParticle/explicit_levelset_soft_particle.py).
- Fully coupled FEM–affine body dynamics (FEM–ABD) IPC: [volume soft particle](../../examples/fedem/ImplicitAffineIPCSoftParticle/implicit_affine_ipc_soft_particle.py), [membrane](../../examples/fedem/ImplicitAffineIPCMembrane/implicit_affine_ipc_membrane.py), and [cloth/grain drop](../../examples/fedem/ClothAffineIrregularDrop/cloth_affine_irregular_drop.py).
- Pressure-controlled ABD platens: [FEM–ABD triaxial compression](../../examples/fedem/FEMAffinePressureTriaxial/fem_affine_pressure_triaxial.py).

## Solver, material, and soft-particle compatibility

| FEDEM route | Required child solvers | Deformable discretization | Plasticity | Principal limitation |
| --- | --- | --- | --- | --- |
| Deformable--deformable soft particles | Explicit FEM; contact is owned by the FEM child | `TET4` or `HEX8` volume bodies with extracted boundary triangles | Elastic `TET4/HEX8` | This is an explicit contact route; it is not the implicit AffineBody IPC system. |
| DEM sphere--FEM surface | Explicit FEM + `scheme="DEM"` | Volume, membrane, or cloth FEM surface | Elastic examples only | Uses the selected Linear/Hertz--Mindlin law; standalone FEM IPC cannot be combined. |
| LSDEM rigid SDF--FEM surface | Explicit FEM + `scheme="LSDEM"` | Current FEM boundary nodes against the rigid body's existing SDF | Elastic examples only | Only the rigid LSDEM body owns an SDF; the FEM body does not. |
| AffineBody--FEM mesh IPC | Implicit FEM + `scheme="AffineBody"` | Elastic `TET4`, elastic `HEX8`, or cloth | No; FEM elastoplasticity is rejected | Fully coupled ordinary Barrier IPC with lagged friction. Existing standalone FEM contact, if present, must also be IPC. |

The monolithic FEM--ABD device solve uses mixed block Jacobi for both
HashTriplet and COO: each affine body's four control points form one 12x12
principal block; FEM nodes retain 3x3 blocks. The blocks include all assembled
contact contributions and are extracted after constraints are eliminated.
PCG uses device Cholesky, while exact-adjoint BiCGSTAB uses pivoted device LU.
The complete mixed-contact matrix and the configured convergence tests remain
unchanged; this preconditioner does not decouple the physical solve.

FEM--ABD shares the ABD Revolute/Fixed/Spherical joint model. Its supported
`differentiable(steps)` tape records motor targets per step, restores current
targets after backward replay, and returns time-indexed target gradients in
radians and degrees. See the [joint/control contract](../dem/README.md#robot-control-and-differentiable-trajectories)
for units, shapes and the independent-command derivative convention.

Thus “soft particle” describes a contact role, not a new bulk element. Its
bulk response is still determined by the FEM row selected above.

`FEDEM.set_solver({... , "fbar": True})` forwards the optional, default-off
[nodal F-bar correction](../fem/README.md#nodal-f-bar-for-nearly-incompressible-tetrahedra)
to explicit 3D Neo-Hookean TET4 bodies. The Hertz example exposes it as
`--fbar`. Implicit AffineBody IPC and other FEM formulations reject this option.
Checkpoints record `fem_fbar` and require the same switch when restored;
checkpoints written before this option are treated as F-bar off.

## Package layout

| Path | Responsibility |
| --- | --- |
| `mainFEDEM.py` | Public `FEDEM` facade and lifecycle validation |
| `Simulation.py` | Shared time controls and contact capacity model |
| `ContactManager.py` | Contact-law, property, search, and history lifecycle |
| `Engine.py` | Ordered DEM/contact/FEM explicit step |
| `AffineIPCEngine.py` | Fully coupled AffineBody-control/FEM-node Newton solve |
| `FEDEMBase.py` | Coupled time loop and callbacks |
| `Recorder.py` | Child and coupled-contact output |
| `Patch.py` | Device-resident deforming triangular surface |
| [`../fem/soft_particle/`](../fem/soft_particle/) | Deformable--deformable soft-particle contact owned by the FEM child |
| `contact/` | Linear and Hertz–Mindlin properties and force kernels |
| `neighbor/` | Dynamic linked-cell/BVH sphere and rigid-SDF search |
| `structs/` | Active and history contact records |

## FEDEM coupling theory log

### 1. Interface balance and child continua

Each child retains its mass balance, constitutive law and bulk discretization:
[FEM](../fem/README.md), [MPM](../mpm/README.md) and
[rigid/affine DEM](../dem/README.md). Coupling adds interface traction and its
reaction, not a second bulk material. Contact is unilateral, with the normal
pointing from the target surface towards the contacting sample. Initial gaps
must satisfy the selected penalty or strictly feasible IPC model. Prescribed
boundary motion is applied consistently with the child’s time discretization.

```math
\boldsymbol t_A+\boldsymbol t_B=\boldsymbol0 \tag{FEDEM-1}
```

Here $`\boldsymbol t_A,\boldsymbol t_B`$ are the two interface tractions in one spatial frame, per common interface measure. Integrating with compatible interpolation gives discrete action–reaction; external walls instead supply an external reaction.

<a id="2-explicit-spheretriangle-discretization"></a>

### 2. Explicit sphere–triangle geometry and force transfer

A finite-radius sample contacts the current FEM boundary. Deforming faces
must remain nondegenerate and consistently oriented. The face-plane model
below uses overlap area to account for a finite triangle; it is different
from closest-feature point IPC.

```math
\boldsymbol n_f=\frac{(\boldsymbol x_1-\boldsymbol x_0)\times(\boldsymbol x_2-\boldsymbol x_0)}{\|(\boldsymbol x_1-\boldsymbol x_0)\times(\boldsymbol x_2-\boldsymbol x_0)\|} \tag{FEDEM-2}
```

Here $`\boldsymbol x_0,\boldsymbol x_1,\boldsymbol x_2`$ are current FEM face vertices and $`\boldsymbol n_f`$ its outward unit normal. The face area is half the denominator.

```math
d=(\boldsymbol x_p-\boldsymbol x_f)\cdot\boldsymbol n_f \tag{FEDEM-3}
```

Here $`\boldsymbol x_p`$ is sample center and $`\boldsymbol x_f`$ the face centroid; $`d`$ is signed center-to-plane distance.

```math
g=d-R_p \tag{FEDEM-4}
```

Here $`R_p`$ is sample radius and $`g`$ surface gap, negative in penalty penetration. MPM samples have no independent rigid contact rotation; DEM spheres do.

```math
\boldsymbol x_q=\boldsymbol x_p-d\boldsymbol n_f \tag{FEDEM-5}
```

Here $`\boldsymbol x_q`$ is the projection onto the supporting face plane. Its barycentric coordinates are used for FEM reaction distribution when the projection is interior.

```math
r_c=\sqrt{R_p^2-d^2}\quad(0<d<R_p) \tag{FEDEM-6}
```

Here $`r_c`$ is sphere–plane intersection-disk radius. This geometric branch is only defined in its stated range.

```math
\chi=\frac{\operatorname{area}(\mathcal D(\boldsymbol x_q,r_c)\cap\triangle_f)}{\pi r_c^2} \tag{FEDEM-7}
```

Here $`\mathcal D`$ is the disk in the face plane and $`\triangle_f`$ the finite triangle. $`\chi\in[0,1]`$ multiplies the scalar contact-law resultant; it is a geometric overlap fraction.

The overlap fraction scales the selected force law. Before evaluating its relative velocity, locate the contact point on the normal segment and the FEM reaction weights:

```math
\boldsymbol x_c=\boldsymbol x_q+\tfrac12g\boldsymbol n_f \tag{FEDEMX-1}
```

Here $`\boldsymbol x_q`$ projected sphere center, $`g`$ signed surface gap and $`\boldsymbol n_f`$ face normal. This common point determines the rigid force arm where the sample has rotation.

```math
\lambda_a=\frac{\operatorname{area}\triangle(\boldsymbol x_q,\boldsymbol x_b,\boldsymbol x_c)}{A_f} \tag{FEDEMX-2}
```

Here $`a,b,c`$ are distinct face-vertex labels and $`A_f`$ current triangle area; the vertex with label $`c`$ in this formula is unrelated to the contact-point subscript. Cyclic permutation gives all three area coordinates. They sum to one for an interior projection.

```math
\boldsymbol v_{rel}=\boldsymbol v_p+\boldsymbol\omega_p\times(\boldsymbol x_c-\boldsymbol x_p)-\tfrac13\sum_{a=0}^2\boldsymbol v_a \tag{FEDEM-8}
```

Here $`\boldsymbol x_c`$ is the selected common contact point, $`\boldsymbol v_a`$ FEM vertex velocity and $`\boldsymbol v_p,\boldsymbol\omega_p`$ sample translational/angular velocity. Set the angular term to zero for an MPM point. This explicit branch uses face-centroid velocity, not barycentric velocity.

```math
\boldsymbol F_p=\chi(\boldsymbol F_n+\boldsymbol F_t) \tag{FEDEM-9}
```

Here $`\boldsymbol F_n,\boldsymbol F_t`$ are the shared normal and tangential law forces on the sample, evaluated from gap and relative velocity. Their closures and history return are derived in the [contact-law theory](../physics_model/contact_model/README.md).

```math
\boldsymbol f_a^F=-\lambda_a\boldsymbol F_p \tag{FEDEM-10}
```

Here $`\lambda_a`$ is the projected point’s triangle area coordinate and $`\boldsymbol f_a^F`$ the FEM reaction. For an interior projection the weights sum to one, so reactions sum to the opposite sample force. Exterior disk overlap uses the implemented absolute-area extension without renormalization; that extension does not have the same partition-of-unity guarantee.

```math
\boldsymbol\tau_p=(\boldsymbol x_c-\boldsymbol x_p)\times\boldsymbol F_p \tag{FEDEM-11}
```

Here $`\boldsymbol\tau_p`$ is DEM sphere torque about its center. Using the contact arm is necessary even when the FEM child has only translational nodes.

Sum the transferred forces to check the interface resultant:

```math
\sum_i\boldsymbol f_i^{sample}+\sum_a\boldsymbol f_a^F=\boldsymbol0 \tag{FEDEMX-3}
```

Here the sample force is either deposited to MPM grid nodes or retained on a rigid child. This identity follows from the two interpolation partitions for interior projections; the exterior absolute-area extension has the limitation stated above.

<a id="3-fem--lsdem-signed-distance-coupling"></a>

### 3. Explicit FEM node against a rigid level set

For a rigid level-set target, transform each FEM boundary node into the body frame. Differentiate the inverse rigid map to obtain the raw spatial SDF gradient; normal damping and friction use its normalized direction, while elastic energy differentiation retains its magnitude.

```math
\boldsymbol X_i=R^T(\boldsymbol x_i-\boldsymbol c) \tag{FD-1}
```

Here $`R,\boldsymbol c`$ rigid target frame/center and $`\boldsymbol x_i`$ FEM node. Gap is the target interpolant evaluated at this material coordinate.

```math
\nabla_xg_i=R\nabla_X\phi(\boldsymbol X_i) \tag{FD-2}
```

Here $`\phi`$ negative-inside body SDF and $`\nabla_xg_i`$ its raw spatial derivative. Normalize only to form the contact direction, retaining raw magnitude in an energy force.

```math
\boldsymbol v_r(\boldsymbol x_i)=\boldsymbol v_c+\boldsymbol\omega\times(\boldsymbol x_i-\boldsymbol c) \tag{FD-3}
```

Here $`\boldsymbol v_c,\boldsymbol\omega`$ rigid translation/angular velocity. Relative velocity subtracts this value from FEM node velocity at the same point.

Lump the current boundary area to each node and use the participating masses to obtain the relative damping mass. Applying the area-scaled normal law gives force on the FEM node; its opposite acts on the rigid body at the same point:

```math
A_i=\tfrac13\sum_{f\ni i}A_f \tag{FEDEM-12}
```

Here $`A_i`$ is lumped current boundary-node area and $`A_f`$ adjacent current triangle area. It converts the contact traction scale to force.

```math
m^*=(m_i^{-1}+m_r^{-1})^{-1} \tag{FD-4}
```

Here $`m_i`$ FEM nodal mass and $`m_r`$ rigid contact mass. This sample-mass convention is distinct from a deformable multi-node relative-coordinate effective mass.

```math
\boldsymbol F_i^n=-A_i k_n g_i\nabla_xg_i\quad(g_i<0) \tag{FEDEM-13}
```

Here $`g_i`$ is interpolated signed gap, $`k_n`$ normal traction stiffness and $`\nabla_xg_i`$ raw spatial SDF gradient. Differentiating $`A_ik_n\langle-g_i\rangle_+^2/2`$ with area frozen during this local force evaluation gives this force. The rigid body receives opposite force and its moment about the body center.

```math
\boldsymbol\tau_r=(\boldsymbol x_i-\boldsymbol c)\times(-\boldsymbol F_i) \tag{FD-5}
```

Here $`\boldsymbol F_i`$ complete force on FEM node. Applying its opposite at the same spatial point gives the rigid reaction and correct moment about its center.

<a id="soft-particle-contact"></a>

<a id="explicit-deformable--deformable-stencil"></a>

### 4. Explicit deformable–deformable boundary contact

A soft particle is an ordinary TET4 or HEX8 FEM volume with an extracted
triangular boundary. Bulk mass, constitutive history and material admissibility
remain those of FEM. Contact supplies boundary force; it does not replace the
bulk with a rigid sphere or a second level-set continuum.

Closest point–triangle/edge–edge geometry defines signed interpolation weights
with zero sum. Weights are fixed during each local force evaluation, while
geometry and history are refreshed at the owning explicit step.

```math
\boldsymbol r=\sum_iw_i\boldsymbol x_i \tag{SP-1}
```

Here $`\boldsymbol x_i`$ are current stencil vertices, $`w_i`$ signed closest-feature weights and $`\boldsymbol r`$ relative closest-point vector. Its nonzero norm is geometric separation and its normalized direction is the contact normal.

```math
\delta=h-\|\boldsymbol r\| \tag{SP-4}
```

Here $`h`$ contact thickness and $`\delta`$ geometric overlap, positive for active penetration. This thickness is not the bulk element size.

```math
\boldsymbol v_{rel}=\sum_iw_i\boldsymbol v_i \tag{SP-2}
```

Here $`\boldsymbol v_i`$ are nodal velocities and $`\boldsymbol v_{rel}`$ the corresponding work-conjugate relative velocity. The same signed weights must distribute the returned force.

Apply a scalar contact impulse $`J`$ along a fixed unit direction $`\boldsymbol n`$. Scattering it with the signed weights changes each velocity by $`w_iJ\boldsymbol n/m_i`$. Substituting those changes into (SP-2) gives:

```math
\Delta v_{rel,n}=\sum_iw_i\boldsymbol n\cdot\Delta\boldsymbol v_i=J\sum_iw_i^2/m_i \tag{SP-D1}
```

Here $`\Delta v_{rel,n}`$ is the relative normal-velocity change due only to that impulse and $`m_i>0`$ the participating lumped masses. Define effective mass by $`\Delta v_{rel,n}=J/m^*`$ and equate coefficients to obtain (SP-3). Weights and normal are frozen for this local impulse calculation.

```math
m^*=\left(\sum_iw_i^2/m_i\right)^{-1} \tag{SP-3}
```

Here $`m_i>0`$ are participating lumped masses and $`m^*`$ relative-coordinate effective mass. Apply a scalar impulse through the signed weights, calculate the resulting relative-velocity change, and invert its coefficient to derive this formula.

```math
K_n=A_ck_n \tag{SP-5}
```

Here $`A_c`$ geometric contact measure, $`k_n`$ traction stiffness and $`K_n`$ force stiffness. Tangential force stiffness uses the corresponding tangential traction coefficient and the same measure.

Evaluate the [shared contact law](../physics_model/contact_model/README.md) with that gap, relative velocity, effective mass and contact measure. Scatter the returned force through the same signed weights; this is the adjoint of relative-velocity interpolation:

```math
\boldsymbol f_i=w_i\boldsymbol F \tag{SP-6}
```

Here $`\boldsymbol F`$ complete contact-law force in the relative coordinate and $`\boldsymbol f_i`$ nodal force. Zero weight sum proves action–reaction; substituting the relative-velocity interpolation proves equality of nodal and contact power.

The [shared contact laws](../physics_model/contact_model/README.md) specify
normal energy/damping, tangential history and Coulomb return. Surface geometry
selects the stencil; the law returns its force; the signed transfer inserts it
into the FEM force balance. The FEM explicit integrator then advances velocity
and position under both bulk and area-scaled contact stability limits. Store
contact history once per physical step, retain surviving pairs across search
updates, and evaluate output from the accepted endpoint.

<a id="4-fully-coupled-affinebody--fem-barrier-ipc"></a>

### 5. Implicit geometry, interface energy and spatial pullback

For implicit contact, point–triangle/edge–edge geometry in three dimensions or finite-edge geometry in two dimensions defines the closest feature. During a Newton step the geometric sites depend affinely on the coupled unknowns:

```math
\boldsymbol z=\boldsymbol z_0+\boldsymbol B\boldsymbol q \tag{FEDEM-14}
```

Here $`\boldsymbol q`$ collects child nodal/control displacements and $`\boldsymbol z`$ the contact primitive sites. FEM nodes have identity support, MPM samples have frozen grid weights and affine-body vertices have four fixed affine weights. $`\boldsymbol B`$ is their block interpolation map, fixed within the step.

```math
s=d^2-d_{min}^2 \tag{FEDEM-15}
```

Here $`d`$ is exact closest-feature distance and $`d_{min}\geq0`$ prescribed complete clearance. This branch uses shifted squared distance; its activation value is computed with the same shift.

```math
\widehat s=(d_{min}+\widehat d)^2-d_{min}^2 \tag{FEDEM-16}
```

Here $`\widehat d>0`$ is activation thickness beyond clearance and $`\widehat s`$ the scalar barrier activation. The [shared barrier](../physics_model/contact_model/README.md#incremental-potential-contact) specifies its derivatives and normalization.

```math
E_c=\omega_c\widehat d\,b(s) \tag{FEDEM-17}
```

Here $`\omega_c`$ is the consumer’s geometric contact measure and $`b`$ the configured scalar barrier. Its coefficient must have the units required for $`E_c`$ to be an energy; do not multiply a unit-normalized law by an additional area or thickness twice.

Differentiate the local energy and pull its first and second derivatives back through the site map:

At fixed attempted-step support, $`\delta\boldsymbol z=\boldsymbol B\delta\boldsymbol q`$ and $`\delta\boldsymbol B=0`$. Insert this variation into $`\delta E_c=(\nabla_zE_c)^T\delta\boldsymbol z`$ and read off the coefficient of arbitrary free $`\delta\boldsymbol q`$ to get the residual below. Differentiate once more to obtain its tangent; no second derivative of the affine site map remains.

```math
\boldsymbol r^c=\boldsymbol B^T\nabla_zE_c \tag{FEDEM-18}
```

Here $`\boldsymbol r^c`$ is contact energy-gradient contribution in coupled coordinates. Substitute the site map into the first variation to obtain this pullback; the physical force has the opposite sign.

```math
\boldsymbol K^c=\boldsymbol B^T\boldsymbol H_c\boldsymbol B \tag{FEDEM-19}
```

Here $`\boldsymbol H_c=\nabla_z^2E_c`$ is the exact or selected PSD-projected full local Hessian. Differentiating the previous pullback gives this tangent because the site map is affine. Mixed child blocks are retained.

The same map must transfer trial motion and virtual work. This guarantees work-conjugate forces; projecting a contact Hessian, when selected, acts on the full local operator before assembly so mixed child response is retained:

```math
(\boldsymbol r^c)^T\delta\boldsymbol q=(\nabla_zE_c)^T\delta\boldsymbol z \tag{FEDEMW-1}
```

Here $`\delta\boldsymbol z=B\delta\boldsymbol q`$ is the variation of contact sites and $`\boldsymbol r^c=B^T\nabla_zE_c`$ its global pullback. Substitute the site variation to prove equality of local and global virtual work.

```math
\boldsymbol z(\eta)=\boldsymbol z_0+B(\boldsymbol q+\eta\Delta\boldsymbol q) \tag{FEDEMW-2}
```

Here $`\eta\in[0,1]`$ trial fraction and $`\Delta\boldsymbol q`$ Newton direction. FEM nodes, frozen-weight MPM points and affine vertices all follow this same induced linear trajectory during CCD.

### 6. Time discretization and coupled acceptance

Each child supplies its own inertial predictor and bulk residual. All blocks
are expressed in physical force units; a time-scaled affine incremental
potential is divided by its inertia scale before composition.

When both bulk models and the frozen-friction inner problem admit potentials, sum their consistently scaled terms and differentiate to obtain the coupled Newton system. Otherwise compose the physical residual and algorithmic tangent directly:

```math
\Pi(\boldsymbol q)=\Pi_A(\boldsymbol q_A)+\Pi_B(\boldsymbol q_B)+\sum_cE_c(\boldsymbol q)+D_f(\boldsymbol q;\widehat{\boldsymbol q}) \tag{FEDEMW-3}
```

Here $`\Pi_A,\Pi_B`$ are force-unit-compatible child inertial/material potentials and $`D_f`$ lagged-frame friction. Their stationarity yields the coupled Newton system below only where the material/interface response has this potential.

```math
\begin{bmatrix}\boldsymbol K_{AA}+\boldsymbol K_{AA}^c&\boldsymbol K_{AB}^c\\\boldsymbol K_{BA}^c&\boldsymbol K_{BB}+\boldsymbol K_{BB}^c\end{bmatrix}\begin{bmatrix}\Delta\boldsymbol q_A\\\Delta\boldsymbol q_B\end{bmatrix}=-\begin{bmatrix}\boldsymbol r_A+\boldsymbol r_A^c\\\boldsymbol r_B+\boldsymbol r_B^c\end{bmatrix} \tag{FEDEM-20}
```

Here $`A,B`$ denote the two child systems, $`\boldsymbol r_A,\boldsymbol r_B`$ their bulk/inertial residuals and $`\boldsymbol K_{AB}^c`$ mixed contact blocks from the pullback. Linearizing both force balances together yields this system. Essential conditions constrain the actual child unknowns.

Limit the common trial by both material domains and mixed collision clearance. For nonconservative force balance use a free-component residual merit, rather than an artificial elastic energy:

```math
\eta_{max}=\min(1,\eta_A,\eta_B,\eta_c) \tag{FEDEM-21}
```

Here $`\eta_A,\eta_B`$ limit child material/orientation admissibility and $`\eta_c`$ mixed-contact continuous collision clearance along the same trial trajectory. The line search only evaluates steps within this bound.

Refresh lagged friction after the inner solve and measure the remaining physical motion in velocity units:

```math
\varepsilon_f=\|\Delta\boldsymbol x_{probe}\|_\infty/\Delta t \tag{FEDEM-22}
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
| Explicit 1: `reset_message`, `update_verlet_tables` | Prepare current FEM load/boundary data, clear transient forces, update deforming FEM faces, and rebuild/refit DEM and cross-interface candidate/history tables. | Current sphere–triangle or FEM-node–SDF queries; same-body deformable contact retains its own valid stencils. |
| Explicit 2: `system_resolve` | Resolve DEM internal contacts, then FEM–DEM/LSDEM contact, then FEM–FEM soft contact. Sphere geometry/force uses (FEDEM-2)–(FEDEM-11), (FEDEMX-1)–(FEDEMX-2); SDF queries use (FD-1)–(FD-5), (FEDEM-12)–(FEDEM-13); soft pairs use (SP-1)–(SP-6). | Child force/torque/reaction accumulators and once-advanced contact histories. The interface force is area-weighted before it enters either child balance. |
| Explicit 3: `integration` | First call the DEM integrator with the resolved loads; then update FEM constitutive state, assemble its internal force and perform its explicit nodal update. | Both endpoint states and prescribed FEM motion; inspect the FEM Jacobian and sample endpoint equilibrium. The FEM diagnostic reassembly is not a second material increment. |
| Affine IPC 1: `_step_once` | Save FEM and affine accepted states, initialize any needed accepted acceleration, build both inertial predictors and begin the step's contact/friction reference. | Fixed accepted history and trial FEM/control displacements. Prescribed motion is applied consistently at the attempted endpoint. |
| Affine IPC 2: `assemble_system` | Assemble affine rigidity/joint/inertia, FEM bulk/inertia and the local map (FEDEM-14). Contact computes shifted barrier (FEDEM-15)–(FEDEM-17), gradient/Hessian (FEDEM-18)–(FEDEM-19). | Full diagonal and mixed blocks in one force-scaled system (FEDEM-20); apply both children's constraints after composition. |
| Affine IPC 3: solve / line search | Solve the shared correction, limit material/self-/mixed-contact motion by (FEDEM-21), evaluate the common trial trajectory (FEDEMW-2), and reassemble actual physical force. | Accepted nonlinear iterate or shorter trial. Use potential composition (FEDEMW-3) only when the selected response has that potential. |
| Affine IPC 4: refresh / accept | `solve_lagged_friction_fixed_point` refreshes load/frame and probes (FEDEM-22). On common force/motion convergence, finalize FEM Newmark motion and accept affine controls/history; servo feedback uses the accepted reactions. | A single accepted endpoint. Failure restores both children and interface history before retrying. |

Virtual work (FEDEMW-1) explains the transpose force map, but does not remove
the need to evaluate the actual local gap and material state at each trial.

## Soft-particle contact setup

The deformable bodies are configured on the FEM child before any optional
FEDEM construction. Multiple compatible meshes can be appended with
`add_soft_particle`:

```python
fem = gt.FEM(log=False)
fem.set_configuration(dimension=3, solver_type="Explicit")
fem.add_soft_particle(first_tet_mesh)
fem.add_soft_particle(second_tet_mesh)
fem.add_material(
    "NeoHookean", density=1000.0,
    young_modulus=2.0e5, poisson_ratio=0.3,
)
fem.add_soft_particle_contact(
    "Linear",
    search="BVH",                 # or "LinkedCell"
    bvh_rebuild_interval=100,      # explicit solver steps; default 1000
    ContactThickness=1.0e-2,
    NormalStiffness=1.0e7,
    TangentialStiffness=5.0e6,
    Friction=0.3,
    NormalViscousDamping=0.1,
    TangentialViscousDamping=0.1,
    verlet_distance_multiplier=0.1,
)
fem.run()
```

Default law parameters apply to every distinct body pair. Use
`add_soft_particle_property(body1, body2, ...)` to override one pair. The
`HertzMindlin` law accepts `ShearModulus`, `Poisson`, `Restitution`,
`Friction`, and `ContactThickness`.

For BVH searches, `bvh_rebuild_interval` is a positive integer measured in
solver steps. The first search builds; later searches refit until that many
steps have elapsed since the last rebuild, then rebuild on the next query.
This preserves the Verlet displacement trigger and contact-history transfer.
For explicit FEM--DEM and FEM--LSDEM cross-contact, set the same keyword in
`coupling.memory_allocate({...})`; its default is also `1000`. The DEM child's
own contact tree uses its separate `dem.memory_allocate` setting. Implicit IPC
continues to rebuild for every new candidate query.

The broad phase rejects same-body topology and produces both directed
point--triangle and unordered edge--edge candidates. The PT law uses the
oriented signed gap and current lumped nodal surface area; the two directed PT
passes each receive half that area. EE uses unsigned segment distance and
therefore requires a positive `ContactThickness` to act before edge crossing.
Tangential history survives Verlet rebuilds through a device hash keyed by
contact kind and stencil. All narrow-phase, force, friction, area-update, and
history operations are Taichi kernels/functions.

For a rigid LSDEM target, use `FEDEM` with `scheme="LSDEM"`: FEM boundary
nodes query the rigid body's existing SDF. For an implicit elastic volume soft
particle against an AffineBody, use `FEDEM` with `scheme="AffineBody"` and the
`BarrierIPC` model; that fully coupled route rebuilds PT/EE collision candidates during
Newton/CCD and does not use a Verlet multiplier.

## Construction order

```text
configure and allocate DEM/LSDEM/AffineBody; add its material and bodies
-> configure FEM; add mesh, material, and boundaries
-> construct FEDEM(dem, fem)
-> set coupling configuration and synchronized solver
-> select the FEM boundary surface
-> allocate coupling capacities
-> choose Linear/HertzMindlin or IPC and add every active pair property
-> select output and run
```

The public constructor is `geotaichi.FEDEM()`.

## Maintained examples

- `examples/fedem/ExplicitLevelSetSoftParticle/explicit_levelset_soft_particle.py` launches a free TET4
  soft particle at a fixed LSDEM sphere. Only the rigid sphere owns an SDF;
  current FEM boundary nodes query `gapn`, and the linear DEM law transfers
  equal-and-opposite force/torque with friction.
- `examples/fedem/ImplicitAffineIPCSoftParticle/implicit_affine_ipc_soft_particle.py` uses the same sphere
  asset and an elastic TET4 soft particle with a constrained top face. It runs
  pair-local frictional IPC with mixed PT/EE culling, CCD, Armijo line search,
  PSD projection, HashTriplet assembly, and device PCG.

Both scripts accept `GT_ARCH`, `GT_FEDEM_SEARCH`, `GT_FEDEM_DT`,
`GT_FEDEM_TIME`, `GT_FEDEM_SAVE_INTERVAL`, and `GT_FEDEM_SAVE_PATH`.
The implicit script additionally accepts `GT_FEDEM_ASSEMBLE_TYPE` and
`GT_FEDEM_LINEAR_SOLVER`; the impact speed is controlled by
`GT_FEDEM_IMPACT_SPEED`. The first implicit step includes Taichi JIT time for
the analytic volume/contact Hessian and is therefore much slower than later
steps.

## Minimal usage

```python
import geotaichi as gt

gt.init(arch="gpu", default_fp="float64", log=False)

dem = gt.DEM(log=False)
fem = gt.FEM(log=False)

# Configure, allocate, and populate both child models first.
coupling = gt.FEDEM(dem=dem, fem=fem, log=False)
coupling.set_configuration(
    domain=[2.0, 2.0, 2.0],
    gravity=[0.0, 0.0, -9.81],
    search="LinkedCell",  # or "BVH"
    log=False,
)
coupling.set_solver(
    {
        "Timestep": 1.0e-5,
        "SimulationTime": 0.1,
        "SaveInterval": 1.0e-3,
        "SavePath": "OutputData/fedem",
    },
    log=False,
)
coupling.add_surface(
    body_ids=[0],
    modifier={"Orientation": "Parallel", "Direction": [0, 0, 1]},
)
coupling.memory_allocate(
    {
        "contact_coordination_number": 32,
        "max_contact_pairs": 32000,
        "max_facet_cell_pairs": 200000,  # linked-cell explicit branch
        "max_levelset_cell_pairs": 64000,  # linked-cell LSDEM branch
        "verlet_distance_multiplier": 0.1,
    }
)
coupling.choose_contact_model("Linear")
coupling.add_property(
    DEMmaterial=0,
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

Use `choose_contact_model`, `add_property`, and `add_surface`, matching
`src/mpdem`.
The legacy `run(callback=...)` spelling is forwarded to the DEM engine's servo
callback. Prefix other child setup callbacks with `dem_`; `function` is the
coupled post-step Taichi callback.

For explicit LSDEM, keep the same public lifecycle, configure the DEM child
with `scheme="LSDEM"`, and select `Linear` or `HertzMindlin`. Each current FEM
boundary node queries `dem.scene.box.distance` and `calculate_gradient` for
the rigid target. Its nodal force is weighted by one third of the current area
of every incident boundary triangle; the rigid receives the exact opposite
force and moment. The coupling never builds or advects an SDF for the FEM
body.

For an elastic implicit FEM soft particle and `scheme="AffineBody"`, select
`BarrierIPC`. TET4/HEX8 volumes expose their triangulated boundary; TRI3
membranes use their mesh directly:

```python
coupling.choose_contact_model(
    "BarrierIPC", dhat=2.0e-2, dmin=0.0, kappa=5.0e4,
    friction_coefficient=0.3, epsv=1.0e-3,
    friction_mode="lagged", friction_iterations=-1,
    friction_tolerance=1.0e-7, friction_max_iterations=50,
)
coupling.add_ipc_property(
    AffineBody=0, FEMbody=0,
    property={"dhat": 1.0e-2, "kappa": 1.0e5,
              "friction_coefficient": 0.4},
)
```

The `-1` mode strictly certifies the mixed lagged-friction fixed point.  It
refreshes the coupled normal force and tangent frame after a complete Newton
solve, measures the unapplied physical surface/FEM correction in velocity
units, and rolls the whole step back if the safety cap is reached first.

The mixed IPC Newton system places AffineBody control blocks before FEM nodal
blocks. `assemble_type` may be `"COO"` or `"HashTriplet"` and
`linear_solver` may be device `"PCG"` or the explicitly selected host
`"Scipy"` solve. Device PCG accepts an absolute
`linear_solver_tolerance` and a scale-independent
`linear_solver_relative_tolerance`; convergence uses the larger of the two
thresholds when both are explicitly supplied. Setting only the absolute keyword
selects absolute-only stopping; no extra relative-zero keyword is required.
Current and swept contact candidates are rebuilt for every
Newton/CCD query, so this implicit route does not use a Verlet multiplier.
The mixed raw source reserves at most 132 non-diagonal blocks per PT term and
82 per EE term. Barrier and friction have separate contributions; equal-control
and equal-node terms accumulate directly into the diagonal.

The implicit branch also accepts `enable_step_retry` (default `False`),
`step_retry_max_retries` (default `2`), `step_retry_reduction` (default `0.5`),
and `step_retry_minimum_timestep` (default `0`, meaning no lower bound).
Retries are transactional and apply only to `NewtonConvergenceError`; capacity,
configuration, and unrelated runtime errors propagate immediately. A reduced
timestep is retained after success. Exhaustion restores the entry timestep and
exposes the bounded attempt/contact/linear-solver record through
`diagnostics_snapshot()`.

### Pressure-controlled AffineBody platens

An AffineBody wall can be made kinematic inside the fully coupled IPC solve with
`prescribe_affine_body_velocity(body_id, velocity)`. All four affine controls
receive the same velocity and their end-of-step positions are eliminated from
the Newton correction, so the wall translates without rotating or deforming.

`add_affine_body_pressure_servo` adds normal stress control. The mixed IPC
gradient is reduced to the wall resultant

```math
\boldsymbol F_b=\sum_{a=0}^3\boldsymbol f_{b,a}^{IPC} \tag{SERVO-1}
```

Here $`b`$ prescribed affine platen, $`a`$ its four controls and $`\boldsymbol f_{b,a}^{IPC}`$ physical contact force on each control. The sum is platen resultant.

```math
p_b=\max(0,-\boldsymbol F_b\cdot\boldsymbol n_b)/A_b \tag{SERVO-2}
```

Here $`\boldsymbol n_b`$ points from platen into specimen, $`A_b>0`$ loaded area and $`p_b`$ measured compressive pressure. The sign converts the opposing reaction into positive compression.

```math
\boldsymbol v_b=\boldsymbol n_b\operatorname{clip}[g(p^\star-p_b)/p^\star,-v_{max},v_{max}] \tag{SERVO-3}
```

Here $`p^\star>0`$ target pressure, $`g`$ velocity gain and $`v_{max}`$ speed cap. The accepted endpoint pressure determines the next step’s prescribed normal velocity.

Thus contact and material response remain in the converged IPC system; the
controller changes only the next wall boundary value. The accepted pressure
and velocity history is available as `engine.affine_pressure_history`.

## Contact and search invariants

For the ordinary sphere branch, the sphere sees the mean velocity of the three
FEM face nodes, including its own rotational contact-point velocity. The normal law is one-sided with
respect to the oriented surface. Contact force is multiplied by the exact
sphere-section/triangle intersection fraction. The particle force is
distributed with opposite sign to the three FEM nodes using the source's
absolute subtriangle weights. Those weights sum to one for a projection inside
the face; they are intentionally not renormalized when the projected center is
outside the face but its circular section still intersects it. The migrated
source torque convention is retained exactly.

The deforming face size is not assumed constant. Every linked-cell
coupling-list rebuild
counts all linked cells overlapped by each face AABB expanded by particle
radius and skin, performs a prefix sum, then fills a compact membership list.
The sphere list is rebuilt when either the DEM Verlet criterion or FEM surface
motion exceeds half the skin. A rigid LSDEM SDF can rotate without translating
its center, so its broad phase is rebuilt every explicit step and does not
reuse a Verlet list. That search inserts every current rotated rigid level-set
AABB into linked cells or an LBVH, queries only FEM boundary nodes, and uses
the rigid SDF as the narrow phase. Linked-cell rigid memberships use a
count--prefix-sum--fill pass bounded by `max_levelset_cell_pairs`; BVH leaves
use each rigid body's own AABB rather than a global maximum-radius surrogate.
Capacity overflow raises an error instead of dropping contacts.

For IPC, collision culling applies topology and cross-system exclusions before
exact distance evaluation. The analytic Hessian path classifies the closest
feature first and dispatches PP, PE, PT, or EE device kernels separately. This
preserves the exact analytic formulas while avoiding one oversized Taichi AST
that statically expands every feature Hessian.

## Compatibility

- `scheme="DEM"` and `scheme="LSDEM"` use explicit FEM plus the selected
  Linear/Hertz--Mindlin DEM law. Internal FEM Barrier IPC is not combined with
  this penalty-contact path.
- `scheme="AffineBody"` uses implicit elastic FEM and coupled IPC. Standalone
  FEM contact and FEM elastoplasticity are rejected in this route.
- Mixed FEM--AffineBody IPC supports pair-local lagged Coulomb friction with
  `friction_coefficient`, `epsv`, and one or more coupled
  `friction_iterations`. The frozen PT/EE closest-feature frame and barrier
  normal force are refreshed between fixed-point iterations while the
  beginning-of-step positions remain fixed. AffineBody self-contact must still
  use lagged friction with its own `friction_iterations=1`; fully implicit
  mixed or affine self-friction is not accepted by this fully coupled engine.
- Classical TET4/HEX8, classical TRI3, cloth TRI3, and explicit HEX8
  elastic FEM supplies the explicit deforming surface. The implicit
  soft-particle--AffineBody IPC route is covered with a TET4 volume regression
  and remains elastic FEM only.
- All hot-path search, contact, force transfer, and time integration remains
  in Taichi kernels. Python owns setup, capacity validation, time-loop control,
  and output only.

Focused coverage is under `tests/integration/fedem/`.
