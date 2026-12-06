# Isogeometric Analysis–Material Point Method (IGA–MPM) Coupling with IPC and Plasticity

`src/igampm` couples deformable NURBS IGA patches with MPM bodies through
either explicit DEM-law contact or one fully coupled implicit IPC solve.

[Theory log and derivations](#iga--mpm-coupling-theory-log) | [Examples](../../examples/)

## Example-backed capabilities

- Explicit isogeometric analysis–material point method (IGA–MPM) contact: [3D DEM-law example](../../examples/igampm/iga_mpm_explicit_dem_contact/iga_mpm_explicit_dem_contact.py).
- Fully coupled implicit IGA–MPM incremental potential contact (IPC): [3D deformable NURBS ramp and MPM block](../../examples/igampm/iga_mpm_barrier_contact/iga_mpm_barrier_contact.py), with Neo-Hookean, Drucker–Prager, or von Mises MPM material selection.
- Axisymmetric IGA–MPM soil–structure interaction: [Drucker–Prager CPT](../../examples/igampm/cpt_dp/cpt_dp.py), using QuadBSpline MPM on the implicit IPC route.
- Solid IGA structures with DP soil: [flexible barrier](../../examples/igampm/flexible_barrier/flexible_barrier.py), defaulting to the unit-depth 2D plane-strain section with QuadBSpline MPM and lagged Coulomb friction (`--dimension 3` selects the thick 3D slab), and [3D upper-clamped wavy plate](../../examples/igampm/wavy_plate_collapse/wavy_plate_collapse.py), with frictionless IPC.
- The ramp and CPT IPC examples disable coupled friction; the flexible-barrier example enables it.

The 2D barrier uses coordinates `(x, z)` (stored in the two native coordinate
slots), an 8 m by 4 m soil column and a 1 m by 5 m solid IGA plate.
With the default 0.1 m MPM grid and two particles per axis per cell, it has
12,800 material points. Mass and force are per unit out-of-plane depth.
Ordinary nonassociated DP keeps friction 30 degrees and dilation zero;
the barrier retains the lagged-friction fixed point. Its device linear solve
uses absolute tolerance `1e-10` to resolve the Newton force tolerance floor.
The CPT and barrier use the shared finite-grid QuadBSpline boundary polynomials
for values, gradients, and IPC position Hessians. Changing a CPT run from
Linear to QuadBSpline requires starting from frame zero; its restart guard
rejects an old Linear checkpoint. The native explicit CPT route remains GIMP.

The axisymmetric CPT script defaults to ordinary `DruckerPrager`. Run the
nonassociated IPC case with friction 30 degrees and dilation zero from the
repository root:

```bash
python examples/igampm/cpt_dp/cpt_dp.py --contact ipc --dilation-angle 0 --inexact-newton
```

The optional state-dependent case uses
`--contact ipc --state-dependent --inexact-newton` instead. Its
`StateDependentDruckerPrager` parameters match the native MPM SDMC CPT:
`e0=0.62`, `e_Tao=0.90`, `lambda_c=0.119`, `ksi=0.23`, `nd=1.70`, `nf=2.68`,
`fai_c=30`, and cohesion 3 kPa, with density 1600 kg/m³, Young's modulus
60 MPa, and Poisson's ratio 0.30. Initial stress remains
`(-75, -150, -75, 0, 0, 0)` kPa and top pressure remains 150 kPa.
Dilation evolves with the state law; this route does not take `--dilation-angle`.
For this state-dependent CPT, `--dt` is the maximum timestep. After a failed
attempt, the driver retains the accepted cutback until four consecutive steps
converge within 12 Newton iterations, then doubles it up to that maximum.
Output-time clipping does not reduce this cap. The cap and consecutive-step
count are checkpointed; older checkpoints start with the requested maximum.
The constitutive law and force, motion, and contact convergence checks are unchanged.
The finite-strain DP model retains its own return mapping; matching SDMC's
state parameters does not make the two constitutive integrations identical.
The nonsymmetric HashTriplet solve preserves the BiCGSTAB recurrence and
verifies `b-A*x` before convergence, restarting only if that check fails.

The wavy-plate script saves complete physical-state checkpoints beside its
VTUs. Its `--resume` option loads a saved output frame in `--output-dir`;
geometry, materials, output interval, and the final history row must match
that checkpoint. Reference geometry is initialized before restoring the
deformed state, and output numbering continues after the existing frames.

The implicit Newton loop evaluates the constrained residual first and builds a
Hessian only if another correction is needed. Within that trial, finite-strain ULMPM
shares its deformation and plastic spectral response between force and tangent.
The HashTriplet path scatters IGA element blocks directly to permanent reduced
slots; contact remains bucket-reduced and MPM uses the existing dynamic mapping.
This changes assembly traffic, not the PSD projection or non-associated flow rule. The residual-merit
line search uses the assembled constrained operator: for the exact prescribed
correction $`p_c`$, recover free physical rows through
$`(Kp)_f=(A_{\mathrm{DBC}}p)_f+b_f-b_{\mathrm{DBC},f}`$.
This avoids retaining an additional unconstrained raw IGA matrix.

For nonassociated DP, residual Armijo also accepts a feasible trial when both
the base and trial force norms already satisfy the original force tolerance.
Newton still requires the physical correction and prescribed-motion bounds,
and lagged friction still requires its refreshed equilibrium probe. This avoids
requiring further force decrease below assembly precision while finishing motion
convergence. Finite-strain plasticity refines its SVD reconstruction before
evaluating stress and tangent; the constitutive law and tolerances are unchanged.

The CPT and barrier scripts expose `--small-mass-ratio` (default zero). It uses
the shared [finite-strain ULMPM cutoff](../mpm/README.md), records discarded grid mass
and momentum, and rejects a restart with a different ratio. A nonzero ratio
changes particle support and is an optional approximation, not a force-tolerance
relaxation.

The CPT script also accepts `--resume path/to/latest_state.npz`. It initializes
reference geometry before restoring physical fields, checks material/grid/output
settings, and continues frame numbering in the checkpoint's output directory.
IGA VTU numbering follows the restored solver output count, so resumed pile
frames keep the same indices as their MPM particle frames.
The CPT pile uses velocity constraints, so reduced timesteps also reduce the
prescribed penetration increment. Resuming an older checkpoint preserves its
existing penetration depth; it does not correct past boundary-motion errors.
Diagnostics beyond the restored step are retained in a separate pre-resume log;
a fresh output directory can instead be used for an independent replay.

## Package layout

| Path | Responsibility |
| --- | --- |
| `geometry/` | NURBS closest-point geometry and surface topology |
| `contact/` | Barrier, friction, CCD, and coupled contact assembly |
| `contact/DEMContactModelBase.py` | Shared DEM property ownership for explicit contact |
| `contact/LinearDEMContactModel.py`, `contact/HertzMindlinDEMContactModel.py` | Explicit DEM contact laws |
| `contact/ExplicitContact.py` | Device point--NURBS culling, projection, history, and force transfer |
| `engines/CoupledEngine.py` | Composed public engine and field allocation |
| `engines/ExplicitEngine.py` | Explicit IGA/MPM/contact step orchestration |
| `engines/ContactEngine.py` | Point--NURBS queries, barrier assembly, and contact energy |
| `engines/ImplicitEngine.py` | Fully coupled assembly, material/contact ACCD, Newton, and Armijo search |
| `engines/FrictionEngine.py` | Lagged and fully implicit friction orchestration and kernels |
| `engines/FullyImplicitFriction.py` | Exact Taichi friction residual/Jacobian blocks |
| `ContactManager.py` | Contact model and parameter validation |
| `GalleryRecorder.py` | Synchronized IGA and MPM VTU frames |
| `mainIGAMPM.py` | Public coupling facade |

## IGA--MPM coupling theory log

### 1. Coupled balance and admissible geometry

The [IGA continuum](../iga/README.md) and [MPM continuum](../mpm/README.md)
retain their bulk balances and material histories. Contact adds equal/opposite
interface forces between an MPM boundary sample and a NURBS curve/surface.
Positive rational weights, regular parameterization and feasible initial
clearance are assumed. Axisymmetric quantities use one radian consistently
in both children and contact. Initial state and essential/traction conditions
are those of each child; contact is an additional unilateral interface law.

### 2. Spatial maps and closest-point search

```math
\boldsymbol X(\boldsymbol\xi,\boldsymbol q)=\sum_AR_A(\boldsymbol\xi)(\boldsymbol P_A^n+\boldsymbol u_A^I) \tag{IM-1}
```

Here $`\boldsymbol\xi`$ is a one-/two-dimensional boundary parameter, $`A`$ a control index, $`R_A`$ rational basis, $`\boldsymbol P_A^n`$ accepted control position and $`\boldsymbol u_A^I`$ IGA displacement. $`\boldsymbol q`$ collects both children’s displacement unknowns.

```math
\boldsymbol x_s(\boldsymbol q)=\boldsymbol x_s^n+\sum_iS_{si}\boldsymbol u_i^M \tag{IM-2}
```

Here $`s`$ labels an MPM surface sample, $`i`$ grid node, $`S_{si}`$ its fixed interpolation weight during the step and $`\boldsymbol u_i^M`$ grid displacement. The weights sum to one on complete support.

```math
\boldsymbol r=\boldsymbol X-\boldsymbol x_s \tag{IM-3}
```

Here $`\boldsymbol r`$ points from the MPM sample to a NURBS boundary point. Its norm $`d`$ is geometric separation, not signed penetration.

```math
\boldsymbol\xi^*=\operatorname*{arg\,min}_{\boldsymbol\xi\in\Omega_\xi}\tfrac12\boldsymbol r^T\boldsymbol r \tag{IM-4}
```

Here $`\Omega_\xi`$ is the full permitted curve/surface parameter domain. Span candidates and domain edges/corners must be considered; one local stationary root is not a global closest-point certificate.

At an interior closest point, differentiate the squared-distance objective with respect to free boundary parameters. At a domain edge restrict this calculation to free coordinates; compare span interiors, edges and corners to identify the closest feature:

```math
g_a=\boldsymbol r\cdot\boldsymbol t_a=0 \tag{IM-5}
```

Here $`\boldsymbol t_a=\partial\boldsymbol X/\partial\xi_a`$ is a free-parameter tangent and $`g_a`$ stationarity residual. Only free coordinates participate at a parameter-domain boundary; a fixed corner has no parameter derivative.

```math
H^\xi_{ab}=\boldsymbol t_a\cdot\boldsymbol t_b+\boldsymbol r\cdot\boldsymbol X_{,ab} \tag{IM-6}
```

Here $`H^\xi`$ is the closest-parameter Hessian obtained by differentiating stationarity. The curvature term contains the second parameter derivative of the NURBS map. A unique closest point with nonsingular free-coordinate Hessian is assumed for the following derivatives.

### 3. Explicit finite-radius contact and conservative transfer

The explicit penalty model uses a finite sample radius and a force-on-sample normal. Obtain its gap and normal from the closest point, then interpolate the target velocity with the same rational basis:

```math
g=\|\boldsymbol x_s-\boldsymbol X(\boldsymbol\xi^*)\|-R_s \tag{IM-23}
```

Here $`R_s`$ is explicit sample radius and $`g`$ penalty gap. This radius is not added again to IPC clearance. The shared Linear/Hertz–Mindlin laws evaluate normal/tangential force from this gap and relative contact velocity.

```math
\boldsymbol n_{exp}=(\boldsymbol x_s-\boldsymbol X^*)/d \tag{IMEXP-1}
```

Here $`\boldsymbol X^*`$ closest NURBS point and $`d`$ separation. The explicit force-on-sample normal is opposite the relative vector used in the IPC distance derivation.

```math
\boldsymbol v_s^I=\sum_AR_A(\boldsymbol\xi^*)\boldsymbol v_A^I \tag{IMEXP-2}
```

Here $`\boldsymbol v_s^I`$ boundary velocity. Relative contact velocity is sample velocity minus this interpolated value, using the same current closest coordinates as force transfer.

The [shared contact law](../physics_model/contact_model/README.md) uses that gap and relative velocity. Axisymmetry adds reference-radius measure; transfer the resulting force to IGA controls and MPM grid supports using their respective basis weights:

```math
w_s^{axi}=R_s^0\overline w_s \tag{IM-25}
```

Here $`R_s^0`$ is reference radial coordinate and $`\overline w_s`$ meridional sample measure, giving contact measure per radian. This radial coordinate is distinct from the explicit contact radius in (IM-23).

```math
\boldsymbol f_A^I=-R_A(\boldsymbol\xi^*)\boldsymbol F_s \tag{IM-24}
```

Here $`\boldsymbol F_s`$ is force on the MPM sample and $`\boldsymbol f_A^I`$ control reaction. MPM deposits the sample force with $`S_{si}`$; both partitions of unity prove cancellation of the resultants.

Partition of unity cancels total force. Substituting the rational position identity proves normal-force moment balance, while substituting the velocity interpolation proves the contact-power identity:

```math
\boldsymbol x_s\times(f_n\boldsymbol n_{exp})+\sum_A\boldsymbol P_A\times[-R_Af_n\boldsymbol n_{exp}]=\boldsymbol0 \tag{IMEXP-3}
```

Here $`f_n`$ repulsive normal magnitude. The NURBS position identity reduces the moment sum to the cross product of parallel relative position and normal force, proving normal-force angular balance.

```math
\mathcal P_c=\boldsymbol F_s\cdot(\boldsymbol v_s-\boldsymbol v_s^I) \tag{IMEXP-4}
```

Here $`\boldsymbol F_s`$ full force on the sample and $`\boldsymbol v_s`$ its velocity. Substitute control reactions into the sum of child force powers to derive this contact-work identity.

Combine the active contact scale with both children’s bulk stability bounds before advancing the common endpoint:

```math
\Delta t_c\sim\sqrt{m_{min}/k_{max}} \tag{IMEXP-5}
```

Here $`m_{min}`$ relevant effective contact mass and $`k_{max}`$ maximum selected tangent stiffness. Combine this contact scale with both children’s bulk explicit stability limits.

<a id="3-exact-direct-point--nurbs-coupling-derivatives"></a>

### 4. Implicit closest-point derivatives and barrier assembly

Implicit contact uses strictly feasible clearance rather than the explicit penalty radius. For a fixed closest-feature branch, differentiate the relative vector and parameter stationarity with respect to each child’s displacement:

```math
J_A=R_A\boldsymbol I \tag{IM-7}
```

Here $`J_A`$ is the fixed-parameter derivative of $`\boldsymbol r`$ with respect to IGA control displacement. $`\boldsymbol I`$ is the spatial identity.

```math
J_i=-S_{si}\boldsymbol I \tag{IM-8}
```

Here $`J_i`$ is the corresponding derivative with respect to MPM grid displacement; the sign follows the relative-vector definition.

```math
(M_A)_{a,:}=R_A\boldsymbol t_a^T+R_{A,a}\boldsymbol r^T \tag{IM-9}
```

Here $`M_A=\partial\boldsymbol g/\partial\boldsymbol u_A^I`$ at fixed parameter and $`R_{A,a}`$ is a parameter derivative. The second term accounts for the moving tangent.

```math
M_i=-S_{si}T \tag{IM-10}
```

Here row $`a`$ of $`T`$ is $`\boldsymbol t_a^T`$, and $`M_i`$ is the fixed-parameter stationarity derivative for MPM node $`i`$.

Set the total differential of stationarity to zero and solve for closest-coordinate motion. The envelope theorem cancels that motion in the first squared-distance derivative; substituting it into the second derivative gives the Schur complement:

Differentiate stationarity (IM-5) along a coupled displacement change. Both the closest parameter and mechanical coordinates vary:

```math
H^\xi\delta\boldsymbol\xi+\sum_jM_j\delta\boldsymbol q_j=\boldsymbol0 \tag{IM-D1}
```

Here $`H^\xi`$ is (IM-6), $`M_j`$ is (IM-9) or (IM-10), and $`\delta\boldsymbol\xi`$ contains only free closest parameters. With a nonsingular free-coordinate Hessian, solve this equation for one mechanical variation to obtain (IM-11).

```math
\frac{\partial\boldsymbol\xi^*}{\partial\boldsymbol q_j}=-(H^\xi)^{-1}M_j \tag{IM-11}
```

Here $`j`$ denotes either child’s vector unknown block. This follows by setting the total differential of stationarity to zero and solving for the closest-coordinate differential.

```math
\nabla_j z=2J_j^T\boldsymbol r \tag{IM-12}
```

Here $`z=d^2`$ is the minimized squared distance. The parameter-motion term vanishes in the first derivative because the free-coordinate stationarity residual is zero.

```math
H^z_{ij}=2[J_i^TJ_j-M_i^T(H^\xi)^{-1}M_j] \tag{IM-13}
```

Here $`H^z_{ij}`$ is the exact squared-distance Hessian block. Differentiate the previous gradient, substitute the implicit-coordinate derivative, and collect terms to obtain this expression. At feature switches derivatives are piecewise; singular geometry is not repaired by inventing a parameter derivative.

Insert the IGA and MPM Jacobians into this expression to obtain all three independent block families. The reverse mixed block is the transpose:

```math
H^z_{AB}=2[R_AR_B\boldsymbol I-M_A^T(H^\xi)^{-1}M_B] \tag{IMBLOCK-1}
```

Here $`A,B`$ IGA controls and all stationarity quantities are those of (IM-9). Substitute their fixed-parameter spatial Jacobians into (IM-13) to obtain the IGA block.

```math
H^z_{Ai}=2[-R_AS_{si}\boldsymbol I+M_A^T(H^\xi)^{-1}S_{si}T] \tag{IMBLOCK-2}
```

Here $`i`$ MPM grid index. This is the mixed block; the reverse block is its transpose for the squared-distance energy.

```math
H^z_{ij}=2S_{si}S_{sj}[\boldsymbol I-T^T(H^\xi)^{-1}T] \tag{IMBLOCK-3}
```

Here $`i,j`$ MPM grid indices and rows of $`T`$ free NURBS tangents. The subtracted Schur term retains closest-coordinate motion.

Compose the minimized squared distance with the shifted barrier. Applying the scalar chain rule gives the interface residual and full coupled Hessian:

```math
E_s=w_s b(z-d_{min}^2) \tag{IM-14}
```

Here $`w_s`$ is the configured contact measure/coefficient, $`d_{min}`$ complete minimum clearance and $`b`$ the [shifted squared-distance barrier](../physics_model/contact_model/README.md#finite-clearance-offset-barrier). Its activation and normalization follow the same shift.

```math
\boldsymbol r_j^c=w_sb^{\prime}\nabla_jz \tag{IM-15}
```

Here $`\boldsymbol r_j^c`$ is contact energy gradient in coupled coordinates and $`b^{\prime}`$ scalar derivative at the shifted squared distance. Physical contact force has opposite sign.

```math
K_{ij}^c=w_s[b^{\prime\prime}(\nabla_iz)(\nabla_jz)^T+b^{\prime}H^z_{ij}] \tag{IM-16}
```

Here $`K_{ij}^c`$ is the exact coupled contact Hessian. Apply the chain rule to the gradient above to obtain it; both IGA–MPM mixed blocks are essential.

Both interpolation bases reproduce constants, so the relative vector is invariant under a common translation. The resulting gradient null mode proves action–reaction:

```math
\sum_Ag_A^c+\sum_ig_i^c=\boldsymbol0 \tag{IMBLOCK-4}
```

Here $`g^c`$ contact gradient blocks. Insert the two partitions of unity into (IM-15); the relative-vector translation derivatives cancel.

For an optional spectral projection, collect the spatial and stationarity maps into a low-rank factorization. Equivalent derivatives with respect to distance and squared distance obey:

```math
\alpha_b=\varphi^{\prime}(d)/(2d) \tag{IMBLOCK-6}
```

Here $`\varphi(d)=b(d^2-d_{min}^2)`$ composed scalar barrier and $`\alpha_b`$ alternative reduced-Hessian coefficient, equal to the squared-argument first derivative.

```math
\beta_b=\tfrac14[\varphi^{\prime\prime}(d)/d^2-\varphi^{\prime}(d)/d^3] \tag{IMBLOCK-7}
```

Here $`\beta_b`$ equals the squared-argument second derivative. Applying the distance-to-squared-distance chain rule recovers the reduced operator in (IM-16b).

```math
Q_j=\begin{bmatrix}J_j\\M_j\end{bmatrix} \tag{IM-16a}
```

Here $`J_j`$ and $`M_j`$ are the spatial and stationarity Jacobians above. Concatenating these blocks over all unknowns gives $`Q`$, with spatial dimension plus free-parameter dimension rows.

```math
K_{red}=w_s\operatorname{diag}[2b^{\prime}\boldsymbol I+4b^{\prime\prime}\boldsymbol r\boldsymbol r^T,-2b^{\prime}(H^\xi)^{-1}] \tag{IM-16b}
```

Here $`\operatorname{diag}`$ denotes two diagonal blocks and scalar derivatives use the shifted squared-distance argument. Substituting the distance gradient and Schur-complement Hessian into (IM-16) gives $`H_c=Q^TK_{red}Q`$; the spatial and free-parameter blocks retain the complete contact coupling.

Form the Gram matrix on the numerical row space of the factor, transform the complete operator to that orthonormal space, clamp its negative eigenvalues and pull it back. This retains mixed coupling and the correct Euclidean metric:

```math
W=G^{1/2}K_{red}G^{1/2} \tag{IM-A1}
```

Here $`G=QQ^T`$ reduced Gram matrix and $`K_{red}`$ the complete spatial/free-parameter operator in (IM-16b). Projecting this symmetric reduced matrix and pulling it back yields (IM-17), retaining the full mixed stencil.

To see why the Gram matrix enters, orthonormalize the active row space of the factor:

```math
U_r=G^{-1/2}Q \tag{IM-D2}
```

Here $`G=QQ^T`$ and inverse square roots act only on the numerical row space. Consequently $`U_rU_r^T`$ is identity on that space; $`U_r`$ is a row basis, unrelated to a material rotation.

```math
H_c=U_r^TWU_r \tag{IM-D3}
```

Here $`W`$ is (IM-A1). Substitute $`Q=G^{1/2}U_r`$ into $`H_c=Q^TK_{red}Q`$ to obtain this equality. Because the rows are orthonormal, clamp eigenvalues in $`W`$ and pull back with $`U_r`$ to obtain (IM-17).

```math
H_c^+=Q^TG^{-1/2}[G^{1/2}K_{red}G^{1/2}]_+G^{-1/2}Q \tag{IM-17}
```

Here $`H_c=Q^TK_{red}Q`$ is the low-rank spatial/free-parameter factorization of the full local Hessian, $`G=QQ^T`$, inverse square roots act on its numerical row space and $`[\cdot]_+`$ clamps negative eigenvalues. This is the full Euclidean spectral projection in reduced coordinates, rather than independent child projections.

### 5. Endpoint kinematics, material response and friction

IGA and MPM supply their accepted-state Newmark predictors and physical force
residuals. Contact geometry is recomputed at every trial while interpolation
support and accepted plastic history remain fixed during the attempted step.

Substitute each child’s Newmark acceleration into its endpoint velocity. For the MPM material response, the fixed-support displacement gradient multiplies the accepted deformation map; axisymmetry also updates the hoop stretch:

```math
\boldsymbol v^X=c_q^X\boldsymbol u^X+c_v^X\boldsymbol v_n^X+c_a^X\boldsymbol a_n^X\quad(X\in\{I,M\}) \tag{IMD-1}
```

Here $`c_q^X,c_v^X,c_a^X`$ are coefficients obtained by substituting each child’s Newmark acceleration into endpoint velocity. The child timestep/integration coefficients determine them; current displacement is the differentiation unknown.

Eliminate endpoint acceleration from each child's Newmark velocity relation, using its own step and integration parameters. The coefficients in (IMD-1) are:

```math
c_q^X=\frac{\gamma_X}{2\alpha_X\beta_X\Delta t_X} \tag{IM-D4}
```

Here $`X\in\{I,M\}`$ identifies a child, $`\alpha_X,\beta_X,\gamma_X`$ are its three Newmark coefficients and $`\Delta t_X>0`$ its step. $`c_q^X`$ has inverse-time units and differentiates endpoint velocity with respect to the child step displacement.

```math
c_v^X=1-\frac{\gamma_X}{2\alpha_X\beta_X} \tag{IM-D5}
```

Here $`c_v^X`$ multiplies accepted child velocity in (IMD-1). It is dimensionless and follows from the velocity term in the displacement predictor.

```math
c_a^X=\Delta t_X\left(1-\frac{\gamma_X}{2\beta_X}\right) \tag{IM-D6}
```

Here $`c_a^X`$ multiplies accepted acceleration and has time units. Insert the acceleration predictor (MPM-37)–(MPM-38), or its IGA equivalent, into endpoint velocity (MPM-39) and collect its accepted-acceleration terms.

```math
\boldsymbol F_p=[\boldsymbol I+\sum_i\boldsymbol u_i^M(\nabla N_{pi})^T]\boldsymbol F_{p,n} \tag{IMD-5}
```

Here $`\boldsymbol F_{p,n}`$ accepted material map. Trial support is fixed in this UL step; axisymmetry adds the incremental radial stretch before multiplying the accepted hoop stretch.

```math
f_{\theta\theta}=1+u_r/r_n \tag{IM-A2}
```

Here $`u_r`$ trial radial increment and $`r_n>0`$ accepted radial position. This is the incremental hoop factor; multiplying the accepted total hoop stretch gives the total trial component passed to the material law.

```math
B_{pi}=\partial\boldsymbol F_p/\partial\boldsymbol u_i^M \tag{IMD-6}
```

Here $`B_{pi}`$ derivative of the total trial map with respect to a vector grid unknown, including the accepted deformation and any axisymmetric hoop contribution.

Contract the resulting deformation variation with returned physical stress. Differentiation using the consistent material tangent supplies the bulk residual and tangent, including plastic-volume effects:

```math
\boldsymbol r_i^{mat}=\sum_pV_{p0}\boldsymbol P_p:B_{pi} \tag{IMD-7}
```

Here $`V_{p0}`$ reference volume and $`\boldsymbol P_p`$ returned physical first Piola stress. Contract the stress with the map variation to obtain its grid residual.

```math
K_{ij}^{mat}=\sum_pV_{p0}B_{pi}:\mathbb A_p^{alg}:B_{pj} \tag{IMD-8}
```

Here $`\mathbb A_p^{alg}`$ the returned total-stress derivative including plastic-volume effects. The UL trial map is affine in displacement during the step, so no additional second derivative of that map appears.

Lagged friction freezes closest weights, normal force and tangent frame during its inner solve. Form the relative tangential motion and its shared regularized potential with those frozen quantities:

```math
\boldsymbol z_t=\widehat T_n\left[\sum_iS_{si}\Delta\boldsymbol u_i^M-\sum_AR_A(\widehat{\boldsymbol\xi})\Delta\boldsymbol u_A^I\right] \tag{IM-19}
```

Here hats mark frozen closest geometry and $`\widehat T_n=\boldsymbol I-\widehat{\boldsymbol n}\widehat{\boldsymbol n}^T`$ is tangent projection. $`\boldsymbol z_t`$ is relative tangential displacement in the lagged inner solve; its speed is its norm divided by the step.

```math
D_f=\mu\lambda_n\psi_\varepsilon(\|\boldsymbol z_t\|/\Delta t) \tag{IM-20}
```

Here $`\mu`$ is Coulomb coefficient, $`\lambda_n`$ frozen normal force and $`\psi_\varepsilon`$ the shared regularized time-integrated speed potential. Differentiation gives symmetric lagged friction blocks; an outer iteration must refresh force and frame.

Fully implicit friction instead evaluates endpoint relative velocity at the current closest point. Differentiate normalized separation, normal force and tangent projection, using closest-coordinate sensitivity in the moving velocity weights:

```math
\boldsymbol v_{rel}=\sum_iS_{si}\boldsymbol v_i^M-\sum_AR_A(\boldsymbol\xi^*)\boldsymbol v_A^I \tag{IM-21}
```

Here $`\boldsymbol v_i^M,\boldsymbol v_A^I`$ are endpoint velocities affine in the current Newmark displacement. Fully implicit friction differentiates this velocity, the current closest coordinate, normal/projector and normal force. It is a generally nonsymmetric force law, not the lagged potential with hats removed.

```math
d\boldsymbol n=(\boldsymbol I-\boldsymbol n\boldsymbol n^T)d\boldsymbol r/d \tag{IMD-2}
```

Here $`\boldsymbol n=\boldsymbol r/d`$ and $`d>0`$ closest separation. Differentiate vector normalization to obtain this normal differential.

```math
d\lambda_n=-w_s\varphi^{\prime\prime}(d)\,dd \tag{IMD-3}
```

Here $`\lambda_n=-w_s\varphi^{\prime}(d)`$ repulsive normal force and $`dd`$ scalar distance differential. Current normal force is not held fixed in fully implicit friction.

```math
d\boldsymbol v_t=T_nd\boldsymbol v_{rel}-(d\boldsymbol n\boldsymbol n^T+\boldsymbol n\,d\boldsymbol n^T)\boldsymbol v_{rel} \tag{IMD-4}
```

Here $`T_n=\boldsymbol I-\boldsymbol n\boldsymbol n^T`$ current tangent projector. Differentiate both projector and endpoint relative velocity; the latter includes moving closest weights.

This produces a generally nonsymmetric force Jacobian. Removing the hats from the lagged potential does not reproduce that physical friction law.

### 6. Coupled equilibrium and feasible acceptance

For energy-based bulk models and a frozen friction frame, the summed incremental potential generates the coupled system. Otherwise assemble the actual material/friction force residual and its derivative in the same physical units:

```math
\Pi=\Pi_I+\Pi_M+\sum_sE_s+D_f \tag{IMBLOCK-5}
```

Here the first two terms are child incremental potentials and $`D_f`$ lagged friction. This conservative composition has the Newton system below; physical nonassociated material and fully implicit friction instead supply actual residual/Jacobian.

```math
\begin{bmatrix}K_{II}+K_{II}^c&K_{IM}^c\\K_{MI}^c&K_{MM}+K_{MM}^c\end{bmatrix}\begin{bmatrix}\Delta u^I\\\Delta u^M\end{bmatrix}=-\begin{bmatrix}r_I+r_I^c\\r_M+r_M^c\end{bmatrix} \tag{IM-18}
```

Here $`K_{II},K_{MM}`$ are bulk/inertial tangents and $`r_I,r_M`$ physical force residuals. This is the simultaneous Newton linearization after imposing child boundary conditions. Nonassociated plasticity may make it nonsymmetric; a projected contact tangent does not remove that constitutive asymmetry.

Assess free-component force balance and use its residual merit for a nonconservative solve. Restrict trial motion by both material domains and point–moving-NURBS ACCD; the latter advances conservatively using a relative-speed bound:

```math
\mathcal M=\tfrac12\|R_{free}\|^2 \tag{IMD-9}
```

Here $`R_{free}`$ actual physical residual restricted to free unknowns. Its directional derivative is $`R_{free}^T(K\boldsymbol p)_{free}`$ using the true constrained direction and physical Jacobian.

```math
\eta_{max}=\min(1,\eta_I,\eta_M,\eta_c) \tag{IM-22}
```

Here $`\eta_I,\eta_M`$ enforce child material admissibility and $`\eta_c`$ point–moving-NURBS ACCD clearance. Positive rational weights bound boundary speed by the largest control-point speed, enabling conservative advancement.

```math
\Delta\eta=(1-\eta_{keep})(d-d_{min})/L \tag{IMD-10}
```

Here $`L`$ conservative moving point–control relative-speed bound, $`\eta_{keep}`$ retained-gap fraction and $`\Delta\eta`$ safe increment of normalized line-search motion. Recompute exact closest geometry after each ACCD advance; material feasibility independently keeps every total determinant above its positive limit.

Recompute closest geometry and trial constitutive response at every feasible trial. A lagged-friction outer iteration must also converge in represented physical motion; accepted plastic history stays fixed until the entire coupled step is accepted.

### 7. Computational sequence and equation correspondence

| Branch / owning stage | Read and evaluate | Write and next consumer |
| --- | --- | --- |
| Explicit 1: `step` preparation | `iga.assemble_force` builds the current IGA bulk load; `_prepare_mpm_step` builds current MPM support/state. Contact searches current positive-weight control hulls and the closest problem (IM-1)–(IM-6). | Current basis/sample maps and closest feature, ready for interface force before either child advances. |
| Explicit 2: `contact.resolve` | Evaluate radius gap (IM-23), normal/target velocity (IMEXP-1)–(IMEXP-2), shared penalty force and reactions (IM-24), with (IM-25) when axisymmetric. | IGA force and MPM sample force. (IMEXP-3)–(IMEXP-4) test the stated moment/work identities; contact history advances once. |
| Explicit 3: advance | Call MPM `compute`, then IGA `advance`, with the assembled interface forces; enforce the common explicit scale (IMEXP-5). | Both endpoint states and synchronized clocks. Recording occurs after these two advances. |
| Implicit 1: `begin_implicit_ipc_step` | Snapshot child state. UL MPM rebuilds mass/support/active mapping; TL reuses reference support and remaps motion. Zero trial displacement and establish feasible starting clearance. | Fixed attempted-step interpolation and accepted history; IGA/control and MPM/grid displacement are the two unknown blocks. |
| Implicit 2: `assemble_monolithic_newton_system` | Recompute closest coordinates, tangents and curvature; evaluate (IM-7)–(IM-13), then (IM-14)–(IM-16), (IMBLOCK-1)–(IMBLOCK-3). Reevaluate material (IMD-5)–(IMD-8), including hoop factor (IM-A2). | One physical residual and all bulk/mixed tangent blocks (IM-18). Optional spectral search projection uses (IM-16a), (IM-16b), (IM-A1), (IM-17). |
| Implicit 3: feasible Newton trial | Solve the constrained system, apply the same trial fraction to both child fields, restrict by material bounds and moving-NURBS ACCD (IM-22), (IMD-10), then reassemble. | Current accepted nonlinear iterate. Evaluate physical force merit (IMD-9) with the unmodified residual. |
| Implicit 4: friction / material outer loop | Lagged friction evaluates (IM-19)–(IM-20), refreshes its cache after inner equilibrium, and probes represented motion. Fully implicit friction evaluates endpoint velocity (IMD-1), (IM-21) and derivatives (IMD-2)–(IMD-4) inside each assembly. Selected symmetric material inner solves also refresh their physical predictors. | Continue until force, physical motion, frame/load and any material outer consistency all pass; a small inner correction alone does not pass this stage. |
| Implicit 5: `accept_implicit_ipc_step` / abort | Recover child endpoint velocity/acceleration, advect MPM particles once, commit constitutive/contact state and synchronized time; an abort restores the snapshot. | Accepted state for recorder and next step. Retries rebuild the attempted-step reference at the revised timestep. |

## Minimal setup

```python
import geotaichi as gt

gt.init(dim=3, arch="gpu", default_fp="float64", log=False)

coupling = gt.IGAMPM(
    log=False,
    contact_model="BarrierIPC",
    kappa=4.0e5,
    dhat=0.05,
    dmin=0.005,
    contact_ccd_safety=0.9,
    assemble_type="HashTriplet",  # or "COO"
)
coupling.set_configuration(
    dimension=3,
    coupling_scheme="IGAMPM",
    contact_model="BarrierIPC",
    activate_friction=False,
)

# Configure `coupling.iga` as an implicit IGA model and `coupling.mpm` as an
# implicit MPM model before building.
result = coupling.run(steps=20)
```

For plastic MPM, configure the MPM child with `configuration="ULMPM"` and
select a supported finite-strain model through its ordinary material API:

```python
coupling.mpm.add_material(
    model="DruckerPrager",
    young_modulus=2.0e5,
    poisson_ratio=0.3,
    density=1800.0,
    Cohesion=1200.0,
    FrictionAngle=30.0,
    DilationAngle=30.0,
    dpType="Circumscribed",
)
```

`VonMises` instead takes `YieldStress` and optional `HardeningModulus`.
Point--NURBS ACCD and material feasibility CCD bound every Armijo update.
Potential materials retain projected symmetric Hessians; nonassociated DP
uses the unprojected physical Jacobian and residual Armijo. Step preparation, nonlinear solve,
and acceptance form one transaction. Plastic history is committed only after
the coupled step is accepted; a preparation, solve, or post-commit failure
restores IGA control-point state, MPM particle/grid state, total `F0`, plastic
history, and entry displacements. A valid preinitialized MPM `F0` is
preserved during `IGAMPM.build()`; only an all-zero field receives the default
identity state. A partially initialized field, a non-finite entry, or any
nonpositive determinant is rejected across the full material dimension
(including the third plane-strain/axisymmetric component).

`StateDependentDruckerPrager` optionally applies SDMC's void-ratio/critical-state
angle evolution to the finite-strain DP MPM child. It uses the physical
nonsymmetric residual/BiCGSTAB path, including angle and plastic-volume
derivatives; lagged friction retains its own iteration. The previous Cauchy
pressure stays fixed within the step, and the 14-entry history is committed or
rolled back with `F0`. The axisymmetric CPT script accepts
`--contact ipc --state-dependent --inexact-newton`; checkpoint files additionally
save `void_ratio`, `committed_jacobian`, and `state_pressure`, and reject a
material-mode mismatch on resume. Its default remains ordinary DP. See
[parameters](../mpm/README.md#state-dependent-dp-in-coupled-implicit-ulmpm) and
[theory](../physics_model/constitutive_model/README.md#state-dependent-finite-strain-drucker--prager).
Parameter/history adjoints for the state-dependent law are unsupported.

The implicit IPC coupling accepts a `coupling={...}` dictionary in
`IGAMPM.set_solver()` with `enable_step_retry`,
`step_retry_max_retries`, `step_retry_reduction`, and
`step_retry_minimum_timestep`. Only recognized nonlinear/linear/line-search
nonconvergence is retried after the existing full coupled rollback; capacity
and configuration errors remain immediate failures. The accepted reduced
timestep is synchronized to both children. Explicit DEM-law contact rejects
an enabled policy. `diagnostics_snapshot()` is available for both branches.

Complete examples are available in `examples/igampm/`, including
`iga_mpm_explicit_dem_contact.py` for the explicit branch.

For explicit coupling, configure both children as `Explicit`, construct
`IGAMPM` before MPM particle allocation (so it selects Lagrangian coupling),
then add one law for every active MPM-material/IGA-patch pair:

```python
coupling = gt.IGAMPM(iga, mpm, contact_model="Linear", log=False)
coupling.set_configuration(dimension=3, contact_model="Linear")
coupling.add_property(
    MPMmaterial=1,
    IGAbody=0,
    property={
        "NormalStiffness": 1.0e5,
        "TangentialStiffness": 5.0e4,
        "StaticFriction": 0.4,
        "DynamicFriction": 0.3,
        "NormalViscousDamping": 0.1,
        "TangentialViscousDamping": 0.1,
    },
)
coupling.run(steps=100)
```

`HertzMindlin` instead takes `ShearModulus`, `Poisson`, `Restitution`, and
friction coefficients. Nonzero `RollingFriction` is rejected because IGA
control points have translational but no independent rotational DOFs.
Equal-and-opposite force transfer and the normal-force moment are exact. A
finite-radius tangential force can leave the same unresolved frictional couple
as the MPM--DEM point-force convention; this branch does not claim exact
angular-momentum conservation under friction.
The explicit runner applies the native MPM CFL factor to the minimum of the
MPM material-wave and contact-law timestep estimates and keeps both children
synchronized. IGA has no independent spectral stability estimator yet, so
users must still verify the chosen step against an IGA refinement study.

The explicit broad phase rebuilds one control-hull AABB per selected NURBS
boundary every step, followed by all-knot-span projected Gauss--Newton
closest-point search.
It deliberately has no Verlet multiplier: typical IGA solids expose only a
small number of whole NURBS boundaries, so a stable particle--surface table
plus AABB culling avoids neighbor-list rebuild/history remapping overhead.

Axisymmetric runs set `dimension=2`, `axisymmetric=True`, and one shared
`axis_offset` on the IGA child, MPM child, and IGAMPM coupling. The
radial coordinate is component zero. Both material blocks use the full
three-dimensional no-swirl map, including `F_theta_theta=r/R`, while their
unknowns remain the two meridional displacement components. Reference volume
and MPM contact-ring weights include `R`; point--curve NURBS distance,
ACCD, friction, and Armijo line search operate in the meridian plane. The axis
itself is excluded from material/contact quadrature, so all participating
reference points must satisfy `R > 0` relative to `axis_offset`.
IGA reference patch Jacobians must also be finite and positive at every
quadrature point. IGA Neumann values are resultant control-point loads; users
supplying an axisymmetric traction density must integrate its `R` measure
before calling `NeumannBoundary.append`.

## Fully coupled implicit solve

The implicit engine combines IGA elasticity, MPM mechanics, IPC barrier
terms in one sparse system. Candidate generation,
closest-point derivatives, contact Hessians, CCD, sparse scatter, and Krylov
iterations remain device resident. Newton iterations use
Python only for scalar control flow.

Contact and storage parameters are frozen after `build()`. Reconfiguring the
dimension, friction mode, or contact model after fields and kernels have been
created raises an error. Construct a new coupling object to change those
options.

The contact step is visible in `engines/ImplicitEngine.py`: every current
MPM-surface-sample/NURBS-surface pair receives the positive-weight bound
`max_i ||dp-dP_i||`. Thus both the point and all NURBS control points move, a
common translation cancels exactly, and a closest-parameter change remains
covered. The boundary sample is a point primitive and `dmin` is its finite
clearance; the earlier research prototype instead subtracted `particle.rad`.
ACCD screens whole segments first, then advances uncertified pairs one iteration
per Taichi kernel launch. Pair distances, motion bounds, activity flags, and
TOCs remain on the device; Python reads a scalar active count between bounded
iterations. Splitting the outer ACCD loop prevents excessive Taichi 1.7 CFG
optimization of the nested moving closest-point search. Each active pair
queries `p0 + alpha*dp` and `P_i0 + alpha*dP_i` without mutating the shared
geometry. A separate atomic-min reduction uses only the final TOCs. Boundaries
with equal degrees share the same immutable basis object, so all contact
kernels reuse their degree specialization. The IGA and MPM `ccd()` calls
separately add deformation-gradient determinant bounds before Armijo search.
Each moving closest-point state accumulates the homogeneous numerator and
weight denominator and their first and second derivatives in one support loop,
then applies the quotient rule. It avoids support-sized rational derivative
matrices inside the nested search, reducing Taichi compilation work. The
projected Newton search evaluates each candidate once: accepted trial
derivatives become the next Newton state, and rejected trials continue the
same bounded backtracking rule. One evaluation site serves both phases.
The curve search uses the same structure and one solver call for span-midpoint
and Greville seeds, preserving their order and parameter bounds. Seed searches
are explicitly serial within each point query, including standalone kernel
calls; production contact kernels retain their outer particle parallelism. The production Armijo path also reuses the
base DCD set it has just prepared. The public standalone contact-step helper
keeps its conservative verification and restore pass by default.

The production fully implicit friction law has no NumPy implementation under
`src/igampm`.  Geometry derivatives, endpoint velocities, residual/Jacobian
blocks, sparse scatter, residual merit, line search, and BiCGSTAB remain in
Taichi.  The NumPy implementation is retained only as a test oracle under
`tests/helpers/igampm_fully_implicit_friction_reference.py`.

## Tests

Unit coverage is grouped with the IGA tests under `tests/unit/iga/`. Coupled
integration tests are under `tests/integration/igampm/`, and complete scenes
are under `examples/igampm/`.
