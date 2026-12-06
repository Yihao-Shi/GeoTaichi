# MPM–DEM, MPM–LSDEM Immersed Boundary, and MPM–ABD IPC Coupling

`src/mpdem` couples GeoTaichi MPM particles or continua with DEM particles and
walls. The public facade is named `DEMPM` internally and is exposed as both
`geotaichi.DEMPM()` and `geotaichi.MPDEM()`.

[Theory log and derivations](#mpdem-theory-log) | [Examples](../../examples/)

## Example-backed capabilities

- Explicit MPM–DEM interaction: [sphere impact into a granular bed](../../examples/mpdem/MultiSphere/SphereImpactToGranularBed/plane_strain.py).
- MPM–LSDEM contact: [box water entry](../../examples/mpdem/LevelSet/WaterImpact/box.py) and [rigid–soft particle contact](../../examples/mpdem/LevelSet/SoftRigid/rigid_soft_sphere_drop_box.py).
- Semi-resolved incompressible sphere coupling: [sphere falling in oil](../../examples/cfdem/SemiResolved/SphereFallingOil/sphere.py).
- Fully resolved incompressible MPM–LSDEM immersed boundary method (IBM): [3D dam break](../../examples/cfdem/FullyResolved/IBMLevelSetDamBreak3D/dam_break_levelset_ibm_3d.py).
- Hybrid two-phase MPM–LSDEM coupling: [saturated-bed wavemaker](../../examples/mmpm/TwoPhaseLSDEMCoupling/wavemaker_lsdem_particles_3d/wavemaker_lsdem_particles_3d.py) and [sphere impact](../../examples/mmpm/TwoPhaseLSDEMCoupling/sphere_impact_submerged_bed_3d/sphere_impact_submerged_bed_3d.py).
- Fully coupled material point method–affine body dynamics (MPM–ABD) IPC: [Solid MPM impact](../../examples/mpdem/AffineBody/ABDImpactDP/direct_mpm_abd_impact.py).
- Stationary digging with a driven ABD boom/bucket and plastic MPM soil: [minimal excavation model](../../examples/mpdem/AffineBody/ExcavatorDig/README.md).
- Incompressible fluid–ABD IBM: [moving affine-body example](../../examples/mpm/IncompressibleFluid/affine_body_coupling_3d/affine_body_coupling_3d.py).

## MPM AffineBody route selection

The continuum finite-strain MPM--ABD run accepts `preintegration_function`, a callable
or callback collection receiving the coupled system before each attempted
step. Use `system.mpm.time + system.mpm.dt` for endpoint control targets so
reduced-timestep retries evaluate the same trajectory at the correct time.
Callbacks can run repeatedly for the same accepted state; their own side
effects are not rolled back. `postprocessing` callbacks receive only accepted states.
Calling `modify_parameters(SimulationTime=duration, Timestep=...)` in
postprocessing updates the next attempt's configured timestep, including both
children and the coupling's DEM timestep setting.

For converged forward plastic solves, `set_solver` accepts
`friction_relaxation` in `(0, 1]`, default `1.0`. Values below one blend each
frozen-friction equilibrium toward the preceding friction iterate before
refreshing the cache. The backstep is limited by all three CCD systems;
accepted steps still require the original force and velocity-correction bounds.
This can suppress a two-cycle without changing the converged equations.
Relaxation requires convergence mode (`friction_iterations <= 0`);
trajectory adjoints currently require `friction_relaxation=1.0`.

Continuum finite-strain MPM children selecting `QuadBSpline` use the shared finite-grid
boundary basis for values, gradients and IPC position Hessians; each grid axis
requires at least four nodes. See [MPM interpolation](../mpm/README.md).

finite-strain MPM--ABD uses mixed device block Jacobi:
12x12 principal blocks for each ABD body and 3x3 blocks for active grid nodes.
The affine prefix is fixed while the grid's active count can change. Blocks
come from the final constrained coupled matrix, including mixed-contact
stiffness. PCG uses scaled Cholesky; nonsymmetric BiCGSTAB and transposed
adjoint applications use pivoted LU. Exact adjoints retain their explicit
PCG-to-BiCGSTAB fallback when the unprojected tangent is not positive definite.
No full matrix or preconditioned vector is transferred to the host.

For one finite-strain MPM body, the reduced MPM--MPM block capacity follows the
interpolation supports shared by material, ground and mixed contact assembly.
The coupled matrix reserves ABD and mixed cross blocks separately. BiCGSTAB
equilibration uses the coupled matrix's coordinates and row adjacency with a
separate array of scaled values so the physical residual uses the original matrix.

MPM–ABD configurations are distinguished by their physical model and contact operator, not by the internal MPM implementation name.

| Physical route | Coupling operator | Concrete example | Restrictions |
| --- | --- | --- | --- |
| Incompressible fluid–ABD | Volume-fraction IBM and pressure projection | [Moving affine body](../../examples/mpm/IncompressibleFluid/affine_body_coupling_3d/affine_body_coupling_3d.py) | 3D, fixed timestep, no DEM subcycling; not IPC |
| Continuum solid MPM–ABD | Active MPM-grid displacements and affine controls in one IPC Newton system | [Solid-bed impact](../../examples/mpdem/AffineBody/ABDImpactDP/direct_mpm_abd_impact.py) | 3D ULMPM; Neo-Hookean, Drucker–Prager, von Mises or Modified Cam–Clay; lagged friction |

These examples contain the required API selectors and allocation order. They do not represent different MPM balance laws. Ordinary explicit MPM–DEM/LSDEM and soft-particle contact are documented in Sections 1–10; solid IPC coupling is described in Section 15.

## Package layout

| Path | Responsibility |
| --- | --- |
| `mainDEMPM.py` | Public coupling facade |
| `Simulation.py` | Coupling configuration, capacities, and shared time state |
| `Engine.py`, `DEMPMBase.py` | Explicit exchange order, synchronized stepping, and DEM subcycling |
| `ContactManager.py`, `contact/` | Cross-system contact geometry, search, history, and scalar-law selection |
| `GenerateManager.py`, `generator/` | Mixed generation, overlap removal, and boundary-radius adaptation |
| `fluid_dynamics/` | Drag correlations, porosity coupling, and volume-fraction IBM |
| `engines/DirectAffineIPC*` | Continuum-solid MPM/AffineBody fully coupled IPC and plastic history |
| `Recorder.py` | Child output and persistent cross-contact records |

## MPDEM theory log

### 1. Coupled problem and assumptions

MPM supplies continuum momentum and constitutive state; DEM supplies rigid or
affine body momentum. Their [bulk equations](../mpm/README.md) and
[rigid/affine equations](../dem/README.md) are unchanged by interface exchange.
Contact, hydrodynamic drag and immersed-boundary forcing are different closure
models: select the representation consistent with particle size and fluid
resolution. Each exchange uses one spatial frame, common physical time and
compatible force units. Initial states and outer boundary conditions belong
to the child problems. IPC additionally requires strictly feasible clearance.

<a id="1-explicit-mpm--dem-contact-kinematics"></a>

### 2. Explicit solid-contact geometry and force exchange

Sphere and rigid-SDF targets define alternative gap functions. Construct the corresponding contact point, relative velocity and effective curvature before applying the selected [shared contact law](../physics_model/contact_model/README.md):

```math
g=\|\boldsymbol x_p-\boldsymbol x_d\|-R_p-R_d \tag{MD-1}
```

Here $`p`$ labels an MPM sample and $`d`$ a DEM sphere, $`\boldsymbol x`$ their centers and $`R`$ their contact radii. Negative gap denotes penalty penetration.

```math
g=\phi(\boldsymbol R_d^T(\boldsymbol x_p-\boldsymbol c_d))-R_p \tag{MD-2}
```

Here the alternative target is an LSDEM body with center $`\boldsymbol c_d`$, rotation $`\boldsymbol R_d`$ and negative-inside interpolated body-frame SDF $`\phi`$. The queried sample radius is subtracted once.

```math
\boldsymbol x_c=\boldsymbol x_d+(R_d+g/2)\boldsymbol n \tag{MDG-1}
```

Here $`\boldsymbol x_d`$ sphere center, $`R_d`$ its radius, $`g`$ gap and $`\boldsymbol n`$ direction towards the sample. The symmetric contact point gives both force arms.

```math
\boldsymbol v_{rel}=\boldsymbol v_p+\boldsymbol\omega_p\times(\boldsymbol x_c-\boldsymbol x_p)-\boldsymbol v_d-\boldsymbol\omega_d\times(\boldsymbol x_c-\boldsymbol x_d) \tag{MDG-2}
```

Here $`\boldsymbol v,\boldsymbol\omega`$ translation/spin of each rotational sample. Ordinary continuum MPM omits an independent particle-spin term; its surface velocity comes from continuum transfer.

```math
R^*=[(R_p+g/2)^{-1}+(R_d+g/2)^{-1}]^{-1} \tag{MDG-3}
```

Here this explicit coupling’s effective contact radius uses the two symmetric force-arm distances. Positive denominators are required; it is distinct from replacing both by their undeformed radii.

Enhanced MPM boundary samples can instead supply oriented local planes. For a digital-elevation wall, select the terrain-cell triangle and then evaluate its face gap:

```math
g_{plane}=(\boldsymbol x_d-\boldsymbol x_p)\cdot\boldsymbol n_p-R_d-R_p \tag{MDG-4}
```

Here $`\boldsymbol n_p`$ oriented MPM boundary-plane normal. This enhanced-plane branch replaces sphere-center gap; candidate distance uses $`R_d+\sqrt2R_p+s`$ with combined search skin $`s`$.

```math
\xi=x/h-\lfloor x/h\rfloor \tag{MDG-5}
```

Here $`h`$ terrain-cell spacing and $`\xi`$ local x coordinate; the y coordinate $`\eta`$ uses the same formula. The cell diagonal selects triangle 00–10–11 for $`\xi\geq\eta`$, otherwise 11–01–00.

```math
g_{terrain}=(\boldsymbol x_p-\boldsymbol x_0)\cdot\boldsymbol n_h-R_p \tag{MDG-6}
```

Here $`\boldsymbol x_0`$ a selected terrain triangle vertex and $`\boldsymbol n_h`$ its normalized oriented edge cross product. Apply finite-face overlap and the shared law after this geometry selection.

Finite walls use the sphere–plane intersection disk clipped by the wall
footprint, as derived for [FEM interface contact](../fedem/README.md#2-explicit-spheretriangle-discretization).
Digital-elevation terrain selects one of the cell’s two triangles before
applying that finite-face geometry. Enhanced MPM boundary samples instead
supply oriented local planes; duplicate representations of one plane must not
multiply its physical force. Persistent contact history follows the body pair
and surface sample through neighbor rebuilds.

Differentiate the normal gap potential, add the selected damping/tangential response and transfer the complete sample force. The MPM basis distributes its force to the continuum grid; the opposite force and its contact-point moment act on DEM:

```math
\boldsymbol F_p^n=-U^{\prime}(g)\nabla_xg \tag{MD-3}
```

Here $`U(g)`$ is selected normal contact energy and $`\nabla_xg`$ its raw spatial gap gradient. The chain rule requires this raw gradient, not only a normalized direction. Damping/friction instead use the unit normal and relative contact velocity from the [shared contact law](../physics_model/contact_model/README.md).

```math
\boldsymbol f_i^M=N_{pi}\boldsymbol F_p \tag{MD-4}
```

Here $`N_{pi}`$ is MPM grid interpolation weight and $`\boldsymbol F_p`$ complete sample contact force. Partition of unity preserves the resultant on grid deposition; the rigid child receives its exact opposite.

```math
\boldsymbol\tau_d=(\boldsymbol x_c-\boldsymbol c_d)\times(-\boldsymbol F_p) \tag{MD-5}
```

Here $`\boldsymbol x_c`$ is the common force application point and $`\boldsymbol\tau_d`$ reaction torque. Independent rolling/twisting couples, where supported, must also have opposite reactions. A continuum point has no additional rigid spin degree of freedom.

Initialization and neighbor construction use the same physical geometry. Enclose material sample half sizes by a contact radius, filter initial wall overlaps, and scale template dimensions consistently:

```math
R_p=\|\boldsymbol\ell_p\| \tag{MDG-11}
```

Here $`\boldsymbol\ell_p`$ supplied material-sample half-size vector and $`R_p`$ its enclosing contact radius. Sphere/SDF overlap removal applies the same geometry used during generation.

```math
R_p^{new}=d_{min}^{wall}\quad(R_p/2\leq d_{min}^{wall}<R_p) \tag{MDG-12}
```

Here $`d_{min}^{wall}`$ minimum distance to generated walls. Samples closer than half their original radius are removed; this intermediate branch reduces radius, while farther samples retain it. This is initialization filtering, not physical time evolution.

```math
R_{eq}=sR_{eq}^0 \tag{MDG-13}
```

Here $`s>0`$ uniform template scale and $`R_{eq}^0`$ initial equivalent radius. Bounding radius scales by the same factor; area and volume scale quadratically and cubically.

A neighbor list remains valid only while combined surface motion fits its combined skin. Rebuild before that bound is exhausted:

```math
\Delta x_M^{max}+\Delta x_D^{max}<s_M+s_D \tag{MDG-10}
```

Here each $`\Delta x^{max}`$ bounds surface motion since neighbor construction and $`s_M,s_D`$ child skins. Sphere candidates use their summed radii plus both skins; SDF candidates use gap below the same combined skin.

### 3. Soft mechanics, moving trace and work-conjugate contact

A deformable body has material quadrature for mechanics and a separate moving
surface trace for contact. Surface area weights are essential: soft–rigid
contact integrates the soft trace once, while two directed soft–soft queries
each receive half measure. The target trace velocity is interpolated and its
reaction uses the adjoint of the same map.

The reference mechanical grid carries material mass and stress. Its force and accepted velocity gradient advance the deformable body:

```math
\boldsymbol f_i=\sum_p[N_{pi}m_p\boldsymbol g-V_{p0}\boldsymbol P_p\nabla_0N_{pi}]+\boldsymbol f_i^c+\boldsymbol f_i^{ext} \tag{MDS-6}
```

Here $`V_{p0}`$ reference material volume, $`\boldsymbol P_p`$ first Piola stress, $`\nabla_0N_{pi}`$ fixed reference gradient and $`\boldsymbol f_i^c`$ transferred trace contact force. This is the soft mechanical-grid force, not its SDF-grid update.

```math
\boldsymbol F_p^{n+1}=\boldsymbol F_p^n+\Delta t\sum_i\boldsymbol v_i^{n+1}(\nabla_0N_{pi})^T \tag{MDS-7}
```

Here $`\boldsymbol F_p`$ total map and $`\boldsymbol v_i^{n+1}`$ accepted explicit grid velocity. Integrating the reference velocity gradient gives this additive TL update. Grid acceleration, particle PIC/FLIP velocity and PIC position use the [MPM transfer equations](../mpm/README.md); the surface evolves by (EVOL-1)–(EVOL-7) there.

Mechanics advances with explicit reference-gradient internal forces and the
contact contribution above. The accepted material map then updates the trace
and its level-set representation. In the reference-map route the immutable
initial SDF is sampled through a reconstructed total inverse material map;
local inverse-normal stretch corrects distance near the interface. This is
not an exact global SDF for curved, nonuniform deformation. Incremental
transport/redistancing follows the [level-set equations](../levelset/README.md).

The moving contact trace has its own surface quadrature and contact effective mass. These do not replace the volume particles used by mechanics:

```math
A_a=s_b^2A_b^0\omega_a \tag{MDS-1}
```

Here $`s_b`$ fixed template scale, $`A_b^0`$ reference body surface area and $`\omega_a`$ normalized quadrature weight. The body frame maps each local trace point to the world; soft–soft directed quadratures use half this measure.

```math
m_a=M_b/N_{\Gamma,b} \tag{MDS-2}
```

Here $`M_b`$ body mass and $`N_{\Gamma,b}`$ boundary-sample count. This contact sample mass enters reduced contact mass; mechanical-grid mass is still deposited from material particles.

Deposit target trace area and area-weighted velocity on the SDF grid. Interpolate both at the contact query, then divide by supported area to reconstruct the target surface velocity:

```math
q_J=\sum_rA_rW_{rJ} \tag{MD-6}
```

Here $`r`$ labels target surface samples, $`A_r`$ their area weights, $`J`$ SDF-grid nodes and $`W_{rJ}`$ trilinear trace-to-grid weights. $`q_J`$ is deposited area, not mass.

```math
\overline{\boldsymbol v}_J=q_J^{-1}\sum_rA_rW_{rJ}\boldsymbol v_r \tag{MD-7}
```

Here $`\boldsymbol v_r`$ is target trace velocity and $`\overline{\boldsymbol v}_J`$ its area-weighted nodal average on positive support.

```math
D_c=\sum_JW_J(\boldsymbol X_c)q_J \tag{MD-8}
```

Here $`\boldsymbol X_c`$ is the queried target point and $`D_c>0`$ its interpolated supported area. Unsupported queries cannot divide by a zero denominator.

```math
\boldsymbol v_s(\boldsymbol X_c)=D_c^{-1}\sum_JW_J(\boldsymbol X_c)q_J\overline{\boldsymbol v}_J \tag{MD-9}
```

Here $`\boldsymbol v_s`$ is target surface velocity used in contact relative velocity. Substituting the deposited average expresses it directly as normalized weighted trace velocities.

Use that target velocity to obtain a work-conjugate gap rate and update the nonnegative stored spring penetration. With contact measure frozen in this local evaluation, differentiating the area-weighted gap potential gives normal force:

```math
\dot g_a=(\boldsymbol v_a-\boldsymbol v_s)\cdot\nabla_xg_a \tag{MD-11}
```

Here $`\boldsymbol v_a`$ is master trace velocity and $`\dot g_a`$ work-conjugate gap rate. The target and master velocities are evaluated at the common contact query.

```math
\delta_a^{n+1}=\max(\delta_a^n-\Delta t\dot g_a,0) \tag{MD-12}
```

Here $`\delta_a`$ is stored nonnegative spring penetration, $`\Delta t`$ physical step and $`n`$ time index. New contact starts with zero stored penetration; a negative transported SDF detects activation but does not insert pre-existing spring energy.

```math
U_a=\widetilde A_a\widehat U(g_a) \tag{MDS-3}
```

Here $`\widetilde A_a`$ full/half directed surface measure and $`\widehat U`$ gap potential per corresponding measure. The gap is evaluated through the target body’s transformed SDF.

```math
\boldsymbol F_a^n=-\widetilde A_a\widehat U^{\prime}(g_a)\nabla_xg_a \tag{MDS-4}
```

Here $`\nabla_xg_a`$ raw SDF gradient. Insert the gap-rate relation (MD-11) into force power to derive $`\boldsymbol F_a^n\cdot\boldsymbol v_{rel}=-dU_a/dt`$ when measure is frozen during this local contact work.

Transpose the target-velocity interpolation to return the opposite load: first scatter to the trace grid, then gather to target trace samples. Substitution of the deposited area proves resultant cancellation and equality of contact and nodal power:

```math
\boldsymbol Q_J=-W_J(\boldsymbol X_c)\boldsymbol F_a/D_c \tag{MDS-5}
```

Here $`\boldsymbol Q_J`$ intermediate target-trace-grid reaction, $`D_c`$ supported-area denominator and $`W_J`$ target query weights. Gathering with $`A_rW_{rJ}`$ gives the adjoint reaction in (MD-10).

```math
\boldsymbol f_r^{reaction}=-\frac{A_r}{D_c}\sum_JW_{rJ}W_J(\boldsymbol X_c)\boldsymbol F_a \tag{MD-10}
```

Here $`\boldsymbol F_a`$ is force on master sample $`a`$. Applying the transpose of the target-velocity interpolation yields this reaction distribution; summing over $`r`$ and using the definition of $`q_J`$ gives exactly $`-\boldsymbol F_a`$.

Finally scatter each trace force to mass-carrying mechanical support. The support normalization preserves the full resultant and must have a positive denominator:

```math
\boldsymbol f_i^c=\frac{N_{ai}}{\sum_{j:m_j>0}N_{aj}}\boldsymbol f_a\quad(m_i>0) \tag{MD-13}
```

Here $`\boldsymbol f_a`$ is a surface force, $`N_{ai}`$ mechanical-grid support weight and $`m_i`$ grid mass. Renormalizing only over mass-carrying support preserves the complete force; its denominator must be positive.

<a id="9-semi-resolved-incompressible-sphere-coupling"></a>

### 4. Semi-resolved fluid–sphere volume balance and drag

Here the fluid is incompressible at intrinsic scale and sphere effects are
volume-averaged over a compact kernel. This is a closure for unresolved fluid
around a sphere, not a no-slip boundary-resolved force integration.

Incompressibility of intrinsic fluid does not imply zero divergence of its volume-averaged flux. Moving solid occupancy enters fluid volume balance:

```math
\partial_t\epsilon_f+\nabla\cdot(\epsilon_f\boldsymbol u_f)=0 \tag{MD-31}
```

Here $`\epsilon_f`$ is evolving fluid fraction and $`\boldsymbol u_f`$ intrinsic fluid velocity. Insert pressure-corrected velocity into this volume balance to obtain the porosity-weighted pressure projection; zero divergence of intrinsic velocity alone would omit displaced sphere volume.

Approximate sphere occupancy with a compact kernel. Normalize its clipped support before depositing solid volume and recovering the complementary fluid fraction:

```math
W_h(\boldsymbol r)=\pi^{-3/2}h^{-3}\exp(-\|\boldsymbol r\|^2/h^2)\quad(\|\boldsymbol r\|\leq ch) \tag{MD-14}
```

Here $`h`$ is smoothing width, $`c`$ support multiplier and $`\boldsymbol r`$ cell-center offset from the sphere. The kernel is zero beyond this truncated support.

```math
Z_p=\sum_IW_{pI}\Delta V_I \tag{MD-15}
```

Here $`I`$ labels fluid cells, $`W_{pI}`$ sampled compact kernel and $`\Delta V_I`$ cell volume. $`Z_p`$ renormalizes truncated/domain-clipped support.

```math
\phi_{s,I}=\operatorname{clip}\left(\sum_pV_pW_{pI}/Z_p,0,1\right) \tag{MD-16}
```

Here $`V_p`$ sphere volume and $`\phi_{s,I}`$ cell solid fraction; fluid porosity $`\epsilon_I`$ is its complement. Clipping prevents invalid fractions but can alter represented total volume in overlapping dense supports.

Sample undisturbed velocity and porosity on the expanded support. Their slip and porosity define the drag Reynolds number:

```math
\overline{\boldsymbol u}_{f,p}=\frac{\sum_I\widetilde W_{pI}\boldsymbol u_{f,I}}{\sum_I\widetilde W_{pI}} \tag{MD-17}
```

Here $`\widetilde W`$ is the expanded sampling kernel and $`\overline{\boldsymbol u}_{f,p}`$ estimated undisturbed fluid velocity. The corresponding porosity average is clipped to the implemented supported range $`[0.05,1]`$.

```math
\overline\epsilon_p=\operatorname{clip}\left(\frac{\sum_I\widetilde W_{pI}\epsilon_I}{\sum_I\widetilde W_{pI}},0.05,1\right) \tag{MDF-1}
```

Here $`\widetilde W`$ expanded sampling kernel and $`\epsilon_I`$ cell fluid fraction. This is the porosity paired with the undisturbed velocity in the drag Reynolds number.

```math
\boldsymbol u_r=\overline{\boldsymbol u}_{f,p}-\boldsymbol v_p \tag{MD-18}
```

Here $`\boldsymbol v_p`$ sphere translational velocity and $`\boldsymbol u_r`$ sampled fluid–sphere slip.

```math
\mathrm{Re}_p=2\overline\epsilon_p\rho_fR_p\|\boldsymbol u_r\|/\mu_f \tag{MD-19}
```

Here $`\overline\epsilon_p`$ sampled porosity, $`\rho_f`$ intrinsic fluid density, $`\mu_f`$ dynamic viscosity and $`R_p`$ sphere radius. The Reynolds number is dimensionless; zero slip uses the finite Stokes-force limit.

The selected dilute drag correlation supplies a piecewise coefficient. The alternatives below are individual closures, not additive forces; zero slip is evaluated through the finite Stokes-force limit:

```math
C_D=\begin{cases}24/\mathrm{Re}_p,&0<\mathrm{Re}_p\leq1,\\C_{mid},&1<\mathrm{Re}_p<1000,\\0.44,&\mathrm{Re}_p\geq1000,\end{cases} \tag{MD-20}
```

Here $`C_D`$ is the drag coefficient and $`C_{mid}`$ one selected correlation below, rather than a sum of correlations.

```math
C_{SN}=24(1+0.15\mathrm{Re}_p^{0.687})/\mathrm{Re}_p \tag{MD-21}
```

Here $`C_{SN}`$ is the Schiller–Naumann intermediate coefficient.

```math
C_{BL}=24(1+0.15\mathrm{Re}_p^{0.681})/\mathrm{Re}_p+0.407/(1+8710/\mathrm{Re}_p) \tag{MD-22}
```

Here $`C_{BL}`$ is the Brown–Lawler intermediate coefficient with the implemented exponents/constants.

```math
C_E=(0.63+4.8/\sqrt{\mathrm{Re}_p})^2 \tag{MD-23}
```

Here $`C_E`$ is the selected E-type intermediate correlation.

```math
C_A=\frac{24}{9.06^2}(1+9.06/\sqrt{\mathrm{Re}_p})^2 \tag{MD-24}
```

Here $`C_A`$ is the selected A-type intermediate correlation.

The Gidaspow alternative uses a dense momentum-exchange coefficient and a dilute continuation. Convert exchange density to one-sphere force in the dense branch:

```math
\beta_d=\frac{150(1-\overline\epsilon_p)^2\mu_f}{\overline\epsilon_p(2R_p)^2}+\frac{1.75(1-\overline\epsilon_p)\rho_f\|\boldsymbol u_r\|}{2R_p} \tag{MD-25}
```

Here $`\beta_d`$ is the dense Gidaspow momentum-exchange coefficient, with mass/(volume time) units, used for porosity at most 0.8.

```math
\boldsymbol F_d=\frac{V_p\beta_d}{1-\overline\epsilon_p}\boldsymbol u_r\quad(\overline\epsilon_p\leq0.8) \tag{MD-26}
```

Here $`\boldsymbol F_d`$ is drag on the sphere and $`V_p`$ sphere volume. This converts exchange density to one-particle force.

```math
\boldsymbol F_d=\frac{0.75V_pC_{SN}\rho_f\|\boldsymbol u_r\|}{2R_p}\overline\epsilon_p^{-1.65}\boldsymbol u_r\quad(\overline\epsilon_p>0.8) \tag{MD-27}
```

Here the dilute Gidaspow continuation uses the Schiller–Naumann coefficient. The zero-slip evaluation avoids dividing by a zero Reynolds number.

The alternative porosity-corrected quadratic model instead uses a Reynolds-dependent exponent with the selected coefficient:

```math
\kappa_d=3.7-0.65\exp[-(1.5-\log_{10}\mathrm{Re}_p)^2/2] \tag{MD-28}
```

Here $`\kappa_d`$ is a dimensionless porosity exponent for the alternative quadratic drag model, defined for positive Reynolds number.

```math
\boldsymbol F_d=\tfrac12\pi C_D\rho_fR_p^2\overline\epsilon_p^{2-\kappa_d}\|\boldsymbol u_r\|\boldsymbol u_r \tag{MD-29}
```

Here this alternative force uses the selected drag correlation and porosity exponent. It is selected instead of the Gidaspow linear-coefficient branch.

Distribute the opposite drag to fluid cells with normalized kernel weights. The pressure projection follows by substituting pressure-corrected fluid velocity into the volume balance above; pressure also returns a separate particle load:

```math
\boldsymbol f_I^{drag}=-\sum_p\frac{W_{pI}}{\sum_JW_{pJ}}\boldsymbol F_{d,p} \tag{MD-30}
```

Here $`\boldsymbol f_I^{drag}`$ is cell force, not force density. Summing over cells proves its total is the opposite particle drag. Divide by the correct cell volume/mass when constructing an acceleration source.

```math
\boldsymbol F_p^{pressure}=-V_p\overline{\nabla p}_p \tag{MD-32}
```

Here $`\overline{\nabla p}_p`$ is sampled fluid pressure gradient. This pressure load is distinct from the drag reaction and includes hydrostatic buoyancy through pressure.

Optional lubrication corrects unresolved near-wall normal motion. Optional added mass modifies the hydrodynamic acceleration; rearranging that equation gives an equivalent external load while retaining the true particle mass in contact dynamics:

```math
\boldsymbol F_{lub}=-6\pi\mu_fR_p^2\left(\frac{1}{\max(h_g,h_{min})}-\frac{1}{h_a}\right)(\boldsymbol v_p\cdot\boldsymbol n)\boldsymbol n\quad(h_g<h_a) \tag{MD-34}
```

Here $`h_g`$ wall gap, $`h_{min}>0`$ regularization gap, $`h_a`$ activation gap and $`\boldsymbol n`$ wall normal. This optional unresolved lubrication correction vanishes outside its activation range.

```math
\boldsymbol a_p=(\boldsymbol F_h+m_p\boldsymbol g)/(m_p+C_A^{mass}\rho_fV_p) \tag{MD-33}
```

Here $`\boldsymbol F_h`$ is assembled non-gravity hydrodynamic load and $`C_A^{mass}`$ optional added-mass coefficient. Stored true particle mass remains $`m_p`$; the equivalent external load must reproduce this acceleration without changing contact mass properties.

```math
\boldsymbol F_h^{eff}=\frac{m_p}{m_p+m_a}(\boldsymbol F_h+m_p\boldsymbol g)-m_p\boldsymbol g \tag{MDF-2}
```

Here $`m_a=C_A^{mass}\rho_fV_p`$ added mass and $`\boldsymbol F_h`$ non-gravity hydrodynamic load. Insert this effective external load into the rigid equation with true mass $`m_p`$ to recover (MD-33) without changing contact inertia.

<a id="10-fully-resolved-lsdem-and-affinebody-volume-fraction-ibm"></a>

### 5. Resolved volume-fraction immersed boundary

Resolved LSDEM/affine bodies supply geometry and material-point velocity over
the fluid grid. The method blends momentum by solid mass fraction and includes
a stress/IBM compensation in the returned solid force; it is not merely the
negative of the velocity overwrite.

First reconstruct cut-cell occupancy from body SDF samples. Rigid velocity follows the translational/rotational map; affine velocity follows the current material-coordinate interpolation:

```math
\phi_s=\operatorname{clip}\left(\frac{\sum_a\max(-\phi_a,0)}{\sum_a|\phi_a|},0,1\right) \tag{MD-35}
```

Here $`\phi_a`$ are negative-inside corner SDF samples and $`\phi_s`$ estimated solid volume fraction in a cut cell. Uniform-sign and degenerate cases need their classified limits. Overlapping bodies accumulate contributions before the final cap.

```math
\boldsymbol u_s^b(\boldsymbol x)=\boldsymbol v_b+\boldsymbol\omega_b\times(\boldsymbol x-\boldsymbol c_b) \tag{MDIBM-2}
```

Here $`\boldsymbol v_b,\boldsymbol\omega_b,\boldsymbol c_b`$ rigid velocity/spin/center. Evaluate at the cell’s physical force location.

```math
\boldsymbol\xi=A^{-1}(\boldsymbol x-\boldsymbol y_0) \tag{MDIBM-4}
```

Here $`A=[\boldsymbol y_1-\boldsymbol y_0,\boldsymbol y_2-\boldsymbol y_0,\boldsymbol y_3-\boldsymbol y_0]`$ current affine frame. Its inverse gives material coordinates for affine interpolation; singular frames are inadmissible.

```math
\boldsymbol u_s(\boldsymbol x)=\sum_{a=0}^3w_a(\boldsymbol\xi)\dot{\boldsymbol y}_a \tag{MDIBM-5}
```

Here $`w_0=1-\xi_1-\xi_2-\xi_3`$ and the remaining weights are the three coordinates. Their sum is one, so uniform control translation gives uniform solid velocity.

Average body densities and velocities with their occupancy contributions, then distinguish mixture density, solid volume fraction and solid mass fraction:

```math
\rho_s=\frac{\sum_b\phi_s^b\rho_s^b}{\sum_b\phi_s^b} \tag{MDIBM-1}
```

Here $`\phi_s^b`$ unclamped body contribution and $`\rho_s^b`$ intrinsic body density. Supported-cell solid velocity uses the same contribution-weighted average of body velocities; empty cells use their classified zero-solid branch.

```math
\rho_m=(1-\phi_s)\rho_f+\phi_s\rho_s \tag{MD-36}
```

Here $`\rho_s`$ contribution-weighted solid density and $`\rho_m`$ mixture density; both are intrinsic densities before weighting.

```math
\varphi_s=\operatorname{clip}(\phi_s\rho_s/\rho_m,0,1) \tag{MD-37}
```

Here $`\varphi_s`$ is solid mass fraction, distinct from volume fraction $`\phi_s`$. The distinction matters at large density contrast.

Mass-fraction forcing moves the fluid predictor toward solid velocity. After the mixture-density pressure projection, combine pressure/viscous traction and the complementary IBM reaction to obtain the returned solid force density:

The MAC source uses cell velocities reconstructed from face components. First define its pressure acceleration from the same density and free-surface distances used by projection:

```math
a^p_{I,k}(p)=-\frac12\sum_{\sigma\in\{-1,1\}}\frac{\sigma\,[p_{I+\sigma\boldsymbol e_k}-p_I]}{\rho^m_{I,\sigma,k}\,h_k\,\theta_{I,\sigma,k}} \tag{MDIBM-D2}
```

Here $`I`$ is an active fluid cell, $`k`$ a direction, $`\boldsymbol e_k`$ its index unit vector, $`h_k`$ grid spacing and $`\sigma`$ the neighboring side. For a fluid neighbor, $`\rho^m_{I,\sigma,k}`$ is the arithmetic mean of the two mixture densities and $`\theta=1`$; for an air neighbor, use the local mixture density, known atmospheric/capillary pressure and selected free-surface fraction. Solid or out-of-domain neighbor contributions are zero.

```math
u^*_{f,I,k}=\tfrac12(u^{pre}_{k,I}+u^{pre}_{k,I+\boldsymbol e_k})+\Delta t\,a^p_{I,k}(p^n) \tag{MDIBM-D3}
```

Here $`u^{pre}_{k,f}`$ is the face velocity after gravity, viscosity and external predictor sources but before IBM; $`p^n`$ is stored accepted pressure. The half-sum samples the two faces of cell $`I`$. This pressure-balanced cell predictor is the $`\boldsymbol u_f^*`$ used only in (MD-38), distinct from the final pre-projection face predictor in the MPM pressure equation. The temporary old-pressure addition is not applied to the grid.

The selected mass-fraction blend requires the pre-projection endpoint below. Express its change as a mixture-density impulse and solve for the source in (MD-38):

```math
\widehat{\boldsymbol u}_f=\boldsymbol u_f^*+\Delta t\boldsymbol f_{IBM}/\rho_m=(1-\varphi_s)\boldsymbol u_f^*+\varphi_s\boldsymbol u_s \tag{MDIBM-D1}
```

Here $`\widehat{\boldsymbol u}_f`$ is the local target of the source model, $`\boldsymbol u_f^*`$ the pressure-balanced cell predictor (MDIBM-D3), $`\rho_m`$ the mixture density and $`\varphi_s`$ the solid mass fraction. This algebraic target defines the source; the actual face update is (MDIBM-D4).

```math
\boldsymbol f_{IBM}=\rho_m\varphi_s(\boldsymbol u_s-\boldsymbol u_f^*)/\Delta t \tag{MD-38}
```

Here $`\boldsymbol f_{IBM}`$ is force density, $`\boldsymbol u_s`$ rigid/affine solid velocity and $`\boldsymbol u_f^*`$ fluid predictor. Its density-scaled velocity increment is applied before projection with mixture-density face coefficients.

Convert each stored cell force density to a velocity increment, then return it to adjacent fluid faces using their fluid-volume weights:

```math
\Delta u^{IBM}_{k,f}=\frac{\sum_{I\in\mathcal C(f)}(1-\phi_{s,I})\,\Delta t\,f_{IBM,I,k}/\rho_{m,I}}{\sum_{I\in\mathcal C(f)}(1-\phi_{s,I})} \tag{MDIBM-D4}
```

Here $`\mathcal C(f)`$ contains the in-domain active fluid cells adjacent to face $`f`$ in direction $`k`$. Add this increment to $`u^{pre}_{k,f}`$. When all adjacent fluid-volume weights vanish, use the arithmetic mean of their cell increments; when no active cell exists, add zero. Then impose predictor boundaries and solve for the new absolute pressure once.

The returned-load closure partitions pressure/viscous stress by $`\varphi_s`$ and the opposite IBM source by $`1-\varphi_s`$. These weights are part of the selected immersed-boundary model; the velocity blend alone does not determine this load partition:

```math
\boldsymbol f_s=\varphi_s(-\nabla p+\mu_f\nabla^2\boldsymbol u_f)-(1-\varphi_s)\boldsymbol f_{IBM} \tag{MD-39}
```

Here $`\boldsymbol f_s`$ is returned solid force density after pressure projection. It combines physical pressure/viscous stress with the complementary IBM reaction; omitting either term changes the coupling model.

For the finite MAC grid, the returned load uses the actual face-pressure acceleration and the saved pre-projection viscous increments, rather than a separately reconstructed cell Laplacian:

```math
a^{pv}_{I,k}=a^p_{I,k}(p^{n+1})+\frac{\Delta u^v_{k,I}+\Delta u^v_{k,I+\boldsymbol e_k}}{2\Delta t} \tag{MDIBM-D5}
```

Here $`\Delta u^v_{k,f}`$ is the saved explicit viscous velocity increment at face $`f`$, evaluated from the common pre-viscous stage. Pressure uses the newly solved $`p^{n+1}`$ and the same density/interface coefficients as (MDIBM-D2).

```math
\boldsymbol f^{disc}_{s,I}=\varphi_{s,I}\rho_{m,I}\boldsymbol a^{pv}_I-(1-\varphi_{s,I})\boldsymbol f_{IBM,I} \tag{MDIBM-D6}
```

Here $`\boldsymbol f^{disc}_{s,I}`$ is the actual cell force density inserted as $`\boldsymbol f_{s,I}`$ in the body sums below. It discretizes the stress/IBM partition (MD-39); at nonuniform mixture density the face mobilities remain inside $`\boldsymbol a^{pv}`$, rather than being replaced by a local density times a centered pressure gradient.

Integrate that density with the same body overlap shares to obtain rigid force and torque. For affine controls, transpose the velocity interpolation; this preserves virtual work and recovers the same resultant when controls are summed:

```math
\boldsymbol F_b=\sum_I\alpha_{bI}\boldsymbol f_{s,I}\Delta V_I \tag{MD-40}
```

Here $`\alpha_{bI}=\phi_{s,I}^b/\sum_k\phi_{s,I}^k`$ assigns overlapping-cell force to a rigid LSDEM body $`b`$. Rigid torque uses each cell-center arm. The affine resultant uses the density-weighted share (MDIBM-D7), and its full generalized load also includes (MDIBM-D9).

```math
\boldsymbol\tau_b=\sum_I(\boldsymbol x_I-\boldsymbol c_b)\times[\alpha_{bI}\boldsymbol f_{s,I}\Delta V_I] \tag{MDIBM-3}
```

Here $`\alpha_{bI}`$ overlap share, $`\boldsymbol f_{s,I}`$ compensated solid force density and $`\boldsymbol x_I`$ cell center. This moment uses the same force samples as the body resultant.

For equal body densities the mass and volume shares coincide. Transposing the velocity interpolation then gives the following resultant-scatter part of the affine load; the general load is (MDIBM-D9):

```math
\boldsymbol Q_a=\sum_Iw_a(\boldsymbol\xi_I)\alpha_{bI}\boldsymbol f_{s,I}\Delta V_I \tag{MDIBM-6}
```

Here $`\boldsymbol Q_a`$ is the resultant-scatter part of the affine-control load. Transposing the velocity map preserves its virtual work; summing over controls recovers the body resultant. The full deformational load is (MDIBM-D9).

For affine bodies of different densities, partition the resultant by occupied mass. Partition the resolved stress moment by occupied volume:

```math
\eta_{bI}=\frac{\phi_{s,I}^b\rho_s^b}{\sum_j\phi_{s,I}^j\rho_s^j} \tag{MDIBM-D7}
```

Here $`\eta_{bI}`$ is the affine resultant share, $`\rho_s^b`$ the current body density and $`\phi_{s,I}^b`$ its uncapped occupancy contribution. Use it only on supported cells. Equal body densities reduce it to the rigid volume share $`\alpha_{bI}`$.

An affine variation has a spatial gradient as well as a translated value. Differentiate its material-coordinate interpolation at fixed current frame:

```math
\nabla_x\delta\boldsymbol x=\sum_{a=0}^3\delta\boldsymbol y_a\left(A_b^{-T}\nabla_\xi w_a\right)^T \tag{MDIBM-D8}
```

Here $`A_b`$ is the current invertible affine frame, $`\delta\boldsymbol y_a`$ a virtual control displacement and $`\nabla_\xi w_a`$ the fixed material-coordinate gradient: minus the all-ones vector for control zero and coordinate unit vector for each other control.

Insert this gradient into cell stress work $`\phi_{s,I}\alpha_{bI}\Delta V_I\boldsymbol\sigma_I:\nabla_x\delta\boldsymbol x`$. Reading its control coefficients and adding the resultant-scatter work gives the load actually assembled:

```math
\boldsymbol Q_{b,a}=\sum_I\left[w_a(\boldsymbol\xi_{bI})\eta_{bI}\boldsymbol f^{disc}_{s,I}+\phi_{s,I}\alpha_{bI}\boldsymbol\sigma_I A_b^{-T}\nabla_\xi w_a\right]\Delta V_I \tag{MDIBM-D9}
```

Here $`\boldsymbol Q_{b,a}`$ is the full IBM generalized force on affine control $`a`$ of body $`b`$, $`\phi_{s,I}`$ the clipped total occupancy, and $`\boldsymbol\sigma_I=\boldsymbol\tau_I^v-p_I^{n+1}\boldsymbol I`$ the fluid stress using captured pre-viscous stress $`\boldsymbol\tau_I^v`$. The second term has zero resultant because the material weight gradients sum to zero; it supplies the resolved affine stress moment and cannot be dropped for deformational work.

### 6. Two-phase hybrid interface

A two-phase/two-point hybrid uses the two-phase fluid velocity and porosity
from the MPM mixture instead of inventing another fluid continuum. Sample
support, exclusion of the contacted solid and phase-specific reactions must
follow that formulation. Darcy/Ergun/Beetstra porous drag is derived in the
[MPM mixture closure](../mpm/README.md#5-saturated-solidfluid-mixture-and-drag-closures).
It must not be added again as unresolved sphere drag for the same interaction.

The skeleton’s mechanical contact uses the body SDF gap. Rigid occupancy separately defines a face blend for the two-phase fluid predictor, with a corresponding opposing force:

```math
g_p=\phi_b(\boldsymbol x_p)-r_p \tag{MDHYB-1}
```

Here $`r_p`$ solid-phase contact-sample radius and $`\phi_b`$ contacted rigid body SDF. Mechanical solid contact in the two-point hybrid uses this gap rather than a force on the fluid phase.

```math
\alpha_f=\operatorname{clip}[(\alpha_L+\alpha_R)/2,0,1] \tag{MDHYB-2}
```

Here $`\alpha_L,\alpha_R`$ neighboring rigid occupancy samples and $`\alpha_f`$ face blend fraction, distinct from fluid porosity in the mixture.

```math
u_f^{IBM}=u_f^*+\alpha_f(u_{b,f}-u_f^*) \tag{MDHYB-3}
```

Here $`u_f^*`$ two-phase fluid predictor and $`u_{b,f}`$ rigid boundary velocity on that face. The source modifies fluid velocity, leaving skeleton constitutive state to its mechanical update.

```math
R_f=-m_f(u_f^{IBM}-u_f^*)/\Delta t \tag{MDHYB-4}
```

Here $`m_f`$ face fluid mass and $`R_f`$ opposing face force. Convert face reactions to the same cell sampling before combining them with stress load.

Compute the solid mass fraction before combining cell stress load and gathered face reaction. Assign the compensated cell force to each body using its overlap share:

```math
\omega_c=\frac{\alpha_c\rho_s}{(1-\alpha_c)\rho_f+\alpha_c\rho_s} \tag{MDHYB-6}
```

Here $`\alpha_c`$ total rigid volume fraction and $`\rho_s,\rho_f`$ intrinsic solid/fluid density. Body torque is the moment of each body-resolved cell force in (MDHYB-5).

```math
\boldsymbol F_b=\sum_c\frac{\alpha_{b,c}}{\sum_k\alpha_{k,c}}[\omega_c(-\nabla p+\mu_f\nabla^2\boldsymbol u)V_c+(1-\omega_c)\boldsymbol R_c] \tag{MDHYB-5}
```

Here $`\alpha_{b,c}`$ body occupancy contribution, $`\boldsymbol R_c`$ gathered IBM reaction and $`\omega_c`$ solid mass fraction. This is the hybrid stress/reaction compensation, not direct reaction alone.

<a id="15-solid-mpm--affinebody-ipc-and-plasticity"></a>

### 7. Monolithic solid MPM–affine IPC

Fixed interpolation weights map the coupled displacement to contact sites. Compose consistently scaled child and interface potentials when they exist, or assemble their physical residuals directly:

```math
\boldsymbol z=\boldsymbol z_n+B\boldsymbol q \tag{MD-41}
```

Here $`\boldsymbol q`$ collects MPM grid and affine-control increments, $`B`$ contains frozen MPM weights and fixed affine weights, and $`\boldsymbol z`$ contact sites. The shared barrier gradient and Hessian pull back as the transpose and quadratic product of this map, exactly as in [FEM–MPM IPC](../fempm/README.md#implicit-contact-geometry-and-spatial-pullback).

```math
\Pi=\Pi_A+\Pi_M+E_{AA}^c+E_{MM}^c+E_{AM}^c+D_f \tag{MDIPC-1}
```

Here $`\Pi_A,\Pi_M`$ child incremental potentials, $`E_{AA}^c,E_{MM}^c`$ their self-contact, $`E_{AM}^c`$ mixed contact and $`D_f`$ lagged friction. All terms use one physical-force scaling.

Implicit solid coupling assembles one physical-force Newton system including
mixed barrier blocks and the selected lagged friction response. Material and
contact CCD constrain the same trial increment. Nonassociated plasticity uses
its true stress residual/tangent and accepted-state trial history; no fictitious
elastic minimization replaces force balance.

Linearizing that common residual gives both child blocks and both mixed blocks. Material and contact bounds restrict the same trial displacement:

```math
\begin{bmatrix}K_{AA}^{tot}&K_{AM}^c\\K_{MA}^c&K_{MM}^{tot}\end{bmatrix}\begin{bmatrix}\Delta\boldsymbol y\\\Delta\boldsymbol u^M\end{bmatrix}=-\begin{bmatrix}r_A^{tot}\\r_M^{tot}\end{bmatrix} \tag{MDIPC-2}
```

Here $`\boldsymbol y`$ affine controls and $`\boldsymbol u^M`$ grid displacement. The mixed blocks follow the common site map (MD-41); omitting them yields a staggered exchange rather than this simultaneous solve.

```math
\eta_{max}=\min(1,\eta_A,\eta_M,\eta_{AM}) \tag{MDIPC-3}
```

Here child material/self-contact bounds $`\eta_A,\eta_M`$ and mixed-contact CCD bound $`\eta_{AM}`$ apply to the same proposed displacement. Physical force, represented motion and refreshed friction must all satisfy their acceptance criteria.

### 8. Common physical time, explicit stability and work diagnostics

Explicit contact stiffness contributes its own stability scale. Combine it with child bounds; when DEM subcycles, divide the continuum outer step into an integer number of stable rigid steps:

```math
k_n=(\pi/2)R_{max}E^* \tag{MDG-7}
```

Here $`R_{max}`$ contact radius bound and $`E^*`$ effective modulus for the explicit coupling stiffness estimate. The selected stiffness ratio $`\gamma_k`$ sets tangential stiffness to $`k_n/\gamma_k`$.

```math
\Delta t_c=\frac{\pi R_{min}\sqrt{\rho_{min}/E_{max}}}{0.1631\nu_{max}+0.8766} \tag{MDG-8}
```

Here $`R_{min},\rho_{min},E_{max},\nu_{max}`$ the radius/density/modulus/Poisson bounds used by the contact stability estimate. This alternative Hertz-type scale combines with both child stability limits.

```math
\Delta t\leq C_{CFL}\min(\Delta t_M,\Delta t_D,\Delta t_c) \tag{MDG-9}
```

Here $`\Delta t_M,\Delta t_D`$ continuum/rigid stable steps and $`C_{CFL}`$ chosen safety factor. The contact scale may also be estimated from square root of effective mass over tangent stiffness.

```math
\delta t_D=\Delta t/\lceil\Delta t/\Delta t_D^{stable}\rceil \tag{MD-42}
```

Here $`\Delta t`$ is the common outer step and $`\Delta t_D^{stable}`$ rigid-contact stable step. DEM subcycles with refreshed contact/wall force while the coupling owner holds the hydrodynamic load sampled for that outer step. Child clocks must end at the same physical endpoint.

All child clocks coincide at accepted outer endpoints. Sum recoverable contact energy separately from friction and damping work using the recorder’s local sign conventions:

```math
t_M^n=t_D^n=t_C^n \tag{SYNC-1}
```

Here $`M,D,C`$ continuum, rigid and coupling clocks. A common accepted step ends at this time plus the outer step, even when DEM subcycles.

```math
E_{elastic}^{C}=\sum_cE_{elastic,c} \tag{SYNC-2}
```

Here $`c`$ active contact and $`E_{elastic,c}`$ its stored potential. Frictional and damping work diagnostics separately sum their per-contact histories with the same sign/work convention; they are not extra stored elastic energy.

```math
E_{friction}^{C}=\sum_cE_{friction,c} \tag{MD-A1}
```

Here $`c`$ physical contact and $`E_{friction,c}`$ its accumulated friction-work diagnostic. Keep the recorder’s dissipation sign convention consistent between local and summed values.

```math
E_{damping}^{C}=\sum_cE_{damping,c} \tag{MD-A2}
```

Here $`E_{damping,c}`$ accumulated viscous/local contact damping work. This sum is separate from recoverable elastic contact energy (SYNC-2).

### 9. Computational sequence and equation correspondence

Use one fluid–solid closure per represented interaction; unresolved drag and resolved IBM cannot count the same exchange twice.

| Branch / owning stage | Read and evaluate | Write and next consumer |
| --- | --- | --- |
| Explicit solid 1: search | Reset transient child/contact accumulators, rebuild valid conservative candidates, classify sphere/SDF/plane/terrain geometry (MD-1)–(MD-2), (MDG-1)–(MDG-6). Initialization filtering (MDG-11)–(MDG-13) is not a time update. | Candidate stencils plus persistent history. The skin test is (MDG-10). |
| Explicit solid 2: `system_resolve` | Shared law evaluates (MD-3) at current geometry; scatter MPM force and opposite DEM wrench (MD-4)–(MD-5). A soft target first reconstructs trace velocity (MD-6)–(MD-9), then updates gap history (MD-11)–(MD-12) and returns adjoint load (MDS-5), (MD-10), (MD-13). | Both children have interface forces before advancement. Area weighting (MDS-1), (MDS-3)–(MDS-4) is applied once per directed quadrature. |
| Explicit solid 3: `integration` / `lsintegration` | Advance the chosen MPM engine, accumulate any pressure contribution, then call DEM integration. Soft mechanics uses (MDS-6)–(MDS-7) and the owning surface-evolution update. | Child endpoint geometry/motion. Preserve the sampled coupling load during DEM force refresh. |
| Semi-resolved fluid 1: fluid predictor callback | Deposit sphere volume (MD-14)–(MD-16), sample undisturbed velocity and porosity (MD-17), (MDF-1), form slip/Re (MD-18)–(MD-19), select one drag closure (MD-20)–(MD-29). | Force on the sphere and normalized opposing cell force (MD-30), converted to acceleration with fluid cell mass/volume before pressure projection. |
| Semi-resolved fluid 2: projection and returned pressure | The fluid engine inserts the source into its predictor, solves the porosity flux constraint (MD-31) and corrects fluid velocity. `accumulate_pressure_force` samples (MD-32), with selected (MD-34), (MD-33), (MDF-2). | Once-sampled hydrodynamic load for the continuum outer step; it is retained through subsequent rigid contact substeps. |
| Resolved IBM 1: `update_solid_cells` | Reconstruct occupancy (MD-35), rigid/affine velocity (MDIBM-2), (MDIBM-4)–(MDIBM-5), density/mass fraction (MDIBM-1), (MD-36)–(MD-37). | Grid source geometry and solid velocity before the fluid predictor. Build the pressure-balanced cell predictor (MDIBM-D2)–(MDIBM-D3), store (MD-38) and return its increment to faces by (MDIBM-D4) once before projection. |
| Resolved IBM 2: `accumulate_pressure_force` | After projection evaluate the actual face-based stress acceleration and IBM compensation (MDIBM-D5)–(MDIBM-D6), implementing (MD-39), then integrate overlap-resolved force/torque or generalized affine load (MD-40), (MDIBM-3), or full affine load (MDIBM-D7)–(MDIBM-D9). | Physical body loads for rigid/affine advancement. The two-phase hybrid uses its separate skeleton contact and fluid-face source/reaction sequence (MDHYB-1)–(MDHYB-6). |
| Fluid–rigid endpoint: `_incompressible_dem_integration` | Advance continuum once. If the rigid stable step is smaller, `_subcycle_incompressible_dem_contact` caches hydrodynamic load, resets/restores that load at each substep, refreshes DEM/cross-contact and integrates DEM with (MD-42). | Synchronized endpoint (SYNC-1). Contact history advances per contact substep; fluid prediction/projection is not repeated inside that loop. |
| Solid IPC 1: prepare / assemble | Save accepted MPM and affine state, build child inertial references, map common contact sites (MD-41), evaluate bulk/material/self-/mixed-contact derivatives in (MDIPC-1)–(MDIPC-2). | Physical residual and complete mixed matrix, with accepted plastic history frozen during each trial. |
| Solid IPC 2: solve / refresh / accept | Solve both child corrections, apply one feasible fraction (MDIPC-3), reassemble force and refresh lagged friction to equilibrium. Recover endpoint motion and commit all child/material/contact state together. | Accepted synchronized state, or restored step-start state on failure. Record stored elastic and dissipated work separately via (SYNC-2), (MD-A1), (MD-A2). |

## Continuum MPM--ABD trajectory adjoints

After configuring the two children and mixed BarrierIPC contact, use the
coupling-owned tape instead of advancing either child independently:

```python
trajectory = coupling.differentiable(steps=100)
for _ in range(100):
    trajectory.step(verbose=False)
gradients = trajectory.backward({
    "affine_position": terminal_control_gradient,  # (4 * ABD body count, 3)
    "position": terminal_particle_gradient,       # (MPM particle count, 3)
})
```

This tape requires `friction_relaxation=1.0`; relaxed friction iterations are
rejected before recording because their iteration-map derivatives are not implemented.

For driven mechanisms, add joints with `coupling.dem.add_joint(...)` before
initialization, and call
`coupling.dem.set_joint_target_angles(motor_ids, angles_in_degrees)` before
each `trajectory.step()`. Revolute, Fixed and Spherical joints reuse the same
ABD operator in the monolithic soil--mechanism solve. Joint feedback comes
from `coupling.dem.get_joint_states()`; see the
[joint and control contract](../dem/README.md#robot-control-and-differentiable-trajectories).
The device tape also records each step's motor targets. Backward returns
`joint_target_angle_radians_per_step` and
`joint_target_angle_degrees_per_step` of shape `(recorded_steps, joint_count)`;
the corresponding arrays without `_per_step` are their sums. These gradients
include the MPM response through contact, transfers and supported plastic
history. Replay restores the targets present on entry to `backward()`,
including commands set for a future step. Controls are independent inputs;
feedback-controller derivatives are not included automatically.

The trajectory reuses the original monolithic forward solve and solves the
unprojected coupled transpose system for each executed friction outer iterate
before each replayed state commit. The
device tape records MPM position, velocity, acceleration, total deformation
and all DP/VM/MCC history, plus ABD control positions and velocities. Reverse
propagation includes particle/grid transfers, plastic state commit, mixed
barrier geometry, displacement-dependent interpolation, lagged-friction
reference positions, and both children. Each frozen-friction solve is reversed
through the analytic closest-weight, tangent-plane and normal-load cache update,
including mixed contacts, MPM ground contact and ABD mesh self-contact. The
outer-iterate workspace is reused between frames. `backward()` restores accepted terminal
state and clocks on success or failure; it does not append replay history.

MPM terminal seeds also accept `velocity`, `acceleration`,
`deformation_gradient`, `plastic_deformation_inverse`,
`equivalent_plastic_strain`, and `volumetric_plastic_strain`; ABD accepts
`affine_velocity`. Omitted seeds are zero. Results contain `initial_*` MPM
state VJPs, `affine_initial_position`, `affine_initial_velocity`, the MPM
material parameter slots, separate/summed gravity VJPs, per-body ABD Young
modulus, joint targets/damping, ABD friction scale, MPM ground friction, and
the `(MPM body count, ABD body count)` `mixed_friction_coefficient` VJP.

MCC additionally accepts a `preconsolidation_pressure` terminal seed and
returns its `initial_preconsolidation_pressure` VJP. Its five material slots
are `(poisson_ratio, stress_ratio, lambda_star, kappa_star, initial_pressure)`;
DP/VM retain their existing four-slot results. MCC returns these named values
instead of DP/VM yield aliases or a Young-modulus VJP. See the
[MCC local equations and parameter maps](../physics_model/constitutive_model/README.md#finite-strain-mcc-in-direct-mpm--abd).

Supported trajectories use dynamic 3D Cartesian ULMPM with particle-coordinate input with DP (including
independent constant dilation), von Mises or Modified Cam--Clay, linear or quadratic B-spline
transfer, `velocity_projection=False`, mesh BarrierIPC and fixed timesteps
without retries. MPM retains its configured Newmark integration; ABD adjoints
currently require `newmark=[1, 0.5, 1]`. State-dependent DP, other materials,
DEM walls/servo, level-set contact and contact damping are rejected. Contact
topology, closest-feature branches and the executed iteration count are discrete;
derivatives apply within a fixed branch. Constitutive yield switches and zero
deviatoric norms also use the material's branch/zero-gradient convention.
Both fixed positive friction iteration counts and iteration to convergence
are supported. Finite-difference validation
uses the complete forward cache refresh, with matching contact branches and
iteration counts across probes. Backward work grows with the executed outer
iterations and trajectory length. The current loss seed is on terminal state;
all earlier recorded states and plastic history participate in its chain rule.


## Lifecycle

The coupling object owns existing DEM and MPM facades. Configure and allocate
both child solvers before allocating coupling contact storage:

```python
import geotaichi as gt

gt.init(arch="gpu", log=False)

dem = gt.DEM(log=False)
mpm = gt.MPM(log=False)
dem.sims.set_dem_coupling(True)
mpm.sims.set_mpm_coupling("Lagrangian")

# Configure, allocate, and populate `dem` and `mpm` first.
coupling = gt.MPDEM(dem=dem, mpm=mpm, coupling="Lagrangian", log=False)
coupling.set_configuration(
    domain=[2.0, 1.0, 1.0],
    coupling_scheme="MPDEM",
    particle_interaction=True,
    wall_interaction=True,
    log=False,
)
coupling.set_solver(
    {
        "Timestep": 1.0e-5,
        "SimulationTime": 0.2,
        "SaveInterval": 1.0e-3,
        "SavePath": "OutputData/mpdem_case",
    },
    log=False,
)
coupling.memory_allocate(
    memory={
        "body_coordination_number": 64,
        "wall_coordination_number": 8,
        "compaction_ratio": [0.4, 0.3],
    }
)
coupling.choose_contact_model(
    particle_particle_contact_model="Hertz Mindlin Model",
    particle_wall_contact_model="Hertz Mindlin Model",
)
coupling.add_property(
    DEMmaterial=0,
    MPMmaterial=1,
    property={
        "ShearModulus": 4.0e6,
        "Poisson": 0.25,
        "Friction": 0.4,
        "Restitution": 0.1,
    },
)
coupling.run()
```

Exact child-solver memory dictionaries and body definitions depend on the
chosen DEM/MPM schemes. Reuse the corresponding child-module README and the
integration tests rather than duplicating those definitions here.

## Candidate capacities and compact indexing

```math
P_{i+1}=P_i+c_i\quad(P_0=0) \tag{CAP-1}
```

Here $`c_i`$ candidate count for source $`i`$ and $`P_i`$ exclusive prefix. Source entries occupy its prefix interval; total compact contact count is the final prefix.

```math
q_V=\left[\frac{R_M^{max}+R_D^{max}+s_M+s_D}{R_M^{max}+R_D^{max}}\right]^3 \tag{CAP-2}
```

Here $`R_M^{max},R_D^{max}`$ radius bounds and $`s_M,s_D`$ skins. This volume-expansion heuristic estimates potential neighbor growth; it is not proof that a capacity cannot overflow.

```math
N_{pair}^{pot}=N_M^{max}\lfloor C_0q_V\rfloor \tag{CAP-3}
```

Here $`N_M^{max}`$ source capacity and $`C_0`$ baseline coordination estimate. Explicit overflow checks remain necessary.

```math
N_{pair}^{hist}=\lceil c_{pp}N_{pair}^{pot}\rceil \tag{CAP-4}
```

Here $`c_{pp}`$ history-capacity multiplier. Candidate compaction must preserve logical pair/history identity.

```math
n_a=\lceil2R_s/h\rceil+2 \tag{CAP-5}
```

Here $`R_s`$ surface/body search bound and $`h`$ search-cell spacing. The finite-wall hash footprint estimate is twice the square of this per-axis span.

### Finite-wall hash footprint estimate

```math
C_h=2n_a^2 \tag{MD-A3}
```

Here $`n_a`$ per-axis search-cell span from (CAP-5) and $`C_h`$ finite-wall candidate hash footprint estimate. This capacity heuristic does not replace overflow detection.

## Runtime and ownership

Explicit DEM/LSDEM--MPM and LSMPM contacts share the DEM child's BVH. Configure
`bvh_rebuild_interval` through `dem.memory_allocate({...})`, using a positive
integer (default `1000`). On a required neighbor search the tree refits until
that many solver steps have elapsed since its last rebuild, then rebuilds.
The elapsed-step check also works when Verlet queries skip interval boundaries.
MPM and DEM share the coupled step clock; this is not a count of BVH calls.
IPC coupling retains its per-candidate-query rebuild policy.

DEM and MPM keep their own state fields. `src/mpdem` owns coupling candidate
lists, contact histories, and coupling forces. Search, contact assembly, and
state exchange run in Taichi kernels. Python coordinates the two solvers,
capacity validation, output, and optional external CFD callbacks.

Call `gt.init(arch="gpu", distributed=True)` and then `mpdem.run()` for 3D
explicit Lagrangian solid ULMPM–LSDEM body contact on multiple CUDA GPUs
with either `Normal` or `Lightweight`.
Follow the per-rank setup and launcher in the [MPM guide](../mpm/README.md#multi-gpu-mpm). Each rank
holds only its MPM particles and a replica of every LSDEM body. Use identical
rigid geometry, initial state, and contact parameters on every rank. Contact
forces on local MPM particles enter the shared grid exchange. NCCL sums the
rigid contact forces and torques before each rank advances the rigid bodies.
Each rank writes its own MPM shard and a replica of the LSDEM state. This mode
requires a shared MPM/DEM time step and excludes walls, internal DEM contacts,
MPM grid contact and DEM subcycling.

For fixed-step continuation, use the same rank layout, rigid geometry and
contact settings. Enable `mpdem.select_save_data(particle_particle_contact=True)`
when writing checkpoints. Restore each MPM shard with `mpm.read_restart` and
restore the LSDEM state at the same time and index. An example with prescribed
bodies can reconstruct their pose and twist from the original motion at that
time. Call `mpdem.read_restart(index, shard_dir, ppcontact=True)` to restore the
local contact history and run with a fresh per-rank output directory. The
excavator example shows this workflow.

The incompressible sphere path solves
`d(epsilon_f)/dt + div(epsilon_f u_f) = 0`; drag reaction is distributed to
available MAC faces with porosity-weighted mass. The 3D LSDEM path retains
fictitious fluid inside moving particles, uses mixed density in the pressure
projection, and integrates pressure, viscous stress, and IBM source through
the volume-fraction force formula. `solid_sdf_cut_cell` remains available for
fixed walls but is not generated from moving LSDEM bodies.

The time steps stay synchronized by default. In incompressible CFDEM--LSDEM,
`DEMTimestep` may be set below `Timestep`; the fluid load is then held over the
coupled step and the existing DEM contact/search kernels are subcycled only
while a Verlet candidate exists. Storage-defining options and maximum contact
capacities should be fixed before the coupled engine is built.

The standard MPDEM/DEMPM and CFDEM loops are explicit. The four bounded retry
keys (`enable_step_retry`, `step_retry_max_retries`,
`step_retry_reduction`, and `step_retry_minimum_timestep`) are accepted only
for the fully coupled solid MPM--AffineBody IPC route,
whose coupled device states are transactional. All public coupling facades
expose `diagnostics_snapshot()`; explicit routes report common progress and
the fully coupled route adds nonlinear/contact failure details.

Continuum MPM--ABD IPC rebuilds BVH topology on device for current and
swept candidate lists through `DirectAffineIPCAssembler` / `FEMPMIPCAssembler`.
ABD self-contact uses its
own rebuilt LBVH, including refreshed body labels and stackless escape links.
Prepared candidate reuse retains its existing geometry/direction boundary.

Soft-particle/LSMPM paths are hyperelastic-only: finite-strain
Drucker--Prager and von Mises are rejected at material setup and remain
available only through continuum-solid MPM.

## Tests

Coupling lifecycle and continuum IPC tests are under `tests/unit/mpdem/`.
Verification cases are under `tests/verification/mpdem/`.
`test_incompressible_coupling_kernels.py` exercises the production Taichi
kernels for porosity continuity, conservative drag transfer, mixed-density
PCG/MGPCG coefficients and viscosity, light-particle IBM weighting, and the
Eq. (28) force. It also checks volume preservation for a dense eight-sphere
Gaussian map and convergence of the SDF sphere volume/pressure resultant.
`test_incompressible_lsdem_end_to_end.py` runs the public LSDEM example with
PCG and MGPCG on the same grid, verifies the actual LSDEM solid-fraction
volume and final pressure residual, and compares their saved state. These
tests also guard the staggered-grid reset that prevents inactive face values
from leaking into a later active step.
