# Discrete Element Method (DEM), Level-Set DEM (LSDEM), and Affine Body Dynamics (ABD)

`src/dem` contains GeoTaichi's discrete-element solvers and the public `DEM`
facade. It supports spherical and clumped particles, level-set rigid bodies,
affine deformable bodies, walls, several neighbor-search backends, and a range
of contact laws.

[Theory log and derivations](#dem-theory-log) | [Examples](../../examples/)

## Example-backed capabilities

- Spherical and clumped DEM: [sphere packing](../../examples/dem/MultiSphere/RotatingDrum/sphere_packing.py) and [clump packing](../../examples/dem/MultiSphere/GranularPackings/clump_packing.py).
- Level-set discrete element method (LSDEM) for irregular particles: [polydisperse packing](../../examples/dem/LevelSet/GranularAssemble/polydisperse/packing_generate.py), [screw and nut](../../examples/dem/LevelSet/ParticleParticle/screw_and_nut.py), and [rotating drum](../../examples/dem/LevelSet/RotatingDrum/rotating_drum.py).
- Affine body dynamics (ABD) with incremental potential contact (IPC): [sphere–wall collision](../../examples/dem/AffineBody/sphere_wall_collision/sphere_wall_collision.py) and [inclined-plane sliding](../../examples/dem/AffineBody/cube_incline_sliding/cube_incline_sliding.py).
- ABD joints and motors: [multilink arm](../../examples/dem/AffineBody/robot_multilink_arm/robot_multilink_arm.py).
- Pure ABD grasp/lift/hold/release with a free payload: [minimal gripper](../../examples/dem/AffineBody/robot_grasp/README.md).
- Level-set MPM soft particles: [rigid–soft contact](../../examples/mpdem/LevelSet/SoftRigid/rigid_soft_sphere_drop_box.py).

## Package layout

| Path | Responsibility |
| --- | --- |
| `generator/` | Regions, clump/level-set/affine templates, bodies, walls, and restart input |
| `structs/` | Taichi particle, rigid-body, wall, contact, and level-set fields |
| `neighbor/` | Neighbor search and Verlet/contact candidate management |
| `contact/` | DEM contact models and force assembly |
| `engines/` | Time integration and affine nonlinear solvers |
| `mainDEM.py` | Public scene facade |

Shared constitutive and contact formulas live in `src/physics_model`, while
BVH and CCD primitives live in `src/contact_detection`.

`generator/AffineBodyTemplate.py` prepares a copied, centered surface mesh and
its mass properties without building an SDF. `GeneralShapeTemplate.py` prepares
level-set objects and their grids. Both use the shared host surface quadrature
in `src/utils/linalg.py`; their different generation and coordinate-transform
contracts remain separate.

Local contact finite-difference probes and NumPy surface-correction measures
live in `tests/helpers/affine_contact_probe.py`. Production stepping uses the
device measures and body mass blocks; dense reference mass matrices are built
only by the test helpers that consume them.

AffineBody time integration is selected with
`set_affine_body_parameters(newmark=[alpha, beta, gamma])`. Exactly three
finite positive values are required, using the IGA/finite-strain MPM convention:
`q_pred=q_n+h*v_n+alpha*(1-2*beta)*h²*a_n`,
`a_next=(q_next-q_pred)/(2*alpha*beta*h²)` and
`v_next=v_n+h*((1-gamma)*a_n+gamma*a_next)`.
The default `[1, 0.5, 1]` is backward Euler;
`[0.5, 0.25, 0.5]` is average acceleration.

Fully implicit friction uses force tolerances
`fully_implicit_force_atol=1e-9` N and `fully_implicit_force_rtol=1e-8`.
For the incremental residual, convergence requires
`max(abs(R)) <= 2*alpha*beta*h²*atol + rtol*max(abs(R_initial))`.
The absolute default accounts for f64 rounding when metre-scale absolute
coordinates are subtracted at sub-millisecond time steps. Other mass, length,
or time scales require case-specific tolerances. Explicit settings remain
authoritative; no hidden precision floor replaces them. Lagged friction keeps
its separate correction-velocity criterion and defaults.

The original ABD operator uses this integration for mesh IPC, local/contact/
joint damping, wall motion and FEM/MPM/soft-particle coupling. Lagged
friction keeps its existing displacement-increment potential; fully implicit
friction and damping use the endpoint velocity and its Newmark derivative.
Coupling scales the ABD residual by `2*alpha*beta*h²`. The existing restriction
to lagged friction in FEM/MPM coupling is unchanged. ABD trajectory
adjoints remain backward-Euler only.
Initial acceleration comes from the device mass matrix and initial physical
forces. Accepted acceleration and velocity stay on device and survive failed
trial steps; saved Newmark frames include `a_y` and `newmark`.
Output schedules include the first accepted step used for JIT warmup, also
when continuing a saved run.
The lagged COO, MatrixFree, and HashTriplet solves in `AffineBodyEngine` precondition each body's
complete 12-DOF principal block with device Cholesky, retaining coupling between the four
control points. This resolves stiff body modes that separate 3x3 control-point
blocks can converge on very slowly; the configured PCG and Newton tolerances
remain authoritative.
The exact ABD adjoint also retains those body blocks. If its unprojected
tangent has indefinite principal blocks, the existing BiCGSTAB fallback uses
pivoted LU on the same blocks; the adjoint does not silently downgrade to
separate control-point blocks. Linear residual tolerances remain explicit.
After the configured Newton backtracking search is exhausted or an accepted
energy trial stagnates despite a resolved descent prediction, lagged ABD
retries the search once with a quadratic upper bound of the frozen Coulomb
potential. Switching after only two rejected trials can stall near the sliding
threshold; ordinary Newton first gets its full search budget to reach the
regularized transition. Concavity of
`f0(sqrt(t))` supplies the additional radial search curvature in sliding
contacts. Energy and gradient are unchanged. The accepted iterate is assembled
with the original Hessian again, so Newton stopping and the physical adjoint
tangent retain their original definitions. This search safeguard changes no
friction parameters or convergence thresholds.
The [scalar near-threshold regression](../../tests/unit/dem/test_affine_solver_regressions.py)
and the [grasp/release example](../../examples/dem/AffineBody/robot_grasp/README.md)
exercise this search behavior.
The [Newton cradle example](../../examples/dem/AffineBody/newtons_cradle/README.md)
compares integration dissipation and checks time-step refinement before its
queued formal run.
Mesh IPC prepares a barrier-padded swept envelope for each CCD-clipped
line-search segment. Backtracking trials and the accepted Hessian reuse its
candidates, evaluating contact at the current trial position. A changed search
direction, rollback or standalone CCD query prepares its own candidates;
level-set contact keeps its existing body-pair refresh.

## DEM theory log

### 1. Rigid-body balance and assumptions

Particles are rigid spheres, clumps or level-set bodies, with fixed material
mass and inertia. Contact deformation is represented by a local law, not an
internal strain field. Initial position, orientation, velocity and contact
history, body forces and prescribed wall motion complete the problem.

```math
\dot{\boldsymbol x}_i=\boldsymbol v_i \tag{DEM-1}
```

Here $`i`$ labels a body, $`\boldsymbol x_i`$ its center of mass, $`\boldsymbol v_i`$ spatial velocity and a dot physical time derivative.

```math
m_i\dot{\boldsymbol v}_i=m_i\boldsymbol g+\boldsymbol F_i^{ext}+\sum_c\boldsymbol F_{ic} \tag{DEM-2}
```

Here $`m_i`$ is body mass, $`\boldsymbol g`$ gravity, $`\boldsymbol F_i^{ext}`$ other applied force and $`\boldsymbol F_{ic}`$ force on the body from active contact $`c`$.

```math
\dot{\boldsymbol L}_i=\boldsymbol M_i^{ext}+\sum_c[(\boldsymbol x_c-\boldsymbol x_i)\times\boldsymbol F_{ic}+\boldsymbol M_{ic}] \tag{DEM-3}
```

Here $`\boldsymbol L_i`$ is spatial angular momentum, $`\boldsymbol x_c`$ a contact application point, $`\boldsymbol M_i^{ext}`$ external torque and $`\boldsymbol M_{ic}`$ rolling/twisting contact couple. Force arms and torques use the same spatial frame.

Mass and center of mass fix the translational coordinate; integrating the occupied body gives inertia. Overlapping clump volumes must be integrated as a union. The homogeneous sphere is the specialization below.

```math
m_i=\int_{\Omega_i}\rho\,dV \tag{RB-1}
```

Here $`\Omega_i`$ is occupied rigid volume and $`\rho`$ its current density. The mass is fixed; integrate overlapping clump union only once.

```math
\boldsymbol x_i=m_i^{-1}\int_{\Omega_i}\rho\boldsymbol x\,dV \tag{RB-2}
```

Here $`\boldsymbol x_i`$ center of mass and $`\boldsymbol x`$ integration position. All contact arms use this mass center.

```math
\boldsymbol I_i^b=\int_{\Omega_i^0}\rho_0(\|\boldsymbol X\|^2\boldsymbol I-\boldsymbol X\boldsymbol X^T)\,dV_0 \tag{DEM-6}
```

Here $`\boldsymbol X`$ is measured from the reference center of mass, $`\rho_0`$ mass density and $`\Omega_i^0`$ the occupied body. Clump mass properties integrate the union of pebbles once; summing overlapping full-sphere masses double counts material.

```math
m_i=4\pi\rho_iR_i^3/3 \tag{RB-3}
```

Here $`\rho_i`$ homogeneous sphere density and $`R_i`$ radius. This is the spherical specialization of (RB-1).

```math
I_i^b=\tfrac25m_iR_i^2\boldsymbol I \tag{RB-4}
```

Here $`I_i^b`$ body-frame sphere inertia and $`\boldsymbol I`$ spatial identity, giving isotropic rotation resistance.

Transform angular velocity and torque to the material frame before applying the constant body inertia. Transforming angular momentum balance into that rotating frame produces the gyroscopic term. Rotation-matrix and unit-quaternion kinematics represent the same orientation evolution.

```math
\boldsymbol\omega_i^b=R_i^T\boldsymbol\omega_i \tag{DEM-A1}
```

Here $`R_i`$ body-to-spatial rotation matrix and $`\boldsymbol\omega_i`$ spatial angular velocity. Transpose rotation gives its body-frame components.

```math
\boldsymbol M_i^b=R_i^T\boldsymbol M_i \tag{DEM-A2}
```

Here $`\boldsymbol M_i`$ complete spatial torque and $`\boldsymbol M_i^b`$ the body-frame torque used by (DEM-4). Force arms must first be evaluated in the same spatial frame.

```math
\boldsymbol L_i=R_iI_i^b\boldsymbol\omega_i^b \tag{RB-5}
```

Here $`R_i`$ is now the rotation matrix, not the sphere-radius scalar, and $`\boldsymbol L_i`$ spatial angular momentum. Body-frame angular velocity is the inverse rotation of spatial angular velocity; torque transforms the same way.

```math
\boldsymbol I_i^b\dot{\boldsymbol\omega}_i^b+\boldsymbol\omega_i^b\times(\boldsymbol I_i^b\boldsymbol\omega_i^b)=\boldsymbol M_i^b \tag{DEM-4}
```

Here superscript $`b`$ denotes body-frame quantities, $`\boldsymbol I_i^b`$ constant inertia and $`\boldsymbol\omega_i^b`$ angular velocity. Transforming spatial angular momentum balance into the rotating frame produces the gyroscopic term.

```math
\dot{\boldsymbol R}_i=\boldsymbol R_i[\boldsymbol\omega_i^b]_\times \tag{DEM-5}
```

Here $`\boldsymbol R_i`$ rotates material vectors into space and the skew matrix represents cross product. The numerical orientation update must preserve a proper rotation; quaternion implementations normalize the unit quaternion.

```math
\dot{\boldsymbol q}_i=\tfrac12\boldsymbol q_i\otimes(0,\boldsymbol\omega_i^b)\quad(\|\boldsymbol q_i\|=1) \tag{RB-6}
```

Here $`\boldsymbol q_i`$ unit orientation quaternion and $`\otimes`$ quaternion multiplication. This is the body-angular-velocity form of rotation kinematics; normalize the numerical orientation.

<a id="2-contact-geometry-and-force-transfer"></a>

### 2. Contact geometry and force transfer

The [contact laws](../physics_model/contact_model/README.md) derive signed gap,
relative velocity, spring/dashpot forces, Coulomb history and resistance
moments. A force on one body is accompanied by its opposite on the other.
Using one common application point and opposite pure couples preserves total
linear and angular momentum. Damping and sliding contribute nonpositive
mechanical power; local numerical damping is an additional selected model.

```math
\boldsymbol F_j^c=-\boldsymbol F_i^c \tag{DEM-A3}
```

Here $`\boldsymbol F_i^c`$ full normal/tangential pair force on body $`i`$. Its opposite acts on $`j`$ at the same common contact point.

```math
\boldsymbol M_i^c=\boldsymbol r_i\times\boldsymbol F_i^c+\boldsymbol M_{ij}^c \tag{DEM-A4}
```

Here $`\boldsymbol r_i`$ center-to-contact arm and $`\boldsymbol M_{ij}^c`$ pure rolling/twisting couple. Together with (SEARCH-1) and (DEM-A3), this preserves total pair angular momentum.

```math
\boldsymbol M_j^c=-\boldsymbol r_j\times\boldsymbol F_{ij}^c-\boldsymbol M_{ij}^c \tag{SEARCH-1}
```

Here $`\boldsymbol F_{ij}^c`$ force on body $`i`$, $`\boldsymbol r_j`$ its common contact arm on body $`j`$ and $`\boldsymbol M_{ij}^c`$ pure resistance couple on $`i`$. The first body uses the positive arm-force/couple expression; opposite force and couple preserve total angular momentum.

For LSDEM, first map the spatial query into the fixed body SDF. Uniform scale restores physical distance; differentiating the inverse transform gives the raw spatial gap gradient.

```math
\boldsymbol X=s_i^{-1}\boldsymbol R_i^T(\boldsymbol x-\boldsymbol x_i) \tag{DEM-8}
```

Here $`\boldsymbol x`$ is a queried surface point, $`s_i>0`$ uniform geometry scale and $`\boldsymbol X`$ body-frame SDF coordinate.

```math
\phi_i(\boldsymbol x)=s_i\phi_i^0(\boldsymbol X) \tag{DEM-9}
```

Here $`\phi_i^0`$ is negative inside the reference body; its scaled value is signed gap. Interpolation makes it distance-like rather than necessarily an exact signed distance.

```math
\nabla_x\phi_i=\boldsymbol R_i\nabla_X\phi_i^0 \tag{DEM-10}
```

Here $`\nabla_X\phi_i^0`$ is the gradient of the interpolant. Differentiate the preceding two equations to obtain this spatial gradient; normalize it only for a unit normal, not when differentiating an energy with respect to gap.

Inside an SDF cell, interpolate the stored corner values and differentiate that interpolant. The resulting gradient supplies the normal direction, while its magnitude remains in the energy derivative.

```math
\phi_h(\xi,\eta,\zeta)=\sum_{a,b,c\in\{0,1\}}\phi_{abc}N_a(\xi)N_b(\eta)N_c(\zeta) \tag{LSD-1}
```

Here $`\phi_{abc}`$ eight corner SDF values and $`N_0(u)=1-u`$, $`N_1(u)=u`$ linear interval shapes. Reduced cell coordinates lie in the unit cube.

```math
\partial_x\phi_h=h^{-1}\sum_{a,b,c}(2a-1)\phi_{abc}N_b(\eta)N_c(\zeta) \tag{LSD-2}
```

Here $`h`$ x-direction cell spacing and the sum uses the same corner indices. Differentiate the x shape to derive this raw gradient component; other components follow by permuting coordinates.

```math
g_a=\phi_j(\boldsymbol p_a) \tag{LSD-3}
```

Here $`\boldsymbol p_a`$ current master surface sample and $`\phi_j`$ target spatial SDF. The normal is its nonzero normalized gradient; negative gap activates a penetration law.

```math
\overline{\boldsymbol p}_a=\boldsymbol p_a-g_a\boldsymbol n_a \tag{DEM-A5}
```

Here $`\boldsymbol p_a`$ queried master sample, $`g_a`$ signed target gap and $`\boldsymbol n_a`$ unit target normal. This is the normal projection estimate; the symmetric application point (LSD-4) uses only half the gap.

```math
\boldsymbol x_{c,a}=\boldsymbol p_a-\tfrac12g_a\boldsymbol n_a \tag{LSD-4}
```

Here $`\boldsymbol n_a`$ target outward normal and $`\boldsymbol x_{c,a}`$ symmetric common contact point. Full subtraction of gap instead projects to the target surface to first order.

Apply the selected scalar gap potential at each surface quadrature sample. Differentiate it using the raw interpolated gradient, then accumulate sample force and its common-point torque with the same measure.

```math
E_{ij}=\sum_aw_a\Psi(g_a) \tag{LSD-5}
```

Here $`w_a`$ surface quadrature coefficient and $`\Psi`$ selected gap energy, for example a quadratic penetration spring. Differentiate this weighted energy to obtain force with the raw SDF gradient; unit-normal replacement is exact only for unit-gradient distance data.

```math
\boldsymbol f_a^{el}=w_ak_n\max(-g_a,0)\nabla\phi_j(\boldsymbol p_a) \tag{DEM-A6}
```

Here $`w_a`$ surface quadrature coefficient, $`k_n`$ quadratic gap-energy stiffness and $`\nabla\phi_j`$ raw target interpolant gradient. Differentiate the quadratic summand of (LSD-5) to obtain this force. A unit-normal expression is equivalent only for unit-gradient data; the quadrature coefficient must appear once.

```math
\boldsymbol F_i^c=\sum_{a\in\mathcal S_i}A_a\boldsymbol t_a \tag{DEM-11}
```

Here $`\mathcal S_i`$ is the selected surface quadrature, $`A_a`$ area weight and $`\boldsymbol t_a`$ contact traction. Surface resolution and weights are part of LSDEM discretization; the corresponding torque uses each sample arm.

```math
\boldsymbol M_{ij}=\sum_aw_a(\boldsymbol x_{c,a}-\boldsymbol x_i)\times\boldsymbol F_a \tag{LSD-6}
```

Here $`\boldsymbol F_a`$ sample force per selected quadrature convention and $`\boldsymbol x_i`$ body center. Use the same $`w_a`$ in force, energy and torque; do not apply it twice.

### 3. Conservative neighbor support

Candidate discovery precedes the local laws but does not define their force. Pair skin bounds omitted-pair approach; translation and rotation must both be included in surface motion.

```math
\|\boldsymbol x_i-\boldsymbol x_j\|\leq R_i+R_j+s \tag{SEARCH-2}
```

Here $`R_i,R_j`$ sphere radii and $`s`$ full pair skin. This is the conservative sphere candidate predicate; exact overlap still determines force.

```math
\|\Delta\boldsymbol x_i\|+\|\Delta\boldsymbol x_j\|<s \tag{SEARCH-3}
```

Here each displacement is measured since neighbor construction. The triangle inequality proves no omitted translating sphere pair can enter contact while this condition holds.

```math
u_i\leq\|\Delta\boldsymbol x_i\|+2r_i^b\sin(|\Delta\theta_i|/2) \tag{SEARCH-4}
```

Here $`r_i^b`$ body bounding radius and $`\Delta\theta_i`$ net principal rotation angle. The chord length bounds surface motion from rotation; use total motion variation rather than an arbitrarily unwrapped angle when accumulating a conservative bound.

```math
\max_i u_i<s/2 \tag{DEM-12}
```

Here $`s>0`$ is the full pairwise Verlet skin and $`u_i`$ a bound on surface displacement since candidate construction. This sufficient criterion prevents omitted pairs from entering contact. Non-spherical bodies require rotation as well as translation in the bound.

Choose linked-cell width from the largest interaction range, map centers to integer cells, and search adjacent cells. Hierarchical levels change that range per size class. Alternatively, bound the same interactions by padded boxes and Morton-ordered BVH traversal; exact geometry remains the final filter.

```math
h\geq2R_{max}+s \tag{SEARCH-5}
```

Here $`h`$ uniform linked-cell width and $`R_{max}`$ maximum sphere radius. This choice limits candidate neighbors to adjacent cells.

```math
\boldsymbol c_i=\lfloor(\boldsymbol x_i-\boldsymbol x_{min})/h\rfloor \tag{SEARCH-6}
```

Here $`\boldsymbol c_i`$ integer cell index and $`\boldsymbol x_{min}`$ domain origin. Candidate cells differ by at most one index in each of the $`d`$ directions.

```math
\boldsymbol c_j\in\boldsymbol c_i+\{-1,0,1\}^d \tag{DEM-A7}
```

Here $`\boldsymbol c_i`$ linked-cell index and $`d`$ dimension. Under (SEARCH-5), these adjacent cells contain every possible candidate; an exact distance filter still follows.

```math
h_\ell=2R_\ell+s\quad(R_i\leq R_\ell) \tag{SEARCH-7}
```

Here $`\ell`$ the smallest hierarchical level bounding particle radius and $`R_\ell`$ its radius bound. Search compatible coarser levels too, or large–small pairs can be lost.

```math
B_i=[\boldsymbol x_i-(R_i+s/2)\boldsymbol1,\boldsymbol x_i+(R_i+s/2)\boldsymbol1] \tag{SEARCH-8}
```

Here $`B_i`$ skin-expanded sphere AABB and $`\boldsymbol1`$ all-ones coordinate vector. Pair boxes collectively include the full skin.

```math
\boldsymbol q_i=\lfloor Q\boldsymbol u_i\rfloor \tag{SEARCH-9}
```

Here $`\boldsymbol u_i\in[0,1)^d`$ normalized box centroid, $`Q`$ integer quantizer and $`\boldsymbol q_i`$ integer coordinates. Interleaving their bits gives the Morton code used by the [BVH derivation](../contact_detection/README.md).

```math
\phi_j(\boldsymbol p_a)<s_p \tag{LSD-7}
```

Here $`s_p`$ point-level search skin. This second-level condition only screens body-pair samples and does not itself create force.

Linked cells or a BVH only discover conservative candidates. Exact contact
geometry filters them; candidate capacity overflow is a failure. The
[collision-detection theory](../contact_detection/README.md) derives bounding
boxes, distance queries and swept feasibility. A search update does not reset
persistent tangential history of a surviving contact.

### 4. Explicit rigid-body time integration

Assemble the pair forces/torques above, add external loads and selected componentwise local damping, then divide by mass for acceleration. Symplectic Euler advances velocity before position.

```math
F_k^d=F_k[1-\alpha_f\operatorname{sgn}(F_kv_k)] \tag{DEM-7}
```

Here $`k`$ is a spatial component, $`F_k`$ resultant force, $`v_k`$ its conjugate velocity and $`\alpha_f`$ local damping factor. The same componentwise construction applies to moment/angular velocity with its rotational damping factor; it is not a viscous contact law.

```math
\boldsymbol v_i^{n+1}=\boldsymbol v_i^n+\Delta t\boldsymbol F_i^n/m_i \tag{DEM-13}
```

Here $`\boldsymbol F_i^n`$ is the complete selected resultant, including gravity and external/coupling loads, and $`\Delta t`$ the step.

```math
\boldsymbol x_i^{n+1}=\boldsymbol x_i^n+\Delta t\boldsymbol v_i^{n+1} \tag{DEM-14}
```

Here $`n,n+1`$ are physical time levels. Rotational advancement uses Euler balance and the proper orientation update from Section 1.

Velocity Verlet is an alternative two-force scheme: predict position from accepted acceleration, refresh contact force at the predicted endpoint, and average the two accelerations for the velocity corrector. Coupled external loads keep their owner’s sampling time.

```math
\boldsymbol x_i^{n+1}=\boldsymbol x_i^n+\Delta t\boldsymbol v_i^n+\tfrac12\Delta t^2\boldsymbol a_i^n \tag{DEM-15}
```

Here $`\boldsymbol a_i^n=\boldsymbol F_i^n/m_i`$ is accepted acceleration. This is the alternative velocity-Verlet predictor, not an extra position update after symplectic Euler.

```math
\boldsymbol v_i^{n+1}=\boldsymbol v_i^n+\tfrac12\Delta t(\boldsymbol a_i^n+\boldsymbol a_i^{n+1}) \tag{DEM-16}
```

Here $`\boldsymbol a_i^{n+1}`$ requires refreshed contact geometry/force at the predicted position. External coupled loads retain the coupling owner’s sampling time; refreshing DEM contacts must not advance the other solver or accumulate contact history twice.

Contact stiffness bounds explicit step size. A stress servo closes a separate load-control loop after measuring current wall area, force and stiffness; its prescribed motion is boundary data for the next update.

```math
\Delta t\lesssim C\sqrt{m^*/k_{eff}} \tag{DEM-18}
```

Here $`m^*`$ is contact effective mass, $`k_{eff}`$ relevant tangent stiffness and $`C`$ a stability factor depending on the integrator/network. Nonlinear contact, rotation and damping may impose tighter limits; this is not an unconditional stability guarantee.

```math
v_w=\operatorname{clip}\left(\frac{\alpha_w(\sigma_tA-F_w)}{\Delta t K_w},-v_{max},v_{max}\right) \tag{DEM-17}
```

Here $`v_w`$ is servo wall-normal velocity, $`\sigma_t`$ target stress, $`A`$ current area, $`F_w`$ measured normal force, $`K_w>0`$ aggregate normal stiffness, $`\alpha_w`$ feedback relaxation and $`v_{max}`$ speed cap. Linearizing force change as stiffness times displacement gives this feedback law; prescribed tangential velocity is independent.

### 5. Affine-body kinematics and energy

Affine bodies approximate rigidity with a stiff objective energy. They are
not exactly rigid at finite penalty. Four vector controls reproduce each
three-dimensional material point using fixed affine weights.

```math
\boldsymbol x(\boldsymbol X)=\sum_{a=0}^{3}w_a(\boldsymbol X)\boldsymbol y_a \tag{DEM-19}
```

Here $`\boldsymbol y_a`$ are four spatial control vectors, $`w_0=1-X_1-X_2-X_3`$ and $`w_1,w_2,w_3`$ the three material coordinates. Their sum is one; the controls contain twelve scalar unknowns.

```math
\boldsymbol F=[\boldsymbol y_1-\boldsymbol y_0,\boldsymbol y_2-\boldsymbol y_0,\boldsymbol y_3-\boldsymbol y_0] \tag{DEM-20}
```

Here $`\boldsymbol F`$ is the constant affine deformation matrix. It maps translation-free reference directions to their current directions.

```math
\boldsymbol v(\boldsymbol X)=\sum_{a=0}^3w_a(\boldsymbol X)\dot{\boldsymbol y}_a \tag{DEM-A8}
```

Here $`w_a`$ fixed affine material weights and $`\dot{\boldsymbol y}_a`$ control velocities. Differentiate the affine position map (DEM-19) in physical time to obtain this velocity field.

Substitute the affine velocity into continuum kinetic energy and integrate its fixed weights to obtain consistent control mass and kinetic energy. Apply the same virtual-work map to external acceleration.

```math
M_{ab}=\int_{\Omega_0}\rho_0w_aw_b\,dV_0 \tag{DEM-21}
```

Here $`M_{ab}`$ is consistent control mass. Substituting the affine velocity expansion into continuum kinetic energy gives the quadratic mass form; independent diagonal point masses would change that model.

```math
T=\tfrac12\sum_{a,b}M_{ab}\dot{\boldsymbol y}_a\cdot\dot{\boldsymbol y}_b \tag{ABD-1}
```

Here $`M_{ab}`$ consistent control mass and $`\dot{\boldsymbol y}_a`$ control velocity. Substitute the affine velocity expansion into continuum kinetic energy to obtain this form.

```math
\boldsymbol f_a=\int_{\Omega_0}\rho_0w_a\boldsymbol b\,dV_0 \tag{ABD-2}
```

Here $`\boldsymbol b`$ prescribed body acceleration and $`w_a`$ affine shape. The load potential for a dead load is minus the dot product of these generalized forces with their controls.

```math
U_{ext}=-\sum_a\boldsymbol f_a\cdot\boldsymbol y_a \tag{DEM-A10}
```

Here $`\boldsymbol f_a`$ dead generalized load from (ABD-2) and $`\boldsymbol y_a`$ current control. Its negative derivative gives the applied generalized force.

The objective rigidity density penalizes stretch/shear. Differentiating through the affine matrix gives its control force/tangent without penalizing proper rigid rotation.

```math
E_r=\frac{V_0E}{8}\|\boldsymbol F^T\boldsymbol F-\boldsymbol I\|_F^2 \tag{DEM-22}
```

Here $`V_0`$ is reference volume and $`E`$ affine rigidity modulus. This energy penalizes stretch/shear and vanishes on proper rotations; positive determinant must separately exclude reflection/inversion.

```math
\partial E_r/\partial\boldsymbol F=\tfrac12V_0E\boldsymbol F(\boldsymbol F^T\boldsymbol F-\boldsymbol I) \tag{DEM-23}
```

Here the derivative is a matrix with energy units. Apply the chain rule through the constant control-to-affine map to obtain generalized force and tangent.

### 6. Joints, motors and implicit affine stepping

Reconstruct each joint’s anchors and material directions from the same controls before defining joint energy. Anchor/axis penalties leave one revolute degree of freedom; transverse directions measure its angle and set a motor target.

```math
\boldsymbol a_s=\sum_cw_{s,c}^{a}\boldsymbol y_{s,c} \tag{JOINT-1}
```

Here $`s=A,B`$ joint side, $`c`$ affine control index and $`w_{s,c}^a`$ fixed anchor interpolation weights. Their sum is one for a position.

```math
\boldsymbol d_s=\sum_cw_{s,c}^{d}\boldsymbol y_{s,c} \tag{JOINT-2}
```

Here $`w_{s,c}^d`$ fixed material-direction weights. Their sum is zero, so translating the body does not rotate its axis.

```math
E_j=\tfrac12k_a\|\boldsymbol a_A-\boldsymbol a_B\|^2+\tfrac12k_d\|\boldsymbol d_A-\boldsymbol d_B\|^2 \tag{DEM-26}
```

Here $`A,B`$ label joint sides, $`\boldsymbol a_s`$ anchors reconstructed by affine position weights, $`\boldsymbol d_s`$ material axis vectors reconstructed by direction weights, and $`k_a,k_d`$ penalty coefficients. Coincident anchors/axes leave relative axial rotation free.

```math
\theta=\operatorname{atan2}(\boldsymbol u_B\cdot\boldsymbol v_A,\boldsymbol u_B\cdot\boldsymbol u_A) \tag{DEM-27}
```

Here $`\boldsymbol u_A,\boldsymbol v_A`$ are transverse directions of side A and $`\boldsymbol u_B`$ the corresponding side-B direction. The sign follows this ordered basis; angles in the equations are radians.

```math
E_m=\tfrac12k_m\|\boldsymbol u_B-\cos\theta_t\boldsymbol u_A-\sin\theta_t\boldsymbol v_A\|^2 \tag{DEM-28}
```

Here $`k_m`$ is motor stiffness and $`\theta_t`$ target angle. For a violated angle limit the same direction penalty uses the clipped bound as target; inactive limits contribute zero.

```math
\theta_c=\min(\theta_{max},\max(\theta_{min},\theta)) \tag{JOINT-3}
```

Here $`\theta_{min},\theta_{max}`$ joint limits. Activate the direction penalty at clipped target $`\theta_c`$ only outside the interval; inside it contributes zero.

Now all conservative energy terms are defined. Build the inertial predictor, add rigidity, contact, joint and load energies with the common time scale, and linearize stationarity. A collision-feasible line search follows each Newton direction; endpoint velocity is recovered only after acceptance.

```math
\widetilde{\boldsymbol y}=\boldsymbol y^n+\Delta t\dot{\boldsymbol y}^n \tag{DEM-A9}
```

Here $`n`$ accepted time level and $`\widetilde{\boldsymbol y}`$ backward-Euler inertial predictor used in (DEM-24). Newmark instead uses its acceleration-aware predictor.

Backward Euler relates endpoint velocity to control displacement:

```math
\dot{\boldsymbol y}^{n+1}=(\boldsymbol y^{n+1}-\boldsymbol y^n)/\Delta t \tag{ABD-3}
```

Here this endpoint velocity follows the backward-Euler incremental potential. The selectable Newmark route instead uses its endpoint acceleration/velocity relations; the two are alternatives.

For backward Euler, let the endpoint control velocity satisfy the momentum
balance with constant reference control mass. Write the energy-derived forces
and the lagged dissipative term on the same side:

```math
\boldsymbol M\frac{\dot{\boldsymbol y}^{n+1}-\dot{\boldsymbol y}^n}{\Delta t}+\nabla_yE(\boldsymbol y^{n+1})+\Delta t^{-2}\nabla_yD(\boldsymbol y^{n+1})=\boldsymbol0 \tag{ABD-D1}
```

Here $`E=E_r+E_c+E_j+U_{ext}`$ is the summed potential energy, $`\boldsymbol M`$ the constant affine control mass, and $`D`$ the already time-scaled lagged friction/damping potential in (DEM-24). Superscripts $`n,n+1`$ denote accepted start and unknown endpoint.

Use endpoint velocity (ABD-3) to eliminate velocity. With predictor (DEM-A9), multiply the force balance by the squared step:

```math
\boldsymbol M(\boldsymbol y-\widetilde{\boldsymbol y})+\Delta t^2\nabla_yE(\boldsymbol y)+\nabla_yD(\boldsymbol y)=\boldsymbol0 \tag{ABD-D2}
```

Here $`\boldsymbol y=\boldsymbol y^{n+1}`$ and $`\widetilde{\boldsymbol y}`$ is the known inertial predictor. The first term is the gradient of a quadratic because the reference mass is constant; integrating each term gives (DEM-24).

```math
\Pi_{BE}=\tfrac12(\boldsymbol y-\widetilde{\boldsymbol y})^T\boldsymbol M(\boldsymbol y-\widetilde{\boldsymbol y})+\Delta t^2(E_r+E_c+E_j+U_{ext})+D \tag{DEM-24}
```

Here $`\widetilde{\boldsymbol y}=\boldsymbol y^n+\Delta t\dot{\boldsymbol y}^n`$ is backward-Euler prediction, $`E_c`$ IPC energy, $`E_j`$ joint energy, $`U_{ext}`$ conservative load potential and $`D`$ the consistently scaled lagged friction/damping potential. Differentiating and dividing by $`\Delta t^2`$ gives physical force balance.

```math
\boldsymbol H\Delta\boldsymbol y=-\nabla\Pi \tag{DEM-25}
```

Here $`\boldsymbol H`$ is the assembled exact or selected projected Newton tangent and $`\Pi`$ the applicable incremental potential. Line search is limited by continuous collision detection and material orientation; a projected tangent does not replace the physical residual.

For the selectable three-coefficient Newmark scheme, replace the inertial
term by its Newmark predictor and acceleration factor as in the
[FEM time discretization](../fem/README.md#time-discretization-and-nonlinear-solve).
All coupled blocks must use physical force units after scaling. Fully implicit
friction differentiates endpoint velocity, current force and frame; it is a
residual equation rather than a frozen-frame potential minimization.

### 7. Computational sequence and equation correspondence

| Branch / stage | Read and evaluate | Write and next consumer |
| --- | --- | --- |
| Setup: mass and frames | Integrate (RB-1)–(RB-4), (DEM-6); transform orientation/spin using (DEM-A1)–(DEM-A2), (RB-5)–(RB-6). | Constant material inertia and current rigid frame. Level-set query geometry uses (DEM-8)–(DEM-10). |
| Explicit 1: `update_neighbor_list` / level-set variant | Compare accumulated translation/rotation with (SEARCH-3)–(SEARCH-4), (DEM-12); rebuild/refit candidate support using (SEARCH-2), (SEARCH-5)–(SEARCH-9). | Candidate and surviving-history tables. A rebuild transfers surviving history; it does not integrate it. |
| Explicit 2: `system_resolve` | Narrow-phase geometry evaluates gaps, application points and relative velocities. LSDEM samples (LSD-1)–(LSD-4). Each contact law updates its force/history and scatters by (DEM-A3)–(DEM-A4), (SEARCH-1), (DEM-11), (LSD-6). | Particle force/torque and per-contact energy/work. Include the raw SDF gradient and quadrature measure once in elastic force (DEM-A6). |
| Explicit 3: `integration` | Assemble (DEM-2)–(DEM-4), apply damping (DEM-7), then Euler (DEM-13)–(DEM-14) or the Verlet position predictor (DEM-15). Servo feedback (DEM-17) supplies prescribed wall motion. | Euler endpoint, or a Verlet trial endpoint whose contact force is not yet current. Respect (DEM-18). |
| Explicit 4: Verlet corrector | At the predicted geometry, rebuild/resolve contacts as needed, restore the externally sampled coupled load and use both accelerations in (DEM-16). | Corrected velocity/orientation and once-advanced contact history. The force refresh does not add the external coupling load a second time. |
| Affine 1: `_step_once` | Save accepted controls/velocities, build predictor (DEM-A9), current affine map (DEM-19)–(DEM-20) and joint geometry (JOINT-1)–(JOINT-2). | Fixed attempted-step reference and trial controls. Each contact/friction evaluation reads this same trial. |
| Affine 2: `_assemble_system_device` | Integrate control mass (DEM-21), load (ABD-2), rigidity (DEM-22)–(DEM-23), joint/motor terms (DEM-26)–(DEM-28), (JOINT-3), and selected barrier/friction. Compose (DEM-24). | One force-scaled residual and all control stiffness blocks. The geometric control map supplies virtual work (DEM-A10). |
| Affine 3: solve / CCD / refresh | Solve (DEM-25), bound current control motion by CCD, evaluate a new trial and reassemble. Lagged friction repeats its inner equilibrium after refreshing force/frame; fully implicit friction differentiates the current frame in its force Jacobian. | Continue until physical force and represented motion converge; these are nonlinear iterations inside one physical step. |
| Affine 4: accept or restore | Recover endpoint velocity by (ABD-3) or the selected Newmark relation and commit histories. | Accepted controls, motion, reactions and diagnostics; restore the complete step-start state on failure. |

## Typical workflow

```python
import geotaichi as gt

gt.init(arch="gpu", default_fp="float32", log=False)

dem = gt.DEM(log=False)
dem.set_configuration(
    domain=[2.0, 1.0, 1.0],
    boundary=["Destroy", "Destroy", "Reflect"],
    gravity=[0.0, 0.0, -9.81],
    engine="SymplecticEuler",
    search="LinkedCell",
    scheme="DEM",
    visualize=False,
    log=False,
)
dem.memory_allocate(
    memory={
        "max_material_number": 2,
        "max_particle_number": 100000,
        "max_sphere_number": 100000,
        "body_coordination_number": 24,
        "wall_coordination_number": 8,
    },
    log=False,
)
dem.set_solver(
    {
        "Timestep": 1.0e-5,
        "SimulationTime": 0.5,
        "SaveInterval": 1.0e-2,
        "SavePath": "OutputData/dem_case",
    },
    log=False,
)
dem.add_attribute(
    materialID=0,
    attribute={"Density": 2500.0, "ForceLocalDamping": 0.05},
)
dem.choose_contact_model(
    particle_particle_contact_model="Hertz Mindlin Model",
    particle_wall_contact_model="Hertz Mindlin Model",
)
dem.add_property(
    materialID1=0,
    materialID2=0,
    property={
        "ShearModulus": 4.0e6,
        "Poisson": 0.25,
        "Friction": 0.4,
        "Restitution": 0.2,
    },
)
# Add regions, templates, particles, and walls before running.
dem.run()
```

The generator API is dictionary based because body definitions vary by DEM,
LSDEM, LSMPM, and affine-body scheme. Complete inputs are available under
`tests/integration/dem/` and the project gallery scripts.

For coupling-owned LSMPM soft bodies, the default SDF update is `ReferenceMap`:
current material points and their inverse deformation gradients reconstruct
coordinates in the immutable initial SDF, with a local distance-metric
correction. `SemiLagrangian` is an alias for this route; `MacCormack` selects
the former incremental transport, and `WENO5` remains available. Redistancing
defaults to disabled for `ReferenceMap`. Configuration, equations, and
accuracy limits are documented in the
[MPM soft-particle guide](../mpm/README.md#15-soft-particle-lsmpm-and-level-set-transport).

## Affine and IPC bodies

Set `scheme="AffineBody"` and configure nonlinear options with
`set_affine_body_parameters()`. Affine contact uses device-resident energy,
gradient, Hessian, CCD, line search, and Krylov paths. Assembly can be
`"MatrixFree"`, `"COO"`, or `"HashTriplet"` depending on the selected solver.

AffineBody mesh IPC sizes the global PT and EE buffers from the assembled
surface triangle count. Each capacity is `max(1, ceil(triangles * coordination))`.
Set `point_triangle_coordination_number` and `edge_edge_coordination_number`
(defaults 32 and 128), or use `contact_coordination_number` for both. These settings are separate from body-level coordination.

AffineBody matrix capacity is derived from the assembly stencils; remove the
old `affine_contact_block_capacity` allocation key. Lagged mesh friction in
HashTriplet groups contacts by body pair and reserves at most 56 non-diagonal
blocks per pair. Fully implicit friction writes at most 216 PT or 224 EE raw
non-diagonal blocks per contact. COO also stores the diagonal contributions.
The body-pair barrier reserves its Hessian and projection workspace separately.

IPC initial states must be strictly feasible: body-body and body-wall gaps
must be positive and inside the configured barrier activation distance only
when contact is intended.

The affine implementation follows the same state/operator/engine ownership as
the older DEM paths. `AffineBodyState.py` owns accepted and trial state,
`AffineBodyOperator.py` owns Taichi contact/linear operations,
`TaichiAffineDiffIPCProjector.py` and `TaichiAffineMeshDiffIPCProjector.py`
own affine-mesh nonpenetration projectors, and
`AffineBodyEngine.py` owns nonlinear orchestration and output. Configured
device/reference, matrix, and friction paths are selected during
initialization rather than rediscovered in every nonlinear iteration.

Revolute robot links use `add_joint(...)` before the first run. A joint keeps
its world anchor and axis coincident while allowing relative rotation about
that axis; optional `MotorStiffness`/`TargetAngle`, `AngleLimit`,
`LimitStiffness`, and `Damping` add actuation, stops, and angular damping.
Angles are degrees at the public API. `CollideConnected=False` is the default:
the connected pair is removed from body--body IPC, but each link still collides
with other links and walls. `set_joint_target_angle(...)` may update a motor
after initialization.

For time-dependent drives in `dem.run`, use
`preintegration_function=controller` and decorate the controller with
`geotaichi.python_callback` when it calls Python setup/control APIs such as
`set_joint_target_angles`. ABD executes it before each step, including the
initial physical/JIT step. The `function` callback runs after the accepted
solve; the solver increments its clock afterward, so endpoint commands and
observations use `current_time + delta`. Default callbacks remain Taichi
kernels. Neither callback changes the nonlinear solver's numerical method.

`add_joint` returns the zero-based joint ID. `JointType="Fixed"` constrains
the anchor, axis and one transverse director, locking relative rigid motion;
`JointType="Spherical"` constrains only the anchor. For these two types,
`WorldAxis` defaults to `[0, 0, 1]`; motors, angular limits and angular damping
are rejected. All three types use soft quadratic constraints, with errors
set by load and stiffness. They share the existing Taichi assembly and are
available in standalone ABD, finite-strain MPM--ABD, and FEM--ABD coupling.

`set_joint_target_angles(jointIDs, target_angles)` updates a subset of revolute
motors between steps. Both arguments are equal-length vectors; IDs must be
unique integers and angles finite degrees. Invalid batches leave every target
unchanged. `get_joint_states()` requires an initialized engine and returns
arrays in joint-ID order: `joint_type`, `angle` (degrees in `[-180, 180]`),
`angular_velocity` (degrees/s), `target_angle` (degrees), `anchor_error` (m),
and `axis_error` (dimensionless director difference). Body--body angles measure
side `BodyID2` relative to `BodyID1`; world joints measure `BodyID1` relative
to the world frame. These angles are relative to the initial joint frames.
The angular speed is the analytic derivative of that coordinate, including
affine deformation. Fixed/spherical joints report zero angle and speed;
`axis_error` is unconstrained for spherical joints. The scalar angle wraps at
180 degrees and does not count accumulated turns. Motor targets enter through
sine/cosine and are not restricted to that reporting interval. This does not
establish reliable continuous-wheel operation: repeated turns, phase tracking
and any angle-limit interaction still need a dedicated regression. There is
currently no public prescribed-angular-speed or joint-torque drive.

### Robot control and differentiable trajectories

The same joint model can drive an arm, an excavator linkage or a floating-base
leg mechanism. Use finite-strain MPM--ABD IPC for continuum soil interaction; see
[coupled trajectory adjoints](../mpdem/README.md#continuum-mpm--abd-trajectory-adjoints).
Keep a walking robot's base free and let contact carry support loads.

```python
trajectory = dem.differentiable_affine(steps=len(commands))
for target_angles in commands:  # degrees, one vector per fixed time step
    dem.set_joint_target_angles(motor_ids, target_angles)
    trajectory.step()
    feedback = dem.get_joint_states()
gradients = trajectory.backward(terminal_control_gradient)
du = gradients["joint_target_angle_degrees_per_step"]
```

Standalone ABD, finite-strain MPM--ABD and FEM--ABD tapes record the exact motor
targets for each accepted step. Their backward results include
`joint_target_angle_radians_per_step` and
`joint_target_angle_degrees_per_step`, shaped `(recorded_steps, joint_count)`.
The existing `joint_target_angle_radians`/`joint_target_angle_degrees` arrays
sum these rows: they differentiate a common offset added to all recorded
targets. Unactuated and non-revolute columns are zero. Backward replay restores
the caller's current targets even if they changed after the last forward step.
The derivatives treat commands as independent inputs; differentiation through
a feedback controller requires the controller's own chain rule. Stiffness,
damping, gravity and other model parameters must stay fixed during recording
and replay. Existing backward-Euler, contact-branch and friction restrictions
still apply.

The [arm example](../../examples/dem/AffineBody/robot_multilink_arm/robot_multilink_arm.py)
accepts `--differentiable --motion-amplitude 5 --steps 20 --output-dir /tmp/arm`
to exercise changing targets and save their per-step gradients.
Focused evidence is in
[joint/control tests](../../tests/unit/dem/test_affine_robot_controls.py) and
[plastic coupling gradients](../../tests/integration/mpdem/test_direct_affine_trajectory_gradients.py).

Standalone mesh-ABD trajectories reverse every executed lagged-friction outer
solve, including the refresh of normal load, tangent projection and closest
weights. Fixed plane and triangular walls retain their wall identity in the
friction cache. Replay uses one step's outer-iterate workspace alongside the
position/velocity tape. The single-equilibrium `differentiate_affine_step`
interface retains its frozen-cache meaning; use `trajectory.backward` for the
derivative of a complete step with refreshed friction.

Contact activation, closest-feature choices and iteration counts are discrete.
The returned derivative is local to the executed branches. A trajectory may
create and lose contacts over time, but this does not supply a derivative of
every possible change in contact sequence. The
[complete grasp check and small trajectory optimization](../../examples/dem/AffineBody/robot_grasp/README.md)
compare against perturbed complete forward runs.

The minimum application model depends on the requested observable. Prescribed
joint motion can represent an ideal actuator without an electric motor,
hydraulic cylinder or powertrain model. Current angle motors are compliant
position servos; integrating a speed command into their target angle supplies
a position reference, not an exactly enforced angular-speed constraint.

| Application | Minimum model for the task | Detail to add only when required |
| --- | --- | --- |
| Arm grasping an object | Links with mass/inertia, joints and a supplied motion sequence; an actuated gripper; a dynamically free object; frictional gripper/object/environment contact | A prismatic joint only if the chosen gripper needs one; IK for Cartesian commands, URDF import, motor/electrical models and effort caps for hardware feasibility |
| Excavator digging soil | Bucket and driven boom/stick/bucket links; plastic MPM soil with appropriate parameters; two-way bucket--soil contact and friction; a fixed base for stationary digging, or a free supported base when machine motion matters | Explicit cylinders and hydraulics for pressure/flow/actuator studies; detailed bucket linkage, tracks or powertrain when those are the observable |
| Wheeled vehicle on soil | Free chassis and wheels with mass/inertia; wheel-axis joints; a rotation drive; plastic MPM soil and two-way wheel--soil contact/friction; steering only for turning | Suspension for ride/load-transfer studies; deformable tires when tire compliance matters; torque limits/powertrain for power-limited mobility |
| Robot walking on soil | Free base, leg/foot geometry and inertias, driven joints, a supplied gait that maintains support/balance, and two-way foot--soil frictional contact | Sensor emulation, adaptive balance control, MPC/RL, actuator detail and effort caps according to the task |

For vehicle mobility and walking, let chassis/base translation follow the
computed forces; prescribing it would remove the soil-dependent slip,
sinkage or loss of support being investigated. A speed-driven wheel can still
slip or spin while the vehicle barely moves. For grasping, let the payload
follow contact forces rather than attaching it to the hand when testing grip.
Rigid wheels and feet suffice for a first soil-interaction model. Detailed
hydraulics, deformable tires, IK, URDF and virtual sensors are not prerequisites
for the supplied-motion tasks above.

Current shared foundations cover joints, angle-reference sequences, contact
and the supported coupled state/control VJPs. The next application evidence
should be a grip/lift test, a driven bucket soil sweep, repeated wheel turns
with a free chassis, and a free-base gait on soil. The existing small derivative
tests do not establish those application outcomes. Add a torque input or
bounded servo when the question includes stalling, motor feasibility or
available traction at a given actuator limit. Prescribed-motion runs instead
answer what soil/contact response that imposed motion requires.

Angle motors are director springs, not ideal torque sources. Angle limits are
soft penalties. Contact switches and angle-wrap crossings are nonsmooth, so
trajectory derivatives are local to the recorded branches; these capabilities
do not establish successful excavation or stable walking.

Implicit AffineBody IPC runs accept
`enable_step_retry`, `step_retry_max_retries`, `step_retry_reduction`, and
`step_retry_minimum_timestep` in `set_solver`. Retry is bounded, restores the
device/host step-start transaction, and catches only solve/line-search
nonconvergence. Standard DEM/LSDEM/LSMPM stepping is explicit and rejects an
enabled retry policy. `diagnostics_snapshot()` is available on every `DEM`
facade; the affine engines additionally report nonlinear, linear, CCD, and
friction state.

### Choosing affine IPC parameters

GeoTaichi's affine IPC geometry inputs are absolute values. Let `L` be a characteristic
contact length, usually a body or scene bounding-box diagonal:

| Input | Units | Practical starting point |
| --- | --- | --- |
| `Dhat` | m | About `1e-3 L`; enlarge only when the surface resolution or intended contact gap requires it. |
| `BarrierStiffness` | problem dependent | Tune with `Dhat` so the loaded equilibrium gap is positive, below `Dhat`, and comfortably above geometry/CCD round-off. |
| `friction_epsv` | m/s | About `1e-3 L/s`; reduce by decades only while measured slip changes materially. |
| `newton_tolerance` | m/s | Controls the unapplied surface correction; check strain and energy when penalty stiffness is high. |
| `friction_tolerance` | m/s | For verification, use `friction_iterations=-1` and tighten until force balance and slip stop changing. For production, one lagged solve is the reference default and 2--4 solves are usually enough. |

Inside the quadratic static-friction branch, the maximum tangential curvature
is proportional to `1 / (friction_epsv * dt)`. A smaller `friction_epsv`
therefore reduces regularized creep but makes the nonlinear system sharper;
it is not an unconditional accuracy knob.

The lagged defaults are `friction_tolerance=1e-7` m/s,
`newton_tolerance=1e-8` m/s, `linear_tolerance=1e-14`
(absolute assembled-system residual), and `linear_relative_tolerance=0`.
Set these through `dem.set_affine_body_parameters(...)`. The fixed linear target
is `max(linear_tolerance, linear_relative_tolerance * initial_residual)`;
setting only `linear_tolerance` selects absolute-only stopping, including when
replacing an earlier relative setting. Supply both keys to use both branches.
Either tolerance may be zero, but not both. Both HashTriplet and COO and supported
adjoints consume these controls. Fully implicit force checks
can require a tighter inner solve; failure never increases a threshold.
Explicit values remain authoritative within that force safeguard.
For BackwardEuler, `newton_tolerance * dt` bounds the unapplied Newton
surface correction. It does not bound the accumulated trajectory error or
the remaining penalty energy. In particular, the orthogonality energy
`V * E / 8 * ||F^T F - I||^2` can be substantial even for a small residual
affine stretch at large `E`. Validate a fixed case tolerance through both
rotation and contact transients. Decreasing the incremental objective in
line search alone does not certify non-increasing physical energy.

Linear residual and correction velocity have different units: small masses,
small time steps, or ill-conditioned affine coordinates can require a tighter
linear solve. Validate case-specific settings by tightening the linear
tolerance and checking the physical correction, rather than increasing only
the Newton iteration cap. The [mass-norm bound](../linear_solver/README.md#matching-linear-and-newton-tolerances)
relates a true linear residual to the surface correction for projected ABD.
The [bunny](../../examples/dem/AffineBody/bunny_pile_wall_release/README.md)
and [cube](../../examples/dem/AffineBody/thousand_cubes_heavy_ball_impact/README.md)
examples document their explicit settings and validation scope. Short checkpoint
evidence does not establish full wall-release or impact acceptance.

Read convergence in layers. The linear solve must converge first; the lagged
Newton test is `c_v * ||delta_x_surface||_inf < newton_tolerance`, with
`c_v = 1 / dt` for BackwardEuler and `gamma / (2 * alpha * beta * dt)` for
the other integration triples. The outer friction test applies the same
correction-velocity measure after rebuilding
the frozen normal force and tangent basis. The line search starts from the CCD
feasible step and halves it until the frozen incremental potential is
non-increasing. ABD and finite-strain MPM--ABD also accept f64 reduction
roundoff only when both the predicted decrease and observed increase fit
`1e-12 * max(abs(E_old), abs(E_trial))`. There is no absolute energy floor;
Newton convergence remains mandatory. The outer friction threshold is mandatory
in convergence mode (`friction_iterations=-1`); a finite lagged count records
its residual and cap status even if the fixed point has not converged.
A healthy step has a negative finite slope, positive accepted
alpha, and modest backtracking. Repeated tiny alpha values indicate a scale,
time-step, stiffness, or linear-solve problem; increasing only the backtracking
cap does not fix it.

The affine diagnostics expose `linear_solver`, `line_search`, Newton, friction,
and CCD values. Static friction itself need not be small: validate it with
small tangential slip and the dynamic balance `external force - contact force -
momentum change / dt`, not with `Ft` approaching zero. Interpret the
parameter meanings and monotone line search with the convergence criteria
described above.

## Runtime and memory

`memory_allocate()` is part of the public lifecycle and must be called after
the scheme and search backend are selected. Capacity settings define Taichi
field sizes and cannot generally be enlarged without rebuilding the solver.
Time integration, contact detection, force assembly, and state updates are
performed in Taichi kernels. Python owns configuration, generator orchestration,
scalar nonlinear control flow, and output callbacks.

## Tests

DEM geometry, neighbor, contact, IPC, affine-body, and LSMPM tests are under
`tests/unit/dem/` and `tests/integration/dem/`.

## DEM facet-wall servos with IPC

For ABD--wall IPC, retain the ordinary DEM `Polygon` wall configuration:
allocate `max_facet_number` and `max_servo_wall_number`, set each wall's
`ControlType`, `TargetStress`, `LimitVelocity` and optional `Alpha`/`Gain`, then
call `dem.servo_switch("StiffnessControl")` or `"GainControl"`. No servo is added
to the ABD bodies.

`IPCWallBoundary` keeps the facet geometry and motion in f64 device fields.
After an accepted IPC step, the physical wall reactions and normal tangent
stiffness feed the existing `ServoWall` force error, gain and velocity limit.
The next wall motion is capped by point--triangle ACCD before the nonlinear
solve. Rejected steps restore wall geometry and leave servo feedback unchanged.
An externally supplied servo area is retained; otherwise the facet areas
initialize it. The controller writes DEM wall forces, stiffness, velocity and
servo pressure data on device, so ordinary wall/servo outputs remain usable.
Host access occurs during setup and explicit diagnostics/output.

These servo boundaries use Polygon/facet walls. Contact damping and trajectory
adjoints through the controller are not supported. The boundary update is
staggered between accepted IPC steps; it is not an additional Newton unknown.

## Explicit BVH updates

For DEM, LSDEM and LSMPM, set `bvh_rebuild_interval` in `memory_allocate`, for
example `{"bvh_rebuild_interval": 100}` alongside the other memory settings.
The value must be a positive integer; the default is `1000`, and `1` rebuilds
at the next search in each new solver step. Within an interval the search refits
current AABBs on device. It rebuilds when the elapsed step count reaches the
interval, even if no neighbor search ran at the exact interval boundary.
Repeated queries in one step refit. The initial search and changed active
particle/wall counts rebuild; static wall batches can otherwise remain cached.
Verlet displacement checks still decide when a new candidate list is needed.
Explicit DEM/LSDEM--MPM and LSMPM coupling reuse the DEM child's tree and interval.

## AffineBody BVH updates

The IPC BVH neighbor rebuilds its topology on device for every new current or
swept candidate query, including queries within a Newton iteration. Each build
recomputes Morton codes, sorts primitives and reduces node bounds. A prepared
swept candidate list can still be reused by line-search trials along the bounded
direction. Candidate completeness and overflow checks are unchanged.
Device-built subtree body labels skip entire branches belonging to the query
body, preserving the existing same-body exclusion before reaching individual
leaves. These labels and the stackless escape links are regenerated after each
topology rebuild; each requires one integer per BVH node.

## AffineBody friction storage

CPU and CUDA keep lagged-friction records and their adjoint backup in device
pages. Contact counts and page activation run on device before parallel writes;
this prevents cold-page activation from losing records. The adjoint backup and
restore also activate their destination pages before copying. The capacity bound
and overflow checks are unchanged; unused vertex–wall combinations do not reserve record
payloads. Other backends retain dense storage. Numerical assembly, frozen
friction history and adjoint restore use the same fields and active counts.

Triangle-mesh lagged friction condenses each contact's primitive weights onto
the affine control points and accumulates its HashTriplet Hessian in one
off-diagonal segment per body pair, including body--wall self-pairs. Repeated
contacts reuse those slots without changing the energy, gradient or Hessian.
COO and LevelSet assembly retain their stencil paths. Capacity overflow remains
an error; this does not limit the number of physical contacts.
