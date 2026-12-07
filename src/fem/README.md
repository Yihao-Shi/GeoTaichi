# Finite Element Method (FEM): Elastic Solids, Cloth, and IPC Contact

`src/fem` is GeoTaichi's total-Lagrangian finite-element module. Its public
workflow follows the rest of the project: configure a solver, add a mesh and
material, define boundary conditions, select solver options, and call `run()`.

Repository-wide rules for
device-resident numerical backends are documented in
[the solver integration contract](../../agent/SOLVER_INTEGRATION_PRINCIPLES.md#5-architecture-scope).

[Theory log and derivations](#fem-theory-log) | [Examples](../../examples/)

Axisymmetric FEM uses per-radian reference volume `R*dA` and boundary area
`R*ds`, matching MPM and IGA. Mass, energy, resultant loads and
reactions are per radian; multiply by `2*pi` for full-revolution totals.
Density, stress, pressure and kinematics retain their ordinary units.
`add_traction` integrates pressure/traction density with `R*ds`; raw nodal
forces must already be per radian. Older full-revolution state/output must
not be mixed into a new per-radian run.

## Example-backed capabilities

- Elastic volume FEM: [implicit cantilever](../../examples/fem/implicit_volume_cantilever/implicit_volume_cantilever.py) and [volume self-contact](../../examples/fem/implicit_volume_self_contact/implicit_volume_self_contact.py).
- Membrane and cloth mechanics: [explicit membrane](../../examples/fem/explicit_membrane/explicit_membrane.py), [cloth bending](../../examples/fem/cloth/newton_cloth_bending/newton_cloth_bending.py), and [cloth IPC contact](../../examples/fem/implicit_cloth_contact/implicit_cloth_contact.py).
- Axisymmetric FEM: [annulus](../../examples/fem/axisymmetric_annulus/axisymmetric_annulus.py).
- Prescribed rest geometry: [two-layer cloth and sphere](../../examples/fem/cloth/implicit_two_layer_cloth_sphere/implicit_two_layer_cloth_sphere.py).
- Frozen one-sided SDF supports: [cloth rollers](../../examples/fem/cloth/newton_cloth_rollers/newton_cloth_rollers.py).
- Coupled FEM contact: see [FEM–MPM](../fempm/README.md) and [FEM–DEM/ABD](../fedem/README.md) for concrete examples.

Classical total-Lagrangian assembly already caches reference gradients and
quadrature weights. FEM--MPM additionally builds a permanent element-pair scatter
map and accumulates material tangents directly into the coupled HashTriplet
matrix. Standalone FEM and non-classical contributions retain their existing
assembly paths. Quadrature and local-node pair loops stay compact instead of
unrolling a separate copy of each material tangent in the generated kernel.

## Solver, element, material, and contact compatibility

`HEX8` does **not** imply explicit integration, and `TET4` does **not** imply
implicit integration. The time integrator and the element are independent for
elastic volume FEM.

| FEM formulation | Time integration | Constitutive support | Plasticity | Contact and coupling limits |
| --- | --- | --- | --- | --- |
| Elastic `TET4` volume | Explicit or implicit | St. Venant--Kirchhoff or compressible Neo-Hookean | No; the incremental plastic assembler does not accept `TET4` | Standalone IPC contact is implicit. Cross-solver contact is documented under [FEDEM](../fedem/README.md). |
| Elastic `HEX8` volume | Explicit or implicit | St. Venant--Kirchhoff or compressible Neo-Hookean | No on this elastic route | Same contact split as elastic `TET4`. |
| Embedded cloth surface | Explicit or implicit | Cloth ARAP or cloth Neo-Hookean, with optional bending/stitch/spring/SDF energies | No | Standalone IPC is implicit; explicit DEM contact and implicit AffineBody IPC are FEDEM routes. |

Constitutive equations remain centralized in the
[shared constitutive-model theory](../physics_model/constitutive_model/README.md).

For explicit 3D Neo-Hookean `TET4`, `fem.set_solver(fbar=True, ...)` enables
nodally averaged F-bar; the default is `False`. The same key can be passed to
`FEDEM.set_solver`. Implicit solvers, other elements and other materials reject
`True`. A non-boolean value is rejected. The Hertz example accepts `--fbar`.
The correction uses neighboring elements, not an ineffective element-only
average of the constant TET4 gradient. Force and energy use the same projected
deformation; output retains physical `F` and uses the effective work-conjugate
Cauchy stress. Physical element Jacobians must remain positive. F-bar does not
remove contact-discretization errors or the explicit elastic-wave timestep bound.

## Package layout

| Path | Responsibility |
| --- | --- |
| `generator/` | Procedural meshes, import, normalization, and preprocessing |
| `elements/` | Classical FEM shape functions and reference operators |
| `cloth/` | Cloth reference operators and device energy/Hessian assembly |
| `engines/` | Explicit/implicit integrators, state fields, sparse matrices, and line search |
| `boundaries/` | Dirichlet and Neumann boundary descriptions and device application |
| `contact/` | Surface extraction, broad phase, Barrier IPC, CCD, and friction |
| `MaterialManager.py` | Material-name and parameter normalization |
| `mainFEM.py` | Public `FEM` facade |

## FEM theory log

### 1. Continuum balance and admissible motion

The body is a finite-deformation continuum with a fixed material reference
configuration. Mass is conserved and admissible maps have positive determinant.
Stress is tension-positive. Initial position, velocity, acceleration and any
material history are specified consistently with constraints and loads.

```math
\boldsymbol F=\partial\boldsymbol x/\partial\boldsymbol X \tag{FEM-2}
```

Here $`\boldsymbol F`$ is deformation gradient, mapping reference line elements to current ones; its determinant $`J>0`$ is the local volume ratio.

```math
\rho_0\ddot{\boldsymbol x}=\operatorname{Div}_0\boldsymbol P+\rho_0\boldsymbol b \tag{FEM-1}
```

Here $`\boldsymbol X`$ is reference coordinate, $`\boldsymbol x(\boldsymbol X,t)`$ current position, $`\rho_0`$ reference mass density, $`\boldsymbol P`$ first Piola stress and $`\boldsymbol b`$ body acceleration. The divergence differentiates reference coordinates.

```math
\boldsymbol u=\overline{\boldsymbol u}\quad\text{on }\Gamma_0^u \tag{FEM-A1}
```

Here $`\boldsymbol u=\boldsymbol x-\boldsymbol X`$ material displacement and $`\overline{\boldsymbol u}`$ prescribed displacement on the essential reference boundary. Admissible test displacement is zero there; unconstrained components remain unknown.

```math
\boldsymbol P\boldsymbol N=\overline{\boldsymbol t}_0\quad\text{on }\Gamma_0^t \tag{FEM-3}
```

Here $`\boldsymbol N`$ is outward reference normal and $`\overline{\boldsymbol t}_0`$ traction per reference area. Position/displacement is prescribed on the essential boundary $`\Gamma_0^u`$; these are distinct boundary data.

Multiply momentum balance by a test displacement that vanishes on the prescribed-position boundary. Integration by parts, followed by the prescribed traction condition, gives the reference weak balance:

```math
\int_{\Omega_0}\rho_0\boldsymbol w\cdot\ddot{\boldsymbol x}\,dV_0+\int_{\Omega_0}\nabla_0\boldsymbol w:\boldsymbol P\,dV_0=\int_{\Omega_0}\rho_0\boldsymbol w\cdot\boldsymbol b\,dV_0+\int_{\Gamma_0^t}\boldsymbol w\cdot\overline{\boldsymbol t}_0\,dA_0 \tag{FEM-4}
```

Here $`\boldsymbol w`$ is an admissible test displacement vanishing on $`\Gamma_0^u`$, $`\Omega_0`$ the reference body and $`dV_0,dA_0`$ reference measures. Multiply the strong momentum equation by $`\boldsymbol w`$, integrate, integrate the Piola divergence by parts and insert the traction condition to obtain this weak form.

A hyperelastic material returns the derivative of stored energy with respect
to the deformation gradient. An incremental plastic material instead returns
its integrated stress, algorithmic tangent and trial history. The
[constitutive equations](../physics_model/constitutive_model/README.md)
specify these closures. A nonassociated update need not possess an energy
whose gradient is its physical force residual.

```math
\Pi=\int_{\Omega_0}\Psi\,dV_0-\int_{\Omega_0}\rho_0\boldsymbol b\cdot\boldsymbol u\,dV_0-\int_{\Gamma_0^t}\overline{\boldsymbol t}_0\cdot\boldsymbol u\,dA_0 \tag{FE-1}
```

Here $`\boldsymbol u`$ displacement and all loads are conservative reference-measure dead loads. Its first variation gives static weak equilibrium; a non-potential material/contact path requires a residual instead.

The potential above applies to conservative loads and an energy-based material. For incremental plasticity, assemble the same weak balance using the integrated physical stress and its algorithmic tangent.

### 2. Reference geometry, interpolation and volume quadrature

Use the same isoparametric basis for reference and current positions. The TET4 and HEX8 bases specify the supported volume approximations; element reference maps must be nonsingular.

Node labels are $`a`$ and integration-point labels are $`q`$ throughout this discretization.

```math
\boldsymbol X_h(\boldsymbol\xi)=\sum_aN_a(\boldsymbol\xi)\boldsymbol X_a \tag{FEM-5}
```

Here $`\boldsymbol\xi`$ is parent-element coordinate, $`N_a`$ a dimensionless shape and $`\boldsymbol X_a`$ reference nodal position. Nondegenerate reference Jacobians are required.

```math
N^{\mathrm{TET4}}=(1-\xi-\eta-\zeta,\xi,\eta,\zeta) \tag{FEM-6}
```

Here the four entries are the tetrahedral barycentric shapes, on $`\xi,\eta,\zeta\geq0`$ with sum at most one. Their reference gradients are constant in a linear tetrahedron.

```math
N_a^{\mathrm{HEX8}}=\tfrac18(1+s_a\xi)(1+t_a\eta)(1+r_a\zeta) \tag{FEM-7}
```

Here $`(s_a,t_a,r_a)\in\{-1,1\}^3`$ are node corner signs and the parent cube is $`[-1,1]^3`$. The usual two-point Gauss rule in each direction evaluates varying geometry and deformation gradients.

```math
\boldsymbol x_h=\sum_aN_a\boldsymbol x_a \tag{FEM-8}
```

Here $`\boldsymbol x_a`$ are current nodal/control positions. Partition of unity ensures rigid translation is exactly represented.

```math
\boldsymbol J_0=\partial\boldsymbol X_h/\partial\boldsymbol\xi \tag{FEM-9}
```

Here $`\boldsymbol J_0`$ is reference parameter-to-material Jacobian; it is distinct from the deformation gradient. Full-dimensional integration requires a consistent positive orientation.

```math
\boldsymbol G_a=\boldsymbol J_0^{-T}\nabla_\xi N_a \tag{FEM-10}
```

Here $`\boldsymbol G_a=\nabla_0N_a`$ is reference basis gradient (inverse length). The inverse-transpose follows directly from the gradient chain rule.

Apply the chain rule to the current map and use partition of unity to obtain the deformation gradient. Its initial value must agree with the chosen stress-free reference state.

```math
\boldsymbol F_q=\boldsymbol I+\sum_a(\boldsymbol x_a-\boldsymbol X_a)\boldsymbol G_{a,q}^{T} \tag{FEM-11}
```

Here $`q`$ labels an integration point, $`\boldsymbol I`$ is identity and $`\boldsymbol X_a`$ denotes its reference coefficient. Substituting the interpolated position into the deformation-gradient definition and using linear completeness gives this displacement form. An initially prestrained configuration must use its independent reference geometry.

```math
\boldsymbol F_0=\sum_a\boldsymbol x_a(0)\boldsymbol G_a^T \tag{FE-2}
```

Here $`\boldsymbol x_a(0)`$ initial current vertices and $`\boldsymbol G_a`$ reference gradients. Prestrained initial geometry can have a nonidentity map; a proper rigid rotation still has zero objective elastic energy.

For a linear tetrahedron the gradient is constant. Form the reference and current edge matrices; substituting the affine element maps into the deformation gradient gives the edge-matrix formula and reference volume:

```math
D_m=[\boldsymbol X_1-\boldsymbol X_0,\boldsymbol X_2-\boldsymbol X_0,\boldsymbol X_3-\boldsymbol X_0] \tag{FE-3}
```

Here $`D_m`$ reference TET4 edge matrix; the current edge matrix $`D_s`$ replaces each reference vertex by its current position.

```math
D_s=[\boldsymbol x_1-\boldsymbol x_0,\boldsymbol x_2-\boldsymbol x_0,\boldsymbol x_3-\boldsymbol x_0] \tag{FEM-A2}
```

Here $`\boldsymbol x_a`$ four current TET4 vertices. Pair this current edge matrix with the independent reference edge matrix (FE-3) in (FE-4); they coincide only in the undeformed configuration.

```math
\boldsymbol F=D_sD_m^{-1} \tag{FE-4}
```

Here $`D_s,D_m`$ current/reference tetrahedral edges. A linear tetrahedron has constant gradients, so this is the element deformation map.

```math
V_0=|\det D_m|/6 \tag{FE-5}
```

Here $`V_0`$ tetrahedron reference volume. The absolute measure does not remove the separate consistent-orientation requirement.

#### Nodal F-bar for nearly incompressible tetrahedra

Let $`e`$ index tetrahedra and $`a`$ their global vertices. Reference element
volume is $`V_e`$, the physical gradient is $`F_e`$, and $`J_e=\det F_e>0`$.
Reference-volume-weighted nodal averaging followed by centroid interpolation
defines the projected volume ratio:

```math
V_a=\sum_{e\ni a}V_e/4,\qquad J_a=\frac{\sum_{e\ni a}V_eJ_e/4}{V_a},\qquad \bar J_e=\frac14\sum_{a\in e}J_a. \tag{FBAR-1}
```

Here $`V_a`$ is the reference nodal volume, $`J_a`$ its current/reference volume
ratio, and $`\bar J_e`$ the projected element ratio. Disconnected bodies share
no vertices, so their averages remain separate. Only the volumetric part of
the deformation is changed:

```math
s_e=(\bar J_e/J_e)^{1/3},\qquad \bar F_e=s_eF_e,\qquad \Pi=\sum_eV_eW(\bar F_e). \tag{FBAR-2}
```

Here $`s_e`$ is dimensionless, $`W`$ is the unchanged Neo-Hookean energy per
reference volume, and $`\Pi`$ is total elastic energy. This is a nodal-volume
F-bar projection, rather than a prescribed nonoverlapping macro-element patch;
see [Pires et al. (2004)](https://doi.org/10.1002/cnm.697) for the nodal-volume
approach and [de Souza Neto et al. (2005)](https://doi.org/10.1002/nme.1187) for
F-bar patches. Differentiating (FBAR-2) must retain the neighboring dependence
of (FBAR-1). Define material first Piola stress and its volumetric contraction:

```math
\bar P_e=\frac{\partial W}{\partial\bar F_e},\qquad t_e=\frac13\bar P_e:\bar F_e,\qquad g_a=\sum_{e\ni a}\frac{V_et_e}{4\bar J_e}. \tag{FBAR-3}
```

Here $`\bar P_e`$ and $`t_e`$ have stress units and $`g_a`$ has energy units.
The local scale derivative gives $`s_e\bar P_e-t_eF_e^{-T}`$; differentiating
the projected ratio adds the neighboring term. Combining both gives:

```math
P_e^{\mathrm{eff}}=s_e\bar P_e+\left(\frac{J_e}{4}\sum_{a\in e}\frac{g_a}{V_a}-t_e\right)F_e^{-T}. \tag{FBAR-4}
```

Here $`P_e^{\mathrm{eff}}=V_e^{-1}\partial\Pi/\partial F_e`$ is work-conjugate
to the physical gradient. Substituting its variation into reference virtual
work gives the assembled internal force and effective output stress:

```math
f_a^{\mathrm{int}}=\sum_{e\ni a}V_eP_e^{\mathrm{eff}}\nabla_XN_{a,e},\qquad \sigma_e^{\mathrm{eff}}=J_e^{-1}P_e^{\mathrm{eff}}F_e^T. \tag{FBAR-5}
```

Here $`f_a^{\mathrm{int}}`$ is the positive energy gradient subtracted in the
explicit force balance; $`\sigma_e^{\mathrm{eff}}`$ is tension-positive Cauchy
stress. Evaluation proceeds in three device passes: gather physical gradients
and current nodal volumes; compute modified material response and scatter
$`g_a`$; assemble the complete force from (FBAR-4)–(FBAR-5). All scratch fields
are reset on each evaluation, including diagnostics. Physical gradients remain
the geometry/recorder state. No implicit tangent is provided for this branch.

Map quadrature to the reference volume. Substituting the discrete map into the stored energy and differentiating once and twice gives internal force and material stiffness:

```math
W_q=w_q\det\boldsymbol J_{0,q} \tag{FEM-12}
```

Here $`w_q`$ is parent Gauss weight and $`W_q`$ reference volume weight. Integrals below are sums over quadrature points of all elements, with shared global indices assembled additively.

```math
U_h=\sum_qW_q\Psi(\boldsymbol F_q) \tag{FEM-13}
```

Here $`\Psi`$ is stored energy per reference volume and $`U_h`$ discrete elastic energy. This expression applies to potential materials; plastic state integration additionally depends on accepted history.

```math
\boldsymbol f_a^{int}=\sum_qW_q\boldsymbol P_q\boldsymbol G_{a,q} \tag{FEM-14}
```

Here $`\boldsymbol f_a^{int}`$ is the energy-gradient convention for internal force, placed on the left of momentum balance. Insert the basis expansion of the test displacement into the weak form and apply quadrature to obtain this expression.

```math
(K_{ab})_{ik}=\sum_qW_q\mathbb A_{iJkL,q}G_{aJ,q}G_{bL,q} \tag{FEM-15}
```

Here $`\mathbb A=\partial\boldsymbol P/\partial\boldsymbol F`$ is the material/algorithmic tangent, $`i,k`$ spatial components and $`J,L`$ reference components summed over. Differentiating internal force through the discrete deformation map yields this tangent block.

Using the same test and trial basis in the acceleration term gives consistent mass. Row summation supplies the diagonal mass used by explicit integration:

```math
M_{ab}=\sum_q\rho_{0,q}W_qN_{a,q}N_{b,q} \tag{FEM-16}
```

Here $`M_{ab}`$ is consistent scalar mass, acting on each spatial component. This follows from the acceleration term of the weak form; its row sum defines lumped nodal/control mass $`m_a`$.

```math
m_a=\sum_bM_{ab} \tag{FE-6}
```

Here $`m_a`$ row-sum lumped nodal mass. Partition of unity reduces it to the integral of reference density times the node’s shape function.

### 3. Cloth, support and geometric contact contributions

A cloth membrane uses a two-dimensional material tangent map embedded in three dimensions; reference area times thickness weights its membrane energy. Bending is a separate hinge model. The quadratic model fixes its reference coefficients, while the dihedral model differentiates the current hinge angle.

```math
D_b=k_bh^3/[24(1-\nu_b^2)] \tag{FEM-17}
```

Here $`k_b`$ is bending modulus, $`h`$ thickness and $`\nu_b`$ bending Poisson parameter. $`D_b`$ is the coefficient used by the implemented hinge laws.

```math
K_{ij}^{b}=\frac{3D_b}{2(A_0+A_1)}c_ic_j \tag{FEM-18}
```

Here $`A_0,A_1`$ are reference areas of adjacent triangles and $`c_i`$ the four cotangent hinge coefficients, whose sum is zero. This constant matrix defines the quadratic hinge approximation.

```math
U_b^{quad}=\tfrac12\sum_{ij}K_{ij}^b\boldsymbol x_i\cdot\boldsymbol x_j \tag{FEM-19}
```

Here $`\boldsymbol x_i`$ are the four hinge vertices. Differentiating once and twice gives its nodal force and constant tangent; the zero coefficient sum makes the energy translation-invariant.

```math
U_b^{dih}=D_b\frac{\ell}{\bar h}(\theta-\theta_0)^2 \tag{FEM-20}
```

Here $`\ell`$ is reference shared-edge length, $`\bar h=(A_0+A_1)/(3\ell)`$ dual height and $`\theta,\theta_0`$ current/rest signed dihedral angles. The exact Hessian retains the angle second derivative; Gauss–Newton drops that geometric term.

Holding the reference hinge scale fixed, differentiate the dihedral energy. The second derivative contains both the outer-product term and the angle-curvature term:

```math
\nabla U_b=2D_b(\ell/\bar h)(\theta-\theta_0)\nabla\theta \tag{CLOTH-1}
```

Here $`U_b`$ dihedral bending energy, $`D_b`$ bending coefficient, $`\ell,\bar h`$ reference edge length/dual height and $`\theta,\theta_0`$ current/rest angles. Differentiate the squared-angle energy to obtain this gradient.

```math
\nabla^2U_b=2D_b(\ell/\bar h)[\nabla\theta\nabla\theta^T+(\theta-\theta_0)\nabla^2\theta] \tag{CLOTH-2}
```

Here derivatives act on the four hinge vertices. The first term is Gauss–Newton; the second is exact angle curvature. Keeping only the first gives a different search Hessian.

Stitches and targets add quadratic positional energies. A smooth one-sided SDF support adds an active-region energy whose spatial derivative follows by the chain rule:

```math
U_{stitch}=\tfrac12 kA_x\|\boldsymbol x-(1-r)\boldsymbol y_0-r\boldsymbol y_1\|^2 \tag{FEM-21}
```

Here $`\boldsymbol x`$ is a stitched vertex, $`\boldsymbol y_0,\boldsymbol y_1`$ an attachment segment, $`r\in[0,1]`$ its fixed coordinate, $`A_x`$ nodal reference area and $`k`$ attachment coefficient.

```math
U_{target}=\tfrac12k\|\boldsymbol x-\boldsymbol t\|^2 \tag{FEM-22}
```

Here $`\boldsymbol t`$ is a prescribed target position and $`k`$ target-spring stiffness. Differentiate the selected energy rather than imposing a second independent force rule.

```math
U_{sdf}=\begin{cases}-kA_x\widehat d\,(d/\widehat d-1)^3/6,&d\leq\widehat d,\\0,&d>\widehat d,\end{cases} \tag{FEM-23}
```

Here $`d=(\boldsymbol x-\boldsymbol t)\cdot\boldsymbol n`$ is oriented planar support distance, $`\boldsymbol n`$ prescribed unit normal and $`\widehat d>0`$ activation distance. This one-sided support is distinct from collision-infinite IPC.

```math
\nabla_xU_{sdf}=-\tfrac12kA_x(d/\widehat d-1)^2\boldsymbol n\quad(d\leq\widehat d) \tag{CLOTH-3}
```

Here the planar support distance, coefficient and measure are those of (FEM-23). The physical force is the opposite gradient, and both vanish outside activation.

For mesh contact, first construct point–triangle or edge–edge closest-feature vectors and the corresponding relative velocity. The [shared contact laws](../physics_model/contact_model/README.md#incremental-potential-contact) supply barrier and friction derivatives, and [collision detection](../contact_detection/README.md) supplies feasible motion bounds.

```math
\boldsymbol r_{PT}=\boldsymbol x_0-\sum_{a=0}^2\beta_a\boldsymbol x_{a+1} \tag{FC-1}
```

Here $`\beta_a`$ closest triangle barycentric coordinates, nonnegative with sum one. This defines signed stencil weights $`(1,-\beta_0,-\beta_1,-\beta_2)`$.

```math
\boldsymbol r_{EE}=(1-s)\boldsymbol x_0+s\boldsymbol x_1-(1-t)\boldsymbol x_2-t\boldsymbol x_3 \tag{FC-2}
```

Here $`s,t\in[0,1]`$ closest edge parameters, giving weights $`(1-s,s,-(1-t),-t)`$. Distances and normals use the relative vector norm and its nonzero normalized direction.

```math
\boldsymbol v_{rel}=\sum_iw_i\boldsymbol v_i \tag{FC-3}
```

Here $`w_i`$ the corresponding signed closest-feature weights and $`\boldsymbol v_i`$ endpoint velocities. The same weights enter friction relative motion and force distribution.

Near-parallel edge pairs require a smooth cross-product mollifier. Define its reference threshold before forming the piecewise weight:

```math
e=\|\boldsymbol e_a\times\boldsymbol e_b\|^2 \tag{FC-4}
```

Here $`\boldsymbol e_a,\boldsymbol e_b`$ current edge vectors. Their cross-product squared is the edge-parallelism measure.

```math
\varepsilon_x=10^{-3}\|\boldsymbol e_a^0\|^2\|\boldsymbol e_b^0\|^2 \tag{FC-5}
```

Here superscript zero denotes reference edges. The threshold has length-to-the-fourth units, matching the parallelism measure.

```math
m_{EE}(e)=\begin{cases}(e/\varepsilon_x)(2-e/\varepsilon_x),&0\leq e<\varepsilon_x,\\1,&e\geq\varepsilon_x,\end{cases} \tag{FC-6}
```

Here $`m_{EE}`$ smooth mollifier suppressing nearly parallel edge barriers. It multiplies the scalar barrier energy, not just its force.

Multiplying barrier energy by this weight requires the full product rule in both derivatives. Omitting its derivatives would change the force and mixed tangent:

```math
\nabla(mb)=m\nabla b+b\nabla m \tag{FC-7}
```

Here $`m=m_{EE}`$ and $`b`$ the geometric barrier potential. The product rule requires both geometric derivatives.

```math
\nabla^2(mb)=m\nabla^2b+b\nabla^2m+\nabla m\nabla b^T+\nabla b\nabla m^T \tag{FC-8}
```

Here every derivative acts on the full edge stencil. Differentiating the preceding gradient gives all four terms; omitting mixed terms is not the exact mollified tangent.

A lagged friction frame remains fixed during an inner solve and is refreshed only by the owning outer iteration.

<a id="time-discretization-and-nonlinear-solve"></a>

### 4. Time integration and constrained equilibrium

Collecting the weak acceleration, bulk and interface terms yields the semidiscrete momentum equation. Prescribed components are eliminated or applied consistently before solving free components:

```math
\boldsymbol M\ddot{\boldsymbol x}+\boldsymbol f^{int}+\boldsymbol f^c=\boldsymbol f^{ext} \tag{FEM-24}
```

Here $`\boldsymbol M`$ is assembled mass, $`\boldsymbol f^c`$ contact energy-gradient/resistance contribution and $`\boldsymbol f^{ext}`$ body and boundary loads. Static balance removes the inertia term, not the material or contact terms.

For explicit integration, evaluate the accepted-state force imbalance with lumped mass and the selected damping. Contact contributes to that same imbalance. Advance velocity first and then position; the largest active bulk/contact frequency limits the time step:

```math
\boldsymbol a_n=M_L^{-1}(\boldsymbol f_n^{ext}-\boldsymbol f_n^{int}-\zeta M_L\boldsymbol v_n) \tag{FETIME-1}
```

Here $`M_L`$ lumped mass and $`\zeta`$ mass-proportional damping rate. Contact force enters the same force imbalance with its stated sign.

```math
\boldsymbol v^{n+1}=\boldsymbol v^n+\Delta t\,\boldsymbol a^n \tag{FEM-25}
```

Here $`\Delta t`$ is the physical step and $`\boldsymbol a^n`$ the lumped-mass force acceleration. Selected damping modifies this force/velocity stage; constrained components use prescribed data.

```math
\boldsymbol x^{n+1}=\boldsymbol x^n+\Delta t\boldsymbol v^{n+1} \tag{FEM-26}
```

Here superscripts are physical time levels. This is the symplectic explicit position update; its stability still depends on element size, wave speed and contact stiffness.

```math
\Delta t\lesssim2/\omega_{max} \tag{FETIME-3}
```

Here $`\omega_{max}`$ largest represented undamped linearized natural frequency. This explicit linear stability bound does not establish stability of arbitrary nonlinear impacts.

For implicit integration, the accepted acceleration defines the Newmark predictor. Solving its kinematic relation for endpoint acceleration and velocity eliminates both from the unknown vector:

```math
\widetilde{\boldsymbol x}=\boldsymbol x^n+\Delta t\boldsymbol v^n+\alpha(1-2\beta)\Delta t^2\boldsymbol a^n \tag{FEM-27}
```

Here $`\alpha,\beta,\gamma`$ are the implemented three Newmark coefficients, with positive $`\alpha\beta`$. The conventional average-acceleration choice is $`(0.5,0.25,0.5)`$.

```math
\boldsymbol a^{n+1}=(\boldsymbol x^{n+1}-\widetilde{\boldsymbol x})/(2\alpha\beta\Delta t^2) \tag{FEM-28}
```

Here $`\widetilde{\boldsymbol x}`$ is the predictor and $`\boldsymbol x^{n+1}`$ the nonlinear position unknown. This relation converts the discrete acceleration term into a position residual.

```math
\boldsymbol v^{n+1}=\boldsymbol v^n+\Delta t[(1-\gamma)\boldsymbol a^n+\gamma\boldsymbol a^{n+1}] \tag{FEM-29}
```

Here $`\gamma`$ weights endpoint acceleration. Its derivative with respect to endpoint position is required when damping/friction depends on endpoint velocity.

Insert endpoint acceleration into momentum balance to obtain the displacement residual. Differentiating inertia and mass-proportional damping gives the effective tangent; other load/contact derivatives are included when active:

```math
\boldsymbol r=\frac{\boldsymbol M(\boldsymbol x-\widetilde{\boldsymbol x})}{2\alpha\beta\Delta t^2}+\boldsymbol f^{int}(\boldsymbol x)+\boldsymbol f^c(\boldsymbol x)-\boldsymbol f^{ext} \tag{FEM-30}
```

Here $`\boldsymbol r`$ is physical force residual. Substitute the Newmark acceleration into the semidiscrete momentum equation to obtain it. For conservative loads and potential materials it is the gradient of the corresponding incremental potential.

With mass-proportional damping enabled, add its endpoint resistance to (FEM-30):

```math
\boldsymbol r_\zeta=\boldsymbol r+\zeta\boldsymbol M\boldsymbol v^{n+1} \tag{FEM-D1}
```

Here $`\boldsymbol r_\zeta`$ is the damped physical residual and $`\zeta`$ the damping rate from (FETIME-1). The reference mass and accepted predictor stay fixed during Newton iteration.

Differentiate (FEM-28), then insert that derivative into (FEM-29):

```math
\frac{\partial\boldsymbol a^{n+1}}{\partial\boldsymbol x^{n+1}}=\frac{\boldsymbol I}{2\alpha\beta\Delta t^2} \tag{FEM-D2}
```

Here $`\boldsymbol I`$ is the identity on free mechanical components; prescribed components are eliminated. All accepted-state terms in the predictor have zero trial derivative.

```math
\frac{\partial\boldsymbol v^{n+1}}{\partial\boldsymbol x^{n+1}}=\frac{\gamma\boldsymbol I}{2\alpha\beta\Delta t} \tag{FEM-D3}
```

Here $`\gamma\Delta t`$ multiplies the acceleration derivative. Multiplying (FEM-D2) by mass and this derivative by $`\zeta\boldsymbol M`$, then adding the internal/contact position tangent, gives (FETIME-2).

```math
K_{eff}=K+\left[\frac{1}{2\alpha\beta\Delta t^2}+\frac{\zeta\gamma}{2\alpha\beta\Delta t}\right]M \tag{FETIME-2}
```

Here $`K`$ internal/contact position tangent, $`M`$ mass and $`\alpha,\beta,\gamma`$ Newmark coefficients. Substitute endpoint acceleration/velocity into the damped residual and differentiate with respect to endpoint position.

```math
\boldsymbol K\Delta\boldsymbol x=-\boldsymbol r \tag{FEM-31}
```

Here $`\boldsymbol K=\partial\boldsymbol r/\partial\boldsymbol x`$ includes inertia, material, contact and any velocity-dependent resistance. Trial material history is computed from the accepted state, not repeatedly accumulated during Newton iterations.

```math
\boldsymbol x^{k+1}=\boldsymbol x^k+\eta\Delta\boldsymbol x \tag{FEM-32}
```

Here $`k`$ is nonlinear iteration and $`0<\eta\leq1`$ is restricted by collision/material feasibility and the selected line-search merit. Non-potential constitutive laws require force-residual convergence in addition to a small correction.

For an energy-based residual, a feasible Newton trial can be accepted by the sufficient-decrease condition below. A nonconservative or nonassociated residual instead requires its physical force merit; material and collision feasibility remain necessary in either case.

```math
\Pi(\boldsymbol x+\eta\boldsymbol p)\leq\Pi(\boldsymbol x)+c\eta\nabla\Pi(\boldsymbol x)\cdot\boldsymbol p\quad(0<c<1) \tag{FETIME-4}
```

Here $`\boldsymbol p`$ Newton direction and $`\eta`$ feasible line-search fraction. The conservative incremental potential includes inertia and selected potential contact; a non-potential update instead requires its residual merit.

### Computational sequence and equation correspondence

| Stage / actual operation | Read and evaluate | Write and next consumer |
| --- | --- | --- |
| 1. Reference cache | Element connectivity and reference nodes give (FEM-5)–(FEM-12); a TET4 can use (FE-3), (FEM-A2), (FE-4). `_assemble_lumped_mass` integrates (FEM-16), (FE-6). | Reference gradients, quadrature weights and mass, reused by bulk assembly. Initial velocity/acceleration must satisfy constraints and the weak balance (FEM-4). |
| 2. Begin an explicit step | `prepare_explicit_step` loads current boundary/load data. `resolve_soft_particle_contact_step(advance_history=True)` evaluates contact from current positions/velocities; `advance_constitutive_state` integrates the local material increment. | Contact force and material state for this force evaluation. History advances once; it is not advanced by later diagnostic reevaluation. |
| 3. Explicit force and motion | `assemble_explicit_internal_force` evaluates (FEM-11), constitutive stress and (FEM-14), with active cloth/support terms (FEM-17)–(FEM-23), (CLOTH-1)–(CLOTH-3). `state.explicit_update` uses lumped mass and (FETIME-1), then (FEM-25)–(FEM-26). | New velocity/position; prescribe endpoint boundary motion and check the new Jacobian. Contact enters the same force imbalance. |
| 4. Explicit endpoint diagnostics | Reassemble loads/contact/internal force at the new position with contact history advancement disabled. | Endpoint reactions and energies; this diagnostic pass does not repeat the physical constitutive/history increment. |
| 5. Begin an implicit step | `_substep_once` saves accepted state, sets boundary/load data and calls `state.build_newmark_prediction` using (FEM-27). Contact establishes the attempted-step reference and lagged frame. | Predictor and accepted history remain fixed during Newton; trial position is the unknown. |
| 6. Implicit trial assembly | `_assemble_internal_device` evaluates current deformation, trial material response, force (FEM-14) and tangent (FEM-15). Contact adds full (FC-1)–(FC-8) geometry derivatives and selected friction. `assemble_implicit_residual` adds inertia/damping (FEM-30), (FETIME-2). | One constrained physical residual and search matrix at the same trial. Projection changes the search tangent, not the force used for convergence. |
| 7. Inner solve and outer refresh | Solve (FEM-31), restrict the trial by material/CCD bounds, evaluate (FEM-32) with a rebuilt residual and the appropriate energy/force merit. After inner equilibrium, `solve_lagged_friction_fixed_point` refreshes the frame and probes the resulting unapplied correction. | Continue Newton or friction iteration unless both force and represented motion pass. Failed trials do not commit plastic/contact history. |
| 8. Accept or restore | `state.finalize_newmark` evaluates (FEM-28)–(FEM-29); finalize constitutive state and endpoint equilibrium only after convergence. | Accepted motion/history and recorder data. A failed attempted step restores its saved state before any smaller-step retry. |

Cloth terms enter stage 3 or 6 through the same assembly: the quadratic hinge
uses (FEM-18)–(FEM-19); the dihedral hinge evaluates angle then its gradient and
Hessian (FEM-20), (CLOTH-1)–(CLOTH-2). The SDF support differentiates its current
gap in (FEM-23), (CLOTH-3). These are force contributions, not separate time
integrators. Explicit stability combines bulk and active contact scales
(FETIME-3).

## Mesh construction and basic volume example

Procedural constructors are available for boxes, rectangles, circles, and
cylinders. A file can be passed directly instead:

```python
import geotaichi as gt
from src.fem import DirichletBoundary

gt.init(arch="gpu", default_fp="float64", log=False)

fem = gt.FEM(log=False)
fem.set_configuration(dimension=3, solver_type="Implicit")
mesh = fem.add_mesh({
    "Geometry": "Box",
    "Size": (2.0, 1.0, 0.5),
    "Divisions": (8, 4, 2),
    "ElementType": "HEX8",
})
fem.add_material(
    "NeoHookean",
    young_modulus=2.0e6,
    poisson_ratio=0.3,
    density=1000.0,
)
fem.add_boundary_condition(
    dirichlet=DirichletBoundary().add(mesh.node_sets["xmin"], "all", 0.0)
)
fem.set_solver(
    quasi_static=True,
    step=10,
    line_search=True,
    project_pd=True,
    assemble_type="HashTriplet",
    linear_solver="PCG",
)
result = fem.run()
```

## Cloth example and one-sided supports

```python
cloth = gt.FEM(log=False)
cloth.set_configuration(dimension=3, solver_type="Implicit")
mesh = cloth.add_mesh(
    geometry="rectangle", size=(1.0, 1.0), divisions=(32, 32)
)
cloth.add_material(
    "ClothARAP",
    stretch_stiffness=5.0e4,
    compression_stiffness=8.0e4,
    density=1000.0,
    thickness=1.0e-3,
    bending_stiffness=2.0e8,
    bending_poisson_ratio=0.3,
    bending_model="Dihedral",
)
cloth.add_stitch([[12, 20, 21]], stiffness=2.0e5, ratios=[0.35])
cloth.add_spring(
    nodes=[4, 5],
    targets=[[0.0, 1.0, 0.0], [0.1, 1.0, 0.0]],
    stiffness=1.0e4,
)
cloth.add_sdf(
    nodes=[30, 31],
    targets=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
    normals=[[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]],
    stiffness=5.0e4,
    dhat=2.0e-2,
)
cloth.set_solver(
    dt=2.0e-3,
    step=100,
    line_search=True,
    project_pd=True,
    assemble_type="COO",
    linear_solver="PCG",
)
result = cloth.run()
```

Implicit FEM accepts `enable_step_retry` (default `False`),
`step_retry_max_retries` (default `2`), `step_retry_reduction` (default
`0.5`), and `step_retry_minimum_timestep` (default `0`). A failed Newton,
linear solve, or line search restores nodal state before a bounded reduced-dt
retry. Explicit FEM rejects the option. Barrier IPC is transactional and
supported. `diagnostics_snapshot()` reports common progress
for both solver families and detailed nonlinear/contact state for implicit FEM.

The bending model may be `"Quadratic"`, `"Dihedral"`, or `"None"` and can
also be overridden with `set_bending_model()`. Dihedral angle gradients and
Hessians are analytic Taichi functions. `project_bending_pd=True` uses the
positive-semidefinite Gauss--Newton angle-gradient block directly, avoiding a
device eigendecomposition of the full `12 x 12` hinge Hessian; set it to
`False` for the exact tangent. Stitch, spring, and SDF energies also provide
analytic device Hessians.

`add_sdf(..., sdf=shape)` samples an existing GeoTaichi SDF during
preprocessing. The sampled targets and normals are frozen device fields. They
are not automatically resampled for an animated SDF.

## Rest shape

`rest_shape` is an optional per-node material reference configuration with
the same shape as `mesh.points`. When omitted, it is copied from the initial
current coordinates, giving an undeformed initial state. When supplied, it
is used to compute reference Jacobians, gradients, integration weights,
mass, bending data, and the initial deformation gradient while the current
coordinates remain unchanged.

```python
mesh = fem.create_mesh(
    "box",
    size=(1.0, 1.0, 1.0),
    divisions=(4, 4, 4),
    element_type="TET4",
)
rest = mesh.points.copy()
rest[:, 0] *= 0.8
fem.add_mesh(mesh, rest_shape=rest)
```

## Sparse assembly and linear solvers

- `assemble_type="COO"` stores scalar coordinate triplets.
- `assemble_type="HashTriplet"` assembles device-side block triplets through
  the shared hash sparse infrastructure.
- `linear_solver="PCG"` requires `project_pd=True`.
- `linear_solver="BiCGSTAB"` supports unprojected indefinite Newton tangents.
- FEM--MPM with nonassociated DP automatically uses a nonsymmetric coupled
  BiCGSTAB system; classical FEM fixed-slot assembly stores both block triangles
  on that route. Standalone FEM defaults are unchanged.
- `linear_solver="Scipy"` is the only supported host linear-solve boundary;
  it does not enable a NumPy FEM backend.

All forces, energies, residuals, time integration, element Hessians, contact
searches, and default Krylov solves remain in Taichi fields and kernels.
Python is used for configuration, topology preprocessing, scalar nonlinear
control flow, and explicit output adapters.

Implicit finalization reuses the internal-force field assembled for the last
accepted Newton state when recovering equilibrium and reactions; it does not
rebuild unchanged contact or element state solely for reporting.

## Contact

```python
fem.add_contact(
    "BarrierIPC",                 # strict barrier IPC
    self_contact=True,
    broad_phase="BVH",          # or "LinkedCell"
    planes=[{"point": (0, 0, 0), "normal": (0, 0, 1)}],
    dhat=2.0e-2,
    dmin=2.0e-3,
    kappa=5.0e4,
    friction_coefficient=0.3,
    epsv=1.0e-3,
    friction_iterations=-1,       # iterate until the refreshed system converges
    friction_tolerance=1.0e-7,    # unapplied correction / dt
    friction_max_iterations=50,   # safety cap
    ccd_safety=0.9,
    project_pd=True,
    point_triangle_coordination_number=32,
    edge_edge_coordination_number=128,
)
```

Positive `friction_iterations` retain fixed-count lagging.  Use `-1` when the
step must be certified: after every complete Newton solve FEM refreshes the
lagged frames and normal forces, solves the updated linear system once without
applying that correction, and accepts only when its infinity norm divided by
`dt` is below `friction_tolerance`. Inner Newton and outer probes both use
physical nodal displacement, and the first force reference persists across the
attempted step's friction refreshes. A small nonzero force does not bypass the
updated correction probe.

The assembler allocates separate global PT and EE pair buffers. Each capacity
is the selected surface triangle count times its coordination number, rounded
up with a minimum of one slot. Set `contact_coordination_number` for both kinds
or set `point_triangle_coordination_number` and `edge_edge_coordination_number`
individually. Their defaults are 32 and 128. Capacity overflow reports which
coordination number to increase.

Multiple disconnected FEM bodies may be stored in one compatible mesh block.
Pass one `cell_body_ids` value per cell, or let connected components define
body IDs, then assign independent IPC parameters to unordered body pairs:

```python
fem.add_contact("BarrierIPC", self_contact=False, broad_phase="LinkedCell")
fem.add_contact_property(0, 1, dhat=2.0e-2, kappa=5.0e4,
                         friction_coefficient=0.2)
fem.add_contact_property(1, 2, dhat=1.0e-2, kappa=2.0e5,
                         friction_coefficient=0.5)
```

When pair properties are present, only the listed pairs are active; global
plane parameters remain available. Pair-specific contact uses the same IPC
barrier law.

FEM contact uses collision culling rather than treating the spatial query as
the final contact set. First, the selected `broad_phase` backend produces
conservative PT/EE AABB overlaps. The common Taichi culling layer then removes
topological neighborhoods, evaluates exact PT/EE distances for the current
Newton configuration, and compacts active stencils with prefix sums. Shared
mesh topology is rejected by both spatial backends before this common layer.

For IPC line search, collision culling is rebuilt from the swept `x -> x+p`
AABBs on every CCD query. Conservative PT/EE CCD computes the admissible step
and compacts only stencils that can limit it. No Verlet multiplier is used.
The dynamic linked-cell backend performs count, prefix sum, and compact fill
without fixed per-cell primitive capacities; its EE boxes split the pairwise
search radius equally between the two edges. The BVH backend rebuilds its Morton-sorted topology on device through the shared
LBVH for every current or swept candidate query, with synchronized depth layers
for bounds reduction. This policy also applies to the coupled users of this
backend. No CPU tree construction is used. Thus `broad_phase="LinkedCell"` and `"BVH"` select only the spatial
backend; distance/CCD pruning and exclusions have identical semantics.

## Output and tests

Results can include displacement, velocity, acceleration, reactions, stress,
strain energy, and contact history. The main examples are under
`examples/fem/`. Unit and integration coverage is under `tests/unit/fem/` and
`tests/integration/fem/`.
The [F-bar checks](../../tests/unit/fem/test_fbar.py) cover the projected energy
gradient, rigid-motion invariance, affine consistency, geometry failures and
the public switch. Coupled restart coverage is in
[`test_explicit_surface_coupling.py`](../../tests/integration/fedem/test_explicit_surface_coupling.py).

### IPC against DEM Polygon/facet servo walls

Configure the walls and `ServoWall` objects on a DEM instance, then bind that
instance when configuring implicit FEM contact:

```python
fem.add_contact("BarrierIPC", dem_walls=dem, self_contact=False,
                dhat=0.012, kappa=4e4, friction_coefficient=0.25)
```

The FEM nodes interact with the finite DEM triangles through device IPC force,
Hessian, friction and ACCD assembly. `HashTriplet`/`PCG` keeps the solve on the
device. FEM reactions feed the DEM wall servo, and failed step retries restore
the wall geometry. Only ordinary BarrierIPC is supported; the former SemiIPC
model and its penalty/multiplier parameters have been removed.

For FEM--ABD coupling, existing DEM facet servos automatically add FEM--wall
IPC using the coupling's default contact parameters. An explicit
`fem.add_contact(..., dem_walls=dem)` sets the FEM--wall parameters separately.
FEM and ABD reactions sum on the same wall boundary. ABD bodies receive no
new servo mechanism. Host downloads of ABD state occur at output frames,
rather than every coupled step.

### Incremental-material linear softening

The shared `LinearSoft()` law is controlled solely by peak/residual strengths
and plastic-strain endpoints. `SoftenParameter` is no longer normalized or
consumed. To preserve a previously clipped scale `eta >= 1`, replace the end
strain with `start + (old_end - start) / eta`; see the
[shared constitutive documentation](../physics_model/constitutive_model/README.md#bounded-linear-softening).
