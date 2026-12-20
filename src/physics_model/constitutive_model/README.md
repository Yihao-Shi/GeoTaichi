# Constitutive Theory for Hyperelasticity, Cloth, Plasticity, and Granular Materials

`src/physics_model/constitutive_model` owns constitutive equations shared by
GeoTaichi solvers. Solver READMEs document discretization and
time integration, then link here instead of duplicating material laws.

## Model families

- Finite-strain hyperelasticity: St. Venant--Kirchhoff, Neo-Hookean, Hencky,
  Mooney--Rivlin, Gent, hydrogel, and surface-cloth responses.
- Multiplicative finite-strain plasticity: associated or nonassociated Drucker--Prager,
  von Mises with optional isotropic hardening, and Modified Cam--Clay.
- Infinitesimal and rate-form solids: linear elasticity, J2, Mohr--Coulomb,
  Drucker--Prager, Modified Cam--Clay, NorSand, SANISAND, granular and
  softening models.
- Rate-dependent fluids: Newtonian and Bingham responses.

The existing finite-strain `DruckerPrager.py` also owns
`initialize_mixed_from_kwargs`, `solve_mixed_sliding` and
`integrate_mixed_stress` for [mixed MPM](../../mpm/README.md#mixed-finite-strain-mpm-newton-q1p0-path).
This is a Cauchy stress/plastic-rate perfect DP law in Newton's DB16 coordinates,
with physical `Cohesion` (Pa), `FrictionAngle` and `DilationAngle` (degrees).
The cone coefficients and fit choices reuse the standard DP conversion; its
cohesive tensile apex is retained rather than imposing Newton's default
zero-pressure cutoff. There is no compressive cap, viscosity or hardening.
Its anisotropic local metric is supplied by the solver;
it does not call the existing multiplicative return mapping.
Shared `MaterialKernel.tensor_to_db16` / `db16_to_tensor` preserve half tensor
contractions and use spherical/deviatoric coordinates, unlike ordinary Voigt.

## Measures, local balance and assumptions

A constitutive law closes the continuum balance; it does not choose spatial
shape functions or a global timestep. Each quadrature point receives a local
deformation/strain increment and its accepted history. Stress is tension-positive
unless a compression-positive invariant is explicitly defined. Three-dimensional
plane-strain/axisymmetric embeddings must be supplied before a 3D law is evaluated.
All stored energies below are densities per stated reference volume or area.

```math
\boldsymbol F=\partial\boldsymbol x/\partial\boldsymbol X \tag{MAT-1}
```

Here $`\boldsymbol x,\boldsymbol X`$ are current/reference coordinates and $`\boldsymbol F`$ total deformation gradient. Its determinant $`J>0`$ is the admissible volume ratio.

```math
\boldsymbol\sigma=J^{-1}\boldsymbol P\boldsymbol F^T \tag{MAT-2}
```

Here $`\boldsymbol\sigma`$ is Cauchy stress and $`\boldsymbol P`$ first Piola stress. This push-forward preserves current/reference virtual work; their area measures are different.

A hyperelastic closure is specified by one density in one reference measure. Its first and second derivatives supply stress and tangent; plastic updates below replace this simple density derivative by a differentiated local return map.

```math
\boldsymbol P=\partial\Psi/\partial\boldsymbol F \tag{MAT-3}
```

Here $`\Psi`$ is hyperelastic energy per reference volume. The derivative must be evaluated with all history/predictor quantities held according to the selected local material contract.

```math
\mathbb A=\partial\boldsymbol P/\partial\boldsymbol F \tag{MAT-4}
```

Here $`\mathbb A`$ is the consistent first-Piola tangent. For a pure hyperelastic energy it is the second derivative of $`\Psi`$; a plastic algorithm requires differentiation through its return map.

For isotropic elastic laws, convert the calibrated Young modulus and Poisson ratio once. These moduli then enter the energy or elastic predictor with the same three-dimensional strain convention.

```math
\mu=E/[2(1+\nu)] \tag{MAT-5}
```

Here $`E`$ is Young modulus, $`\nu`$ Poisson ratio and $`\mu`$ isotropic shear modulus, all stress moduli having pressure units.

```math
\lambda=E\nu/[(1+\nu)(1-2\nu)] \tag{MAT-6}
```

Here $`\lambda`$ is the three-dimensional Lamé coefficient. Positive shear/bulk stiffness requires the appropriate elastic parameter range; the incompressible limit cannot be inserted into this compressible formula.

```math
K=\lambda+2\mu/3 \tag{MAT-7}
```

Here $`K`$ is three-dimensional bulk modulus, distinct from a solver stiffness matrix. Surface plane-stress coefficients are defined separately below.

## Hyperelastic solid laws

### St. Venant--Kirchhoff elasticity

Form material Green strain from the total deformation. Insert it into the quadratic density, differentiate with respect to strain for second Piola stress, then apply the deformation chain rule for the first-Piola tangent.

```math
\boldsymbol E_{GL}=\tfrac12(\boldsymbol F^T\boldsymbol F-\boldsymbol I) \tag{MAT-8}
```

Here $`\boldsymbol E_{GL}`$ is Green–Lagrange strain and $`\boldsymbol I`$ material identity. It vanishes under a proper rigid rotation.

```math
\Psi_{SVK}=\tfrac12\lambda(\operatorname{tr}\boldsymbol E_{GL})^2+\mu\boldsymbol E_{GL}:\boldsymbol E_{GL} \tag{MAT-9}
```

Here $`\Psi_{SVK}`$ is isotropic strain energy and the colon denotes tensor double contraction. The model extends linear elasticity in material strain; large compression can lose ellipticity.

```math
\boldsymbol S=\lambda\operatorname{tr}(\boldsymbol E_{GL})\boldsymbol I+2\mu\boldsymbol E_{GL} \tag{MAT-10}
```

Here $`\boldsymbol S`$ is second Piola stress obtained by differentiating the energy with respect to Green strain. Applying the deformation chain rule gives first Piola stress $`\boldsymbol F\boldsymbol S`$.

```math
\mathbb A_{iJkL}=\delta_{ik}S_{LJ}+\lambda F_{iJ}F_{kL}+\mu F_{iL}F_{kJ}+\mu\delta_{JL}(\boldsymbol F\boldsymbol F^T)_{ik} \tag{MAT-11}
```

Here $`i,k`$ are spatial and $`J,L`$ material components, with repeated component indices summed; $`\delta`$ is Kronecker identity. Differentiate $`\boldsymbol F\boldsymbol S`$, inserting the preceding strain/stress derivatives, to obtain this tangent.

### Compressible Neo-Hookean elasticity

The positive-volume logarithmic density is differentiated directly in the total map. Differentiate its first Piola response again for the tangent; substitute that response into the Cauchy push-forward to obtain current stress.

```math
\Psi_{NH}=\tfrac\mu2(\boldsymbol F:\boldsymbol F-d)-\mu\ln J+\tfrac\lambda2(\ln J)^2\quad(J>0) \tag{MAT-12}
```

Here $`d`$ is constitutive dimension and $`J`$ positive determinant. The constant term fixes zero energy at identity; the logarithms exclude nonpositive volume.

```math
\boldsymbol P=\mu\boldsymbol F+(\lambda\ln J-\mu)\boldsymbol F^{-T} \tag{MAT-13}
```

Here $`\boldsymbol F^{-T}`$ is inverse transpose. Differentiate the energy using the determinant logarithm derivative to obtain this first Piola stress.

```math
\mathbb A_{iJkL}=\mu\delta_{ik}\delta_{JL}+(\mu-\lambda\ln J)F^{-T}_{iL}F^{-T}_{kJ}+\lambda F^{-T}_{iJ}F^{-T}_{kL} \tag{MAT-14}
```

Here $`\mathbb A`$ differentiates the preceding first Piola stress. The inverse-transpose derivative produces the crossed-index term; the logarithm derivative produces the final outer product.

```math
\boldsymbol\sigma_{NH}=\frac{\mu}{J}(\boldsymbol F\boldsymbol F^T-\boldsymbol I)+\frac{\lambda\ln J}{J}\boldsymbol I \tag{LAW-5}
```

Here $`J>0`$ total determinant and $`\mu,\lambda`$ compressible Neo-Hookean moduli. Substitute the first Piola response into the Cauchy push-forward (MAT-2) to obtain this stress.

### Hencky elasticity

Pure Hencky elasticity evaluates the total deformation directly, without a
plastic factor or accumulated return history. Resolve its positive stretches
in an orthogonal spectral frame:

```math
\boldsymbol F=U\operatorname{diag}(s_1,s_2,s_3)V^T\quad(s_a>0,\ J>0) \tag{ELH-1}
```

Here $`U,V`$ are orthogonal left/right singular bases, $`s_a`$ total principal stretches and $`a\in\{1,2,3\}`$ a principal index. This paragraph assumes a three-dimensional map, including any required plane-strain or axisymmetric embedding.

Take principal logarithmic strains, insert them into the quadratic elastic density, and differentiate in those strain coordinates:

```math
\Psi_H=\mu\sum_a(\ln s_a)^2+\tfrac12\lambda(\ln J)^2 \tag{ELH-2}
```

Here $`\Psi_H`$ is energy per reference volume, $`\ln s_a`$ the principal logarithmic strain and $`\ln J=\sum_a\ln s_a`$ its trace. The moduli are (MAT-5)–(MAT-6).

```math
\tau_a=2\mu\ln s_a+\lambda\ln J \tag{ELH-3}
```

Here $`\tau_a`$ is principal Kirchhoff stress conjugate to logarithmic strain, with pressure units. Differentiating (ELH-2) with respect to $`\ln s_a`$ gives this response.

The stretch derivative contributes an inverse stretch. Reconstruct the resulting first Piola stress in the two singular bases, then differentiate that same map for its tangent (MAT-4):

```math
\boldsymbol P_H=U\operatorname{diag}(\tau_a/s_a)V^T \tag{ELH-4}
```

Here $`\boldsymbol P_H`$ is first Piola stress in the total reference measure; $`U,V,s_a,\tau_a`$ are the quantities above. The Cauchy stress follows from (MAT-2).

Spectral differentiation includes changes of both singular bases. A repeated stretch uses the analytic divided-difference limit rather than dividing by a zero stretch difference:

```math
\lim_{s_b\to s_a}\frac{p_a-p_b}{s_a-s_b}=\frac{2\mu-\tau_a}{s_a^2} \tag{ELH-5}
```

Here $`p_a=\tau_a/s_a`$ is principal first Piola response, $`a\ne b`$, and the limit holds at coincident positive stretches. It is the difference quotient used by the off-diagonal spectral tangent; it does not replace the other spectral terms.

### Invariant-based isotropic solids

Mooney–Rivlin, Gent and the implemented Hydrogel law use scalar invariants of
the same three-dimensional deformation map. Define the right material metric
and its first two invariants before choosing an energy:

```math
\boldsymbol C=\boldsymbol F^T\boldsymbol F \tag{INV-1}
```

Here $`\boldsymbol C`$ is the right Cauchy–Green tensor, dimensionless and positive definite for an invertible admissible map.

```math
I_1=\operatorname{tr}\boldsymbol C \tag{INV-2}
```

Here $`I_1`$ is the sum of squared principal stretches; it equals three at the three-dimensional identity.

```math
I_2=\tfrac12[(\operatorname{tr}\boldsymbol C)^2-\operatorname{tr}(\boldsymbol C^2)] \tag{INV-3}
```

Here $`I_2`$ is the sum of pairwise products of squared principal stretches and also equals three at identity. This is distinct from the stress invariant $`J_2`$ used in plasticity.

Differentiate these definitions and the determinant with respect to the total deformation. Substituting the resulting variations into the scalar energy differential gives the stress chain rule:

```math
\nabla_F I_1=2\boldsymbol F \tag{INV-4}
```

Here $`\nabla_F`$ denotes a matrix derivative with respect to $`\boldsymbol F`$ under the Frobenius inner product.

```math
\nabla_F I_2=2(I_1\boldsymbol F-\boldsymbol F\boldsymbol C) \tag{INV-5}
```

Here $`I_1,\boldsymbol C`$ are (INV-1)–(INV-2). Differentiate both trace terms in (INV-3) and collect their coefficients of the deformation variation.

```math
\nabla_F J=J\boldsymbol F^{-T} \tag{INV-6}
```

Here $`J=\det\boldsymbol F>0`$ and $`\boldsymbol F^{-T}`$ is inverse transpose. This is the determinant differential on the admissible invertible domain.

```math
\boldsymbol P=2\Psi_{,1}\boldsymbol F+2\Psi_{,2}(I_1\boldsymbol F-\boldsymbol F\boldsymbol C)+J\Psi_{,J}\boldsymbol F^{-T} \tag{INV-7}
```

Here $`\Psi=\Psi(I_1,I_2,J)`$ is the chosen reference-volume density and subscripts $`1,2,J`$ denote partial derivatives holding the other invariant arguments fixed. Insert (INV-4)–(INV-6) into (MAT-3) to obtain this first Piola stress.

Differentiate this composition again. The tangent contains both the invariant-energy Hessian and the curvature of the invariant maps:

```math
\mathbb A=\sum_{r,s=1}^3\Psi_{,q_rq_s}(\nabla_Fq_r)\otimes(\nabla_Fq_s)+\sum_{r=1}^3\Psi_{,q_r}\nabla_F^2q_r \tag{INV-8}
```

Here $`(q_1,q_2,q_3)=(I_1,I_2,J)`$, $`r,s`$ enumerate invariant arguments and the tensor product maps a deformation variation by double contraction. All derivatives act on the same unprojected density; omitting the second sum is not its exact tangent.

#### Mooney–Rivlin polynomial

The implemented two-by-two coefficient table includes the mixed invariant
term and a constant. It uses unmodified invariants, not an isochoric
two-parameter substitution:

```math
\Psi_{MR}=\sum_{i,j=0}^1c_{ij}(I_1-3)^i(I_2-3)^j+\tfrac12\lambda(\ln J)^2-\mu\ln J \tag{MR-1}
```

Here $`c_{ij}`$ are pressure-valued polynomial coefficients, while $`i,j`$ are polynomial powers, not spatial components. $`\mu,\lambda`$ are the independently supplied elastic moduli and $`J>0`$. Differentiate this density through (INV-7)–(INV-8).

At identity the invariant derivatives give the following reference stress. Coefficients must satisfy its zero value when a stress-free reference is intended; the supplied table is not automatically normalized to enforce that condition:

```math
\boldsymbol P_{MR}(\boldsymbol I)=(2c_{10}+4c_{01}-\mu)\boldsymbol I \tag{MR-2}
```

Here $`\boldsymbol I`$ is the three-dimensional identity. Substitute $`I_1=I_2=3`$, $`J=1`$ and $`\boldsymbol C=\boldsymbol I`$ into (INV-7); a nonzero $`c_{00}`$ adds only an energy offset and the mixed term has zero first derivative there.

#### Gent locking and volumetric response

Separate isochoric stretch from volume before imposing finite extensibility.
The normalized invariants cancel a uniform three-dimensional dilation:

```math
\overline I_1=J^{-2/3}I_1 \tag{GENT-1}
```

Here $`\overline I_1`$ is the first isochoric invariant; the power uses three spatial dimensions.

```math
\overline I_2=J^{-4/3}I_2 \tag{GENT-2}
```

Here $`\overline I_2`$ is the second isochoric invariant. It has degree four in principal stretch before normalization.

Use the implemented volumetric density, then add the selected logarithmic locking terms. Their domains impose an additional admissibility bound beyond positive volume:

```math
W(J)=\tfrac14\lambda(J^2-1)-\tfrac12\lambda\ln J\quad(J>0) \tag{GENT-3}
```

Here $`W`$ is energy per reference volume associated with volumetric deformation and $`\lambda`$ is (MAT-6). It is the stated density used by Gent and Hydrogel, rather than a substituted bulk-penalty model.

```math
\Psi_G=-\tfrac\mu2\sum_{a\in\mathcal A_G}J_{m,a}\ln\!\left(1-\frac{\overline I_a-3}{J_{m,a}}\right)+W(J)\quad(\overline I_a<3+J_{m,a}) \tag{GENT-4}
```

Here $`\mathcal A_G\subseteq\{1,2\}`$ contains the selected active locking terms and $`J_{m,a}>0`$ their dimensionless extensibility parameters. Disabled parameter branches contribute no logarithmic term. Every active logarithm must have positive argument; differentiate through the dependence of both normalized invariants on $`J`$ when applying (INV-7)–(INV-8).

#### Hydrogel elastic closure

The implemented Hydrogel response is the single-first-invariant locking law
with the same volumetric density. It supplies an elastic mechanical closure;
it introduces no solvent diffusion equation or independent swelling kinetics:

```math
\Psi_{HG}=-\tfrac\mu2J_m\ln\!\left(1-\frac{\overline I_1-3}{J_m}\right)+W(J)\quad(J_m>0,\ J>0,\ \overline I_1<3+J_m) \tag{HG-1}
```

Here $`J_m`$ is the dimensionless finite-extensibility parameter, $`\overline I_1`$ is (GENT-1) and $`W`$ is (GENT-3). This is the first-invariant specialization of (GENT-4); the same invariant chain rules give its physical stress and tangent.

## Surface-cloth constitutive laws

### Surface kinematics and membrane energy

A membrane maps a two-dimensional material tangent plane into three-dimensional space. Its metric gives principal stretches and area ratio. Multiplying density by reference area and thickness converts the local material response to triangle energy.

```math
\boldsymbol F_s=\boldsymbol D_s\boldsymbol D_m^{-1} \tag{MAT-88}
```

Here $`\boldsymbol D_m`$ is the invertible two-dimensional reference triangle-edge matrix and $`\boldsymbol D_s`$ its three-by-two current counterpart. $`\boldsymbol F_s`$ maps material tangents into space.

```math
\boldsymbol C_s=\boldsymbol F_s^T\boldsymbol F_s \tag{MAT-89}
```

Here $`\boldsymbol C_s`$ is in-plane metric. Its positive eigenvalues are squared principal stretches $`\sigma_1^2,\sigma_2^2`$.

```math
J_s=\sqrt{\det\boldsymbol C_s}=\sigma_1\sigma_2>0 \tag{MAT-90}
```

Here $`J_s`$ is area ratio. Rank-deficient triangles have no admissible membrane inverse; a surface constitutive law does not supply an independent out-of-plane volume stress.

```math
U_m=A_0h\Psi_s(\boldsymbol F_s) \tag{MAT-91}
```

Here $`A_0`$ reference area, $`h`$ thickness and $`\Psi_s`$ membrane density with pressure units. Differentiate this weighted energy through the triangle map to obtain nodal force and tangent.

### Tension--compression asymmetric ARAP cloth

Choose a tensile or compressive modulus for each principal stretch. Differentiate the resulting spectral density through the metric to obtain the membrane first Piola response.

```math
\Psi_{ARAP}=\sum_{a=1}^2k_a(\sigma_a-1)^2 \tag{MAT-92}
```

Here $`k_a`$ equals compression stiffness for stretches at most one and tensile stiffness above one. Differentiate the principal-stretch density through the metric eigensystem to obtain surface first Piola stress; repeated stretches require its continuous spectral limit.

```math
\boldsymbol P_s=\boldsymbol F_sQ\operatorname{diag}\left(\frac{2k_a(\sigma_a-1)}{\sigma_a}\right)Q^T \tag{LAW-1}
```

Here $`Q`$ metric eigenvectors, $`\sigma_a>0`$ principal surface stretches and $`k_a`$ selected tensile/compressive ARAP modulus. Differentiate the spectral ARAP density through squared stretches to derive this surface stress.

### Plane-stress Neo-Hookean cloth

Use the surface Lamé coefficient rather than its three-dimensional counterpart. Insert the surface metric and area ratio into the density, then differentiate in the tangent map for stress; the same derivative supplies its material tangent.

```math
\lambda_s=E\nu/(1-\nu^2) \tag{MAT-93}
```

Here $`\lambda_s`$ is the implemented surface plane-stress Lamé coefficient; surface shear modulus is the ordinary isotropic $`E/[2(1+\nu)]`$. It is distinct from the three-dimensional Lamé coefficient.

```math
\Psi_{NH}^s=\tfrac{\mu_s}{2}(\operatorname{tr}\boldsymbol C_s-2-2\ln J_s)+\tfrac{\lambda_s}{2}(\ln J_s)^2 \tag{MAT-94}
```

Here $`\mu_s`$ surface shear modulus, $`\lambda_s`$ surface Lamé coefficient and $`J_s>0`$ area ratio. This is the implemented two-dimensional membrane energy.

```math
\boldsymbol P_s=\mu_s\boldsymbol F_s+(-\mu_s+\lambda_s\ln J_s)\boldsymbol F_s\boldsymbol C_s^{-1} \tag{MAT-95}
```

Here $`\boldsymbol P_s`$ is three-by-two membrane first Piola stress. Differentiate the preceding energy using the area-ratio derivative to obtain this expression; differentiate again for its exact tangent. Bending is a separate hinge contribution derived in the FEM theory.

## Incremental infinitesimal elastoplasticity

The rate-form branch assumes small elastic strain but can transport stress
through a finite sequence of small rotations. It is distinct from computing
stress directly from a finite total deformation gradient. Tensor shear
components and engineering shear components must not be interchanged.

Split velocity gradient into symmetric strain rate and skew spin. Integrate strain over the local step and rotate accepted Cauchy stress with the matching spin commutator before forming the elastic predictor.

```math
\boldsymbol D=\tfrac12(\boldsymbol L+\boldsymbol L^T) \tag{MAT-15}
```

Here $`L_{ij}=\partial v_i/\partial x_j`$ is velocity gradient and $`\boldsymbol D`$ strain-rate tensor. The strain increment is its time integral, approximated over the selected local substep.

```math
\boldsymbol W=\tfrac12(\boldsymbol L-\boldsymbol L^T) \tag{MAT-16}
```

Here $`\boldsymbol W`$ is spatial spin, with inverse-time units. Its sign follows the displayed velocity-gradient convention.

```math
\Delta\boldsymbol\sigma^{rot}=\Delta t(\boldsymbol W\boldsymbol\sigma-\boldsymbol\sigma\boldsymbol W) \tag{MAT-17}
```

Here $`\Delta\boldsymbol\sigma^{rot}`$ is the first-order objective rotation increment. Expand rotated stress to first order to derive this commutator. Finite-strain laws evaluated from $`\boldsymbol F`$ do not receive this additional spin correction.

Define pressure and deviatoric stress in the tension-positive storage convention before evaluating a yield surface. This fixes the signs and invariant factors used by all local correctors below.

```math
p=-\operatorname{tr}\boldsymbol\sigma/3 \tag{MAT-18}
```

Here $`p`$ is compression-positive mean Cauchy stress. It is the negative of spherical tension-positive stress.

```math
\boldsymbol s=\boldsymbol\sigma+p\boldsymbol I \tag{MAT-19}
```

Here $`\boldsymbol s`$ is traceless deviatoric Cauchy stress and $`\boldsymbol I`$ spatial identity.

```math
J_2=\tfrac12\boldsymbol s:\boldsymbol s \tag{MAT-20}
```

Here $`J_2`$ is the second deviatoric invariant with pressure-squared units. The equivalent triaxial shear stress $`q`$ is the square root of three times this invariant.

The local first-order strain increment uses the same velocity stage as the
stress integration. For the constant isotropic elastic predictor, the moduli
above specify the tensor action explicitly:

```math
\Delta\boldsymbol\varepsilon\approx\Delta t\,\boldsymbol D \tag{ELINC-1}
```

Here $`\Delta t`$ is the local physical substep and $`\boldsymbol D`$ is the selected symmetric velocity-gradient stage in (MAT-15). Substepping applies this relation to each local increment rather than accumulating the same history twice.

```math
\mathbb C:\Delta\boldsymbol\varepsilon=\lambda\operatorname{tr}(\Delta\boldsymbol\varepsilon)\boldsymbol I+2\mu\Delta\boldsymbol\varepsilon \tag{ELINC-2}
```

Here $`\mathbb C`$ is three-dimensional isotropic stiffness and $`\Delta\boldsymbol\varepsilon`$ the symmetric tensor strain increment. Engineering Voigt shear entries are twice tensor shear entries; state-dependent elasticity evaluates its own current moduli before this action.

Construct the elastic trial first. An admissible trial keeps its history; an active yield surface requires a nonnegative multiplier and the plastic flow direction. Substitute that strain split into elasticity and the history law, then impose final yield consistency.

```math
\boldsymbol\sigma^{tr}=\boldsymbol\sigma_n^{rot}+\mathbb C:\Delta\boldsymbol\varepsilon \tag{MAT-23}
```

Here $`\mathbb C`$ is elastic stiffness, $`\boldsymbol\sigma_n^{rot}`$ rotated accepted stress and $`\Delta\boldsymbol\varepsilon`$ local total strain increment. The trial is elastic only if its yield tests satisfy the admissible domain.

```math
\Delta\boldsymbol\varepsilon^{pl}=\Delta\ell\,\partial g/\partial\boldsymbol\sigma \tag{MAT-21}
```

Here $`\Delta\ell\geq0`$ is a plastic multiplier, $`g`$ plastic potential and $`\Delta\boldsymbol\varepsilon^{pl}`$ plastic strain increment. Associated flow uses the yield function as potential; nonassociated flow uses a different gradient.

```math
\Delta\ell f=0\quad(f\leq0,\ \Delta\ell\geq0) \tag{MAT-22}
```

Here $`f(\boldsymbol\sigma,\boldsymbol\alpha)`$ is yield function and $`\boldsymbol\alpha`$ material history. These complementarity conditions separate elastic unloading from plastic consistency.

```math
\boldsymbol\sigma_{n+1}=\boldsymbol\sigma^{tr}-\Delta\ell\,\mathbb C:\boldsymbol m \tag{MAT-24}
```

Here $`\boldsymbol m=\partial g/\partial\boldsymbol\sigma`$ is the selected flow gradient. Substituting the strain split into elastic response gives this correction, coupled to history evolution and the final yield condition.

```math
\boldsymbol\alpha_{n+1}=\boldsymbol\alpha_n+\Delta\ell\boldsymbol h \tag{MAT-25}
```

Here $`\boldsymbol h`$ is history evolution per unit multiplier, evaluated consistently with the local return/substep. The updated stress and history jointly satisfy plastic consistency.

Differentiate that final consistency equation along the local loading direction. Inserting the stress and history differentials gives the multiplier denominator, including the hardening sign.

```math
\mathcal D=\boldsymbol n:\mathbb C:\boldsymbol m-H \tag{MAT-26}
```

Here $`\boldsymbol n=\partial f/\partial\boldsymbol\sigma`$, $`H=(\partial f/\partial\boldsymbol\alpha)\cdot\boldsymbol h`$ and $`\mathcal D`$ the linearized multiplier denominator. Differentiate the yield condition and insert stress/history corrections to derive it. Ordinary hardening has negative $`H`$ with this convention.

### Bounded linear softening

Where a material evolves strength from accumulated plastic strain, define its bounded history law before evaluating the current yield/flow parameters. Its derivative enters the same local consistency equation; each model retains its own strain-invariant normalization.

```math
a(\kappa)=a_{peak}+(a_{res}-a_{peak})\operatorname{clip}\left(\frac{\kappa-\kappa_0}{\kappa_1-\kappa_0},0,1\right) \tag{MAT-65}
```

Here $`a`$ is a selected strength, $`a_{peak},a_{res}`$ endpoint strengths, $`\kappa`$ the model’s accumulated plastic invariant and $`\kappa_0<\kappa_1`$ ramp endpoints. The slope is the endpoint difference divided by the strain interval inside the ramp and zero on plateaus/endpoints. Each material retains its own invariant normalization; Voigt contraction doubles tensor shear terms.

### J2 elastic-perfectly-plastic model

The J2 yield surface depends only on deviatoric stress. Differentiate it for associated flow and insert either constant strength or the selected bounded history law into the return mapping.

```math
f=q-\sigma_y(\overline\varepsilon_d^{pl}) \tag{MAT-27}
```

Here $`q=\sqrt{3J_2}`$, $`\sigma_y`$ yield strength and $`\overline\varepsilon_d^{pl}`$ accumulated equivalent plastic strain. The associated deviatoric flow follows its stress derivative. Constant strength gives perfect plasticity; selected softening evolves strength from history.

```math
\Delta\boldsymbol\varepsilon^{pl}=\Delta\ell\,3\boldsymbol s/(2q) \tag{LAW-4}
```

Here $`\Delta\ell`$ J2 multiplier, $`\boldsymbol s`$ deviatoric Cauchy stress and $`q>0`$ equivalent stress. Differentiate the J2 yield surface to obtain associated flow; the zero-deviator branch uses its explicit limiting policy.

### Mohr--Coulomb model

Order compression-positive principal stresses before evaluating shear and tensile admissibility. The two active surfaces require their corresponding face/edge/apex return; a tensile cutoff is not inferred from the smooth shear surface alone.

```math
f_s=(p_1-p_3)-(p_1+p_3)\sin\phi-2c\cos\phi \tag{MAT-28}
```

Here $`p_1\geq p_2\geq p_3`$ are compression-positive principal stresses, $`\phi`$ friction angle and $`c`$ cohesion. Shear admissibility requires $`f_s\leq0`$. Nonassociated flow replaces the pressure-dependent friction angle by dilation angle $`\psi`$ in the plastic potential.

```math
f_t=-p_3-\sigma_t \tag{MAT-29}
```

Here $`\sigma_t\geq0`$ is tensile strength; $`f_t\leq0`$ supplies the tension cutoff. Edge/apex/cap returns must satisfy all active surfaces, rather than only the smooth shear formula.

### Drucker--Prager model

Define the pressure-sensitive cone, then choose one friction/cohesion mapping consistently. Use that same matching rule for the dilation coefficient in the flow potential and separately enforce the mean-pressure tensile cap.

```math
f_s=\sqrt{J_2}-\alpha_\phi p-k_\phi \tag{MAT-30}
```

Here $`\alpha_\phi`$ is pressure sensitivity and $`k_\phi`$ cohesion intercept in the square-root-second-invariant convention. A tensile cap additionally bounds negative mean pressure.

```math
\alpha_\phi=6\sin\phi/[\sqrt3(3-\sin\phi)] \tag{MAT-32}
```

Here this is the circumscribed cone coefficient. The middle match replaces the minus sign in the denominator by a plus sign.

```math
k_\phi=6c\cos\phi/[\sqrt3(3-\sin\phi)] \tag{MAT-33}
```

Here this is the matching cohesion intercept, with pressure units. Both cone coefficients must use the same chosen match.

```math
\alpha_\phi^{in}=3\tan\phi/\sqrt{9+12\tan^2\phi} \tag{MAT-34}
```

Here superscript $`in`$ denotes the inscribed cone match; it is an alternative to the preceding coefficients.

```math
k_\phi^{in}=3c/\sqrt{9+12\tan^2\phi} \tag{MAT-35}
```

Here $`c`$ is cohesion and this intercept pairs with the inscribed pressure coefficient, not a circumscribed coefficient.

```math
g_s=\sqrt{J_2}-\alpha_\psi p \tag{MAT-31}
```

Here $`\alpha_\psi`$ is obtained from dilation angle using the same cone matching rule as friction; unequal coefficients give nonassociated flow.

```math
f_t=-p-\sigma_t\leq0 \tag{MAT-A1}
```

Here $`p`$ compression-positive mean Cauchy stress and $`\sigma_t\geq0`$ tensile strength. This is the Drucker–Prager mean-pressure cap, distinct from the Mohr–Coulomb least-principal-stress cap (MAT-29).

### State-dependent Mohr--Coulomb model

Conserve grain volume to update void ratio. Compare that state with the pressure-dependent critical-state line, then substitute the resulting state parameter into friction and dilation before the local return.

```math
e_{n+1}=e_n+(1+e_n)\Delta\varepsilon_v \tag{MAT-39}
```

Here $`\Delta\varepsilon_v`$ is tension-positive volumetric strain increment. Linearize conservation of incompressible grain volume to derive this small-strain void-ratio update.

```math
e_c=e_\tau-\lambda_c(p/p_{ref})^\xi \tag{MAT-36}
```

Here $`e_c`$ is critical void ratio, $`e_\tau,\lambda_c,\xi`$ critical-state parameters and $`p_{ref}>0`$ reference pressure. The pressure ratio is dimensionless; the model applies a compressive-pressure floor where required.

```math
\phi=\max(\phi_c,\arctan[\tan\phi_c\exp(-n_fS)]) \tag{MAT-37}
```

Here $`S=e-e_c`$ is state parameter, $`e`$ current void ratio, $`\phi_c`$ critical friction angle and $`n_f`$ friction sensitivity. Angles in mathematical functions are radians even when public inputs are degrees.

```math
\psi=\max(0,\arctan(-n_dS)) \tag{MAT-38}
```

Here $`\psi`$ is dilation angle and $`n_d`$ dilation sensitivity. Current angles enter the yield and flow coefficients rather than changing elastic moduli.

### Modified Cam--Clay model

Start with the unbonded normal yield ellipse. Bonding and subloading extend its pressure intercepts; their state evolution and preconsolidation hardening must all be differentiated in local consistency.

```math
f=q^2/M^2+p(p-p_c) \tag{MAT-A10}
```

Here $`q,p`$ equivalent shear and compression-positive mean stress, $`M`$ critical-state slope and $`p_c`$ preconsolidation pressure. Set both bond shifts to zero and the subloading ratio to one in (MAT-40) to obtain this small-strain normal surface.

```math
f=q^2/M_\theta^2+(p+p_{cc})[p-R(p_c+p_{cd}+p_{cc})] \tag{MAT-40}
```

Here $`M_\theta`$ is Lode-dependent critical-state slope, $`p_c`$ preconsolidation pressure, $`p_{cd},p_{cc}`$ bonding shifts and $`R\in(0,1]`$ subloading ratio. Zero bonding and unit subloading give the standard ellipse.

```math
p_{cd}=a_b(\chi s_h)^{b_b} \tag{MAT-42}
```

Here $`\chi`$ is bonding state, $`s_h`$ the model’s hydrate/bond fraction and $`a_b,b_b`$ bond-pressure parameters.

```math
p_{cc}=c_b(\chi s_h)^{d_b} \tag{MAT-43}
```

Here $`c_b,d_b`$ define the other bond-pressure shift with its corresponding pressure units.

```math
d\chi=-m_{deg}\chi\,d\varepsilon_d^{pl} \tag{MAT-44}
```

Here $`m_{deg}`$ is degradation coefficient and $`d\varepsilon_d^{pl}`$ nonnegative accumulated plastic deviatoric strain. Consistency must include this rate, preconsolidation evolution and the selected subloading evolution; frozen previous increments are not their derivatives.

```math
dp_c=\frac{1+e}{\lambda_c^{M}-\kappa_c^{M}}(p_c+p_{cd})\,d\varepsilon_{v,c}^{pl} \tag{MAT-41}
```

Here $`\lambda_c^M,\kappa_c^M`$ are compression/swelling indices and $`d\varepsilon_{v,c}^{pl}`$ compression-positive plastic volumetric strain. The explicit compression sign is essential: consolidation increases preconsolidation pressure.

### Regularized granular $`\mu(I)`$ rheology

First recover the deviatoric plastic increment from elastic trial relaxation and convert its tensor norm into a rate. Use that rate and compressive pressure to form inertial number and friction, then enforce the scalar shear relaxation equation.

```math
\operatorname{dev}\Delta\boldsymbol\varepsilon^{pl}=\operatorname{dev}(\boldsymbol\sigma^{tr}-\boldsymbol\sigma_{n+1})/(2G) \tag{HEN-3}
```

Here $`G`$ shear modulus of an isotropic infinitesimal elastic trial. This separate rate-form identity supplies plastic shear rate from stress relaxation; it does not replace the finite-strain multiplicative decomposition.

```math
\dot\gamma_p=\sqrt{2\,\operatorname{dev}(\Delta\boldsymbol\varepsilon^{pl}):\operatorname{dev}(\Delta\boldsymbol\varepsilon^{pl})}/\Delta t \tag{MAT-48}
```

Here $`\Delta\boldsymbol\varepsilon^{pl}`$ is the returned plastic tensor increment. For selected DP/MC/MCC rate extensions, a local return freezes strength while an outer consistency iteration updates this rate and compressive pressure. This is a local constitutive iteration, not a global implicit time integrator or a consistent global rate tangent.

```math
I=\dot\gamma_pd_g\sqrt{\rho_s/p}\quad(p>0) \tag{MAT-45}
```

Here $`I`$ is inertial number, $`\dot\gamma_p`$ plastic shear rate, $`d_g`$ grain diameter and $`\rho_s`$ grain density. Grain density is intrinsic, not bulk mixture density.

```math
\mu_I=\mu_s+\frac{\dot\gamma_p(\mu_2-\mu_s)}{I_0\sqrt{p/(\rho_sd_g^2)}+\sqrt{\dot\gamma_p^2+\varepsilon_r^2}} \tag{MAT-46}
```

Here $`\mu_s,\mu_2`$ low-/high-rate friction coefficients, $`I_0>0`$ inertial transition number and $`\varepsilon_r\geq0`$ rate regularization. $`\mu_I`$ is dimensionless and distinct from elastic shear modulus.

```math
\tau_{tr}-G\Delta t\dot\gamma_p-p\mu_I(\dot\gamma_p,p)=0 \tag{MAT-47}
```

Here $`\tau_{tr}`$ is trial shear magnitude and $`G`$ shear modulus. Insert plastic shear relaxation and frictional strength into local consistency to obtain this scalar rate equation. The granular model brackets/bisects it; elastic trials below static strength remain elastic, and noncompressive states use their separate branch.

The granular branch solves this local equation on its compressive domain, retaining an admissible elastic trial and treating noncompressive states separately. Selected DP/MC/MCC rate extensions instead alternate a frozen-strength return with pressure/rate consistency; history is accumulated once, and this local iteration does not supply an unimplemented global consistent rate tangent.

### SANISAND-MS model

The backstress yield surface determines the current stress-ratio direction. Pressure-dependent elasticity and the critical-state/Lode functions then define bounding and dilatancy targets; the backstress and memory states evolve with the same plastic loading measure.

```math
f=\|\boldsymbol s-p\boldsymbol\alpha\|-\sqrt{2/3}\,mp \tag{MAT-49}
```

Here $`\boldsymbol\alpha`$ is dimensionless backstress ratio and $`m`$ yield-cone parameter. Stress and mean pressure use the same compression convention as the model’s stress-ratio transformation.

```math
G=G_0p_{atm}\frac{(2.97-e)^2}{1+e}\sqrt{p/p_{atm}} \tag{MAT-50}
```

Here $`G_0`$ dimensionless stiffness factor, $`p_{atm}`$ reference pressure and $`e`$ void ratio. Bulk modulus follows isotropic elasticity with model Poisson ratio.

```math
K=2(1+\nu)G/[3(1-2\nu)] \tag{LAW-2}
```

Here $`G`$ shear modulus and $`\nu`$ Poisson ratio in pressure-dependent SANISAND/NorSand elasticity. This relation follows from isotropic elastic parameter conversion.

```math
S=e-[e_0-\lambda_c(p/p_{atm})^\xi] \tag{MAT-51}
```

Here $`e_0,\lambda_c,\xi`$ define the critical-state line and $`S`$ its void-ratio distance. Its sign distinguishes dense and loose states.

```math
g_\theta=2c_\theta/[(1+c_\theta)-(1-c_\theta)\cos(3\theta)] \tag{MAT-52}
```

Here $`\theta`$ is Lode angle and $`c_\theta`$ the compression/extension ratio parameter; $`g_\theta`$ modulates deviatoric shape.

```math
M_b=g_\theta M_c\exp(-n_bS)-m \tag{MAT-53}
```

Here $`M_b`$ is bounding stress ratio, $`M_c`$ critical compression slope and $`n_b`$ state sensitivity.

```math
M_d=g_\theta M_c\exp(n_dS)-m \tag{MAT-54}
```

Here $`M_d`$ is dilatancy stress ratio and $`n_d`$ its state sensitivity. Bounding, dilatancy and memory surfaces play different roles.

```math
d\boldsymbol\alpha=\tfrac23h\boldsymbol b\,d\gamma^{pl} \tag{MAT-55}
```

Here $`h`$ is current hardening modulus, $`\boldsymbol b`$ bounding-direction vector and $`d\gamma^{pl}`$ plastic multiplier in this model’s convention. The memory-surface counterpart evolves its own center, direction and modulus; these histories affect cyclic reversal and must all roll back together.

```math
d\boldsymbol\alpha_M=\tfrac23h_M\boldsymbol b_M\,d\gamma^{pl} \tag{LAW-3}
```

Here $`\boldsymbol\alpha_M`$ SANISAND memory-surface center, $`h_M`$ its hardening coefficient and $`\boldsymbol b_M`$ its evolution direction. This independent state is retained with the ordinary backstress and fabric histories.

### NorSand model

Evaluate the critical-state distance, limiting dilatancy and image stress ratio before the logarithmic yield and flow relations. Current pressure sets elasticity and the image-pressure cap; substitute those states into image-pressure hardening.

```math
e_c=\Gamma-\lambda_N\ln[p/(1000\,\mathrm{Pa})] \tag{MAT-56}
```

Here $`\Gamma`$ is critical void ratio at 1 kPa, $`\lambda_N`$ critical-state slope and $`p>0`$ compressive mean stress in Pa. State parameter $`S=e-e_c`$ is dimensionless.

```math
D_{min}=\min(\chi_NS,M) \tag{MAT-57}
```

Here $`\chi_N`$ is dilatancy sensitivity, $`M`$ critical stress ratio and $`D_{min}`$ minimum dilatancy.

```math
M_i=\max(0.3,M+N\min(D_{min},0)) \tag{MAT-58}
```

Here $`N`$ coupling parameter and $`M_i`$ image stress ratio. This compact expression is the two-branch implemented rule.

```math
f=q-M_i[1+\ln(p_i/p)]p \tag{MAT-59}
```

Here $`p_i>0`$ image pressure and $`f`$ logarithmic yield function. Compression-positive mean pressure is required inside the logarithm.

```math
D_p=M_i-q/p \tag{MAT-60}
```

Here $`D_p`$ is Rowe flow dilatancy. It belongs to plastic flow, not the elastic volume increment.

```math
G=G_{max,p0}(p/p_0)^{G_{exp}} \tag{MAT-61}
```

Here $`p_0`$ each particle’s captured initial mean pressure, $`G_{max,p0}`$ its reference shear modulus and $`G_{exp}`$ pressure exponent. Bulk modulus follows the model’s Poisson ratio, not a separate legacy reference-pressure key.

```math
p_{i,max}=p\exp(-D_{min}/M_i) \tag{MAT-62}
```

Here $`p_{i,max}`$ is image-pressure cap from current pressure and dilatancy state.

```math
H_N=\max(H_0-H_\psi S,0.5/\lambda_N) \tag{MAT-63}
```

Here $`H_0,H_\psi`$ hardening parameters and $`H_N`$ current hardening factor. This bound is on the factor, not on the full plastic modulus.

```math
\frac{dp_i}{d\varepsilon_q^{pl}}=H_N\frac{p}{p_i}(p_{i,max}-p_i)+p_iS_{soft} \tag{MAT-64}
```

Here $`\varepsilon_q^{pl}`$ accumulated plastic shear and $`S_{soft}`$ optional undrained softening term. The latter uses the series combination of fluid and skeleton bulk moduli and vanishes with zero fluid modulus. Void ratio is updated once per global strain increment in the substepping route; current substep pressure is used in hardening.

## Finite-strain multiplicative plasticity

The local return now uses total three-dimensional deformation and accepted
plastic history. This is a different kinematic model from the infinitesimal
stress-rate branch. Plane strain embeds an out-of-plane unit total stretch;
axisymmetry supplies the actual hoop stretch.

Freeze accepted plastic history to build the trial elastic map. Resolve its positive stretches in one spectral frame, take their logarithms, and split trace from deviator before evaluating Hencky energy and its conjugate stress.

```math
\boldsymbol F=\boldsymbol F^e\boldsymbol F^{pl} \tag{MAT-66}
```

Here $`\boldsymbol F^e,\boldsymbol F^{pl}`$ are elastic/plastic factors. The accepted plastic factor is held fixed while building a trial elastic map.

```math
\boldsymbol F_{tr}^e=\boldsymbol F(\boldsymbol F_n^{pl})^{-1} \tag{MAT-67}
```

Here subscript $`n`$ denotes accepted history and $`tr`$ an uncommitted trial. Every global trial must start from this same accepted plastic state.

```math
\boldsymbol F_{tr}^e=U\operatorname{diag}(\sigma_1,\sigma_2,\sigma_3)V^T \tag{MAT-A2}
```

Here $`U,V`$ orthogonal trial singular-vector bases and $`\sigma_a>0`$ elastic stretches. Their logarithms define (MAT-68); these symbols are stretches, not principal Cauchy stresses.

```math
\epsilon_a^{tr}=\ln\sigma_a(\boldsymbol F_{tr}^e) \tag{MAT-68}
```

Here $`\sigma_a>0`$ are singular stretches and $`\epsilon_a^{tr}`$ principal elastic logarithmic trial strains, not Cauchy principal stresses. Their trace is $`\theta^{tr}`$, deviatoric vector $`\boldsymbol e^{tr}`$ and deviatoric norm $`\rho^{tr}`$.

```math
\theta^{tr}=\sum_{a=1}^3\epsilon_a^{tr} \tag{MAT-A3}
```

Here $`\epsilon_a^{tr}`$ three principal trial logarithmic strains and $`\theta^{tr}`$ their trace. It equals the logarithm of the positive trial elastic determinant.

```math
\boldsymbol e^{tr}=\boldsymbol\epsilon^{tr}-(\theta^{tr}/3)\boldsymbol1 \tag{MAT-A4}
```

Here $`\boldsymbol1`$ all-ones principal vector and $`\boldsymbol e^{tr}`$ traceless principal trial strain. This decomposition fixes the three-dimensional invariant normalization.

```math
\rho^{tr}=\|\boldsymbol e^{tr}\| \tag{MAT-A5}
```

Here $`\rho^{tr}`$ deviatoric strain norm and not mass density. On nonzero norm its normalized vector is the radial return direction used in (MAT-73).

```math
\psi_e=\mu\|\boldsymbol e^e\|^2+\tfrac12K(\theta^e)^2 \tag{MAT-69}
```

Here $`\boldsymbol e^e`$ returned principal deviatoric logarithmic strain and $`\theta^e`$ its trace. The density uses the elastic reference measure of this Hencky return.

```math
\boldsymbol\tau=2\mu\boldsymbol e^e+K\theta^e\boldsymbol1 \tag{MAT-70}
```

Here $`\boldsymbol\tau`$ is the principal logarithmic-strain-conjugate stress and $`\boldsymbol1`$ the all-ones principal vector. It is obtained by differentiating the quadratic elastic density.

### Associated Drucker--Prager and von Mises return

Write yield in the principal deviatoric-norm convention. Convert DP coefficients or von Mises hardening into that convention before solving consistency; inserting the associated flow correction into the active smooth surface gives the scalar multiplier and returned strain.

```math
f=\|\operatorname{dev}\boldsymbol\tau\|+\alpha\operatorname{tr}\boldsymbol\tau-\tau_y \tag{MAT-71}
```

Here $`\alpha`$ cone pressure coefficient and $`\tau_y`$ yield intercept in the deviatoric-norm convention. They differ by fixed invariant factors from the small-strain square-root-second-invariant convention.

```math
\alpha=\sqrt2\,\alpha_\phi/3 \tag{MAT-76}
```

Here $`\alpha_\phi`$ is the chosen small-strain DP pressure coefficient. Its matching intercept becomes $`\tau_y=\sqrt2k_\phi`$; use the same circumscribed/inscribed/middle cone in both mappings.

```math
\tau_y=\sqrt2k_\phi \tag{MAT-A7}
```

Here $`k_\phi`$ the Drucker–Prager square-root-second-invariant cohesion intercept and $`\tau_y`$ the corresponding deviatoric-norm intercept. Pair this conversion with (MAT-76).

```math
\tau_y^{VM}=\sqrt{2/3}(\sigma_y+H\overline\epsilon^{pl}) \tag{MAT-74}
```

Here von Mises sets cone coefficient to zero, $`\sigma_y`$ initial uniaxial yield stress, $`H`$ isotropic hardening modulus and $`\overline\epsilon^{pl}`$ equivalent plastic strain. The return denominator uses $`H_p=2H/3`$.

The von Mises multiplier gives the following equivalent plastic-strain increment:

```math
\Delta\overline\epsilon^{pl}=\sqrt{2/3}\Delta\gamma \tag{MAT-75}
```

Here the factor converts deviatoric-norm multiplier to the von Mises accumulated equivalent strain. It must match the hardening denominator and accepted history.

Substitute this increment into (MAT-74). Its two square-root conversion factors multiply to the hardening coefficient used in the consistency equation:

```math
H_p=2H/3 \tag{MAT-A6}
```

Here $`H`$ uniaxial von Mises isotropic hardening modulus and $`H_p`$ its contribution to the deviatoric-norm return denominator (MAT-72). The conversion follows from (MAT-74)–(MAT-75).

Let $`\Delta\gamma\geq0`$ be the unknown plastic multiplier on a smooth radial-return branch. Its associated flow correction is:

```math
\boldsymbol\epsilon^e=\boldsymbol\epsilon^{tr}-\Delta\gamma\boldsymbol m-\alpha\Delta\gamma\boldsymbol1 \tag{MAT-73}
```

Here $`\boldsymbol m=\boldsymbol e^{tr}/\rho^{tr}`$ for nonzero trial norm. It gives the returned elastic log strain; the plastic volumetric increment is three times cone coefficient times multiplier.

On the active surface, this correction reduces the deviatoric strain norm
by the multiplier and reduces its trace by three times the cone coefficient
times the multiplier. Insert those returned invariants into (MAT-70) and
then (MAT-71), including the hardening increment:

```math
2\mu(\rho^{tr}-\Delta\gamma)+3\alpha K(\theta^{tr}-3\alpha\Delta\gamma)-\tau_y-H_p\Delta\gamma=0 \tag{MAT-D1}
```

Here $`\rho^{tr},\theta^{tr}`$ are the trial logarithmic deviatoric norm and trace, $`\tau_y`$ the accepted yield intercept and $`H_p\Delta\gamma`$ its hardening increment. This equation assumes an active smooth branch with $`\Delta\gamma\leq\rho^{tr}`$; an inadmissible radial return uses the separate apex branch.

Collect terms in the multiplier and solve. An admissible elastic trial instead sets the multiplier to zero, producing the positive-part numerator below:

```math
\Delta\gamma=\frac{\max(2\mu\rho^{tr}+3\alpha K\theta^{tr}-\tau_y,0)}{2\mu+9\alpha^2K+H_p} \tag{MAT-72}
```

Here $`H_p`$ hardening contribution and $`\Delta\gamma`$ associated plastic multiplier on a smooth cone. Collect the multiplier terms in (MAT-D1) to obtain this scalar return. An apex branch replaces it when radial return would cross the cone tip.

The local associated incremental density collects returned elastic storage, plastic dissipation and hardening. Its smooth-cone form does not replace the separate apex return when radial projection crosses the tip.

```math
\psi_{inc}=\mu\|\boldsymbol e^e\|^2+\tfrac12K(\theta^e)^2+\tau_y\Delta\gamma+\tfrac12H_p(\Delta\gamma)^2 \tag{HEN-1}
```

Here $`\boldsymbol e^e,\theta^e`$ returned deviator/trace, $`\Delta\gamma`$ multiplier, $`\tau_y`$ accepted yield intercept and $`H_p`$ hardening coefficient. The last two terms are the associated incremental plastic dissipation/hardening contribution on the smooth return branch.

### Nonassociated Drucker--Prager and symmetric inner solves

Changing dilation changes the flow direction while the yield cone stays fixed. Insert that distinct direction into consistency to obtain the new denominator, returned strain and plastic volumetric increment.

Let $`\beta`$ be the flow-cone dilation coefficient while $`\alpha`$ remains the yield-cone coefficient. The flow correction becomes:

```math
\boldsymbol\epsilon^e=\boldsymbol\epsilon^{tr}-\Delta\gamma\boldsymbol m-\beta\Delta\gamma\boldsymbol1 \tag{MAT-78}
```

Here the flow coefficient controls volumetric plastic strain, while the yield coefficient controls consistency. At zero-dilation tensile apex, the cap needs a separate trace correction rather than division by zero dilation.

Substitute this flow into the active yield condition as in (MAT-D1). The trace correction now contains $`3\beta\Delta\gamma`$, so the denominator contains $`9\alpha\beta K`$; perfect plasticity removes the hardening term:

```math
\Delta\gamma=\frac{\max(2\mu\rho^{tr}+3\alpha K\theta^{tr}-\tau_y,0)}{2\mu+9\alpha\beta K} \tag{MAT-77}
```

Here $`\beta`$ is dilation coefficient obtained from the selected dilation-angle cone map. This is the perfect-plastic smooth-cone return; associated flow has equal yield/flow coefficients.

```math
\Delta\epsilon_v^{pl}=3\beta\Delta\gamma \tag{MAT-A8}
```

Here $`\beta`$ flow-cone dilation coefficient and $`\Delta\gamma`$ smooth return multiplier. Sum the three plastic principal-strain corrections to derive this volume increment; associated flow sets $`\beta=\alpha`$ and the tensile apex uses its separate return.

The returned elastic determinant fixes the trial plastic volume. Pull the returned local stress through accepted plastic history and that physical-volume factor; differentiate both when building the total physical tangent.

```math
J_{pl}(\boldsymbol F)=\det\boldsymbol F/\det\boldsymbol F_e^{returned} \tag{MAT-79}
```

Here $`J_{pl}`$ is trial plastic volume ratio consistent with the returned elastic map. It can change during global Newton even though accepted plastic history remains frozen.

```math
\boldsymbol P=J_{pl}\boldsymbol P_e(\boldsymbol F_{tr}^e)(\boldsymbol F_n^{pl})^{-T} \tag{MAT-80}
```

Here $`\boldsymbol P_e`$ is the returned local elastic-reference first Piola response. Pulling it through the accepted inverse plastic map and the physical plastic-volume factor gives total-reference stress. The total tangent must differentiate that volume factor as well as the local return.

The physical nonassociated tangent is generally nonsymmetric. Residual Newton
uses it without replacing physical force by a symmetric energy gradient.
Where a frozen associated inner potential is selected, a separate material
outer iteration refreshes plastic volume and isotropic shift until both physical
stress and volume agree. A symmetric inner Hessian alone is not that agreement.
Relaxing an outer update must not relax its unrelaxed physical stopping errors.

For a selected symmetric inner-potential route, define the frozen strain shift and plastic-volume predictor first. Solve the resulting inner density at fixed predictors, compare its volume and stress with the physical return, and only then relax the next predictor.

```math
\delta=\alpha\Delta\gamma-\Delta\varepsilon_v^{pl}/3 \tag{OUT-1}
```

Here $`\delta`$ isotropic strain shift in a symmetric associated inner potential, $`\alpha`$ yield coefficient and $`\Delta\varepsilon_v^{pl}`$ physical plastic volume increment. This is an outer predictor, not a change to the nonassociated flow law.

```math
W(\boldsymbol F;h_n)=\widehat J_{pl}\psi_{inc}(\boldsymbol F(\boldsymbol F_n^{pl})^{-1};h_n) \tag{OUT-7}
```

Here $`h_n`$ accepted constitutive history and $`\widehat J_{pl}`$ frozen outer volume predictor. Differentiating this density at fixed predictors gives the symmetric inner stress/tangent; physical nonassociated total stress and its volume derivative remain the separate response above.

```math
e_J=|\ln(J_{pl}^{candidate}/\widehat J_{pl})| \tag{OUT-2}
```

Here $`\widehat J_{pl}`$ frozen plastic-volume predictor and $`J_{pl}^{candidate}`$ returned physical value. This unrelaxed dimensionless error must converge.

```math
e_\tau=\|\boldsymbol\tau_{physical}-\boldsymbol\tau_{inner}\|/(2\mu) \tag{OUT-3}
```

Here $`\boldsymbol\tau`$ conjugate stress and $`\mu`$ shear modulus. Compare actual stresses as well as volume so equivalent capped-branch shifts do not create a false mismatch.

```math
\omega_k=\operatorname{clip}\left(-\omega_{k-1}\frac{\boldsymbol r_{k-1}^T\Delta\boldsymbol r_k}{\|\Delta\boldsymbol r_k\|^2},10^{-3},1\right) \tag{OUT-4}
```

Here $`\boldsymbol r_k`$ two-component unrelaxed predictor error (log volume ratio and isotropic-shift difference), $`\Delta\boldsymbol r_k`$ successive error difference and $`\omega_k`$ particle-local Aitken relaxation. Degenerate difference retains the previous relaxation; each attempt starts at one.

```math
\delta_{k+1}=\delta_k+\omega_kr_{k,2} \tag{OUT-5}
```

Here $`r_{k,2}`$ unrelaxed shift error. Relaxation changes the iteration path, not its required physical stress/volume agreement.

```math
\widehat J_{pl,k+1}=\widehat J_{pl,k}\exp(\omega_kr_{k,1}) \tag{OUT-6}
```

Here $`r_{k,1}`$ logarithmic volume mismatch. This multiplicative positive-volume update follows from adding the relaxed logarithmic error.

<a id="finite-strain-mcc-in-direct-mpm--abd"></a>

### Finite-strain MCC in MPM--ABD

Unlike frozen hardening, the coupled local MCC return solves elastic trace, deviatoric norm, consistency and preconsolidation evolution together. These four equations use one returned state and one local Jacobian.

```math
t-t^{tr}-\gamma(2p-p_c)=0 \tag{MAT-81}
```

Here $`t`$ is returned elastic logarithmic trace, $`t^{tr}`$ its trial value, $`\gamma`$ MCC multiplier, $`p`$ elastic compression-positive conjugate pressure and $`p_c`$ returned preconsolidation pressure.

```math
r(1+6G\gamma/M^2)-r^{tr}=0 \tag{MAT-82}
```

Here $`r,r^{tr}`$ returned/trial deviatoric logarithmic-strain norms, $`G`$ pressure-dependent shear modulus and $`M`$ critical-state slope.

```math
q^2/M^2+p(p-p_c)=0 \tag{MAT-83}
```

Here $`q`$ equivalent elastic shear stress from the pressure-dependent hyperelastic law. This is plastic consistency, solved with the trace/deviatoric equations rather than with a frozen hardening pressure.

```math
\ln(p_c/p_{c,n})-(t-t^{tr})/(\lambda^*-\kappa^*)=0 \tag{MAT-84}
```

Here $`p_{c,n}`$ accepted preconsolidation pressure and $`\lambda^*,\kappa^*`$ normalized compression/swelling indices. The trace difference is the compression-positive plastic volume increment in this return convention.

Solve these four coupled equations locally with Newton/backtracking; differentiate
the same local Jacobian for the algorithmic stress/history response. The total
plastic-volume factor is total determinant divided by the returned elastic
determinant. Local clipping branches remain part of the derivative; a selected
branch derivative does not make a yield switch globally smooth.

### State-dependent finite-strain Drucker--Prager

Freeze the prior compressive Cauchy pressure, but obtain trial void ratio from the changing total determinant. Their critical-state distance supplies the same state-dependent angles as above; substitute those angles into the finite-strain DP coefficients.

```math
p_n=\max[-K\ln(J_{e,n})/J_{e,n},1000\,\mathrm{Pa}] \tag{MAT-85}
```

Here $`J_{e,n}`$ accepted elastic determinant and $`p_n`$ previous compression-positive Cauchy pressure. It is frozen during the attempted global step; this is distinct from evolving trial conjugate pressure.

```math
e_{tr}=\operatorname{clip}[(1+e_n)J_{tr}/J_n-1,0.1,1.5] \tag{MAT-86}
```

Here $`e_n`$ accepted void ratio and $`J_n,J_{tr}`$ accepted/trial total determinants including hoop volume in axisymmetry. This finite-volume grain-conservation relation replaces the linear small-strain void update.

```math
e_c=e_{Tao}-\lambda_c[p_n/(101000\,\mathrm{Pa})]^\xi \tag{SD-1}
```

Here $`e_{Tao},\lambda_c,\xi`$ critical-state parameters and $`p_n`$ frozen prior Cauchy pressure defined above. This explicit reference pressure fixes the finite-strain state-law units.

Use the state-dependent critical void ratio and friction/dilation equations
above with this trial void ratio and frozen previous pressure. The finite-strain
DP return then uses evolving cone coefficients. Differentiate their trial-trace
dependence in both multiplier and returned strain, including the tensile-apex
branch and plastic-volume factor. Keeping those angles frozen in the tangent
would linearize a different local response. Void ratio, total volume and state
pressure are committed only after global acceptance.

Differentiate the evolving denominator and yield numerator through trial trace before differentiating returned principal strain. The separate tensile-apex derivative follows its evolving hydrostatic trace, rather than a constant-angle flat-apex approximation.

```math
D=2\mu+9K\alpha\beta \tag{SD-2}
```

Here $`D`$ smooth-return denominator, $`\alpha,\beta`$ evolving yield/flow coefficients and $`K,\mu`$ fixed elastic moduli. It is a scalar, not the strain-rate tensor.

```math
D^{\prime}=9K(\alpha^{\prime}\beta+\alpha\beta^{\prime}) \tag{SD-3}
```

Here primes differentiate coefficients with respect to trial logarithmic trace. The trial void ratio changes with trace; frozen prior pressure does not.

```math
\partial_j\gamma=\frac{2\mu m_j+3K(\alpha+t\alpha^{\prime})-\tau_y^{\prime}-\gamma D^{\prime}}{D} \tag{SD-4}
```

Here $`t`$ trial trace, $`m_j`$ normalized trial deviator component and $`\gamma`$ smooth plastic multiplier. Differentiate its numerator/denominator through the evolving coefficients to obtain this quotient.

```math
\partial_j\epsilon_i^e=\delta_{ij}-(m_i+\beta)\partial_j\gamma-\gamma\beta^{\prime}-\frac{\gamma}{\rho}(\delta_{ij}-1/3-m_im_j) \tag{SD-5}
```

Here $`\rho`$ nonzero trial deviator norm, $`\delta_{ij}`$ Kronecker identity and $`\epsilon_i^e`$ returned principal strain. Substitute the multiplier derivative into the returned strain and differentiate its normalized deviator to obtain the last term.

```math
\partial_j\epsilon_i^e=\tfrac13\partial_t[\tau_y/(3K\alpha)]\quad\text{on the tensile apex} \tag{SD-6}
```

Here the returned hydrostatic trace is the evolving apex trace. Its derivative need not vanish when cone coefficients depend on state; differentiating a constant-angle flat apex would be a different law.

### Stress, tangent, and state commit

After any successful local return, reconstruct elastic stretches in the trial spectral frame. The multiplicative identity then determines the accepted plastic map and its inverse-history representation. Commit neither until global physical-step acceptance.

```math
\boldsymbol F_{n+1}^e=U\operatorname{diag}(\exp\epsilon_a^e)V^T \tag{HEN-2}
```

Here $`U,V`$ the left/right singular bases of the trial elastic map and $`\epsilon_a^e`$ returned principal logarithmic strains. Exponentiate the returned strains in the same spectral frame before recovering accepted plastic deformation.

```math
\boldsymbol F_{n+1}^{pl}=(\boldsymbol F_e^{returned})^{-1}\boldsymbol F \tag{MAT-87}
```

Here this is the accepted plastic factor recovered from the multiplicative decomposition, not a trial mutation of $`\boldsymbol F_n^{pl}`$. The same return also advances hardening and preconsolidation variables.

```math
(\boldsymbol F_{n+1}^{pl})^{-1}=\boldsymbol F_{n+1}^{-1}\boldsymbol F_{n+1}^{e} \tag{MAT-A9}
```

Here $`\boldsymbol F_{n+1}`$ accepted total map and $`\boldsymbol F_{n+1}^e`$ returned elastic map from (HEN-2). Inverting the multiplicative decomposition gives this stored inverse-history form of (MAT-87).

## Rate-based fluid closures

These local EOS/rate models belong to compressible material updates. The
incompressible MAC pressure constraint is a different closure and must not be
combined with an extra EOS pressure update.

Integrate volumetric strain into thermodynamic pressure and add the selected artificial compression pressure separately. Combine pressure with Newtonian deviatoric rate stress. The Bingham alternative first computes its shear-rate invariant, then applies its stated apparent-viscosity cutoff.

```math
\Delta p=-(\rho/\rho_0)K_f\Delta t\operatorname{tr}\boldsymbol D \tag{MAT-96a}
```

Here $`\rho,\rho_0`$ current/reference fluid density, $`K_f`$ material bulk modulus and $`\Delta t`$ local step. This is the implemented incremental thermodynamic pressure relation. Newtonian and Bingham retain signed thermodynamic pressure, including negative gauge pressure during expansion. Newtonian stores its negative in `state_variables.pressure`; artificial viscosity is excluded from this history. There is no constitutive zero-pressure clamp or cavitation model in this update.
For explicit F-bar, the same pressure relation receives
$`\det(\Delta\overline{\boldsymbol F})-1`$ in place of
$`\Delta t\operatorname{tr}\boldsymbol D`$. This makes the pressure increment
consistent with the assumed finite-volume map; it is not a change to the native
density factor, viscosity, or bulk modulus. Newtonian artificial compression
pressure still uses the selected rate and remains outside the EOS history.


```math
q_{av}=\begin{cases}-\rho c_l\ell\operatorname{tr}\boldsymbol D+\rho c_q\ell^2(\operatorname{tr}\boldsymbol D)^2,&\operatorname{tr}\boldsymbol D<0,\\0,&\operatorname{tr}\boldsymbol D\geq0,\end{cases} \tag{MAT-96b}
```

Here $`q_{av}`$ artificial compressive pressure, $`\ell`$ configured element length and $`c_l,c_q`$ the configured dimensional linear/quadratic viscosity coefficients. Newtonian stress adds it to thermodynamic pressure while stored thermodynamic history excludes it.

```math
\boldsymbol\sigma=-p\boldsymbol I+2\mu_f\operatorname{dev}\boldsymbol D \tag{MAT-96}
```

Here $`p`$ compression-positive fluid pressure, $`\mu_f`$ dynamic viscosity and $`\boldsymbol D`$ symmetric velocity gradient. The Newtonian deviatoric stress is evaluated from the full three-dimensional trace, including the selected 2D embedding.

```math
\dot\gamma=\sqrt{2\boldsymbol D:\boldsymbol D} \tag{MAT-97}
```

Here $`\dot\gamma`$ is the Bingham shear-rate magnitude used by the implementation, with inverse-time units.

```math
\boldsymbol\tau_B=\begin{cases}2(\tau_y/\dot\gamma+\mu_f)\boldsymbol D,&\dot\gamma>\dot\gamma_c,\\\boldsymbol0,&\dot\gamma\leq\dot\gamma_c,\end{cases} \tag{MAT-98}
```

Here $`\tau_y`$ yield stress and $`\dot\gamma_c>0`$ critical-rate cutoff. The implementation additionally clears a returned shear tensor when half the sum of squared returned normal components is below squared yield stress; this is a cutoff apparent-viscosity approximation, not an exact rigid-plastic complementarity solve.

## Local discretization and computational sequence

The solver supplies the interpolated deformation/rate and quadrature measure.

| Branch / operation | Read and evaluate | Write and next consumer |
| --- | --- | --- |
| Rate 1: `compute_stress` / `compute_stress2d` | Solver velocity gradient and local step give strain/spin (MAT-15)–(MAT-17), (ELINC-1), respecting tensor/engineering shear conversion. | Local strain and rotation increments supplied to the selected `cores` integration routine, with accepted stress/history. |
| Rate 2: elastic predictor | Current model moduli define (ELINC-2), then form the elastic trial (MAT-23). LinearElastic adds the elastic increment first and applies the spin commutator (MAT-17) to that updated stress; the first-order rate equations alone do not prescribe a universal ordering for every material. | Trial stress and the model's invariants (MAT-18)–(MAT-20), ready for yield classification. Pure elasticity returns after its objective rotation/diagnostic update. |
| Rate 3: plastic return | Evaluate the selected yield/flow/state law, classify elastic/face/edge/apex/tension branches, then solve (MAT-21)–(MAT-26) with the corresponding history evolution. | Returned stress and trial history satisfying that branch's consistency. State-dependent strength/softening is evaluated at the state specified by its law, not frozen by an unrelated global iteration. |
| Rate 4: rate extensions | Granular relaxation computes plastic shear rate, inertial number and friction before solving (HEN-3), (MAT-45)–(MAT-48). Selected DP/MC/MCC rate extensions alternate frozen-strength return and pressure/rate consistency. | One converged local stress/history update. Local substeps/iterations do not accumulate the same physical history twice or imply an unimplemented global consistent rate tangent. |
| Hyperelastic response | `strain_energy_density`, `first_piola_stress`, `first_piola_tangent` read the same current total map. Use (MAT-8)–(MAT-14), (ELH-1)–(ELH-5), or (MR-1)/(GENT-4)/(HG-1) with (INV-7)–(INV-8). | Density, first Piola stress and its derivative for solver energy/force/tangent assembly. Invalid determinant or locking domain is rejected before evaluating a valid response. |
| Finite plastic 1: elastic trial | Indexed response callbacks combine the current total map with accepted plastic inverse (MAT-66)–(MAT-68), (MAT-A2)–(MAT-A5). | Trial singular frame and logarithmic trace/deviator; accepted plastic history is still unchanged. |
| Finite plastic 2: return and derivatives | Solve the associated DP/VM, nonassociated DP, four-equation MCC (MAT-81)–(MAT-84), or evolving state-dependent DP (SD-1)–(SD-6) return. Pull physical stress through the plastic-volume factor (MAT-79)–(MAT-80), differentiating the same return for its tangent. | Trial physical stress and algorithmic tangent used by each global residual assembly. Nonassociated physical response may be nonsymmetric even if a search matrix is projected. |
| Selected symmetric inner route | Freeze predictors, evaluate the inner density (OUT-1)–(OUT-3), solve global inner equilibrium, then recompute physical volume/stress errors (OUT-4)–(OUT-5) and relax by (OUT-6)–(OUT-7). | Updated outer predictors; continue until physical consistency passes. This refresh is not a substitute for the physical stress residual. |
| Surface / fluid alternatives | Surface maps form metric and area ratio (MAT-88)–(MAT-91), then membrane stress (LAW-1), (MAT-95). Fluid rate calls update pressure (MAT-96a)–(MAT-96b), then Newtonian or Bingham response (MAT-96)–(MAT-98). | The local stress/derivative in its declared measure. Bending and incompressible pressure projection belong to their owning solvers. |
| Final commit | After global acceptance, `commit_state` reconstructs the elastic factor (HEN-2) and plastic history (MAT-87), (MAT-A9), with the selected hardening/void/pressure variables. | Accepted state for the next step. Any global retry restores all corresponding state, not only particle position. |

## Solver references

- [MPM quadrature and time integration](../../mpm/README.md#mpm-theory-log)
- [FEM force and tangent assembly](../../fem/README.md#fem-theory-log)
- [IGA reference discretization](../../iga/README.md#iga-theory-log)
- [FEM–MPM coupled equilibrium](../../fempm/README.md)
- [IGA–MPM coupled equilibrium](../../igampm/README.md)
- [MPM–affine interface exchange](../../mpdem/README.md)
