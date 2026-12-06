# Contact Mechanics for DEM, Barrier IPC, Friction, and Rolling Resistance

`src/physics_model/contact_model` owns scalar contact potentials, force laws,
friction regularizations, and history evolution shared by GeoTaichi solvers.
Solver READMEs retain search, geometric discretization, assembly, and time
integration, then link here instead of copying a constitutive law.

## Discrete contact kinematics and DEM laws

### Contact geometry

The interface law acts between material sites with a common spatial frame.
Normal gap is positive in separation and negative in penalty overlap. IPC
instead enforces strictly positive complete clearance. Penalty damping and
friction require relative velocity; a conservative normal potential requires
the raw derivative of its chosen gap. The law does not choose a global time
integrator or a collision search.

First fix a signed separation and one common application point. Their geometry determines both the relative velocity used by damping/friction and the force arms used by each body.

```math
\boldsymbol n=(\boldsymbol x_i-\boldsymbol x_j)/\|\boldsymbol x_i-\boldsymbol x_j\| \tag{CON-1}
```

Here $`i,j`$ label sphere centers and $`\boldsymbol n`$ points from $`j`$ to $`i`$. Coincident centers require an explicit degeneracy policy; this quotient is otherwise undefined.

```math
g=\|\boldsymbol x_i-\boldsymbol x_j\|-R_i-R_j \tag{CON-2}
```

Here $`R_i,R_j`$ are sphere radii and $`g`$ signed surface gap. Penetration $`\delta=\max(-g,0)`$ has length units.

```math
\boldsymbol x_c=\tfrac12(\boldsymbol x_i-R_i\boldsymbol n+\boldsymbol x_j+R_j\boldsymbol n) \tag{CON-3}
```

Here $`\boldsymbol x_c`$ is the symmetric common contact point between undeformed sphere surfaces. Both reaction moments must use this same point.

```math
\boldsymbol v_{rel}=\boldsymbol v_i+\boldsymbol\omega_i\times\boldsymbol r_i-\boldsymbol v_j-\boldsymbol\omega_j\times\boldsymbol r_j \tag{CON-4}
```

Here $`\boldsymbol r_i,\boldsymbol r_j`$ are arms from the respective centers to $`\boldsymbol x_c`$, $`\boldsymbol v`$ translational velocity and $`\boldsymbol\omega`$ spatial angular velocity. Continuum samples omit an independent rigid spin term.

```math
v_n=\boldsymbol v_{rel}\cdot\boldsymbol n \tag{CON-5}
```

Here $`v_n`$ is normal relative speed, negative for approach. Tangential velocity is obtained by removing this normal component.

```math
\boldsymbol v_t=(\boldsymbol I-\boldsymbol n\boldsymbol n^T)\boldsymbol v_{rel} \tag{CON-6}
```

Here $`\boldsymbol I`$ is spatial identity and $`\boldsymbol v_t`$ tangential relative velocity. The projector acts in the current contact plane.

A force acting with equal/opposite impulses changes relative motion according to the sum of inverse masses. Curvature enters Hertz contact through the analogous reciprocal-radius combination.

```math
m^*=(m_i^{-1}+m_j^{-1})^{-1} \tag{CON-7}
```

Here $`m_i,m_j`$ are the law’s translational contact masses and $`m^*`$ effective mass. An immovable wall has infinite mass; surface-quadrature consumers may supply a sample mass instead of whole-body mass.

```math
R^*=(R_i^{-1}+R_j^{-1})^{-1} \tag{CON-8}
```

Here $`R^*`$ is effective Hertz radius; a flat wall has infinite radius. It is not a general curvature formula for arbitrary deformable surfaces.

### Linear spring--dashpot--Coulomb law

Start with recoverable normal spring energy. Its penetration derivative is the elastic force; add a velocity-proportional opposing force and enforce unilateral repulsion.

```math
U_n=\tfrac12k_n\delta^2 \tag{WORK-1}
```

Here $`U_n`$ linear normal elastic potential and $`\delta`$ penetration. Its derivative gives the elastic part of the normal force.

```math
c_n=2\zeta_n\sqrt{m^*k_n} \tag{CON-10}
```

Here $`\zeta_n`$ is normal damping ratio. Tangential damping uses the same construction with tangential stiffness and its selected damping ratio.

```math
\zeta_n=-\ln e/\sqrt{\pi^2+(\ln e)^2}\quad(0<e\leq1) \tag{CON-11}
```

Here $`e`$ is restitution of an isolated linear underdamped collision; this formula does not imply identical restitution in a nonlinear multi-contact assembly.

```math
f_n=\max(0,k_n\delta-c_nv_n) \tag{CON-9}
```

Here $`k_n`$ normal stiffness (force/length), $`c_n`$ viscous coefficient (force time/length) and $`f_n`$ nonnegative repulsive force magnitude. Normal vector force is $`f_n\boldsymbol n`$. The clamp excludes artificial adhesion.

```math
\mathcal P_n^{vis}=-c_nv_n^2\leq0 \tag{WORK-2}
```

Here $`c_n\geq0`$ normal damping and $`v_n`$ relative normal speed. Dotting viscous force with its conjugate velocity gives nonpositive power before unilateral clipping.

Tangential response needs a transported elastic displacement rather than only the current gap. Advance that history once, form its spring/dashpot trial, then return the force to the Coulomb limit and update the elastic history consistently.

```math
\boldsymbol\xi_t^{tr}=R_c\boldsymbol\xi_t^n+\Delta t\boldsymbol v_t \tag{CON-12}
```

Here $`\boldsymbol\xi_t^n`$ stored tangential elastic displacement, $`R_c`$ transport into the current contact plane, $`\Delta t`$ physical step and $`tr`$ trial state. Projection/transport must remove a spurious normal component before friction evaluation.

```math
U_t=\tfrac12k_t\|\boldsymbol\xi_t\|^2 \tag{WORK-3}
```

Here $`U_t`$ tangential spring energy and $`\boldsymbol\xi_t`$ transported elastic history. Damping/sliding work is separate from this stored energy.

```math
c_t=2\zeta_t\sqrt{m^*k_t} \tag{CON-A8}
```

Here $`c_t`$ linear-law tangential viscous coefficient, $`\zeta_t`$ selected tangential damping ratio, $`m^*`$ contact effective mass and $`k_t`$ tangential stiffness. The Hertz–Mindlin trial instead uses its restitution-derived coefficient in (CON-A1).

```math
\boldsymbol F_t^{tr}=-k_t\boldsymbol\xi_t^{tr}-c_t\boldsymbol v_t \tag{CON-13}
```

Here $`k_t,c_t`$ are tangential stiffness and damping and $`\boldsymbol F_t^{tr}`$ trial tangential force. All terms lie in the contact plane.

```math
\boldsymbol F_t=\begin{cases}\boldsymbol F_t^{tr},&\|\boldsymbol F_t^{tr}\|\leq\mu_sf_n,\\\mu_df_n\boldsymbol F_t^{tr}/\|\boldsymbol F_t^{tr}\|,&\text{otherwise},\end{cases} \tag{CON-14}
```

Here $`\mu_s,\mu_d`$ are static/dynamic Coulomb coefficients. The nonzero sliding branch returns the force to the selected friction limit; zero normal load cannot sustain a tangential spring force.

```math
\boldsymbol\xi_t^{n+1}=-\boldsymbol F_t/k_t\quad\text{after sliding} \tag{CON-15}
```

Here the stored elastic history is returned using the consumer’s force-history convention. It is retained for surviving contacts and cleared when contact ends; an intermediate Newton trial must not permanently overwrite it.

### Hertz--Mindlin law

The local elastic contact assumes isotropic bodies and a small Hertz contact
patch relative to their curvature radii. Substitute the Hertz contact radius
into normal/tangential tangent stiffness, then use the same history/Coulomb
return with penetration-dependent stiffness.

Combine the two elastic compliances, then evaluate the penetration-dependent contact radius. Integrating the Hertz force gives its stored energy; differentiating that elastic force gives normal tangent stiffness.

```math
(E^*)^{-1}=(1-\nu_i^2)/E_i+(1-\nu_j^2)/E_j \tag{CON-16}
```

Here $`E_i,E_j`$ are Young moduli, $`\nu_i,\nu_j`$ Poisson ratios and $`E^*`$ effective normal modulus.

```math
(G^*)^{-1}=(2-\nu_i)/G_i+(2-\nu_j)/G_j \tag{CON-17}
```

Here $`G_i,G_j`$ are shear moduli and $`G^*`$ effective Mindlin shear modulus. For isotropy each shear modulus is Young modulus divided by twice one plus Poisson ratio.

```math
a=\sqrt{R^*\delta} \tag{CON-18}
```

Here $`a`$ is contact-patch radius, $`R^*`$ effective curvature radius and $`\delta>0`$ penetration.

```math
U_n=\tfrac8{15}E^*\sqrt{R^*}\delta^{5/2} \tag{CON-22}
```

Here $`U_n`$ is elastic contact energy. Integrating the Hertz elastic force from zero penetration gives this expression; viscous and sliding work are not stored in it.

```math
k_n=2E^*a \tag{CON-19}
```

Here $`k_n`$ is the derivative of Hertz elastic force with respect to penetration; it is not the force divided by penetration.

```math
k_t=8G^*a \tag{CON-20}
```

Here $`k_t`$ is tangential Mindlin trial stiffness; sliding is limited by the preceding Coulomb return.

Insert these tangent stiffnesses into the restitution-based normal and tangential trials. The Coulomb return above remains the final tangential operation.

```math
f_n=\max(0,\tfrac43E^*\sqrt{R^*}\delta^{3/2}-1.8257\zeta_n\sqrt{m^*k_n}\,v_n) \tag{CON-21}
```

Here the first term is Hertz elastic force and the second the implemented normal damping, with $`\zeta_n`$ obtained from restitution. The tangential trial uses the corresponding coefficient with $`k_t`$.

```math
\boldsymbol F_t^{tr}=-k_t\boldsymbol\xi_t^{tr}-1.8257\zeta_n\sqrt{m^*k_t}\boldsymbol v_t \tag{CON-A1}
```

Here $`k_t`$ penetration-dependent Mindlin stiffness, $`\boldsymbol\xi_t^{tr}`$ transported tangential trial displacement, $`\zeta_n`$ restitution-derived damping ratio, $`m^*`$ contact effective mass and $`\boldsymbol v_t`$ relative tangential velocity. Apply the same Coulomb return as (CON-14) after this trial.

### Explicit energy-conserving penalty law

The following name refers to a discrete contact work–potential identity. It
does not by itself make the global body integrator energy-conserving.

Choose the scalar penetration potential, differentiate it once for force and again for tangent, then apply the spatial gap chain rule. Dotting the resulting force with relative velocity gives the continuous work identity.

```math
U_n(\delta)=k_n\delta^\theta/\theta\quad(\theta\geq2) \tag{CON-23}
```

Here $`\theta`$ is selected power exponent and $`k_n`$ has units energy/length to that power. The ordinary linear-stiffness interpretation holds for exponent two.

```math
Q_n=k_n\delta^{\theta-1} \tag{CON-24}
```

Here $`Q_n=\partial U_n/\partial\delta`$ is the conservative gap-conjugate force magnitude. Differentiating again gives finite activation tangent for $`\theta\geq2`$.

```math
k_{tan}=k_n(\theta-1)\delta^{\theta-2} \tag{DG-1}
```

Here $`k_{tan}`$ derivative of power-law force with respect to penetration and $`\theta\geq2`$ exponent. Its activation limit is finite.

```math
\dot g=\boldsymbol v_{rel}\cdot\nabla g \tag{DG-2}
```

Here $`\nabla g`$ raw geometric gradient and $`\dot g`$ conjugate gap rate. Inserting the normal force into contact power gives $`Q_n\dot g`$.

```math
\boldsymbol F_n=Q_n\nabla g \tag{CON-25}
```

Here $`g`$ is the geometric gap and $`\nabla g`$ its raw gradient. Since active penetration decreases when gap increases, differentiating the potential with respect to position gives this repulsive force.

```math
\mathcal P_n+dU_n/dt=0 \tag{DG-3}
```

Here $`\mathcal P_n`$ conservative normal contact power. During active contact the penetration derivative is minus gap rate, proving exact continuous energy exchange even for a non-unit SDF gradient.

For a finite explicit step, advance stored penetration with the same gap rate used in contact work. Replace the instantaneous force by a potential difference quotient; substituting the power-law density gives its ordinary, equal-increment and linear-spring branches.

```math
\delta^{n+1}=\max(\delta^n-\dot g\Delta t,0) \tag{DG-6}
```

Here $`\dot g`$ is the same relative rate used in work. Opening beyond zero stored penetration ends spring contact; newly active histories start at zero.

Use the spring-history change as the work-conjugate increment. If opening clips the spring at zero in (DG-6), this increment covers only the unloading portion; it need not equal the full geometric $`\dot g\Delta t`$. Require the conservative work to balance the stored-energy change:

```math
\overline Q_n\Delta g+U_n(\delta^{n+1})-U_n(\delta^n)=0 \tag{CON-27}
```

Here $`\Delta g=-(\delta^{n+1}-\delta^n)`$ is the work-conjugate gap increment. Requiring zero conservative work plus stored-energy change gives this balance. Solve it for the unknown force to obtain (CON-26). The same relative gap rate must advance penetration history; newly active contact starts with zero stored spring energy.

```math
\overline Q_n=\frac{U_n(\delta^{n+1})-U_n(\delta^n)}{\delta^{n+1}-\delta^n}\quad(\delta^{n+1}\ne\delta^n) \tag{CON-26}
```

Here $`\overline Q_n`$ is the discrete-gradient force. At equal penetrations use the continuous derivative $`Q_n`$ to avoid division by zero.

```math
\overline Q_n=\frac{k_n}{\theta}\frac{(\delta^{n+1})^\theta-(\delta^n)^\theta}{\delta^{n+1}-\delta^n} \tag{DG-4}
```

Here this is the power-law substitution into the general discrete-gradient quotient. Equal penetrations use its derivative limit, rather than this zero-over-zero expression.

```math
\overline Q_n=k_n(\delta^n)^{\theta-1}\quad(\delta^{n+1}=\delta^n) \tag{CON-A2}
```

Here $`\overline Q_n`$ discrete-gradient normal force and $`k_n,\theta`$ power-law parameters. Take the derivative limit of (DG-4) at equal penetrations to obtain this finite branch.

```math
\overline Q_n=\tfrac12k_n(\delta^{n+1}+\delta^n)\quad(\theta=2) \tag{DG-5}
```

Here factoring the difference of two squared penetrations gives the exact linear-spring average force.

Damping is added after the conservative quotient. Its force times gap rate is nonpositive; unilateral clipping prevents adhesion. Tangential return and its spring energy complete the contact-work accounting. This identity assumes the same history increment and does not remove body-integrator error.

```math
Q_n^{vis}=-2\zeta_n\sqrt{m^*k_n}\dot g \tag{DG-7}
```

Here $`\zeta_n`$ damping ratio and $`m^*`$ selected effective mass. Its power is its force times gap rate and is nonpositive.

```math
\mathcal P_n^{vis}=-2\zeta_n\sqrt{m^*k_n}\dot g^2\leq0 \tag{CON-A3}
```

Here $`\dot g`$ conjugate gap rate and the coefficient is the one in (DG-7). Multiplying that viscous force by gap rate gives this dissipative power before unilateral clipping.

```math
Q_n^{tot}=\max(0,\overline Q_n+Q_n^{vis}) \tag{DG-8}
```

Here $`Q_n^{tot}`$ unilateral total normal magnitude. Clipping excludes adhesion; the conservative quotient and viscous contribution retain their separate work accounting.

```math
W_c+\Delta U_n+\Delta U_t=W_{vis}+W_{slip}\leq0 \tag{DG-9}
```

Here $`W_c`$ contact work under the law’s conjugate increment, $`\Delta U_n,\Delta U_t`$ stored-energy changes and the right side viscous/sliding dissipation. This statement assumes the matching history/return and work convention; it does not remove global time-integration error.

### Fluid-particle no-slip penalty law

This alternative keeps a penetration normal law but replaces tangential spring history by a prescribed fraction of one-step relative-momentum removal. Evaluate the normal branch before applying the tangential impulse.

```math
\boldsymbol F_n=[-k_ng-2\zeta_n\sqrt{m^*k_n}v_n]\boldsymbol n\quad(g<0) \tag{FLUIDC-1}
```

Here $`g`$ negative overlap, $`v_n`$ normal relative speed, $`\boldsymbol n`$ solid outward normal and $`k_n`$ normal stiffness. This stated fluid branch is distinct from assuming the DEM unilateral clamp without checking the consumer.

```math
\boldsymbol F_t=-m^*\alpha_s\boldsymbol v_t/\Delta t\quad(0\leq\alpha_s\leq1) \tag{CON-28}
```

Here $`\alpha_s`$ is the fraction of relative tangential momentum removed per step. Zero gives slip, one the full local one-step no-slip impulse. This branch has no tangential spring or Coulomb history; its normal branch uses the selected penetration spring/damping.

### Explicit finite-clearance logarithmic Barrier law

This explicit signed-gap law differs from the squared-distance IPC potential
below. Its admissible shifted gap must remain positive throughout the explicit
step; the logarithmic singularity does not automatically enforce that step bound.

Differentiate the shifted-gap potential for repulsion. Its current normal force then sets the displacement scale of the tangential smoothing profile; inserting that profile gives the regularized tangential force.

```math
U_b(\eta)=-A_c\kappa(\eta-D)^2\ln(\eta/D)\quad(0<\eta<D) \tag{CON-29}
```

Here $`\eta=g+c`$ is shifted signed gap, $`c>0`$ clearance shift, $`D=2c`$ activation gap, $`A_c`$ contact measure and $`\kappa`$ stiffness scale. The potential is zero above activation and unbounded as shifted gap approaches zero.

```math
f_n^{el}=A_c\kappa(\eta-D)[2\ln(\eta/D)-D/\eta+1] \tag{CON-30}
```

Here $`f_n^{el}=-\partial U_b/\partial\eta`$ is repulsive force conjugate to gap. Differentiate the potential, retaining both polynomial and logarithm derivatives, to obtain this expression.

```math
\xi_c=\mu f_n/(r_f\kappa A_c) \tag{CON-31}
```

Here $`r_f>0`$ is tangential stiffness ratio and $`\xi_c`$ smoothing displacement scale. If normal force or friction is zero the tangential force is zero without evaluating this quotient.

```math
q_f(s)=\begin{cases}s(2\xi_c-s)/\xi_c^2,&0\leq s<\xi_c,\\1,&s\geq\xi_c,\end{cases} \tag{CON-32}
```

Here $`s=\|\boldsymbol\xi_t\|`$ is tangential displacement magnitude. Force is opposite that displacement, with magnitude $`\mu f_nq_f(s)`$ and continuous zero-vector limit at zero.

```math
\boldsymbol F_t=-\mu f_nq_f(s)\boldsymbol\xi_t/s\quad(s>0) \tag{ROLL-1}
```

Here $`s`$ tangential history magnitude and $`q_f`$ explicit logarithmic-law smoothing profile. The continuous zero-vector limit is used at zero displacement.

### Rolling and twisting resistance

Relative angular velocity splits into normal-axis twisting and tangential
rolling. Their angular-displacement histories are transported with the contact
frame and advanced once per physical step.

```math
\boldsymbol\omega_{tw}=[(\boldsymbol\omega_i-\boldsymbol\omega_j)\cdot\boldsymbol n]\boldsymbol n \tag{ROLL-2}
```

Here $`\boldsymbol\omega_i,\boldsymbol\omega_j`$ spatial angular velocities. Subtract this normal-axis component from relative angular velocity to obtain rolling rate.

```math
\boldsymbol\omega_r=(\boldsymbol I-\boldsymbol n\boldsymbol n^T)(\boldsymbol\omega_i-\boldsymbol\omega_j) \tag{CON-A4}
```

Here $`\boldsymbol\omega_r`$ rolling rate, $`\boldsymbol n`$ current contact normal and $`\boldsymbol\omega_i,\boldsymbol\omega_j`$ spatial angular velocities. Subtracting the normal-axis twist (ROLL-2) gives this tangential component.

Transport and integrate the two angular histories in their respective subspaces. Form trial moments, apply their separate moment limits, and use the history-free rolling branch only when that model is selected.

```math
\boldsymbol M_r^{tr}=-k_r\boldsymbol\theta_r-c_r\boldsymbol\omega_r \tag{CON-33}
```

Here $`\boldsymbol\theta_r`$ rolling-angle history, $`\boldsymbol\omega_r`$ relative rolling rate and $`k_r,c_r`$ angular stiffness/damping. The twist branch uses its own analogous normal-axis quantities.

```math
\boldsymbol M_{tw}^{tr}=-k_{tw}\boldsymbol\theta_{tw}-c_{tw}\boldsymbol\omega_{tw} \tag{ROLL-3}
```

Here $`\boldsymbol\theta_{tw}`$ twisting-angle history and $`k_{tw},c_{tw}`$ twist stiffness/damping. Return the moment to its own limit $`\mu_{tw}R^*f_n`$ with consistent history.

```math
\|\boldsymbol M_r\|\leq\mu_rR^*f_n \tag{CON-34}
```

Here $`\mu_r`$ rolling coefficient and $`R^*f_n`$ moment scale. The twist branch has its own coefficient/limit. A history-free constant rolling torque acts opposite nonzero rolling rate at this limit; zero rate has zero directional torque.

```math
\|\boldsymbol M_{tw}\|\leq\mu_{tw}R^*f_n \tag{CON-A5}
```

Here $`\boldsymbol M_{tw}`$ returned twisting moment, $`\mu_{tw}`$ twisting coefficient, $`R^*`$ effective radius and $`f_n`$ normal force. This limit is separate from rolling resistance.

```math
\boldsymbol M_r=-\mu_rR^*f_n\boldsymbol\omega_r/\|\boldsymbol\omega_r\|\quad(\|\boldsymbol\omega_r\|>0) \tag{ROLL-4}
```

Here $`\boldsymbol\omega_r`$ rolling rate and $`\mu_r`$ history-free rolling coefficient. This constant opposing torque has zero directional value at zero rate.

## Incremental Potential Contact

### Barrier argument, clearance and spatial derivatives

Let the scalar argument be squared distance, so activation has squared-length
units. Contact geometry and sample measure are supplied by the consumer;
normalization belongs to the configured law coefficient.

```math
b(s)=\begin{cases}-\kappa(s-\widehat s)^2\ln(s/\widehat s),&0<s<\widehat s,\\0,&s\geq\widehat s,\\+\infty,&s\leq0,\end{cases} \tag{CON-35}
```

Here $`s`$ is squared gap argument, $`\widehat s>0`$ its activation value and $`\kappa`$ scalar stiffness coefficient. Its units depend on the geometric measure and any explicit consumer normalization.

For nonzero complete clearance, shift both the squared-distance argument and its activation value before evaluating the same scalar law. This preserves the domain and chain rule.

### Finite-clearance offset barrier

```math
s=d^2-d_{min}^2 \tag{CON-52}
```

Here $`d`$ is primitive distance and $`d_{min}\geq0`$ complete minimum clearance. Feasibility is $`d>d_{min}`$; this shift is distinct from squaring $`d-d_{min}`$.

```math
\widehat s=(d_{min}+\widehat d)^2-d_{min}^2 \tag{CON-53}
```

Here $`\widehat d>0`$ activation thickness beyond clearance. The shifted argument and activation must be used together in the same scalar law; consumer normalization may include $`\widehat d/\widehat s^2`$.

Differentiate the active scalar branch, multiply by the geometric contact coefficient, and sum active stencils. The written total-energy formula is its zero-clearance special case. Differentiating each summand through the actual geometry supplies the full force and Hessian.

```math
b^{\prime}(s)=-\kappa[2(s-\widehat s)\ln(s/\widehat s)+(s-\widehat s)^2/s] \tag{CON-36}
```

Here the derivative is with respect to squared-distance argument on its active branch. It is zero on the inactive branch.

```math
b^{\prime\prime}(s)=-\kappa[2\ln(s/\widehat s)+4(s-\widehat s)/s-(s-\widehat s)^2/s^2] \tag{CON-37}
```

Here $`b^{\prime\prime}`$ is the active second scalar derivative. Differentiating the preceding expression gives the three written terms.

```math
E_{contact}=\sum_{c\in\mathcal A}A_cb(d_c^2) \tag{CON-A6}
```

Here $`c`$ contact stencil, $`\mathcal A`$ active stencils, $`A_c`$ geometric coefficient and $`d_c`$ closest-feature distance. This is the zero-clearance composition; finite clearance uses (CON-52)–(CON-53) consistently in each summand.

```math
\nabla_qE_c=A_cb^{\prime}(s)\nabla_qs \tag{CON-38}
```

Here $`E_c=A_cb(s)`$ is contact energy, $`A_c`$ its fixed geometric coefficient during the derivative and $`\boldsymbol q`$ generalized coordinates. The derivative includes the consumer’s closest-feature/shape map.

```math
\nabla_q^2E_c=A_c[b^{\prime\prime}(s)\nabla_qs\nabla_qs^T+b^{\prime}(s)\nabla_q^2s] \tag{CON-39}
```

Here the first term is scalar barrier curvature and the second geometric distance curvature. Dropping the second term changes the tangent; a PSD projection changes the search operator but not the physical gradient.

### Oriented signed-gap form

A signed target needs an additional positive-gap domain restriction: squaring alone would erase penetration sign. Compose the barrier with squared signed gap, differentiate that composition twice, and then apply the generalized-coordinate chain rule.

```math
\overline b(g)=b(g^2)\quad(g>0) \tag{CON-40}
```

Here $`g`$ is oriented positive gap, with infinite energy for nonpositive gap. Squaring without this signed-domain restriction would incorrectly admit penetration.

```math
\overline b^{\prime}(g)=2g\,b^{\prime}(g^2) \tag{CON-41}
```

Here the derivative is with respect to signed gap. This chain-rule factor multiplies the raw gap gradient in generalized force.

```math
\overline b^{\prime\prime}(g)=2b^{\prime}(g^2)+4g^2b^{\prime\prime}(g^2) \tag{CON-42}
```

Here the second derivative follows by differentiating both factors in the preceding equation. The generalized Hessian additionally retains the gap’s own second derivative.

```math
\nabla E_c=A_c\overline b^{\prime}(g)\nabla g \tag{ORIENT-1}
```

Here $`A_c`$ fixed contact measure, $`g>0`$ signed gap and $`\overline b`$ squared-gap composition above. The derivative uses the raw gap gradient.

```math
\nabla^2E_c=A_c[\overline b^{\prime\prime}(g)\nabla g\nabla g^T+\overline b^{\prime}(g)\nabla^2g] \tag{ORIENT-2}
```

Here $`\nabla^2g`$ signed-gap geometry curvature. Differentiate (ORIENT-1) by the product/chain rules; retaining this term is necessary for an exact local Hessian.

A logarithmic endpoint cannot certify a finite motion segment. Continuous collision detection imposes the same complete-clearance domain along the full trial trajectory before a line search evaluates its endpoint.

```math
d_c(\boldsymbol q+\eta\Delta\boldsymbol q)>d_{min}\quad(0\leq\eta\leq\eta_{safe}) \tag{CON-A7}
```

Here $`\boldsymbol q`$ current coordinates, $`\Delta\boldsymbol q`$ proposed full motion, $`d_{min}`$ required clearance and $`\eta_{safe}`$ conservative CCD limit. Feasibility is required along the swept segment, not only at its endpoint.

### Regularized IPC friction

Integrate the smoothed speed profile over the physical step to define a lagged friction potential. Differentiating with respect to relative displacement, including the inverse-timestep speed factor, recovers the regularized Coulomb force. Sum these potentials only with normal load and frame frozen during the inner solve.

```math
\psi_\varepsilon(v)=\begin{cases}\Delta t(v^2/\varepsilon_v-v^3/(3\varepsilon_v^2)),&0\leq v<\varepsilon_v,\\\Delta t(v-\varepsilon_v/3),&v\geq\varepsilon_v,\end{cases} \tag{CON-45}
```

Here $`\psi_\varepsilon`$ is time-integrated regularized speed (length units). Differentiating with respect to relative displacement, whose speed derivative includes $`1/\Delta t`$, gives the Coulomb force profile in (CON-43)–(CON-44).

```math
f_1(v)=\begin{cases}v(2\varepsilon_v-v)/\varepsilon_v^2,&0\leq v<\varepsilon_v,\\1,&v\geq\varepsilon_v,\end{cases} \tag{CON-43}
```

Here $`v=\|\boldsymbol v_t\|`$ is tangential relative speed and $`\varepsilon_v>0`$ smoothing speed. The function joins sticking regularization to sliding without a discontinuous force.

```math
\boldsymbol F_t=-\mu\lambda_nf_1(v)\boldsymbol v_t/v\quad(v>0) \tag{CON-44}
```

Here $`\mu`$ is Coulomb coefficient and $`\lambda_n\geq0`$ total normal force including contact measure. Use the continuous zero-vector limit at zero speed; do not multiply normal measure twice.

```math
D_f=\sum_c\mu_c\lambda_{n,c}\psi_\varepsilon(v_c) \tag{CON-46}
```

Here $`c`$ labels contacts. In a lagged inner minimization normal force, tangent frame and closest-feature weights are frozen; an outer iteration refreshes them and checks equilibrium again.

### Fully implicit Stribeck friction

Current geometry and endpoint velocity now determine normal force and tangent
projection. Their derivatives are part of the force Jacobian; differentiating
a frozen-frame potential is insufficient.

Define the inverse-speed smoothing and Stribeck coefficient first. Their product defines radial resistance. Differentiate that product at fixed normal force, then include the normal-force differential to obtain the complete constitutive differential. Geometry supplies the remaining frame and closest-point derivatives.

```math
p(v)=\begin{cases}(2-v/\varepsilon_v)/\varepsilon_v,&v<\varepsilon_v,\\1/v,&v\geq\varepsilon_v,\end{cases} \tag{CON-47}
```

Here $`p(v)`$ is radial smoothing of inverse speed. The selectable stabilized alternative is reciprocal speed plus $`0.1\varepsilon_v`$ in its denominator; its derivative must match that selection.

```math
\chi(v)=\begin{cases}(2v/v_s+1)(v/v_s-1)^2,&0\leq v\leq v_s,\\0,&v>v_s,\end{cases} \tag{CON-48}
```

Here $`v_s>0`$ is Stribeck transition speed and $`\chi`$ dimensionless decay from static to dynamic friction.

```math
\mu_{eff}(v)=\mu_d+(\mu_s-\mu_d)\chi(v) \tag{CON-49}
```

Here $`\mu_s,\mu_d`$ are static/dynamic coefficients. This speed dependence is separate from near-zero radial smoothing.

```math
a(v,\lambda_n)=\lambda_n\mu_{eff}(v)p(v)+\mu_v \tag{CON-50}
```

Here $`a`$ is radial resistance coefficient and $`\mu_v`$ optional viscous tangential coefficient. Tangential force is opposite the resistance vector $`\boldsymbol\eta=a\boldsymbol v_t`$.

```math
a_v=\lambda_n[(\mu_s-\mu_d)\chi^{\prime}(v)p(v)+\mu_{eff}(v)p^{\prime}(v)] \tag{FRICD-1}
```

Here $`a_v`$ speed derivative at fixed normal force; $`\chi,p`$ are the selected Stribeck and radial profiles. Differentiate the product defining resistance coefficient to obtain both terms.

```math
d\boldsymbol\eta=[a\boldsymbol I+(a_v/v)\boldsymbol v_t\boldsymbol v_t^T]d\boldsymbol v_t+\mu_{eff}p\boldsymbol v_t\,d\lambda_n \tag{CON-51}
```

Here $`a_v`$ is the speed derivative at fixed normal force. The continuous radial limit is used at zero speed. The geometric consumer supplies differentials of tangential velocity, normal force, projector and moving closest coordinates.

### Distance diagnostics

Exact active distance and a conservative inactive lower bound are different
quantities. A broad-phase lower bound may certify inactivity or safe motion,
but it does not supply a physical active force. Continuous collision detection
keeps every trial trajectory strictly above the selected complete clearance;
the barrier’s singular endpoint alone does not prevent a finite trial jump
through contact.

## Local computation and state sequence

| Branch / operation | Read and evaluate | Write and next consumer |
| --- | --- | --- |
| 1. Geometry input | Current finite closest feature gives (CON-1)–(CON-8), or the consumer's SDF/mesh equivalent. | Gap, raw gradient, normalized direction, common point, relative velocity, effective mass/radius and measure in one frame. |
| Linear/Hertz normal trial | `_normal_force` uses current penetration/normal velocity and (CON-9)–(CON-11), or Hertz radius/stiffness (CON-16)–(CON-21). | Nonnegative normal force, stiffness and instantaneous elastic/viscous work terms. This output sets the tangential friction limit. |
| Tangential history and return | `_tangential_force` transports the previous overlap, forms (CON-12)–(CON-13), (CON-A1), (CON-A8), applies (CON-14), then rewrites stored overlap by (CON-15). | Tangential force and new elastic overlap. Advance it once per physical contact step; a diagnostic evaluation may evaluate force with history advancement disabled. |
| Discrete-gradient alternative | Advance penetration with the work-conjugate gap rate, evaluate (CON-26) or its equal-increment limit (CON-A2), then add damping/clipping (DG-6)–(DG-9). | Force and stored-work change satisfying (CON-27) for that same increment. The quotient cannot use a penetration change different from the history update. |
| Rolling/twisting or no-slip alternative | Split angular velocity/history before (CON-33)–(CON-34), (CON-A4)–(CON-A5); or apply the fluid no-slip branch (FLUIDC-1), (CON-28). | Additional couple or tangential impulse for the consumer's rigid/grid balance; these are selected closures, not automatically extra terms on every contact. |
| IPC scalar stage | `energy_term`, `grad_term`, `hess_term` evaluate one shifted scalar argument/range (CON-35)–(CON-37), (CON-52)–(CON-53). | Scalar energy and its first/two derivatives at current clearance; infeasible arguments do not produce a valid trial. |
| IPC spatial stage | Combine scalar derivatives with current distance gradient/Hessian by (CON-38)–(CON-39), or oriented (CON-40)–(CON-42), (ORIENT-1)–(ORIENT-2). | Complete local residual/Hessian. The consumer applies its full transpose site map and enforces the swept constraint (CON-A7). |
| IPC friction stage | Lagged friction freezes normal load/frame/closest weights and evaluates (CON-43)–(CON-46). Fully implicit friction reevaluates them and applies (CON-47)–(CON-51), (FRICD-1) plus the consumer's geometry differentials. | Lagged symmetric blocks or current generally nonsymmetric force/Jacobian. The owning nonlinear loop must use the corresponding acceptance and refresh sequence. |
| Final transfer and acceptance | The consumer scatters force and opposite reaction/couple using the same geometry map and measure, advances its mechanical solve, then accepts or restores the attempted step. | Accepted contact history and separate stored/friction/damping diagnostics. Search rebuilds transfer surviving history but do not integrate it. |

## Solver references

- [DEM contact geometry and rigid-particle balance](../../dem/README.md#2-contact-geometry-and-force-transfer)
- [FEM contact discretization](../../fem/README.md#contact)
- [FEDEM soft-particle coupling](../../fedem/README.md#soft-particle-contact)
- [FEM--MPM contact pullback](../../fempm/README.md#3-exact-mpm-grid-pullback)
- [IGA--MPM point--NURBS coupling](../../igampm/README.md#3-exact-direct-point--nurbs-coupling-derivatives)
- [MPM--DEM geometry and coupled contact](../../mpdem/README.md#1-explicit-mpm--dem-contact-kinematics)
