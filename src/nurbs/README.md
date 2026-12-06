# NURBS and B-Spline Geometry: Basis Evaluation, Refinement, and Fitting

`src/nurbs` provides the geometry, basis, refinement, fitting, projection, and
optimization tools used by GeoTaichi's IGA and IGA-MPM modules. It can also be
used independently for curve, surface, and volume processing.

## Capabilities

- B-spline and rational NURBS curves, surfaces, and volumes.
- Basis values, first derivatives, and second derivatives in one to three
  parametric dimensions.
- Point evaluation, projection, inversion, distance, tangents, normals, and
  curvature-related derivatives.
- Knot insertion, refinement, and primitive operations.
- Primitive rectangles, rings, cubes, tubes, and cylinders.
- Global interpolation and least-squares/Gauss-Newton fitting.
- Point-cloud parameterization, boundary extraction, PCA, and multi-surface
  fitting helpers.
- ASAP and MIPS surface energies and control-point/weight optimization.

## Approximation problem and assumptions

NURBS represent geometry on a nondecreasing knot vector. Positive rational
weights give a nonnegative partition of unity and a control-hull bound. Shape
regularity additionally requires a nondegenerate surface metric or volume
Jacobian; positive weights alone do not prevent a folded patch. Geometry is
static here unless a consuming solver supplies time-dependent control points.

```math
N_{i,0}(u)=\begin{cases}1,&u_i\leq u<u_{i+1},\\0,&\text{otherwise},\end{cases} \tag{NURBS-1}
```

Here $`u`$ is a dimensionless parameter, $`u_i`$ knots and $`i`$ a basis index. The final parameter endpoint is assigned to the final active span.

Repeatedly substituting the lower-degree functions into the recursion below
constructs a degree-$`p`$ basis. A term with zero knot denominator is defined as
zero, including at repeated knots.

```math
N_{i,p}(u)=\frac{u-u_i}{u_{i+p}-u_i}N_{i,p-1}(u)+\frac{u_{i+p+1}-u}{u_{i+p+1}-u_{i+1}}N_{i+1,p-1}(u) \tag{NURBS-2}
```

Here $`p`$ is degree and $`N_{i,p}`$ the B-spline basis associated with knots $`u_i,\ldots,u_{i+p+1}`$.

```math
N_{i,p}^{\prime}(u)=\frac{pN_{i,p-1}(u)}{u_{i+p}-u_i}-\frac{pN_{i+1,p-1}(u)}{u_{i+p+1}-u_{i+1}} \tag{NURBS-3}
```

Here a prime differentiates with respect to $`u`$; all knots and basis functions are those of (NURBS-2). Higher derivatives follow by differentiating this relation again on each nonzero knot span.

## Spatial geometry and derivatives

For a surface, multiply two univariate bases; a volume uses three. A single
index $`A`$ below identifies one tensor-product control point.

```math
B_{ij}(u,v)=N_{i,p}(u)M_{j,q}(v) \tag{NURBS-4}
```

Here $`M_{j,q}`$ is the degree-$`q`$ basis in parameter $`v`$ and $`B_{ij}`$ a polynomial surface basis. The volume basis multiplies this by the corresponding basis in the third parameter.

```math
W(\boldsymbol\xi)=\sum_Aw_AB_A(\boldsymbol\xi),\qquad w_A>0 \tag{NURBS-5}
```

Here $`\boldsymbol\xi`$ collects the parameters, $`w_A`$ rational weights and $`W`$ their weighted polynomial denominator.

```math
R_A(\boldsymbol\xi)=\frac{w_AB_A(\boldsymbol\xi)}{W(\boldsymbol\xi)} \tag{NURBS-6}
```

Here $`R_A`$ is a rational basis and $`B_A,W,w_A`$ are defined by (NURBS-4)–(NURBS-5). Dividing the sum of numerators by their denominator proves that the $`R_A`$ sum to one.

```math
\boldsymbol x(\boldsymbol\xi)=\sum_AR_A(\boldsymbol\xi)\boldsymbol P_A \tag{NURBS-7}
```

Here $`\boldsymbol P_A`$ are physical control-point positions and $`\boldsymbol x`$ the represented curve, surface or volume position.

Apply the quotient rule to (NURBS-6), then substitute its derivative into
(NURBS-7). The first and second geometry derivatives follow without introducing
an independent interpolation law.

```math
R_{A,\alpha}=\frac{w_AB_{A,\alpha}}{W}-\frac{w_AB_AW_{,\alpha}}{W^2} \tag{NURBS-8}
```

Here a comma followed by $`\alpha`$ denotes a derivative with respect to parameter $`\xi_\alpha`$; $`W_{,\alpha}`$ is the weighted sum of $`B_{A,\alpha}`$.

```math
R_{A,\alpha\beta}=\frac{w_AB_{A,\alpha\beta}}{W}-\frac{w_A(B_{A,\alpha}W_{,\beta}+B_{A,\beta}W_{,\alpha}+B_AW_{,\alpha\beta})}{W^2}+\frac{2w_AB_AW_{,\alpha}W_{,\beta}}{W^3} \tag{NURBS-9}
```

Here $`\alpha,\beta`$ are parameter directions and all differentiated quantities are those of (NURBS-5)–(NURBS-8). The mixed derivative is evaluated within the active knot span.

```math
\boldsymbol x_{,\alpha}=\sum_AR_{A,\alpha}\boldsymbol P_A \tag{NURBS-10}
```

Here $`\boldsymbol x_{,\alpha}`$ is a geometry tangent and $`R_{A,\alpha}`$ comes from (NURBS-8); control points are held fixed during parameter differentiation.

```math
\boldsymbol x_{,\alpha\beta}=\sum_AR_{A,\alpha\beta}\boldsymbol P_A \tag{NURBS-11}
```

Here $`\boldsymbol x_{,\alpha\beta}`$ is a second geometry derivative; $`R_{A,\alpha\beta}`$ is (NURBS-9).

```math
\boldsymbol n=\frac{\boldsymbol x_{,u}\times\boldsymbol x_{,v}}{\|\boldsymbol x_{,u}\times\boldsymbol x_{,v}\|} \tag{NURBS-12}
```

Here $`\boldsymbol n`$ is an oriented surface normal and $`u,v`$ surface parameters. A zero cross product is a singular surface parameterization.

```math
\mathrm dA=\|\boldsymbol x_{,u}\times\boldsymbol x_{,v}\|\,\mathrm du\,\mathrm dv \tag{NURBS-13}
```

Here $`\mathrm dA`$ is physical surface area; the tangents are (NURBS-10). This factor converts parameter-space quadrature to physical quadrature.

```math
\mathrm dV=|\det[\boldsymbol x_{,u}\ \boldsymbol x_{,v}\ \boldsymbol x_{,w}]|\,\mathrm du\,\mathrm dv\,\mathrm dw \tag{NURBS-14}
```

Here $`u,v,w`$ are volume parameters and $`\mathrm dV`$ physical volume. The determinant must be nonzero, and its orientation must satisfy the consuming solid solver.

## Projection, refinement and fitting iterations

Projection is a constrained geometric minimization over the parameter domain,
not physical time integration. Differentiating its objective once and twice
using (NURBS-10)–(NURBS-11) gives (NURBS-16)–(NURBS-17).

```math
E(\boldsymbol\xi)=\tfrac12\|\boldsymbol x(\boldsymbol\xi)-\boldsymbol q\|^2 \tag{NURBS-15}
```

Here $`\boldsymbol q`$ is a query point, $`\boldsymbol\xi`$ a candidate parameter and $`E`$ half squared distance (length squared).

```math
g_\alpha=(\boldsymbol x-\boldsymbol q)\cdot\boldsymbol x_{,\alpha} \tag{NURBS-16}
```

Here $`g_\alpha`$ is component $`\alpha`$ of the objective gradient in parameter space. It vanishes at an interior closest point; a boundary minimizer instead satisfies the constrained optimality condition.

```math
H_{\alpha\beta}=\boldsymbol x_{,\alpha}\cdot\boldsymbol x_{,\beta}+(\boldsymbol x-\boldsymbol q)\cdot\boldsymbol x_{,\alpha\beta} \tag{NURBS-17}
```

Here $`H_{\alpha\beta}`$ is the exact parameter-space Hessian of (NURBS-15). The second term contains surface curvature and cannot be discarded in an exact projection derivative.

```math
\boldsymbol H\Delta\boldsymbol\xi=-\boldsymbol g \tag{NURBS-18}
```

Here $`\Delta\boldsymbol\xi`$ is a Newton parameter correction and $`\boldsymbol g,\boldsymbol H`$ are (NURBS-16)–(NURBS-17). Project the trial coordinates to the valid knot domain and compare distinct candidate minima; local Newton convergence does not prove a global closest point.

```math
\sum_iN_{i,p}(u)\boldsymbol P_i=\sum_i\widetilde N_{i,p}(u)\widetilde{\boldsymbol P}_i \tag{NURBS-19}
```

Here a tilde identifies basis/control points after knot insertion. The identity is the refinement invariant: knots and coefficients change together while geometry remains fixed. At multiplicity $`m`$, generic continuity is $`C^{p-m}`$.

```math
E_{\mathrm{fit}}(\boldsymbol P)=\tfrac12\sum_s\omega_s\left\|\sum_AR_A(\boldsymbol\xi_s)\boldsymbol P_A-\boldsymbol q_s\right\|^2 \tag{NURBS-20}
```

Here $`\boldsymbol q_s`$ are sample positions, $`\boldsymbol\xi_s`$ fixed sample parameters, $`\omega_s>0`$ fitting weights and $`\boldsymbol P`$ the unknown control points. Fitting weights are distinct from rational weights $`w_A`$.

Setting the derivative of (NURBS-20) with respect to control points to zero
gives the normal equations below. Unknown sample parameters require alternating
projection and coefficient updates; they are not fixed in that extended problem.

```math
(\boldsymbol N^T\boldsymbol\Omega\boldsymbol N)\boldsymbol P=\boldsymbol N^T\boldsymbol\Omega\boldsymbol Q \tag{NURBS-21}
```

Here $`N_{sA}=R_A(\boldsymbol\xi_s)`$ is the design matrix, $`\boldsymbol\Omega=\operatorname{diag}(\omega_s)`$, and rows of $`\boldsymbol Q`$ are the samples. A unique unconstrained solution requires sufficient design-matrix rank.

```math
\Psi_{\mathrm{ASAP}}=(\sigma_1-1)^2+(\sigma_2-1)^2 \tag{NURBS-22}
```

Here $`\sigma_1,\sigma_2`$ are singular values of a two-dimensional surface deformation map and $`\Psi_\mathrm{ASAP}`$ its implemented distortion density.

```math
\Psi_{\mathrm{MIPS}}=\frac{\sigma_1^2+\sigma_2^2}{\sigma_1\sigma_2},\qquad \sigma_1\sigma_2>0 \tag{NURBS-23}
```

Here $`\Psi_\mathrm{MIPS}`$ penalizes distortion of the same local surface map; positive singular values exclude a degenerate patch.

```math
\nabla_{\boldsymbol z}\Psi=\boldsymbol J_F^T\nabla_{\operatorname{vec}\boldsymbol F}\Psi \tag{NURBS-24}
```

Here $`\boldsymbol z`$ contains optimization variables, $`\boldsymbol F`$ the local deformation map and $`\boldsymbol J_F=\partial\operatorname{vec}\boldsymbol F/\partial\boldsymbol z`$ its Jacobian. The density is (NURBS-22) or (NURBS-23).

```math
\nabla^2_{\boldsymbol z}\Psi=\boldsymbol J_F^T\nabla^2_{\operatorname{vec}\boldsymbol F}\Psi\boldsymbol J_F,\qquad \boldsymbol F\text{ affine in }\boldsymbol z \tag{NURBS-25}
```

Here the Hessian and Jacobian are those of (NURBS-24). For a nonlinear map, the additional contraction of the density gradient with the second derivative of $`\boldsymbol F`$ is required. Spectral PSD projection changes the search matrix, not the density.

## Computational sequence

| Operation / stage | Read and evaluate | Write and next consumer |
| --- | --- | --- |
| 1. Basis coefficients | Locate the active nonzero knot span; evaluate (NURBS-1)–(NURBS-3), then tensor products and rational normalization (NURBS-4)–(NURBS-6). `coefficient` returns the active rational weights. | Active control indices and dimensionless basis values, with the final-endpoint convention applied before recursion. |
| 2. Point and derivative sampling | `single_point` contracts coefficients with control positions (NURBS-7). `coefficient_derivate` / `coefficient_second_derivate` apply (NURBS-8)–(NURBS-9), then `derivative` / `second_derivative` contract (NURBS-10)–(NURBS-11). | Position, tangents and curvature derivatives at the same parameter; derive normal/measure by (NURBS-12)–(NURBS-14) only for regular geometry. |
| 3. Closest-point iteration | `projection` evaluates distance (NURBS-15), parameter gradient/Hessian (NURBS-16)–(NURBS-17), then correction (NURBS-18), restricted to the valid parameter domain/free coordinates. | Candidate closest coordinates; compare span, edge and corner candidates before returning a closest point. Local convergence alone is not a global certificate. |
| 4. Refinement alternative | `insert_knot` / `refine_knot` update knots and homogeneous control coefficients together to satisfy (NURBS-19). | New basis/controls/weights representing the same geometry. Consumers rebuild their quadrature/contact caches; old basis indices cannot be reused unchanged. |
| 5. Fitting alternative | With sample parameters fixed, assemble the design matrix and weighted objective (NURBS-20), solve (NURBS-21), and update control positions. If parameters are unknown, project samples again and repeat. | New fitted geometry and residual; design rank/constraints determine uniqueness. |
| 6. Distortion optimization | Evaluate local deformation and density (NURBS-22) or (NURBS-23); pull gradient/Hessian through (NURBS-24)–(NURBS-25), then use the owning constrained optimizer. | Trial control/weight update. Reevaluate the actual density/domain at each trial; a PSD search matrix does not redefine that density. |

## Package layout

| Path | Responsibility |
| --- | --- |
| `Spline.py`, `SplineCurve.py`, `SplineSurface.py`, `SplineVolume.py` | Common curve/surface/volume state and validation |
| `BSplineCurve.py`, `BSplineSurface.py`, `BSplineVolume.py` | Non-rational B-spline implementations |
| `NurbsCurve.py`, `NurbsSurface.py`, `NurbsVolume.py` | Rational curve/surface/volume implementations |
| `Nurbs.py`, `NurbsBasis.py` | Span lookup and basis/derivative algorithms |
| `PrimitiveSurface.py`, `PrimitiveVolume.py`, `Rectangle.py`, `Ring.py`, `Cube.py`, `Tube.py`, `Cylinder.py` | Procedural NURBS primitives |
| `Operations.py` | Knot insertion, refinement, and geometry operations |
| `CurvePoints.py`, `SurfacePoints.py`, `Utilities.py` | Curve, surface, and point-cloud fitting workflows |
| `Energy.py`, `ASAP.py`, `MIPS.py`, `Optimization.py` | Geometry energies and optimization drivers |
| `element/` | IGA fitting quadrature, orientation constraints, and linear-element geometry helpers |
| `cnurbs/`, `core/` | Specialized and experimental geometry kernels |

## Primitive example

```python
import numpy as np
from src.nurbs.Cube import Cube

volume = Cube()
volume.set_parameters(start_point=[0.0, 0.0, 0.0], size=[2.0, 1.0, 0.5])
volume.generate_knot_u(degree=2, num_ctrlpts=7)
volume.generate_knot_v(degree=2, num_ctrlpts=5)
volume.generate_knot_w(degree=2, num_ctrlpts=3)
volume.generate_ctrlpts()
volume.generate_weights()

point = volume.single_point(0.5, 0.5, 0.5)
du, dv, dw = volume.derivative(0.5, 0.5, 0.5)
volume.refine_knot(density=[1, 1, 0])
```

For solver scenes, import the lazily exported primitives from `src.iga` and
append them to an IGA `Primitives` collection.

## Fitting

`Utilities.py` contains both direct interpolation and iterative approximation
tools. Choose the algorithm according to whether control-point count, knot
vectors, boundary points, and derivatives are prescribed. Fitting functions
use NumPy/SciPy host linear algebra because they are geometry preprocessing,
not a simulation stepping backend.

Point inversion and projection can be expensive on large point clouds. Cache
parametric coordinates when the geometry does not change.

### Four-corner planar fitting

`fit_surface_from_boundary` accepts one ordered, non-self-intersecting 2D
boundary loop. The last point may repeat the first. Supply four corner
coordinates with `corner_points`; each is snapped to the nearest boundary
sample. The first corner defines `(u, v) = (0, 0)`, and the remaining corners
are ordered counterclockwise along the loop. Clockwise input loops are
reoriented automatically. Four distinct corner samples are required.

```python
import numpy as np
from src.nurbs.Utilities import fit_surface_from_boundary, extrude_surface

boundary_points = np.array([
    [0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [2.0, 0.5],
    [2.0, 1.0], [1.0, 1.2], [0.0, 1.0], [0.0, 0.5],
])
corners = boundary_points[[0, 2, 4, 6]]
surface = fit_surface_from_boundary(
    boundary_points, corner_points=corners,
    degree=(2, 2), num_ctrlpts=(4, 4),
)
volume = extrude_surface(surface, vector=[0.0, 0.0, 0.2], degree=2)
```

Omitting `corner_points` opens a Matplotlib window for four corner picks.
Left click adds a point, right click undoes a pick, and middle click finishes.
Fewer than four picks cancel the operation. An interactive Matplotlib backend
is required; headless scripts should supply coordinates explicitly.
`get_boundary_categories` also accepts `corner_points`, while retaining its
existing `corner_index` argument.

Each edge is fitted by constrained least squares with fixed endpoints and
chord-length parameters. Opposite edges share degree and knots, and a Coons
blend fills the interior control net. The result is a `NurbsSurface` with
unit weights. This constructor rejects folded control cells or invalid
sampled spline Jacobians; it does not repair them or change the boundary
topology. Strongly concave domains may require another corner partition,
different resolution, or multiple patches.

### Orientation and iterative fitting

The three planar iterative fitters use `element/NurbsSurfaceElement.py` for
MIPS energy, gradients and Hessians over actual knot spans. Geometry
derivatives come from the spline's polynomial or rational basis, rather than
a bilinear approximation of its control points.

Along a control-point update, each sampled Jacobian is affine in the step
length, so its determinant is quadratic. The first positive zero limits the
step. This check includes both the real spline Jacobians and all four corner
orientations of every control quadrilateral. A step cannot pass through a
zero determinant even if its final determinant would be positive. Rejected
steps and projection failures restore the accepted control points and boundary
curves. The final spline is checked again before returning.

`validate_spline_jacobian(primitive)` returns the minimum sampled signed
Jacobian, raising `ValueError` for a nonpositive or nonfinite value. It supports
planar 2D patches and 3D volumes. Surface validation also requires an unfolded
control net. Each knot span is checked at Gauss points and a grid including
one-sided span endpoints. These finite samples are an IGA geometry check,
not a proof of positivity everywhere between samples.

### Extruded volumes

`extrude_surface(surface, vector, degree=1)` constructs the exact straight
sweep `V(u, v, w) = S(u, v) + w * vector`. A 2D source is embedded at `z=0`.
The source knots and rational weights are preserved, with `degree + 1`
control layers in the extrusion direction. The output is a `NurbsVolume`
that can be appended to a 3D IGA `Primitives` collection.

The vector must give positive signed volume Jacobians; in-plane, zero or
oppositely oriented extrusions raise `ValueError`. Extrusion validates the
volume before returning and leaves the source unchanged. Arbitrary fitting
of a solid from six boundary faces is not implemented by this workflow.

## Conventions and compatibility

- Set degree and knot vectors before assigning rational weights.
- Control-point ordering is part of the primitive contract and must match the
  corresponding `num_ctrlpts_u/v/w` values.
- Several historical public names, including `paramaterize`, retain their
  original spelling for compatibility.
- Exact circular primitives depend on rational weights; replacing all weights
  by one changes the geometry into a polynomial B-spline approximation.

## Tests

NURBS basis, refinement, geometry, and fitting tests are grouped under
`tests/unit/iga/geometry/` because IGA is the main production consumer.
