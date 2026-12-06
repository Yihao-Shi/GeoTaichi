# Broad-Phase and Continuous Collision Detection for Computational Mechanics

`src/contact_detection` contains reusable broad-phase and continuous
contact-detection primitives. It is a low-level numerical package consumed by
DEM, FEM, MPM, affine-body, and coupling solvers; it is not a standalone
simulation facade.

## Package layout

| Path | Responsibility |
| --- | --- |
| `bounding_volume_hierarchy/` | AABB storage, Morton sorting, LBVH construction/refit, traversal helpers, and collision queries |
| `continuous_contact_detection/CCD.py` | Zero-thickness point/triangle, edge/edge, point/point, and linear-gap CCD primitives |
| `continuous_contact_detection/AdditiveCCD.py` | Finite-clearance point/triangle, edge/edge, point/point, linear-gap, and point/NURBS ACCD primitives |
| `continuous_contact_detection/PolynomialCCD.py` | Polynomial point/point and material-determinant feasibility queries |
| `continuous_contact_detection/THEORY.md` | Detailed CCD and ACCD mathematical derivation and robustness assumptions |

The production `MultiPatchLBVH` is shared by ordinary DEM/LSDEM/LSMPM,
AffineBody, FEDEM/FEMPM searches, FEM triangle contact and its coupled consumers,
and IGA--MPM surface/span control hulls.
Both build and refit, including particle-only prefix updates with fixed wall
batches, initialize leaf bounds and reduce internal bounds by tree depth in
device kernels. Each depth uses a separate kernel so all child bounds are
published before the parent layer reads them; arrival flags alone do not
establish that ordering. Python reads only the scalar maximum tree depth.
FEM retains PT/EE filtering and compact output around the shared LBVH. NURBS
and ABD queries use device-exported escape links for stackless traversal.
IPC regenerates the LBVH topology on device whenever it generates a new
current or swept candidate list. This applies to ABD, FEM triangle contact
and its implicit coupled consumers (FEM--ABD, FEM--MPM, and direct MPM--ABD), and
IGA--MPM surface/span queries. Each rebuild also refreshes topology-dependent
escape links and ABD homogeneous-body exclusion labels. An already prepared
swept candidate list may still serve backtracking along the direction it bounds;
reusing that list does not perform another broad-phase query.
Rebuilds follow candidate generation, including queries within a Newton
iteration; they are not restricted to the beginning of a time step.
The shared LBVH's explicit `refit` API remains available to non-IPC consumers.

Explicit DEM/LSDEM/LSMPM, FEDEM, FEMPM and FEM soft-particle searches use
`bvh_rebuild_interval` (a positive integer, default `1000`). The first query
builds the tree. Subsequent queries refit until at least that many solver steps
have elapsed since the last rebuild; the next query then rebuilds. Sparse
Verlet queries therefore cannot miss a rebuild by skipping an exact step
multiple. Reinitializing active primitive batches invalidates the tree schedule;
DEM detects changed active particle/wall counts and rebuilds all batches.
Static DEM wall batches remain fixed between such reinitializations.
This policy changes tree maintenance, not the displacement criterion for
updating Verlet candidates, and does not change IPC's per-query rebuild policy.

AABB precision
follows each consumer; no geometry sorting or tree construction runs on CPU.
Morton radix passes use stable 256-item chunk histograms and bucket/chunk
prefixes on device, avoiding a single thread walking every primitive. Sorting
preserves full 64-bit keys, primitive IDs, active batch boundaries and fixed
wall batches during prefix-only rebuilds.

## Broad-phase geometry and linear BVH theory

### 1. Geometric problem and assumptions

The problem is to conservatively find possible contacting primitives, then
bound the admissible fraction of a proposed motion. It has no independent
continuum balance or physical timestep. Broad-phase overlap permits a narrow
query; it does not imply contact. Coordinates, padding and clearance use the
same length unit. Degenerate triangles/edges and coincident keys require their
explicit classification/tie rule rather than division by a vanishing metric.

### 2. Spatial enclosure and hierarchy

Enclose each primitive by componentwise coordinate extrema and the required padding. Intersection of the resulting intervals is a necessary candidate condition:

```math
b_k^-=\min_ax_{a,k}-r \tag{CD-1}
```

Here $`a`$ labels primitive vertices/control points, $`k`$ a spatial component, $`r\geq0`$ padding and $`b_k^-`$ lower AABB bound. For positive-weight NURBS, the active control hull also conservatively bounds the curved primitive.

```math
b_k^+=\max_ax_{a,k}+r \tag{CD-2}
```

Here $`b_k^+`$ is the corresponding upper bound. Padding includes the requested interaction radius once; repeated expansion changes candidate work but must not change physical force.

```math
\max(b_{A,k}^-,b_{B,k}^-)\leq\min(b_{A,k}^+,b_{B,k}^+)\quad\text{for every }k \tag{CD-3}
```

Here $`A,B`$ are two boxes already expanded by their chosen padding. Interval intersection in every coordinate is exactly the AABB-overlap predicate.

For a rotated local box, maximize each world-coordinate projection over its signed local extents. This gives its world AABB half extents:

```math
\boldsymbol e_{AABB}=|\boldsymbol R|\boldsymbol e \tag{CD-4}
```

Here $`\boldsymbol R`$ rotates an oriented box, $`\boldsymbol e`$ its local half extents and the absolute value acts componentwise. Add/subtract the resulting half extent from the world center to obtain exact world AABB bounds.

Quantize box centroids and interleave their coordinate bits to obtain Morton ordering. Common-prefix lengths define radix-tree ranges; reducing child bounds then constructs the internal enclosures:

```math
\delta(i,j)=\operatorname{clz}(z_i\mathbin{\mathtt{xor}}z_j) \tag{CD-5}
```

Here $`z_i,z_j`$ are Morton codes formed by quantizing normalized box centroids and interleaving coordinate bits; $`clz`$ counts leading zero bits. A stable primitive-index tie rule resolves equal codes. Common-prefix ranges define the radix tree; each internal box is the union of its children.

## Continuous collision-detection theory

### 3. Proposed trajectory and polynomial collision candidates

A proposed Newton correction gives a normalized motion interval. Its parameter
is not the physical timestep and must not be integrated a second time.

```math
\boldsymbol x_a(\tau)=\boldsymbol x_a^0+\tau\Delta\boldsymbol x_a\quad(0\leq\tau\leq1) \tag{CD-6}
```

Here $`\boldsymbol x_a^0`$ is starting position and $`\Delta\boldsymbol x_a`$ proposed full endpoint motion. Affine controls or positive fixed-weight NURBS controls induce compatible trajectories.

Every linearly moving coordinate lies between its two endpoint coordinates. Taking extrema over both endpoints therefore gives conservative swept bounds:

```math
b_k^{-,sweep}=\min_a\min(x_{a,k}^0,x_{a,k}^0+\Delta x_{a,k})-r \tag{CD-7}
```

Here $`b_k^{-,sweep}`$ is lower swept bound. Linear vertex motion stays between endpoint coordinate extrema, proving the enclosure; a nonlinear rotating trajectory would need a different bound.

```math
b_k^{+,sweep}=\max_a\max(x_{a,k}^0,x_{a,k}^0+\Delta x_{a,k})+r \tag{CD-8}
```

Here $`b_k^{+,sweep}`$ is upper swept bound. Every intermediate primitive lies in this swept box under the preceding motion assumptions.

For two points, set their squared relative distance equal to squared clearance. Expanding the affine relative trajectory produces the quadratic coefficients:

```math
\|\boldsymbol r_0+\tau\Delta\boldsymbol r\|^2-d_{min}^2=0 \tag{CD-9}
```

Here $`\boldsymbol r_0`$ initial point separation, $`\Delta\boldsymbol r`$ relative endpoint motion and $`d_{min}`$ clearance. Expanding the dot product gives a quadratic root problem. Only roots within the proposed interval and consistent with the requested collision convention are admissible.

```math
a=\Delta\boldsymbol r\cdot\Delta\boldsymbol r \tag{CDB-1}
```

Here $`\Delta\boldsymbol r`$ relative full point motion and $`a`$ quadratic coefficient in (CD-9).

```math
b=2\boldsymbol r_0\cdot\Delta\boldsymbol r \tag{CDB-2}
```

Here $`b`$ linear coefficient and $`\boldsymbol r_0`$ initial relative vector. Expanding the squared norm gives this cross term.

```math
c=\boldsymbol r_0\cdot\boldsymbol r_0-d_{min}^2 \tag{CDB-3}
```

Here $`c`$ constant term for finite clearance; set clearance to zero for the zero-thickness polynomial.

A point–triangle or edge–edge zero-clearance event must also satisfy coplanarity. Substitute affine trajectories into the scalar triple product to obtain a polynomial of degree at most three:

```math
\boldsymbol o(\tau)\cdot[\boldsymbol a(\tau)\times\boldsymbol b(\tau)]=0 \tag{CD-10}
```

Here the three affine relative vectors are those of a point–triangle or edge–edge stencil. Their triple product is at most cubic. Coplanarity roots are only candidates: triangle barycentric coordinates or both segment coordinates must also lie in their finite domains. Identically coplanar motion requires a distance-based treatment.

After solving, check finite-feature membership and the allowed motion interval. In the special linear-gap case, solving for its zero gives:

```math
\tau_*=-g_0/\Delta g\quad(g_0>0,\ \Delta g<0) \tag{CD-11}
```

Here $`g_0`$ is initial positive linear gap and $`\Delta g`$ its full proposed change. This closing root is useful only if it lies within the proposed interval; nonclosing motion has no such positive crossing.

### 4. Relative-motion bounds and finite-clearance advancement

Distance can decrease no faster than a conservative relative-speed bound. For points this bound is exact; for point–triangle motion, convex interpolation of triangle velocities gives a maximum relative-vertex bound:

```math
L_{PP}=\|\Delta\boldsymbol x_0-\Delta\boldsymbol x_1\| \tag{CDB-4}
```

Here $`L_{PP}`$ exact bound for relative point motion over normalized trajectory time.

```math
L_{PT}=\max_{a\in\triangle}\|\Delta\boldsymbol x_p-\Delta\boldsymbol x_a\| \tag{CD-14}
```

Here $`p`$ is the point and $`a`$ triangle vertices. Every triangle point has a convex combination of vertex velocities, so the triangle inequality proves this conservative relative-motion bound.

Applying the triangle inequality gives a simpler sum-of-maxima alternative. The same convex-combination argument gives endpoint-pair and sum-of-maxima bounds for two edges:

```math
L_{PT}^{sum}=\|\Delta\boldsymbol p\|+\max_a\|\Delta\boldsymbol t_a\| \tag{CDB-5}
```

Here $`\Delta\boldsymbol p`$ point motion and $`\Delta\boldsymbol t_a`$ triangle vertex motions. Applying the triangle inequality to the relative bound gives this simpler conservative alternative.

```math
L_{EE}=\max_{a\in e_1,b\in e_2}\|\Delta\boldsymbol x_a-\Delta\boldsymbol x_b\| \tag{CD-15}
```

Here $`e_1,e_2`$ are two finite edges. Convex endpoint interpolation bounds the relative velocity of any two edge points by this endpoint-pair maximum.

```math
L_{EE}^{sum}=\max_a\|\Delta\boldsymbol a_a\|+\max_b\|\Delta\boldsymbol b_b\| \tag{CDB-6}
```

Here $`\boldsymbol a_a,\boldsymbol b_b`$ endpoint motions of the two edges. This sum-of-maxima bound is valid without assuming common translation cancels; the relative endpoint-pair bound can be tighter.

Positive, fixed rational NURBS weights also form a convex combination. Replacing triangle vertices by active controls therefore bounds point–NURBS relative speed even when the closest parameter moves:

```math
L_{PN}=\max_A\|\Delta\boldsymbol x_p-\Delta\boldsymbol P_A\| \tag{CD-16}
```

Here $`\boldsymbol P_A`$ are active NURBS controls with positive fixed rational weights. Nonnegative basis summing to one proves the point–NURBS bound, even when the closest parameter changes. Negative/changing weights invalidate this argument.

Evaluate excess clearance in a cancellation-safe squared-distance form. Insert a chosen relative-speed bound into the distance Lipschitz inequality and retain a positive fraction of the current excess:

```math
e(\tau)=\frac{d(\tau)^2-d_{min}^2}{d(\tau)+d_{min}} \tag{CD-12}
```

Here $`d(\tau)>d_{min}\geq0`$ is exact primitive distance and $`e`$ cancellation-safe excess clearance, mathematically equal to distance minus clearance. A positive initial excess is required.

```math
\Delta\tau=(1-\eta)e(\tau)/L\quad(0\leq\eta<1) \tag{CD-13}
```

Here $`L>0`$ bounds relative speed per normalized motion parameter and $`\eta`$ retained-gap fraction. From $`d(\tau+\Delta\tau)\geq d(\tau)-L\Delta\tau`$ the new excess is at least $`\eta e`$. Clamp the advance to the remaining interval; zero relative speed is a separate stationary branch.

Recompute exact closest geometry after each advance. Stationary motion uses its separate branch, and exhausted advancement iterations do not certify a clear endpoint.

### 5. Computational sequence and equation correspondence

| Stage / operation | Read and evaluate | Write and next consumer |
| --- | --- | --- |
| 1. Current or swept bounds | Primitive vertices/control hulls give (CD-1)–(CD-4); a proposed affine trajectory additionally gives (CD-6)–(CD-8). | Padded current/swept AABBs in physical coordinates; padding includes the requested interaction range once. |
| 2. BVH build/refit | Build Morton order, common-prefix ranges (CD-5) and leaf/internal child unions; refit updates bounds on an existing topology. | A conservative hierarchy. Tree completion and capacity must be checked before traversal. |
| 3. Candidate traversal | Apply interval overlap (CD-3) down the tree, with the consuming topology/body exclusions. | Candidate pairs only; neither overlap nor a stale pair history is an active-contact test. |
| 4. Exact finite geometry | Compute point/triangle/edge/curve closest feature and its finite-domain membership. Polynomial CCD expands (CD-9), (CDB-1)–(CDB-3), or (CD-10), solves admissible roots and rejects out-of-domain candidates. | Exact gap/closest branch or valid collision times. Identically coplanar and degenerate cases use their classified branch. |
| 5. Additive advancement alternative | Compute initial excess (CD-12), choose a proven motion bound (CDB-4), (CD-14)–(CD-16), or (CDB-5)–(CDB-6), then advance by (CD-13). | New trial trajectory fraction. Recompute the exact closest point and excess after each advance; stationary motion is separate. |
| 6. Return certificate | Take the earliest verified root or conservative safe fraction over candidates; report incomplete/invalid/capacity-exhausted queries as failure. | The owning line search combines the contact fraction with material admissibility. Reuse candidates only inside the swept enclosure that produced them. |

## Continuous collision detection

The public CCD functions are exported from
`continuous_contact_detection.__init__`:

- `point_point_ccd`
- `point_triangle_ccd`
- `edge_edge_ccd`
- `linear_gap_ccd`
- `point_point_accd`
- `point_triangle_accd`
- `edge_edge_accd`
- `linear_gap_accd`
- `point_nurbs_accd_increment`
- `point_point_quadratic_ccd`
- `deformation_gradient_ccd`
- `ccd_mode_parameters`

Except for the host-side mode normalizer, these are `@ti.func` building
blocks and must be called from a Taichi kernel or another Taichi function.
They operate on one stencil and do not allocate global candidate lists or
perform reductions.

```python
import taichi as ti
from src.contact_detection.continuous_contact_detection.CCD import point_point_ccd

toi = ti.field(dtype=ti.f64, shape=())

@ti.kernel
def compute_toi():
    p0 = ti.Vector([0.0, 0.0, 0.0])
    p1 = ti.Vector([1.0, 0.0, 0.0])
    dp0 = ti.Vector([0.75, 0.0, 0.0])
    dp1 = ti.Vector([0.0, 0.0, 0.0])
    toi[None] = point_point_ccd(p0, p1, dp0, dp1, 0.1, 50)
```

Ordinary CCD uses zero clearance. Its analytic label means polynomial
candidate roots plus primitive-domain validation, not an interval-arithmetic
rounding certificate. ACCD takes an explicit positive additive clearance and
returns zero when the initial stencil is already infeasible.
Callers own broad-phase candidates, the global minimum-TOI reduction, and the
accepted-step policy.

The point--NURBS ACCD bound uses the convex-hull property of positive NURBS
weights: `max_i ||dp-dP_i||` bounds the simultaneous relative motion of the
point and surface. It is used iteratively by IGA--MPM before the contact-aware
line search. IGA and MPM material
``ccd()`` methods are a different feasibility guard on the deformation
gradient determinant; they are not contact ACCD.

## BVH infrastructure

The BVH package provides AABBs, Morton codes, linear BVH construction, refit,
and specialized collision traversal. Base classes such as `Bvh` and `LBvh`
are infrastructure classes: concrete solvers usually provide primitive AABB
access and query kernels rather than instantiating the base class directly.

Several solver modules also contain specialized dynamic BVHs optimized for
their contact stencil and capacity model. Reuse those adapters when possible
instead of duplicating traversal logic.

FEM wraps its selected dynamic linked-cell or rebuilt-BVH backend in
`FEMCollisionCulling`. The backend returns conservative AABB overlaps; the
wrapper applies stitch exclusions, exact current-distance pruning or swept
conservative CCD, prefix-sum compaction, and minimum-step reduction. This
separation keeps `broad_phase` as a spatial-backend choice rather than using
the raw AABB list as the assembled contact set.

## Numerical conventions

- CCD returns a normalized step fraction in `[0, 1]`, or the documented
  no-impact sentinel for polynomial determinant queries.
- `ccd` uses zero collision thickness.
- `accd` uses the supplied additive thickness; `ccd_mode_parameters()` caps
  the public retained-gap fraction `eta` at 0.1.
- Point-triangle and edge-edge closest-point calculations reuse the shared IPC
  geometry functions in `src/physics_model/contact_model/ipc`.
- See `continuous_contact_detection/THEORY.md` for the analytic-polynomial and
  iterative-distance derivations and their robustness boundaries.

## Tests

CCD and LBVH tests are under `tests/unit/contact_detection/`. Higher-level
contact integration tests live with the FEM, DEM, MPM, and coupling modules.


## IPC solver precision defaults

Lagged IPC defaults separate the inner Newton correction from the outer
friction correction: Newton uses `1e-8`, friction uses `1e-7`.
ABD and FEM measure surface/nodal correction velocity in m/s; MPM and IGA-MPM
retain their represented-motion/strain correction measures. These are not
force residuals. The absolute linear residual default is `1e-14` for ABD and `1e-12` for FEM, FEM-ABD, FEM-MPM,
IPC-MPM and IGA-MPM. FEM and its ABD/MPM couplings, and IGA-MPM,
also default to a `1e-12` relative linear
threshold, so a large initial residual does not demand unattainable absolute
accuracy. FEM force checks retain their separate absolute/relative
criteria. Fully implicit friction retains its force-based convergence policy.

These are starting settings for float64 numerical work, not a scale-independent
accuracy guarantee. Explicit solver parameters override the defaults; no new
cross-parameter clipping is applied. Tune a case using its masses, time step,
conditioning and measured convergence. Fixed-count lagged friction remains
fixed-count; only convergence-driven mode requires the outer tolerance.
