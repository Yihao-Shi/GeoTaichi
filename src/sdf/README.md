# Signed-Distance Geometry for Implicit Surfaces, Boolean Modeling, and Contact

`src/sdf` provides analytic and sampled signed-distance geometry used by DEM
templates, level-set bodies, mesh generation, contact, and cloth SDF energies.
Many primitives are re-exported directly from `geotaichi`.

## Capabilities

- Analytic 2D primitives such as circles, rectangles, lines, polygons, and
  text/image-derived shapes.
- Analytic 3D primitives such as spheres, boxes, cylinders, cones, tori,
  capsules, polyhedra, and superquadrics.
- Boolean union, intersection, difference, negation, blend, shell, dilation,
  and erosion.
- Translation, scale, rotation, repetition, twist, bend, and transition
  transforms.
- 2D-to-3D extrusion and revolution.
- Mesh/polyhedron-backed distance queries and sampled level-set grids.
- Surface-node generation and fast-marching support.

## Geometric problem and assumptions

A signed field describes a closed set with negative values inside. Exact signed
distance and a general implicit field are different objects: Boolean blends,
anisotropic scaling and non-isometric warps may preserve the zero set and sign
without preserving unit gradient. Normals require a nonzero gradient; exact
distance is not differentiable where several boundary points are equally close.

```math
d(\boldsymbol x)=\begin{cases}-\inf_{\boldsymbol y\in\partial\Omega}\|\boldsymbol x-\boldsymbol y\|,&\boldsymbol x\in\Omega,\\\inf_{\boldsymbol y\in\partial\Omega}\|\boldsymbol x-\boldsymbol y\|,&\boldsymbol x\notin\Omega,\end{cases} \tag{SDF-1}
```

Here $`\Omega`$ is the represented solid, $`\partial\Omega`$ its boundary, $`\boldsymbol x`$ the query position and $`d`$ signed distance (length).

```math
\|\nabla d\|=1 \tag{SDF-2}
```

Here $`\nabla d`$ is the spatial gradient of the exact distance (SDF-1); the identity holds at differentiable points, not at the medial axis.

```math
\boldsymbol n=\frac{\nabla\psi}{\|\nabla\psi\|},\qquad \|\nabla\psi\|>0 \tag{SDF-3}
```

Here $`\psi`$ is a differentiable negative-inside implicit field and $`\boldsymbol n`$ its outward unit normal. For exact distance, (SDF-2) makes the denominator one.

```math
\kappa=\nabla\cdot\boldsymbol n \tag{SDF-4}
```

Here $`\kappa`$ is the signed sum of principal curvatures (inverse length) with the normal convention in (SDF-3).

For a general implicit field, a local Newton projection uses the first-order
zero-field condition and a correction along its gradient:

```math
0\approx\psi(\boldsymbol x)+\nabla\psi(\boldsymbol x)\cdot\delta\boldsymbol x \tag{SDF-D1}
```

Here $`\delta\boldsymbol x=\boldsymbol x_\Gamma-\boldsymbol x`$ is the correction. The minimum-norm correction of this one linear constraint is parallel to $`\nabla\psi`$; substitute $`\delta\boldsymbol x=\eta\nabla\psi`$ and solve for $`\eta`$ to obtain (SDF-5). A nonzero gradient is required.

```math
\boldsymbol x_{\Gamma}\approx\boldsymbol x-\frac{\psi(\boldsymbol x)}{\|\nabla\psi(\boldsymbol x)\|^2}\nabla\psi(\boldsymbol x) \tag{SDF-5}
```

Here $`\boldsymbol x_\Gamma`$ is the projected position and $`\psi,\boldsymbol x`$ are as in (SDF-3). A closest-point guarantee requires the exact distance and a unique closest boundary point.

## Spatial constructions

The following primitives use physical lengths and nonsingular geometric data.
A capsule requires distinct segment endpoints; a box uses nonnegative half
sizes.

```math
d_{\mathrm{sphere}}(\boldsymbol x)=\|\boldsymbol x-\boldsymbol c\|-r \tag{SDF-6}
```

Here $`\boldsymbol c`$ is the sphere center and $`r>0`$ its radius; $`\boldsymbol x`$ is the query position.

```math
\boldsymbol q=|\boldsymbol x-\boldsymbol c|-\boldsymbol h \tag{SDF-7}
```

Here $`\boldsymbol c`$ is a box center, $`\boldsymbol h`$ its half sizes and $`|\cdot|`$ a componentwise absolute value. $`\boldsymbol q`$ measures coordinate-wise excess beyond the box.

```math
d_{\mathrm{box}}=\|\max(\boldsymbol q,\boldsymbol0)\|+\min(\max_kq_k,0) \tag{SDF-8}
```

Here $`\boldsymbol q`$ is (SDF-7) and $`k`$ a coordinate direction. The first term is exterior distance and the second the signed interior distance to the nearest face.

```math
\tau=\operatorname{clamp}\!\left(\frac{(\boldsymbol x-\boldsymbol a)\cdot(\boldsymbol b-\boldsymbol a)}{\|\boldsymbol b-\boldsymbol a\|^2},0,1\right) \tag{SDF-9}
```

Here $`\boldsymbol a,\boldsymbol b`$ are capsule-segment endpoints, $`\tau`$ its dimensionless closest-point coordinate and $`\operatorname{clamp}`$ projection to the stated interval.

```math
d_{\mathrm{capsule}}=\|\boldsymbol x-\boldsymbol a-\tau(\boldsymbol b-\boldsymbol a)\|-r \tag{SDF-10}
```

Here $`r`$ is capsule radius and $`\tau`$ comes from (SDF-9). Substituting the segment closest point into point distance gives this expression.

Negative-inside set operations follow from the sign tests. Each operation
below specifies an implicit field; the resulting sign is exact for the set
operation even when the field is not globally an exact Euclidean distance.

```math
d_{A\cup B}=\min(d_A,d_B) \tag{SDF-11}
```

Here $`d_A,d_B`$ are the fields of solids $`A,B`$; $`d_{A\cup B}`$ is their union field.

```math
d_{A\cap B}=\max(d_A,d_B) \tag{SDF-12}
```

Here $`d_{A\cap B}`$ is the intersection field and $`d_A,d_B`$ are the constituent fields.

```math
d_{A\setminus B}=\max(d_A,-d_B) \tag{SDF-13}
```

Here $`A\setminus B`$ removes solid $`B`$ from $`A`$; negating $`d_B`$ reverses its sign convention.

```math
d_{\neg A}=-d_A \tag{SDF-14}
```

Here $`\neg A`$ is the complement of $`A`$ and $`d_A`$ its original field.

```math
d_{\mathrm{dilate}}=d-r \tag{SDF-15}
```

Here $`r\geq0`$ is the outward offset distance and $`d`$ the original signed-distance field.

```math
d_{\mathrm{erode}}=d+r \tag{SDF-16}
```

Here $`r\geq0`$ is the inward offset distance and $`d`$ the original field.

```math
d_{\mathrm{shell}}=|d|-\tfrac12t \tag{SDF-17}
```

Here $`t>0`$ is shell thickness centered on the original zero set of $`d`$.

```math
\eta=\operatorname{clamp}\!\left(\tfrac12+\frac{d_B-d_A}{2k},0,1\right),\qquad k>0 \tag{SDF-18}
```

Here $`k`$ is smoothing length and $`\eta`$ the blend weight of fields $`d_A,d_B`$.

```math
d_{\mathrm{blend}}=\eta d_A+(1-\eta)d_B-k\eta(1-\eta) \tag{SDF-19}
```

Here $`\eta`$ is (SDF-18) and $`k`$ its smoothing length. Unlike a hard union, this blend changes geometry in the transition region.

```math
d_{\mathrm{translate}}(\boldsymbol x)=d(\boldsymbol x-\boldsymbol t) \tag{SDF-20}
```

Here $`\boldsymbol t`$ is a translation vector. The inverse coordinate map evaluates the original field at the translated query.

```math
d_{\mathrm{rotate}}(\boldsymbol x)=d(\boldsymbol R^T\boldsymbol x),\qquad \boldsymbol R^T\boldsymbol R=\boldsymbol I \tag{SDF-21}
```

Here $`\boldsymbol R`$ is an orthogonal rotation about the coordinate origin and $`\boldsymbol I`$ the identity. A rotation about another center also needs the corresponding translations.

```math
d_s(\boldsymbol x)=s\,d(\boldsymbol x/s),\qquad s>0 \tag{SDF-22}
```

Here $`s`$ is uniform scale. Multiplying the sampled value by $`s`$ restores physical distance units.

```math
d_{\boldsymbol s}(\boldsymbol x)=\min_k s_k\,d(\boldsymbol x\oslash\boldsymbol s),\qquad s_k>0 \tag{SDF-23}
```

Here $`\boldsymbol s`$ is a vector of axis scales and $`\oslash`$ componentwise division. This is a conservative distance-like field; it is exact under uniform scaling only.

```math
\boldsymbol w=(d_2(x,y),\ |z|-h/2) \tag{SDF-24}
```

Here $`d_2`$ is a planar field, $`h`$ extrusion height, and $`\boldsymbol w`$ combines planar and axial signed distances.

```math
d_{\mathrm{ext}}=\min(\max(w_1,w_2),0)+\|\max(\boldsymbol w,\boldsymbol0)\| \tag{SDF-25}
```

Here $`w_1,w_2`$ are the components of (SDF-24). The exterior corner distance and interior nearest-boundary distance combine as in the box construction.

```math
d_{\mathrm{rev}}(x,y,z)=d_2\!\left(\sqrt{x^2+y^2}-r_0,z\right) \tag{SDF-26}
```

Here $`d_2`$ is a meridional profile and $`r_0`$ its radial offset from the revolution axis. $`x,y,z`$ are physical Cartesian coordinates.

## Time dependence and computational sequence

| Stage / operation | Read and evaluate | Write and next consumer |
| --- | --- | --- |
| 1. Inverse coordinate map | `translate`, `rotate` and `scale` transform a world query to primitive coordinates by (SDF-20)–(SDF-23). | Local query and the distance scaling/derivative map. An anisotropic map retains its distance-like qualification rather than silently claiming exact Euclidean distance. |
| 2. Primitive scalar sample | The primitive `_distance` evaluates sphere (SDF-6), box excess/distance (SDF-7)–(SDF-8), or segment projection then capsule (SDF-9)–(SDF-10). Extrusion/revolution use (SDF-24)–(SDF-26). | Primitive negative-inside field value at the local query. Domain/degeneracy conditions are checked by the selected construction. |
| 3. Set composition | Combine constituent samples with (SDF-11)–(SDF-14); offsets/shells use (SDF-15)–(SDF-17), or compute the smooth blend weight before (SDF-18)–(SDF-19). | Final scalar implicit field and its sign. Blending/Boolean operations can change distance accuracy even when the intended set sign is correct. |
| 4. Differential geometry | Differentiate the actual composed field and its coordinate maps, normalize by (SDF-3), then evaluate curvature (SDF-4) or one projection step (SDF-5) if requested. | World normal/gradient or projected query. Contact elastic work uses the raw field gradient; replacing it by a unit normal assumes unit gradient. |
| 5. Grid/surface preprocessing | Sample this same field on the chosen grid or surface quadrature; any redistance is an explicit geometric preprocessing/update operation. | Sampled values/geometry consumed by LSDEM or soft-body contact. The body's owning mechanics controls when geometry is refreshed and accepted. |

## Package layout

| Path | Responsibility |
| --- | --- |
| `BasicShape.py` | Base shape state, normals, mass properties, and bounds |
| `MeshBased.py`, `pointcloud.py`, `Surface.py` | Mesh-backed, point-cloud, and sampled surface geometry |
| `SDF.py`, `SDF2D.py`, `SDF3D.py` | SDF base and 2D/3D boolean and transform APIs |
| `SDFs2D.py`, `SDFs3D.py` | Analytic primitives |
| `MultiSDF.py` | Boolean and smooth composition functions |
| `utils_2d.py`, `utils_3d.py`, `utils_2d_3d.py` | Geometric transforms |
| `LevelSetGrid.py` | Sampled distance-grid representation |
| `BuildSurfaceNode.py` | Surface sampling for level-set bodies |
| `mesh.py`, `FastMarchingMethod.py` | Mesh extraction and distance propagation |

## Example

```python
import numpy as np
from geotaichi import box, capped_cylinder, sphere

shape = sphere(radius=0.6, center=(0.0, 0.0, 0.0))
shape = shape | box(size=(0.8, 0.8, 0.8))
shape = shape - capped_cylinder(
    point1=(0.0, 0.0, -1.0), point2=(0.0, 0.0, 1.0), radius=0.15
)
shape = shape.translate((1.0, 0.0, 0.0)).rotate(
    np.pi / 6.0, vector=(0.0, 1.0, 0.0)
)

points = np.array([[1.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
distance = shape(points)
normal = shape._normal(points)
```

Boolean operators create composed SDF objects; they do not modify the input
objects in place.

## Evaluation and preprocessing

Analytic SDF evaluation is vectorized NumPy geometry and is primarily used
during scene/template preprocessing. Solver modules transfer sampled geometry
or compact primitive parameters into Taichi fields before stepping. Do not
call Python SDF evaluation inside a device time-step loop.

Mesh extraction requires finite samples. Blocks without a zero isosurface
produce no triangles; extraction failures, including allocation failures,
propagate to the caller rather than being treated as empty geometry.

Normals are evaluated through the existing `_normal()` interface. Although
the leading underscore is historical, it is currently the shared interface
used by geometry preprocessing and cloth SDF sampling.

## Sign and bounds

Most closed primitives follow the usual convention of negative distance
inside and positive distance outside. Half-space primitives define their sign
from the supplied normal. Boolean composition assumes compatible sign
conventions. Mesh-backed shapes should be watertight and consistently oriented
when inside/outside classification or mass properties are required.

SDF sampling resolution, smoothing, and bounding boxes directly affect
level-set contact quality and memory use.

## Tests

SDF behavior is exercised by DEM geometry, level-set, MPM soft-particle, FEM
cloth, and coupling tests rather than a single standalone test directory.
