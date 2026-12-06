# Structured Mesh Topology and Numerical Quadrature for Computational Mechanics

`src/mesh` contains structured mesh generators, connectivity utilities, and
Gaussian quadrature tables shared by MPM, FEM, level-set, and postprocessing
code. It is a lower-level utility package; solver-specific mesh normalization
remains in each solver module.

## Capabilities

- Structured quadrilateral and hexahedral meshes.
- Simplex quadrature tables.
- Rectangle and box mesh generation.
- Cell-to-node connectivity, face centers, face-to-cell maps, and
  boundary/internal face tags.
- Triangle, tetrahedron, rectangle, and tensor-product Gaussian quadrature.

## Main classes

| Class/file | Purpose |
| --- | --- |
| `QuadrilateralMesh` | Structured 2D cells and face topology |
| `HexahedronMesh` | Structured 3D cells and face topology |
| `GaussPointInTriangle` | Triangle and tetrahedron quadrature rules |
| `GaussPointInRectangle` | Tensor-product Gauss-Legendre rules |

Solver mesh input and boundary normalization are owned by
[`src/fem/generator/Mesh.py`](../fem/generator/Mesh.py). Unused JAX-dependent
mesh prototypes and the incomplete tetrahedral wrapper have been removed.

## Mathematical problem and assumptions

The mesh supplies geometry and quadrature, not a material law or time integrator.
Cells have positive measure and consistent node ordering. Tensor-product maps
must have a nonsingular Jacobian at the integration points; an inverted map is
an invalid element, not a negative quadrature weight.

```math
x_{\boldsymbol i,k}=x_{0,k}+(i_k-g)h_k,\qquad h_k>0 \tag{MESH-1}
```

Here $`\boldsymbol i`$ is a grid-node index, $`k`$ a coordinate direction, $`x_{0,k}`$ the coordinate origin, $`g`$ the ghost-layer offset and $`h_k`$ the grid spacing (length).

## Spatial maps and integration measures

For a quadrilateral or hexahedron, define corner signs from the ordered connectivity. Their tensor-product basis maps parent coordinates to the physical cell; differentiating that map gives the geometry Jacobian:

```math
N_a(\boldsymbol\xi)=2^{-d}\prod_{k=1}^{d}(1+s_{a,k}\xi_k),\qquad \boldsymbol\xi\in[-1,1]^d \tag{MESH-2}
```

Here $`d`$ is the spatial dimension, $`a`$ the corner index, $`s_{a,k}\in\{-1,1\}`$ its sign in direction $`k`$, and $`\boldsymbol\xi`$ the dimensionless parent coordinate.

```math
\boldsymbol x(\boldsymbol\xi)=\sum_a N_a(\boldsymbol\xi)\boldsymbol x_a \tag{MESH-3}
```

Here $`\boldsymbol x_a`$ is a physical corner position and $`\boldsymbol x`$ the interpolated physical position; $`N_a`$ is the basis in (MESH-2).

```math
\boldsymbol J(\boldsymbol\xi)=\sum_a\boldsymbol x_a\otimes\nabla_{\xi}N_a(\boldsymbol\xi) \tag{MESH-4}
```

Here $`\boldsymbol J=\partial\boldsymbol x/\partial\boldsymbol\xi`$ is the geometry Jacobian (length) and $`\nabla_\xi`$ differentiates in parent coordinates. This follows by differentiating (MESH-3).

A face’s arithmetic vertex centroid is a separate geometric sample, not a replacement for its integration rule:

```math
\boldsymbol x_f=\frac{1}{n_f}\sum_{a\in f}\boldsymbol x_a \tag{MESH-5}
```

Here $`f`$ is a face, $`n_f`$ its vertex count and $`\boldsymbol x_f`$ the arithmetic vertex centroid. It is not a general curved-face area centroid.

Change variables from the physical cell to the parent cell. Approximate each parent-coordinate integral by a one-dimensional Gauss rule and then take its tensor product:

```math
\int_{\Omega_e}f(\boldsymbol x)\,\mathrm dV=\int_{[-1,1]^d}f(\boldsymbol x(\boldsymbol\xi))|\det\boldsymbol J(\boldsymbol\xi)|\,\mathrm d\boldsymbol\xi \tag{MESH-6}
```

Here $`\Omega_e`$ is one physical cell, $`f`$ the integrand and $`\mathrm dV`$ physical volume (area in 2D). The absolute determinant changes measure; it does not make an inverted finite element admissible.

```math
\int_{-1}^1f(\xi)\,d\xi\approx\sum_{q=1}^nw_qf(\xi_q) \tag{GAUSS-1}
```

Here $`\xi_q,w_q`$ one-dimensional Gauss abscissae/weights and $`n`$ point count. Tensor products multiply directional weights; substituting the geometric change of variables gives (MESH-7).

```math
\int_{\Omega_e}f\,\mathrm dV\approx\sum_{q_1=1}^{n_1}\cdots\sum_{q_d=1}^{n_d}\left(\prod_{k=1}^{d}w_{q_k}\right)f(\boldsymbol x(\boldsymbol\xi_q))|\det\boldsymbol J(\boldsymbol\xi_q)| \tag{MESH-7}
```

Here $`n_k`$ is the number of Gauss points in direction $`k`$, $`\xi_{q_k}`$ its Gauss abscissa, $`w_{q_k}`$ its dimensionless weight and $`\boldsymbol\xi_q`$ the combined quadrature coordinate. A one-dimensional rule with $`n_k`$ points integrates polynomials through degree $`2n_k-1`$ exactly before a non-polynomial geometry/integrand is introduced.

Simplex tables use weights normalized to one, rather than to the reference
simplex measure. Their physical scaling is therefore:

```math
\int_{S_e}f\,\mathrm dV\approx |S_e|\sum_q w_qf\!\left(\sum_{a=0}^{d}\lambda_{q,a}\boldsymbol x_a\right),\qquad \sum_qw_q=1 \tag{MESH-8}
```

Here $`S_e`$ is a straight triangle or tetrahedron, $`|S_e|`$ its physical area or volume, and $`\lambda_{q,a}`$ barycentric coordinates of point $`q`$. The final barycentric coordinate is fixed by their sum being one.

## Time dependence

These maps and quadrature rules are static. A moving-mesh solver supplies the
positions at its own time level and must re-evaluate (MESH-3)–(MESH-7) when the
geometry changes; this module introduces no independent physical timestep.

## Computational sequence

| Stage / operation | Read and evaluate | Write and next consumer |
| --- | --- | --- |
| 1. Structured construction | `set_nodal_coords` evaluates grid coordinates (MESH-1); connectivity construction fixes corner ordering and face membership. | Node positions, ordered cells and boundary-face identifiers; face centroid (MESH-5) is only a geometric sample. |
| 2. Quadrature table | `create_gauss_point` chooses the 1D rule (GAUSS-1); `assemble2d` / `assemble3d` take tensor products of coordinates and weights. A simplex instead selects its normalized barycentric table. | Parent quadrature coordinates and dimensionless weights. Tensor and simplex normalizations must remain distinct. |
| 3. Geometry at a quadrature point | The consumer evaluates corner basis (MESH-2), physical point (MESH-3) and Jacobian (MESH-4). | Physical sample, gradient transform and measure; check orientation/nonzero determinant before using the map. |
| 4. Integrand and reduction | Evaluate the requested solver integrand at that sample and multiply by the Jacobian-weighted rule (MESH-6)–(MESH-7), or physical simplex measure (MESH-8). | Element integral for subsequent global assembly. |
| 5. Changed geometry | On a moving configuration the consumer updates positions and reevaluates the geometry-dependent map/measure; a reference-configuration formulation deliberately retains its reference data. | Geometry at the requested mechanical stage, rather than an unstated mixture of old and new coordinates. |

## Examples

```python
from src.mesh.QuadMesh import QuadrilateralMesh
from src.mesh.GaussPointInRectangle import GaussPointInRectangle

mesh = QuadrilateralMesh(
    nx=20,
    ny=10,
    dx=0.05,
    dy=0.05,
    ghost_cell=1,
)
print(mesh.node_connectivity.shape)
print(mesh.face_map["x"]["tags"])

quadrature = GaussPointInRectangle(gauss_point=(2, 2), dimemsion=2)
quadrature.create_gauss_point()
```

The parameter name `dimemsion` is retained in the quadrature API for backward
compatibility.

## Solver-specific meshes

- General FEM mesh import and procedural geometry are implemented in
  `src/fem/generator`.
- MPM background elements and adaptive grids are implemented in
  `src/mpm/elements`.
- NURBS patch topology is implemented in `src/nurbs` and `src/iga/generator`.

Use those higher-level packages when creating a solver scene; use `src/mesh`
when working directly with structured connectivity or integration rules.

## Tests

Quadrature tests are under `tests/unit/mesh/`. Structured mesh behavior is
also exercised by MPM and level-set tests.
