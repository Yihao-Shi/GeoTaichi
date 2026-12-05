"""Physical spline walls preserve partition, affine fields, and their gradients."""

from types import SimpleNamespace

import numpy as np
import pytest
import taichi as ti

from src.mpm.elements.BSplineBoundary import BSplineBoundary, validate_bspline_planes
from src.utils.ShapeFunctions import shape_bspline_q, g_shape_bspline_q, shape_bspline_c, g_shape_bspline_c


def _check_regular_wall(dimension, cubic, upper):
    from src.mpm.boundaries.BoundaryConstraint import BoundaryConstraints

    if dimension == 2:
        from src.mpm.elements.QuadrilateralElement4Nodes import QuadrilateralElement4Nodes as Element
    else:
        from src.mpm.elements.HexahedronElement8Nodes import HexahedronElement8Nodes as Element

    nodes, h, wall = 11, 0.1, 0.7 if upper else 0.3
    element = object.__new__(Element)
    element.gridSum = nodes**dimension
    element.gnum = ti.Vector([nodes] * dimension)
    element.grid_size = ti.Vector([h] * dimension)
    element.element_type = "Q4N2D" if dimension == 2 else "Q8N3D"
    element.boundary_type = ti.Vector.field(dimension, ti.u8, shape=(element.gridSum, 2))
    element.boundary_flag = ti.field(ti.u8, shape=element.gridSum * 2)
    lower, high, point, normal = np.zeros(dimension), np.ones(dimension), np.zeros(dimension), np.zeros(dimension)
    point[-1], normal[-1] = wall, 1 if upper else -1
    boundary = BoundaryConstraints()
    boundary.grid_layer = 2
    boundary.bspline_wall_regions = [(lower, high, point, normal, 0, 1)]
    simulation = SimpleNamespace(
        shape_function="CubicBSpline" if cubic else "QuadBSpline",
        isTHB=False,
        dimension=dimension,
        domain=ti.Vector([1.0] * dimension),
    )
    boundary.set_boundary_types(simulation, element)

    width = 4 if cubic else 3
    positions = np.full((6, dimension), 0.55)
    positions[:, -1] = wall + (-1 if upper else 1) * np.array([0, 1e-9, 0.025, 0.05, 0.075, 0.125])
    samples = ti.Vector.field(dimension, ti.f64, shape=6)
    samples.from_numpy(positions)
    weights = ti.field(ti.f64, shape=(6, width**dimension))
    gradients = ti.Vector.field(dimension, ti.f64, shape=(6, width**dimension))
    coordinates = ti.Vector.field(dimension, ti.f64, shape=(6, width**dimension))
    value, derivative = (shape_bspline_c, g_shape_bspline_c) if cubic else (shape_bspline_q, g_shape_bspline_q)

    @ti.kernel
    def evaluate():
        for p, local in weights:
            base = ti.cast(ti.floor(samples[p] / h - (1.0 if cubic else 0.5)), ti.i32)
            remainder, node_id, stride = local, 0, 1
            position = ti.Vector.zero(ti.f64, dimension)
            for d in ti.static(range(dimension)):
                index = base[d] + remainder % width
                remainder //= width
                node_id += index * stride
                stride *= nodes
                position[d] = index * h
            types = element.boundary_type[node_id, 0]
            shape, grad = ti.Vector.zero(ti.f64, dimension), ti.Vector.zero(ti.f64, dimension)
            for d in ti.static(range(dimension)):
                shape[d] = value(samples[p][d], position[d], 1 / h, int(types[d]))
                grad[d] = derivative(samples[p][d], position[d], 1 / h, int(types[d]))
            weight = 1.0
            for d in ti.static(range(dimension)):
                weight *= shape[d]
            weights[p, local] = weight
            for d in ti.static(range(dimension)):
                g = grad[d]
                for k in ti.static(range(dimension)):
                    if k != d:
                        g *= shape[k]
                gradients[p, local][d] = g
            coordinates[p, local] = position

    evaluate()
    N, B, x = weights.to_numpy(), gradients.to_numpy(), coordinates.to_numpy()
    np.testing.assert_allclose(N.sum(axis=1), 1, atol=1e-14)
    np.testing.assert_allclose(B.sum(axis=1), 0, atol=2e-13)
    np.testing.assert_allclose(np.einsum("pi,pid->pd", N, x), positions, atol=2e-14)
    np.testing.assert_allclose(
        np.einsum("pid,pik->pdk", B, x), np.broadcast_to(np.eye(dimension), (6, dimension, dimension)), atol=2e-13
    )
    assert np.min(N) > -1e-14
    velocity = x[..., -1] - wall
    velocity[(x[..., -1] - wall) * normal[-1] >= -1e-12] = 0
    np.testing.assert_allclose(np.sum(N * velocity, axis=1), positions[:, -1] - wall, atol=2e-14)
    np.testing.assert_allclose(np.sum(B[..., -1] * velocity, axis=1), 1, atol=2e-13)
    # A boundary on body zero must not alter a second material grid.
    logical = int(round(wall / h)) * nodes ** (dimension - 1) + 5
    assert element.boundary_type[logical, 1][-1] == 0

    # Exercise the cached basis consumed by native explicit and implicit engines.
    element.grid_nodes, element.influenced_node = width**dimension, width
    element.igrid_size = 1.0 / element.grid_size
    element.shape_function, element.grad_shape_function = value, derivative
    element.calLength = ti.Vector.field(dimension, ti.f64, shape=2)
    element.calLength.fill(ti.Vector([h if cubic else h / 2] * dimension))
    element.node_size = ti.field(ti.u8, shape=6)
    element.LnID = ti.field(ti.i32, shape=6 * width**dimension)
    element.shape_fn = ti.field(ti.f64, shape=6 * width**dimension)
    element.dshape_fn = ti.Vector.field(dimension, ti.f64, shape=6 * width**dimension)
    particle = ti.Struct.field({"x": ti.types.vector(dimension, ti.f64), "bodyID": ti.u8}, shape=6)
    particle.x.from_numpy(positions)
    count = ti.field(ti.i32, shape=1)
    count[0] = 6
    element.calc_shape_fn_spline(count, particle)
    cached_N = element.shape_fn.to_numpy().reshape(6, -1)
    cached_B = element.dshape_fn.to_numpy().reshape(6, -1, dimension)
    ids = element.LnID.to_numpy().reshape(6, -1)
    cached_x = np.stack([(ids // nodes**axis) % nodes * h for axis in range(dimension)], axis=-1)
    np.testing.assert_allclose(cached_N.sum(axis=1), 1, atol=2e-14)
    np.testing.assert_allclose(cached_B.sum(axis=1), 0, atol=2e-13)
    np.testing.assert_allclose(
        np.einsum("pid,pik->pdk", cached_B, cached_x),
        np.broadcast_to(np.eye(dimension), (6, dimension, dimension)),
        atol=2e-13,
    )


@pytest.mark.isolated_dimension(2)
@pytest.mark.parametrize("cubic", [False, True])
@pytest.mark.parametrize("upper", [False, True])
def test_internal_wall_basis_2d(taichi_runtime, cubic, upper):
    _check_regular_wall(2, cubic, upper)


@pytest.mark.isolated_dimension(3)
@pytest.mark.parametrize("cubic", [False, True])
@pytest.mark.parametrize("upper", [False, True])
def test_internal_wall_basis_3d(taichi_runtime, cubic, upper):
    _check_regular_wall(3, cubic, upper)


def test_cut_walls_are_not_silently_rounded():
    lower, upper, normal = np.zeros(2), np.ones(2), np.array([0.0, -1.0])
    with pytest.raises(ValueError, match="align with the grid"):
        validate_bspline_planes([(lower, upper, np.array([0.0, 0.35]), normal, 0, 1)], np.array([0.1, 0.1]))
    with pytest.raises(ValueError, match="at least three grid cells"):
        validate_bspline_planes([], np.full(2, 0.1), domain=np.full(2, 0.2))


@pytest.mark.parametrize("normal,sign", [([0.0, -1.0], None), (-1, None), ("Negative Y", None), ([0.0, 1.0], -1)])
def test_wall_registration_preserves_normal_input_forms(normal, sign):
    from src.mpm.boundaries.BoundaryConstraint import BoundaryConstraints

    boundary = BoundaryConstraints()
    sims = SimpleNamespace(dimension=2, domain=np.ones(2))
    boundary._register_bspline_wall(sims, {"Norm": normal, "Sign": sign}, [0, 0], [1, 0.3], 0, 1)
    plane = boundary.bspline_wall_regions[0]
    np.testing.assert_array_equal(plane[2], [0, 0.3])
    np.testing.assert_array_equal(plane[3], [0, -1])


@pytest.mark.isolated_dimension(2)
@pytest.mark.parametrize("fixed_material", [False, True])
def test_wall_inference_preserves_fixed_material(taichi_runtime, fixed_material):
    from src.mpm.boundaries.BoundaryConstraint import BoundaryConstraints
    from src.mpm.elements.QuadrilateralElement4Nodes import QuadrilateralElement4Nodes

    element = object.__new__(QuadrilateralElement4Nodes)
    element.gridSum = 121
    element.gnum = ti.Vector([11, 11])
    element.grid_size = ti.Vector([0.1, 0.1])
    element.element_type = "Q4N2D"
    element.boundary_type = ti.Vector.field(2, ti.u8, shape=(121, 1))
    element.boundary_flag = ti.field(ti.u8, shape=121)
    sims = SimpleNamespace(domain=ti.Vector([1.0, 1.0]), shape_function="QuadBSpline", dimension=2, isTHB=False)
    boundary = BoundaryConstraints()
    boundary._register_bspline_wall(sims, {}, [0, 0 if fixed_material else 0.3], [1, 0.3], 0, 1)
    particle = ti.Struct.field(
        dict(x=ti.types.vector(2, ti.f64), bodyID=ti.u8, active=ti.u8, materialID=ti.u8), shape=2
    )
    particle.active.fill(1)
    particle.materialID.fill(1)
    particle.x.from_numpy(np.array([[0.25, 0.15 if fixed_material else 0.325], [0.75, 0.475]]))
    boundary.set_boundary_types(sims, element, 2, particle)
    assert element.bspline_boundary.count == (0 if fixed_material else 1)
    assert element.boundary_type[3 * 11 + 5, 0][1] == (0 if fixed_material else 1)


@pytest.mark.isolated_dimension(2)
def test_thb_physical_wall_basis_and_nonconforming_guard(taichi_runtime):
    from src.mpm.elements.QuadrilateralKernel import global_update_thb
    from src.utils.ShapeFunctions import shape_bspline_c_thb, g_shape_bspline_c_thb

    xy = np.column_stack((np.arange(121) % 11, np.arange(121) // 11)) * 0.1
    coords = ti.Vector.field(2, ti.f64, shape=121)
    coords.from_numpy(xy)
    levels = ti.field(ti.i32, shape=(121, 2))
    types = ti.field(ti.i32, shape=(121, 2))
    types.fill(3)
    wall = BSplineBoundary(2, [(np.zeros(2), np.ones(2), np.array([0.0, 0.3]), np.array([0.0, -1.0]), 0, 1)])
    wall.set_thb_types(ti.Vector([0.1, 0.1]), coords, levels, types)
    with pytest.raises(ValueError, match="all body grids"):
        wall.set_thb_types(ti.Vector([0.1, 0.1]), coords, levels, types, body_count=2)
    ids = ti.field(ti.i32, shape=(101, 121))
    ids.from_numpy(np.tile(np.arange(1, 122, dtype=np.int32), (101, 1)))
    inf = ti.field(ti.i32, shape=101)
    inf.fill(121)
    child = ti.field(ti.i32, shape=(101, 1))
    particle = ti.Struct.field(dict(x=ti.types.vector(2, ti.f64)), shape=3)
    points = np.array([[0.55, 0.3], [0.55, 0.325], [0.55, 0.375]])
    particle.x.from_numpy(points)
    lengths = ti.Vector.field(2, ti.f64, shape=1)
    count = ti.field(ti.u8, shape=3)
    links = ti.field(ti.i32, shape=3 * 121)
    N = ti.field(ti.f64, shape=3 * 121)
    B = ti.Vector.field(2, ti.f64, shape=3 * 121)
    global_update_thb(
        inf,
        ids,
        ti.Vector([0.1, 0.1]),
        ti.Vector([11, 11]),
        3,
        particle,
        lengths,
        0,
        child,
        coords,
        levels,
        types,
        count,
        links,
        N,
        B,
        shape_bspline_c_thb,
        g_shape_bspline_c_thb,
    )
    values, gradients, indices = (
        N.to_numpy().reshape(3, 121),
        B.to_numpy().reshape(3, 121, 2),
        links.to_numpy().reshape(3, 121),
    )
    for p in range(3):
        n = int(count[p])
        x = xy[indices[p, :n]]
        np.testing.assert_allclose(values[p, :n].sum(), 1, atol=2e-13)
        np.testing.assert_allclose(gradients[p, :n].sum(axis=0), 0, atol=2e-12)
        np.testing.assert_allclose(values[p, :n].dot(x), points[p], atol=2e-13)
        np.testing.assert_allclose(x.T.dot(gradients[p, :n]), np.eye(2), atol=2e-12)
    types[3 * 11 + 5, 1] = 4
    with pytest.raises(ValueError, match="wall-conforming"):
        wall.set_thb_types(ti.Vector([0.1, 0.1]), coords, levels, types)


@pytest.mark.parametrize(
    "dimension",
    [
        pytest.param(2, marks=pytest.mark.isolated_dimension(2)),
        pytest.param(3, marks=pytest.mark.isolated_dimension(3)),
    ],
)
@pytest.mark.parametrize("cubic", [False, True])
def test_refined_wall_basis(taichi_runtime, dimension, cubic):
    from tests.unit.mpm.test_adaptive_multilevel import make_element

    shape = "CubicBSpline" if cubic else "QuadBSpline"
    sims, element = make_element(dimension, shape)
    levels = np.full(int(np.prod(element.coarse_cnum)), 1, dtype=np.uint8)
    element.node_map.ensure_refined_cells(levels, shape)
    element.refined_cell.from_numpy(levels)
    element._update_hanging_constraint_table(levels)
    element.last_reported_refined_cells = len(levels)
    lower, upper, point, normal = np.zeros(dimension), np.full(dimension, 0.8), np.zeros(dimension), np.zeros(dimension)
    point[-1], normal[-1] = 0.2, -1
    element.bspline_boundary = BSplineBoundary(dimension, [(lower, upper, point, normal, 0, 1)])
    points = np.full((4, dimension), 0.347)
    points[:, -1] = [0.2, 0.2 + 1e-9, 0.2125, 0.2245]
    particle = ti.Struct.field(dict(x=ti.types.vector(dimension, ti.f64), bodyID=ti.u8), shape=128)
    position = np.zeros((128, dimension))
    position[:4] = points
    particle.x.from_numpy(position)
    element.calculate_characteristic_length(sims, 4, particle, np.full((128, dimension), 0.002))
    element.calculate(np.array([4], dtype=np.int32), particle)
    ids = element.LnID.to_numpy().reshape(128, -1)
    weights = element.shape_fn.to_numpy().reshape(128, -1)
    gradients = element.dshape_fn.to_numpy().reshape(128, -1, dimension)
    logical = element.compact_to_logical.to_numpy()
    for p in range(4):
        count = int(element.node_size[p])
        chosen = ids[p, :count]
        coords = np.array(np.unravel_index(logical[chosen], tuple(element.gnum), order="F")).T * np.array(
            element.fine_grid_size
        )
        np.testing.assert_allclose(weights[p, :count].sum(), 1, atol=2e-13)
        np.testing.assert_allclose(gradients[p, :count].sum(axis=0), 0, atol=2e-12)
        np.testing.assert_allclose(coords.T.dot(gradients[p, :count]), np.eye(dimension), atol=2e-12)
        velocity = np.maximum(coords[:, -1] - 0.2, 0)
        np.testing.assert_allclose(weights[p, :count].dot(velocity), points[p, -1] - 0.2, atol=2e-13)


@pytest.mark.parametrize(
    "dimension",
    [
        pytest.param(2, marks=pytest.mark.isolated_dimension(2)),
        pytest.param(3, marks=pytest.mark.isolated_dimension(3)),
    ],
)
def test_static_two_phase_point_and_average_boundary_basis(taichi_runtime, tmp_path, dimension):
    from src.mpm.engines.ULStaticTwoPhaseEngine import StaticTwoPhaseOperator
    from src.mpm.generator.Body import Body
    from src.mpm.boundaries.BoundaryCondition import DirichletBoundary

    points = np.full((3, dimension), 0.549)
    points[:, 1] = [0.225, 0.249, 0.275]
    bodies = Body()
    bodies.add_particles(
        points, volume=0.05**dimension, grid_size=0.1, xmin=np.zeros(dimension), xmax=np.ones(dimension)
    )
    node = np.arange(11**dimension)
    fixed = node[(node // 11) % 11 <= 2]
    boundary = DirichletBoundary()
    boundary.append((fixed * (dimension + 1) + 1).reshape(-1, 1), np.zeros(len(fixed)))
    model = StaticTwoPhaseOperator(
        bodies,
        dirichlet=boundary,
        shape_function="QuadBSpline",
        young_modulus=1e5,
        poisson_ratio=0.3,
        density=1800,
        domain=[1.0] * dimension,
        dx=0.1,
        gravity=[0.0] * dimension,
        visualize=False,
        path=str(tmp_path),
    )
    model.compute_shapefn()
    gauss_x, gauss_w = np.polynomial.legendre.leggauss(4)

    def quadratic(x, center):
        d = abs((x - center) / 0.1)
        return 0.75 - d * d if d < 0.5 else 0.5 * (1.5 - d) ** 2 if d < 1.5 else 0.0

    def physical_basis(x, center, lower):
        if center < lower - 1e-10 or center > 1 + 1e-10:
            return 0.0
        value = quadratic(x, center)
        if abs(center - lower) < 1e-10:
            value += 2 * quadratic(x, lower - 0.1)
        if abs(center - lower - 0.1) < 1e-10:
            value -= quadratic(x, lower - 0.1)
        if abs(center - 1) < 1e-10:
            value += 2 * quadratic(x, 1.1)
        if abs(center - 0.9) < 1e-10:
            value -= quadratic(x, 1.1)
        return value

    assert max(model.offset.to_numpy()) > 3**dimension
    for p in range(3):
        count = int(model.offset[p])
        ids = model.LnID.to_numpy()[p, :count]
        coords = np.stack([(ids // 11**d) % 11 * 0.1 for d in range(dimension)], axis=-1)
        N = model.shape.to_numpy()[p, :count]
        avg = model.shape_avg.to_numpy()[p, :count]
        B = model.dshape.to_numpy()[p, :count]
        np.testing.assert_allclose([N.sum(), avg.sum()], [1, 1], atol=2e-13)
        np.testing.assert_allclose(N.dot(coords), points[p], atol=2e-13)
        np.testing.assert_allclose(avg.dot(coords), points[p], atol=2e-13)
        np.testing.assert_allclose(B.sum(axis=0), 0, atol=2e-12)
        np.testing.assert_allclose(coords.T.dot(B), np.eye(dimension), atol=2e-12)
        for j, coord in enumerate(coords):
            reference = 1.0
            for d in range(dimension):
                half = float(model.lp[p][d])
                lo, hi = points[p, d] - half, points[p, d] + half
                cuts = sorted([lo, hi] + [x for x in np.arange(0, 1.001, 0.05) if lo < x < hi])
                integral = 0.0
                for a, b in zip(cuts[:-1], cuts[1:]):
                    integral += (
                        (b - a)
                        / 2
                        * sum(
                            w * physical_basis((a + b) / 2 + (b - a) / 2 * x, coord[d], 0.2 if d == 1 else 0)
                            for x, w in zip(gauss_x, gauss_w)
                        )
                    )
                reference *= integral / (2 * half)
            np.testing.assert_allclose(avg[j], reference, atol=2e-13)

    hessians = ti.Matrix.field(dimension, dimension, ti.f64, shape=model.LnID.shape)

    @ti.kernel
    def evaluate_hessians():
        for p in range(model.particleNum[0]):
            for j in range(model.offset[p]):
                hessians[p, j] = model.shape_hessian(p, j)

    evaluate_hessians()
    reference_ids = model.LnID.to_numpy().copy()
    reference_count = model.offset.to_numpy().copy()
    for axis in range(dimension):
        values = []
        for sign in (-1, 1):
            trial = points.copy()
            trial[:, axis] += sign * 1e-6
            model.particle.x.from_numpy(trial)
            model.compute_shapefn()
            np.testing.assert_array_equal(model.offset.to_numpy(), reference_count)
            values.append(model.dshape.to_numpy().copy())
            for p, n in enumerate(reference_count):
                np.testing.assert_array_equal(model.LnID.to_numpy()[p, :n], reference_ids[p, :n])
        for p, n in enumerate(reference_count):
            np.testing.assert_allclose(
                (values[1][p, :n] - values[0][p, :n]) / 2e-6,
                hessians.to_numpy()[p, :n, :, axis],
                atol=2e-7,
            )
    model.particle.x.from_numpy(points)
    model.refresh_active_dofs()
    np.testing.assert_allclose(model.grid.m.to_numpy().sum(), model.particle.m.to_numpy().sum(), rtol=1e-13)
    model.lp[0] = [0.11] * dimension
    from src.utils.errors import SimulationStateError

    with pytest.raises(SimulationStateError, match="allocated interpolation support"):
        model.compute_shapefn()
