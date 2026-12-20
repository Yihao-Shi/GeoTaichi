"""Different pressure gradients on the two grids must enter the same frozen drag inverse."""

import numpy as np
import pytest
import taichi as ti

from src.mpm.engines import TwoPhaseDoubleLayerKernel as kernels
from src.mpm.structs.NodeTwoPhase import NodeTwoPhase
from src.mpm.structs.NodeTwoPhase2D import NodeTwoPhase2D


@pytest.mark.parametrize("dimension", [2, pytest.param(3, marks=pytest.mark.isolated_dimension(3))])
@pytest.mark.parametrize("rho_s", [2650.0, 1000.0])
@pytest.mark.parametrize("timestep", [1e-5, 5e-5])
def test_unequal_grid_pressure_forces_match_dense_drag_inverse(taichi_runtime, dimension, rho_s, timestep):
    size, dx, phi, rho_f = 8, 0.125, 0.3, 1000.0
    ms, mf = (1.0 - phi) * rho_s, phi * rho_f
    beta = phi**2 * 9800.0 / 1e-5
    a, b = beta / ms, beta / mf
    denominator = 1.0 + timestep * (a + b)
    node = (NodeTwoPhase2D if dimension == 2 else NodeTwoPhase).field(shape=((size + 1) ** dimension, 1))

    def field(shape, value=0.0):
        result = ti.field(ti.f64, shape=shape)
        result.fill(value)
        return result

    shapes = [tuple(size + (d == axis) for d in range(dimension)) for axis in range(dimension)]
    mass = tuple(field(shape, mf) for shape in shapes)
    velocity, acceleration = [tuple(field(shape) for shape in shapes) for _ in range(2)]
    solid_gradient = np.arange(1.0, dimension + 1.0) * 6250.0
    fluid_gradient = np.arange(1.0, dimension + 1.0) * 10000.0
    raw = tuple(field(shape, fluid_gradient[d] / rho_f) for d, shape in enumerate(shapes))
    solid_weight = field(node.shape, timestep * a / denominator)
    fluid_weight = tuple(field(shape, timestep * b / denominator) for shape in shapes)
    length = ti.Vector.field(dimension, ti.f64, shape=1)
    length.fill(dx / 2)
    node.ms.fill(ms)
    forces = np.broadcast_to(ms * solid_gradient / rho_s, (*node.shape, dimension)).copy()
    node.drag.from_numpy(forces)
    # Below-cutoff support cannot receive a pressure impulse.
    node.ms[0, 0] = 5e-13
    for f in mass:
        f[(0,) * dimension] = 0.0
    kernels.kernel_correct_double_layer_coupled_pressure(
        1e-12,
        ti.Vector([dx] * dimension),
        ti.Vector([size + 1] * dimension),
        field((), timestep),
        2,
        3,
        length,
        node,
        mass,
        velocity,
        acceleration,
        raw,
        solid_weight,
        fluid_weight,
    )
    center = (size // 2,) * dimension
    node_id = sum(center[d] * (size + 1) ** d for d in range(dimension))
    actual = np.stack(
        [np.array(node[node_id, 0].momentums), np.array([float(velocity[d][center]) for d in range(dimension)])]
    )
    matrix = np.array([[1 + timestep * a, -timestep * a], [-timestep * b, 1 + timestep * b]])
    expected = timestep * np.linalg.solve(matrix, [solid_gradient / rho_s, fluid_gradient / rho_f])
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-13)
    np.testing.assert_allclose(
        ms * actual[0] + mf * actual[1], timestep * ((1 - phi) * solid_gradient + phi * fluid_gradient), atol=1e-10
    )
    np.testing.assert_array_equal(np.array(node[0, 0].momentums), np.zeros(dimension))
    for f in velocity:
        assert f[(0,) * dimension] == 0.0
    for axis in range(dimension):
        for side in (0, -1):
            wall = [slice(None)] * dimension
            wall[axis] = side
            np.testing.assert_array_equal(velocity[axis].to_numpy()[tuple(wall)], 0.0)
            np.testing.assert_array_equal(acceleration[axis].to_numpy()[tuple(wall)], 0.0)


@pytest.mark.parametrize("dimension", [2, pytest.param(3, marks=pytest.mark.isolated_dimension(3))])
def test_raw_pressure_acceleration_matches_uncoupled_corrector(taichi_runtime, dimension):
    size, dx, timestep = 4, 0.1, 0.01
    shape = (size,) * dimension
    shapes = [tuple(size + (d == axis) for d in range(dimension)) for axis in range(dimension)]

    def field(shape, value=0.0, dtype=ti.f64):
        result = ti.field(dtype, shape=shape)
        result.fill(value)
        return result

    kind = field(shape, dtype=ti.i32)
    row = np.indices(shape)[-1]
    kind.from_numpy(np.where(row == 0, 2, np.where(row == 3, 0, 1)).astype(np.int32))
    pressure, sdf = field(shape), field(shape)
    pressure.from_numpy(1e4 * (0.3 - (row + 0.5) * dx))
    sdf.from_numpy((row + 0.5) * dx - 0.3)
    density = tuple(field(s, 1000.0) for s in shapes)
    mass = tuple(field(s, 1.0) for s in shapes)
    raw, velocity, acceleration = [tuple(field(s) for s in shapes) for _ in range(3)]
    kernels.kernel_build_double_layer_pressure_acceleration(
        ti.Vector([dx] * dimension), kind, pressure, sdf, density, raw
    )
    correct = (
        kernels.kernel_correct_double_layer_velocity2d
        if dimension == 2
        else kernels.kernel_correct_double_layer_velocity3d
    )
    correct(
        1e-12,
        ti.Vector([dx] * dimension),
        field((), timestep),
        kind,
        pressure,
        sdf,
        *mass,
        *velocity,
        *acceleration,
        *density,
        None,
    )
    for axis in range(dimension):
        np.testing.assert_allclose(raw[axis].to_numpy(), acceleration[axis].to_numpy(), atol=1e-12)


@pytest.mark.parametrize("dimension", [2, pytest.param(3, marks=pytest.mark.isolated_dimension(3))])
def test_collect_affine_pressure_force_preserves_external_force(taichi_runtime, dimension):
    count, dx, volume, porosity = 2**dimension, 0.1, 0.02, 0.3
    node = (NodeTwoPhase2D if dimension == 2 else NodeTwoPhase).field(shape=(count, 1))
    particle = ti.types.struct(
        active=ti.i32, materialID=ti.i32, phase=ti.i32, bodyID=ti.i32, vol=ti.f64, porosity=ti.f64
    ).field(shape=2)
    particle.active[0], particle.materialID[0], particle.phase[0] = 1, 1, 1
    particle.vol[0], particle.porosity[0] = volume, porosity
    particle.materialID[1], particle.phase[1], particle.vol[1] = 1, 1, 1.0
    ids = ti.field(ti.i32, shape=2 * count)
    ids.from_numpy(np.tile(np.arange(count, dtype=np.int32), 2))
    weights = ti.field(ti.f64, shape=2 * count)
    weights.fill(1.0 / count)
    sizes = ti.field(ti.i32, shape=2)
    sizes.fill(count)
    derivatives = ti.Vector.field(dimension, ti.f64, shape=2 * count)
    corners = np.array([[(i >> axis) & 1 for axis in range(dimension)] for i in range(count)])
    derivatives.from_numpy(np.tile((2 * corners - 1) / (2 ** (dimension - 1) * dx), (2, 1)))
    gradient = np.arange(1, dimension + 1) * 173.0
    node.pressure.from_numpy((corners @ (gradient * dx) + 1000)[:, None])
    node.drag.fill(123.0)
    node.force.fill(456.0)
    kernels.kernel_collect_double_layer_solid_pressure_force(count, 2, node, particle, ids, weights, derivatives, sizes)
    expected = -volume * (1.0 - porosity) * gradient
    actual = node.drag.to_numpy()[:, 0]
    np.testing.assert_allclose(actual.sum(axis=0), expected, atol=1e-11)
    np.testing.assert_allclose(actual, np.broadcast_to(expected / count, actual.shape), atol=1e-11)
    np.testing.assert_array_equal(node.force.to_numpy(), 456.0)


@pytest.mark.parametrize("dimension", [2, pytest.param(3, marks=pytest.mark.isolated_dimension(3))])
@pytest.mark.parametrize("source_phase", ["solid", "fluid"])
def test_pressure_correction_matches_nonuniform_predictor_force_response(taichi_runtime, dimension, source_phase):
    size, dx, phi, rho_s, rho_f, timestep = 8, 0.125, 0.3, 2650.0, 1000.0, 5e-5
    ms, mf = rho_s * (1 - phi) * dx**dimension, rho_f * phi * dx**dimension
    node = (NodeTwoPhase2D if dimension == 2 else NodeTwoPhase).field(shape=((size + 1) ** dimension, 1))

    def field(shape, value=0.0):
        result = ti.field(ti.f64, shape=shape)
        result.fill(value)
        return result

    shapes = [tuple(size + (d == axis) for d in range(dimension)) for axis in range(dimension)]
    mass = tuple(field(shape, mf) for shape in shapes)
    solid_mass = tuple(field(shape, ms) for shape in shapes)
    velocity, acceleration, solid_velocity, raw = [tuple(field(shape) for shape in shapes) for _ in range(4)]
    properties = [phi, rho_s, rho_f, 0.0, 0.01, 1e-5, 9800.0, 1.0]
    faces = [[field(shape, value) for shape in shapes] for value in properties]
    nodes = [field(node.shape, value) for value in properties[1:]]
    factor, solid_weight = field(node.shape), field(node.shape)
    fluid_mobility, mixture_mobility, fluid_weight = [tuple(field(shape) for shape in shapes) for _ in range(3)]
    length = ti.Vector.field(dimension, ti.f64, shape=1)
    length.fill(dx / 2)
    dt = field((), timestep)
    coordinates = np.array(np.unravel_index(np.arange(node.shape[0]), (size + 1,) * dimension, order="F")).T * dx
    solid_force = np.zeros((*node.shape, dimension))
    if source_phase == "solid":
        solid_force[:, 0] = ms * np.cos(coordinates * np.arange(1, dimension + 1))
    initial_fluid, viscosity_shape = [], []
    for axis, shape in enumerate(shapes):
        index = np.indices(shape)
        old = 0.01 * (index[axis] * dx) ** 3 if source_phase == "fluid" else np.zeros(shape)
        interior = (index[axis] > 0) & (index[axis] < size)
        old = old * interior
        initial_fluid.append(old)
        viscosity_shape.append(interior.astype(float))
        # Independent finite-difference Laplacian, including one-sided domain endpoints.
        laplacian = np.zeros(shape)
        for d in range(dimension):
            left, right = [slice(None)] * dimension, [slice(None)] * dimension
            left[d], right[d] = slice(None, -1), slice(1, None)
            difference = (old[tuple(right)] - old[tuple(left)]) / dx**2
            laplacian[tuple(left)] += difference
            laplacian[tuple(right)] -= difference
        raw[axis].from_numpy(laplacian * interior)
    predictor = kernels.kernel_predict_double_layer2d if dimension == 2 else kernels.kernel_predict_double_layer3d

    def predict(amplitude):
        node.ms.fill(ms)
        node.mf.fill(mf)
        node.momentums.fill(0.0)
        node.momentumf.fill(0.0)
        node.force.from_numpy(amplitude * solid_force)
        for axis in range(dimension):
            velocity[axis].from_numpy(initial_fluid[axis])
            faces[3][axis].from_numpy(amplitude * rho_f * viscosity_shape[axis])
        predictor(
            1e-12,
            ti.Vector([0.0] * 3),
            ti.Vector([dx] * dimension),
            dt,
            0.0,
            node,
            *mass,
            *velocity,
            *acceleration,
            *solid_velocity,
            *(f for group in faces for f in group),
            *nodes,
            2,
            3,
            length,
            factor,
            fluid_mobility,
            mixture_mobility,
            solid_mass,
            solid_weight,
            fluid_weight,
        )
        return node.momentums.to_numpy(), [f.to_numpy() for f in velocity]

    baseline_s, baseline_f = predict(0.0)
    epsilon = 1e-3
    perturbed_s, perturbed_f = predict(epsilon)
    node.momentums.fill(0.0)
    node.forces.fill(0.0)
    node.drag.from_numpy(solid_force)
    for f in (*velocity, *acceleration):
        f.fill(0.0)
    kernels.kernel_correct_double_layer_coupled_pressure(
        1e-12,
        ti.Vector([dx] * dimension),
        ti.Vector([size + 1] * dimension),
        dt,
        2,
        3,
        length,
        node,
        mass,
        velocity,
        acceleration,
        raw,
        solid_weight,
        fluid_weight,
    )
    np.testing.assert_allclose(node.momentums.to_numpy(), (perturbed_s - baseline_s) / epsilon, atol=1e-11, rtol=1e-9)
    for axis in range(dimension):
        np.testing.assert_allclose(
            velocity[axis].to_numpy(), (perturbed_f[axis] - baseline_f[axis]) / epsilon, atol=1e-11, rtol=1e-9
        )
