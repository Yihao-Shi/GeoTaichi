"""F-bar pressure must use the assumed map; FLIP must retain boundary impulses."""

from types import SimpleNamespace
import numpy as np
import pytest
import taichi as ti

pytestmark = [pytest.mark.unit, pytest.mark.mpm, pytest.mark.cpu]


@pytest.mark.parametrize("dimension", [pytest.param(d, marks=pytest.mark.isolated_dimension(d)) for d in (2, 3)])
@pytest.mark.parametrize("model_name", ["Newtonian", "Bingham"])
def test_fbar_pressure_respects_volume_preserving_finite_increment(taichi_runtime, dimension, model_name):
    import src.utils.GlobalVariable as global_variable
    from src.mpm.engines.EngineKernel import kernel_compute_stress_strain, kernel_compute_stress_strain_2d
    from src.physics_model.constitutive_model.strain_rate.Newtonian import NewtonianModel

    global_variable.FBAR = True
    d = dimension
    if model_name == "Newtonian":
        model = NewtonianModel()
        model.add_material(997.5, 2e9, 0.001, 0.25, 1.0, 2.0, 0.0)
    else:
        from src.physics_model.constitutive_model.strain_rate.Bingham import BinghamModel

        model = BinghamModel()
        model.add_material(997.5, 2e9, 0.001, 1.0, 1e-3, 0.0)
    particle = ti.Struct.field(
        dict(active=ti.i32, stress=ti.types.vector(6, ti.f64), velocity_gradient=ti.types.matrix(d, d, ti.f64)), shape=1
    )
    state = ti.Struct.field(dict(rho=ti.f64, pressure=ti.f64), shape=1)
    state.rho.fill(model.density)
    state.pressure.fill(-1000.0)
    particle.active.fill(1)
    mapping = ti.field(ti.i32, shape=1)
    delta = np.eye(d)
    delta[0, 0] = 1.001
    delta[1, 1] = 1 / 1.001
    dt = ti.field(ti.f64, shape=())
    dt[None] = 1e-5
    particle[0].velocity_gradient = (delta - np.eye(d)) / float(dt[None])
    kernel = kernel_compute_stress_strain_2d if d == 2 else kernel_compute_stress_strain
    kernel(0, 1, dt, particle, mapping, model, state)
    assert np.linalg.det(delta) == pytest.approx(1.0, abs=3e-16)
    assert -state[0].pressure == pytest.approx(1000.0, abs=1e-5)


@pytest.mark.parametrize("alpha", [0.0, 0.25, 1.0])
@pytest.mark.parametrize("wall", [False, True])
def test_explicit_flip_includes_prescribed_velocity_impulse(taichi_runtime, alpha, wall):
    from src.mpm.engines.ULExplicitEngine import ULExplicitEngine
    from src.mpm.structs.ParticleCloud2D import ParticleCloud2D

    old = np.array([[0.2, 0.1], [0.4, -0.1]])
    acceleration = np.array([[0.1, 0.2], [-0.1, 0.3]])
    step = 0.01
    updated = old + step * acceleration
    if wall:
        updated[0, 0] = 0.0
        acceleration[0, 0] = 0.0
    node = ti.Struct.field(
        dict(m=ti.f64, momentum=ti.types.vector(2, ti.f64), force=ti.types.vector(2, ti.f64)), shape=(2, 1)
    )
    node.m.fill(1.0)
    node.momentum.from_numpy(updated[:, None, :])
    node.force.from_numpy(acceleration[:, None, :])
    old_grid = ti.Vector.field(2, ti.f64, shape=(2, 1))
    old_grid.from_numpy(old[:, None, :])
    particle = ParticleCloud2D.field(shape=1)
    particle.active.fill(1)
    particle[0].x = [0.75, 0.1]
    particle[0].v = [1.7, -0.2]
    ids = ti.field(ti.i32, shape=2)
    ids.from_numpy(np.arange(2, dtype=np.int32))
    weights = np.array([0.25, 0.75])
    shape = ti.field(ti.f64, shape=2)
    shape.from_numpy(weights)
    count = ti.field(ti.i32, shape=1)
    count.fill(2)
    dt = ti.field(ti.f64, shape=())
    dt[None] = step
    scene = SimpleNamespace(
        node=node,
        grid_velocity_old=old_grid,
        particle=particle,
        particleNum=np.array([1]),
        element=SimpleNamespace(grid_nodes=2, LnID=ids, shape_fn=shape, node_size=count),
    )
    sims = SimpleNamespace(dt=dt, alphaPIC=alpha)
    expected_pic = weights @ updated
    expected = alpha * expected_pic + (1 - alpha) * (np.array([1.7, -0.2]) + weights @ (updated - old))
    engine = ULExplicitEngine.__new__(ULExplicitEngine)
    engine.compute_particle_kinematics(sims, scene)
    np.testing.assert_allclose(particle[0].v, expected, atol=1e-13, rtol=0)
    np.testing.assert_allclose(particle[0].x, np.array([0.75, 0.1]) + step * expected_pic, atol=1e-13, rtol=0)
