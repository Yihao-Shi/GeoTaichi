"""Two-cell inertia-free MPM balance, checked against a hand-eliminated system."""

from types import SimpleNamespace

import numpy as np
import taichi as ti

from examples.mmpm.Consolidation.DoublePointConsolidation.quasistatic_consolidation import QuasiStaticConsolidation1D
from src.mpm.structs.ParticleCloudTwoPhase2D import ParticleCloudTwoPhase2D


def test_two_cell_quasistatic_pressure_and_phase_flux(taichi_runtime):
    particle = ParticleCloudTwoPhase2D.field(shape=4)
    for i in range(4):
        particle[i].active = 1
        particle[i].materialID = 1
        particle[i].phase = 1 if i < 2 else 2
        particle[i].vol = 0.5
        particle[i].porosity = 0.3
        particle[i].x = [0.0, 0.25 + 0.5 * (i % 2)]
    ids = ti.field(ti.i32, shape=8)
    ids.from_numpy(np.tile([0, 1, 1, 2], 2).astype(np.int32))
    shape = ti.field(ti.f64, shape=8)
    shape.fill(0.5)
    derivative = ti.Vector.field(2, ti.f64, shape=8)
    derivative.from_numpy(np.tile([[0.0, -2.0], [0.0, 2.0]], (4, 1)))
    size = ti.field(ti.i32, shape=4)
    size.fill(2)
    count = ti.field(ti.i32, shape=1)
    count[0] = 4
    node = ti.Struct.field({"force": ti.types.vector(2, ti.f64)}, shape=(3, 1))
    node.force.from_numpy(np.array([[[0.0, 0.0]], [[0.0, -0.5]], [[0.0, -0.5]]]))
    scene = SimpleNamespace(
        particle=particle,
        particleNum=count,
        node=node,
        element=SimpleNamespace(
            grid_size=[1.0, 0.5],
            gnum=[1, 3],
            grid_nodes=2,
            LnID=ids,
            shape_fn=shape,
            dshape_fn=derivative,
            node_size=size,
        ),
    )
    model = QuasiStaticConsolidation1D(scene, bottom=0, height=1, width=1, modulus=10, poisson=0, mobility=1, load=1)
    np.testing.assert_allclose(model.K, [[40, -20], [-20, 20]], atol=1e-13)
    np.testing.assert_allclose(model.C, [[1, -1], [0, 1]], atol=1e-13)
    np.testing.assert_allclose(model.H, [[2, -2], [-2, 6]], atol=1e-13)
    model.step(0.01)
    pressure = model.pressure.to_numpy()
    # Eliminating displacement gives [[.07,-.02],[-.02,.11]] p = [.05,.025].
    np.testing.assert_allclose(pressure, [60 / 73, 55 / 146], rtol=1e-12)
    displacement = model.current.to_numpy()
    np.testing.assert_allclose(displacement[1:], [(pressure[0] - 1) / 20, (pressure.sum() - 1.5) / 20], atol=1e-13)
    top_flux = pressure[-1] / 0.25
    assert abs(displacement[-1] + 0.01 * top_flux) < 1e-13
    assert model.max_force_residual < 1e-12
    assert model.max_mass_residual < 1e-13
    # The fluid velocity is recovered from Darcy flow, rather than a momentum update.
    np.testing.assert_allclose(
        np.array(particle[2].vf - particle[2].vs), [0.0, 2 * (pressure[0] - pressure[1]) / 0.3], atol=1e-12
    )
    np.testing.assert_allclose(np.array(particle[3].vf - particle[3].vs), [0.0, 4 * pressure[1] / 0.3], atol=1e-12)


def test_quadratic_bspline_physical_base_and_uniform_pressure_balance(taichi_runtime):
    particle = ParticleCloudTwoPhase2D.field(shape=8)
    for i in range(8):
        particle[i].active = 1
        particle[i].materialID = 1
        particle[i].phase = 1 if i < 4 else 2
        particle[i].vol = 0.25
        particle[i].porosity = 0.3
        particle[i].x = [0.0, 0.625 + 0.25 * (i % 4)]
    ids = ti.field(ti.i32, shape=24)
    ids.from_numpy(np.tile([0, 1, 2, 1, 2, 3, 1, 2, 3, 2, 3, 4], 2).astype(np.int32))
    shape = ti.field(ti.f64, shape=24)
    shape.from_numpy(
        np.tile([0, 3 / 4, 1 / 4, 9 / 32, 22 / 32, 1 / 32, 1 / 32, 22 / 32, 9 / 32, 9 / 32, 22 / 32, 1 / 32], 2)
    )
    derivative = ti.Vector.field(2, ti.f64, shape=24)
    derivative.from_numpy(
        np.column_stack([np.zeros(24), np.tile([0, -2, 2, -1.5, 1, 0.5, -0.5, -1, 1.5, -1.5, 1, 0.5], 2)])
    )
    size = ti.field(ti.i32, shape=8)
    size.fill(3)
    count = ti.field(ti.i32, shape=1)
    count[0] = 8
    node = ti.Struct.field({"force": ti.types.vector(2, ti.f64)}, shape=(5, 1))
    # Exact surface traction at y=1.5: quadratic spline weights [1/8,3/4,1/8].
    node.force.from_numpy(np.column_stack([np.zeros(5), [0, 0, -1 / 8, -3 / 4, -1 / 8]])[:, None, :])
    scene = SimpleNamespace(
        particle=particle,
        particleNum=count,
        node=node,
        element=SimpleNamespace(
            grid_size=[1.0, 0.5],
            gnum=[1, 5],
            grid_nodes=3,
            LnID=ids,
            shape_fn=shape,
            dshape_fn=derivative,
            node_size=size,
        ),
    )
    model = QuasiStaticConsolidation1D(scene, bottom=0.5, height=1, width=1, modulus=10, poisson=0, mobility=1, load=1)
    np.testing.assert_allclose(
        model.K, [[20.625, -6.25, -1.875], [-6.25, 8.75, 1.25], [-1.875, 1.25, 0.625]], atol=1e-13
    )
    np.testing.assert_allclose(model.C, [[0.75, -0.625], [0.125, 0.625], [0, 0.125]], atol=1e-13)
    # Constant p=q, zero displacement must balance the free equations before drainage.
    np.testing.assert_allclose(-model.C.dot(np.ones(2)), model.force.to_numpy()[model.free.to_numpy()], atol=1e-13)
    model.step(0.01)
    u, p = model.current.to_numpy(), model.pressure.to_numpy()
    base_displacement = u[1]
    top_displacement = u[2] / 8 + 3 * u[3] / 4 + u[4] / 8
    assert abs(base_displacement) < 1e-13
    assert abs(top_displacement + 0.01 * 4 * p[-1]) < 1e-13
    assert model.max_force_residual < 1e-12
    assert model.max_mass_residual < 1e-13
