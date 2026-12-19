"""Cumulative volume projection must update material F once and preserve raw volume."""

from itertools import product
from types import SimpleNamespace

import numpy as np
import pytest
import taichi as ti

pytestmark = [pytest.mark.unit, pytest.mark.mpm, pytest.mark.cpu]


@pytest.mark.parametrize("dimension", [pytest.param(d, marks=pytest.mark.isolated_dimension(d)) for d in (2, 3)])
@pytest.mark.parametrize("material_type", ["Solid", "Fluid"])
@pytest.mark.parametrize("fraction", [0.0, 0.5, 1.0])
def test_native_cumulative_projection_updates_constitutive_history(taichi_runtime, dimension, material_type, fraction):
    import src.utils.GlobalVariable as global_variable

    global_variable.FBAR = True
    from src.mpm.engines.ULExplicitEngine import ULExplicitEngine
    from src.physics_model.constitutive_model.finite_strain.NeoHookean import NeoHookeanModel
    from src.physics_model.constitutive_model.strain_rate.Newtonian import NewtonianModel

    d = dimension
    corners = np.array(list(product((0, 1), repeat=d)))
    positions = np.array([[0.2, 0.4, 0.3][:d], [0.7, 0.8, 0.6][:d]])
    factors = np.where(corners[None, :, :] == 1, positions[:, None, :], 1 - positions[:, None, :])
    weights = np.prod(factors, axis=2)
    derivatives = np.empty((2, len(corners), d))
    for axis in range(d):
        derivatives[:, :, axis] = (2 * corners[:, axis] - 1) * np.prod(np.delete(factors, axis, axis=2), axis=2)
    velocities = -0.25 * corners.astype(float)
    velocities[:, 0] -= 0.15 * corners[:, 0] * corners[:, 1]
    gradients = np.einsum("ni,pnj->pij", velocities, derivatives)
    volume = np.array([0.01, 0.04])
    history = np.array([-0.003, 0.002])
    old_f = np.array([(1 + q) ** (1 / d) * np.eye(d) for q in history])
    particle = ti.Struct.field(
        dict(
            active=ti.i32,
            materialID=ti.i32,
            bodyID=ti.i32,
            vol=ti.f64,
            m=ti.f64,
            fbar_volume_change=ti.f64,
            velocity_gradient=ti.types.matrix(d, d, ti.f64),
            stress=ti.types.vector(6, ti.f64),
        ),
        shape=2,
    )
    particle.active.fill(1)
    particle.materialID.fill(1)
    particle.m.from_numpy(np.array([50.0, 2000.0]))
    node = ti.Struct.field(
        dict(momentum=ti.types.vector(d, ti.f64), m=ti.f64, jacobian=ti.f64, vol=ti.f64), shape=(len(corners), 1)
    )
    node.m.fill(123.0)  # Deliberately unrelated to projection volume.
    node.momentum.from_numpy(velocities[:, None, :])
    ids = ti.field(ti.i32, shape=weights.size)
    ids.from_numpy(np.tile(np.arange(len(corners), dtype=np.int32), 2))
    shape = ti.field(ti.f64, shape=weights.size)
    shape.from_numpy(weights.ravel())
    dshape = ti.Vector.field(d, ti.f64, shape=weights.size)
    dshape.from_numpy(derivatives.reshape(-1, d))
    counts = ti.field(ti.i32, shape=2)
    counts.fill(len(corners))
    mapping = ti.field(ti.i32, shape=2)
    mapping.from_numpy(np.array([0, 2], dtype=np.int32))
    material_ids = ti.field(ti.i32, shape=2)
    material_ids.from_numpy(np.array([0, 1], dtype=np.int32))
    if material_type == "Solid":
        model = NeoHookeanModel(configuration="UL")
        model.add_material(1000.0, 2.0e5, 0.3)
        state = ti.Struct.field(model.define_state_vars(), shape=2)
    else:
        model = NewtonianModel()
        model.add_material(1000.0, 1.0e5, 0.0, 2.0, 1.5, 0.1, 0.0)
        state = ti.Struct.field(dict(rho=ti.f64, pressure=ti.f64), shape=2)
        state.rho.fill(1000.0)
    dt = ti.field(ti.f64, shape=())
    dt[None] = 0.02
    scene = SimpleNamespace(
        node=node,
        particle=particle,
        particleNum=np.array([2]),
        is_rigid=ti.field(ti.i32, shape=1),
        fbar_error=ti.field(ti.i32, shape=()),
        element=SimpleNamespace(
            grid_nodes=len(corners),
            gnum=ti.Vector([2] * d),
            LnID=ids,
            shape_fn=shape,
            dshape_fn=dshape,
            node_size=counts,
        ),
        material=SimpleNamespace(mapping=mapping, materialID=material_ids, matProps=[None, model], stateVars=state),
    )
    engine = ULExplicitEngine.__new__(ULExplicitEngine)
    engine.distributed_mpm = None
    engine.calculate_velocity_gradient = (
        engine.update_velocity_gradient_2d if d == 2 else engine.update_velocity_gradient
    )
    sims = SimpleNamespace(dt=dt, dimension=d, is_2DAxisy=False, fbar_fraction=fraction)
    particle.vol.from_numpy(volume)
    particle.fbar_volume_change.from_numpy(history)
    if material_type == "Solid":
        state.deformation_gradient.from_numpy(old_f)
    for _ in range(2):
        raw_increment = np.eye(d) + float(dt[None]) * gradients
        jacobian = np.linalg.det(raw_increment)
        trial = (1 + history) * jacobian
        projected = (
            fraction * (weights @ ((weights.T @ (volume * trial)) / (weights.T @ volume))) + (1 - fraction) * trial
        )
        corrected = (projected / trial)[:, None, None] ** (1 / d) * raw_increment
        expected_gradient = (corrected - np.eye(d)) / float(dt[None])
        expected_f = corrected @ old_f
        old_pressure = state.pressure.to_numpy().copy() if material_type == "Fluid" else None
        engine.update_velocity_gradient_fbar(sims, scene)
        volume *= jacobian
        history = projected - 1
        np.testing.assert_allclose(particle.vol.to_numpy(), volume, rtol=1e-13)
        np.testing.assert_allclose(particle.fbar_volume_change.to_numpy(), history, atol=3e-16)
        np.testing.assert_allclose(particle.velocity_gradient.to_numpy(), expected_gradient, atol=2e-14)
        if material_type == "Solid":
            np.testing.assert_allclose(state.deformation_gradient.to_numpy(), expected_f, atol=5e-16)
            np.testing.assert_allclose(np.linalg.det(state.deformation_gradient.to_numpy()), projected, atol=6e-16)
            (engine.compute_stress_strain_2d if d == 2 else engine.compute_stress_strain)(sims, scene)
            embedded = np.tile(np.eye(3), (2, 1, 1))
            embedded[:, :d, :d] = expected_f
            j = np.linalg.det(embedded)
            lame = model.young * model.poisson / ((1 + model.poisson) * (1 - 2 * model.poisson))
            cauchy = (
                model.shear * (embedded @ embedded.transpose(0, 2, 1) - np.eye(3))
                + lame * np.log(j)[:, None, None] * np.eye(3)
            ) / j[:, None, None]
            np.testing.assert_allclose(
                particle.stress.to_numpy()[:, :3], np.diagonal(cauchy, axis1=1, axis2=2), atol=2e-10
            )
            old_f = expected_f
        else:
            np.testing.assert_allclose(state.rho.to_numpy() * volume, np.array([10.0, 40.0]), rtol=1e-13)
            (engine.compute_stress_strain_2d if d == 2 else engine.compute_stress_strain)(sims, scene)
            rate = np.trace(expected_gradient, axis1=1, axis2=2)
            expected_pressure = -old_pressure - state.rho.to_numpy() * model.modulus / model.density * (
                np.linalg.det(corrected) - 1.0
            )
            viscosity = state.rho.to_numpy() * (
                -model.cl * model.element_length * rate + model.cq * model.element_length**2 * rate**2
            )
            np.testing.assert_allclose(state.pressure.to_numpy(), -expected_pressure, atol=2e-9)
            np.testing.assert_allclose(
                -particle.stress.to_numpy()[:, :3].mean(axis=1),
                expected_pressure + np.where(rate < 0, viscosity, 0),
                atol=2e-9,
            )

    if material_type == "Fluid" and d == 2 and fraction == 1.0:
        from src.utils.errors import SimulationStateError

        particle[0].fbar_volume_change = -1.0
        with pytest.raises(SimulationStateError, match="nonpositive/nonfinite"):
            engine.update_velocity_gradient_fbar(sims, scene)
        assert particle[0].fbar_volume_change == -1.0


def test_fbar_legacy_name_and_fraction_validation(taichi_runtime):
    from src.mpm.Simulation import Simulation
    from src.utils.errors import ConfigurationError

    sims = Simulation()
    sims.set_stabilize_technique("Displacement F-Bar Method")
    assert sims.stabilize == "F-Bar Method"
    assert sims.fbar_fraction == 1.0
    for value in (-0.1, 1.1, np.nan, np.inf):
        with pytest.raises(ConfigurationError):
            sims.set_fbar_fraction(value)


@pytest.mark.parametrize("dtype", [ti.f32, ti.f64])
@pytest.mark.parametrize("rate", [-1.0e-4, 1.0e-4])
def test_small_volume_increment_does_not_disappear_in_gradient_correction(taichi_runtime, dtype, rate):
    from src.mpm.engines.FBar import trial_volume_change, corrected_gradient

    gradient = ti.Matrix.field(2, 2, dtype, shape=())
    history = ti.field(dtype, shape=())
    result = ti.Matrix.field(2, 2, dtype, shape=())
    gradient[None] = np.eye(2) * rate

    @ti.kernel
    def apply():
        trial = trial_volume_change(0.0, gradient[None], 1.0e-5)
        history[None] = trial
        result[None] = corrected_gradient(gradient[None], 0.0, trial, 1.0e-5)

    apply()
    assert float(history[None]) != 0.0
    np.testing.assert_allclose(result.to_numpy(), np.eye(2) * rate, rtol=1e-7, atol=1e-15)


@pytest.mark.parametrize("dimension", [pytest.param(d, marks=pytest.mark.isolated_dimension(d)) for d in (2, 3)])
@pytest.mark.parametrize("material_type", ["Solid", "Fluid"])
def test_lightweight_matches_normal_for_nonuniform_history(tmp_path, taichi_runtime, dimension, material_type):
    from src.mpm.mainMPM import MPM
    from src.mpm.engines.EngineKernel import lightweight_update_stress

    d = dimension
    mpm = MPM(log=False)
    mpm.set_configuration(
        dimension=d,
        domain=[0.6] * d,
        gravity=[0.0] * d,
        material_type=material_type,
        stabilize="F-Bar Method",
        shape_function="QuadBSpline",
        velocity_projection="Affine",
        log=False,
    )
    mpm.set_solver(
        solver=dict(Timestep=1.0e-4, SimulationTime=1.0e-4, SaveInterval=1.0, SavePath=str(tmp_path)), log=False
    )
    mpm.memory_allocate(memory=dict(max_material_number=1, max_particle_number=32), log=False)
    mpm.add_material(
        model="NeoHookean" if material_type == "Solid" else "Newtonian",
        material=dict(
            MaterialID=1,
            Density=1000.0,
            YoungModulus=2.0e5,
            PoissonRatio=0.3,
            Modulus=1.0e5,
            Viscosity=0.0,
            cL=2.0,
            cQ=1.5,
            ElementLength=0.1,
        ),
    )
    mpm.add_element(element=dict(ElementType="Q4N2D" if d == 2 else "R8N3D", ElementSize=[0.1] * d))
    mpm.add_region(
        region=dict(
            Name="block",
            Type="Rectangle2D" if d == 2 else "Rectangle",
            BoundingBoxPoint=[0.2] * d,
            BoundingBoxSize=[0.2] * d,
        )
    )
    mpm.add_body(body=dict(Template=dict(RegionName="block", nParticlesPerCell=1, BodyID=0, MaterialID=1)))
    mpm.add_boundary_condition()
    mpm.add_essentials()
    scene, sims, engine = mpm.scene, mpm.sims, mpm.enginer
    count = int(scene.particleNum[0])
    q = scene.particle.fbar_volume_change.to_numpy()
    q[:count] = np.linspace(-1.0e-4, 1.0e-4, count)
    scene.particle.fbar_volume_change.from_numpy(q)
    if material_type == "Solid":
        f = scene.material.stateVars.deformation_gradient.to_numpy()
        f[:count] = (1 + q[:count, None, None]) ** (1 / d) * np.eye(d)
        scene.material.stateVars.deformation_gradient.from_numpy(f)
    engine.pre_calculation(sims, scene, mpm.neighbor)
    engine.calculate_interpolation(sims, scene)
    coordinates = (
        np.array(np.unravel_index(np.arange(scene.node.shape[0]), tuple(scene.element.gnum), order="F")).T * 0.1
    )
    velocity = -0.2 * coordinates
    velocity[:, 0] -= 0.5 * coordinates[:, 0] * coordinates[:, 1]
    scene.node.momentum.from_numpy(velocity[:, None, :])
    scene.node.m.fill(100.0)
    particle_before = scene.particle.to_numpy()
    material_before = scene.material.stateVars.to_numpy()
    engine.update_velocity_gradient_fbar(sims, scene)
    engine.compute_stress_strains(sims, scene)
    expected_particle = scene.particle.to_numpy()
    expected_material = scene.material.stateVars.to_numpy()
    scene.particle.from_numpy(particle_before)
    scene.material.stateVars.from_numpy(material_before)
    lightweight_update_stress(
        count,
        scene.mass_cut_off,
        sims.fbar_fraction,
        scene.element.gnum,
        scene.element.grid_size,
        scene.element.igrid_size,
        sims.dt,
        scene.element.calLength,
        scene.element.boundary_type,
        scene.node,
        scene.particle,
        scene.sparse_grid,
        scene.material.matProps,
        scene.material.stateVars,
        False,
        scene.is_rigid,
        scene.fbar_error,
    )
    assert scene.fbar_error[None] == 0
    for name in ("vol", "fbar_volume_change", "stress"):
        np.testing.assert_allclose(
            getattr(scene.particle, name).to_numpy()[:count], expected_particle[name][:count], atol=2.0e-8, rtol=1.0e-10
        )
    for name, expected in expected_material.items():
        np.testing.assert_allclose(
            getattr(scene.material.stateVars, name).to_numpy()[:count], expected[:count], atol=2.0e-10, rtol=1.0e-10
        )
