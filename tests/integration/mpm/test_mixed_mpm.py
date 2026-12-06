"""Mixed Q1-P0 assembly, flow, kinematics and accepted-state tests."""

import numpy as np
import json
from pathlib import Path
import pytest
import taichi as ti


def _make_mpm(tmp_path, assembly="COO", dimension=2, material_options=None, dirichlet=None, neumann=None, **options):
    from src.mpm import MPM

    mpm = MPM(log=False)
    mpm.set_configuration(dimension=dimension, solver_type="Implicit", mixed=True, log=False)
    body = mpm.create_body()
    points = np.array(list(np.ndindex(*(2,) * dimension)), dtype=float) * 0.1 + 0.225
    body.add_particles(points, volume=0.01 ** (dimension / 2), init_v=[0.0] * dimension, name="block")
    mpm.add_body(body)
    material = dict(
        material="DruckerPrager",
        young_modulus=1e5,
        density=1000,
        poisson_ratio=0.3,
        friction_angle=30,
        dilation_angle=0,
        cohesion=1000,
    )
    material.update(material_options or {})
    mpm.add_material(**material)
    mpm.set_solver(
        {
            "domain": [0.6] * dimension,
            "dx": 0.1,
            "dt": 1e-3,
            "gravity": [0.0] * dimension,
            "step": 1,
            "visualize": False,
            "assemble_type": assembly,
            "path": str(tmp_path),
            "residual": 1e-10,
            **options,
        },
        log=False,
    )
    mpm.add_boundary_condition(dirichlet=dirichlet, neumann=neumann)
    mpm.add_engine()
    return mpm


def _dense_system(operator):
    n = 6 * operator.cell_count
    if operator.assemble_type == "COO":
        return operator.matrix._to_scipy().toarray()[:n, :n]
    return operator.matrix.to_scipy(2 * operator.cell_count).toarray()


@pytest.mark.parametrize("assembly", ["COO", "HashTriplet"])
def test_mixed_assembly_matches_dense_oracle(taichi_runtime, tmp_path, assembly):
    mpm = _make_mpm(tmp_path, assembly)
    op = mpm.enginer.particle_scene
    op.prepare_system()
    n = op.cell_count
    B = np.zeros((6 * n, 2 * op.total_background_grid_num))
    gradients = op.dshape.to_numpy()
    cells = op.particle_cell.to_numpy()
    nodes = op.LnID.to_numpy()
    volumes = op.particle.vol0.to_numpy()
    basis = []
    for k in range(6):
        tensor = np.zeros((3, 3))
        if k == 0:
            tensor = np.eye(3) * np.sqrt(2 / 3)
        elif k == 1:
            tensor = np.diag([1, -1, 0])
        elif k == 2:
            tensor = np.diag([-1, -1, 2]) / np.sqrt(3)
        else:
            i, j = [(1, 2), (0, 2), (0, 1)][k - 3]
            tensor[i, j] = tensor[j, i] = 1
        basis.append(tensor)
    for p in range(op.n_particles):
        for j in range(4):
            for k in range(6):
                B[6 * cells[p] + k, 2 * nodes[p, j] : 2 * nodes[p, j] + 2] += (
                    volumes[p] * basis[k][:2, :2] @ gradients[p, j]
                )
    inverse = op.inverse_mass.to_numpy().reshape(-1)
    cell_vol = np.bincount(cells, weights=volumes, minlength=n)
    compliance = np.array([0.4, 1.3, 1.3, 1.3, 1.3, 1.3]) / 1e5
    expected = op.dt**2 * np.einsum("ik,k,jk->ij", B, inverse, B) + np.diag(
        (2 * cell_vol[:, None] * compliance).reshape(-1)
    )
    np.testing.assert_allclose(_dense_system(op), expected, atol=1e-19, rtol=2e-13)
    assert np.linalg.eigvalsh(expected).min() > 0
    rng = np.random.default_rng(42)
    vector = rng.normal(size=6 * op.cell_capacity)
    op.stress.from_numpy(vector if assembly == "COO" else vector.reshape(-1, 3))
    op.multiply_stress()
    np.testing.assert_allclose(
        op.product.to_numpy().reshape(-1)[: 6 * n], expected @ vector[: 6 * n], atol=1e-19, rtol=2e-13
    )


@pytest.mark.parametrize("assembly", ["COO", "HashTriplet"])
def test_mixed_assembly_rebuilds_after_cell_count_changes(taichi_runtime, tmp_path, assembly):
    op = _make_mpm(tmp_path, assembly).enginer.particle_scene
    position = op.particle.x.to_numpy()
    op.prepare_system()
    assert op.cell_count == 4
    original = _dense_system(op)
    # Reuse the same allocations with four cells -> one cell -> four cells.
    op.particle.x.from_numpy(np.array(list(np.ndindex(2, 2)), dtype=float) * 0.025 + 0.225)
    op.prepare_system()
    assert op.cell_count == 1
    reduced = _dense_system(op)
    assert reduced.shape == (6, 6)
    vector = np.zeros(6 * op.cell_capacity)
    vector[:6] = np.arange(6) - 2.0
    op.stress.from_numpy(vector if assembly == "COO" else vector.reshape(-1, 3))
    op.multiply_stress()
    np.testing.assert_allclose(op.product.to_numpy().reshape(-1)[:6], reduced @ vector[:6], atol=1e-19, rtol=2e-13)
    op.particle.x.from_numpy(position)
    op.prepare_system()
    assert op.cell_count == 4
    np.testing.assert_allclose(_dense_system(op), original, atol=1e-19, rtol=2e-13)


@pytest.mark.parametrize("assembly", ["COO", "HashTriplet"])
def test_mixed_free_fall_and_failed_step_preserve_state(taichi_runtime, tmp_path, assembly):
    mpm = _make_mpm(tmp_path, assembly, gravity=[0, -9.8])
    op = mpm.enginer.particle_scene
    initial = op.particle.x.to_numpy()
    for step in range(1, 4):
        op.run_substep(op.substep, verbose=False)
        np.testing.assert_allclose(op.particle.v.to_numpy(), np.tile([0, -9.8 * step * op.dt], (4, 1)), atol=1e-13)
        np.testing.assert_allclose(
            op.particle.x.to_numpy(), initial + [0, -9.8 * op.dt**2 * step * (step + 1) / 2], atol=1e-14
        )
        np.testing.assert_allclose(
            op.elastic_deformation_gradient.to_numpy(), np.tile(np.eye(3), (4, 1, 1)), atol=1e-13
        )
    fields = (op.particle.x, op.particle.v, op.F0, op.elastic_deformation_gradient, op.particle_stress, op.gradv)
    before = [field.to_numpy() for field in fields]
    op.dt = 1.0
    with pytest.raises(RuntimeError, match="invalid geometry"):
        op.run_substep(op.substep, verbose=False)
    for field, expected in zip(fields, before):
        np.testing.assert_array_equal(field.to_numpy(), expected)
    assert op.step_count == 3


@pytest.mark.parametrize("assembly", ["COO", "HashTriplet"])
def test_mixed_nonconvergence_preserves_accepted_state(taichi_runtime, tmp_path, assembly):
    op = _make_mpm(
        tmp_path, assembly, max_iters=1, initial_deformation_gradient=np.tile(np.diag([0.9, 0.95, 1]), (4, 1, 1))
    ).enginer.particle_scene
    fields = (op.particle.x, op.particle.v, op.F0, op.elastic_deformation_gradient, op.particle_stress, op.gradv)
    before = [field.to_numpy() for field in fields]
    with pytest.raises(RuntimeError, match="did not converge"):
        op.run_substep(op.substep, verbose=False)
    for field, expected in zip(fields, before):
        np.testing.assert_array_equal(field.to_numpy(), expected)
    assert op.step_count == 0 and op.time == 0


@pytest.mark.parametrize("assembly", ["COO", "HashTriplet"])
def test_mixed_incompressible_limit(taichi_runtime, tmp_path, assembly):
    op = _make_mpm(tmp_path, assembly, material_options={"poisson_ratio": 0.5}).enginer.particle_scene
    positions = op.particle.x.to_numpy()
    op.particle.v.from_numpy(-10 * (positions - 0.275))
    op.run_substep(op.substep, verbose=False)
    assert op.material.normal_compliance == 0
    np.testing.assert_allclose(np.trace(op.gradv.to_numpy(), axis1=1, axis2=2), 0, atol=5e-7)


@pytest.mark.parametrize("assembly", ["COO", "HashTriplet"])
def test_mixed_nonzero_velocity_dirichlet(taichi_runtime, tmp_path, assembly):
    from src.mpm.boundaries.BoundaryCondition import DirichletBoundary

    boundary = DirichletBoundary()
    velocity = np.array([0.2, -0.1])
    boundary.append([list(range(98))], np.tile(velocity, 49).tolist())
    op = _make_mpm(tmp_path, assembly, dirichlet=boundary).enginer.particle_scene
    position = op.particle.x.to_numpy()
    op.run_substep(op.substep, verbose=False)
    np.testing.assert_allclose(op.particle.v.to_numpy(), np.tile(velocity, (4, 1)), atol=1e-14)
    np.testing.assert_allclose(op.particle.x.to_numpy(), position + op.dt * velocity, atol=1e-14)


@pytest.mark.parametrize("assembly", ["COO", "HashTriplet"])
@pytest.mark.parametrize("load", ["neumann", "particle_pressure"])
def test_mixed_external_force_momentum(taichi_runtime, tmp_path, assembly, load):
    from src.mpm.boundaries.BoundaryCondition import NeumannBoundary

    boundary = NeumannBoundary()
    if load == "neumann":
        boundary.append([[2 * (2 + 2 * 7)]], [10.0])
    op = _make_mpm(tmp_path, assembly, neumann=boundary if load == "neumann" else None).enginer.particle_scene
    if load == "particle_pressure":
        op.init_particle_pressure(np.array([0]), [100.0, 0.0], np.array([0.1]))
    op.run_substep(op.substep, verbose=False)
    momentum = np.sum(op.particle.m.to_numpy()[:, None] * op.particle.v.to_numpy(), axis=0)
    np.testing.assert_allclose(momentum, [10 * op.dt, 0], atol=1e-13, rtol=1e-13)


@pytest.mark.parametrize("assembly", ["COO", "HashTriplet"])
def test_mixed_finite_strain_plastic_step(taichi_runtime, tmp_path, assembly):
    deformation = np.tile(np.diag([0.99, 0.99, 1]), (4, 1, 1))
    mpm = _make_mpm(tmp_path, assembly, initial_deformation_gradient=deformation)
    op = mpm.enginer.particle_scene
    positions = op.particle.x.to_numpy()
    # An affine shear activates DP while compression supplies confinement.
    op.particle.v.from_numpy(np.column_stack((200 * (positions[:, 1] - 0.275), np.zeros(4))))
    result = op.run_substep(op.substep, verbose=False)
    assert result["residual"] <= op.tol
    assert result["iterations"] > 0
    stress = op.particle_stress.to_numpy()
    pressure = -np.trace(stress, axis1=1, axis2=2) / np.sqrt(6)
    dev = stress + pressure[:, None, None] * np.eye(3) * np.sqrt(2 / 3)
    shear = np.linalg.norm(dev, axis=(1, 2)) / np.sqrt(2)
    assert np.max(shear) > 0
    assert np.max(shear - op.material.friction * pressure - op.material.strength) < 1e-8
    assert np.any(np.abs(shear - op.material.friction * pressure - op.material.strength) < 1e-8)
    assert np.all(np.linalg.det(op.elastic_deformation_gradient.to_numpy()) > 0)
    assert np.all(np.linalg.det(op.F0.to_numpy()) > 0)


@pytest.mark.isolated_dimension(3)
@pytest.mark.parametrize("assembly", ["COO", "HashTriplet"])
def test_mixed_3d_free_fall(taichi_runtime, tmp_path, assembly):
    op = _make_mpm(tmp_path, assembly, dimension=3, gravity=[0, 0, -9.8]).enginer.particle_scene
    op.run_substep(op.substep, verbose=False)
    np.testing.assert_allclose(op.particle.v.to_numpy(), np.tile([0, 0, -0.0098], (8, 1)), atol=1e-13)


def test_mixed_public_configuration_validation(taichi_runtime, tmp_path):
    from src.mpm import MPM

    for options in ({"solver_type": "Explicit"}, {"configuration": "TLMPM"}, {"ipc": True}, {"shape_function": "GIMP"}):
        mpm = MPM(log=False)
        with pytest.raises(RuntimeError, match="Mixed MPM"):
            mpm.set_configuration(dimension=2, mixed=True, **{"solver_type": "Implicit", **options}, log=False)
    with pytest.raises(ValueError, match="COO or HashTriplet"):
        _make_mpm(tmp_path, "MatrixFree")
    with np.errstate(over="ignore"), pytest.raises(ValueError, match="finite positive determinants"):
        _make_mpm(tmp_path, initial_deformation_gradient=np.tile(np.diag([1e200, 1e200, 1]), (4, 1, 1)))


@pytest.mark.isolated_dimension(3)
@pytest.mark.parametrize("assembly", ["COO", "HashTriplet"])
def test_newton_finite_strain_trajectory(taichi_runtime, tmp_path, assembly):
    from src.mpm import MPM

    data = json.loads((Path(__file__).resolve().parents[2] / "data/mpm/newton_implicit_mpm.json").read_text())[
        "trajectory"
    ]
    mpm = MPM(log=False)
    mpm.set_configuration(dimension=3, solver_type="Implicit", mixed=True, log=False)
    body = mpm.create_body()
    body.add_particles(np.array(data["points"]), volume=data["volume"], init_v=[0, 0, 0])
    mpm.add_body(body)
    mpm.add_material(
        material="DruckerPrager",
        **{
            key: data[key]
            for key in ("density", "young_modulus", "poisson_ratio", "friction_angle", "dilation_angle", "cohesion")
        },
    )
    mpm.set_solver(
        {
            "domain": [0.6] * 3,
            "dx": data["dx"],
            "dt": data["dt"],
            "gravity": [0, 0, 0],
            "visualize": False,
            "path": str(tmp_path),
            "initial_deformation_gradient": data["initial_F"],
            "assemble_type": assembly,
            "residual": 1e-11,
        },
        log=False,
    )
    mpm.add_engine()
    op = mpm.enginer.particle_scene
    op.particle.v.from_numpy(np.array(data["velocity"]))
    for expected in data["steps"]:
        op.run_substep(op.substep, verbose=False)
        np.testing.assert_allclose(op.particle.x.to_numpy(), expected["position"], atol=2e-7, rtol=0)
        np.testing.assert_allclose(op.particle.v.to_numpy(), expected["velocity"], atol=1e-4, rtol=1e-4)
        np.testing.assert_allclose(
            op.elastic_deformation_gradient.to_numpy(), expected["elastic_F"], atol=5e-6, rtol=1e-4
        )
        np.testing.assert_allclose(
            op.particle_stress.to_numpy(), -np.array(expected["compression_stress"]), atol=0.1, rtol=1e-4
        )
        np.testing.assert_allclose(op.gradv.to_numpy(), expected["velocity_gradient"], atol=1e-3, rtol=1e-4)
