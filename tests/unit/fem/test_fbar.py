"""Variational and invariance checks for nodally averaged finite-strain F-bar."""

import numpy as np
import pytest
import taichi as ti

from src.fem import FEM
from src.fem.MaterialManager import FEMMaterialManager
from src.fem.elements.Utilities import create_element
from src.fem.engines.ClassicalAssembler import ClassicalAssembler
from src.fem.generator.MeshGenerator import FEMGenerateManager
from src.utils.errors import InvertedElementError, SimulationStateError

pytestmark = [
    pytest.mark.unit,
    pytest.mark.fem,
    pytest.mark.assembly,
    pytest.mark.cpu,
    pytest.mark.isolated_dimension(3),
]


@pytest.fixture(autouse=True)
def runtime():
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f64, cpu_max_num_threads=4, offline_cache=False)
    yield
    ti.reset()


def make_assembler(fbar=True, poisson=0.495):
    mesh = FEMGenerateManager().create_box(size=(1.0, 0.8, 0.6), divisions=(2, 2, 2), element_type="TET4")
    element = create_element(mesh)
    material = FEMMaterialManager().material_handle(
        "NeoHookean", young_modulus=2.0e4, poisson_ratio=poisson, density=1.0
    )
    assembler = ClassicalAssembler(mesh, element, material, allocate_hessian=False, fbar=fbar)
    return mesh, element, material, assembler


def reference_energy(element, material, positions):
    """Independent dense incidence projection; no production stress or derivative."""
    deformation = element.deformation_gradients(positions)[:, 0]
    volume = element.reference_weights[:, 0]
    incidence = np.zeros((len(positions), len(volume)))
    for cell, nodes in enumerate(element.connectivity):
        incidence[nodes, cell] = volume[cell] / 4.0
    nodal_jacobian = incidence @ np.linalg.det(deformation) / incidence.sum(axis=1)
    averaged_jacobian = nodal_jacobian[element.connectivity].mean(axis=1)
    modified = deformation * (averaged_jacobian / np.linalg.det(deformation))[:, None, None] ** (1.0 / 3.0)
    log_j = np.log(np.linalg.det(modified))
    lame_lambda, shear = material.lame_parameters
    density = shear / 2.0 * ((modified**2).sum(axis=(1, 2)) - 3.0) - shear * log_j + lame_lambda / 2.0 * log_j**2
    return volume @ density


def test_nonuniform_energy_force_and_objectivity():
    mesh, element, material, assembler = make_assembler()
    rng = np.random.default_rng(420)
    positions = mesh.points @ np.array([[1.04, 0.03, 0.0], [0.0, 0.97, 0.02], [0.01, 0.0, 1.0]]).T
    positions += rng.normal(scale=0.008, size=positions.shape)
    energy, force, _, stress = assembler.assemble(positions, need_stress=True)
    np.testing.assert_allclose(energy, reference_energy(element, material, positions), rtol=2e-12)
    np.testing.assert_allclose(force.sum(axis=0), 0.0, atol=2e-10)
    np.testing.assert_allclose(np.cross(positions, force).sum(axis=0), 0.0, atol=2e-10)
    np.testing.assert_allclose(stress, stress.transpose(0, 2, 1), atol=2e-10)
    for _ in range(3):
        direction = rng.normal(size=positions.shape)
        direction /= np.linalg.norm(direction)
        for epsilon in (2e-6, 1e-6):
            derivative = (
                reference_energy(element, material, positions + epsilon * direction)
                - reference_energy(element, material, positions - epsilon * direction)
            ) / (2 * epsilon)
            np.testing.assert_allclose(np.sum(force * direction), derivative, rtol=2e-7, atol=2e-6)

    rotation = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    moved_energy, moved_force, _, _ = assembler.assemble(positions @ rotation.T + [2.0, -1.0, 0.4])
    np.testing.assert_allclose(moved_energy, energy, rtol=2e-12)
    np.testing.assert_allclose(moved_force, force @ rotation.T, rtol=2e-12, atol=2e-9)
    # The force-only integration path must reset all averaging accumulators.
    assembler.positions.from_numpy(positions)
    for _ in range(2):
        np.testing.assert_allclose(assembler.assemble_force_device(assembler.positions).to_numpy(), force, atol=2e-9)
    np.testing.assert_allclose(
        assembler.deformation_gradient.to_numpy(), element.deformation_gradients(positions), atol=2e-15
    )


def test_affine_patch_matches_original_neo_hookean():
    mesh, element, material, assembler = make_assembler()
    ordinary = ClassicalAssembler(mesh, element, material, allocate_hessian=False)
    assert not ordinary.fbar
    for deformation in (
        np.eye(3),
        np.diag([0.98, 0.98, 0.98]),
        np.array([[1.1, 0.1, 0.0], [0.0, 0.94, 0.0], [0.0, 0.0, 1.0]]),
    ):
        positions = mesh.points @ deformation.T
        actual = assembler.assemble(positions, need_stress=True)
        expected = ordinary.assemble(positions, need_stress=True)
        np.testing.assert_allclose(actual[0], expected[0], rtol=2e-12, atol=2e-10)
        np.testing.assert_allclose(actual[1], expected[1], rtol=2e-12, atol=2e-9)
        np.testing.assert_allclose(actual[3], expected[3], rtol=2e-12, atol=2e-8)


@pytest.mark.parametrize("invalid", [-1.0, 0.0, np.nan, np.inf])
def test_invalid_physical_geometry_is_rejected(invalid):
    mesh, _, _, assembler = make_assembler()
    positions = mesh.points.copy()
    positions[:, 0] *= invalid
    with pytest.raises(InvertedElementError, match="physical element Jacobians"):
        assembler.assemble(positions)


@pytest.mark.parametrize(
    "option,element,model,solver,error",
    [
        (True, "TET4", "NeoHookean", "Explicit", None),
        (False, "TET4", "NeoHookean", "Explicit", None),
        ("False", "TET4", "NeoHookean", "Explicit", TypeError),
        (True, "HEX8", "NeoHookean", "Explicit", ValueError),
        (True, "TET4", "StVK", "Explicit", ValueError),
        (True, "TET4", "NeoHookean", "Implicit", ValueError),
    ],
)
def test_public_switch_and_unsupported_paths(option, element, model, solver, error):
    fem = FEM(log=False)
    fem.set_configuration(dimension=3, solver_type=solver)
    fem.add_mesh(geometry="box", size=(1.0, 1.0, 1.0), divisions=(1, 1, 1), element_type=element)
    fem.add_material(model, young_modulus=2e4, poisson_ratio=0.495, density=1.0)
    fem.set_solver(fbar=option, dt=1e-5, step=1)
    if error:
        with pytest.raises(error, match="F-bar|fbar"):
            fem.build()
    else:
        engine = fem.build()
        assert engine.classical_assembler.fbar == option
        engine.substep()
        np.testing.assert_allclose(engine.positions, engine.mesh.points, atol=1e-12)
        if option:
            with pytest.raises(SimulationStateError, match="Hessian storage"):
                engine.assemble_internal(need_stiffness=True)
