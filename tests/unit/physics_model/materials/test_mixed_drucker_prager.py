import numpy as np
import json
from pathlib import Path
import pytest
import taichi as ti
from src.physics_model.constitutive_model.MaterialKernel import tensor_to_db16, db16_to_tensor


@ti.kernel
def _integrate(model: ti.template(), trial: ti.types.ndarray(), result: ti.types.ndarray()):
    for i in range(trial.shape[0]):
        vector = ti.Vector([trial[i, j] for j in ti.static(range(6))])
        stress = model.integrate_mixed_stress(ti.Vector([1.0 for j in ti.static(range(6))]), -vector)
        tensor = db16_to_tensor(stress)
        stress = tensor_to_db16(tensor)
        for j in ti.static(range(6)):
            result[i, j] = stress[j]


@ti.kernel
def _anisotropic(
    model: ti.template(), diagonal: ti.types.ndarray(), rhs: ti.types.ndarray(), output: ti.types.ndarray()
):
    D = ti.Vector([diagonal[k] for k in ti.static(range(6))])
    b = ti.Vector([rhs[k] for k in ti.static(range(6))])
    stress = model.integrate_mixed_stress(D, b)
    plastic = D * stress + b
    for k in ti.static(range(6)):
        output[k] = plastic[k]


@ti.kernel
def _virtual_work(
    tensors: ti.types.ndarray(), gradients: ti.types.ndarray(), velocities: ti.types.ndarray(), work: ti.types.ndarray()
):
    for i in range(tensors.shape[0]):
        tensor = ti.Matrix([[tensors[i, k, l] for l in ti.static(range(3))] for k in ti.static(range(3))])
        grad = ti.Vector([gradients[i, k] for k in ti.static(range(3))])
        velocity = ti.Vector([velocities[i, k] for k in ti.static(range(3))])
        strain = 0.5 * (velocity.outer_product(grad) + grad.outer_product(velocity))
        work[i, 0] = 2 * tensor_to_db16(tensor).dot(tensor_to_db16(strain))
        work[i, 1] = velocity.dot(db16_to_tensor(tensor_to_db16(tensor)) @ grad)


def test_db16_virtual_work_matches_newton_test(taichi_runtime):
    import itertools

    tensors = []
    for row, col in itertools.combinations_with_replacement(range(3), 2):
        sigma = np.zeros((3, 3))
        sigma[row, col] = sigma[col, row] = 1
        tensors.append(sigma)
    tensors.extend([np.eye(3), [[2, -0.3, 0.7], [-0.3, -1, 0.4], [0.7, 0.4, 3]]])
    axes = np.eye(3).tolist()
    cases = itertools.product([*axes, [0.3, -0.7, 1.1]], [*axes, [-0.6, 0.8, 0.2]], tensors)
    gradients, velocities, tensors = (np.array(values, dtype=float) for values in zip(*cases))
    expected = np.einsum("ni,nij,nj->n", velocities, tensors, gradients)
    work = np.zeros((128, 2))
    _virtual_work(tensors, gradients, velocities, work)
    np.testing.assert_allclose(work, np.repeat(expected[:, None], 2, axis=1), atol=2e-14, rtol=2e-14)


@pytest.mark.parametrize("dilation", [0, 10, 30])
def test_mixed_dp_elastic_shear_apex_and_flow(taichi_runtime, dilation):
    from src.physics_model.constitutive_model.finite_strain.DruckerPrager import FiniteStrainDruckerPragerModel

    model = FiniteStrainDruckerPragerModel().initialize_mixed_from_kwargs(
        young_modulus=1e5, friction_angle=30, dilation_angle=dilation, cohesion=2
    )
    trial = np.array([[10, 0, 0, 0, 0, 0], [10, 20, 10, -5, 3, -1], [-100, 1, 0, 0, 0, 0]], dtype=float)
    result = np.zeros_like(trial)
    _integrate(model, trial, result)
    np.testing.assert_allclose(result[0], trial[0], atol=1e-13)
    np.testing.assert_allclose(result[2], [-model.strength / model.friction, 0, 0, 0, 0, 0], atol=1e-12)
    shear = np.linalg.norm(result[1, 1:])
    np.testing.assert_allclose(shear, model.strength + model.friction * result[1, 0], atol=1e-12)
    plastic = result[1] - trial[1]
    np.testing.assert_allclose(plastic[0], model.dilation * np.linalg.norm(plastic[1:]), atol=1e-12)
    assert np.dot(result[1, 1:], plastic[1:]) < 0


@pytest.mark.parametrize(
    "options",
    [{"poisson_ratio": 0.6}, {"density": 0}, {"cohesion": -1}, {"dilation_angle": 31}, {"hardening_modulus": 10}],
)
def test_mixed_dp_rejects_invalid_parameters(options):
    from src.physics_model.constitutive_model.finite_strain.DruckerPrager import FiniteStrainDruckerPragerModel

    with pytest.raises(ValueError):
        FiniteStrainDruckerPragerModel().initialize_mixed_from_kwargs(young_modulus=1e5, **options)


@pytest.mark.parametrize("case_index", range(7))
def test_newton_flow_rule_reference(taichi_runtime, case_index):
    from src.physics_model.constitutive_model.finite_strain.DruckerPrager import FiniteStrainDruckerPragerModel

    data = json.loads((Path(__file__).resolve().parents[3] / "data/mpm/newton_implicit_mpm.json").read_text())
    case = data["local_cases"][case_index]
    parameters = case["yield_parameters"]
    model = FiniteStrainDruckerPragerModel().initialize_mixed_from_kwargs(young_modulus=1e5)
    model.friction = parameters[3] / parameters[0]
    model.dilation = parameters[4] * model.friction
    model.strength = parameters[2]
    # Reproduce each upstream test's pressure bound independently of the physical c/phi API.
    model.mixed_pressure_min = -max(0.0, parameters[1])
    output = np.zeros(6)
    _anisotropic(model, np.array(case["diagonal"]), np.array(case["rhs"]), output)
    np.testing.assert_allclose(output, case["plastic"], rtol=3e-6, atol=3e-5, err_msg=case["test"])


@pytest.mark.parametrize("surface", ["Circumscribed", "MiddleCircumscribed", "Inscribed"])
def test_mixed_parameters_match_standard_dp(surface):
    from src.physics_model.constitutive_model.finite_strain.DruckerPrager import FiniteStrainDruckerPragerModel

    parameters = dict(
        young_modulus=1e5,
        poisson_ratio=0.3,
        density=1000,
        friction_angle=30,
        dilation_angle=10,
        cohesion=1200,
        yield_surface_type=surface,
    )
    standard = FiniteStrainDruckerPragerModel().initialize_from_kwargs(**parameters)
    mixed = FiniteStrainDruckerPragerModel().initialize_mixed_from_kwargs(**parameters)
    assert mixed.q_friction == pytest.approx(standard.q_friction)
    assert mixed.k_cohesion == pytest.approx(standard.k_cohesion)
    assert mixed.alpha == pytest.approx(standard.alpha)
    assert mixed.beta == pytest.approx(standard.beta)
    assert mixed.strength == pytest.approx(standard.cohesive_yield_stress / np.sqrt(2))
    assert mixed.mixed_pressure_min == pytest.approx(-np.sqrt(1.5) * 1200 / np.tan(np.pi / 6))


def test_circumscribed_cohesion_has_standard_strength_units():
    from src.physics_model.constitutive_model.finite_strain.DruckerPrager import FiniteStrainDruckerPragerModel

    c, phi = 1200.0, np.pi / 6
    model = FiniteStrainDruckerPragerModel().initialize_mixed_from_kwargs(
        young_modulus=1e5, cohesion=c, friction_angle=30
    )
    # Circumscribed DP matches the Mohr-Coulomb triaxial-compression strength.
    uniaxial_compression = 3 * model.k_cohesion / (np.sqrt(3) - model.q_friction)
    assert uniaxial_compression == pytest.approx(2 * c * np.cos(phi) / (1 - np.sin(phi)))
    assert model.k_cohesion / model.q_friction == pytest.approx(c / np.tan(phi))


@pytest.mark.parametrize("dilation", [0, 10, 30])
def test_mixed_yield_and_flow_match_standard_dp(taichi_runtime, dilation):
    from src.physics_model.constitutive_model.finite_strain.DruckerPrager import FiniteStrainDruckerPragerModel

    model = FiniteStrainDruckerPragerModel().initialize_mixed_from_kwargs(
        young_modulus=1e5, cohesion=1200, friction_angle=30, dilation_angle=dilation
    )
    pressure = 1e4
    trial = np.array([np.sqrt(1.5) * pressure, 0, 0, 0, 0, -10 * (model.q_friction * pressure + model.k_cohesion)])
    D = np.array([2, 0.5, 1, 3, 0.1, 1.5])
    rhs = -D * trial
    plastic = np.zeros(6)
    _anisotropic(model, D, rhs, plastic)
    tau = (plastic - rhs) / D
    # DB16 coordinates give sqrt(J2) = ||tau_T|| and I1 = -sqrt(6)*tau_N.
    sqrt_J2 = np.linalg.norm(tau[1:])
    I1 = -np.sqrt(6) * tau[0]
    assert sqrt_J2 + model.q_friction * I1 / 3 - model.k_cohesion == pytest.approx(0, abs=2e-8)
    multiplier = 2 * np.linalg.norm(plastic[1:])
    assert multiplier > 0
    q_dilation = 6 * np.sin(np.radians(dilation)) / (np.sqrt(3) * (3 - np.sin(np.radians(dilation))))
    expected_flow = -multiplier * tau / (2 * sqrt_J2)
    expected_flow[0] = multiplier * q_dilation / np.sqrt(6)
    np.testing.assert_allclose(plastic, expected_flow, rtol=2e-12, atol=2e-8)


def test_mixed_cohesive_tension_and_zero_friction(taichi_runtime):
    from src.physics_model.constitutive_model.finite_strain.DruckerPrager import FiniteStrainDruckerPragerModel

    model = FiniteStrainDruckerPragerModel().initialize_mixed_from_kwargs(
        young_modulus=1e5, cohesion=1200, friction_angle=30
    )
    apex = -np.sqrt(1.5) * 1200 / np.tan(np.pi / 6)
    trial = np.zeros((2, 6))
    trial[:, 0] = [0.5 * apex, 2 * apex]
    result = np.zeros_like(trial)
    _integrate(model, trial, result)
    np.testing.assert_allclose(result[:, 0], [0.5 * apex, apex], rtol=2e-13)
    model = FiniteStrainDruckerPragerModel().initialize_mixed_from_kwargs(
        young_modulus=1e5, cohesion=1200, friction_angle=0
    )
    trial = np.array([[-1e4, 1e5, 0, 0, 0, 0]], dtype=float)
    result = np.zeros_like(trial)
    _integrate(model, trial, result)
    np.testing.assert_allclose(result[0, :2], [-1e4, model.k_cohesion], rtol=2e-13)


@pytest.mark.parametrize("case_index", range(9))
def test_physical_cohesion_and_angles_match_newton(taichi_runtime, case_index):
    from src.physics_model.constitutive_model.finite_strain.DruckerPrager import FiniteStrainDruckerPragerModel

    data = json.loads((Path(__file__).resolve().parents[3] / "data/mpm/newton_implicit_mpm.json").read_text())
    case = data["standard_dp_cases"][case_index]
    model = FiniteStrainDruckerPragerModel().initialize_mixed_from_kwargs(
        young_modulus=1e5, **{key: case[key] for key in ("cohesion", "friction_angle", "dilation_angle")}
    )
    result = np.zeros(6)
    _anisotropic(model, np.array(case["diagonal"]), np.array(case["rhs"]), result)
    # Upstream uses float32 at stresses of order 1e5 Pa.
    np.testing.assert_allclose(result, case["plastic"], rtol=4e-6, atol=0.03, err_msg=case["branch"])
