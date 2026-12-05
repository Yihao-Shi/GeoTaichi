"""Both MPM input styles enter the ordinary physical engine lifecycle."""

import numpy as np
import pytest

pytestmark = [pytest.mark.cpu, pytest.mark.serial, pytest.mark.isolated_dimension(2)]


@pytest.mark.parametrize("configuration", ["ULMPM", "TLMPM"])
@pytest.mark.parametrize("mapping", ["USL", "USF", "MUSL"])
def test_particle_input_uses_ordinary_explicit_mapping(taichi_runtime, tmp_path, configuration, mapping):
    from src.mpm import MPM
    from src.mpm.engines.TLExplicitEngine import TLExplicitEngine
    from src.mpm.engines.ULExplicitEngine import ULExplicitEngine

    model = MPM(log=False)
    model.set_configuration(
        dimension=2,
        solver_type="Explicit",
        configuration=configuration,
        mapping=mapping,
        log=False,
    )
    positions = np.array([[0.25, 0.25], [0.35, 0.25], [0.25, 0.35], [0.35, 0.35]])
    velocity = np.array([0.2, -0.1])
    body = model.create_body()
    body.add_particles(positions, volume=0.01, init_v=velocity)
    model.add_body(body)
    model.add_material(material="LinearElastic", density=1000.0, young_modulus=1e5, poisson_ratio=0.3)
    model.set_solver(
        {
            "domain": [1.0, 1.0],
            "dx": 0.1,
            "dt": 1e-4,
            "gravity": [0.0, 0.0],
            "step": 2,
            "interval": 1,
            "visualize": False,
            "path": str(tmp_path),
        },
        log=False,
    )
    from src.utils.RuntimeHook import python_callback

    callbacks, accepted_steps = [], []
    model.run(
        verbose=False,
        postprocessing=[lambda: callbacks.append(model.sims.current_step)],
        function=python_callback(lambda: accepted_steps.append(model.sims.current_step)),
    )

    expected_engine = ULExplicitEngine if configuration == "ULMPM" else TLExplicitEngine
    assert type(model.enginer) is expected_engine
    assert model.enginer.compute.__func__ is getattr(expected_engine, mapping.lower() + "_updating")
    state = model.enginer.particle_scene
    np.testing.assert_allclose(state.particle.x.to_numpy(), positions + 2e-4 * velocity, atol=1e-12)
    np.testing.assert_allclose(state.particle.v.to_numpy(), np.tile(velocity, (4, 1)), atol=1e-12)
    np.testing.assert_allclose(state.particle.stress.to_numpy(), 0.0, atol=1e-10)
    assert state.step_count == model.sims.current_step == 2
    assert state.time == model.sims.current_time == pytest.approx(2e-4)
    assert callbacks == [0, 1, 2]
    assert accepted_steps == [1, 2]
    assert len(state.history) == 2


@pytest.mark.parametrize("configuration", ["ULMPM", "TLMPM"])
def test_finite_strain_implicit_runs_through_common_solver(taichi_runtime, tmp_path, configuration):
    from src.mpm import MPM
    from src.mpm.engines.TLImplicitEngine import TLImplicitEngine
    from src.mpm.engines.ULImplicitEngine import ImplicitEngine

    model = MPM(log=False)
    model.set_configuration(
        dimension=2,
        solver_type="Implicit",
        configuration=configuration,
        log=False,
    )
    positions = np.array([[0.25, 0.25], [0.35, 0.25], [0.25, 0.35], [0.35, 0.35]])
    velocity = np.array([0.2, -0.1])
    body = model.create_body()
    body.add_particles(positions, volume=0.01, init_v=velocity)
    model.add_body(body)
    model.add_material(material="NeoHookean", density=1000.0, young_modulus=1e5, poisson_ratio=0.3)
    model.set_solver(
        {
            "domain": [1.0, 1.0],
            "dx": 0.1,
            "dt": 1e-4,
            "gravity": [0.0, 0.0],
            "step": 2,
            "interval": 1,
            "scale": 1.0,
            "visualize": False,
            "path": str(tmp_path),
        },
        log=False,
    )
    model.run(verbose=False)

    assert type(model.enginer) is (ImplicitEngine if configuration == "ULMPM" else TLImplicitEngine)
    state = model.enginer.iterator
    np.testing.assert_allclose(state.particle.x.to_numpy(), positions + 2e-4 * velocity, atol=1e-10)
    np.testing.assert_allclose(state.F0.to_numpy(), np.tile(np.eye(2), (4, 1, 1)), atol=1e-10)
    assert state.step_count == model.sims.current_step == 2
    assert state.time == model.sims.current_time == pytest.approx(2e-4)


@pytest.mark.parametrize("keyword", ["mpm_backend", "solver_backend", "backend"])
def test_backend_selection_option_is_rejected(taichi_runtime, keyword):
    from src.mpm import MPM
    from src.utils.errors import ConfigurationError

    with pytest.raises(ConfigurationError, match="selects its engine from the model inputs"):
        MPM(log=False).set_configuration(**{keyword: "Direct"}, log=False)


def test_body_input_is_inferred_before_solver_options(taichi_runtime, tmp_path):
    from src.mpm import MPM
    from src.mpm.engines.ULImplicitEngine import ImplicitEngine

    model = MPM(log=False)
    model.set_configuration(dimension=2, solver_type="Implicit", domain=[1.0, 1.0], log=False)
    # Coupling factories may request Lagrangian particle fields before bodies are supplied.
    model.sims.set_mpm_coupling("Lagrangian")
    body = model.create_body()
    assert model.sims.coupling is False
    body.add_particles(np.array([[0.25, 0.25]]), volume=0.01)
    model.add_body(body)
    model.add_material(
        model="NeoHookean",
        material={
            "Density": 1000.0,
            "YoungModulus": 1e5,
            "PoissonRatio": 0.3,
        },
    )
    model.add_element({"ElementSize": [0.1, 0.1]})
    model.set_solver(
        {
            "Timestep": 1e-3,
            "SimulationTime": 0.0,
            "SavePath": str(tmp_path),
            "visualize": False,
        },
        log=False,
    )
    model.add_engine()
    assert type(model.enginer) is ImplicitEngine
    assert model.enginer.iterator.n_particles == 1


def test_mixing_allocated_region_grid_with_body_input_is_rejected(taichi_runtime):
    from src.mpm import MPM
    from src.utils.errors import SimulationStateError

    model = MPM(log=False)
    model.scene.element = object()
    with pytest.raises(SimulationStateError, match="two particle state layouts cannot be mixed"):
        model.create_body()
