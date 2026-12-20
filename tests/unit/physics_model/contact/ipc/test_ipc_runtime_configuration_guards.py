from types import SimpleNamespace

import pytest

pytestmark = [pytest.mark.unit, pytest.mark.ipc, pytest.mark.contact]

from src.dem.Simulation import Simulation
from src.dem.engines.AffineBodyEngine import AffineBodyEngine
from src.fempm.contact.IPC import IPCModel
from src.fempm.mainFEMPM import FEMPM
from src.mpm.mainMPM import MPM
from geotaichi import MPDEM
from src.utils import GlobalVariable


def test_affine_ipc_parameter_setter_is_frozen_after_initialization():
    sims = object.__new__(Simulation)
    sims._affine_body_parameters_frozen = False
    sims.affine_friction_mode = "lagged"
    original_mode = sims.affine_friction_mode
    sims.freeze_affine_body_parameters()

    with pytest.raises(RuntimeError, match="cannot be changed after engine"):
        sims.set_affine_body_parameters(friction_mode="fully_implicit")

    assert sims.affine_friction_mode == original_mode


def test_affine_engine_initialization_freezes_operator_parameters():
    calls = []
    engine = AffineBodyEngine()
    engine.state = object()
    engine.operator = SimpleNamespace(use_newmark=False)
    sims = SimpleNamespace(
        search="LinkedCell",
        wall_type=0,
        enable_step_retry=False,
        step_retry_max_retries=0,
        step_retry_reduction=0.5,
        step_retry_minimum_timestep=0.0,
        freeze_affine_body_parameters=lambda: calls.append("affine"),
    )

    engine.initialize(sims, SimpleNamespace(affine_bodies=[object()]))

    assert calls == ["affine"]


def test_public_direct_mpm_rejects_multibody_ipc():
    mpm = object.__new__(MPM)
    mpm.direct_bodies = SimpleNamespace(bodies={"first": object(), "second": object()})
    mpm.sims = SimpleNamespace(ipc_contact=True)

    with pytest.raises(NotImplementedError, match="self/multibody IPC"):
        mpm._build_particle_engine()


@pytest.mark.parametrize("is_cloth", [False, True])
def test_public_fempm_rejects_soft_particle_mpm_ipc(is_cloth):
    coupling = object.__new__(FEMPM)
    coupling.sims = SimpleNamespace(delta=1.0e-3)
    coupling._memory = {}
    coupling.contactor = SimpleNamespace(model=object.__new__(IPCModel))
    coupling.mpm = SimpleNamespace(sims=SimpleNamespace(dimension=3, soft_particle=True))
    coupling.fem = SimpleNamespace(scene=SimpleNamespace(material=SimpleNamespace(is_cloth=is_cloth)))

    with pytest.raises(NotImplementedError, match="FEMPM IPC requires continuum MPM"):
        coupling.add_essentials()


@pytest.mark.parametrize("key", ["soft_rigid_contact", "lsmpm_soft_rigid_contact"])
def test_lsmpm_rejects_ipc_contact_configuration(taichi_runtime, key):
    dem = MPDEM(log=False).dem

    with pytest.raises(RuntimeError, match="requires explicit DEM"):
        dem.set_configuration(domain=[1, 1, 1], scheme="LSMPM", log=False, **{key: "BarrierIPC"})


def test_mpm_soft_particle_mode_rejects_ipc(taichi_runtime, monkeypatch):
    monkeypatch.setattr(GlobalVariable, "DIMENSION", 3)
    mpm = MPM(log=False)
    mpm.set_configuration(domain=[1, 1, 1], mode="SoftParticle", configuration="TLMPM", log=False)

    with pytest.raises(RuntimeError, match="soft particles require explicit"):
        mpm.add_contact("BarrierIPC")


def test_mpm_soft_particle_configuration_rejects_ipc(taichi_runtime, monkeypatch):
    monkeypatch.setattr(GlobalVariable, "DIMENSION", 3)
    mpm = MPM(log=False)

    with pytest.raises(RuntimeError, match="soft particles require explicit"):
        mpm.set_configuration(domain=[1, 1, 1], mode="SoftParticle", configuration="TLMPM", ipc=True, log=False)
