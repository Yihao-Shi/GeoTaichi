from types import SimpleNamespace

import numpy as np
import pytest
import taichi as ti
from scipy.sparse import csr_matrix

import src.mpm.config as mpm_config
from src.igampm.engines.CoupledEngine import Engine as IGAEngine
from src.linear_solver.BuildTriplet import BuildTriplet
from src.linear_solver.CoordinateSparseMatrix import CoordinateSparseMatrix
from src.mpm.engines.IPCOperator import IPCOperator


def _identity_hash(dimension):
    matrix = BuildTriplet(
        dim=dimension,
        max_pairs_num=1,
        max_nonzeros=1,
        max_active_nodes=1,
        symmetric=False,
        matrix_symmetric=False,
        solver="BiCGSTAB",
        device_reduction=True,
    )
    matrix.load_from_scipy_blocks(csr_matrix(np.eye(dimension)), active_nodes=1)
    return matrix


@pytest.mark.parametrize("scale", [1.0e-11, 1.0e-16])
def test_mpm_fully_implicit_linear_solve_resolves_rhs_below_configured_tolerance(taichi_runtime, scale):
    dimension = mpm_config.DIM
    matrix = _identity_hash(dimension)
    rhs = ti.field(ti.f64, shape=dimension)
    rhs.fill(scale)
    correction = ti.field(ti.f64, shape=dimension)
    contact = object.__new__(IPCOperator)
    contact.friction_mode = "fully_implicit"
    contact.cuda_monolithic_solver = True
    contact.mpm = SimpleNamespace(
        active_dof=dimension,
        rhs=rhs,
        incre_resolution=correction,
        linear_solver_tolerance=1.0e-10,
        linear_solver_relative_tolerance=0.0,
        linear_solver_max_iters=50,
    )
    contact.assemble_current_system = lambda disp: matrix
    result = contact.solve_current_system()
    assert result["converged"]
    np.testing.assert_allclose(correction.to_numpy(), scale, rtol=1.0e-12, atol=0.0)


@pytest.mark.parametrize("backend", ["HashTriplet", "COO"])
def test_iga_fully_implicit_newton_resolves_small_force_with_coarse_linear_settings(taichi_runtime, backend):
    engine = object.__new__(IGAEngine)
    engine.assemble_type = backend
    engine.monolithic_solver_name = "BiCGSTAB"
    engine.monolithic_linear_solver_tolerance = 1.0e-10
    engine.monolithic_linear_solver_relative_tolerance = 1.0
    engine.monolithic_linear_solver_max_iters = 50
    engine.fully_implicit_force_rtol = 1.0e-8
    engine.monolithic_rhs = ti.field(ti.f64, shape=3)
    engine.monolithic_rhs.fill(1.0e-11)
    engine.monolithic_correction = ti.field(ti.f64, shape=3)
    if backend == "HashTriplet":
        engine.monolithic_hash_matrix = _identity_hash(3)
    else:
        matrix = CoordinateSparseMatrix(3, 3, preconditioned=True, symmetry=False)
        matrix.rows.from_numpy(np.arange(3, dtype=np.int32))
        matrix.cols.from_numpy(np.arange(3, dtype=np.int32))
        matrix.data.fill(1.0)
        matrix.linear_operator.update_nnz(3)
        engine.monolithic_coo_matrix = matrix
        engine.monolithic_coo_diagonal = ti.field(ti.f64, shape=3)
        engine.monolithic_coo_diagonal.fill(1.0)
    system = {"active_nodes": 1, "active_dof": 3, "active_mpm_dof": 3}
    engine.assemble_monolithic_newton_system = lambda **kwargs: system.copy()
    engine._save_device_monolithic_entry_displacements = lambda: None
    engine._restore_device_monolithic_entry_displacements = lambda: None
    engine._initialize_fully_implicit_velocity_guess_device = lambda: None
    engine._device_physical_residual_squared = lambda dofs: float(
        engine.monolithic_rhs.to_numpy() @ engine.monolithic_rhs.to_numpy()
    )
    engine._device_dirichlet_residual = lambda dofs: 0.0
    engine._split_device_monolithic_correction = lambda dofs: None
    engine._assemble_device_physical_tangent_product = lambda **kwargs: -float(
        engine.monolithic_rhs.to_numpy() @ engine.monolithic_correction.to_numpy()
    )
    engine._material_feasible_step_device = lambda: 1.0
    engine.mpm = engine.iga = SimpleNamespace(grid_disp=None)
    engine.initialize_barrier = lambda *args: None

    def line_search(*args, **kwargs):
        remaining = engine.monolithic_rhs.to_numpy() - engine.monolithic_correction.to_numpy()
        engine.monolithic_rhs.from_numpy(remaining)
        return {"accepted": True, "step": 1.0, "residual": float(np.linalg.norm(remaining)), "system": system.copy()}

    engine.fully_implicit_residual_armijo_device = line_search
    result = engine._solve_fully_implicit_newton_device(
        include_friction=True,
        max_iterations=2,
        absolute_tolerance=1.0e-12,
        dirichlet_tolerance=1.0e-12,
        verbose=False,
    )
    assert result["converged"]
    assert result["iterations"] == 1
    assert result["residual"] <= 1.0e-12
    np.testing.assert_allclose(engine.monolithic_correction.to_numpy(), 1.0e-11, rtol=1.0e-12, atol=0.0)
