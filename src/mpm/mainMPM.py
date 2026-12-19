from src.utils.RuntimeHook import normalize_callbacks
from src.utils.errors import BackendError, ConfigurationError, SimulationStateError
from src.mpm.PostPlot import write_vtk_file
import numpy as np
import taichi as ti

from src.mpm.SpatialHashGrid import SpatialHashGrid
from src.mpm.engines.ULExplicitEngine import ULExplicitEngine
from src.mpm.engines.ULExplicitTwoPhaseEngine import ULExplicitTwoPhaseEngine
from src.mpm.engines.ULSemiImplicitTwoPhaseEngine import ULSemiImplicitTwoPhaseEngine
from src.mpm.engines.ULSemiImplicitTwoPhaseDoubleLayerEngine import ULSemiImplicitTwoPhaseDoubleLayerEngine
from src.mpm.engines.ULSemiImplicitTwoPhaseEngineUP import ULSemiImplicitTwoPhaseEngineUP
from src.mpm.engines.TLExplicitEngine import TLExplicitEngine
from src.mpm.engines.ULImplicitEngine import ImplicitEngine
from src.mpm.engines.IncompressibleEngine import IncompressibleEngine
from src.mpm.GenerateManager import GenerateManager
from src.mpm.MPMBase import Solver
from src.mpm.Recorder import WriteFile
from src.mpm.SceneManager import SceneManager
from src.mpm.Simulation import Simulation
from src.utils.ObjectIO import DictIO
from src.utils.RegionFunction import RegionFunction
from src.utils.SolverDiagnostics import SolverDiagnosticsMixin
from src.utils.SolverConsole import (
    print_solver_section,
    runtime_architecture,
)
from src.utils.StepRetry import StepRetryPolicy
import src.utils.GlobalVariable as GlobalVariable


class MPM(SolverDiagnosticsMixin):
    def __init__(self, title="A High Performance Multiscale and Multiphysics Simulator", log=True):
        if log:
            print("# =================================================================== #")
            print("#", "".center(67), "#")
            print("#", "Welcome to GeoTaichi -- Material Point Method Engine !".center(67), "#")
            print("#", "".center(67), "#")
            print("#", title.center(67), "#")
            print("#", "".center(67), "#")
            print("# =================================================================== #", "\n")
        self.sims = Simulation()
        self.scene = SceneManager()
        self.generator = GenerateManager()
        self.enginer = None
        self.neighbor = None
        self.recorder = None
        self.solver = None
        self.first_run = True
        self._restart_checkpoint = None
        self.direct_bodies = None
        self.direct_ground = None
        self.direct_dirichlet = None
        self.direct_neumann = None
        self.direct_material = {}
        self.direct_solver = {}
        self.direct_element = {}

    def set_configuration(self, log=True, **kwargs):
        mixed = kwargs.get("mixed", self.sims.mixed)
        if not isinstance(mixed, (bool, np.bool_)):
            raise TypeError("MPM mixed must be a boolean")
        self.sims.mixed = bool(mixed)
        if self.sims.mixed and self.sims.assemble_type == "MatrixFree":
            self.sims.set_assemble_type("HashTriplet")
        obsolete = {"mpm_backend", "solver_backend", "backend"}.intersection(kwargs)
        if obsolete:
            raise ConfigurationError(
                "MPM selects its engine from the model inputs; remove " + ", ".join(sorted(obsolete))
            )
        dimension = DictIO.get_optional(kwargs, "dimension")
        if dimension is not None:
            GlobalVariable.DIMENSION = int(dimension)
        self.sims.set_dimension()
        self.sims.set_ipc_contact(
            DictIO.get_alternative(kwargs, "ipc", DictIO.get_alternative(kwargs, "ipc_contact", self.sims.ipc_contact))
        )
        self.sims.set_static_twophase(DictIO.get_alternative(kwargs, "static_twophase", self.sims.static_twophase))
        self.sims.set_is_2d_axisy(
            bool(
                DictIO.get_alternative(
                    kwargs,
                    "axisymmetric",
                    DictIO.get_alternative(
                        kwargs,
                        "is_axisymmetric",
                        DictIO.get_alternative(kwargs, "is_2DAxisy", False),
                    ),
                )
            )
        )
        self.sims.axis_offset = float(DictIO.get_alternative(kwargs, "axis_offset", 0.0))
        if not np.isfinite(self.sims.axis_offset):
            raise ValueError("MPM axis_offset must be finite")
        self.sims.set_mode(DictIO.get_alternative(kwargs, "mode", "Normal"))
        soft_particle = DictIO.get_optional(kwargs, "soft_particle")
        if soft_particle is None:
            soft_particle = DictIO.get_optional(kwargs, "soft_particle_mode")
        if soft_particle is not None:
            self.sims.set_soft_particle_mode(
                soft_particle,
                DictIO.get_alternative(kwargs, "soft_particle_backend", "LevelSetTLMPM"),
            )
        elif self.sims.mode == "SoftParticle":
            self.sims.set_soft_particle_mode(True)
        if np.linalg.norm(np.array(self.sims.get_simulation_domain()) - np.zeros(3)) < 1e-10:
            domain = DictIO.get_optional(kwargs, "domain")
            if domain is not None:
                self.sims.set_domain(domain)

        self.sims.set_boundary(DictIO.get_alternative(kwargs, "boundary", [None, None, None]))
        self.sims.set_gravity(
            DictIO.get_alternative(kwargs, "gravity", [0.0, 0.0, -9.8] if self.sims.dimension == 3 else [0.0, -9.8])
        )
        self.sims.set_background_damping(DictIO.get_alternative(kwargs, "background_damping", 0.0))
        self.sims.set_alpha(DictIO.get_alternative(kwargs, "alphaPIC", 0.0))
        self.sims.set_mapping_scheme(DictIO.get_alternative(kwargs, "mapping", "MUSL"))
        self.sims.set_stabilize_technique(DictIO.get_alternative(kwargs, "stabilize", None))
        self.sims.set_gauss_integration(DictIO.get_alternative(kwargs, "gauss_number", 0))
        self.sims.set_boundary_direction(DictIO.get_alternative(kwargs, "boundary_direction_detection", False))
        self.sims.set_free_surface_detection(DictIO.get_alternative(kwargs, "free_surface_detection", False))
        self.sims.set_fluid_level_set(DictIO.get_alternative(kwargs, "fluid_level_set", False))
        self.sims.set_fluid_domain_volume_fraction(
            DictIO.get_alternative(kwargs, "fluid_domain_volume_fraction", self.sims.fluid_domain_volume_fraction)
        )
        self.sims.set_velocity_projection_scheme(DictIO.get_alternative(kwargs, "velocity_projection", None))
        self.sims.set_moving_least_square(DictIO.get_alternative(kwargs, "moving_least_square", False))
        self.sims.set_shape_function(DictIO.get_alternative(kwargs, "shape_function", "Linear"))
        self.sims.set_solver_type(DictIO.get_alternative(kwargs, "solver_type", "Explicit"))
        self.sims.set_shape_smoothing(DictIO.get_alternative(kwargs, "shape_smooth", 0.0))
        self.sims.set_pressure_smoothing(DictIO.get_alternative(kwargs, "pressure_smoothing", False))
        self.sims.set_strain_smoothing(DictIO.get_alternative(kwargs, "strain_smoothing", False))
        self.sims.set_configuration(DictIO.get_alternative(kwargs, "configuration", "ULMPM"))
        self.sims.set_material_type(DictIO.get_alternative(kwargs, "material_type", "Solid"))
        self.sims.set_visualize(DictIO.get_alternative(kwargs, "visualize", self.sims.visualize))
        self.sims.set_sparse_grid(DictIO.get_alternative(kwargs, "sparse_grid", None))
        self.sims.set_particle_shifting(DictIO.get_alternative(kwargs, "particle_shifting", False))
        self.sims.set_particle_shifting_scale(DictIO.get_alternative(kwargs, "particle_shifting_scale", 1.0))
        self.sims.set_density_projection(
            DictIO.get_alternative(kwargs, "density_projection", False),
            DictIO.get_alternative(kwargs, "density_projection_tolerance", 0.01),
            DictIO.get_alternative(kwargs, "density_projection_error_clamp", 0.01),
            DictIO.get_alternative(kwargs, "density_projection_max_shift_ratio", 0.05),
            DictIO.get_alternative(kwargs, "density_projection_interior_only", True),
        )
        self.sims.set_delayed_fluid_advection(DictIO.get_alternative(kwargs, "delayed_fluid_advection", True))
        self.sims.set_solid_sdf_cut_cell(
            DictIO.get_alternative(kwargs, "solid_sdf_cut_cell", False),
            DictIO.get_alternative(kwargs, "solid_cut_cell_min_fraction", 0.01),
            DictIO.get_alternative(kwargs, "fluid_wall_no_slip", False),
        )
        self.sims.set_stress_integration(DictIO.get_alternative(kwargs, "stress_integration", "ReturnMapping"))
        self.sims.set_discretization(DictIO.get_alternative(kwargs, "discretization", "FEM"))
        self.sims.set_thb(DictIO.get_alternative(kwargs, "set_THB", False))
        self.sims.set_particle_traction_method(DictIO.get_alternative(kwargs, "particle_traction_method", "Stable"))
        self.sims.set_particle_traction_update_area(
            DictIO.get_alternative(kwargs, "particle_traction_update_area", True)
        )
        self.sims.set_aosoa(DictIO.get_alternative(kwargs, "AOSOA", False))
        self.sims.set_random_field(DictIO.get_alternative(kwargs, "random_field", False))
        self.sims.set_drift_correct(DictIO.get_alternative(kwargs, "drift_correct", True))
        self.sims.set_track_energy(DictIO.get_alternative(kwargs, "track_energy", self.sims.energy_tracking))
        if (
            self.sims.mixed
            or self.sims.ipc_contact
            or self.sims.static_twophase
            or (self.sims.configuration == "TLMPM" and self.sims.solver_type == "Implicit")
        ):
            self._use_particle_input()
        self.sims.validate_configuration(require_solver_parameters=False)
        if log:
            self.print_basic_simulation_info()
            print("\n")

    def set_implicit_solver_parameters(self, **implicit_parameters):
        if self.sims.solver_type != "Implicit":
            raise SimulationStateError("KeyError:: /solver_type/ should be set as Implicit")

        implicit_parameters = {key.lower(): value for key, value in implicit_parameters.items()}
        linear_solver = DictIO.get_alternative(implicit_parameters, "linear_solver", "PCG")
        self.sims.set_linear_solver_relative_tolerance(
            DictIO.get_alternative(
                implicit_parameters,
                "linear_solver_relative_tolerance",
                (
                    0.0
                    if "residual_tolerance" in implicit_parameters and not self.sims.uses_particle_input()
                    else self.sims.linear_solver_relative_tolerance
                ),
            )
        )
        if self.sims.material_type == "Solid":
            self.sims.set_calculate_reaction_force(
                DictIO.get_alternative(implicit_parameters, "calculate_reaction_force", False)
            )
            self.sims.set_integration_scheme(
                DictIO.get_alternative(implicit_parameters, "integration_scheme", "Newmark")
            )
            self.sims.set_displacement_tolerance(
                DictIO.get_alternative(implicit_parameters, "displacement_tolerance", 1e-4)
            )
            self.sims.set_residual_tolerance(DictIO.get_alternative(implicit_parameters, "residual_tolerance", 1e-10))
            self.sims.set_symmetrize_matrix_free_tangent(
                DictIO.get_alternative(implicit_parameters, "symmetrize_matrix_free_tangent", False)
            )
            self.sims.set_use_elastic_matrix_free_tangent(
                DictIO.get_alternative(implicit_parameters, "use_elastic_matrix_free_tangent", False)
            )
            self.sims.set_quasi_static(DictIO.get_alternative(implicit_parameters, "quasi_static", False))
            self.sims.set_newmark_parameter(
                DictIO.get_alternative(implicit_parameters, "newmark_parameter", [0.5, 0.25])
            )
            self.sims.set_max_iteration(DictIO.get_alternative(implicit_parameters, "max_iteration_number", 50))
            self.sims.set_assemble_type(
                DictIO.get_alternative(
                    implicit_parameters, "assemble_type", "HashTriplet" if self.sims.mixed else "MatrixFree"
                )
            )
            self.sims.set_hash_triplet_matrix_symmetric(
                DictIO.get_alternative(implicit_parameters, "matrix_symmetric", None)
            )
        else:
            self.sims.set_residual_tolerance(
                DictIO.get_alternative(implicit_parameters, "residual_tolerance", self.sims.residual_tolerance)
            )
            self.sims.set_max_iteration(
                DictIO.get_alternative(implicit_parameters, "max_iteration_number", self.sims.iter_max)
            )
        if "residual_tolerance" in implicit_parameters:
            self.direct_solver["residual"] = self.sims.residual_tolerance
        if "linear_solver_relative_tolerance" in implicit_parameters:
            self.direct_solver["linear_solver_relative_tolerance"] = self.sims.linear_solver_relative_tolerance
        if self.sims.mixed and "max_iteration_number" in implicit_parameters:
            self.direct_solver["max_iters"] = self.sims.iter_max
        self.sims.set_linear_solver(linear_solver)
        if self.sims.linear_solver == "MGPCG":
            self.sims.set_multigrid_paramter(
                DictIO.get_alternative(implicit_parameters, "multilevel", 4),
                DictIO.get_alternative(implicit_parameters, "pre_and_post_smoothing", 2),
                DictIO.get_alternative(implicit_parameters, "bottom_smoothing", 10),
            )
        self.sims.validate_configuration()

    def set_semi_implicit_solver_parameters(self, semi_implicit_parameters):
        if self.sims.solver_type not in ("SemiImplicit", "SemiImplicit_u_p"):
            raise SimulationStateError("KeyError:: /solver_type/ should be set as SemiImplicit or SemiImplicit_u_p")
        self.sims.set_residual_tolerance(DictIO.get_alternative(semi_implicit_parameters, "residual_tolerance", 1e-4))
        self.sims.set_max_iteration(DictIO.get_alternative(semi_implicit_parameters, "max_iteration_number", 500))
        self.sims.set_linear_solver(DictIO.get_alternative(semi_implicit_parameters, "linear_solver", "PCG"))
        self.sims.set_assemble_type(DictIO.get_alternative(semi_implicit_parameters, "assemble_type", "MatrixFree"))
        self.sims.set_pressure_solver(DictIO.get_alternative(semi_implicit_parameters, "pressure_solver", None))
        self.sims.set_pressure_stabilize_technique(
            DictIO.get_alternative(semi_implicit_parameters, "pressure_stabilize", self.sims.pressure_stabilize)
        )
        default_pressure_beta = (
            0.0
            if self.sims.use_mgpcg_pressure_solver()
            and getattr(self.sims, "material_type", None) == "TwoPhaseSingleLayer"
            else 1.0
        )
        pressure_beta = DictIO.get_alternative(
            semi_implicit_parameters,
            "pressure_beta",
            DictIO.get_alternative(semi_implicit_parameters, "pressure_bate", default_pressure_beta),
        )
        self.sims.set_pressure_parameter(pressure_beta)
        if self.sims.use_mgpcg_pressure_solver():
            self.sims.set_multigrid_paramter(
                DictIO.get_alternative(semi_implicit_parameters, "multilevel", 2),
                DictIO.get_alternative(semi_implicit_parameters, "pre_and_post_smoothing", 2),
                DictIO.get_alternative(semi_implicit_parameters, "bottom_smoothing", 10),
            )
        self.sims.validate_configuration()

    def set_fbar_parameters(self, **kwargs):
        if "jacobian_clamp" in kwargs:
            raise ConfigurationError("Zhao F-Bar does not clamp Jacobians; remove jacobian_clamp")
        self.sims.set_fbar_fraction(DictIO.get_alternative(kwargs, "fbar_fraction", 1.0))

    def set_solver(self, solver, log=True):
        if any(key in solver for key in ("dt", "dx", "step", "domain", "initial_deformation_gradient", "plane_strain")):
            self._use_particle_input()
        if "small_mass_ratio" in solver:
            ratio = float(solver["small_mass_ratio"])
            if not np.isfinite(ratio) or not 0.0 <= ratio < 1.0:
                raise ValueError("small_mass_ratio must be finite and in [0, 1)")
            if ratio > 0.0 and not (
                self.sims.uses_particle_input()
                and self.sims.solver_type == "Implicit"
                and self.sims.configuration == "ULMPM"
            ):
                raise ValueError("small_mass_ratio requires finite-strain implicit ULMPM")
        retry_policy = StepRetryPolicy(
            enabled=DictIO.get_alternative(solver, "enable_step_retry", False),
            maximum_retries=DictIO.get_alternative(solver, "step_retry_max_retries", 2),
            reduction=DictIO.get_alternative(solver, "step_retry_reduction", 0.5),
            minimum_timestep=DictIO.get_alternative(solver, "step_retry_minimum_timestep", 0.0),
        )
        if retry_policy.enabled and not self.sims.uses_particle_input():
            raise ValueError(
                "MPM step retry currently requires particle-coordinate input; "
                "the native implicit backend does not yet expose a complete "
                "accepted-state rollback transaction"
            )
        if retry_policy.enabled and self.sims.solver_type != "Implicit":
            raise ValueError("MPM step retry is available only for implicit solvers")
        solver = dict(solver)
        solver.update(
            enable_step_retry=retry_policy.enabled,
            step_retry_max_retries=retry_policy.maximum_retries,
            step_retry_reduction=retry_policy.reduction,
            step_retry_minimum_timestep=retry_policy.minimum_timestep,
        )
        if self.sims.uses_particle_input():
            self._set_direct_solver(solver)
            if log:
                self.print_solver_info()
                print("\n")
            return
        self.sims.set_timestep(DictIO.get_essential(solver, "Timestep"))
        self.sims.set_simulation_time(DictIO.get_essential(solver, "SimulationTime"))
        self.sims.set_cfl(DictIO.get_alternative(solver, "CFL", 0.5))
        self.sims.set_adaptive_timestep(DictIO.get_alternative(solver, "AdaptiveStep", 0))
        self.sims.set_save_interval(DictIO.get_alternative(solver, "SaveInterval", self.sims.time / 20.0))
        self.sims.set_save_path(DictIO.get_alternative(solver, "SavePath", "OutputData"))
        if log:
            self.print_solver_info()
            print("\n")

    def memory_allocate(self, memory, log=True):
        if self.sims.uses_particle_input():
            self.sims.max_material_num = int(
                DictIO.get_alternative(memory, "max_material_number", self.sims.max_material_num)
            )
            self.sims.max_particle_num = int(
                DictIO.get_alternative(memory, "max_particle_number", self.sims.max_particle_num)
            )
            if log:
                self.print_simulation_info()
                self.print_memory_info()
                self.print_neighbor_search_info()
                print("\n")
            return
        self.sims.set_material_num(DictIO.get_alternative(memory, "max_material_number", 0))
        self.sims.set_particle_num(DictIO.get_alternative(memory, "max_particle_number", 0))
        self.sims.set_constraint_num(DictIO.get_alternative(memory, "max_constraint_number", {}))
        self.sims.set_verlet_distance_multiplier(DictIO.get_alternative(memory, "verlet_distance_multiplier", 0.0))
        if self.sims.solver_type == "Implicit":
            self.sims.set_dof_multiplier(DictIO.get_alternative(memory, "dof_multiplier", 2))
        if log:
            self.print_simulation_info()
            self.print_memory_info()
            self.print_neighbor_search_info()
            print("\n")

    def print_basic_simulation_info(self):
        print_solver_section(
            "MPM",
            "Basic Configuration",
            [
                ("Simulation Type", runtime_architecture()),
                ("Simulation Domain", self.sims.domain),
                ("Boundary Condition", self.sims.boundary),
                ("Gravity", self.sims.gravity),
                ("Solver Type", self.sims.solver_type),
            ],
        )

    def print_simulation_info(self):
        entries = [
            ("Background Damping", self.sims.background_damping),
            ("Alpha PIC", self.sims.alphaPIC),
            ("Stabilization Technique", self.sims.stabilize),
        ]
        if self.sims.gauss_number > 0:
            entries.append(("Gauss Number", self.sims.gauss_number))
        entries.extend(
            [
                ("Boundary Direction Detection", self.sims.boundary_direction_detection),
                ("Free Surface Detection", self.sims.free_surface_detection),
                ("Fluid Level Set", self.sims.fluid_level_set),
                ("Sparse Grid", self.sims.sparse_grid),
            ]
        )
        if self.sims.uses_particle_input():
            entries.append(("IPC Contact", self.sims.ipc_contact))
        if self.sims.sparse_grid:
            entries.extend(
                [
                    ("Sparse Grid Backend", self.sims.sparse_grid_backend),
                    ("Sparse Block Size", self.sims.sparse_grid_block_size),
                ]
            )
        mapping = self.sims.mapping
        if self.sims.mode != "Lightweight" and self.sims.velocity_projection_scheme == "Affine":
            mapping = "Affine"
        entries.extend(
            [
                ("Mapping Scheme", mapping),
                ("Shape Function", self.sims.shape_function),
                ("Velocity Projection", self.sims.velocity_projection_scheme),
            ]
        )
        if self.sims.soft_particle:
            entries.append(("Soft Particle Mode", self.sims.soft_particle_backend))
        if self.sims.solver_type in ("Implicit", "SemiImplicit", "SemiImplicit_u_p"):
            entries.append(("Assembly Type", self.sims.assemble_type))
        if self.sims.solver_type in ("SemiImplicit", "SemiImplicit_u_p"):
            entries.append(("Pressure Solver", self.sims.pressure_solver))
        print_solver_section("MPM", "Engine Information", entries)

    def print_solver_info(self):
        entries = [
            ("Solver Type", self.sims.solver_type),
        ]
        if self.sims.solver_type in ("Implicit", "SemiImplicit", "SemiImplicit_u_p"):
            entries.extend(
                [
                    ("Assembly Type", self.sims.assemble_type),
                    (
                        "Stress Solver" if self.sims.mixed else "Linear Solver",
                        "Colored Gauss-Seidel" if self.sims.mixed else self.sims.linear_solver,
                    ),
                ]
            )
        entries.extend(
            [
                ("Initial Simulation Time", self.sims.current_time),
                ("Final Simulation Time", self.sims.current_time + self.sims.time),
                ("Time Step", self.sims.dt[None]),
                ("Adaptive Time Step", self.sims.adaptive_timestep),
                ("CFL", self.sims.CFL),
                ("Save Interval", self.sims.save_interval),
                ("Save Path", self.sims.path),
            ]
        )
        print_solver_section("MPM", "Solver Information", entries)

    def print_memory_info(self):
        entries = [
            ("Maximum Materials", self.sims.max_material_num),
            ("Maximum Bodies", self.sims.max_body_num),
            ("Maximum Particles", self.sims.max_particle_num),
            ("Maximum Coupling Particles", self.sims.max_coupling_particle_num),
            ("Velocity Constraints", self.sims.nvelocity),
            ("Reflection Constraints", self.sims.nreflection),
            ("Friction Constraints", self.sims.nfriction),
            ("Absorbing Constraints", self.sims.nabsorbing),
            ("Traction Constraints", self.sims.ntraction),
            ("Particle Traction Constraints", self.sims.nptraction),
            ("Displacement Constraints", self.sims.ndisplacement),
        ]
        if self.sims.soft_particle:
            entries.extend(
                (
                    ("Maximum Soft Bodies", self.sims.max_soft_body_num),
                    ("Maximum Soft Material Points", self.sims.max_material_point_num),
                    ("Maximum Soft Grid Nodes", self.sims.max_soft_grid_num),
                )
            )
        print_solver_section("MPM", "Memory Information", entries)

    def print_neighbor_search_info(self):
        enabled = bool(self.sims.neighbor_detection)
        if not enabled and not self.sims.ipc_contact and not self.sims.soft_particle:
            return
        usages = []
        if enabled:
            usages.append("Contact neighbor detection")
        if self.sims.ipc_contact:
            usages.append("IPC candidate search")
        if self.sims.soft_particle:
            usages.append("Soft-particle contact search")
        entries = [("Search Usage", ", ".join(usages))]
        if enabled:
            entries.extend(
                [
                    ("Neighbor Detection Enabled", True),
                    (
                        "Runtime Search Object",
                        type(self.neighbor).__name__ if self.neighbor is not None else None,
                    ),
                    (
                        "Verlet Distance Multiplier",
                        self.sims.verlet_distance_multiplier,
                    ),
                    ("Verlet Distance", self.sims.verlet_distance),
                ]
            )
        if self.sims.ipc_contact:
            entries.append(("IPC Contact", True))
        if self.sims.soft_particle:
            entries.append(("Soft-particle Contact", True))
        print_solver_section(
            "MPM",
            "Neighbor Search Information",
            entries,
        )

    def add_contact(self, contact_type, **contact_phys):
        if contact_type not in ("MPMContact", "GeoContact", "DEMContact", "BarrierIPC"):
            raise ValueError("contact_type must be 'MPMContact', 'GeoContact', 'DEMContact' or 'BarrierIPC'")
        if contact_type == "BarrierIPC":
            if bool(contact_phys.pop("self_contact", False)):
                raise NotImplementedError("ordinary Direct MPM self-contact IPC is intentionally unsupported")
            contact_phys.setdefault(
                "ipc_model",
                "BarrierIPC",
            )
            self.sims.set_ipc_contact(True, contact_phys)
            if "linear_solver_tolerance" in contact_phys:
                contact_phys.setdefault("linear_solver_relative_tolerance", 0.0)
            self.direct_solver.update(contact_phys)
            return
        self.sims.set_contact_detection(contact_type)
        self.scene.activate_contact(self.sims, contact_phys)

    def add_material(self, model=None, material=None, **kwargs):
        if kwargs or isinstance(material, str) or model in ("VonMises", "StateDependentDruckerPrager"):
            self._use_particle_input()
        if self.sims.uses_particle_input():
            self._add_direct_material(model, material, **kwargs)
            return
        self.scene.activate_material(self.sims, model, material)

    def add_element(self, element):
        if "dx" in element:
            self._use_particle_input()
        if self.sims.uses_particle_input():
            self._add_direct_element(element)
            return
        self.scene.activate_element(self.sims, element)
        self.scene.activate_particle(self.sims)

    def add_region(self, region):
        if type(region) is dict:
            self.generator.add_my_region(self.sims.dimension, self.sims.domain, region)
        elif type(region) is list:
            for region_dict in region:
                self.generator.add_my_region(self.sims.dimension, self.sims.domain, region_dict)

    def add_body(self, body):
        from src.mpm.generator.Body import Body

        if isinstance(body, Body):
            self._use_particle_input()
        if self.sims.uses_particle_input():
            self._add_direct_body(body)
            return
        self.scene.check_materials(self.sims)
        self.generator.add_body(body, self.sims, self.scene)

    def add_ground(self, ground):
        self._use_particle_input()
        self.direct_ground = ground

    def create_body(self):
        self._use_particle_input()
        from src.mpm.generator.Body import Body

        return Body()

    def create_ground(self):
        self._use_particle_input()
        from src.mpm.generator.Ground import Ground

        return Ground()

    def add_body_from_file(self, body):
        self.scene.check_materials(self.sims)
        self.generator.read_body_file(body, self.sims, self.scene)

    def add_polygons(self, body):
        self.generator.add_polygons(body, self.sims, self.scene)

    def read_restart(
        self, file_number, file_path, is_continue=True, *, particle_size=None, current_step=None, **kwargs
    ):
        """Restore a snapshot. Supply current_step when the checkpoint lacks it."""
        old_continue, old_print = self.sims.is_continue, self.sims.current_print
        try:
            self.sims.set_is_continue(is_continue)
            if self.sims.is_continue:
                self.sims.current_print = file_number
            self.add_body_from_file(
                body={
                    "FileType": "NPZ",
                    "Template": {
                        **kwargs,
                        "Restart": True,
                        "File": file_path + f"/particles/MPMParticle{file_number:06d}.npz",
                        "ParticleSize": kwargs.get("ParticleSize", particle_size),
                        "CurrentStep": kwargs.get("CurrentStep", current_step),
                    },
                }
            )
        except BaseException:
            self.sims.is_continue, self.sims.current_print = old_continue, old_print
            raise
        self._restart_checkpoint = (file_number, file_path) if is_continue else None

    def add_boundary_condition(self, boundary=None, dirichlet=None, neumann=None):
        if self.sims.mixed and boundary is not None:
            raise ValueError(
                "Mixed MPM uses DirichletBoundary/NeumannBoundary objects with prescribed velocities/forces"
            )
        if dirichlet is not None or neumann is not None:
            self._use_particle_input()
        if self.sims.uses_particle_input():
            if dirichlet is not None:
                self.direct_dirichlet = dirichlet
            if neumann is not None:
                self.direct_neumann = neumann
            return
        self.scene.boundary.get_essentials(self.scene.is_rigid, self.scene.psize, self.generator.myRegion)
        if type(boundary) is list or type(boundary) is dict:
            self.scene.boundary.iterate_boundary_constraint(self.sims, self.scene.element, boundary, 0)
        elif type(boundary) is str:
            if boundary is None:
                boundary = "OutputData/boundary_conditions.txt"
            self.scene.boundary.read_boundary_constraint(self.sims, boundary)

    def add_particle_traction(self, traction):
        self.scene.boundary.iterate_particle_boundary_conditions(
            self.sims, traction, self.scene.particleNum[0], self.scene.particle, self.scene.psize
        )

    def add_virtual_stress_field(self, field, region_name=None, function=None):
        if not region_name is None:
            region: RegionFunction = self.generator.get_region_ptr(region_name)
            function = region.function
        sparse_node_capacity = None
        if self.scene.sparse_grid is not None:
            sparse_node_capacity = self.scene.sparse_grid.node_capacity
        self.scene.boundary.set_virtual_stress_field(
            self.sims, self.scene.element, field, function, sparse_node_capacity
        )

    def clean_boundary_condition(self, boundary):
        if type(boundary) is list or type(boundary) is dict:
            self.scene.boundary.iterate_boundary_constraint(self.sims, self.scene.element, boundary, 1)

    def write_boundary_condition(self, output_path="OutputData"):
        self.scene.boundary.write_boundary_constraint(output_path)

    def select_save_data(self, particle=True, grid=False, object=True):
        if self.scene.contact is None or self.scene.contact.polygon_vertices is None:
            object = False
        self.sims.set_save_data(particle, grid, object)

    def choose_coupling_region(self, region_name=None, function=None):
        if not region_name is None:
            region: RegionFunction = self.generator.get_region_ptr(region_name)
            self.scene.choose_coupling_region(self.sims, region.function)
        elif not function is None:
            self.scene.choose_coupling_region(self.sims, ti.pyfunc(function))
        self.scene.filter_particles(self.sims)

    def modify_parameters(self, **kwargs):
        if len(kwargs) > 0:
            self.sims.set_simulation_time(DictIO.get_essential(kwargs, "SimulationTime"))
            if "Timestep" in kwargs:
                self.sims.set_timestep(DictIO.get_essential(kwargs, "Timestep"))
            if "CFL" in kwargs:
                self.sims.set_cfl(DictIO.get_essential(kwargs, "CFL"))
            if "AdaptiveTimestep" in kwargs:
                self.sims.set_adaptive_timestep(DictIO.get_essential(kwargs, "AdaptiveStep"))
            if "SaveInterval" in kwargs:
                self.sims.set_save_interval(DictIO.get_essential(kwargs, "SaveInterval"))
            if "SavePath" in kwargs:
                self.sims.set_save_path(DictIO.get_essential(kwargs, "SavePath"))

            if "gravity" in kwargs:
                self.sims.set_gravity(DictIO.get_essential(kwargs, "gravity"))
            if "background_damping" in kwargs:
                self.sims.set_background_damping(DictIO.get_essential(kwargs, "background_damping"))
            if "alphaPIC" in kwargs:
                self.sims.set_alpha(DictIO.get_essential(kwargs, "alphaPIC"))

    def _use_particle_input(self):
        if self.sims.particle_input:
            return
        if self.enginer is not None or self.scene.material is not None or self.scene.element is not None:
            raise SimulationStateError(
                "Create particle-coordinate bodies before allocating region/template materials or grids; "
                "the two particle state layouts cannot be mixed."
            )
        self.sims.particle_input = True
        self.sims.set_mpm_coupling(False)

    def _set_direct_solver(self, solver):
        if self.sims.mixed and "assemble_type" in solver:
            self.sims.set_assemble_type(solver["assemble_type"])
            if self.sims.assemble_type not in ("COO", "HashTriplet"):
                raise ValueError("Mixed MPM assemble_type must be COO or HashTriplet")
            solver = {**solver, "assemble_type": self.sims.assemble_type}
        if "linear_solver_tolerance" in solver:
            solver = dict(solver)
            solver.setdefault("linear_solver_relative_tolerance", 0.0)
        self.direct_solver.update(solver)
        plane_strain = DictIO.get_optional(solver, "plane_strain")
        if plane_strain is not None:
            if not isinstance(plane_strain, (bool, np.bool_)):
                raise TypeError("Direct MPM plane_strain must be a boolean")
            self.direct_solver["plane_strain"] = bool(plane_strain)
        domain = DictIO.get_optional(solver, "domain")
        if domain is not None:
            self.sims.set_domain(domain)
        gravity = DictIO.get_optional(solver, "gravity")
        if gravity is not None:
            self.sims.set_gravity(gravity)
        timestep = DictIO.get_optional(solver, "Timestep")
        if timestep is None:
            timestep = DictIO.get_optional(solver, "dt")
        if timestep is not None:
            self.sims.set_timestep(timestep)
        simulation_time = DictIO.get_optional(solver, "SimulationTime")
        step = DictIO.get_optional(solver, "step")
        if simulation_time is not None:
            self.sims.set_simulation_time(simulation_time)
        elif step is not None and timestep is not None:
            self.sims.set_simulation_time(float(step) * float(timestep))
        output_interval = DictIO.get_optional(solver, "OutputInterval")
        if output_interval is None:
            output_interval = DictIO.get_optional(solver, "interval")
        if output_interval is not None:
            self.direct_solver["interval"] = max(1, int(output_interval))
        save_interval = DictIO.get_optional(solver, "SaveInterval")
        if save_interval is not None:
            self.sims.set_save_interval(save_interval)
            if output_interval is None and timestep is not None:
                self.direct_solver["interval"] = max(1, int(np.ceil(float(save_interval) / float(timestep))))
        save_path = DictIO.get_optional(solver, "SavePath")
        if save_path is None:
            save_path = DictIO.get_optional(solver, "path")
        if save_path is not None:
            self.sims.set_save_path(save_path)

    def _add_direct_material(self, model=None, material=None, **kwargs):
        parameters = {}
        if isinstance(material, dict):
            parameters.update(material)
        elif isinstance(material, str):
            parameters["material"] = self._direct_material_name(material)
        elif material is not None:
            parameters["material_parameters"] = material
        parameters.update(kwargs)
        if model is not None:
            parameters["material"] = self._direct_material_name(model)
        elif "model" in parameters:
            parameters["material"] = self._direct_material_name(parameters.pop("model"))
        elif "MaterialModel" in parameters:
            parameters["material"] = self._direct_material_name(parameters.pop("MaterialModel"))
        elif "ConstitutiveModel" in parameters:
            parameters["material"] = self._direct_material_name(parameters.pop("ConstitutiveModel"))

        aliases = {
            "Density": "density",
            "YoungModulus": "young_modulus",
            "ElasticModulus": "young_modulus",
            "PoissonRatio": "poisson_ratio",
        }
        for old, new in aliases.items():
            value = DictIO.get_optional(parameters, old)
            if value is not None and new not in parameters:
                parameters[new] = value
        self.direct_material.update(parameters)

    def _direct_material_name(self, model):
        if self.sims.solver_type == "Explicit":
            return model
        if model not in (
            "LinearElastic",
            "NeoHookean",
            "DruckerPrager",
            "StateDependentDruckerPrager",
            "VonMises",
            "ModifiedCamClay",
        ):
            raise ValueError(f"Unsupported Direct MPM constitutive model: {model}")
        return model

    def _add_direct_element(self, element):
        if self.sims.mixed and element.get("AdaptiveGrid"):
            raise ValueError("Mixed MPM does not support AdaptiveGrid")
        self.direct_element.update(element)
        dx = DictIO.get_optional(element, "ElementSize")
        if dx is None:
            dx = DictIO.get_optional(element, "GridSize")
        if dx is None:
            dx = DictIO.get_optional(element, "dx")
        if isinstance(dx, (list, tuple, np.ndarray)):
            dx = dx[0]
        if dx is not None:
            self.direct_solver["dx"] = float(dx)
        shape_function = DictIO.get_optional(element, "ShapeFunction")
        if shape_function is not None:
            self.direct_solver["shape_function"] = self._direct_shape_function(shape_function)

    def _add_direct_body(self, body):
        if hasattr(body, "bodies") and hasattr(body, "body_counter"):
            body.body_counter = max(int(body.body_counter), len(body.bodies))
            self.direct_bodies = body
            return
        raise SimulationStateError("particle-coordinate input expects a Body created by mpm.create_body().")

    def _direct_shape_function(self, shape_function):
        key = str(shape_function).replace("-", "").replace("_", "").replace(" ", "").lower()
        aliases = {
            "linear": "linear",
            "smoothlinear": "linear",
            "gimp": "gimp",
            "quadbspline": "bspline",
            "quadraticbspline": "bspline",
            "bspline": "bspline",
        }
        return aliases.get(key, str(shape_function).lower())

    def _direct_domain(self):
        if "domain" in self.direct_solver:
            domain = self.direct_solver["domain"]
        else:
            domain = self.sims.domain
        domain = np.asarray(domain, dtype=float).reshape(-1)
        if domain.size < self.sims.dimension or np.linalg.norm(domain[: self.sims.dimension]) < 1e-14:
            raise BackendError(
                "particle-coordinate input requires domain in set_configuration(...) or set_solver(...)."
            )
        return domain[: self.sims.dimension].tolist()

    def _direct_gravity(self):
        gravity = np.asarray(self.sims.gravity, dtype=float).reshape(-1)
        if gravity.size < self.sims.dimension:
            gravity = np.pad(gravity, (0, self.sims.dimension - gravity.size), mode="constant")
        return gravity[: self.sims.dimension].tolist()

    def _build_particle_engine(self):
        if self.direct_bodies is None:
            raise BackendError("particle-coordinate input requires add_body(mpm.create_body()).")
        if self.sims.ipc_contact and len(self.direct_bodies.bodies) > 1:
            raise NotImplementedError(
                "ordinary Direct MPM self/multibody IPC contact is intentionally unsupported; "
                "use ground or MPM--FEM/IGA/ABD cross-contact"
            )

        import src.mpm.config as direct_config

        direct_config.set_dimension(self.sims.dimension)
        kwargs = dict(self.direct_solver)
        kwargs.update(self.direct_material)
        if "material" in kwargs:
            kwargs["material"] = self._direct_material_name(kwargs["material"])
        kwargs.setdefault("domain", self._direct_domain())
        kwargs.setdefault("gravity", self._direct_gravity())
        kwargs.setdefault("dt", float(self.sims.dt[None]) if self.sims.dt[None] > 0.0 else 1.0e-2)
        if "step" not in kwargs:
            if self.sims.time > 0.0 and kwargs["dt"] > 0.0:
                kwargs["step"] = max(1, int(np.ceil(self.sims.time / kwargs["dt"])))
            else:
                kwargs["step"] = 1
        kwargs.setdefault("interval", max(1, int(self.sims.save_interval)))
        kwargs.setdefault("path", self.sims.path or "OutputData")
        kwargs.setdefault("shape_function", self._direct_shape_function(self.sims.shape_function))
        kwargs.setdefault("visualize", self.sims.visualize)
        kwargs.setdefault("damping", self.sims.background_damping)
        kwargs.setdefault("alphaPIC", self.sims.alphaPIC)
        kwargs.setdefault("velocity_projection", self.sims.mixed or self.sims.velocity_projection_scheme == "Affine")
        kwargs.setdefault("track_energy", self.sims.energy_tracking)
        kwargs.setdefault(
            "residual",
            1.0e-4 if self.sims.mixed else (1.0e-8 if self.sims.ipc_contact else self.sims.residual_tolerance),
        )
        kwargs.setdefault("max_iters", 250 if self.sims.mixed else self.sims.iter_max)
        kwargs.setdefault("newmark", [0.5, self.sims.newmark_beta, self.sims.newmark_gamma])
        kwargs.setdefault("is_2DAxisy", self.sims.is_2DAxisy)
        kwargs.setdefault("axis_offset", self.sims.axis_offset)

        if self.sims.mixed:
            from src.mpm.engines.MixedImplicitEngine import MixedImplicitOperator

            engine_cls = MixedImplicitOperator
            kwargs.setdefault("assemble_type", self.sims.assemble_type)
        elif self.sims.static_twophase:
            from src.mpm.engines.ULStaticTwoPhaseEngine import (
                StaticTwoPhaseOperator,
            )

            engine_cls = StaticTwoPhaseOperator
        elif self.sims.ipc_contact:
            from src.mpm.generator.Ground import Ground

            if self.sims.configuration == "TLMPM":
                from src.mpm.engines.TLIPCEngine import TLIPCEngine

                engine_cls = TLIPCEngine
            else:
                from src.mpm.engines.ULIPCEngine import ULIPCEngine

                engine_cls = ULIPCEngine
            if self.direct_ground is None:
                self.direct_ground = Ground()
        elif self.sims.solver_type == "Explicit":
            if self.sims.configuration == "TLMPM":
                from src.mpm.engines.ExplicitParticleOperator import TLExplicitParticleOperator

                engine_cls = TLExplicitParticleOperator
            else:
                from src.mpm.engines.ExplicitParticleOperator import ULExplicitParticleOperator

                engine_cls = ULExplicitParticleOperator
        elif self.sims.solver_type == "Implicit":
            if self.sims.configuration == "TLMPM":
                from src.mpm.engines.TLImplicitEngine import TLFiniteStrainOperator

                engine_cls = TLFiniteStrainOperator
            else:
                from src.mpm.engines.ULFiniteStrainOperator import ULFiniteStrainOperator

                engine_cls = ULFiniteStrainOperator
        else:
            raise SimulationStateError("particle-coordinate input supports Explicit or Implicit solver_type.")

        if self.sims.ipc_contact:
            engine = engine_cls(
                self.direct_bodies,
                self.direct_ground,
                self.direct_dirichlet,
                self.direct_neumann,
                sims=self.sims,
                **kwargs,
            )
            return engine
        particle_scene = engine_cls(self.direct_bodies, self.direct_dirichlet, self.direct_neumann, **kwargs)
        if self.sims.mixed:
            from src.mpm.engines.MixedImplicitEngine import MixedImplicitEngine

            return MixedImplicitEngine(self.sims, particle_scene)
        if self.sims.static_twophase:
            from src.mpm.engines.ULStaticTwoPhaseEngine import ULStaticTwoPhaseEngine

            return ULStaticTwoPhaseEngine(self.sims, particle_scene)
        if self.sims.solver_type == "Implicit":
            if self.sims.configuration == "TLMPM":
                from src.mpm.engines.TLImplicitEngine import TLImplicitEngine

                return TLImplicitEngine(self.sims, particle_scene)
            return ImplicitEngine(self.sims, particle_scene)
        engine_type = TLExplicitEngine if self.sims.configuration == "TLMPM" else ULExplicitEngine
        return engine_type(self.sims, particle_scene)

    def add_spatial_grid(self):
        if self.sims.coupling == "Lagrangian" or self.sims.neighbor_detection:
            if self.neighbor is None:
                self.neighbor = SpatialHashGrid(self.sims)
            self.neighbor.neighbor_initialze(self.scene)

    def add_engine(self):
        self.sims.validate_configuration()
        if self.sims.uses_particle_input():
            if self.enginer is None:
                self.enginer = self._build_particle_engine()
                self.enginer.particle_scene.timer = self.sims.timer
        if self.sims.soft_particle:
            raise SimulationStateError(
                "MPM soft_particle mode has its TLMPM kernels under "
                "src.mpm.soft_particle, but the level-set body/soft-point "
                "scene ownership is not migrated from DEM yet. Use DEM "
                "scheme='LSMPM' for the current runnable path, or complete "
                "the DEMPM level-set soft-particle bridge before calling "
                "MPM.run()."
            )
        if self.enginer is None:
            if self.sims.configuration == "ULMPM":
                if self.sims.solver_type == "Explicit":
                    if self.sims.material_type == "TwoPhaseSingleLayer":
                        self.enginer = ULExplicitTwoPhaseEngine(self.sims)
                    else:
                        self.enginer = ULExplicitEngine(self.sims)
                elif self.sims.solver_type == "Implicit":
                    if self.sims.material_type == "Solid":
                        self.enginer = ImplicitEngine(self.sims)
                    elif self.sims.material_type == "Fluid":
                        self.enginer = IncompressibleEngine(self.sims)
                elif self.sims.solver_type == "SemiImplicit_u_p":
                    if self.sims.material_type == "TwoPhaseSingleLayer":
                        self.enginer = ULSemiImplicitTwoPhaseEngineUP(self.sims)
                elif self.sims.solver_type == "SemiImplicit":
                    if self.sims.material_type == "TwoPhaseSingleLayer":
                        self.enginer = ULSemiImplicitTwoPhaseEngine(self.sims)
                    elif self.sims.material_type == "TwoPhaseDoubleLayer":
                        self.enginer = ULSemiImplicitTwoPhaseDoubleLayerEngine(self.sims)
                    else:
                        raise SimulationStateError(
                            "Keyword:: /material_type/ should be set as $TwoPhaseSingleLayer$ or $TwoPhaseDoubleLayer$"
                        )
            elif self.sims.configuration == "TLMPM":
                if self.sims.solver_type == "Explicit":
                    self.enginer = TLExplicitEngine(self.sims)
                else:
                    raise SimulationStateError(
                        "Total lagrangian material point method only have explicit version currently"
                    )
        self.enginer.choose_engine(self.sims)
        engine_scene = self.enginer.particle_scene if self.sims.uses_particle_input() else self.scene
        self.enginer.choose_boundary_constraints(self.sims, engine_scene)
        self.enginer.valid_contact(self.sims, engine_scene)

    def add_recorder(self):
        if self.recorder is None:
            self.recorder = WriteFile(self.sims)

    def add_solver(self, **kwargs):
        if self.solver is None:
            self.solver = Solver(self.sims, self.generator, self.enginer, self.recorder)
        if DictIO.get_alternative(kwargs, "reset_function", True):
            self.solver.postprocess = []
        self.solver.set_callback_function(DictIO.get_alternative(kwargs, "function", None))

    def add_postfunctions(self, **functions):
        self.solver.set_callback_function(functions)

    def differentiable(self, steps=None):
        """Create a fixed-step tape for Direct ULMPM BarrierIPC."""
        if not self.sims.uses_particle_input():
            raise BackendError("MPM.differentiable requires particle-coordinate input")
        self.add_essentials()
        from src.mpm.engines.ULIPCEngine import ULIPCEngine

        if not isinstance(self.enginer, ULIPCEngine):
            raise ConfigurationError("MPM.differentiable requires implicit ULMPM with BarrierIPC contact")
        if self.first_run:
            self.enginer.initial_simulation()
            self.first_run = False
        from src.mpm.DifferentiableMPM import DifferentiableMPM

        return DifferentiableMPM(self.enginer, steps=steps)

    def set_window(self, window):
        self.sims.set_window_parameters(window)

    def add_essentials(self, **kwargs):
        if self.sims.uses_particle_input():
            self.add_engine()
            self.add_solver(**kwargs)
            self.solver.verbose = DictIO.get_alternative(kwargs, "verbose", True)
            self.solver.output_callbacks = normalize_callbacks(DictIO.get_alternative(kwargs, "postprocessing", []))
            return
        self.scene.set_initial_gravity_field(self.sims, DictIO.get_alternative(kwargs, "gravity_field", False))
        self.scene.boundary.copy_dict_to_field(self.sims)
        self.add_spatial_grid()
        self.add_engine()
        fluid_level_set_function = DictIO.get_alternative(kwargs, "fluid_level_set_function", None)
        if fluid_level_set_function is not None and hasattr(self.enginer, "update_external_fluid_level_set"):
            self.enginer.update_external_fluid_level_set = fluid_level_set_function
        cut_cell_function = DictIO.get_alternative(
            kwargs, "cut_cell_function", DictIO.get_alternative(kwargs, "solid_sdf_function", None)
        )
        if cut_cell_function is not None and hasattr(self.enginer, "update_external_cut_cell_boundary"):
            if not self.sims.solid_sdf_cut_cell:
                raise SimulationStateError(
                    "cut_cell_function requires solid_sdf_cut_cell=True; "
                    "use ibm_field_function for an immersed SDF rigid body"
                )
            self.enginer.update_external_cut_cell_boundary = cut_cell_function
        mac_boundary_function = DictIO.get_alternative(kwargs, "mac_boundary_function", None)
        if mac_boundary_function is not None and hasattr(self.enginer, "update_external_mac_boundary"):
            self.enginer.update_external_mac_boundary = mac_boundary_function
        ibm_field_function = DictIO.get_alternative(
            kwargs,
            "ibm_field_function",
            DictIO.get_alternative(kwargs, "ibm_source_function", DictIO.get_alternative(kwargs, "ibm_function", None)),
        )
        if ibm_field_function is not None and hasattr(self.enginer, "update_external_ibm_fields"):
            self.enginer.update_external_ibm_fields = ibm_field_function
        self.add_recorder()
        if self.sims.coupling is False:
            self.add_solver(**kwargs)
        self.scene.calc_mass_cutoff(self.sims)
        if self.first_run:
            self.scene.boundary.set_boundary(self.sims)
        if (
            self.sims.mode == "Normal"
            or self.sims.shape_function in ("QuadBSpline", "CubicBSpline")
            or (self.sims.mode == "Lightweight" and self.sims.is_2DAxisy)
        ):
            self.scene.boundary.set_boundary_types(
                self.sims, self.scene.element, int(self.scene.particleNum[0]), self.scene.particle
            )
        if self.sims.is_continue:
            if self.sims.coupling is False:
                self.solver.last_save_time = 1.0 * self.sims.current_time
                self.sims.current_print += 1
            self.sims.set_is_continue(False)

    def run(self, visualize=False, *, distributed=False, **kwargs):
        if GlobalVariable.DISTRIBUTED or distributed:
            from src.mpm.DistributedMPM import DistributedMPM

            if visualize or self.sims.coupling:
                raise ConfigurationError("distributed MPM.run requires a standalone model without visualization")
            exchange = DistributedMPM(self)
            self.add_essentials(**kwargs)
            self.enginer.distributed_mpm = exchange
            try:
                restart_dt = self.sims.delta
                self.check_critical_timestep(exchange.minimum_timestep)
                if exchange.restart_index is not None and self.sims.delta != restart_dt:
                    raise ConfigurationError("The checkpoint timestep exceeds the current distributed stability limit")
                self.solver.solve(self.scene, self.neighbor)
            finally:
                self.enginer.distributed_mpm = None
            self._restart_checkpoint = None
            self.first_run = False
            return
        self.add_essentials(**kwargs)
        if self.sims.uses_particle_input():
            self.solver.solve(self.enginer.particle_scene, self.neighbor)
            self.first_run = False
            return
        self.check_critical_timestep()
        if visualize is False:
            self.solver.solve(self.scene, self.neighbor)
        else:
            self.sims.set_visualize_interval(
                DictIO.get_alternative(
                    kwargs,
                    "visualize_interval",
                    self.sims.visualize_interval,
                )
            )
            self.sims.set_window_size(DictIO.get_alternative(kwargs, "WindowSize", self.sims.window_size))
            self.solver.visualize(self.scene, self.neighbor)
        self.first_run = False

    def check_critical_timestep(self, reduce_timestep=None):
        if self.sims.solver_type == "Explicit":
            print("#", " Check Timestep ... ...".ljust(67))
            critical_timestep = self.scene.get_critical_timestep()
            if reduce_timestep is not None:
                critical_timestep = reduce_timestep(critical_timestep)
            self.sims.update_critical_timestep(critical_timestep)

    def update_particle_properties(
        self, property_name, value, override=True, bodyID=None, region_name=None, function=None
    ):
        if not bodyID is None:
            self.scene.update_particle_properties(self.sims, override, property_name, value, bodyID)
        elif not region_name is None:
            region: RegionFunction = self.generator.get_region_ptr(region_name)
            self.scene.update_particle_properties_in_region(self.sims, override, property_name, value, region.function)
        elif not function is None:
            self.scene.update_particle_properties_in_region(
                self.sims, override, property_name, value, ti.pyfunc(function)
            )

    def delete_particles(self, bodyID=None, region_name=None, function=None):
        if not bodyID is None:
            self.scene.delete_particles(bodyID)
        elif not region_name is None:
            region: RegionFunction = self.generator.get_region_ptr(region_name)
            self.scene.delete_particles_in_region(region.function)
        elif not function is None:
            self.scene.delete_particles_in_region(ti.pyfunc(function))

    def save_data(self):
        if self.solver is None:
            self.add_essentials()
        self.solver.save_file(self.scene)

    def postprocessing(self, start_file=0, end_file=-1, read_path=None, write_path=None, **kwargs):
        if read_path is None:
            read_path = self.sims.path
            if write_path is None:
                write_path = self.sims.path + "/vtks"
            elif not write_path is None:
                write_path = read_path + "/vtks"

        if not read_path is None and write_path is None:
            write_path = read_path + "/vtks"

        if not write_path.endswith("vtks"):
            write_path = write_path + "/vtks"

        write_vtk_file(self.sims, start_file, end_file, read_path, write_path, kwargs)
