from src.utils.errors import ConfigurationError, SimulationStateError
import numpy as np

from src.mpm.boundaries.BoundaryCore import *
from src.mpm.BaseKernel import validate_particle_displacement
from src.mpm.engines.EngineKernel import *
from src.mpm.Simulation import Simulation
from src.mpm.SceneManager import SceneManager
from src.mpm.SpatialHashGrid import SpatialHashGrid
from src.utils.linalg import no_operation
from src.mpm.engines.FreeSurfaceDetection import *


class Engine(object):
    def __init__(self, sims: Simulation, particle_scene=None) -> None:
        self.sims = sims
        self.particle_scene = particle_scene
        self.verbose = True
        if particle_scene is not None:
            self.iterator = particle_scene
            self.reset_grid_messages = no_operation
            self.bulid_neighbor_list = no_operation
            self.distributed_mpm = None
            return
        self.compute = None
        self.distributed_mpm = None
        self.compute_stress_strains = None
        self.bulid_neighbor_list = None
        self.apply_traction_constraints = None
        self.apply_absorbing_constraints = None
        self.apply_velocity_constraints = None
        self.apply_friction_constraints = None
        self.apply_reflection_constraints = None

        self.pre_contact_calculate = None
        self.compute_contact_force_ = None
        self.apply_contact_velocity_constraints = None
        self.apply_contact_reflection_constraints = None

        self.pressure_smoothing_ = None
        self.compute_nodal_kinematic = None
        self.compute_forces = None
        self.execute_board_serach = None
        self.calculate_interpolation = None
        self.manage_function(sims)

        self.reset_grid_messages = self.reset_grid_message
        if sims.sparse_grid:
            if sims.configuration == "TLMPM":
                self.reset_grid_messages = self.reset_sparse_tlgrid_message
            else:
                self.reset_grid_messages = self.reset_sparse_grid_message

        self.limit = 0.0

    def choose_engine(self, sims: Simulation):
        if sims.mode == "Normal":
            if sims.velocity_projection_scheme == "Affine":
                self.compute = self.affine_updating
            elif sims.mapping == "USL":
                self.compute = self.usl_updating
            elif sims.mapping == "USF":
                self.compute = self.usf_updating
            elif sims.mapping == "MUSL":
                self.compute = self.musl_updating
            else:
                raise ValueError(f"The mapping scheme {sims.mapping} is not supported yet")

            if sims.stabilize == "Displacement F-Bar Method" and sims.velocity_projection_scheme != "Affine":
                if sims.mapping != "USL" and sims.mapping != "MUSL":
                    raise ConfigurationError("Displacement F-Bar Method only supports USL or MUSL scheme")
            if sims.TESTMODE:
                self.compute = self.test
        elif sims.mode == "Lightweight":
            self.compute = self.affine_updating if sims.velocity_projection_scheme == "Affine" else self.lightweight

    def choose_boundary_constraints(self, sims: Simulation, scene: SceneManager):
        if getattr(self, "particle_scene", None) is not None:
            return
        self.apply_traction_constraints = no_operation
        self.apply_absorbing_constraints = no_operation
        self.apply_friction_constraints = no_operation
        self.apply_velocity_constraints = no_operation
        self.apply_reflection_constraints = no_operation
        self.apply_contact_velocity_constraints = no_operation
        self.apply_contact_reflection_constraints = no_operation
        self.apply_particle_traction_constraints = no_operation

        if int(scene.boundary.velocity_list[0]) > 0:
            self.apply_velocity_constraints = self.velocity_constraints
        if int(scene.boundary.traction_list[0]) > 0:
            if sims.dimension == 2:
                self.apply_traction_constraints = self.traction_constraints_2d
            elif sims.dimension == 3:
                self.apply_traction_constraints = self.traction_constraints
        if int(scene.boundary.ptraction_list[0]) > 0:
            if sims.material_type == "TwoPhaseSingleLayer" or sims.material_type == "TwoPhaseDoubleLayer":
                self.apply_particle_traction_constraints = self.particle_traction_constraints_twophase
            else:
                if sims.mode == "Lightweight":
                    self.apply_particle_traction_constraints = self.lightweight_particle_traction_constraints
                else:
                    self.apply_particle_traction_constraints = self.particle_traction_constraints
        if sims.ptraction_method == "Virtual":
            if sims.dimension == 2:
                self.apply_particle_traction_constraints = self.virtual_stress_constraints_2d
            elif sims.dimension == 3:
                self.apply_particle_traction_constraints = self.virtual_stress_constraints

    def manage_function(self, sims: Simulation):
        self.pre_contact_calculate = no_operation
        self.compute_nodal_kinematic = self.compute_nodal_kinematics
        self.compute_contact_force_ = no_operation
        self.pressure_smoothing_ = no_operation
        self.compute_forces = no_operation
        self.compute_stress_strains = no_operation
        self.bulid_neighbor_list = no_operation
        self.execute_board_serach = no_operation
        self.system_resolve = no_operation
        self.nodal_kinematic_for_density = no_operation
        self.compute_velocity_gradient = no_operation
        self.calculate_velocity_gradient = no_operation
        self.compute_affine_velocity_gradient = no_operation
        self.compute_particle_kinematic = no_operation
        self.calculate_interpolation = no_operation
        taylor_kinematics = (
            self.compute_nodal_kinematics_taylor_sparse if sims.sparse_grid else self.compute_nodal_kinematics_taylor
        )
        if sims.mode == "Normal":
            self.calculate_interpolation = self.calculate_interpolations

        if sims.dimension == 3:
            self.compute_particle_kinematic = self.compute_particle_kinematics
            self.compute_stress_strains = self.compute_stress_strain
            if sims.stabilize == "B-Bar Method":
                self.compute_forces = self.compute_force_bbar
                self.compute_velocity_gradient = self.update_velocity_gradient_bbar
            elif sims.stabilize == "F-Bar Method" or sims.stabilize == "Displacement F-Bar Method":
                self.compute_forces = self.compute_force
                self.calculate_velocity_gradient = self.update_velocity_gradient
                if sims.mls:
                    self.compute_forces = self.compute_force_mls
                self.compute_velocity_gradient = self.update_velocity_gradient_fbar
                if sims.stabilize == "Displacement F-Bar Method":
                    self.compute_velocity_gradient = self.update_velocity_gradient
                    self.compute_stress_strains = self.compute_stress_strain_velocity_projection
            else:
                self.compute_forces = self.compute_force
                self.compute_velocity_gradient = self.update_velocity_gradient
                if sims.mls:
                    self.compute_forces = self.compute_force_mls

            if sims.velocity_projection_scheme == "Affine":
                self.compute_affine_velocity_gradient = self.update_velocity_gradient_affine

            if sims.gauss_number > 0:
                self.compute_forces = self.compute_force_gauss

            if sims.contact_detection:
                self.pre_contact_calculate = self.calculate_precontact
                if sims.contact_detection == "MPMContact":
                    self.compute_contact_force_ = self.compute_contact_force
                elif sims.contact_detection == "GeoContact":
                    self.compute_contact_force_ = self.compute_geocontact_force
                else:
                    raise SimulationStateError("Wrong contact type!")

            if sims.pressure_smoothing:
                self.pressure_smoothing_ = self.pressure_smoothing

            if sims.velocity_projection_scheme == "Affine" or sims.velocity_projection_scheme == "Taylor":
                self.compute_nodal_kinematic = taylor_kinematics
        elif sims.dimension == 2:
            self.compute_particle_kinematic = self.compute_particle_kinematics
            if not sims.is_2DAxisy:
                self.compute_stress_strains = self.compute_stress_strain_2d
                if sims.stabilize == "B-Bar Method":
                    self.compute_forces = self.compute_force_bbar_2d
                    self.compute_velocity_gradient = self.update_velocity_gradient_bbar_2d
                elif sims.stabilize == "F-Bar Method" or sims.stabilize == "Displacement F-Bar Method":
                    self.compute_forces = self.compute_force_2d
                    if sims.mls:
                        self.compute_forces = self.compute_force_mls_2d
                    self.compute_velocity_gradient = self.update_velocity_gradient_fbar
                    if sims.stabilize == "Displacement F-Bar Method":
                        self.compute_velocity_gradient = self.update_velocity_gradient_2d
                        self.compute_stress_strains = self.compute_stress_strain_velocity_projection_2d
                    self.calculate_velocity_gradient = self.update_velocity_gradient_2d
                else:
                    self.compute_forces = self.compute_force_2d
                    self.compute_velocity_gradient = self.update_velocity_gradient_2d
                    if sims.mls:
                        self.compute_forces = self.compute_force_mls_2d

                if sims.velocity_projection_scheme == "Affine":
                    self.compute_affine_velocity_gradient = self.update_velocity_gradient_affine_2d

                if sims.gauss_number > 0:
                    self.compute_forces = self.compute_force_gauss_2d

                if sims.contact_detection:
                    self.pre_contact_calculate = self.calculate_precontact
                    if sims.contact_detection == "MPMContact":
                        self.compute_contact_force_ = self.compute_contact_force
                    elif sims.contact_detection == "GeoContact":
                        self.compute_contact_force_ = self.compute_geocontact_force
                    elif sims.contact_detection == "DEMContact":
                        self.pre_contact_calculate = no_operation
                        self.compute_contact_force_ = self.compute_demcontact_force_2d
                    else:
                        raise SimulationStateError("Wrong contact type!")

                if sims.pressure_smoothing:
                    self.pressure_smoothing_ = self.pressure_smoothing
            elif sims.is_2DAxisy:
                self.compute_stress_strains = self.compute_stress_strain
                if sims.stabilize == "B-Bar Method":
                    self.compute_forces = self.compute_force_bbar_2d_axisy
                    self.compute_velocity_gradient = self.update_velocity_gradient_bbar_axisy_2d
                    if sims.mode != "Lightweight" and sims.velocity_projection_scheme == "Affine":
                        raise SimulationStateError("")
                elif sims.stabilize == "F-Bar Method":
                    self.compute_forces = self.compute_force_2d_axisy
                    self.calculate_velocity_gradient = self.update_velocity_gradient_axisy_2d
                    self.compute_velocity_gradient = self.update_velocity_gradient_fbar
                    if sims.mls:
                        raise SimulationStateError("2D condition do not support moving least squares")
                    if sims.material_type == "Fluid":
                        raise SimulationStateError("2D condition do not support F-bar method for fluid materials")
                    if sims.mode != "Lightweight" and sims.velocity_projection_scheme == "Affine":
                        raise SimulationStateError("2D condition do not support affine projection")
                else:
                    self.compute_forces = self.compute_force_2d_axisy
                    self.compute_velocity_gradient = self.update_velocity_gradient_axisy_2d
                    if sims.mls:
                        raise SimulationStateError("2D condition do not support moving least squares")
                    if sims.mode != "Lightweight" and sims.velocity_projection_scheme == "Affine":
                        raise SimulationStateError("")

                if sims.gauss_number > 0:
                    self.compute_forces = self.compute_force_gauss_2d

                if sims.contact_detection:
                    self.pre_contact_calculate = self.calculate_precontact_2d_axisy
                    if sims.contact_detection == "MPMContact":
                        self.compute_contact_force_ = self.compute_contact_force
                    elif sims.contact_detection == "GeoContact":
                        self.compute_contact_force_ = self.compute_geocontact_force
                    elif sims.contact_detection == "DEMContact":
                        self.pre_contact_calculate = no_operation
                        self.compute_contact_force_ = self.compute_demcontact_force_2d
                    else:
                        raise SimulationStateError("Wrong contact type!")

            if sims.pressure_smoothing:
                self.pressure_smoothing_ = self.pressure_smoothing

            if sims.velocity_projection_scheme == "Affine" or sims.velocity_projection_scheme == "Taylor":
                if sims.is_2DAxisy:
                    self.compute_nodal_kinematic = self.compute_nodal_kinematics_taylor_2d_axisy
                else:
                    self.compute_nodal_kinematic = taylor_kinematics

        self.is_verlet_update = self.is_need_update_verlet_table
        self.nodal_kinematic_for_density = self.compute_nodal_kinematic
        if sims.neighbor_detection:
            if sims.coupling == "Lagrangian":
                self.execute_board_serach = self.update_verlet_table
                if sims.mode != "Lightweight":
                    self.system_resolve = self.compute_nodal_kinematic
                    self.compute_nodal_kinematic = no_operation
            self.bulid_neighbor_list = self.board_search

            self.free_surface_by_geometry = no_operation
            if sims.free_surface_detection:
                self.free_surface_by_geometry = self.detection_free_surface

            self.compute_boundary_direction = no_operation
            if sims.boundary_direction_detection:
                self.compute_boundary_direction = self.detection_boundary_direction

    def reset_particle_message(self, scene: SceneManager):
        contact_force_reset(int(scene.particleNum[0]), scene.particle)

    def reset_grid_message(self, scene: SceneManager):
        grid_reset(scene.mass_cut_off, scene.node)

    def reset_sparse_grid_message(self, scene: SceneManager):
        scene.node.fill(0)

    def reset_sparse_tlgrid_message(self, scene: SceneManager):
        tlgrid_reset(scene.mass_cut_off, scene.node)

    def valid_contact(self, sims: Simulation, scene: SceneManager):
        if getattr(self, "particle_scene", None) is not None:
            return
        if sims.contact_detection == "GeoContact":
            if not np.any(scene.is_rigid.to_numpy()):
                raise SimulationStateError("GeoContact is only suitable for soil-structure interaction")

    def calculate_interpolations(self, sims: Simulation, scene: SceneManager):
        scene.element.calculate(scene.particleNum, scene.particle)
        if scene.sparse_grid is not None:
            scene.sparse_grid.rebuild(
                int(scene.particleNum[0]),
                scene.element.grid_nodes,
                scene.element.LnID,
                scene.element.node_size,
                scene.element.gnum,
            )

    def pressure_smoothing(self, sims: Simulation, scene: SceneManager):
        if sims.current_step % 20 == 0:
            scene.node.pressure.fill(0)
            kernel_pressure_p2g(
                int(scene.particleNum[0]),
                scene.element.grid_nodes,
                scene.element.gnum,
                scene.node,
                scene.particle,
                scene.element.LnID,
                scene.element.shape_fn,
                scene.element.node_size,
            )
            if self.distributed_mpm is not None:
                self.distributed_mpm.sum_field(scene.node.pressure)
            kernel_grid_pressure(scene.mass_cut_off, scene.is_rigid, scene.node)
            kernel_pressure_g2p(
                int(scene.particleNum[0]),
                scene.element.grid_nodes,
                scene.node,
                scene.particle,
                scene.element.LnID,
                scene.element.shape_fn,
                scene.element.node_size,
            )

    def compute_nodal_kinematics(self, sims: Simulation, scene: SceneManager):
        kernel_mass_momentum_p2g(
            scene.element.grid_nodes,
            int(scene.particleNum[0]),
            scene.element.gnum,
            scene.node,
            scene.particle,
            scene.element.LnID,
            scene.element.shape_fn,
            scene.element.node_size,
        )

    def compute_nodal_kinematics_taylor(self, sims: Simulation, scene: SceneManager):
        kernel_mass_momentum_taylor_p2g(
            scene.element.grid_nodes,
            int(scene.particleNum[0]),
            scene.element.gnum,
            scene.element.grid_size,
            scene.node,
            scene.particle,
            scene.element.LnID,
            scene.element.shape_fn,
            scene.element.node_size,
            sims.configuration == "TLMPM",
            sims.configuration != "TLMPM" or getattr(scene.element, "adaptive", False),
        )

    def compute_nodal_kinematics_taylor_sparse(self, sims: Simulation, scene: SceneManager):
        kernel_mass_momentum_taylor_p2g_sparse(
            scene.element.grid_nodes,
            int(scene.particleNum[0]),
            scene.element.grid_size,
            scene.node,
            scene.particle,
            scene.element.LnID,
            scene.element.shape_fn,
            scene.element.node_size,
            scene.sparse_grid.block_count,
            scene.sparse_grid.block_size,
            scene.sparse_grid.block_volume,
            scene.sparse_grid.active_block_ids,
            sims.configuration == "TLMPM",
            sims.configuration != "TLMPM" or getattr(scene.element, "adaptive", False),
        )

    def compute_nodal_kinematics_taylor_2d_axisy(self, sims: Simulation, scene: SceneManager):
        kernel_mass_momentum_taylor_p2g_2d_axisy(
            scene.element.grid_nodes,
            int(scene.particleNum[0]),
            scene.element.gnum,
            scene.element.grid_size,
            scene.node,
            scene.particle,
            scene.element.LnID,
            scene.element.shape_fn,
            scene.element.node_size,
        )

    def update_verlet_table(self, sims: Simulation, scene: SceneManager, neighbor: SpatialHashGrid):
        scene.check_in_domain(sims)
        if sims.free_surface_detection:
            self.reset_grid_messages(scene)
            self.find_free_surface_by_density(sims, scene)
            self.reset_grid_messages(scene)
        neighbor.place_particles(scene)
        self.compute_boundary_direction(scene, neighbor)
        self.free_surface_by_geometry(scene, neighbor)
        if sims.coupling == "Lagrangian":
            scene.reset_verlet_disp()

    def board_search(self, sims: Simulation, scene: SceneManager, neighbor: SpatialHashGrid):
        sims.timer.end("Neighbor search")
        if sims.coupling != "Lagrangian":
            self.update_verlet_table(sims, scene, neighbor)
        elif self.is_need_update_verlet_table(scene) == 1:
            self.update_verlet_table(sims, scene, neighbor)
        else:
            self.system_resolve(sims, scene)
        sims.timer.end("Neighbor search")

    def detection_boundary_direction(self, scene: SceneManager, neighbor: SpatialHashGrid):
        find_boundary_direction_by_geometry(
            neighbor.igrid_size,
            neighbor.cnum,
            int(scene.particleNum[0]),
            scene.particle,
            neighbor.sorted.object_list,
            neighbor.sorted.bin_count,
        )

    def detection_free_surface(self, scene: SceneManager, neighbor: SpatialHashGrid):
        find_free_surface_by_geometry(
            neighbor.igrid_size,
            neighbor.cnum,
            int(scene.particleNum[0]),
            scene.particle,
            neighbor.sorted.object_list,
            neighbor.sorted.bin_count,
        )

    def find_free_surface_by_density(self, sims, scene: SceneManager):
        self.calculate_interpolation(sims, scene)
        self.nodal_kinematic_for_density(sims, scene)
        kernel_mass_g2p(
            scene.element.grid_nodes,
            scene.element.cell_volume,
            scene.element.node_size,
            scene.element.LnID,
            scene.element.shape_fn,
            scene.node,
            int(scene.particleNum[0]),
            scene.particle,
        )

        for material_id in range(scene.material.mapping.shape[0] - 1):
            start_index = scene.material.mapping[material_id]
            end_index = scene.material.mapping[material_id + 1]
            assign_particle_free_surface(
                start_index,
                end_index,
                scene.particle,
                scene.material.materialID,
                scene.material.matProps[material_id + 1],
            )

    def calculate_precontact_2d_axisy(self, sims: Simulation, scene: SceneManager):
        raise NotImplementedError

    def calculate_precontact(self, sims: Simulation, scene: SceneManager):
        raise NotImplementedError

    def compute_geocontact_force(self, sims: Simulation, scene: SceneManager):
        raise NotImplementedError

    def compute_demcontact_force_2d(self, sims: Simulation, scene: SceneManager):
        raise NotImplementedError

    def compute_contact_force(self, sims: Simulation, scene: SceneManager):
        raise NotImplementedError

    def compute_force(self, sims: Simulation, scene: SceneManager):
        raise NotImplementedError

    def compute_force_2d(self, sims: Simulation, scene: SceneManager):
        raise NotImplementedError

    def compute_force_2d_axisy(self, sims: Simulation, scene: SceneManager):
        raise NotImplementedError

    def compute_force_bbar_2d_axisy(self, sims: Simulation, scene: SceneManager):
        raise NotImplementedError

    def compute_force_mls(self, sims: Simulation, scene: SceneManager):
        raise NotImplementedError

    def compute_force_mls_2d(self, sims: Simulation, scene: SceneManager):
        raise NotImplementedError

    def compute_force_gauss(self, sims: Simulation, scene: SceneManager):
        raise NotImplementedError

    def compute_force_gauss_2d(self, sims: Simulation, scene: SceneManager):
        raise NotImplementedError

    def compute_force_bbar(self, sims: Simulation, scene: SceneManager):
        raise NotImplementedError

    def compute_force_bbar_2d(self, sims: Simulation, scene: SceneManager):
        raise NotImplementedError

    def compute_stress_strain(self, sims, scene):
        raise NotImplementedError

    def compute_stress_strain_2d(self, sims, scene):
        raise NotImplementedError

    def update_angular_velocity(self, sims: Simulation, scene: SceneManager):
        update_coupling_quanternion(int(scene.particleNum[0]), scene.particle, sims.dt)

    def update_velocity_gradient_2d(self, sims: Simulation, scene: SceneManager):
        raise NotImplementedError

    def update_velocity_gradient(self, sims: Simulation, scene: SceneManager):
        raise NotImplementedError

    def update_velocity_gradient_affine_2d(self, sims: Simulation, scene: SceneManager):
        if scene.sparse_grid is not None:
            kernel_update_velocity_gradient_affine_2d_sparse(
                scene.element.grid_nodes,
                int(scene.particleNum[0]),
                scene.element.grid_size,
                scene.node,
                scene.particle,
                scene.element.LnID,
                scene.element.shape_fn,
                scene.element.node_size,
                scene.sparse_grid.block_count,
                scene.sparse_grid.block_size,
                scene.sparse_grid.block_volume,
                scene.sparse_grid.active_block_ids,
                sims.configuration == "TLMPM",
            )
        else:
            kernel_update_velocity_gradient_affine_2d(
                scene.element.grid_nodes,
                int(scene.particleNum[0]),
                scene.element.gnum,
                scene.element.grid_size,
                scene.node,
                scene.particle,
                scene.element.LnID,
                scene.element.shape_fn,
                scene.element.node_size,
                sims.configuration == "TLMPM",
            )

    def update_velocity_gradient_affine(self, sims: Simulation, scene: SceneManager):
        if scene.sparse_grid is not None:
            kernel_update_velocity_gradient_affine_sparse(
                scene.element.grid_nodes,
                int(scene.particleNum[0]),
                scene.element.grid_size,
                scene.node,
                scene.particle,
                scene.element.LnID,
                scene.element.shape_fn,
                scene.element.node_size,
                scene.sparse_grid.block_count,
                scene.sparse_grid.block_size,
                scene.sparse_grid.block_volume,
                scene.sparse_grid.active_block_ids,
                sims.configuration == "TLMPM",
            )
        else:
            kernel_update_velocity_gradient_affine(
                scene.element.grid_nodes,
                int(scene.particleNum[0]),
                scene.element.gnum,
                scene.element.grid_size,
                scene.node,
                scene.particle,
                scene.element.LnID,
                scene.element.shape_fn,
                scene.element.node_size,
                sims.configuration == "TLMPM",
            )

    def update_velocity_gradient_bbar_2d(self, sims: Simulation, scene: SceneManager):
        raise NotImplementedError

    def update_velocity_gradient_bbar(self, sims: Simulation, scene: SceneManager):
        raise NotImplementedError

    def update_velocity_gradient_axisy_2d(self, sims: Simulation, scene: SceneManager):
        raise NotImplementedError

    def update_velocity_gradient_bbar_axisy_2d(self, sims: Simulation, scene: SceneManager):
        raise NotImplementedError

    def compute_stress_strain_velocity_projection_2d(self, sims: Simulation, scene: SceneManager):
        raise NotImplementedError

    def compute_stress_strain_velocity_projection(self, sims: Simulation, scene: SceneManager):
        raise NotImplementedError

    def update_velocity_gradient_fbar(self, sims: Simulation, scene: SceneManager):
        # Axisymmetric grid transfers are 2D, but the deformation includes the hoop component.
        gradient_dimension = 3 if sims.is_2DAxisy else sims.dimension
        scene.node.jacobian.fill(0)
        self.calculate_velocity_gradient(sims, scene)
        kernel_jacobian_p2g(
            scene.element.grid_nodes,
            sims.dt,
            int(scene.particleNum[0]),
            scene.element.gnum,
            scene.node,
            scene.particle,
            scene.element.LnID,
            scene.element.shape_fn,
            scene.element.node_size,
            gradient_dimension,
        )
        if self.distributed_mpm is not None:
            self.distributed_mpm.sum_field(scene.node.jacobian)
        kernel_grid_jacobian(scene.volume_cut_off, scene.is_rigid, scene.node)
        kernel_update_velocity_gradient_fbar(
            sims.fbar_fraction,
            scene.volume_cut_off,
            scene.element.grid_nodes,
            sims.dt,
            int(scene.particleNum[0]),
            scene.node,
            scene.particle,
            scene.element.LnID,
            scene.element.shape_fn,
            scene.element.node_size,
            gradient_dimension,
        )

    def compute_external_force(self, sims: Simulation, scene: SceneManager):
        kernel_external_force_p2g(
            scene.element.grid_nodes,
            scene.element.gnum,
            sims.gravity,
            int(scene.particleNum[0]),
            scene.node,
            scene.particle,
            scene.element.LnID,
            scene.element.shape_fn,
            scene.element.node_size,
        )

    def compute_internal_force(self, sims, scene):
        raise NotImplementedError

    def compute_internal_force_bbar(self, sims, scene):
        raise NotImplementedError

    def compute_grid_kinematic(self, sims, scene):
        raise NotImplementedError

    def apply_kinematic_constraints(self, sims, scene):
        raise NotImplementedError

    def apply_dirichlet_constraints(self, sims, scene):
        raise NotImplementedError

    def virtual_stress_constraints(self, sims: Simulation, scene: SceneManager):
        if scene.sparse_grid is not None:
            apply_particle_virtual_traction_constraint_sparse(
                int(scene.particleNum[0]),
                scene.element.grid_size,
                scene.element.cnum,
                scene.element.gnum,
                scene.boundary.particle_traction.auxiliary_cell,
                scene.boundary.particle_traction.auxiliary_node,
                scene.node,
                scene.particle,
                scene.sparse_grid.block_count,
                scene.sparse_grid.block_size,
                scene.sparse_grid.block_volume,
                scene.sparse_grid.block_map,
                scene.sparse_grid.active_block_ids,
            )
        else:
            apply_particle_virtual_traction_constraint(
                int(scene.particleNum[0]),
                scene.element.grid_size,
                scene.element.cnum,
                scene.boundary.particle_traction.auxiliary_cell,
                scene.boundary.particle_traction.auxiliary_node,
                scene.node,
                scene.particle,
            )
        apply_virtual_traction_field(
            scene.element.grid_nodes,
            int(scene.particleNum[0]),
            scene.boundary.particle_traction.virtual_force,
            scene.boundary.particle_traction.virtual_stress,
            scene.node,
            scene.particle,
            scene.element.LnID,
            scene.element.shape_fn,
            scene.element.dshape_fn,
            scene.element.node_size,
            scene.boundary.particle_traction.auxiliary_node,
        )

    def virtual_stress_constraints_2d(self, sims: Simulation, scene: SceneManager):
        if scene.sparse_grid is not None:
            apply_particle_virtual_traction_constraint_sparse_2d(
                int(scene.particleNum[0]),
                scene.element.grid_size,
                scene.element.cnum,
                scene.element.gnum,
                scene.boundary.particle_traction.auxiliary_cell,
                scene.boundary.particle_traction.auxiliary_node,
                scene.node,
                scene.particle,
                scene.sparse_grid.block_count,
                scene.sparse_grid.block_size,
                scene.sparse_grid.block_volume,
                scene.sparse_grid.block_map,
                scene.sparse_grid.active_block_ids,
            )
        else:
            apply_particle_virtual_traction_constraint_2d(
                int(scene.particleNum[0]),
                scene.element.grid_size,
                scene.element.cnum,
                scene.boundary.particle_traction.auxiliary_cell,
                scene.boundary.particle_traction.auxiliary_node,
                scene.node,
                scene.particle,
            )
        apply_virtual_traction_field_2d(
            scene.element.grid_nodes,
            int(scene.particleNum[0]),
            scene.boundary.particle_traction.virtual_force,
            scene.boundary.particle_traction.virtual_stress,
            scene.node,
            scene.particle,
            scene.element.LnID,
            scene.element.shape_fn,
            scene.element.dshape_fn,
            scene.element.node_size,
            scene.boundary.particle_traction.auxiliary_node,
        )

    def particle_traction_constraints(self, sims: Simulation, scene: SceneManager):
        apply_particle_traction_constraint(
            int(scene.boundary.ptraction_list[0]),
            scene.element.grid_nodes,
            scene.boundary.particle_traction,
            sims.dt,
            scene.node,
            scene.particle,
            scene.element.LnID,
            scene.element.shape_fn,
            scene.element.node_size,
        )

    def particle_traction_constraints_twophase(self, sims: Simulation, scene: SceneManager):
        apply_particle_traction_constraint_twophase(
            int(scene.boundary.ptraction_list[0]),
            scene.element.grid_nodes,
            scene.boundary.particle_traction,
            sims.dt,
            scene.node,
            scene.particle,
            scene.element.LnID,
            scene.element.shape_fn,
            scene.element.node_size,
            int(sims.particle_traction_update_area),
        )

    def lightweight_particle_traction_constraints(self, sims: Simulation, scene: SceneManager):
        lightweight_particle_traction_constraint(
            int(scene.boundary.ptraction_list[0]),
            scene.element.gnum,
            scene.element.grid_size,
            scene.element.igrid_size,
            scene.boundary.particle_traction,
            sims.dt,
            scene.element.calLength,
            scene.element.boundary_type,
            scene.node,
            scene.particle,
            scene.sparse_grid,
            sims.is_2DAxisy,
        )

    def traction_constraints(self, sims, scene):
        raise NotImplementedError

    def traction_constraints_2d(self, sims, scene):
        raise NotImplementedError

    def velocity_constraints(self, sims, scene):
        raise NotImplementedError

    def compute_particle_kinematics(self, sims, scene):
        raise NotImplementedError

    def postmapping_grid_velocity(self, sims, scene):
        raise NotImplementedError

    def is_need_update_verlet_table(self, scene: SceneManager):
        return validate_particle_displacement(self.limit, int(scene.couplingNum[0]), scene.particle)

    def pre_calculation(self, sims, scene, neighbor):
        raise NotImplementedError

    def usl_updating(self, sims, scene):
        raise NotImplementedError

    def usf_updating(self, sims, scene):
        raise NotImplementedError

    def musl_updating(self, sims, scene):
        raise NotImplementedError

    def affine_updating(self, sims, scene, neighbor=None):
        raise NotImplementedError

    def lightweight(self, sims, scene):
        raise NotImplementedError

    def test(self, sims, scene):
        raise NotImplementedError

    def adaptive_timestep(self, sims: Simulation, scene: SceneManager):
        if sims.adaptive_timestep > 0 and sims.current_step % sims.adaptive_timestep == 0:
            min_dt = scene.adaptive_timestep(sims)
            sims.set_timestep(min(sims.init_delta, sims.CFL * min_dt))

    def diagnostics_snapshot(self):
        if getattr(self, "particle_scene", None) is not None:
            return self.particle_scene.diagnostics_snapshot()
        from src.utils.SolverDiagnostics import SolverDiagnosticsMixin

        snapshot = SolverDiagnosticsMixin.diagnostics_snapshot(self)
        snapshot["solver"] = "MPM"
        return snapshot
