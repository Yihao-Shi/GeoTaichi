from src.mpm.MaterialHandle import MaterialHandle
from src.mpm.Simulation import Simulation
import taichi as ti
import numpy as np
import src.mpm.config as config
from src.mpm.ParticleScene import ParticleScene
from src.utils.Quaternion import rodrigues_rotation_matrix
from src.utils.ScalarFunction import vectorize_id
from src.utils.linalg import no_operation
from src.utils.MatrixFunction import matrix2vigot, vigot2matrix


@ti.data_oriented
class ExplicitParticleOperator(ParticleScene):
    def __init__(self, bodies, dirichlet=None, neumann=None, name="case", configuration="UL", **kwargs):
        self.configuration = configuration
        self.handle_material(**kwargs)
        super().__init__(bodies, dirichlet, neumann, name, solver="Explicit", **kwargs)
        self.apply_neumann_step = self.apply_neumann if self.neumann.num > 0 else no_operation
        self.apply_dirichlet_step = self.apply_dirichlet if self.dirichlet.num > 0 else no_operation
        if self.is_axisymmetric:
            raise ValueError(
                "Direct explicit MPM does not implement no-swirl "
                "axisymmetric kinematics; use Direct implicit ULMPM or the "
                "standard axisymmetric MPM backend"
            )
        state_variable = self.material.get_state_vars()
        if "deformation_gradient" in state_variable:
            state_variable.update({"deformation_gradient": ti.types.matrix(config.DIM, config.DIM, ti.f64)})
        self.stateVars = ti.Struct.field(state_variable, shape=self.n_particles)
        if kwargs.get("volumetric_smooth", False):
            self.gvol = ti.field(dtype=ti.f64, shape=self.total_grid_num)
            self.gjacobian = ti.field(dtype=ti.f64, shape=self.total_grid_num)

    def handle_material(self, **kwargs):
        sims = Simulation()
        sims.dimension = config.DIM
        sims.configuration = self.configuration + "MPM"
        sims.solver_type = "Explicit"
        sims.stress_integration = kwargs.get("stress_integration", "ReturnMapping")
        if kwargs.get("material") in ("Newtonian", "Bingham"):
            sims.material_type = "Fluid"
        self.material = MaterialHandle.material_handle(sims, kwargs.get("material", "LinearElastic"))
        self.material.model_initialize(self._material_parameters(kwargs))
        self.material.print_message(0)

    def _material_parameters(self, kwargs):
        material_parameters = dict(kwargs.get("material_parameters") or {})
        aliases = {
            "Density": ("density", "Density"),
            "YoungModulus": ("young_modulus", "YoungModulus", "ElasticModulus"),
            "PoissonRatio": ("poisson_ratio", "PoissonRatio"),
        }
        for target, keys in aliases.items():
            if target in material_parameters:
                continue
            for key in keys:
                if key in kwargs:
                    material_parameters[target] = kwargs[key]
                    break
        return material_parameters

    def initial_gravity(self, dist):
        poisson = self.material.poisson
        k0 = np.repeat(poisson / (1.0 - poisson), self.n_particles)

        @ti.kernel
        def set_initial_gravity(
            gravity: ti.types.vector(3, ti.f64), k0: ti.types.ndarray(), distance: ti.types.ndarray()
        ):
            for i in range(self.particleNum[0]):
                direction = gravity.normalized()
                gamma = self.material.density * distance[i] * gravity.norm()
                initial_gravity_stress = ti.Matrix(
                    [[k0[i] * gamma, 0.0, 0.0], [0.0, k0[i] * gamma, 0.0], [0.0, 0.0, gamma]], dt=ti.f64
                )
                rotation_matrix = rodrigues_rotation_matrix(-direction, ti.Vector([0.0, 0.0, 1.0], dt=ti.f64), ti.f64)
                gravity_field = rotation_matrix.transpose() @ initial_gravity_stress @ rotation_matrix
                self.particle[i].stress += gravity_field

        grav = self.gravity
        if config.DIM == 2:
            grav = [*grav, 0.0]
        set_initial_gravity(grav, k0, dist)

    @ti.kernel
    def initial_material(self):
        for i in range(self.particleNum[0]):
            self.material._initialize_vars(i, self.particle, self.stateVars)

    @ti.kernel
    def force_p2g(self, gravity: ti.types.vector(config.DIM, ti.f64)):
        for i in range(self.particleNum[0]):
            p_vol = self.particle[i].vol0
            pmass = self.particle[i].m
            p_stress = self.particle[i].stress
            external_force = pmass * gravity
            internal_force = -p_vol * p_stress
            for j in range(self.offset[i]):
                node_id = self.LnID[i, j]
                shape_grad = self.dshape[i, j]
                BTsigma = ti.Vector.zero(ti.f64, config.DIM)
                if ti.static(config.DIM == 2):
                    BTsigma = ti.Vector(
                        [
                            internal_force[0, 0] * shape_grad[0] + internal_force[0, 1] * shape_grad[1],
                            internal_force[1, 0] * shape_grad[0] + internal_force[1, 1] * shape_grad[1],
                        ]
                    )
                else:
                    BTsigma = internal_force @ shape_grad
                force = BTsigma + external_force * self.shape[i, j]
                self.grid[node_id].a += force

    @ti.kernel
    def volumertic_smooth_p2g(self):
        for i in range(self.particleNum[0]):
            p_vol = self.particle[i].vol
            for j in range(self.offset[i]):
                node_id = self.LnID[i, j]
                shape_fn = self.shape[i, j]
                self.gvol[node_id] += shape_fn * p_vol

    @ti.kernel
    def traction_p2g(self):
        for i in range(self.tractionNum[0]):
            pid = self.traction[i].particleID
            traction = self.particle_traction_force(i)
            for j in range(self.offset[pid]):
                node_id = self.LnID[pid, j]
                shape_fn = self.shape[pid, j]
                force = traction * shape_fn
                self.grid[node_id].a += force

    @ti.kernel
    def grid_kinematics(self, damping: ti.f64):
        dt = self.TIdt[None]
        for i in self.grid:
            if self.grid[i].m > self.val_lim:
                self.grid[i].a += (
                    -damping * self.grid[i].v / self.grid[i].v.norm() * self.grid[i].a.norm()
                    if self.grid[i].v.norm() > self.val_lim
                    else ti.Vector.zero(ti.f64, config.DIM)
                )
                self.grid[i].a /= self.grid[i].m
                self.grid[i].v += self.grid[i].a * dt

    @ti.kernel
    def advent_particles(self, coeff_pic: float):
        dt = self.TIdt[None]
        for i in range(self.particleNum[0]):
            body_id = self.particle[i].bodyID
            goffset = self.body[body_id].goffset
            grid_num = self.body[body_id].grid_num
            grid_size = self.body[body_id].grid_size
            xmin = self.body[body_id].xmin

            p_pos = self.affine_transfer_position(i)
            acc = ti.Vector.zero(ti.f64, config.DIM)
            vel = ti.Vector.zero(ti.f64, config.DIM)
            Bp = ti.Matrix.zero(ti.f64, config.DIM, config.DIM)
            Dp = ti.Matrix.zero(ti.f64, config.DIM, config.DIM)
            v0 = self.particle[i].v
            for j in range(self.offset[i]):
                grid_id = self.LnID[i, j]
                shape_fn = self.shape[i, j]
                grid_v = self.grid[grid_id].v
                acc += shape_fn * self.grid[grid_id].a
                vel += shape_fn * grid_v
                if ti.static(self.velocity_proj):
                    dpos = xmin + grid_size * ti.Vector(vectorize_id(grid_id - goffset, grid_num)) - p_pos
                    Bp += shape_fn * grid_v.outer_product(dpos)
                    Dp += shape_fn * dpos.outer_product(dpos)
            v1 = (1.0 - coeff_pic) * (v0 + acc * dt) + coeff_pic * vel
            self.particle[i].v = v1
            self.particle[i].x += vel * dt
            if ti.static(self.velocity_proj):
                self.gradv[i] = self.affine_transfer_matrix(Bp, Dp, grid_size)

    @ti.kernel
    def apply_dirichlet(self):
        for i in self.grid:
            if self.grid[i].m > self.val_lim:
                for d in ti.static(range(config.DIM)):
                    if self.dirichlet.node[config.DIM * i + d] == 1:
                        self.grid[i].v[d] = self.dirichlet.value[config.DIM * i + d]
                        self.grid[i].a[d] = 0.0

    @ti.kernel
    def apply_neumann(self):
        for i in self.neumann.node:
            node_dof = self.neumann.node[i]
            node_id = int(node_dof // config.DIM)
            d = int(node_dof % config.DIM)
            if self.grid[node_id].m > self.val_lim:
                self.grid[node_id].a[d] += self.neumann.value[i] / self.grid[node_id].m

    def calculate_von_mises(self):
        particle_num = self.particleNum.to_numpy()[0]
        stress = self.particle.stress.to_numpy()[:particle_num]
        if stress.shape[1] == 2:
            stress = np.pad(stress, ((0, 0), (0, 1), (0, 1)))
        I = np.repeat(np.eye(3)[None, :, :], particle_num, axis=0)
        trace_sigma = np.einsum("...ii", stress) / 3.0
        s = stress - np.einsum("i,ijk->ijk", trace_sigma, I)
        J2 = 0.5 * np.einsum("ijk,ijk->i", s, s)
        return np.sqrt(3.0 * J2)


@ti.data_oriented
class ULExplicitParticleOperator(ExplicitParticleOperator):
    def __init__(self, bodies, dirichlet=None, neumann=None, name="case", **kwargs):
        super().__init__(bodies, dirichlet, neumann, name, configuration="UL", **kwargs)

    def initial_simulation(self):
        super().initial_simulation()
        self.initial_material()

    @ti.kernel
    def grid_reset(self):
        for i in self.grid:
            if self.grid[i].m > 0.0:
                self.grid[i].m = 0.0
                self.grid[i].v = ti.Vector.zero(ti.f64, config.DIM)
                self.grid[i].a = ti.Vector.zero(ti.f64, config.DIM)

    @ti.kernel
    def mass_vel_p2g(self):
        for i in range(self.particleNum[0]):
            body_id = self.particle[i].bodyID
            goffset = self.body[body_id].goffset
            grid_num = self.body[body_id].grid_num
            grid_size = self.body[body_id].grid_size
            xmin = self.body[body_id].xmin

            p_pos = self.particle[i].x
            p_mass = self.particle[i].m
            p_vel = self.particle[i].v
            for j in range(self.offset[i]):
                node_id = self.LnID[i, j]
                shape_fn = self.shape[i, j]
                v_p2g = p_vel
                if ti.static(self.velocity_proj):
                    node_pos = xmin + grid_size * ti.Vector(vectorize_id(node_id - goffset, grid_num))
                    v_p2g += self.gradv[i] @ (node_pos - p_pos)
                self.grid[node_id].m += shape_fn * p_mass
                self.grid[node_id].v += shape_fn * p_mass * v_p2g
        for grid_id in self.grid:
            if self.grid[grid_id].m > self.val_lim:
                self.grid[grid_id].v /= self.grid[grid_id].m

    @ti.kernel
    def stress_update(self):
        for i in range(self.particleNum[0]):
            previous_stress = matrix2vigot(self.particle[i].stress)
            gradv = ti.Matrix.zero(ti.f64, config.DIM, config.DIM)
            for j in range(self.offset[i]):
                grid_id = self.LnID[i, j]
                grid_v = self.grid[grid_id].v
                gradv += grid_v.outer_product(self.dshape[i, j])
            if ti.static(config.DIM == 2):
                self.particle[i].vol0 *= self.material.update_particle_volume_2d(i, gradv, self.stateVars, self.TIdt)
                self.particle[i].stress = vigot2matrix(
                    self.material.compute_stress2d(i, previous_stress, gradv, self.stateVars, self.TIdt)
                )
            else:
                self.particle[i].vol0 *= self.material.update_particle_volume(i, gradv, self.stateVars, self.TIdt)
                self.particle[i].stress = vigot2matrix(
                    self.material.compute_stress(i, previous_stress, gradv, self.stateVars, self.TIdt)
                )


@ti.data_oriented
class TLExplicitParticleOperator(ExplicitParticleOperator):
    def __init__(self, bodies, dirichlet=None, neumann=None, name="case", **kwargs):
        super().__init__(bodies, dirichlet, neumann, name, configuration="TL", **kwargs)

    @ti.kernel
    def grid_reset(self):
        for i in self.grid:
            if self.grid[i].m > self.val_lim:
                self.grid[i].v = ti.Vector.zero(ti.f64, config.DIM)
                self.grid[i].a = ti.Vector.zero(ti.f64, config.DIM)

    @ti.kernel
    def mass_p2g(self):
        for i in range(self.particleNum[0]):
            p_mass = self.particle[i].m
            for j in range(self.offset[i]):
                node_id = self.LnID[i, j]
                shape_fn = self.shape[i, j]
                self.grid[node_id].m += shape_fn * p_mass

    @ti.kernel
    def vel_p2g(self):
        for i in range(self.particleNum[0]):
            body_id = self.particle[i].bodyID
            goffset = self.body[body_id].goffset
            grid_num = self.body[body_id].grid_num
            grid_size = self.body[body_id].grid_size
            xmin = self.body[body_id].xmin

            p_pos = self.affine_transfer_position(i)
            p_mass = self.particle[i].m
            p_vel = self.particle[i].v
            for j in range(self.offset[i]):
                node_id = self.LnID[i, j]
                shape_fn = self.shape[i, j]
                v_p2g = p_vel
                if ti.static(self.velocity_proj):
                    node_pos = xmin + grid_size * ti.Vector(vectorize_id(node_id - goffset, grid_num))
                    v_p2g += self.gradv[i] @ (node_pos - p_pos)
                self.grid[node_id].v += shape_fn * p_mass * v_p2g
        for grid_id in self.grid:
            if self.grid[grid_id].m > self.val_lim:
                self.grid[grid_id].v /= self.grid[grid_id].m

    @ti.kernel
    def stress_update(self):
        for i in range(self.particleNum[0]):
            gradv = ti.Matrix.zero(ti.f64, config.DIM, config.DIM)
            for j in range(self.offset[i]):
                grid_id = self.LnID[i, j]
                grid_v = self.grid[grid_id].v
                gradv += grid_v.outer_product(self.dshape[i, j])
            if ti.static(config.DIM == 2):
                self.material.update_particle_volume_2d(i, gradv, self.stateVars, self.TIdt)
                self.particle[i].stress = self.material.compute_pk_stress2d(
                    i, self.particle[i].stress, gradv, self.stateVars, self.TIdt
                )
            else:
                self.material.update_particle_volume(i, gradv, self.stateVars, self.TIdt)
                self.particle[i].stress = self.material.compute_pk_stress(
                    i, self.particle[i].stress, gradv, self.stateVars, self.TIdt
                )

    def initial_simulation(self):
        super().initial_simulation()
        self.initial_material()
        self.compute_shapefn()
        self.mass_p2g()
