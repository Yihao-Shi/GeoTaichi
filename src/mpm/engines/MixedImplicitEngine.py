"""Q1--P0 velocity/stress MPM, Daviet (2026), equations (10--15).

Uses the Hencky compliance approximation from Appendix A, also used by
Newton's implicit_mpm (reference revision recorded with the test fixtures).
"""

import math

import numpy as np
import taichi as ti

import src.mpm.config as config
from src.linear_solver.BuildTriplet import BuildTriplet
from src.linear_solver.CoordinateSparseMatrix import CoordinateSparseMatrix
from src.mpm.ParticleScene import ParticleScene
from src.mpm.engines.Engine import Engine
from src.physics_model.constitutive_model.MaterialKernel import tensor_to_db16, db16_to_tensor
from src.physics_model.constitutive_model.finite_strain.DruckerPrager import FiniteStrainDruckerPragerModel
from src.utils.PrefixSum import PrefixSumExecutor
from src.utils.MatrixFunction import symmetric_eigendecomposition_nd
from src.utils.errors import MPMConvergenceError


@ti.data_oriented
class MixedImplicitOperator(ParticleScene):
    def __init__(self, bodies, dirichlet=None, neumann=None, **kwargs):
        self.configuration = "UL"
        if kwargs.get("material", "DruckerPrager") != "DruckerPrager":
            raise ValueError("Mixed MPM currently supports material='DruckerPrager'")
        if kwargs.get("shape_function", "linear") != "linear":
            raise ValueError("Mixed MPM requires Q1 velocities (shape_function='linear')")
        if kwargs.get("is_2DAxisy", False) or kwargs.get("axisymmetric", False):
            raise ValueError("Mixed MPM supports Cartesian 2D plane strain and 3D")
        if kwargs.get("damping", 0) or kwargs.get("alphaPIC", 0):
            raise ValueError("Mixed MPM requires undamped PIC/APIC transfers without FLIP blending")
        if kwargs.get("small_mass_ratio", 0) or (config.DIM == 2 and kwargs.get("plane_strain") is False):
            raise ValueError("Mixed MPM requires full Q1 support and 2D plane strain")
        for name in ("dt", "dx"):
            if not math.isfinite(float(kwargs[name])) or float(kwargs[name]) <= 0:
                raise ValueError(f"Mixed MPM {name} must be finite and positive")
        domain = np.asarray(kwargs["domain"], dtype=float)
        if domain.shape != (config.DIM,) or not np.isfinite(domain).all() or np.any(domain <= 0):
            raise ValueError("Mixed MPM domain must have one finite positive size per dimension")
        gravity = np.asarray(kwargs["gravity"], dtype=float)
        if gravity.shape != (config.DIM,) or not np.isfinite(gravity).all():
            raise ValueError("Mixed MPM gravity must have one finite component per dimension")
        self.material = FiniteStrainDruckerPragerModel().initialize_mixed_from_kwargs(**kwargs)
        self.max_iters = int(kwargs.get("max_iters", 250))
        self.tol = float(kwargs.get("residual", 1e-4))
        if self.max_iters <= 0 or not math.isfinite(self.tol) or self.tol <= 0:
            raise ValueError("Mixed MPM requires positive max_iters and finite positive residual")
        self.assemble_type = kwargs.get("assemble_type", "HashTriplet")
        if self.assemble_type not in ("COO", "HashTriplet"):
            raise ValueError("Mixed MPM assemble_type must be COO or HashTriplet")
        super().__init__(bodies, dirichlet, neumann, **kwargs)
        self.width = 2**config.DIM
        self.neighbors = 3**config.DIM
        self.cell_capacity = min(self.n_particles, self.total_background_grid_num)
        self.cell_count = 0
        self.active_cells = ti.field(ti.i32, shape=())
        self.cell_scan_executor = PrefixSumExecutor(self.total_background_grid_num)
        self.cell_scan = ti.field(ti.i32, shape=self.cell_scan_executor.get_length())
        self.cell_mark = ti.field(ti.i32, shape=self.total_background_grid_num)
        self.particle_cell = ti.field(ti.i32, shape=self.n_particles)
        self.cell_root = ti.field(ti.i32, shape=self.cell_capacity)
        self.cell_body = ti.field(ti.i32, shape=self.cell_capacity)
        self.cell_coord = ti.Vector.field(config.DIM, ti.i32, shape=self.cell_capacity)
        self.cell_volume = ti.field(ti.f64, shape=self.cell_capacity)
        self.cell_strain = ti.Vector.field(6, ti.f64, shape=self.cell_capacity)
        self.cell_rhs = ti.Vector.field(6, ti.f64, shape=self.cell_capacity)
        self.delassus_diagonal = ti.Vector.field(6, ti.f64, shape=self.cell_capacity)
        self.delassus_rotation = ti.Matrix.field(5, 5, ti.f64, shape=self.cell_capacity)
        self.strain_matrix = ti.Matrix.field(6, config.DIM, ti.f64, shape=(self.cell_capacity, self.width))
        self.inverse_mass = ti.Vector.field(config.DIM, ti.f64, shape=self.total_background_grid_num)
        self.free_velocity = ti.Vector.field(config.DIM, ti.f64, shape=self.total_background_grid_num)
        self.F0 = ti.Matrix.field(3, 3, ti.f64, shape=self.n_particles)
        self.elastic_deformation_gradient = ti.Matrix.field(3, 3, ti.f64, shape=self.n_particles)
        self.particle_stress = ti.Matrix.field(3, 3, ti.f64, shape=self.n_particles)
        self.trial_particle = self.particle_dtype.field(shape=self.n_particles)
        self.trial_F = ti.Matrix.field(3, 3, ti.f64, shape=self.n_particles)
        self.trial_elastic_F = ti.Matrix.field(3, 3, ti.f64, shape=self.n_particles)
        if self.velocity_proj:
            self.trial_velocity_gradient = ti.Matrix.field(config.DIM, config.DIM, ti.f64, shape=self.n_particles)
        self.invalid_trial = ti.field(ti.i32, shape=())
        dofs = 6 * self.cell_capacity
        capacity = 36 * self.cell_capacity * self.neighbors
        if self.assemble_type == "COO":
            self.matrix = CoordinateSparseMatrix(capacity, dofs, linear_solver=False)
            self.stress = ti.field(ti.f64, shape=dofs)
            self.product = ti.field(ti.f64, shape=dofs)
        else:
            self.matrix = BuildTriplet(
                dim=3,
                max_pairs_num=capacity // 9,
                max_nonzeros=capacity // 9,
                max_active_nodes=2 * self.cell_capacity,
                symmetric=False,
            )
            self.stress = self.matrix.x
            self.product = self.matrix.Ax
        self.matrix_nnz = 0
        self._initialize_deformation()
        initial = kwargs.get("initial_deformation_gradient")
        if initial is not None:
            initial = np.asarray(initial, dtype=np.float64)
            if initial.shape != (self.n_particles, 3, 3) or not np.isfinite(initial).all():
                raise ValueError("Mixed MPM initial_deformation_gradient must be finite with shape (particles, 3, 3)")
            determinant = np.linalg.det(initial)
            if not np.isfinite(determinant).all() or np.any(determinant <= 0):
                raise ValueError("Mixed MPM initial_deformation_gradient must have finite positive determinants")
            if config.DIM == 2 and (
                not np.allclose(initial[:, 2, :], [0, 0, 1], atol=1e-12, rtol=0)
                or not np.allclose(initial[:, :2, 2], 0, atol=1e-12, rtol=0)
            ):
                raise ValueError("Mixed MPM 2D initial_deformation_gradient must preserve plane strain")
            self.F0.from_numpy(np.ascontiguousarray(initial))
            self.elastic_deformation_gradient.from_numpy(np.ascontiguousarray(initial))

    @ti.kernel
    def _initialize_deformation(self):
        for p in self.F0:
            self.F0[p] = ti.Matrix.identity(ti.f64, 3)
            self.elastic_deformation_gradient[p] = ti.Matrix.identity(ti.f64, 3)

    @ti.func
    def _linear_node(self, coord, body_id):
        node = coord[0] + coord[1] * self.body[body_id].grid_num[0]
        if ti.static(config.DIM == 3):
            node += coord[2] * self.body[body_id].grid_num[0] * self.body[body_id].grid_num[1]
        return node + self.body[body_id].goffset

    @ti.kernel
    def _mark_cells(self):
        self.cell_scan.fill(0)
        self.cell_mark.fill(0)
        for p in range(self.n_particles):
            body_id = self.particle[p].bodyID
            coord = ti.cast(
                ti.floor((self.particle[p].x - self.body[body_id].xmin) / self.body[body_id].grid_size), ti.i32
            )
            root = self._linear_node(coord, body_id)
            self.particle_cell[p] = root
            ti.atomic_max(self.cell_mark[root], 1)
            ti.atomic_max(self.cell_scan[root], 1)

    @ti.kernel
    def _map_cells(self):
        for root in self.cell_mark:
            if self.cell_mark[root]:
                self.cell_root[self.cell_scan[root] - 1] = root
        for p in range(self.n_particles):
            self.particle_cell[p] = self.cell_scan[self.particle_cell[p]] - 1
        for c in range(self.active_cells[None]):
            root = self.cell_root[c]
            for body_id in range(self.n_body):
                local = root - self.body[body_id].goffset
                count = 1
                for d in ti.static(range(config.DIM)):
                    count *= self.body[body_id].grid_num[d]
                if 0 <= local < count:
                    self.cell_body[c] = body_id
                    coord = ti.Vector.zero(ti.i32, config.DIM)
                    for d in ti.static(range(config.DIM)):
                        coord[d] = local % self.body[body_id].grid_num[d]
                        local //= self.body[body_id].grid_num[d]
                    self.cell_coord[c] = coord

    @ti.kernel
    def _transfer_to_grid(self):
        for p in range(self.n_particles):
            for j in range(self.offset[p]):
                node = self.LnID[p, j]
                mass = self.particle[p].m * self.shape[p, j]
                self.grid[node].m += mass
                velocity = self.particle[p].v
                if ti.static(self.velocity_proj):
                    body_id = self.particle[p].bodyID
                    coord = self.cell_coord[self.particle_cell[p]] + self.stencil_offset_from_flat(j, 2)
                    position = self.body[body_id].xmin + self.body[body_id].grid_size * coord
                    velocity += self.gradv[p] @ (position - self.particle[p].x)
                self.grid[node].v += mass * velocity

    @ti.kernel
    def _prepare_free_velocity(self):
        for node in self.grid:
            velocity = ti.Vector.zero(ti.f64, config.DIM)
            inverse = ti.Vector.zero(ti.f64, config.DIM)
            if self.grid[node].m > self.val_lim:
                velocity = self.grid[node].v / self.grid[node].m + self.TIdt[None] * ti.Vector(self.gravity)
                inverse = ti.Vector([1.0 / self.grid[node].m for d in ti.static(range(config.DIM))])
                for d in ti.static(range(config.DIM)):
                    if ti.static(self.dirichlet.num > 0):
                        if self.dirichlet.node[config.DIM * node + d]:
                            velocity[d] = self.dirichlet.value[config.DIM * node + d]
                            inverse[d] = 0.0
            self.free_velocity[node] = velocity
            self.inverse_mass[node] = inverse
        if ti.static(self.neumann.num > 0):
            for j in range(self.neumann.num):
                dof = self.neumann.node[j]
                node, component = dof // config.DIM, dof % config.DIM
                self.free_velocity[node][component] += (
                    self.TIdt[None] * self.inverse_mass[node][component] * self.neumann.value[j]
                )

    @ti.kernel
    def traction_p2g(self):
        for j in range(self.tractionNum[0]):
            p = self.traction[j].particleID
            force = self.particle_traction_force(j)
            for local in range(self.offset[p]):
                node = self.LnID[p, local]
                self.free_velocity[node] += self.TIdt[None] * self.inverse_mass[node] * self.shape[p, local] * force

    @ti.kernel
    def _integrate_cells(self):
        for p in range(self.n_particles):
            c = self.particle_cell[p]
            volume = self.particle[p].vol0
            u, singular, v = ti.svd(self.elastic_deformation_gradient[p], ti.f64)
            logarithm = ti.Matrix.zero(ti.f64, 3, 3)
            for d in ti.static(range(3)):
                logarithm[d, d] = ti.log(singular[d, d])
            strain = tensor_to_db16(u @ logarithm @ u.transpose())
            self.cell_volume[c] += volume
            self.cell_strain[c] += volume * strain
            for j in range(self.offset[p]):
                grad = self.dshape[p, j]
                for component in ti.static(range(config.DIM)):
                    tensor = ti.Matrix.zero(ti.f64, 3, 3)
                    for d in ti.static(range(config.DIM)):
                        tensor[component, d] += 0.5 * grad[d]
                        tensor[d, component] += 0.5 * grad[d]
                    vector = tensor_to_db16(tensor)
                    for k in range(6):
                        self.strain_matrix[c, j][k, component] += 2 * volume * vector[k]

    @ti.kernel
    def _assemble_delassus(self):
        for c in range(self.active_cells[None]):
            body_id = self.cell_body[c]
            coord = self.cell_coord[c]
            rhs = 2 * self.cell_strain[c]
            for i in range(self.width):
                node = self._linear_node(coord + self.stencil_offset_from_flat(i, 2), body_id)
                rhs += self.TIdt[None] * self.strain_matrix[c, i] @ self.free_velocity[node]
            self.cell_rhs[c] = rhs
            diagonal = ti.Matrix.zero(ti.f64, 6, 6)
            for neighbor in range(self.neighbors):
                other_coord = coord + self.stencil_offset_from_flat(neighbor, 3) - 1
                valid = 1
                for d in ti.static(range(config.DIM)):
                    if other_coord[d] < 0 or other_coord[d] >= self.body[body_id].grid_num[d] - 1:
                        valid = 0
                if valid:
                    root = self._linear_node(other_coord, body_id)
                    if self.cell_mark[root]:
                        other = self.cell_scan[root] - 1
                        block = ti.Matrix.zero(ti.f64, 6, 6)
                        for i in range(self.width):
                            local_coord = coord + self.stencil_offset_from_flat(i, 2) - other_coord
                            shared = 1
                            for d in ti.static(range(config.DIM)):
                                if local_coord[d] < 0 or local_coord[d] > 1:
                                    shared = 0
                            if shared:
                                j = 0
                                for d in ti.static(range(config.DIM)):
                                    j = 2 * j + local_coord[d]
                                node = self._linear_node(coord + self.stencil_offset_from_flat(i, 2), body_id)
                                for k, l in ti.ndrange(6, 6):
                                    for d in ti.static(range(config.DIM)):
                                        block[k, l] += (
                                            self.TIdt[None] ** 2
                                            * self.strain_matrix[c, i][k, d]
                                            * self.inverse_mass[node][d]
                                            * self.strain_matrix[other, j][l, d]
                                        )
                        if other == c:
                            for k in range(6):
                                compliance = self.material.shear_compliance
                                if k == 0:
                                    compliance = self.material.normal_compliance
                                block[k, k] += 2 * self.cell_volume[c] * compliance
                            diagonal = block
                        if ti.static(self.assemble_type == "COO"):
                            for k, l in ti.ndrange(6, 6):
                                row, col = 6 * c + k, 6 * other + l
                                slot = (c * self.neighbors + neighbor) * 36 + k * 6 + l
                                self.matrix.rows[slot] = row
                                self.matrix.cols[slot] = col
                                self.matrix.data[slot] = block[k, l]
                        else:
                            for block_i, block_j in ti.ndrange(2, 2):
                                small_block = ti.Matrix.zero(ti.f64, 3, 3)
                                for k, l in ti.static(ti.ndrange(3, 3)):
                                    small_block[k, l] = block[3 * block_i + k, 3 * block_j + l]
                                self.matrix.add_block_entry(2 * c + block_i, 2 * other + block_j, small_block)
            dx = self.body[body_id].grid_size
            # Newton's scale-based proximal shift changes the metric, not W.
            regularization = 0.01 * self.TIdt[None] ** 2 * dx ** (config.DIM - 2) / self.material.density
            diagonal += regularization * ti.Matrix.identity(ti.f64, 6)
            deviatoric = ti.Matrix.zero(ti.f64, 5, 5)
            for k, l in ti.ndrange(5, 5):
                deviatoric[k, l] = diagonal[k + 1, l + 1]
            eigenvalues, rotation = symmetric_eigendecomposition_nd(deviatoric)
            coupling = rotation.transpose() @ ti.Vector([diagonal[k, 0] for k in ti.static(range(1, 6))])
            rho_squared = 0.0
            for k in ti.static(range(5)):
                rho_squared += coupling[k] ** 2 / eigenvalues[k]
            scale = 1 + ti.sqrt(rho_squared / diagonal[0, 0])
            self.delassus_diagonal[c][0] = scale * diagonal[0, 0]
            for k in ti.static(range(5)):
                self.delassus_diagonal[c][k + 1] = scale * eigenvalues[k]
            self.delassus_rotation[c] = rotation

    def prepare_system(self):
        self.compute_shapefn()
        self._mark_cells()
        self.cell_scan_executor.run(self.cell_scan)
        self.cell_count = int(self.cell_scan[self.cell_scan.shape[0] - 1])
        self.active_cells[None] = self.cell_count
        self._map_cells()
        self.grid.m.fill(0)
        self.grid.v.fill(0)
        self._transfer_to_grid()
        self._prepare_free_velocity()
        if self.compute_traction:
            self.traction_p2g()
        self.cell_volume.fill(0)
        self.cell_strain.fill(0)
        self.strain_matrix.fill(0)
        self.stress.fill(0)
        if self.assemble_type == "COO":
            self.matrix.reset()
        else:
            self.matrix.reset_system()
        self._integrate_cells()
        self._assemble_delassus()
        if self.assemble_type == "COO":
            self.matrix.linear_operator.update_active_dofs(6 * self.cell_count)
            self.matrix.linear_operator.update_nnz(36 * self.cell_count * self.neighbors)
        else:
            self.matrix.finalize_taichi_assembly()
            self.matrix_nnz = int(self.matrix.non_diag.element_pair_num[0])

    def multiply_stress(self):
        if self.assemble_type == "COO":
            self.matrix.linear_operator.matvec(self.stress, self.product)
        else:
            self.matrix.matvec(2 * self.cell_count, self.matrix_nnz, self.stress, self.product)

    @ti.kernel
    def _stress_iteration(self, color: ti.i32, update: ti.i32) -> ti.f64:
        error = 0.0
        for c in range(self.active_cells[None]):
            cell_color = 0
            for d in ti.static(range(config.DIM)):
                cell_color += (self.cell_coord[c][d] % 2) * (2 ** (config.DIM - 1 - d))
            if cell_color == color or color < 0:
                old, residual = ti.Vector.zero(ti.f64, 6), self.cell_rhs[c]
                for k in ti.static(range(6)):
                    if ti.static(self.assemble_type == "COO"):
                        old[k] = self.stress[6 * c + k]
                        residual[k] += self.product[6 * c + k]
                    else:
                        old[k] = self.stress[2 * c + k // 3][k % 3]
                        residual[k] += self.product[2 * c + k // 3][k % 3]
                diagonal = self.delassus_diagonal[c]
                if diagonal.min() > 0 and diagonal.max() < ti.math.inf:
                    rotation = self.delassus_rotation[c]
                    old_local, residual_local = old, residual
                    old_deviator = rotation.transpose() @ ti.Vector([old[k] for k in ti.static(range(1, 6))])
                    residual_deviator = rotation.transpose() @ ti.Vector([residual[k] for k in ti.static(range(1, 6))])
                    for k in ti.static(range(5)):
                        old_local[k + 1] = old_deviator[k]
                        residual_local[k + 1] = residual_deviator[k]
                    result_local = self.material.integrate_mixed_stress(diagonal, residual_local - diagonal * old_local)
                    result = result_local
                    deviator = rotation @ ti.Vector([result_local[k] for k in ti.static(range(1, 6))])
                    for k in ti.static(range(5)):
                        result[k + 1] = deviator[k]
                    dx = self.body[self.cell_body[c]].grid_size
                    local_error = ((result_local - old_local) * diagonal).norm() / dx**config.DIM
                    if not (0 <= local_error and local_error < ti.math.inf):
                        local_error = ti.math.inf
                    ti.atomic_max(error, local_error)
                    if update:
                        for k in ti.static(range(6)):
                            if ti.static(self.assemble_type == "COO"):
                                self.stress[6 * c + k] = result[k]
                            else:
                                self.stress[2 * c + k // 3][k % 3] = result[k]
                else:
                    ti.atomic_max(error, ti.math.inf)
        return error

    @ti.func
    def _cell_stress(self, c):
        stress = ti.Vector.zero(ti.f64, 6)
        for k in ti.static(range(6)):
            if ti.static(self.assemble_type == "COO"):
                stress[k] = self.stress[6 * c + k]
            else:
                stress[k] = self.stress[2 * c + k // 3][k % 3]
        return stress

    @ti.kernel
    def _recover_velocity(self):
        for node in self.grid:
            self.grid[node].v = self.free_velocity[node]
        for c in range(self.active_cells[None]):
            stress = self._cell_stress(c)
            for j in range(self.width):
                node = self._linear_node(self.cell_coord[c] + self.stencil_offset_from_flat(j, 2), self.cell_body[c])
                force = self.strain_matrix[c, j].transpose() @ stress
                self.grid[node].v += self.TIdt[None] * self.inverse_mass[node] * force

    @ti.kernel
    def _prepare_trial(self):
        self.invalid_trial[None] = 0
        for p in range(self.n_particles):
            velocity = ti.Vector.zero(ti.f64, config.DIM)
            gradient = ti.Matrix.zero(ti.f64, 3, 3)
            for j in range(self.offset[p]):
                node = self.LnID[p, j]
                velocity += self.shape[p, j] * self.grid[node].v
                for k, l in ti.static(ti.ndrange(config.DIM, config.DIM)):
                    gradient[k, l] += self.grid[node].v[k] * self.dshape[p, j][l]
            c = self.particle_cell[p]
            elastic_delta = -self.material.compliance(self._cell_stress(c)) - self.cell_strain[c] / self.cell_volume[c]
            elastic = (
                ti.Matrix.identity(ti.f64, 3)
                + db16_to_tensor(elastic_delta)
                + 0.5 * self.TIdt[None] * (gradient - gradient.transpose())
            ) @ self.elastic_deformation_gradient[p]
            if ti.static(math.isinf(self.material.young)):
                elastic = ti.Matrix.identity(ti.f64, 3)
            deformation = (ti.Matrix.identity(ti.f64, 3) + self.TIdt[None] * gradient) @ self.F0[p]
            position = self.particle[p].x + self.TIdt[None] * velocity
            self.trial_particle[p] = self.particle[p]
            self.trial_particle[p].x = position
            self.trial_particle[p].v = velocity
            self.trial_particle[p].a = (velocity - self.particle[p].v) / self.TIdt[None]
            self.trial_F[p] = deformation
            self.trial_elastic_F[p] = elastic
            if ti.static(self.velocity_proj):
                for k, l in ti.static(ti.ndrange(config.DIM, config.DIM)):
                    self.trial_velocity_gradient[p][k, l] = gradient[k, l]
            body_id = self.particle[p].bodyID
            valid = 1
            for d in ti.static(range(config.DIM)):
                upper = self.body[body_id].xmin[d] + (self.body[body_id].grid_num[d] - 1) * self.body[body_id].grid_size
                if not (self.body[body_id].xmin[d] <= position[d] and position[d] < upper):
                    valid = 0
            for k, l in ti.ndrange(3, 3):
                if not (
                    -ti.math.inf < elastic[k, l]
                    and elastic[k, l] < ti.math.inf
                    and -ti.math.inf < deformation[k, l]
                    and deformation[k, l] < ti.math.inf
                ):
                    valid = 0
            if not (0 < elastic.determinant() < ti.math.inf and 0 < deformation.determinant() < ti.math.inf):
                valid = 0
            if not valid:
                ti.atomic_max(self.invalid_trial[None], p + 1)

    @ti.kernel
    def _commit_trial(self):
        for p in range(self.n_particles):
            self.particle[p] = self.trial_particle[p]
            self.F0[p] = self.trial_F[p]
            self.elastic_deformation_gradient[p] = self.trial_elastic_F[p]
            if ti.static(self.velocity_proj):
                self.gradv[p] = self.trial_velocity_gradient[p]
            self.particle_stress[p] = -db16_to_tensor(self._cell_stress(self.particle_cell[p]))

    def substep(self, verbose=True):
        self.prepare_system()
        residual = math.inf
        for iteration in range(self.max_iters + 1):
            self.multiply_stress()
            residual = float(self._stress_iteration(-1, 0))
            if residual <= self.tol:
                break
            if iteration == self.max_iters:
                raise MPMConvergenceError(
                    f"Mixed MPM flow rule did not converge: residual={residual:.6e}, iterations={iteration}"
                )
            for color in range(self.width):
                self.multiply_stress()
                self._stress_iteration(color, 1)
        self._recover_velocity()
        self._prepare_trial()
        if int(self.invalid_trial[None]):
            raise MPMConvergenceError(
                "Mixed MPM trial has invalid geometry, nonfinite state, or leaves the background grid"
            )
        self._commit_trial()
        return {"iterations": iteration, "residual": residual, "assemble_type": self.assemble_type}

    def calculate_von_mises(self):
        stress = self.particle_stress.to_numpy()
        dev = stress - np.trace(stress, axis1=1, axis2=2)[:, None, None] * np.eye(3) / 3
        return np.ascontiguousarray(np.sqrt(1.5 * np.sum(dev * dev, axis=(1, 2))))


class MixedImplicitEngine(Engine):
    def choose_engine(self, sims):
        self.compute = self.integrate_particles

    def pre_calculation(self, sims, scene, neighbor=None):
        scene.initial_simulation()

    def integrate_particles(self, sims, scene, neighbor=None):
        return scene.substep(self.verbose)
