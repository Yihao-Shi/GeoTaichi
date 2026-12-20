from src.mpm.elements.Utilities import adaptive_list_count
import taichi as ti
from src.physics_model.constitutive_model.infinitesimal_strain.MaterialKernel import (
    equivalent_deviatoric_strain,
    equivalent_deviatoric_stress,
)
from src.utils.constants import THRESHOLD
from src.utils.ScalarFunction import linearize, vectorize_id
from src.utils.TypeDefinition import vec2f, vec2i


@ti.kernel
def initialize_adaptive_particle_size_2d(
    particle_num: int,
    characteristic_mode: int,
    coarse_grid_size: vec2f,
    psize: ti.types.ndarray(),
    particle_size: ti.template(),
    cal_length: ti.template(),
):
    for np in range(particle_num):
        particle_size[np] = vec2f(psize[np, 0], psize[np, 1])
        cal_length[np] = vec2f(0.0, 0.0)
        if characteristic_mode == 1:
            cal_length[np] = particle_size[np]
        elif characteristic_mode == 2:
            cal_length[np] = 0.5 * coarse_grid_size
        elif characteristic_mode == 3:
            cal_length[np] = coarse_grid_size


@ti.func
def adaptive_bspline_boundary_type_2d(node_index: int, node_count: int):
    boundary_type = min(2, node_index) - min(node_count - 1 - node_index, 2)
    if boundary_type < 0:
        boundary_type += 3
    elif boundary_type > 0:
        boundary_type += 2
    return boundary_type


@ti.func
def scaled_penalty_relaxation_2d(
    penalty_cap: float,
    penalty_beta: float,
    penalty_young: float,
    penalty_length: float,
    reference_volume: float,
    dt: ti.template(),
    inverse_effective_mass: float,
):
    relaxation = penalty_cap
    if penalty_beta > THRESHOLD and penalty_young > THRESHOLD and penalty_length > THRESHOLD:
        stiffness = penalty_beta * penalty_young * ti.sqrt(ti.max(reference_volume, THRESHOLD)) / penalty_length
        scaled = stiffness * dt[None] * dt[None] * inverse_effective_mass
        relaxation = scaled / (1.0 + scaled)
        relaxation = ti.min(relaxation, penalty_cap)
    return ti.min(ti.max(relaxation, 0.0), 1.0)


@ti.func
def append_or_accumulate_adaptive_support_node_2d(
    row_start: int,
    active_id: int,
    row_end: int,
    compact_id: int,
    shape_value: float,
    dshape_value: vec2f,
    support_overflow: ti.template(),
    ln_id: ti.template(),
    shape_fn: ti.template(),
    dshape_fn: ti.template(),
):
    found = 0
    for slot in range(row_start, active_id):
        if found == 0 and ln_id[slot] == compact_id:
            shape_fn[slot] += shape_value
            dshape_fn[slot] += dshape_value
            found = 1

    if found == 0:
        if compact_id >= 0 and active_id < row_end:
            ln_id[active_id] = compact_id
            shape_fn[active_id] = shape_value
            dshape_fn[active_id] = dshape_value
            active_id += 1
        else:
            support_overflow[None] = 1
    return active_id


@ti.func
def append_or_accumulate_adaptive_support_node_bbar_2d(
    row_start: int,
    active_id: int,
    row_end: int,
    compact_id: int,
    shape_value: float,
    dshape_value: vec2f,
    dshape_center_value: vec2f,
    support_overflow: ti.template(),
    ln_id: ti.template(),
    shape_fn: ti.template(),
    dshape_fn: ti.template(),
    dshape_fnc: ti.template(),
):
    found = 0
    for slot in range(row_start, active_id):
        if found == 0 and ln_id[slot] == compact_id:
            shape_fn[slot] += shape_value
            dshape_fn[slot] += dshape_value
            dshape_fnc[slot] += dshape_center_value
            found = 1

    if found == 0:
        if compact_id >= 0 and active_id < row_end:
            ln_id[active_id] = compact_id
            shape_fn[active_id] = shape_value
            dshape_fn[active_id] = dshape_value
            dshape_fnc[active_id] = dshape_center_value
            active_id += 1
        else:
            support_overflow[None] = 1
    return active_id


@ti.func
def append_projected_hanging_node_2d(
    active_id: int,
    row_start: int,
    row_end: int,
    compact_id: int,
    shape_value: float,
    dshape_value: vec2f,
    strong_hanging: int,
    hanging_lookup: ti.template(),
    hanging_master_id: ti.template(),
    hanging_master_weight: ti.template(),
    support_overflow: ti.template(),
    ln_id: ti.template(),
    shape_fn: ti.template(),
    dshape_fn: ti.template(),
):
    if strong_hanging == 1:
        constraint_id = hanging_lookup[compact_id]
        if constraint_id >= 0:
            for master in ti.static(range(4)):
                weight = hanging_master_weight[constraint_id][master]
                if weight > THRESHOLD:
                    active_id = append_or_accumulate_adaptive_support_node_2d(
                        row_start,
                        active_id,
                        row_end,
                        hanging_master_id[constraint_id][master],
                        weight * shape_value,
                        weight * dshape_value,
                        support_overflow,
                        ln_id,
                        shape_fn,
                        dshape_fn,
                    )
        else:
            active_id = append_or_accumulate_adaptive_support_node_2d(
                row_start,
                active_id,
                row_end,
                compact_id,
                shape_value,
                dshape_value,
                support_overflow,
                ln_id,
                shape_fn,
                dshape_fn,
            )
    else:
        ln_id[active_id] = compact_id
        shape_fn[active_id] = shape_value
        dshape_fn[active_id] = dshape_value
        active_id += 1
    return active_id


@ti.func
def append_projected_hanging_node_bbar_2d(
    active_id: int,
    row_start: int,
    row_end: int,
    compact_id: int,
    shape_value: float,
    dshape_value: vec2f,
    dshape_center_value: vec2f,
    strong_hanging: int,
    hanging_lookup: ti.template(),
    hanging_master_id: ti.template(),
    hanging_master_weight: ti.template(),
    support_overflow: ti.template(),
    ln_id: ti.template(),
    shape_fn: ti.template(),
    dshape_fn: ti.template(),
    dshape_fnc: ti.template(),
):
    if strong_hanging == 1:
        constraint_id = hanging_lookup[compact_id]
        if constraint_id >= 0:
            for master in ti.static(range(4)):
                weight = hanging_master_weight[constraint_id][master]
                if weight > THRESHOLD:
                    active_id = append_or_accumulate_adaptive_support_node_bbar_2d(
                        row_start,
                        active_id,
                        row_end,
                        hanging_master_id[constraint_id][master],
                        weight * shape_value,
                        weight * dshape_value,
                        weight * dshape_center_value,
                        support_overflow,
                        ln_id,
                        shape_fn,
                        dshape_fn,
                        dshape_fnc,
                    )
        else:
            active_id = append_or_accumulate_adaptive_support_node_bbar_2d(
                row_start,
                active_id,
                row_end,
                compact_id,
                shape_value,
                dshape_value,
                dshape_center_value,
                support_overflow,
                ln_id,
                shape_fn,
                dshape_fn,
                dshape_fnc,
            )
    else:
        ln_id[active_id] = compact_id
        shape_fn[active_id] = shape_value
        dshape_fn[active_id] = dshape_value
        dshape_fnc[active_id] = dshape_center_value
        active_id += 1
    return active_id


@ti.kernel
def adaptive_global_update_2d(
    total_nodes: int,
    influenced_node: int,
    shape_mode: int,
    strong_hanging: int,
    refinement_ratio: int,
    max_refinement_level: int,
    finest_ratio: int,
    coarse_grid_size: vec2f,
    coarse_igrid_size: vec2f,
    coarse_cnum: ti.types.vector(2, int),
    fine_grid_size: vec2f,
    fine_igrid_size: vec2f,
    fine_gnum: ti.types.vector(2, int),
    particle_num: int,
    particle: ti.template(),
    cal_length: ti.template(),
    refined_cell: ti.template(),
    particle_level: ti.template(),
    logical_to_compact: ti.template(),
    hanging_lookup: ti.template(),
    hanging_master_id: ti.template(),
    hanging_master_weight: ti.template(),
    support_overflow: ti.template(),
    node_size: ti.template(),
    ln_id: ti.template(),
    shape_fn: ti.template(),
    dshape_fn: ti.template(),
    shape_function_r: ti.template(),
    shape_function_z: ti.template(),
    grad_shape_function_r: ti.template(),
    grad_shape_function_z: ti.template(),
    bspline_boundary: ti.template(),
):
    for np in range(particle_num):
        position = particle[np].x
        coarse_cell = ti.floor(position * coarse_igrid_size, int)
        coarse_cell = ti.min(ti.max(coarse_cell, 0), coarse_cnum - 1)
        coarse_cell_id = linearize(coarse_cell, coarse_cnum)
        level = int(refined_cell[coarse_cell_id])
        level = ti.min(level, max_refinement_level)
        particle_level[np] = ti.cast(level, ti.u8)

        element_size = coarse_grid_size
        ielement_size = coarse_igrid_size
        level_gnum = coarse_cnum + 1
        level_divisions = 1
        if level == 1:
            level_divisions = refinement_ratio
        elif level >= 2:
            level_divisions = refinement_ratio * refinement_ratio
        element_size = coarse_grid_size / float(level_divisions)
        ielement_size = coarse_igrid_size * float(level_divisions)
        level_gnum = coarse_cnum * level_divisions + 1
        node_stride = finest_ratio // level_divisions

        psize = cal_length[np]
        support_shift = psize
        if shape_mode == 1:
            support_shift = 0.5 * element_size
        elif shape_mode == 2:
            support_shift = element_size
        base_bound = ti.floor((position - support_shift) * ielement_size, int)
        row_start = np * total_nodes
        row_end = (np + 1) * total_nodes
        active_id = row_start
        for j in range(base_bound[1], base_bound[1] + influenced_node):
            for i in range(base_bound[0], base_bound[0] + influenced_node):
                level_node = vec2i(i, j)
                fine_node = level_node * node_stride
                if all(fine_node >= 0) and all(fine_node < fine_gnum):
                    node_coords = level_node * element_size
                    shape_parameter = psize
                    if shape_mode > 0:
                        shape_parameter = vec2f(
                            adaptive_bspline_boundary_type_2d(level_node[0], level_gnum[0]),
                            adaptive_bspline_boundary_type_2d(level_node[1], level_gnum[1]),
                        )
                        if ti.static(bspline_boundary != None):
                            shape_parameter = bspline_boundary.types(
                                node_coords, ielement_size, shape_parameter, int(particle[np].bodyID)
                            )
                    shapen0 = shape_function_r(
                        position[0],
                        node_coords[0],
                        ielement_size[0],
                        shape_parameter[0],
                    )
                    shapen1 = shape_function_z(
                        position[1],
                        node_coords[1],
                        ielement_size[1],
                        shape_parameter[1],
                    )
                    shapeval = shapen0 * shapen1
                    dshapen0 = grad_shape_function_r(
                        position[0],
                        node_coords[0],
                        ielement_size[0],
                        shape_parameter[0],
                    )
                    dshapen1 = grad_shape_function_z(
                        position[1],
                        node_coords[1],
                        ielement_size[1],
                        shape_parameter[1],
                    )
                    if (
                        shapeval > THRESHOLD
                        or vec2f(dshapen0 * shapen1, shapen0 * dshapen1).norm_sqr() > THRESHOLD * THRESHOLD
                    ):
                        logical_id = linearize(fine_node, fine_gnum)
                        compact_id = logical_to_compact[logical_id]
                        assert compact_id >= 0, "AdaptiveGrid node map is incomplete"
                        active_id = append_projected_hanging_node_2d(
                            active_id,
                            row_start,
                            row_end,
                            compact_id,
                            shapeval,
                            vec2f(
                                dshapen0 * shapen1,
                                shapen0 * dshapen1,
                            ),
                            strong_hanging,
                            hanging_lookup,
                            hanging_master_id,
                            hanging_master_weight,
                            support_overflow,
                            ln_id,
                            shape_fn,
                            dshape_fn,
                        )
        node_size[np] = ti.cast(active_id - row_start, ti.u8)


@ti.kernel
def adaptive_global_update_bbar_2d(
    total_nodes: int,
    influenced_node: int,
    strong_hanging: int,
    refinement_ratio: int,
    max_refinement_level: int,
    finest_ratio: int,
    coarse_grid_size: vec2f,
    coarse_igrid_size: vec2f,
    coarse_cnum: ti.types.vector(2, int),
    fine_gnum: ti.types.vector(2, int),
    particle_num: int,
    particle: ti.template(),
    cal_length: ti.template(),
    refined_cell: ti.template(),
    particle_level: ti.template(),
    logical_to_compact: ti.template(),
    hanging_lookup: ti.template(),
    hanging_master_id: ti.template(),
    hanging_master_weight: ti.template(),
    support_overflow: ti.template(),
    node_size: ti.template(),
    ln_id: ti.template(),
    shape_fn: ti.template(),
    dshape_fn: ti.template(),
    dshape_fnc: ti.template(),
    shape_function: ti.template(),
    grad_shape_function: ti.template(),
    shape_function_center: ti.template(),
):
    for np in range(particle_num):
        position = particle[np].x
        coarse_cell = ti.floor(position * coarse_igrid_size, int)
        coarse_cell = ti.min(ti.max(coarse_cell, 0), coarse_cnum - 1)
        coarse_cell_id = linearize(coarse_cell, coarse_cnum)
        level = int(refined_cell[coarse_cell_id])
        level = ti.min(level, max_refinement_level)
        particle_level[np] = ti.cast(level, ti.u8)

        level_divisions = 1
        if level == 1:
            level_divisions = refinement_ratio
        elif level >= 2:
            level_divisions = refinement_ratio * refinement_ratio
        element_size = coarse_grid_size / float(level_divisions)
        ielement_size = coarse_igrid_size * float(level_divisions)
        level_gnum = coarse_cnum * level_divisions + 1
        node_stride = finest_ratio // level_divisions

        psize = cal_length[np]
        base_bound = ti.floor((position - psize) * ielement_size, int)
        row_start = np * total_nodes
        row_end = (np + 1) * total_nodes
        active_id = row_start
        for j in range(base_bound[1], base_bound[1] + influenced_node):
            for i in range(base_bound[0], base_bound[0] + influenced_node):
                level_node = vec2i(i, j)
                fine_node = level_node * node_stride
                if all(level_node >= 0) and all(level_node < level_gnum) and all(fine_node < fine_gnum):
                    node_coords = level_node * element_size
                    shapen0 = shape_function(
                        position[0],
                        node_coords[0],
                        ielement_size[0],
                        psize[0],
                    )
                    shapen1 = shape_function(
                        position[1],
                        node_coords[1],
                        ielement_size[1],
                        psize[1],
                    )
                    shapeval = shapen0 * shapen1
                    if shapeval > THRESHOLD:
                        logical_id = linearize(fine_node, fine_gnum)
                        compact_id = logical_to_compact[logical_id]
                        assert compact_id >= 0, "AdaptiveGrid node map is incomplete"
                        dshapen0 = grad_shape_function(
                            position[0],
                            node_coords[0],
                            ielement_size[0],
                            psize[0],
                        )
                        dshapen1 = grad_shape_function(
                            position[1],
                            node_coords[1],
                            ielement_size[1],
                            psize[1],
                        )
                        shapenc0 = shape_function_center(
                            position[0],
                            node_coords[0],
                            ielement_size[0],
                            psize[0],
                        )
                        shapenc1 = shape_function_center(
                            position[1],
                            node_coords[1],
                            ielement_size[1],
                            psize[1],
                        )
                        active_id = append_projected_hanging_node_bbar_2d(
                            active_id,
                            row_start,
                            row_end,
                            compact_id,
                            shapeval,
                            vec2f(dshapen0 * shapen1, shapen0 * dshapen1),
                            vec2f(dshapen0 * shapenc1, shapenc0 * dshapen1),
                            strong_hanging,
                            hanging_lookup,
                            hanging_master_id,
                            hanging_master_weight,
                            support_overflow,
                            ln_id,
                            shape_fn,
                            dshape_fn,
                            dshape_fnc,
                        )
        node_size[np] = ti.cast(active_id - row_start, ti.u8)


@ti.kernel
def adaptive_coarse_global_update_2d(
    total_nodes: int,
    influenced_node: int,
    shape_mode: int,
    coarse_grid_size: vec2f,
    coarse_igrid_size: vec2f,
    coarse_gnum: ti.types.vector(2, int),
    particle_num: int,
    particle: ti.template(),
    cal_length: ti.template(),
    particle_level: ti.template(),
    node_size: ti.template(),
    ln_id: ti.template(),
    shape_fn: ti.template(),
    dshape_fn: ti.template(),
    shape_function_r: ti.template(),
    shape_function_z: ti.template(),
    grad_shape_function_r: ti.template(),
    grad_shape_function_z: ti.template(),
    bspline_boundary: ti.template(),
):
    for np in range(particle_num):
        position = particle[np].x
        particle_level[np] = ti.u8(0)
        psize = cal_length[np]
        support_shift = psize
        if shape_mode == 1:
            support_shift = 0.5 * coarse_grid_size
        elif shape_mode == 2:
            support_shift = coarse_grid_size
        base_bound = ti.floor((position - support_shift) * coarse_igrid_size, int)
        active_id = np * total_nodes
        for j in range(base_bound[1], base_bound[1] + influenced_node):
            for i in range(base_bound[0], base_bound[0] + influenced_node):
                node_index = vec2i(i, j)
                if all(node_index >= 0) and all(node_index < coarse_gnum):
                    node_coords = node_index * coarse_grid_size
                    shape_parameter = psize
                    if shape_mode > 0:
                        shape_parameter = vec2f(
                            adaptive_bspline_boundary_type_2d(node_index[0], coarse_gnum[0]),
                            adaptive_bspline_boundary_type_2d(node_index[1], coarse_gnum[1]),
                        )
                        if ti.static(bspline_boundary != None):
                            shape_parameter = bspline_boundary.types(
                                node_coords, coarse_igrid_size, shape_parameter, int(particle[np].bodyID)
                            )
                    shapen0 = shape_function_r(
                        position[0],
                        node_coords[0],
                        coarse_igrid_size[0],
                        shape_parameter[0],
                    )
                    shapen1 = shape_function_z(
                        position[1],
                        node_coords[1],
                        coarse_igrid_size[1],
                        shape_parameter[1],
                    )
                    shapeval = shapen0 * shapen1
                    dshapen0 = grad_shape_function_r(
                        position[0],
                        node_coords[0],
                        coarse_igrid_size[0],
                        shape_parameter[0],
                    )
                    dshapen1 = grad_shape_function_z(
                        position[1],
                        node_coords[1],
                        coarse_igrid_size[1],
                        shape_parameter[1],
                    )
                    if (
                        shapeval > THRESHOLD
                        or vec2f(dshapen0 * shapen1, shapen0 * dshapen1).norm_sqr() > THRESHOLD * THRESHOLD
                    ):
                        ln_id[active_id] = linearize(node_index, coarse_gnum)
                        shape_fn[active_id] = shapeval
                        dshape_fn[active_id] = vec2f(
                            dshapen0 * shapen1,
                            shapen0 * dshapen1,
                        )
                        active_id += 1
        assert active_id - np * total_nodes <= total_nodes
        node_size[np] = ti.cast(active_id - np * total_nodes, ti.u8)


@ti.kernel
def adaptive_coarse_global_update_bbar_2d(
    total_nodes: int,
    influenced_node: int,
    coarse_grid_size: vec2f,
    coarse_igrid_size: vec2f,
    coarse_gnum: ti.types.vector(2, int),
    particle_num: int,
    particle: ti.template(),
    cal_length: ti.template(),
    particle_level: ti.template(),
    node_size: ti.template(),
    ln_id: ti.template(),
    shape_fn: ti.template(),
    dshape_fn: ti.template(),
    dshape_fnc: ti.template(),
    shape_function: ti.template(),
    grad_shape_function: ti.template(),
    shape_function_center: ti.template(),
):
    for np in range(particle_num):
        position = particle[np].x
        particle_level[np] = ti.u8(0)
        psize = cal_length[np]
        base_bound = ti.floor((position - psize) * coarse_igrid_size, int)
        active_id = np * total_nodes
        for j in range(base_bound[1], base_bound[1] + influenced_node):
            for i in range(base_bound[0], base_bound[0] + influenced_node):
                node_index = vec2i(i, j)
                if all(node_index >= 0) and all(node_index < coarse_gnum):
                    node_coords = node_index * coarse_grid_size
                    shapen0 = shape_function(
                        position[0],
                        node_coords[0],
                        coarse_igrid_size[0],
                        psize[0],
                    )
                    shapen1 = shape_function(
                        position[1],
                        node_coords[1],
                        coarse_igrid_size[1],
                        psize[1],
                    )
                    shapeval = shapen0 * shapen1
                    if shapeval > THRESHOLD:
                        dshapen0 = grad_shape_function(
                            position[0],
                            node_coords[0],
                            coarse_igrid_size[0],
                            psize[0],
                        )
                        dshapen1 = grad_shape_function(
                            position[1],
                            node_coords[1],
                            coarse_igrid_size[1],
                            psize[1],
                        )
                        shapenc0 = shape_function_center(
                            position[0],
                            node_coords[0],
                            coarse_igrid_size[0],
                            psize[0],
                        )
                        shapenc1 = shape_function_center(
                            position[1],
                            node_coords[1],
                            coarse_igrid_size[1],
                            psize[1],
                        )
                        ln_id[active_id] = linearize(node_index, coarse_gnum)
                        shape_fn[active_id] = shapeval
                        dshape_fn[active_id] = vec2f(
                            dshapen0 * shapen1,
                            shapen0 * dshapen1,
                        )
                        dshape_fnc[active_id] = vec2f(
                            dshapen0 * shapenc1,
                            shapenc0 * dshapen1,
                        )
                        active_id += 1
        assert active_id - np * total_nodes <= total_nodes
        node_size[np] = ti.cast(active_id - np * total_nodes, ti.u8)


@ti.func
def append_bridging_support_2d(
    active_id,
    position,
    psize,
    weight,
    influenced_node,
    shape_mode,
    element_size,
    ielement_size,
    level_gnum,
    node_stride,
    fine_gnum,
    level_to_compact: ti.template(),
    ln_id: ti.template(),
    shape_fn: ti.template(),
    dshape_fn: ti.template(),
    shape_function_r: ti.template(),
    shape_function_z: ti.template(),
    grad_shape_function_r: ti.template(),
    grad_shape_function_z: ti.template(),
    bspline_boundary: ti.template() = None,
    body_id=0,
):
    support_shift = psize
    if shape_mode == 1:
        support_shift = 0.5 * element_size
    elif shape_mode == 2:
        support_shift = element_size
    base_bound = ti.floor((position - support_shift) * ielement_size, int)

    for j in range(base_bound[1], base_bound[1] + influenced_node):
        for i in range(base_bound[0], base_bound[0] + influenced_node):
            level_node = vec2i(i, j)
            fine_node = level_node * node_stride
            if all(fine_node >= 0) and all(fine_node < fine_gnum):
                node_coords = level_node * element_size
                shape_parameter = psize
                if shape_mode > 0:
                    shape_parameter = vec2f(
                        adaptive_bspline_boundary_type_2d(level_node[0], level_gnum[0]),
                        adaptive_bspline_boundary_type_2d(level_node[1], level_gnum[1]),
                    )
                    if ti.static(bspline_boundary != None):
                        shape_parameter = bspline_boundary.types(node_coords, ielement_size, shape_parameter, body_id)
                shapen0 = shape_function_r(
                    position[0],
                    node_coords[0],
                    ielement_size[0],
                    shape_parameter[0],
                )
                shapen1 = shape_function_z(
                    position[1],
                    node_coords[1],
                    ielement_size[1],
                    shape_parameter[1],
                )
                shapeval = shapen0 * shapen1
                dshapen0 = grad_shape_function_r(
                    position[0],
                    node_coords[0],
                    ielement_size[0],
                    shape_parameter[0],
                )
                dshapen1 = grad_shape_function_z(
                    position[1],
                    node_coords[1],
                    ielement_size[1],
                    shape_parameter[1],
                )
                if (
                    shapeval > THRESHOLD
                    or vec2f(dshapen0 * shapen1, shapen0 * dshapen1).norm_sqr() > THRESHOLD * THRESHOLD
                ):
                    logical_id = linearize(fine_node, fine_gnum)
                    compact_id = level_to_compact[logical_id]
                    assert compact_id >= 0, "AdaptiveGrid bridging node map is incomplete"
                    ln_id[active_id] = compact_id
                    shape_fn[active_id] = weight * shapeval
                    dshape_fn[active_id] = weight * vec2f(
                        dshapen0 * shapen1,
                        shapen0 * dshapen1,
                    )
                    active_id += 1
    return active_id


@ti.kernel
def adaptive_bridging_global_update_2d(
    total_nodes: int,
    level_nodes: int,
    influenced_node: int,
    shape_mode: int,
    refinement_ratio: int,
    coarse_grid_size: vec2f,
    coarse_igrid_size: vec2f,
    coarse_cnum: ti.types.vector(2, int),
    fine_grid_size: vec2f,
    fine_igrid_size: vec2f,
    fine_gnum: ti.types.vector(2, int),
    particle_num: int,
    particle: ti.template(),
    cal_length: ti.template(),
    refined_cell: ti.template(),
    particle_level: ti.template(),
    logical_to_compact: ti.template(),
    fine_logical_to_compact: ti.template(),
    bridge_coarse_weight: ti.template(),
    bridge_alpha: ti.template(),
    bridge_coarse_size: ti.template(),
    bridge_body_id: ti.template(),
    node_size: ti.template(),
    ln_id: ti.template(),
    shape_fn: ti.template(),
    dshape_fn: ti.template(),
    shape_function_r: ti.template(),
    shape_function_z: ti.template(),
    grad_shape_function_r: ti.template(),
    grad_shape_function_z: ti.template(),
    bspline_boundary: ti.template(),
):
    for np in range(particle_num):
        position = particle[np].x
        coarse_cell = ti.floor(position * coarse_igrid_size, int)
        coarse_cell = ti.min(ti.max(coarse_cell, 0), coarse_cnum - 1)
        coarse_cell_id = linearize(coarse_cell, coarse_cnum)
        level = int(refined_cell[coarse_cell_id])
        particle_level[np] = ti.cast(level, ti.u8)
        bridge_body_id[np] = particle[np].bodyID

        alpha = 1.0
        if level == 1:
            alpha = 0.0
            local_coord = position * coarse_igrid_size - coarse_cell.cast(float)
            for offset in ti.static(ti.grouped(ti.ndrange(2, 2))):
                weight = 1.0
                for d in ti.static(range(2)):
                    weight *= local_coord[d] if offset[d] == 1 else 1.0 - local_coord[d]
                coarse_node = coarse_cell + offset
                alpha += weight * bridge_coarse_weight[linearize(coarse_node, coarse_cnum + 1)]
            alpha = ti.min(ti.max(alpha, 0.0), 1.0)
        bridge_alpha[np] = alpha

        active_id = np * total_nodes
        psize = cal_length[np]
        if alpha > THRESHOLD:
            active_id = append_bridging_support_2d(
                active_id,
                position,
                psize,
                alpha,
                influenced_node,
                shape_mode,
                coarse_grid_size,
                coarse_igrid_size,
                coarse_cnum + 1,
                refinement_ratio,
                fine_gnum,
                logical_to_compact,
                ln_id,
                shape_fn,
                dshape_fn,
                shape_function_r,
                shape_function_z,
                grad_shape_function_r,
                grad_shape_function_z,
                bspline_boundary,
                int(particle[np].bodyID),
            )
        coarse_size = active_id - np * total_nodes
        bridge_coarse_size[np] = ti.cast(coarse_size, ti.u8)

        if level == 1 and 1.0 - alpha > THRESHOLD:
            active_id = append_bridging_support_2d(
                active_id,
                position,
                psize,
                1.0 - alpha,
                influenced_node,
                shape_mode,
                fine_grid_size,
                fine_igrid_size,
                fine_gnum,
                1,
                fine_gnum,
                fine_logical_to_compact,
                ln_id,
                shape_fn,
                dshape_fn,
                shape_function_r,
                shape_function_z,
                grad_shape_function_r,
                grad_shape_function_z,
                bspline_boundary,
                int(particle[np].bodyID),
            )
        assert active_id - np * total_nodes <= 2 * level_nodes
        node_size[np] = ti.cast(active_id - np * total_nodes, ti.u8)


@ti.kernel
def assemble_bridging_penalty_impulse_2d(
    cutoff: float,
    penalty: float,
    penalty_beta: float,
    penalty_young: float,
    penalty_length: float,
    dt: ti.template(),
    total_nodes: int,
    particle_num: int,
    particle: ti.template(),
    bridge_alpha: ti.template(),
    bridge_coarse_size: ti.template(),
    bridge_body_id: ti.template(),
    node_size: ti.template(),
    ln_id: ti.template(),
    shape_fn: ti.template(),
    node: ti.template(),
    penalty_impulse: ti.template(),
):
    for np in range(particle_num):
        alpha = bridge_alpha[np]
        coarse_size = int(bridge_coarse_size[np])
        support_size = int(node_size[np])
        if alpha > THRESHOLD and alpha < 1.0 - THRESHOLD and coarse_size > 0 and support_size > coarse_size:
            body_id = int(bridge_body_id[np])
            active_id = np * total_nodes
            coarse_velocity = vec2f(0.0, 0.0)
            fine_velocity = vec2f(0.0, 0.0)
            inverse_effective_mass = 0.0
            support_is_active = True

            for local_id in range(support_size):
                shape = shape_fn[active_id + local_id]
                if local_id < coarse_size:
                    shape /= alpha
                else:
                    shape /= 1.0 - alpha
                node_id = ln_id[active_id + local_id]
                mass = node[node_id, body_id].m
                if mass <= cutoff:
                    support_is_active = False
                else:
                    inverse_effective_mass += shape * shape / mass
                    if local_id < coarse_size:
                        coarse_velocity += shape * node[node_id, body_id].momentum
                    else:
                        fine_velocity += shape * node[node_id, body_id].momentum

            if support_is_active and inverse_effective_mass > THRESHOLD:
                relaxation = scaled_penalty_relaxation_2d(
                    penalty,
                    penalty_beta,
                    penalty_young,
                    penalty_length,
                    particle[np].vol,
                    dt,
                    inverse_effective_mass,
                )
                impulse = relaxation * (coarse_velocity - fine_velocity) / inverse_effective_mass
                for local_id in range(support_size):
                    shape = shape_fn[active_id + local_id]
                    direction = 1.0
                    if local_id < coarse_size:
                        shape /= alpha
                        direction = -1.0
                    else:
                        shape /= 1.0 - alpha
                    node_id = ln_id[active_id + local_id]
                    for d in ti.static(range(2)):
                        ti.atomic_add(
                            penalty_impulse[node_id, body_id][d],
                            direction * shape * impulse[d],
                        )


@ti.kernel
def mark_refined_cells_epdstrain_2d(
    threshold: float,
    max_refinement_level: int,
    coarse_igrid_size: vec2f,
    coarse_cnum: ti.types.vector(2, int),
    particle_num: int,
    particle: ti.template(),
    state_variables: ti.template(),
    current_refined_cell: ti.template(),
    refined_cell: ti.template(),
    material_id: int,
):
    for np in range(particle_num):
        if int(particle[np].active) == 1 and int(particle[np].materialID) == material_id:
            cell = ti.floor(particle[np].x * coarse_igrid_size, int)
            cell = ti.min(ti.max(cell, 0), coarse_cnum - 1)
            cell_id = linearize(cell, coarse_cnum)
            current = int(current_refined_cell[cell_id])
            if current < max_refinement_level and state_variables[np].epdstrain >= threshold:
                refined_cell[cell_id] = ti.cast(current + 1, ti.u8)


@ti.kernel
def mark_refined_cells_epstrain_2d(
    threshold: float,
    max_refinement_level: int,
    coarse_igrid_size: vec2f,
    coarse_cnum: ti.types.vector(2, int),
    particle_num: int,
    particle: ti.template(),
    state_variables: ti.template(),
    current_refined_cell: ti.template(),
    refined_cell: ti.template(),
    material_id: int,
):
    for np in range(particle_num):
        if int(particle[np].active) == 1 and int(particle[np].materialID) == material_id:
            cell = ti.floor(particle[np].x * coarse_igrid_size, int)
            cell = ti.min(ti.max(cell, 0), coarse_cnum - 1)
            cell_id = linearize(cell, coarse_cnum)
            current = int(current_refined_cell[cell_id])
            if current < max_refinement_level and state_variables[np].epstrain >= threshold:
                refined_cell[cell_id] = ti.cast(current + 1, ti.u8)


@ti.kernel
def mark_refined_cells_strain_2d(
    threshold: float,
    max_refinement_level: int,
    coarse_igrid_size: vec2f,
    coarse_cnum: ti.types.vector(2, int),
    particle_num: int,
    particle: ti.template(),
    state_variables: ti.template(),
    current_refined_cell: ti.template(),
    refined_cell: ti.template(),
    material_id: int,
):
    for np in range(particle_num):
        if int(particle[np].active) == 1 and int(particle[np].materialID) == material_id:
            cell = ti.floor(particle[np].x * coarse_igrid_size, int)
            cell = ti.min(ti.max(cell, 0), coarse_cnum - 1)
            cell_id = linearize(cell, coarse_cnum)
            current = int(current_refined_cell[cell_id])
            if current < max_refinement_level and equivalent_deviatoric_strain(state_variables[np].strain) >= threshold:
                refined_cell[cell_id] = ti.cast(current + 1, ti.u8)


@ti.kernel
def mark_refined_cells_deviatoric_strain_2d(
    threshold: float,
    max_refinement_level: int,
    coarse_igrid_size: vec2f,
    coarse_cnum: ti.types.vector(2, int),
    particle_num: int,
    particle: ti.template(),
    state_variables: ti.template(),
    current_refined_cell: ti.template(),
    refined_cell: ti.template(),
    material_id: int,
):
    for np in range(particle_num):
        if int(particle[np].active) == 1 and int(particle[np].materialID) == material_id:
            cell = ti.floor(particle[np].x * coarse_igrid_size, int)
            cell = ti.min(ti.max(cell, 0), coarse_cnum - 1)
            cell_id = linearize(cell, coarse_cnum)
            current = int(current_refined_cell[cell_id])
            if current < max_refinement_level and equivalent_deviatoric_strain(state_variables[np].strain) >= threshold:
                refined_cell[cell_id] = ti.cast(current + 1, ti.u8)


@ti.kernel
def mark_refined_cells_stress_2d(
    threshold: float,
    max_refinement_level: int,
    coarse_igrid_size: vec2f,
    coarse_cnum: ti.types.vector(2, int),
    particle_num: int,
    particle: ti.template(),
    state_variables: ti.template(),
    current_refined_cell: ti.template(),
    refined_cell: ti.template(),
    material_id: int,
):
    for np in range(particle_num):
        if int(particle[np].active) == 1 and int(particle[np].materialID) == material_id:
            cell = ti.floor(particle[np].x * coarse_igrid_size, int)
            cell = ti.min(ti.max(cell, 0), coarse_cnum - 1)
            cell_id = linearize(cell, coarse_cnum)
            current = int(current_refined_cell[cell_id])
            if current < max_refinement_level and equivalent_deviatoric_stress(particle[np].stress) >= threshold:
                refined_cell[cell_id] = ti.cast(current + 1, ti.u8)


@ti.func
def matrix_equivalent_deviatoric_stress_2d(stress):
    mean_stress = 0.0
    for i in ti.static(range(stress.n)):
        mean_stress += stress[i, i]
    mean_stress /= stress.n

    dev_norm2 = 0.0
    for i, j in ti.static(ti.ndrange(stress.n, stress.m)):
        value = stress[i, j]
        if ti.static(i == j):
            value -= mean_stress
        dev_norm2 += value * value
    return ti.sqrt(1.5 * dev_norm2)


@ti.kernel
def mark_refined_cells_matrix_stress_2d(
    threshold: float,
    max_refinement_level: int,
    coarse_igrid_size: vec2f,
    coarse_cnum: ti.types.vector(2, int),
    particle_num: int,
    particle: ti.template(),
    state_variables: ti.template(),
    current_refined_cell: ti.template(),
    refined_cell: ti.template(),
    material_id: int,
):
    for np in range(particle_num):
        if int(particle[np].active) == 1 and int(particle[np].materialID) == material_id:
            cell = ti.floor(particle[np].x * coarse_igrid_size, int)
            cell = ti.min(ti.max(cell, 0), coarse_cnum - 1)
            cell_id = linearize(cell, coarse_cnum)
            current = int(current_refined_cell[cell_id])
            if (
                current < max_refinement_level
                and matrix_equivalent_deviatoric_stress_2d(particle[np].stress) >= threshold
            ):
                refined_cell[cell_id] = ti.cast(current + 1, ti.u8)


@ti.kernel
def mark_refined_cells_softening_2d(
    threshold: float,
    max_refinement_level: int,
    coarse_igrid_size: vec2f,
    coarse_cnum: ti.types.vector(2, int),
    particle_num: int,
    particle: ti.template(),
    state_variables: ti.template(),
    current_refined_cell: ti.template(),
    refined_cell: ti.template(),
    material_id: int,
):
    for np in range(particle_num):
        if int(particle[np].active) == 1 and int(particle[np].materialID) == material_id:
            cell = ti.floor(particle[np].x * coarse_igrid_size, int)
            cell = ti.min(ti.max(cell, 0), coarse_cnum - 1)
            cell_id = linearize(cell, coarse_cnum)
            current = int(current_refined_cell[cell_id])
            if current < max_refinement_level and state_variables[np].epdstrain >= threshold:
                refined_cell[cell_id] = ti.cast(current + 1, ti.u8)


@ti.kernel
def mark_refined_cells_migrated_particles_2d(
    coarse_igrid_size: vec2f,
    coarse_cnum: ti.types.vector(2, int),
    particle_num: int,
    particle: ti.template(),
    current_refined_cell: ti.template(),
    particle_refined: ti.template(),
    refined_cell: ti.template(),
):
    for np in range(particle_num):
        if int(particle[np].active) == 1 and int(particle[np].materialID) > 0 and particle_refined[np] > 0:
            cell = ti.floor(particle[np].x * coarse_igrid_size, int)
            cell = ti.min(ti.max(cell, 0), coarse_cnum - 1)
            cell_id = linearize(cell, coarse_cnum)
            target_level = ti.max(int(current_refined_cell[cell_id]), int(particle_refined[np]))
            if target_level > int(current_refined_cell[cell_id]):
                ti.atomic_max(refined_cell[cell_id], ti.cast(target_level, ti.u8))


@ti.kernel
def dilate_refined_cells_2d(
    coarse_cnum: ti.types.vector(2, int), refined_cell: ti.template(), refined_cell_buffer: ti.template()
):
    for cell_id in range(refined_cell.shape[0]):
        level = int(refined_cell[cell_id])
        if level > 0:
            cell = vec2i(vectorize_id(cell_id, coarse_cnum))
            for offset in ti.static(ti.grouped(ti.ndrange((-1, 2), (-1, 2)))):
                neighbor = cell + offset
                if all(neighbor >= 0) and all(neighbor < coarse_cnum):
                    ti.atomic_max(refined_cell_buffer[linearize(neighbor, coarse_cnum)], refined_cell[cell_id])


@ti.kernel
def merge_refined_cells_2d(refined_cell: ti.template(), refined_cell_buffer: ti.template()):
    for cell_id in range(refined_cell.shape[0]):
        if refined_cell_buffer[cell_id] > refined_cell[cell_id]:
            refined_cell[cell_id] = refined_cell_buffer[cell_id]


@ti.kernel
def count_refined_cells_2d(refined_cell: ti.template(), refined_cell_count: ti.template()):
    refined_cell_count[None] = 0
    for cell_id in range(refined_cell.shape[0]):
        if refined_cell[cell_id] > 0:
            ti.atomic_add(refined_cell_count[None], 1)


@ti.kernel
def count_new_refined_cells_2d(
    refined_cell: ti.template(), refinement_seed: ti.template(), new_refined_cell_count: ti.template()
):
    new_refined_cell_count[None] = 0
    for cell_id in range(refined_cell.shape[0]):
        if refinement_seed[cell_id] > refined_cell[cell_id]:
            ti.atomic_add(new_refined_cell_count[None], 1)


@ti.kernel
def balance_refined_cells_2d(
    coarse_cnum: ti.types.vector(2, int),
    max_level: int,
    refined_cell: ti.template(),
    refined_cell_buffer: ti.template(),
):
    for cell_id in range(refined_cell.shape[0]):
        cell = vec2i(vectorize_id(cell_id, coarse_cnum))
        target = int(refined_cell[cell_id])
        for axis in ti.static(range(2)):
            for direction in ti.static((-1, 1)):
                neighbor = cell
                neighbor[axis] += direction
                if 0 <= neighbor[axis] < coarse_cnum[axis]:
                    neighbor_id = linearize(neighbor, coarse_cnum)
                    target = ti.max(target, int(refined_cell[neighbor_id]) - 1)
        refined_cell_buffer[cell_id] = ti.cast(ti.min(target, max_level), ti.u8)


@ti.kernel
def assign_particle_levels_2d(
    coarse_igrid_size: vec2f,
    coarse_cnum: ti.types.vector(2, int),
    particle_num: int,
    particle: ti.template(),
    refined_cell: ti.template(),
    particle_level: ti.template(),
):
    for np in range(particle_num):
        cell = ti.floor(particle[np].x * coarse_igrid_size, int)
        cell = ti.min(ti.max(cell, 0), coarse_cnum - 1)
        particle_level[np] = refined_cell[linearize(cell, coarse_cnum)]


@ti.func
def split_children_fit_grid_2d(coarse_igrid_size, coarse_cnum, position, particle_size, child_level, refined_cell):
    offset = 0.999 * (0.5 * particle_size)
    lower = ti.floor((position - offset) * coarse_igrid_size, int)
    upper = ti.floor((position + offset) * coarse_igrid_size, int)
    fits = all(lower >= 0) and all(upper < coarse_cnum)
    # Birth must not place fine children in coarse cells and trigger refinement without advection.
    if fits and any(lower != upper):
        for corner in ti.static(ti.grouped(ti.ndrange(2, 2))):
            cell = lower + corner * (upper - lower)
            if int(refined_cell[linearize(cell, coarse_cnum)]) < child_level:
                fits = False
    return fits


@ti.kernel
def count_particles_to_split_2d(
    coarse_igrid_size: vec2f,
    coarse_cnum: ti.types.vector(2, int),
    particle_num: int,
    particle: ti.template(),
    refined_cell: ti.template(),
    particle_refined: ti.template(),
    particle_size: ti.template(),
    unrefined_particle_count: ti.template(),
) -> int:
    split_count = 0
    unrefined_particle_count[None] = 0
    for np in range(particle_num):
        if int(particle[np].active) == 1 and int(particle[np].materialID) > 0:
            ti.atomic_add(unrefined_particle_count[None], 1)
            cell = ti.floor(particle[np].x * coarse_igrid_size, int)
            cell = ti.min(ti.max(cell, 0), coarse_cnum - 1)
            if refined_cell[linearize(cell, coarse_cnum)] > particle_refined[np]:
                if split_children_fit_grid_2d(
                    coarse_igrid_size,
                    coarse_cnum,
                    particle[np].x,
                    particle_size[np],
                    int(particle_refined[np]) + 1,
                    refined_cell,
                ):
                    split_count += 1
    return split_count


@ti.kernel
def build_particle_traction_linked_list_2d(
    particle_num: int,
    ptraction_count: int,
    particle_traction: ti.template(),
    particle_traction_head: ti.template(),
    particle_traction_next: ti.template(),
):
    for pid in range(particle_num):
        particle_traction_head[pid] = -1
    for traction_id in range(ptraction_count):
        particle_traction_next[traction_id] = -1
    ti.loop_config(serialize=True)
    for traction_id in range(ptraction_count):
        pid = particle_traction[traction_id].pid
        if 0 <= pid and pid < particle_num:
            previous = particle_traction_head[pid]
            particle_traction_head[pid] = traction_id
            particle_traction_next[traction_id] = previous


@ti.kernel
def count_particle_traction_constraints_to_split_2d(
    coarse_igrid_size: vec2f,
    coarse_cnum: ti.types.vector(2, int),
    particle_num: int,
    particle: ti.template(),
    particle_traction_head: ti.template(),
    particle_traction_next: ti.template(),
    refined_cell: ti.template(),
    particle_refined: ti.template(),
    particle_size: ti.template(),
) -> int:
    split_constraint_count = 0
    for pid in range(particle_num):
        if int(particle[pid].active) == 1 and int(particle[pid].materialID) > 0:
            cell = ti.floor(particle[pid].x * coarse_igrid_size, int)
            cell = ti.min(ti.max(cell, 0), coarse_cnum - 1)
            can_split = False
            if refined_cell[linearize(cell, coarse_cnum)] > particle_refined[pid]:
                can_split = split_children_fit_grid_2d(
                    coarse_igrid_size,
                    coarse_cnum,
                    particle[pid].x,
                    particle_size[pid],
                    int(particle_refined[pid]) + 1,
                    refined_cell,
                )
            if can_split:
                traction_id = particle_traction_head[pid]
                while traction_id >= 0:
                    split_constraint_count += 1
                    traction_id = particle_traction_next[traction_id]
    return split_constraint_count


@ti.kernel
def split_refined_particles_2d(
    coarse_igrid_size: vec2f,
    coarse_cnum: ti.types.vector(2, int),
    particle_num: int,
    is_axisymmetric: ti.template(),
    refined_cell: ti.template(),
    particle: ti.template(),
    state_variables: ti.template(),
    particle_size: ti.template(),
    cal_length: ti.template(),
    particle_level: ti.template(),
    particle_refined: ti.template(),
    new_particle_num: ti.template(),
):
    for np in range(particle_num):
        if int(particle[np].active) == 1 and int(particle[np].materialID) > 0:
            cell = ti.floor(particle[np].x * coarse_igrid_size, int)
            cell = ti.min(ti.max(cell, 0), coarse_cnum - 1)
            cell_level = int(refined_cell[linearize(cell, coarse_cnum)])
            current_level = int(particle_refined[np])
            can_split = False
            if cell_level > current_level:
                can_split = split_children_fit_grid_2d(
                    coarse_igrid_size,
                    coarse_cnum,
                    particle[np].x,
                    particle_size[np],
                    current_level + 1,
                    refined_cell,
                )
            if can_split:
                appended_start = ti.atomic_add(new_particle_num[None], 3)
                parent_position = particle[np].x
                parent_velocity = particle[np].v
                parent_velocity_gradient = particle[np].velocity_gradient
                parent_mass = particle[np].m
                parent_volume = particle[np].vol
                parent_reference_volume = parent_volume
                if ti.static(hasattr(particle, "vol0")):
                    parent_reference_volume = particle[np].vol0
                parent_contact_traction = ti.Vector.zero(float, 2)
                if ti.static(hasattr(particle, "contact_traction")):
                    parent_contact_traction = particle[np].contact_traction
                child_size = 0.5 * particle_size[np]
                child_cal_length = 0.5 * cal_length[np]
                child_level = ti.cast(ti.min(current_level + 1, cell_level), ti.u8)

                for offset in ti.static(ti.grouped(ti.ndrange(2, 2))):
                    child_index = offset[0] + 2 * offset[1]
                    target = np
                    if child_index > 0:
                        target = appended_start + child_index - 1
                        particle[target] = particle[np]
                        state_variables[target] = state_variables[np]

                    child_offset = 0.999 * (2 * offset.cast(float) - 1.0) * child_size
                    child_position = parent_position + child_offset
                    radial_factor = 1.0
                    if ti.static(is_axisymmetric):
                        radial_factor = ti.max(child_position[0], THRESHOLD) / ti.max(parent_position[0], THRESHOLD)
                    particle[target].particleID = target
                    particle[target].m = 0.25 * parent_mass * radial_factor
                    particle[target].vol = 0.25 * parent_volume * radial_factor
                    if ti.static(hasattr(particle, "vol0")):
                        particle[target].vol0 = 0.25 * parent_reference_volume * radial_factor
                    if ti.static(hasattr(particle, "contact_traction")):
                        particle[target].contact_traction = 0.25 * radial_factor * parent_contact_traction
                    particle[target].x = child_position
                    particle[target].v = parent_velocity
                    particle[target].velocity_gradient = 0.0 * parent_velocity_gradient
                    particle_size[target] = child_size
                    cal_length[target] = child_cal_length
                    particle_level[target] = child_level
                    particle_refined[target] = child_level


@ti.kernel
def split_refined_particles_with_traction_2d(
    coarse_igrid_size: vec2f,
    coarse_cnum: ti.types.vector(2, int),
    particle_num: int,
    ptraction_count: int,
    is_axisymmetric: ti.template(),
    refined_cell: ti.template(),
    particle: ti.template(),
    state_variables: ti.template(),
    particle_size: ti.template(),
    cal_length: ti.template(),
    particle_level: ti.template(),
    particle_refined: ti.template(),
    particle_traction: ti.template(),
    particle_traction_head: ti.template(),
    particle_traction_next: ti.template(),
    new_particle_num: ti.template(),
    new_particle_traction_num: ti.template(),
):
    for np in range(particle_num):
        if int(particle[np].active) == 1 and int(particle[np].materialID) > 0:
            cell = ti.floor(particle[np].x * coarse_igrid_size, int)
            cell = ti.min(ti.max(cell, 0), coarse_cnum - 1)
            cell_level = int(refined_cell[linearize(cell, coarse_cnum)])
            current_level = int(particle_refined[np])
            can_split = False
            if cell_level > current_level:
                can_split = split_children_fit_grid_2d(
                    coarse_igrid_size,
                    coarse_cnum,
                    particle[np].x,
                    particle_size[np],
                    current_level + 1,
                    refined_cell,
                )
            if can_split:
                appended_start = ti.atomic_add(new_particle_num[None], 3)
                parent_position = particle[np].x
                parent_velocity = particle[np].v
                parent_velocity_gradient = particle[np].velocity_gradient
                parent_mass = particle[np].m
                parent_volume = particle[np].vol
                parent_reference_volume = parent_volume
                if ti.static(hasattr(particle, "vol0")):
                    parent_reference_volume = particle[np].vol0
                parent_contact_traction = ti.Vector.zero(float, 2)
                if ti.static(hasattr(particle, "contact_traction")):
                    parent_contact_traction = particle[np].contact_traction
                child_size = 0.5 * particle_size[np]
                child_cal_length = 0.5 * cal_length[np]
                child_level = ti.cast(ti.min(current_level + 1, cell_level), ti.u8)

                for offset in ti.static(ti.grouped(ti.ndrange(2, 2))):
                    child_index = offset[0] + 2 * offset[1]
                    target = np
                    if child_index > 0:
                        target = appended_start + child_index - 1
                        particle[target] = particle[np]
                        state_variables[target] = state_variables[np]

                    child_offset = 0.999 * (2 * offset.cast(float) - 1.0) * child_size
                    child_position = parent_position + child_offset
                    radial_factor = 1.0
                    if ti.static(is_axisymmetric):
                        radial_factor = ti.max(child_position[0], THRESHOLD) / ti.max(parent_position[0], THRESHOLD)
                    particle[target].particleID = target
                    particle[target].m = 0.25 * parent_mass * radial_factor
                    particle[target].vol = 0.25 * parent_volume * radial_factor
                    if ti.static(hasattr(particle, "vol0")):
                        particle[target].vol0 = 0.25 * parent_reference_volume * radial_factor
                    if ti.static(hasattr(particle, "contact_traction")):
                        particle[target].contact_traction = 0.25 * radial_factor * parent_contact_traction
                    particle[target].x = child_position
                    particle[target].v = parent_velocity
                    particle[target].velocity_gradient = 0.0 * parent_velocity_gradient
                    particle_size[target] = child_size
                    cal_length[target] = child_cal_length
                    particle_level[target] = child_level
                    particle_refined[target] = child_level

                traction_id = particle_traction_head[np]
                while traction_id >= 0:
                    parent_traction_size = particle_traction[traction_id].psize
                    for child_index in ti.static(range(4)):
                        child_pid = np
                        target_traction = traction_id
                        if child_index > 0:
                            child_pid = appended_start + child_index - 1
                            target_traction = ti.atomic_add(new_particle_traction_num[None], 1)
                            particle_traction[target_traction] = particle_traction[traction_id]
                            particle_traction[target_traction].pid = child_pid
                        radial_factor = 1.0
                        if ti.static(is_axisymmetric):
                            radial_factor = ti.max(particle[child_pid].x[0], THRESHOLD) / ti.max(
                                parent_position[0], THRESHOLD
                            )
                        particle_traction[target_traction].psize = 0.25 * radial_factor * parent_traction_size
                    traction_id = particle_traction_next[traction_id]


@ti.kernel
def reset_hanging_penalty_impulse_list_2d(
    touched_count: ti.template(), touched_node_id: ti.template(), penalty_impulse: ti.template()
):
    for touched_id, body_id in ti.ndrange(adaptive_list_count(touched_count), penalty_impulse.shape[1]):
        node_id = touched_node_id[touched_id]
        penalty_impulse[node_id, body_id] = vec2f(0.0, 0.0)


@ti.kernel
def assemble_hanging_penalty_impulse_list_2d(
    cutoff: float,
    penalty: float,
    penalty_beta: float,
    penalty_young: float,
    penalty_length: float,
    reference_volume: float,
    dt: ti.template(),
    hanging_count: ti.template(),
    hanging_node_id: ti.template(),
    hanging_master_id: ti.template(),
    hanging_master_weight: ti.template(),
    node: ti.template(),
    penalty_impulse: ti.template(),
):
    for constraint_id, body_id in ti.ndrange(adaptive_list_count(hanging_count), node.shape[1]):
        node_id = hanging_node_id[constraint_id]
        slave_mass = node[node_id, body_id].m
        if slave_mass > cutoff:
            master_velocity = vec2f(0.0, 0.0)
            inverse_effective_mass = 1.0 / slave_mass
            masters_are_active = True

            for master in ti.static(range(4)):
                weight = hanging_master_weight[constraint_id][master]
                if weight > THRESHOLD:
                    master_id = hanging_master_id[constraint_id][master]
                    master_mass = node[master_id, body_id].m
                    if master_mass <= cutoff:
                        masters_are_active = False
                    else:
                        master_velocity += weight * node[master_id, body_id].momentum
                        inverse_effective_mass += weight * weight / master_mass

            if masters_are_active:
                mismatch = node[node_id, body_id].momentum - master_velocity
                relaxation = scaled_penalty_relaxation_2d(
                    penalty,
                    penalty_beta,
                    penalty_young,
                    penalty_length,
                    reference_volume,
                    dt,
                    inverse_effective_mass,
                )
                impulse = relaxation * mismatch / inverse_effective_mass
                for d in ti.static(range(2)):
                    ti.atomic_add(penalty_impulse[node_id, body_id][d], -impulse[d])

                for master in ti.static(range(4)):
                    weight = hanging_master_weight[constraint_id][master]
                    if weight > THRESHOLD:
                        master_id = hanging_master_id[constraint_id][master]
                        for d in ti.static(range(2)):
                            ti.atomic_add(
                                penalty_impulse[master_id, body_id][d],
                                weight * impulse[d],
                            )


@ti.kernel
def apply_hanging_penalty_velocity_list_2d(
    cutoff: float,
    touched_count: ti.template(),
    touched_node_id: ti.template(),
    node: ti.template(),
    penalty_impulse: ti.template(),
):
    for touched_id, body_id in ti.ndrange(adaptive_list_count(touched_count), node.shape[1]):
        node_id = touched_node_id[touched_id]
        mass = node[node_id, body_id].m
        if mass > cutoff:
            node[node_id, body_id].momentum += penalty_impulse[node_id, body_id] / mass
        penalty_impulse[node_id, body_id] = vec2f(0.0, 0.0)


@ti.kernel
def apply_hanging_penalty_impulse_list_2d(
    cutoff: float,
    dt: ti.template(),
    touched_count: ti.template(),
    touched_node_id: ti.template(),
    node: ti.template(),
    penalty_impulse: ti.template(),
):
    for touched_id, body_id in ti.ndrange(adaptive_list_count(touched_count), node.shape[1]):
        node_id = touched_node_id[touched_id]
        mass = node[node_id, body_id].m
        if mass > cutoff:
            velocity_correction = penalty_impulse[node_id, body_id] / mass
            node[node_id, body_id].momentum += velocity_correction
            node[node_id, body_id].force += velocity_correction / dt[None]
        penalty_impulse[node_id, body_id] = vec2f(0.0, 0.0)


@ti.kernel
def apply_hanging_penalty_velocity_2d(cutoff: float, node: ti.template(), penalty_impulse: ti.template()):
    for node_id, body_id in node:
        mass = node[node_id, body_id].m
        if mass > cutoff:
            node[node_id, body_id].momentum += penalty_impulse[node_id, body_id] / mass


@ti.kernel
def apply_hanging_penalty_impulse_2d(
    cutoff: float, dt: ti.template(), node: ti.template(), penalty_impulse: ti.template()
):
    for node_id, body_id in node:
        mass = node[node_id, body_id].m
        if mass > cutoff:
            velocity_correction = penalty_impulse[node_id, body_id] / mass
            node[node_id, body_id].momentum += velocity_correction
            node[node_id, body_id].force += velocity_correction / dt[None]
