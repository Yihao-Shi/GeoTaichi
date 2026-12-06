import taichi as ti

from src.utils.TypeDefinition import vec3f


@ti.func
def tensor_to_db16(tensor):
    """Newton/DB16 mapping: vector dot equals half the symmetric tensor contraction."""
    return ti.Vector(
        [
            tensor.trace() / ti.sqrt(6.0),
            0.5 * (tensor[0, 0] - tensor[1, 1]),
            (2 * tensor[2, 2] - tensor[0, 0] - tensor[1, 1]) / (2 * ti.sqrt(3.0)),
            0.5 * (tensor[1, 2] + tensor[2, 1]),
            0.5 * (tensor[0, 2] + tensor[2, 0]),
            0.5 * (tensor[0, 1] + tensor[1, 0]),
        ]
    )


@ti.func
def db16_to_tensor(vector):
    a = vector[0] * ti.sqrt(2.0 / 3.0)
    b = vector[1]
    c = vector[2] / ti.sqrt(3.0)
    return ti.Matrix(
        [
            [a + b - c, vector[5], vector[4]],
            [vector[5], a - b - c, vector[3]],
            [vector[4], vector[3], a + 2 * c],
        ]
    )


# ========================== Constitutive Model Utility ========================== #
@ti.func
def calculate_vorticity_increment2d(velocity_gradient, dt):
    return calculate_vorticity_rate2d(velocity_gradient) * dt[None]


@ti.func
def calculate_vorticity_increment(velocity_gradient, dt):
    return calculate_vorticity_rate(velocity_gradient) * dt[None]


@ti.func
def calculate_vorticity_rate2d(velocity_gradient):
    return 0.5 * vec3f(velocity_gradient[1, 0] - velocity_gradient[0, 1], 0.0, 0.0)


@ti.func
def calculate_vorticity_rate(velocity_gradient):
    return 0.5 * vec3f(
        velocity_gradient[1, 0] - velocity_gradient[0, 1],
        velocity_gradient[2, 1] - velocity_gradient[1, 2],
        velocity_gradient[0, 2] - velocity_gradient[2, 0],
    )


@ti.func
def get_angular_velocity(velocity_gradient):
    spin_tensor = calculate_vorticity_rate(velocity_gradient)
    return vec3f(spin_tensor[1], spin_tensor[2], spin_tensor[0])


@ti.func
def spherical_tensor(tensor):
    return (tensor[0] + tensor[1] + tensor[2]) / 3.0


# ========================== Constitutive Model Kernel ========================== #
@ti.kernel
def kernel_initial_state_variables(
    to_beg: int, to_end: int, particle: ti.template(), mat_props: ti.template(), state_variables: ti.template()
):
    for np in range(to_beg, to_end):
        mat_props._initialize_vars(np, particle, state_variables)


@ti.kernel
def compute_stiffness_matrix(
    stiffness_matrix: ti.template(),
    start_index: int,
    end_index: int,
    particle: ti.template(),
    material_id: ti.template(),
    mat_props: ti.template(),
    state_variables: ti.template(),
):
    for i in range(start_index, end_index):
        np = material_id[i]
        stress = particle[np].stress
        stiffness_matrix[np] = mat_props.compute_stiffness_tensor(np, stress, state_variables)


@ti.kernel
def compute_elastic_stiffness_matrix(
    stiffness_matrix: ti.template(),
    start_index: int,
    end_index: int,
    particle: ti.template(),
    material_id: ti.template(),
    mat_props: ti.template(),
    state_variables: ti.template(),
):
    for i in range(start_index, end_index):
        np = material_id[i]
        stress = particle[np].stress
        stiffness_matrix[np] = mat_props.compute_elastic_tensor(np, stress, state_variables)
