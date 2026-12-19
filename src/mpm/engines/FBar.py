"""Zhao F-bar history: q=Jbar-1; physical volume uses the unmodified map."""

import taichi as ti
from src.utils.TypeDefinition import real


@ti.func
def positive_finite(value):
    return value > 0.0 and not ti.math.isinf(value)


@ti.func
def incremental_volume_change(gradient, dt):
    increment = dt * gradient
    change = increment.trace() + increment.determinant()
    if ti.static(gradient.n == 3):
        change += 0.5 * (increment.trace() ** 2 - (increment @ increment).trace())
    return change


@ti.func
def trial_volume_change(history, gradient, dt):
    change = incremental_volume_change(gradient, dt)
    return history + (1.0 + history) * change


@ti.func
def corrected_gradient(gradient, history, projected, dt):
    trial = trial_volume_change(history, gradient, dt)
    ratio = (1.0 + projected) / (1.0 + trial)
    multiplier = ratio ** (1.0 / gradient.n)
    relative_change = (projected - trial) / (1.0 + trial)
    denominator = multiplier + 1.0
    if ti.static(gradient.n == 3):
        denominator = multiplier * multiplier + multiplier + 1.0
    # Rationalize lambda-1 to retain small volumetric corrections in f32.
    multiplier_minus_one = relative_change / denominator
    return gradient + multiplier_minus_one * (gradient + ti.Matrix.identity(real, gradient.n) / dt)


@ti.func
def update_material_history(p, physical_jacobian, gradient, material, state, dt):
    if ti.static(material.material_type == "Fluid"):
        state[p].rho /= physical_jacobian
    elif ti.static(gradient.n == 2):
        material.update_particle_volume_2d(p, gradient, state, dt)
    else:
        material.update_particle_volume(p, gradient, state, dt)


@ti.func
def compute_fbar_stress(p, previous, gradient, material, state, dt):
    stress = previous
    if ti.static(material.material_type == "Fluid"):
        change = incremental_volume_change(gradient, dt[None])
        stress = material.compute_stress_with_volume_change(p, gradient, change, state, dt)
    elif ti.static(gradient.n == 2):
        stress = material.compute_stress2d(p, previous, gradient, state, dt)
    else:
        stress = material.compute_stress(p, previous, gradient, state, dt)
    return stress
