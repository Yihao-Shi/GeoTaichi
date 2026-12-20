"""Case-specific 1D small-strain MPM comparison, with both phase inertias omitted.

Solid-particle quadrature supplies K and C. Darcy flux supplies H. Each step solves
K u - C p = f and C.T (u-u_old) + dt H p = 0 using explicitly selected SciPy LU.
Fluid particles sample pressure and the dependent Darcy velocity field.
The existing dynamic double-layer engine is not changed by this comparison.
"""

import json
from pathlib import Path

import numpy as np
import taichi as ti
from scipy.linalg import lu_factor, lu_solve
from scipy.linalg.blas import dgemv

PROFILE_TVS = (0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 0.7, 1.0, 2.0)


@ti.kernel
def _assemble(
    count: int,
    total_nodes: int,
    nx: int,
    bottom: float,
    dy: float,
    modulus: float,
    particle: ti.template(),
    ids: ti.template(),
    shape: ti.template(),
    derivative: ti.template(),
    size: ti.template(),
    stiffness: ti.template(),
    coupling: ti.template(),
    support: ti.template(),
):
    for p in range(count):
        if particle[p].active == 1 and particle[p].materialID > 0 and particle[p].phase == 1:
            cell = ti.min(
                coupling.shape[1] - 1, ti.max(0, ti.cast(ti.floor((particle[p].x[1] - bottom) / dy + 1e-10), ti.i32))
            )
            volume = particle[p].vol
            for a in range(p * total_nodes, p * total_nodes + int(size[p])):
                i = ids[a] // nx
                bi = derivative[a][1]
                support[i] += volume * shape[a]
                coupling[i, cell] += volume * bi
                for b in range(p * total_nodes, p * total_nodes + int(size[p])):
                    stiffness[i, ids[b] // nx] += modulus * volume * bi * derivative[b][1]


@ti.kernel
def _reduce_force(nx: int, node: ti.template(), force: ti.template()):
    for n, body in node:
        force[n // nx] += node[n, body].force[1]


@ti.kernel
def _rhs(
    coupling: ti.template(), force: ti.template(), free: ti.template(), previous: ti.template(), result: ti.template()
):
    for i in free:
        result[i] = force[free[i]]
    for cell in range(coupling.shape[1]):
        value = 0.0
        for row in range(coupling.shape[0]):
            value -= coupling[row, cell] * previous[row]
        result[free.shape[0] + cell] = value


@ti.kernel
def _recover(
    count: int,
    total_nodes: int,
    nx: int,
    bottom: float,
    dy: float,
    height: float,
    dt: float,
    modulus: float,
    poisson: float,
    mobility: float,
    free: ti.template(),
    solution: ti.template(),
    previous: ti.template(),
    current: ti.template(),
    pressure: ti.template(),
    particle: ti.template(),
    ids: ti.template(),
    shape: ti.template(),
    derivative: ti.template(),
    size: ti.template(),
):
    for row in current:
        current[row] = 0.0
    for i in free:
        current[free[i]] = solution[i]
    for cell in pressure:
        pressure[cell] = solution[free.shape[0] + cell]
    for p in range(count):
        if particle[p].active == 1 and particle[p].materialID > 0:
            vs, strain, rate = 0.0, 0.0, 0.0
            for a in range(p * total_nodes, p * total_nodes + int(size[p])):
                row = ids[a] // nx
                increment = current[row] - previous[row]
                vs += shape[a] * increment / dt
                strain += derivative[a][1] * current[row]
                rate += derivative[a][1] * increment / dt
            y = particle[p].x[1] - bottom
            cell = ti.cast(ti.floor(y / dy - 0.5), ti.i32)
            value, gradient = pressure[0], 0.0
            if cell >= pressure.shape[0] - 1:
                value = pressure[pressure.shape[0] - 1] * (height - y) / (0.5 * dy)
                gradient = -pressure[pressure.shape[0] - 1] / (0.5 * dy)
            elif cell >= 0:
                fraction = y / dy - 0.5 - cell
                value = (1.0 - fraction) * pressure[cell] + fraction * pressure[cell + 1]
                gradient = (pressure[cell + 1] - pressure[cell]) / dy
            particle[p].pressure = value
            particle[p].pressure_gradient = ti.Vector([0.0, gradient])
            particle[p].vs = ti.Vector([0.0, vs])
            if particle[p].phase == 1:
                particle[p].v = particle[p].vs
                particle[p].solid_velocity_gradient = ti.Matrix([[0.0, 0.0], [0.0, rate]])
                syy = modulus * strain
                lateral = poisson / (1.0 - poisson) * syy
                particle[p].stress = ti.Vector([lateral, syy, lateral, 0.0, 0.0, 0.0])
            else:
                particle[p].vf = ti.Vector([0.0, vs - mobility * gradient / particle[p].porosity])
                particle[p].v = particle[p].vf
    for row in previous:
        previous[row] = current[row]


class QuasiStaticConsolidation1D:
    """Frozen reference geometry; particle-based elastic storage and Darcy flow."""

    def __init__(self, scene, bottom, height, width, modulus, poisson, mobility, load):
        self.scene = scene
        self.bottom, self.height = bottom, height
        self.modulus, self.poisson, self.mobility = modulus, poisson, mobility
        self.dy = float(scene.element.grid_size[1])
        self.nx, rows = (int(v) for v in scene.element.gnum)
        cells = int(round(height / self.dy))
        if (
            cells < 2
            or abs(cells * self.dy - height) > 1e-10
            or abs(bottom / self.dy - round(bottom / self.dy)) > 1e-10
        ):
            raise ValueError(
                "The 1D quasi-static comparison requires base/top aligned with the actual grid and at least two cells"
            )
        self.stiffness = ti.field(ti.f64, shape=(rows, rows))
        self.coupling = ti.field(ti.f64, shape=(rows, cells))
        self.force = ti.field(ti.f64, shape=rows)
        support = ti.field(ti.f64, shape=rows)
        self.previous = ti.field(ti.f64, shape=rows)
        self.current = ti.field(ti.f64, shape=rows)
        self.pressure = ti.field(ti.f64, shape=cells)
        element = scene.element
        _assemble(
            int(scene.particleNum[0]),
            element.grid_nodes,
            self.nx,
            bottom,
            self.dy,
            modulus,
            scene.particle,
            element.LnID,
            element.shape_fn,
            element.dshape_fn,
            element.node_size,
            self.stiffness,
            self.coupling,
            support,
        )
        _reduce_force(self.nx, scene.node, self.force)
        active = support.to_numpy() > 0.0
        free = np.flatnonzero(active & (np.arange(rows) * self.dy > bottom + 1e-12)).astype(np.int32)
        self.free = ti.field(ti.i32, shape=len(free))
        self.free.from_numpy(free)
        self.rhs = ti.field(ti.f64, shape=len(free) + cells)
        self.solution = ti.field(ti.f64, shape=len(free) + cells)
        self.K = self.stiffness.to_numpy()[np.ix_(free, free)]
        self.C = self.coupling.to_numpy()[free]
        self.H = np.diag(np.r_[1.0, np.full(cells - 2, 2.0), 3.0])
        self.H += np.diag(-np.ones(cells - 1), 1) + np.diag(-np.ones(cells - 1), -1)
        self.H *= width * mobility / self.dy
        self.factor_dt = None
        self.force_scale = max(1.0, abs(load * width))
        self.volume_scale = max(width * height * abs(load) / modulus, 1e-20)
        self.max_force_residual = self.max_mass_residual = 0.0
        for matrix in (self.K, self.C, self.H):
            if not np.isfinite(matrix).all():
                raise FloatingPointError("Nonfinite quasi-static particle assembly")

    def step(self, dt):
        if not np.isfinite(dt) or dt <= 0:
            raise ValueError("Quasi-static step must be finite and positive")
        if self.factor_dt != dt:
            self.matrix = np.block([[self.K, -self.C], [-self.C.T, -dt * self.H]])
            self.factor = lu_factor(self.matrix)
            self.factor_dt = dt
        _rhs(self.coupling, self.force, self.free, self.previous, self.rhs)
        rhs = self.rhs.to_numpy()
        solution = lu_solve(self.factor, rhs)
        if not np.isfinite(solution).all():
            raise FloatingPointError("Nonfinite quasi-static coupled solve")
        residual = dgemv(1.0, self.matrix, solution) - rhs
        split = self.free.shape[0]
        force_error = float(np.max(abs(residual[:split])))
        mass_error = float(np.max(abs(residual[split:])))
        if force_error > 1e-10 * self.force_scale or mass_error > 1e-10 * self.volume_scale:
            raise RuntimeError(f"Quasi-static balance failed: force={force_error}, mass={mass_error}")
        self.max_force_residual = max(self.max_force_residual, force_error)
        self.max_mass_residual = max(self.max_mass_residual, mass_error)
        self.solution.from_numpy(solution)
        scene, element = self.scene, self.scene.element
        _recover(
            int(scene.particleNum[0]),
            element.grid_nodes,
            self.nx,
            self.bottom,
            self.dy,
            self.height,
            dt,
            self.modulus,
            self.poisson,
            self.mobility,
            self.free,
            self.solution,
            self.previous,
            self.current,
            self.pressure,
            scene.particle,
            element.LnID,
            element.shape_fn,
            element.dshape_fn,
            element.node_size,
        )


def run_quasistatic(mpm, case):
    """Run the explicit case option and save its particle data beside the example."""
    from types import SimpleNamespace

    if case.ARCH != "cpu":
        raise ValueError(
            "The quasi-static comparison uses CPU assembly and explicitly selected SciPy LU; use --arch cpu"
        )
    mpm.recorder = SimpleNamespace(output=lambda sims, scene: None)
    mpm.add_essentials()
    scene, sims = mpm.scene, mpm.sims
    engine = mpm.enginer
    engine.pre_calculation(sims, scene, mpm.neighbor)
    engine.calculate_interpolation(sims, scene)
    engine._update_double_layer_fluid_volume2d(scene)
    engine.reset_grid_messages(scene)
    engine.apply_particle_traction_constraints(sims, scene)
    engine.apply_traction_constraints(sims, scene)
    modulus = case.YOUNG_MODULUS * (1 - case.POISSON_RATIO) / ((1 + case.POISSON_RATIO) * (1 - 2 * case.POISSON_RATIO))
    mobility = case.PERMEABILITY / (case.GRAVITY * case.FLUID_DENSITY)
    system = QuasiStaticConsolidation1D(
        scene,
        float(case.COLUMN_ORIGIN[1]),
        case.COLUMN_HEIGHT,
        case.COLUMN_WIDTH,
        modulus,
        case.POISSON_RATIO,
        mobility,
        case.SURCHARGE,
    )
    print("1D small-strain quasi-static MPM: both phase accelerations omitted; CPU assembly / SciPy LU")
    count = int(scene.particleNum[0])
    fluid = scene.particle.phase.to_numpy()[:count] == 2
    position = scene.particle.x.to_numpy()[:count][fluid]
    times, pressures = [], []
    time = 0.0
    next_save = case.SAVE_INTERVAL
    profile_times = iter(value * case.COLUMN_HEIGHT**2 / (modulus * mobility) for value in PROFILE_TVS)
    next_profile = next(profile_times, np.inf)
    while time < case.SIMULATION_TIME - 1e-12 * case.DT:
        step_dt = min(case.DT, case.SIMULATION_TIME - time)
        system.step(step_dt)
        sims.current_step += 1
        time = min(case.SIMULATION_TIME, sims.current_step * case.DT)
        sims.current_time = time
        if time >= min(next_save, next_profile) - 1e-12 * case.DT or time == case.SIMULATION_TIME:
            times.append(time)
            pressures.append(scene.particle.pressure.to_numpy()[:count][fluid] / case.SURCHARGE)
            while next_save <= time + 1e-12 * case.DT:
                next_save += case.SAVE_INTERVAL
            while next_profile <= time + 1e-12 * case.DT:
                next_profile = next(profile_times, np.inf)
    root = Path(case.SAVE_PATH)
    root.mkdir(parents=True, exist_ok=True)
    data_path = root / "quasistatic_data.npz"
    data = {"time_s": np.array(times)}
    data["height_m"] = np.broadcast_to(position[:, 1] - case.COLUMN_ORIGIN[1], (len(times), len(position))).copy()
    data["x_m"] = np.broadcast_to(position[:, 0] - case.COLUMN_ORIGIN[0], (len(times), len(position))).copy()
    data["pressure_over_q"] = np.array(pressures)
    data["conductivity_m_s"] = np.array(case.PERMEABILITY)
    partial = root / "quasistatic_data.partial.npz"
    np.savez_compressed(partial, **data)
    partial.replace(data_path)
    settings_path = root / "quasistatic_settings.json"
    settings = {
        "model": "1D small-strain mixed MPM, zero phase inertia",
        "backend": "Taichi CPU/f64 assembly, explicitly selected SciPy LU",
        "h_m": system.dy,
        "dt_s": case.DT,
        "k_m_s": case.PERMEABILITY,
        "H_m": case.COLUMN_HEIGHT,
        "width_m": case.COLUMN_WIDTH,
        "young_modulus_Pa": case.YOUNG_MODULUS,
        "poisson_ratio": case.POISSON_RATIO,
        "porosity": case.POROSITY,
        "surcharge_Pa": case.SURCHARGE,
        "fluid_density_kg_m3": case.FLUID_DENSITY,
        "gravity_m_s2": case.GRAVITY,
        "Tv_definition": "cv_m2_s * time_s / H_m**2",
        "cv_m2_s": modulus * mobility,
        "end_s": time,
        "save_interval_s": case.SAVE_INTERVAL,
        "solid_particles": int(np.sum(scene.particle.phase.to_numpy()[:count] == 1)),
        "fluid_particles": len(position),
        "max_force_residual_N": system.max_force_residual,
        "max_mass_residual_m2": system.max_mass_residual,
        "applied_load_N": float(system.force.to_numpy().sum()),
        "initial_state": "Zero displacement/effective stress; pressure determined by equilibrium and mass conservation",
        "geometry": "Fixed reference geometry; shared wall-corrected B-spline basis and zero base control coefficient; P0 cell pressure with zero pressure at the physical drainage plane",
        "pressure_output": "Piecewise linear reconstruction from cell-centred pressures; no analytical solution used in the solve",
        "fluid_particle_role": "Pressure/Darcy-velocity sampling; no independent fluid momentum degrees of freedom",
    }
    partial = root / "quasistatic_settings.partial.json"
    partial.write_text(json.dumps(settings, indent=2) + "\n")
    partial.replace(settings_path)
    print(
        f"Saved {data_path.name}; max force residual {system.max_force_residual:.3e} N, mass residual {system.max_mass_residual:.3e} m2"
    )


def plot_quasistatic_comparison(output_dir):
    import csv
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from examples.mmpm.Consolidation.DoublePointConsolidation.draw.evaluate_DoublePointConsolidation import (
        terzaghi_series,
    )

    root = Path(output_dir)
    settings = json.loads((root / "quasistatic_settings.json").read_text())
    height, cv = settings["H_m"], settings["cv_m2_s"]
    with np.load(root / "quasistatic_data.npz") as archive:
        data = {key: archive[key] for key in archive.files}
    times = data["time_s"]
    tvs = cv * times / height**2
    targets = [value for value in PROFILE_TVS if value <= tvs[-1] + 2e-4]
    if not targets:
        targets = [float(tvs[-1])]
    conductivity = float(data["conductivity_m_s"])
    figure, axes = plt.subplots(1, 2, sharey=True, figsize=(12, 6.6), layout="constrained")
    grid = np.linspace(0, height, 501)
    metrics, profiles = [], []
    for target, color in zip(targets, plt.get_cmap("tab10").colors):
        index = int(np.argmin(abs(tvs - target)))
        y, pressure = data["height_m"][index], data["pressure_over_q"][index]
        error = pressure - terzaghi_series(1 - y / height, tvs[index], 1, 1, 1)
        assert np.isfinite(error).all() and abs(tvs[index] - target) <= 2e-4, (target, tvs[index])
        bins = np.clip((y / height * 100).astype(int), 0, 99)
        count = np.bincount(bins, minlength=100)
        present = count > 0
        profile = [
            np.bincount(bins, weights=v, minlength=100)[present] / count[present] for v in (y / height, pressure, error)
        ]
        rms, maximum = 100 * np.sqrt(np.mean(error**2)), 100 * np.max(abs(error))
        metrics.append([target, times[index], tvs[index], rms, maximum])
        for mean_y, mean_p, mean_error, samples in zip(*profile, count[present]):
            profiles.append(
                [target, times[index], tvs[index], mean_y, mean_p, mean_p - mean_error, 100 * mean_error, samples]
            )
        axes[0].plot(
            terzaghi_series(1 - grid / height, tvs[index], 1, 1, 1),
            grid / height,
            color=color,
            lw=1.4,
            label=rf"$T_v={target:g}$",
        )
        axes[0].plot(profile[1][::3], profile[0][::3], color=color, marker="o", ms=3.5, mfc="white", ls="none")
        axes[1].plot(100 * profile[2], profile[0], color=color, label=rf"$T_v={target:g}$: RMS {rms:.3g}%")
    axes[0].set(title="Lines: Terzaghi; circles: quasi-static mixed MPM", xlabel=r"$u/q$", xlim=(-0.025, 1.05))
    axes[0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=5, fontsize=9, frameon=False)
    axes[1].axvline(0, color="0.6", lw=0.7)
    axes[1].set(title="Error at actual saved times", xlabel=r"$(u-u_{Terzaghi})/q$ (%)")
    axes[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3, fontsize=8, frameon=False)
    for axis in axes:
        axis.set(ylim=(0, 1), ylabel=r"$y/H$")
        axis.grid(alpha=0.2)
    figure.suptitle(
        f"1D consolidation: quasi-static mixed MPM vs. Terzaghi; k={conductivity:g} m/s\n"
        f"Zero phase inertia; small strain; h={settings['h_m']:g} m; dt={settings['dt_s']:g} s"
    )
    for extension in ("png", "pdf"):
        figure.savefig(root / f"quasistatic_comparison.{extension}", dpi=220)
    plt.close(figure)
    with (root / "quasistatic_profile_metrics.csv").open("w", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(["target_Tv", "time_s", "actual_Tv", "rms_pct", "max_abs_pct"])
        writer.writerows(metrics)
    with (root / "quasistatic_profiles.csv").open("w", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(
            [
                "target_Tv",
                "time_s",
                "actual_Tv",
                "height_over_H",
                "pressure_over_q",
                "terzaghi_over_q",
                "error_pct",
                "particle_count",
            ]
        )
        writer.writerows(profiles)


if __name__ == "__main__":
    plot_quasistatic_comparison(Path(__file__).resolve().parent)
