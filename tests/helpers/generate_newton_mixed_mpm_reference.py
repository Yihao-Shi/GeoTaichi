"""Regenerate mixed-MPM oracles using a source checkout of Newton and Warp.

Run with that checkout on PYTHONPATH at revision 679cd47d954ad42f6e04c2e0fa5b1024382afac5.
This helper is not imported by the runtime or required to run the saved-oracle tests.
"""


def main():
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", default=str(Path(__file__).resolve().parents[1] / "data/mpm/newton_implicit_mpm.json")
    )
    args = parser.parse_args()
    import json
    import subprocess
    import unittest

    import numpy as np
    import warp as wp
    import newton
    from newton.solvers import SolverImplicitMPM
    from newton.tests import test_implicit_mpm_flow_rule as flow

    REVISION = "679cd47d954ad42f6e04c2e0fa5b1024382afac5"
    actual_revision = subprocess.check_output(
        ["git", "-C", str(Path(newton.__file__).resolve().parents[1]), "rev-parse", "HEAD"], text=True
    ).strip()
    if actual_revision != REVISION:
        raise RuntimeError(f"Expected Newton {REVISION}, got {actual_revision}")
    original = flow._run_impl
    cases = []
    names = ["elastic", "sliding", "anisotropic", "dilatancy", "dilatancy_orthogonal", "dilatancy_orthogonal_aniso"]
    for name in names:

        def capture(D, b, r, yp, device):
            output = original(D, b, r, yp, device)
            cases.append(
                dict(
                    test="test_flow_rule_impl_" + name,
                    diagonal=D.tolist(),
                    rhs=b.tolist(),
                    yield_parameters=yp.tolist(),
                    plastic=output.tolist(),
                )
            )
            return output

        flow._run_impl = capture
        getattr(flow, "test_flow_rule_impl_" + name)(unittest.TestCase(), "cpu")

    physical_cases = []
    phi, cohesion = np.pi / 6, 1200.0
    q_phi = 6 * np.sin(phi) / (np.sqrt(3) * (3 - np.sin(phi)))
    intercept = 6 * cohesion * np.cos(phi) / (np.sqrt(3) * (3 - np.sin(phi)))
    mu = np.sqrt(2 / 3) * q_phi
    pressure_min = -intercept / mu
    for dilation in (0, 10, 30):
        psi = np.radians(dilation)
        q_psi = 6 * np.sin(psi) / (np.sqrt(3) * (3 - np.sin(psi)))
        yp = np.array([1e9, -pressure_min, 0, mu * 1e9, q_psi / q_phi, 0], dtype=np.float32)
        for branch in ("cone", "elastic_tension", "apex"):
            trial = np.zeros(6, dtype=np.float32)
            if branch == "cone":
                trial[0] = np.sqrt(1.5) * 1e4
                trial[5] = -10 * (q_phi * 1e4 + intercept)
            else:
                trial[0] = (0.5 if branch == "elastic_tension" else 2) * pressure_min
            D = np.array([2, 0.5, 1, 3, 0.1, 1.5], dtype=np.float32)
            b = -D * trial
            output = original(D, b, np.zeros(6, dtype=np.float32), yp, "cpu")
            # Keep raw Pa outputs; the independent f64 tests check physical yield/flow.
            assert np.isfinite(output).all()
            physical_cases.append(
                dict(
                    branch=branch,
                    cohesion=cohesion,
                    friction_angle=30,
                    dilation_angle=dilation,
                    diagonal=D.tolist(),
                    rhs=b.tolist(),
                    plastic=output.tolist(),
                    yield_parameters=yp.tolist(),
                )
            )

    h, rho, volume = 0.1, 1000.0, 0.001 / 8
    points = np.array(list(np.ndindex(2, 2, 2)), dtype=np.float32) * 0.05 + 0.225
    velocity = np.column_stack((200 * (points[:, 1] - 0.25), np.zeros(8), np.zeros(8))).astype(np.float32)
    friction = 2 * np.sqrt(2) * np.sin(np.pi / 6) / (3 - np.sin(np.pi / 6))
    builder = newton.ModelBuilder(gravity=(0, 0, 0))
    SolverImplicitMPM.register_custom_attributes(builder)
    for p, v in zip(points, velocity):
        builder.add_particle(
            pos=wp.vec3(*p),
            vel=wp.vec3(*v),
            mass=rho * volume,
            radius=0.025,
            custom_attributes={
                "mpm:young_modulus": 1e5,
                "mpm:poisson_ratio": 0.3,
                "mpm:yield_pressure": 1e12,
                "mpm:yield_stress": 0.0,
                "mpm:tensile_yield_ratio": 0.0,
                "mpm:friction": friction * np.sqrt(1.5),
                "mpm:dilatancy": 0.0,
                "mpm:hardening": 0.0,
                "mpm:viscosity": 0.0,
                "mpm:damping": 0.0,
            },
        )
    model = builder.finalize(device="cpu")
    solver = SolverImplicitMPM(
        model,
        SolverImplicitMPM.Config(
            voxel_size=h,
            grid_type="dense",
            grid_padding=0,
            velocity_basis="Q1",
            strain_basis="P0",
            collider_basis="Q1",
            solver="gs",
            warmstart_mode="none",
            air_drag=0.0,
            critical_fraction=0.0,
            transfer_scheme="apic",
            integration_scheme="pic",
            tolerance=1e-8,
            max_iterations=1000,
        ),
    )
    state, next_state = model.state(), model.state()
    initial_F = np.tile(np.diag([0.99, 0.99, 0.99]), (8, 1, 1)).astype(np.float32)
    state.mpm.particle_elastic_strain.assign(initial_F)
    steps = []
    for step in range(2):
        solver.step(state, next_state, None, None, 1e-3)
        state, next_state = next_state, state
        steps.append(
            dict(
                position=state.particle_q.numpy().tolist(),
                velocity=state.particle_qd.numpy().tolist(),
                elastic_F=state.mpm.particle_elastic_strain.numpy().tolist(),
                compression_stress=state.mpm.particle_stress.numpy().tolist(),
                velocity_gradient=state.mpm.particle_qd_grad.numpy().tolist(),
            )
        )
    data = dict(
        source="https://github.com/newton-physics/newton",
        revision=REVISION,
        warp_version=wp.__version__,
        backend="cpu",
        precision="float32",
        tests=names,
        local_cases=cases,
        standard_dp_cases=physical_cases,
        trajectory=dict(
            points=points.tolist(),
            velocity=velocity.tolist(),
            initial_F=initial_F.tolist(),
            density=rho,
            volume=volume,
            young_modulus=1e5,
            poisson_ratio=0.3,
            friction_angle=30,
            dilation_angle=0,
            cohesion=0,
            dx=h,
            dt=1e-3,
            transfer_scheme="apic",
            steps=steps,
        ),
    )
    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(data, indent=2) + "\n")
    print(
        f"Recorded {len(cases)} upstream inputs, {len(physical_cases)} physical DP inputs and {len(steps)} trajectory steps: {destination}"
    )


if __name__ == "__main__":
    main()
