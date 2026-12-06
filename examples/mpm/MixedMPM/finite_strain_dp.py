"""Small finite-strain DP block using Newton's Q1-P0 mixed formulation."""

import argparse
import os
from pathlib import Path
import sys

os.environ.setdefault("GEOTAICHI_REAL_DTYPE", "float64")
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import numpy as np
import geotaichi as gt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assembly", choices=("COO", "HashTriplet"), default="HashTriplet")
    parser.add_argument("--arch", choices=("cpu", "gpu"), default="cpu")
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--output", default="OutputData/MixedMPM")
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")
    gt.init(dim=3, arch=args.arch, default_fp="float64")
    mpm = gt.MPM()
    mpm.set_configuration(dimension=3, solver_type="Implicit", configuration="ULMPM", mixed=True)
    body = mpm.create_body()
    points = np.array(list(np.ndindex(2, 2, 2)), dtype=float) * 0.05 + 0.225
    # Eight equal-volume particles in one 0.1 m cell; no contact or external load.
    body.add_particles(points, volume=0.001 / 8, init_v=[0, 0, 0])
    mpm.add_body(body)
    mpm.add_material(
        material="DruckerPrager",
        young_modulus=1e5,
        poisson_ratio=0.3,
        density=1000,
        friction_angle=30,
        dilation_angle=10,
        cohesion=1200,  # Pa; friction/dilation angles above are degrees.
    )
    # Initial elastic compression and shear activate the perfect DP flow rule.
    deformation = np.array([[0.99, 0.2, 0], [0, 0.99, 0], [0, 0, 0.99]])
    mpm.set_solver(
        {
            "domain": [0.6, 0.6, 0.6],
            "dx": 0.1,
            "dt": 1e-3,
            "gravity": [0, 0, 0],
            "step": args.steps,
            "interval": 1,
            "assemble_type": args.assembly,
            "residual": 1e-8,
            "initial_deformation_gradient": np.tile(deformation, (len(points), 1, 1)),
            "path": args.output,
        }
    )
    mpm.run()


if __name__ == "__main__":
    main()
