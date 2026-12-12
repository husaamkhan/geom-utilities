import argparse
import os

import geomproc
import numpy as np


def main():
    parser = argparse.ArgumentParser(description="Add noise to a mesh")

    parser.add_argument("mesh", help="Path to the input mesh")

    parser.add_argument(
        "--scale",
        type=float,
        default=0.01,
        help="Standard deviation of the noise (default: 0.01)",
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed for repeatable noise",
    )

    args = parser.parse_args()

    mesh = geomproc.load(args.mesh)
    mesh.normalize()

    # Zero-mean Gaussian noise on every vertex coordinate. GeomProc's own
    # add_noise() only adds values in [0, scale), which also shifts the mesh
    rng = np.random.default_rng(args.seed)
    mesh.vertex = mesh.vertex + rng.normal(0.0, args.scale, mesh.vertex.shape)

    mesh.compute_vertex_and_face_normals()

    output_path = os.path.join("output", f"noisy_{os.path.basename(args.mesh)}")
    os.makedirs("output", exist_ok=True)

    mesh.save(output_path)

    print(f"Noisy mesh saved at {output_path}")


if __name__ == "__main__":
    main()
