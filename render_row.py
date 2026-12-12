import argparse

import geomproc
import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.mplot3d.art3d import Poly3DCollection


def render(ax, path, title, elev, azim, up):
    mesh = geomproc.load(path)
    mesh.normalize()

    vertices = mesh.vertex
    if up == "y":
        # Matplotlib uses z as up, so rotate y-up meshes to z-up
        vertices = np.column_stack([vertices[:, 0], -vertices[:, 2], vertices[:, 1]])

    triangles = vertices[mesh.face]

    # Simple shading from face normals and a fixed light direction
    normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    normals /= np.linalg.norm(normals, axis=1, keepdims=True) + 1e-12
    light = np.array([0.3, -0.5, 1.0])
    light /= np.linalg.norm(light)
    shade = 0.25 + 0.75 * np.abs(normals @ light)
    colors = np.outer(shade, [0.70, 0.75, 0.85])

    ax.add_collection3d(Poly3DCollection(triangles, facecolors=colors, linewidths=0))

    # Equal axis scale so the mesh is not stretched
    center = (vertices.max(axis=0) + vertices.min(axis=0)) / 2.0
    radius = (vertices.max(axis=0) - vertices.min(axis=0)).max() / 2.0
    ax.set_xlim(center[0] - radius, center[0] + radius)
    ax.set_ylim(center[1] - radius, center[1] + radius)
    ax.set_zlim(center[2] - radius, center[2] + radius)
    ax.set_box_aspect((1, 1, 1))

    ax.view_init(elev=elev, azim=azim)
    ax.set_axis_off()
    ax.set_title(title, y=-0.05, fontsize=12)


def main():
    parser = argparse.ArgumentParser(description="Render meshes in a row with titles")
    parser.add_argument(
        "--mesh",
        nargs=2,
        action="append",
        required=True,
        metavar=("PATH", "TITLE"),
        help="Mesh path and its title (repeat for each mesh)",
    )
    parser.add_argument("-o", "--output", default="figure.png", help="Output image path")
    parser.add_argument("--elev", type=float, default=10, help="Camera elevation in degrees")
    parser.add_argument("--azim", type=float, default=-60, help="Camera azimuth in degrees")
    parser.add_argument("--up", choices=["y", "z"], default="y", help="Up axis of the meshes")
    parser.add_argument("--title", default=None, help="Global title for the figure")
    args = parser.parse_args()

    count = len(args.mesh)
    fig = plt.figure(figsize=(4 * count, 4))

    for i, (path, title) in enumerate(args.mesh):
        ax = fig.add_subplot(1, count, i + 1, projection="3d")
        render(ax, path, title, args.elev, args.azim, args.up)

    if args.title:
        fig.suptitle(args.title, fontsize=14, fontweight="bold", y=1.02)

    plt.tight_layout()
    fig.savefig(args.output, dpi=200, bbox_inches="tight")
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
