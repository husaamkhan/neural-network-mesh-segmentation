import numpy as np
import trimesh

from feature_processing import compute_local_thickness, compute_mean_curvature


def make_sphere(R=1.0, subdivisions=5):
    mesh = trimesh.creation.icosphere(subdivisions=subdivisions, radius=R)
    return np.asarray(mesh.vertices, dtype=np.float64), np.asarray(
        mesh.faces, dtype=np.int64
    )


def make_cylinder(R=1.0, H=6.0, n_theta=128):
    # Rings along z, spaced so triangles are roughly square
    n_z = int(round(H / (2 * np.pi * R / n_theta))) + 1
    theta = np.linspace(0, 2 * np.pi, n_theta, endpoint=False)
    z = np.linspace(-H / 2, H / 2, n_z)

    # Side vertices: index = j * n_theta + i (j = ring, i = angle)
    tt, zz = np.meshgrid(theta, z)
    side = np.column_stack([R * np.cos(tt).ravel(), R * np.sin(tt).ravel(), zz.ravel()])
    bottom_center = len(side)
    top_center = len(side) + 1
    V = np.vstack([side, [0, 0, -H / 2], [0, 0, H / 2]])

    faces = []
    for j in range(n_z - 1):
        for i in range(n_theta):
            a = j * n_theta + i
            b = j * n_theta + (i + 1) % n_theta
            c = b + n_theta
            d = a + n_theta
            faces += [[a, b, c], [a, c, d]]  # outward-facing side

    last = (n_z - 1) * n_theta
    for i in range(n_theta):
        i2 = (i + 1) % n_theta
        faces.append([bottom_center, i2, i])  # bottom cap, faces -z
        faces.append([top_center, last + i, last + i2])  # top cap, faces +z

    return V.astype(np.float64), np.array(faces, dtype=np.int64)


def make_irregular_sphere(R=1.0, n=10000, seed=0):
    rng = np.random.default_rng(seed)
    P = rng.normal(size=(n, 3))
    P = R * P / np.linalg.norm(P, axis=1, keepdims=True)
    hull = trimesh.convex.convex_hull(P)
    return np.asarray(hull.vertices, dtype=np.float64), np.asarray(
        hull.faces, dtype=np.int64
    )


def make_noisy_sphere(R=1.0, noise=0.001, seed=0):
    V, F = make_sphere(R)
    rng = np.random.default_rng(seed)
    V = V * (1 + noise * rng.normal(size=(len(V), 1)))
    return V, F


def report(name, values, expected):
    err = np.abs(values - expected)
    print(
        f"{name}: expected {expected:.4f}, "
        f"mean {values.mean():.4f}, "
        f"mean err {err.mean():.4f} ({100 * err.mean() / expected:.2f}%), "
        f"max err {err.max():.4f}"
    )


# Sphere: |H| = 1/R and thickness = 2R everywhere
R = 1.0
V, F = make_sphere(R)
report("sphere |H|", np.abs(compute_mean_curvature(V, F)), 1 / R)
report("sphere thickness", compute_local_thickness(V, F), 2 * R)

# Cylinder side: |H| = 1/(2R) and thickness = 2R, away from the caps
R, H = 1.0, 6.0
V, F = make_cylinder(R, H)
radial = np.linalg.norm(V[:, :2], axis=1)
mask = (np.abs(V[:, 2]) < H / 2 - R) & (np.abs(radial - R) < 1e-9)
report("cylinder |H|", np.abs(compute_mean_curvature(V, F))[mask], 1 / (2 * R))
report("cylinder thickness", compute_local_thickness(V, F)[mask], 2 * R)
