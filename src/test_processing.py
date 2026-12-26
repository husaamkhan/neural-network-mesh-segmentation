import sys

import numpy as np
import trimesh

from feature_processing import (
    SPIN_BINS,
    SPIN_IMAGES,
    compute_local_thickness,
    compute_mean_curvature,
    fit_spin_basis,
    spin_features,
    spin_images,
)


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


def spin_shares(images):
    # spin_images() stores each cell as 255 * sqrt(share). Turn that back into the share of
    # the nearby surface that is in the cell, so that each picture adds up to 1
    return (images / 255.0) ** 2


def exact_sphere_spin_image(radius, R):
    # The correct spin image of a point on a perfect sphere, from two facts of geometry:
    #   - the area within distance d of the point is pi * d^2
    #   - the surface at distance d is d^2 / (2R) lower than the point
    # Because of the first, evenly spaced values of d^2 stand for equal pieces of surface. So
    # we take many of them and add up which cell of the picture each one falls in.
    # (Counting random points on a sphere instead gives the same picture, to within 0.1%.)
    d2 = (np.arange(200_000) + 0.5) / 200_000 * radius**2
    height = -d2 / (2 * R)
    side = np.sqrt(d2 - height**2)
    row = (side / radius * SPIN_BINS).astype(int)
    col = ((height / radius + 1) / 2 * SPIN_BINS).astype(int)
    return np.bincount(row * SPIN_BINS + col, minlength=SPIN_BINS**2) / len(d2)


MAX_ERROR = 0.02  # largest mean error that passes, as a share of the expected value
failed = []


def report(name, values, expected):
    err = np.abs(values - expected)
    if not err.mean() <= MAX_ERROR * expected:  # written this way so that NaN fails too
        failed.append(name)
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

# ---- Spin images ----
# A spin image is a small picture of the surface around a point. The rows are how far to the
# side the surface is, the columns how far above or below the point.
# "Overlap" compares two pictures: 1 = identical, 0 = nothing in common.

# 1. Is the picture correct? For a sphere we know the answer from geometry, without using the
#    code being tested. The checks after this one need no answer: they compare two pictures
#    from the code that should be the same.
R = 1.0
V, F = make_sphere(R)
diag = np.linalg.norm(V.max(axis=0) - V.min(axis=0))
shares = spin_shares(spin_images(V, F)).mean(axis=0)
for k, (radius, _) in enumerate(SPIN_IMAGES):
    exact = exact_sphere_spin_image(radius * diag, R)
    overlap = np.minimum(shares[k], exact).sum(keepdims=True)
    report(f"sphere spin image overlap, radius {radius:g}", overlap, 1.0)

# 2. Turning a mesh must not change the pictures of a curved surface. (Flat surface is a known
#    exception: it is at height 0, right between two columns, where a tiny rounding error can
#    move it to the other column. Fixing that did not make the model better.)
V, F = make_cylinder()
side = np.abs(V[:, 2]) < 1.5  # the points far from the flat ends
# The code measures the mesh size with an upright box, which changes when a mesh is turned.
# Two loose points around the cylinder keep that box the same, so only the turning is tested.
box = [[-4, -4, -4], [4, 4, 4]]
turn = np.linalg.qr(np.random.default_rng(0).normal(size=(3, 3)))[0]
turn *= np.linalg.det(turn)  # a rotation, not a mirror image
images = spin_images(np.vstack([V, box]), F)[: len(V)][side]
turned = spin_images(np.vstack([V @ turn.T, box]), F)[: len(V)][side]
overlap = np.minimum(spin_shares(images), spin_shares(turned)).sum(axis=2)
report("turned cylinder spin image overlap", overlap, 1.0)

# 3. Moving a mesh or making it larger must not change the pictures either
V, F = make_cylinder()
images = spin_images(V, F)
moved = spin_images(5 * V + [1, 2, 3], F)
overlap = np.minimum(spin_shares(images), spin_shares(moved)).sum(axis=2)
report("moved and scaled cylinder spin image overlap", overlap, 1.0)

# 4. The network does not get the picture itself, but how much of each "pattern" is in it.
#    With all patterns kept nothing is lost, so adding them up must give the picture back.
n_patterns = SPIN_BINS**2
basis = fit_spin_basis(images, n_patterns)
features = spin_features(images, basis).reshape(len(V), len(SPIN_IMAGES), n_patterns)
rebuilt = np.einsum("nkp,kcp->nkc", features, basis["patterns"]) + basis["mean"]
report("spin images rebuilt from features, overlap",
       np.minimum(rebuilt**2, spin_shares(images)).sum(axis=2), 1.0)

if failed:
    sys.exit(f"FAILED: {', '.join(failed)}")
print("all passed")
