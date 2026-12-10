import igl
import numpy as np
from scipy import ndimage

vertices = None
faces = None
mean_curvatures = None
local_thicknesses = None


def voxelize(V, F, h, chunk=2_000_000):
    vmin = V.min(axis=0)
    vmax = V.max(axis=0)
    pad = 2
    origin = vmin - pad * h
    dims = np.ceil((vmax - vmin) / h).astype(int) + 2 * pad + 1

    inside = np.zeros(int(np.prod(dims)), dtype=bool)
    for start in range(0, inside.size, chunk):
        flat = np.arange(start, min(start + chunk, inside.size))
        idx = np.column_stack(np.unravel_index(flat, dims))
        centers = origin + idx * h
        inside[start : start + len(flat)] = igl.fast_winding_number(V, F, centers) > 0.5

    return inside.reshape(dims), origin, h


def surface_distance(inside, origin, h, V, F, chunk=1_000_000):
    # Exact distance (in voxels) from each inside voxel center to the mesh surface
    dist = np.zeros(inside.shape)
    idx = np.argwhere(inside)
    vals = np.empty(len(idx))
    for s in range(0, len(idx), chunk):
        P = origin + idx[s : s + chunk] * h
        sq, _, _ = igl.point_mesh_squared_distance(P, V, F)
        vals[s : s + chunk] = np.sqrt(sq) / h
    dist[tuple(idx.T)] = vals
    return dist


def voxel_local_thickness(inside, dist, step=0.25, tol=0.5):
    thickness = np.zeros(inside.shape)

    # For each radius r: a ball of radius r fits at any voxel with dist >= r.
    # Every voxel within r (+ tol) of such a center is covered by a ball of that size.
    # Radii increase, so later (larger) balls overwrite smaller ones.
    for r in np.arange(step, dist.max() + step, step):
        centers = dist >= r
        if not centers.any():
            break
        dist_to_centers = ndimage.distance_transform_edt(~centers)
        covered = (dist_to_centers <= r + tol) & inside
        thickness[covered] = 2.0 * r

    return thickness  # in voxels


def inscribed_ball_thickness(V, F, max_iters=50):
    N = igl.per_vertex_normals(V, F)
    diag = np.linalg.norm(V.max(axis=0) - V.min(axis=0))
    eps = 1e-6 * diag
    # Mesh faces sit slightly inside the true curved surface; ignore overlaps smaller than this
    tol = 0.1 * igl.avg_edge_length(V, F)

    n = V.shape[0]
    radii = np.full(n, diag)
    active = np.ones(n, dtype=bool)

    for _ in range(max_iters):
        idx = np.where(active)[0]
        if idx.size == 0:
            break

        p, nrm, r = V[idx], N[idx], radii[idx]
        centers = p - r[:, None] * nrm

        sq, _, closest = igl.point_mesh_squared_distance(centers, V, F)
        dist = np.sqrt(sq)

        done = dist >= r - tol

        pq = p - closest
        pq2 = np.sum(pq * pq, axis=1)
        done |= pq2 < eps * eps

        denom = 2.0 * np.sum(pq * nrm, axis=1)
        valid = (~done) & (denom > eps)
        new_r = np.full_like(r, np.inf)
        new_r[valid] = pq2[valid] / denom[valid]
        done |= ~valid | (new_r >= r - eps)

        shrink = ~done
        radii[idx[shrink]] = new_r[shrink]
        active[idx[done]] = False

    # Drop balls whose center ended up outside the mesh (bad normals, open regions)
    centers = V - radii[:, None] * N
    ok = igl.fast_winding_number(V, F, centers) > 0.5
    return np.where(ok, 2.0 * radii, 0.0)


def sample_at_vertices(field, inside, origin, h, V):
    # Vertices sit on the surface, between inside and outside voxels.
    # Copy each outside voxel's value from its nearest inside voxel so
    # interpolation near the surface does not mix in zeros.
    _, nearest = ndimage.distance_transform_edt(~inside, return_indices=True)
    filled = field[tuple(nearest)]

    # Vertex positions in voxel coordinates, then trilinear interpolation
    coords = ((V - origin) / h).T
    return ndimage.map_coordinates(filled, coords, order=1, mode="nearest")


def compute_local_thickness(V, F, voxel_size=None, max_voxels=40_000_000):
    if voxel_size is None:
        voxel_size = igl.avg_edge_length(V, F)

    extent = V.max(axis=0) - V.min(axis=0)
    n_voxels = np.prod(np.ceil(extent / voxel_size) + 5)
    if n_voxels > max_voxels:
        raise ValueError(f"Grid would have {n_voxels:.0f} voxels; increase voxel_size")

    inside, origin, h = voxelize(V, F, voxel_size)
    dist = surface_distance(inside, origin, h, V, F)
    thickness = voxel_local_thickness(inside, dist) * h
    voxel = sample_at_vertices(thickness, inside, origin, h, V)
    return np.maximum(voxel, inscribed_ball_thickness(V, F))


def compute_mean_curvature(V, F, radius=5):
    _, _, K1, K2, _ = igl.principal_curvature(V, F, radius)
    return (K1 + K2) / 2


def load_mesh_data(filepath):
    global vertices
    global faces
    global mean_curvatures
    global local_thicknesses

    # Load in triangle mesh and store its vertices and faces
    vertices, faces = igl.read_triangle_mesh(filepath)

    mean_curvatures = compute_mean_curvature(vertices, faces)

    # Local thickness = diameter of largest inscribed sphere at each vertex
    local_thicknesses = compute_local_thickness(vertices, faces)
