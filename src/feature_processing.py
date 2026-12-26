import igl
import numpy as np
from scipy import ndimage, sparse
from scipy.spatial import cKDTree

# Neighborhood sizes for the "difference from surroundings" features,
# as a fraction of the mesh diagonal (so they mean the same on dense and coarse meshes)
NEIGHBOR_SCALES = (0.02, 0.06)
# Radii for the directional features, also as a fraction of the mesh diagonal
DIRECTION_SCALES = (0.03, 0.08)
# Radius (fraction of the mesh diagonal) and number of surface points for each spin image
SPIN_IMAGES = ((0.05, 20000), (0.15, 5000))
SPIN_BINS = 8  # each spin image is SPIN_BINS x SPIN_BINS
BASE_FEATURES = ["max principal curvature", "min principal curvature", "local thickness"]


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


def compute_local_thickness(V, F, voxel_size=None, max_voxels=5_000_000):
    if voxel_size is None:
        voxel_size = igl.avg_edge_length(V, F)

    # Very detailed meshes get larger voxels, so that the grid stays a reasonable size
    extent = V.max(axis=0) - V.min(axis=0)
    while np.prod(np.ceil(extent / voxel_size) + 5) > max_voxels:
        voxel_size *= 1.05

    inside, origin, h = voxelize(V, F, voxel_size)
    dist = surface_distance(inside, origin, h, V, F)
    thickness = voxel_local_thickness(inside, dist) * h
    voxel = sample_at_vertices(thickness, inside, origin, h, V)
    return np.maximum(voxel, inscribed_ball_thickness(V, F))


def compute_mean_curvature(V, F, radius=5):
    _, _, K1, K2, _ = igl.principal_curvature(V, F, radius)
    return (K1 + K2) / 2


def compute_principal_curvatures(V, F, radius=5):
    """Larger and smaller principal curvature at each vertex (max first, min second)."""
    _, _, K1, K2, _ = igl.principal_curvature(V, F, radius)
    return np.maximum(K1, K2), np.minimum(K1, K2)


def principal_curvatures_scaled(V, F, radius=5):
    """Principal curvatures multiplied by the mesh size, so they do not depend on scale."""
    diag = np.linalg.norm(V.max(axis=0) - V.min(axis=0))
    k_max, k_min = compute_principal_curvatures(V, F, radius)
    return k_max * diag, k_min * diag


def local_thickness_scaled(V, F):
    """Local thickness (diameter of the largest inscribed sphere at each vertex) divided by
    the mesh size, so it does not depend on scale."""
    return compute_local_thickness(V, F) / np.linalg.norm(V.max(axis=0) - V.min(axis=0))


def base_values(thickness, k_max, k_min):
    """The per-vertex values the model starts from, as an (n, 3) array. Column order
    matches BASE_FEATURES."""
    return np.column_stack([k_max, k_min, thickness]).astype(np.float32)


def read_triangles(path):
    """
    Return (V, F) from a mesh file, ready for the features: without points that belong to no
    triangle, and with the triangles facing outward.
    """
    V, F = igl.read_triangle_mesh(str(path))
    used, renumbered = np.unique(F, return_inverse=True)
    if len(used) < len(V):
        print(f"  leaving out {len(V) - len(used)} points that belong to no triangle")
        V, F = V[used], renumbered.reshape(-1, 3)
    a, b, c = (V[F] - V.mean(axis=0)).transpose(1, 0, 2)
    if np.sum(a * np.cross(b, c)) < 0:  # negative volume
        print("  the triangles face inward, turning them around")
        F = np.ascontiguousarray(F[:, ::-1])
    return V, F


def load_mesh_data(filepath):
    vertices, faces = read_triangles(filepath)
    diag = np.linalg.norm(vertices.max(axis=0) - vertices.min(axis=0))
    mean_curvatures = compute_mean_curvature(vertices, faces) * diag
    return vertices, faces, mean_curvatures, local_thickness_scaled(vertices, faces)


# ---------------------------------------------------------------- neighbor features
def vertex_adjacency(faces, n):
    """Sparse (n, n) matrix with 1 where two vertices share an edge."""
    f = faces
    i = np.concatenate([f[:, 0], f[:, 1], f[:, 2], f[:, 1], f[:, 2], f[:, 0]])
    j = np.concatenate([f[:, 1], f[:, 2], f[:, 0], f[:, 0], f[:, 1], f[:, 2]])
    A = sparse.coo_matrix((np.ones(len(i), dtype=np.float32), (i, j)), shape=(n, n)).tocsr()
    A.data = np.ones_like(A.data)  # an edge shared by two faces was counted twice
    return A


def directional_features(V, F, x, chunk=1000):
    """
    How the surface changes from one direction to another around each vertex. A part
    boundary usually has different shape on its two sides, which averages over the
    whole neighborhood cannot show.
      x: (n, 3) array from base_values()
    For each radius in DIRECTION_SCALES, and for log thickness, max and min curvature:
      - side difference: large when the value is high on one side and low on the other
      - axis difference: large when it is high on two opposite sides and low in between,
        like along and across a crease
    Returns (n, 12) float32. Neighbors are weighted by surface area, and those facing
    away (the far side of a thin part) are ignored.
    """
    n = len(V)
    P = V / np.linalg.norm(V.max(axis=0) - V.min(axis=0))
    N = np.nan_to_num(igl.per_vertex_normals(P, F))
    corners = P[F]
    area = np.linalg.norm(np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), axis=1)
    weight = np.bincount(F.ravel(), np.repeat(area, 3), n) + 1e-12
    edge = igl.avg_edge_length(P, F)

    x = np.where(np.isfinite(x), x, np.nanmedian(np.where(np.isfinite(x), x, np.nan), axis=0))
    values = np.column_stack([np.log(np.maximum(x[:, 2], 1e-4)), np.clip(x[:, :2], -200, 200)])

    # Two perpendicular directions along the surface at each vertex, to measure angles in
    helper = np.where(np.abs(N[:, :1]) < 0.9, [[1.0, 0.0, 0.0]], [[0.0, 1.0, 0.0]])
    e1 = np.cross(N, helper)
    e1 /= np.linalg.norm(e1, axis=1, keepdims=True) + 1e-12
    e2 = np.cross(N, e1)

    tree = cKDTree(P)
    out = np.zeros((n, 6 * len(DIRECTION_SCALES)))
    for k, scale in enumerate(DIRECTION_SCALES):
        radius = max(scale, 2.5 * edge)  # coarse meshes still need a few neighbors
        for s in range(0, n, chunk):
            v = np.arange(s, min(s + chunk, n))
            near = cKDTree(P[v]).sparse_distance_matrix(tree, radius, output_type="coo_matrix")
            i, j = near.row, near.col
            keep = (np.sum(N[v][i] * N[j], axis=1) > 0) & (j != v[i])
            i, j = i[keep], j[keep]

            # Direction to each neighbor as a unit vector (c, d) along the surface
            offset = P[j] - P[v][i]
            c, d = np.sum(offset * e1[v][i], axis=1), np.sum(offset * e2[v][i], axis=1)
            r = np.hypot(c, d)
            c, d = np.where(r > 0, c / np.maximum(r, 1e-300), 1.0), d / np.maximum(r, 1e-300)

            def weighted(q):
                return sparse.csr_matrix((weight[j] * q, (i, j)), shape=(len(v), n))

            total = np.bincount(i, weight[j], len(v))[:, None] + 1e-12
            mean = (weighted(np.ones(len(j))) @ values) / total
            # (c, d) is the direction itself; the second pair is the same at opposite sides
            for m, parts in enumerate(((c, d), (c * c - d * d, 2 * c * d))):
                sums = []
                for q in parts:
                    M = weighted(q)
                    sums.append((M @ values - np.asarray(M.sum(axis=1)).reshape(-1, 1) * mean) / total)
                out[v, 6 * k + m:6 * k + 6:2] = np.hypot(*sums)
    return np.nan_to_num(out).astype(np.float32)


def spin_images(V, F, chunk=500):
    """
    The shape of the surface around each vertex, as small pictures. Points spread evenly
    over the surface are sorted into a grid by two distances: how far they are from the
    line through the vertex along its normal, and how far above or below the vertex.
    Turning the mesh can change them in two ways. The mesh size is the diagonal of an upright
    box, which can change. And flat surface is at height 0, right between two columns, where
    rounding errors pick one. Fixing the second did not make the model better.
    Returns (n, len(SPIN_IMAGES), SPIN_BINS ** 2) bytes: 0 = no surface there, 255 = all of it.
    """
    n, bins = len(V), SPIN_BINS
    P = V / np.linalg.norm(V.max(axis=0) - V.min(axis=0))
    N = np.nan_to_num(igl.per_vertex_normals(V, F))
    corners = P[F]
    area = np.linalg.norm(np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), axis=1)
    rng = np.random.default_rng(0)  # the same mesh always gets the same points
    out = np.zeros((n, len(SPIN_IMAGES), bins * bins), dtype=np.uint8)
    for k, (radius, n_points) in enumerate(SPIN_IMAGES):
        face = rng.choice(len(F), n_points, p=area / area.sum())
        w = rng.random((n_points, 2))
        outside = w.sum(axis=1) > 1
        w[outside] = 1 - w[outside]
        a, b, c = corners[face].transpose(1, 0, 2)
        points = a + w[:, :1] * (b - a) + w[:, 1:] * (c - a)
        tree = cKDTree(points)
        for s in range(0, n, chunk):
            v = np.arange(s, min(s + chunk, n))
            near = cKDTree(P[v]).sparse_distance_matrix(tree, radius, output_type="coo_matrix")
            i, j = near.row, near.col
            offset = points[j] - P[v][i]
            height = np.sum(offset * N[v][i], axis=1)
            side = np.sqrt(np.maximum(np.sum(offset ** 2, axis=1) - height ** 2, 0))
            row = np.minimum((side / radius * bins).astype(int), bins - 1)
            col = np.clip(((height / radius + 1) / 2 * bins).astype(int), 0, bins - 1)
            counts = np.bincount((i * bins + row) * bins + col, minlength=len(v) * bins * bins)
            counts = counts.reshape(len(v), -1)
            share = counts / np.maximum(counts.sum(axis=1, keepdims=True), 1)
            out[v, k] = np.round(255 * np.sqrt(share))
    return out


def fit_spin_basis(samples, n_components):
    """
    Find the few patterns that best describe the spin images (principal component analysis).
      samples: (m, len(SPIN_IMAGES), SPIN_BINS ** 2) from spin_images()
    Returns {"mean", "patterns"} for spin_features().
    """
    samples = samples / 255.0
    mean, patterns = samples.mean(axis=0), []
    for k in range(samples.shape[1]):
        _, vectors = np.linalg.eigh(np.cov((samples[:, k] - mean[k]).T))
        patterns.append(vectors[:, ::-1][:, :n_components])
    return {"mean": mean, "patterns": np.stack(patterns)}


def spin_features(images, basis):
    """Describe each spin image by how much of each pattern it has. Returns (n, 2 * patterns)."""
    return np.hstack([(images[:, k] / 255.0 - basis["mean"][k]) @ basis["patterns"][k]
                      for k in range(images.shape[1])]).astype(np.float32)


def feature_names(use_neighbors, use_directional=False, n_spin=0):
    names = list(BASE_FEATURES)
    if use_neighbors:
        for s in NEIGHBOR_SCALES:
            names += [f"{n} minus local mean (radius {s:g} of size)" for n in BASE_FEATURES]
        names += [f"{n}, avg change to neighbors" for n in BASE_FEATURES]
    if use_directional:
        for s in DIRECTION_SCALES:
            for n in ("log thickness", "max curvature", "min curvature"):
                names += [f"{n}, {kind} difference (radius {s:g})" for kind in ("side", "axis")]
    for radius, _ in SPIN_IMAGES if n_spin else ():
        names += [f"spin image (radius {radius:g}), pattern {i + 1}" for i in range(n_spin)]
    return names


def build_features(V, A, x, use_neighbors=True):
    """
    Turn the per-vertex values into features that describe how each vertex
    differs from its surroundings.
      V: (n, 3) vertex positions     A: vertex adjacency from vertex_adjacency()
      x: (n, 3) array from base_values(): [max curvature, min curvature, thickness]
    Returns (n, k) float32 array with columns, in order:
      - the base values themselves
      - for each scale in NEIGHBOR_SCALES: value minus the average over that neighborhood
      - average absolute difference between the value and its direct neighbors
    Vertices with non-finite values are filled with the median here so they do not
    spread NaN to neighbors. Callers should drop those vertices afterwards.
    """
    if not use_neighbors:
        return x.astype(np.float32)

    n = len(x)
    finite = np.isfinite(x)
    fill = np.nanmedian(np.where(finite, x, np.nan), axis=0)
    xc = np.where(finite, x, fill).astype(np.float32)

    coo = A.tocoo()
    deg = np.asarray(A.sum(axis=1)).ravel().astype(np.float32)
    upper = coo.row < coo.col  # each edge once
    edge_len = np.linalg.norm(V[coo.row[upper]] - V[coo.col[upper]], axis=1)
    if len(edge_len) == 0 or edge_len.mean() == 0:
        return xc
    diag = np.linalg.norm(V.max(axis=0) - V.min(axis=0))

    cols = [xc]
    for frac in NEIGHBOR_SCALES:
        radius = max(1.0, frac * diag / edge_len.mean())  # in edges
        steps = int(min(400, max(1, round(radius ** 2))))  # averaging steps spread ~ sqrt(steps) edges
        smooth = xc.copy()
        for _ in range(steps):
            smooth = (smooth + A @ smooth) / (1.0 + deg)[:, None]
        cols.append(xc - smooth)

    diff = np.abs(xc[coo.row] - xc[coo.col])
    change = np.column_stack(
        [np.bincount(coo.row, weights=diff[:, j], minlength=n) for j in range(xc.shape[1])]
    ) / np.maximum(deg, 1.0)[:, None]
    cols.append(change)
    return np.hstack(cols).astype(np.float32)
