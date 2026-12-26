"""
Split a segmented mesh into separate closed meshes, one per part.

Taking a part out of the mesh leaves a hole wherever it was attached. Each hole is filled
with a flat surface:

  1. Fit a plane to the rim of the hole.
  2. Trim the teeth of the rim (cuts follow triangle edges, so it zigzags around the plane).
  3. Move the rim onto the plane. The surface next to it moves along a little, so that it
     does not fold.
  4. Fill the outline of the rim with triangles, using only the rim's own points.

Holes the mesh already had stay open. Where a cut runs into one, the filling goes straight
across it.

Two parts that share a rim get the same plane, so they still fit together.
"""
import numpy as np

from feature_processing import vertex_adjacency

# A rim further from its plane than this many triangle edges (on average) is really bent,
# not just jagged. Flattening it would crush the part, so it is filled where it is.
MAX_BEND = 3.0


def hole_rims(F):
    """
    Return the rim of every hole in a mesh as a list of vertex indices, in the direction
    a surface filling the hole needs. Where a rim touches itself it is split into two.
    """
    n = int(F.max()) + 1
    a, b = F[:, [0, 1, 2]].ravel(), F[:, [1, 2, 0]].ravel()
    open_ = ~np.isin(b * n + a, a * n + b)  # no triangle on the other side of this edge
    following = {}
    for u, v in zip(b[open_].tolist(), a[open_].tolist()):
        following.setdefault(u, []).append(v)

    rims = []
    for start in following:
        path = [start]
        while following.get(path[-1]):
            v = following[path[-1]].pop()
            if v in path:  # came back around: everything since then is one rim
                i = path.index(v)
                rims.append(path[i:])
                path = path[:i]
            path.append(v)
    return [r for r in rims if len(r) >= 3]


def trim_teeth(rim, owner):
    """
    Remove triangles that stick out of the rim, with two of their edges on it: moved onto
    the plane they would be flat against the filling. owner: triangle number for each
    directed edge. Returns the shorter rim and the triangles to remove. Fewer than three
    points are left if the rim was just one loose triangle.
    """
    rim, teeth = list(rim), []
    trimmed = True
    while trimmed:
        trimmed, i = False, 0
        while i < len(rim) and len(rim) > 2:
            before, tip, after = rim[i - 1], rim[i], rim[(i + 1) % len(rim)]
            triangle = owner.get((tip, before))
            if triangle is not None and triangle == owner.get((after, tip)):
                teeth.append(triangle)
                del rim[i]
                trimmed = True
            else:
                i += 1
    return rim, teeth


def fill_outline(P):
    """
    Triangles filling a 2D outline given as (n, 2) points in order. Repeatedly cuts off the
    corner with the shortest new edge that is inside the outline and has no other point in it.
    """
    x, y = P.T
    if (x * np.roll(y, -1) - y * np.roll(x, -1)).sum() < 0:
        P = P * [-1, 1]  # make it counterclockwise

    def cross(o, p, q):
        return (p[..., 0] - o[..., 0]) * (q[..., 1] - o[..., 1]) - \
               (p[..., 1] - o[..., 1]) * (q[..., 0] - o[..., 0])

    left, triangles = np.arange(len(P)), []
    while len(left) > 3:
        before, after = np.roll(left, 1), np.roll(left, -1)
        a, b, c = P[before], P[left], P[after]
        length = np.linalg.norm(c - a, axis=1)
        length[cross(a, b, c) <= 0] = np.inf  # corner points inward
        order = np.argsort(length)
        for i in order[np.isfinite(length[order])]:
            q = P[left]
            inside = (cross(a[i], b[i], q) >= 0) & (cross(b[i], c[i], q) >= 0) & (cross(c[i], a[i], q) >= 0)
            inside[[i - 1, i, (i + 1) % len(left)]] = False
            if not inside.any():
                break
        else:  # the outline crosses itself: still close it, as well as possible
            i = order[0]
        triangles.append((before[i], left[i], after[i]))
        left = np.delete(left, i)
    triangles.append(tuple(left))
    return np.array(triangles)


def split_parts(V, F, face_labels):
    """
    Return (parts, n_filled, n_bent, n_open): the parts as a list of (label, vertices, faces),
    how many holes were filled, how many of those were too bent for a flat surface, and how
    many openings are left because the mesh already had a hole there.
    """
    def edges(rim):
        return zip(rim, np.roll(rim, -1))

    already_open = {e for rim in hole_rims(F) for e in edges(rim)}
    parts, n_filled, n_bent, n_open = [], 0, 0, 0
    for label in np.unique(face_labels):
        # keep only the vertices of this part and number them from 0
        used, faces = np.unique(F[face_labels == label], return_inverse=True)
        faces, points = faces.reshape(-1, 3), V[used]
        rims, fill, teeth = hole_rims(faces), [], []
        on_rim = np.unique(np.concatenate(rims)) if rims else np.zeros(0, dtype=int)
        owner = {}  # only triangles with all corners on a rim can be teeth
        for t in np.where(np.isin(faces, on_rim).all(axis=1))[0].tolist():
            a, b, c = faces[t].tolist()
            owner.update({(a, b): t, (b, c): t, (c, a): t})
        move, steps = np.zeros_like(points), 0
        for rim in rims:
            # which edges of the rim come from the cut, and were not open before it?
            cut = [edge not in already_open for edge in edges(used[rim])]
            n_open += not all(cut)
            rim = [p for i, p in enumerate(rim) if cut[i] or cut[i - 1]]
            if len(rim) < 3:
                continue
            P = points[rim]
            center = P.mean(axis=0)
            axes = np.linalg.svd(P - center, full_matrices=False)[2]  # two in the plane, one across
            off_plane = (P - center) @ axes[2]
            edge = np.linalg.norm(P - np.roll(P, 1, axis=0), axis=1).mean()
            if off_plane.std() <= MAX_BEND * edge:
                move[rim] = -off_plane[:, None] * axes[2]
                steps = max(steps, int(np.ceil(2 * np.abs(off_plane).max() / edge)))
            else:
                n_bent += 1
            rim, trimmed = trim_teeth(rim, owner)
            teeth += trimmed
            if len(rim) >= 3:
                fill.append(np.array(rim)[fill_outline((points[rim] - center) @ axes[:2].T)])
        n_filled += len(fill)

        if steps > 0:  # spread the movement of the rims, fading out over a few rings
            fixed = move[on_rim]
            A = vertex_adjacency(faces, len(points))
            n_neighbors = np.asarray(A.sum(axis=1))
            for _ in range(steps):
                move = (A @ move) / n_neighbors
                move[on_rim] = fixed
        faces = np.vstack([np.delete(faces, teeth, axis=0), *fill])
        used, faces = np.unique(faces, return_inverse=True)  # the tips of the teeth are gone
        parts.append((int(label), (points + move)[used], faces.reshape(-1, 3)))
    return parts, n_filled, n_bent, n_open
