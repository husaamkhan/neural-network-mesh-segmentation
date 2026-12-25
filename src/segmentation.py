"""
Turn per-vertex boundary scores into a segmentation whose boundaries are closed.

The model scores each vertex on its own, so a boundary can have gaps (for example
where the surface is flat). This module completes them:

  1. Split the mesh into many small cells, grown from seed vertices spread over the
     mesh. Crossing a strong boundary costs extra, so cell borders follow strong
     boundaries where they exist.
  2. Find which regions the boundary separates, even with gaps: grow the predicted
     boundary outward a little at a time. As it grows, gaps close and the rest of the
     mesh falls apart into separate pieces. The pieces that split apart (kept away
     from the boundary) are the two sides of a cut.
  3. For each such split, find the cheapest cut between the two sides (a minimum cut).
     Cutting along the predicted boundary is cheap, and cutting elsewhere costs more
     per unit length, so the cut follows the boundary and then takes the shortest way
     across any gap to close the loop.
  4. Combine the cuts into segments, clean up small pieces, and smooth the labels so
     the cut through a gap is short instead of jagged.

The result has some cuts people would not make. correction_network.py removes those afterwards.
"""
import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import (breadth_first_order, connected_components, dijkstra,
                                  maximum_flow)


# ---------------------------------------------------------------- helpers
def boundary_strength(logits, thr_logit, scale=1.0):
    """Soft boundary strength in (0, 1): 0.5 at the threshold, near 1 well above it."""
    z = (np.nan_to_num(logits, nan=-50.0, neginf=-50.0, posinf=50.0) - thr_logit) / scale
    return 1.0 / (1.0 + np.exp(-np.clip(z, -50, 50)))


def mesh_edges(V, A):
    """Each edge once: endpoints u < v and the edge lengths."""
    coo = sparse.triu(A).tocoo()
    u, v = coo.row, coo.col
    length = np.linalg.norm(V[u] - V[v], axis=1)
    floor = 1e-9 * (length.mean() if len(length) else 1.0)
    return u, v, np.maximum(length, floor)


def farthest_point_seeds(V, k):
    """k vertices spread evenly over the mesh (greedy farthest point sampling)."""
    n = len(V)
    k = min(k, n)
    seeds = np.empty(k, dtype=np.int64)
    seeds[0] = 0
    d = np.linalg.norm(V - V[0], axis=1)
    for i in range(1, k):
        seeds[i] = int(d.argmax())
        d = np.minimum(d, np.linalg.norm(V - V[seeds[i]], axis=1))
    return np.unique(seeds)


def region_adjacency(label, u, v, length, strength_e):
    """
    For each region, its neighbors and the border between them:
    {region: {neighbor: [sum(length * strength), sum(length)]}}
    The two entries for a pair share one list, so they always agree.
    """
    lu, lv = label[u], label[v]
    m = lu != lv
    a = np.minimum(lu[m], lv[m]).astype(np.int64)
    b = np.maximum(lu[m], lv[m]).astype(np.int64)
    k = int(label.max()) + 1
    uniq, inv = np.unique(a * k + b, return_inverse=True)
    sum_ls = np.bincount(inv, weights=(length * strength_e)[m], minlength=len(uniq))
    sum_l = np.bincount(inv, weights=length[m], minlength=len(uniq))
    adj = {int(r): {} for r in np.unique(label)}
    for key, x, y in zip(uniq, sum_ls, sum_l):
        ra, rb = int(key // k), int(key % k)
        pair = [float(x), float(y)]
        adj[ra][rb] = pair
        adj[rb][ra] = pair
    return adj


class RegionGraph:
    """Regions and their borders, with merging of small regions."""

    def __init__(self, adj, size):
        self.adj = adj
        self.size = dict(size)  # region -> number of vertices
        self.parent = {r: r for r in adj}

    def merge(self, a, b):
        """Merge region b into region a."""
        adj = self.adj
        for c, pair in adj[b].items():
            if c == a:
                continue
            del adj[c][b]
            if c in adj[a]:
                adj[a][c][0] += pair[0]
                adj[a][c][1] += pair[1]
            else:
                adj[a][c] = pair
                adj[c][a] = pair
        adj[a].pop(b, None)
        del adj[b]
        self.size[a] += self.size.pop(b)
        self.parent[b] = a

    def merge_small(self, min_size):
        """Merge each region with fewer than `min_size` vertices into the neighbor it
        shares the longest border with."""
        while True:
            small = [r for r in self.adj if self.size[r] < min_size and self.adj[r]]
            if not small:
                return
            r = min(small, key=lambda x: self.size[x])
            best = max(self.adj[r].items(), key=lambda kv: kv[1][1])[0]
            self.merge(best, r)

    def roots(self, n_regions):
        """For every original region id, the region it ended up in."""
        parent = self.parent

        def find(r):
            while parent[r] != r:
                parent[r] = parent[parent[r]]
                r = parent[r]
            return r

        return np.array([find(r) for r in range(n_regions)])


def merge_small_regions(label, u, v, length, strength_e, min_size):
    """Relabel so that no region has fewer than min_size vertices (when it has neighbors)."""
    size = np.bincount(label)
    regions = RegionGraph(region_adjacency(label, u, v, length, strength_e),
                          {r: int(size[r]) for r in range(len(size)) if size[r] > 0})
    regions.merge_small(min_size)
    roots = regions.roots(len(size))
    _, out = np.unique(roots[label], return_inverse=True)
    return out


def smooth_labels(labels, u, v, weight, iters, own_bias=0.5):
    """
    Each vertex takes the label with the most (weighted) votes from its neighbors.
    Weights are low across strong boundaries, so those stay where they are, while
    jagged cuts through flat areas get shorter and smoother.
    """
    n = len(labels)
    W = sparse.coo_matrix(
        (np.concatenate([weight, weight]), (np.concatenate([u, v]), np.concatenate([v, u]))),
        shape=(n, n),
    ).tocsr()
    k = int(labels.max()) + 1
    rows = np.arange(n)
    for _ in range(iters):
        onehot = sparse.csr_matrix((np.ones(n), (rows, labels)), shape=(n, k))
        votes = (W @ onehot).toarray()
        votes[rows, labels] += own_bias  # a vertex only changes label on a clear majority
        new = votes.argmax(axis=1)
        if (new == labels).all():
            break
        labels = new
    return labels


# ---------------------------------------------------------------- arcs and cuts
def grow(mask, A, rings):
    """Boolean mask grown by `rings` edges along the mesh."""
    v = mask.astype(np.float32)
    for _ in range(rings):
        v = np.minimum(v + A @ v, 1.0)
    return v > 0


def significant_band(A, V, band, min_extent):
    """Keep only connected pieces of the band that are at least min_extent across."""
    idx = np.where(band)[0]
    if len(idx) == 0:
        return band
    n_c, lab = connected_components(A[idx][:, idx], directed=False)
    order = np.argsort(lab, kind="stable")
    bounds = np.searchsorted(lab[order], np.arange(n_c + 1))
    keep = np.zeros(len(band), dtype=bool)
    for c in range(n_c):
        verts = idx[order[bounds[c]:bounds[c + 1]]]
        if np.linalg.norm(V[verts].max(axis=0) - V[verts].min(axis=0)) >= min_extent:
            keep[verts] = True
    return keep


def find_splits(A, band, radii, min_core):
    """
    Grow the band by each radius in turn and look at the connected pieces of what is
    left. Whenever a piece breaks into two or more pieces of at least min_core
    vertices, report them. Returns a list of splits, each a list of vertex index
    arrays (the pieces, largest first).
    """
    n = A.shape[0]
    _, prev = connected_components(A, directed=False)  # pieces before any growing
    grown, r_done, splits = band.copy(), 0, []
    for r in radii:
        if r > r_done:
            grown = grow(grown, A, r - r_done)
            r_done = r
        idx = np.where(~grown)[0]
        if len(idx) == 0:
            break
        n_c, lab = connected_components(A[idx][:, idx], directed=False)
        sizes = np.bincount(lab, minlength=n_c)
        _, first = np.unique(lab, return_index=True)
        parents = {}
        for c in np.where(sizes >= min_core)[0]:
            parents.setdefault(int(prev[idx[first[c]]]), []).append(int(c))
        for kids in parents.values():
            if len(kids) >= 2:
                kids.sort(key=lambda c: -sizes[c])
                splits.append([idx[lab == c] for c in kids])
        label = np.full(n, -1, dtype=np.int64)
        label[idx] = lab
        prev = label
    return splits


def min_cut_sides(n_nodes, ei, ej, cap, side_a, side_b):
    """Cheapest cut separating side_a from side_b. Returns 0/1 per node."""
    S, T = n_nodes, n_nodes + 1
    inf = 10 ** 9
    rows = np.concatenate([ei, ej, np.full(len(side_a), S), side_b])
    cols = np.concatenate([ej, ei, side_a, np.full(len(side_b), T)])
    data = np.concatenate([cap, cap, np.full(len(side_a), inf),
                           np.full(len(side_b), inf)]).astype(np.int32)
    G = sparse.csr_matrix((data, (rows, cols)), shape=(n_nodes + 2, n_nodes + 2))
    flow = maximum_flow(G, S, T).flow
    R = (G - flow).tocoo()
    keep = R.data > 0
    residual = sparse.csr_matrix((np.ones(int(keep.sum())), (R.row[keep], R.col[keep])),
                                 shape=G.shape)
    reached = breadth_first_order(residual, S, directed=True, return_predecessors=False)
    side = np.ones(n_nodes, dtype=np.uint8)
    side[reached[reached < n_nodes]] = 0
    return side


# ---------------------------------------------------------------- main function
def segment_closed(V, A, logits, thr_logit, n_cells=None, max_gap=0.3, min_arc=0.03,
                   cut_penalty=3.0, min_fraction=0.01, smooth_iters=8, scale=1.0,
                   cross_cost=20.0, verbose=True):
    """
    Segmentation with closed boundaries from per-vertex boundary scores.
      V, A:          vertex positions and vertex adjacency matrix
      logits:        boundary score per vertex (higher = more likely a boundary)
      thr_logit:     score at which a vertex counts as boundary
      n_cells:       number of small starting cells (default depends on mesh size)
      max_gap:       the largest gap in a boundary that may be closed, as a fraction
                     of the mesh size. Larger closes bigger gaps but risks splitting
                     parts that a human would not split
      min_arc:       pieces of boundary smaller than this fraction of the mesh size
                     are ignored
      cut_penalty:   how much more a cut costs where the boundary is weak than where
                     it is strong. Higher = cuts stick closer to the predicted boundary
      min_fraction:  segments smaller than this share of all vertices are merged away
      smooth_iters:  rounds of label smoothing (0 = off)
      scale:         how sharply strength rises around the threshold, in score units
      cross_cost:    extra cost of crossing a strong boundary while growing cells
    Returns an integer segment label per vertex.
    """
    n = len(V)
    s = boundary_strength(logits, thr_logit, scale)
    u, v, length = mesh_edges(V, A)
    s_e = 0.5 * (s[u] + s[v])
    min_n = max(1, int(min_fraction * n))
    diag = float(np.linalg.norm(V.max(axis=0) - V.min(axis=0)))

    # 1. small cells, where crossing a strong boundary is expensive
    if n_cells is None:
        n_cells = int(min(4000, max(300, n // 8)))
    seeds = farthest_point_seeds(V, n_cells)
    n_comp, comp = connected_components(A, directed=False)
    covered = np.zeros(n_comp, dtype=bool)
    covered[comp[seeds]] = True
    if not covered.all():  # every separate piece of the mesh needs a seed
        _, first = np.unique(comp, return_index=True)
        seeds = np.unique(np.concatenate([seeds, first[~covered]]))
    cost = sparse.csr_matrix((length * (1.0 + cross_cost * s_e), (u, v)), shape=(n, n))
    _, _, nearest = dijkstra(cost, directed=False, indices=seeds, min_only=True,
                             return_predecessors=True)
    lut = np.full(n, -1, dtype=np.int64)
    lut[seeds] = np.arange(len(seeds))
    cell = lut[nearest]
    n_cell = len(seeds)

    # 2. which regions does the boundary separate, even with gaps?
    band = significant_band(A, V, s >= 0.5, min_arc * diag)
    r_max = int(max_gap * diag / (2.0 * length.mean()))
    radii = sorted({r for r in (0, 1, 2, 3, 4, 5, 6, 8, 10, 12, 14, 16, 20, 24, 28, 32, 40, 48, 64)
                    if r <= r_max} | {r_max})
    splits = find_splits(A, band, radii, min_n)

    # 3. for each split, the cheapest closed cut between a piece and the others
    adj = region_adjacency(cell, u, v, length, s_e)
    pairs = [(a, b, pair) for a, nbrs in adj.items() for b, pair in nbrs.items() if a < b]
    ei = np.array([p[0] for p in pairs], dtype=np.int64)
    ej = np.array([p[1] for p in pairs], dtype=np.int64)
    sum_ls = np.array([p[2][0] for p in pairs])
    sum_l = np.array([p[2][1] for p in pairs])
    # cutting a border costs its length, plus a penalty for the part that is not strong
    cap_float = sum_l + cut_penalty * (sum_l - sum_ls)
    cap = np.maximum(1, np.round(cap_float * (1000.0 / max(np.median(cap_float), 1e-12))))
    cap = np.minimum(cap, 10 ** 6).astype(np.int64)

    cut_bits = []
    for pieces in splits:
        counts = [np.bincount(cell[p], minlength=n_cell) for p in pieces]
        for k in range(1, len(pieces)):  # each piece except the largest, against the rest
            own = counts[k]
            rest = sum(c for i, c in enumerate(counts) if i != k)
            side_a = np.where((own > 0) & (rest == 0))[0]
            side_b = np.where((rest > 0) & (own == 0))[0]
            if len(side_a) and len(side_b):
                cut_bits.append(min_cut_sides(n_cell, ei, ej, cap, side_a, side_b))
    if cut_bits:
        _, cell_label = np.unique(np.column_stack(cut_bits), axis=0, return_inverse=True)
        labels = cell_label.ravel()[cell]
    else:
        labels = np.zeros(n, dtype=np.int64)
    n_cut = int(labels.max()) + 1

    # 4. clean up: merge small pieces, smooth the cuts, split disconnected parts
    labels = merge_small_regions(labels, u, v, length, s_e, min_n)
    if smooth_iters > 0:
        labels = smooth_labels(labels, u, v, 1.0 - 0.95 * s_e, smooth_iters)
    same = labels[u] == labels[v]
    G = sparse.coo_matrix((np.ones(int(same.sum())), (u[same], v[same])), shape=(n, n))
    _, piece = connected_components(G, directed=False)
    labels = merge_small_regions(piece, u, v, length, s_e, min_n)

    if verbose:
        print(f"closed segmentation: {n_cell} cells, {len(splits)} splits, {len(cut_bits)} cuts, "
              f"{n_cut} pieces from cuts, {int(labels.max()) + 1} segments after cleanup")
    return labels
