"""
Correct a finished segmentation by removing the cuts people would not make.

Closing the loops (segmentation.py) proposes more cuts than people would make: some were
made up while closing gaps, others follow surface detail such as hair. This module looks
at each cut as a whole, scores it from 0 (nobody would cut here) to 1 (everybody would),
and merges the two segments of the lowest scoring cut until every cut left is good enough.

The score comes from a small network trained on how often people separated the two sides.
Without a network (older models), the score is just the share of predicted boundary along
the cut.
"""
import numpy as np
import torch
from torch import nn

from segmentation import boundary_strength, mesh_edges

HIDDEN = 32
MEMBERS = 5  # networks trained from different random starts, scores averaged
N_BINS = 10  # histogram of boundary strength along a cut
DIRECTIONAL = slice(18, 24)  # where feature_names() has the wider directional features


# ---------------------------------------------------------------- describing cuts
def part_sums(labels, V, F, A, x, logits, thr):
    """
    Everything the cut features need, as sums, so that merging two segments is just adding.
      x: the model's input features for the mesh, before standardizing. Uses the base
         values (first three columns) and the wider directional features (DIRECTIONAL)
    Returns (parts, borders):
      parts:   (k, 12) sums over each segment, weighted by surface area
      borders: (k, k, 22) sums over each border, weighted by length
    """
    k, n = int(labels.max()) + 1, len(V)
    diag = np.linalg.norm(V.max(axis=0) - V.min(axis=0))
    P = (V - V.mean(axis=0)) / diag
    strength = boundary_strength(logits, thr)
    log_thickness = np.log(np.maximum(x[:, 2], 1e-3))

    corners = P[F]
    area = np.linalg.norm(np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), axis=1)
    weight = np.bincount(F.ravel(), np.repeat(area, 3), n)
    weight = weight / weight.sum()
    products = np.stack([P[:, a] * P[:, b] for a, b in ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))], axis=1)
    parts = np.zeros((k, 12))
    np.add.at(parts, labels, np.column_stack(
        [np.ones(n), log_thickness, strength, P, products]) * weight[:, None])

    u, v, length = mesh_edges(V, A)
    cut = labels[u] != labels[v]
    u, v, length = u[cut], v[cut], length[cut] / diag
    s = 0.5 * (strength[u] + strength[v])
    shape = np.column_stack([np.clip(x[:, :2], -200, 200), log_thickness, x[:, DIRECTIONAL]])
    bins = np.eye(N_BINS)[np.minimum((s * N_BINS).astype(int), N_BINS - 1)]
    values = np.column_stack([np.ones(len(u)), s, s > 0.5, bins, 0.5 * (shape[u] + shape[v])])
    borders = np.zeros((k, k, values.shape[1]))
    np.add.at(borders, (labels[u], labels[v]), values * length[:, None])
    return parts, borders + borders.transpose(1, 0, 2)


def cut_features(parts, borders, alive):
    """
    One row per cut between two segments that still exist (alive). Returns (features, a, b)
    where a is the smaller segment. The first column is the support of the cut: the
    boundary strength averaged along it.
    """
    ids = np.where(alive)[0]
    length = borders[ids][:, ids, 0]
    a, b = np.nonzero(np.triu(length, 1) > 0)
    if len(a) == 0:
        return np.zeros((0, 1)), ids[a], ids[b]
    area = parts[ids, 0] + 1e-12
    swap = area[a] > area[b]
    a, b = np.where(swap, b, a), np.where(swap, a, b)

    # each segment: thickness, how much red is inside it, center, and how stretched it is
    thickness, red_inside = parts[ids, 1] / area, parts[ids, 2] / area
    center, second = parts[ids, 3:6] / area[:, None], parts[ids, 6:] / area[:, None]
    cov = np.zeros((len(ids), 3, 3))
    for m, (i, j) in enumerate(((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))):
        cov[:, i, j] = cov[:, j, i] = second[:, m] - center[:, i] * center[:, j]
    axes = np.sqrt(np.maximum(np.linalg.eigvalsh(cov), 1e-10))
    long_, flat = np.log(axes[:, 2] / axes[:, 1]), np.log(axes[:, 1] / axes[:, 0])

    # each cut: how strong and complete the red is, its length, the surface along it
    q = borders[ids[a], ids[b]]
    size = q[:, 0]
    support = q[:, 1] / size
    filled = np.cumsum(q[:, 3:3 + N_BINS], axis=1) / size[:, None]
    along = q[:, 3 + N_BINS:] / size[:, None]
    perimeter, n_neighbors = length.sum(axis=1), (length > 0).sum(axis=1)

    # does another segment look like the smaller one (the other arm, another curl)?
    similar = np.exp(-(np.abs(np.log(area[:, None] / area))
                       + 3 * np.abs(thickness[:, None] - thickness)))
    np.fill_diagonal(similar, 0)
    similar = similar[a]
    similar[np.arange(len(a)), b] = 0

    X = np.column_stack([
        support, q[:, 2] / size, *((filled < f).sum(axis=1) / N_BINS for f in (0.1, 0.5, 0.9)),
        np.log(size), np.log(size / np.sqrt(area[a])), np.log(size / np.sqrt(area[b])),
        size / perimeter[a], size / perimeter[b],
        np.log(area[a]), np.log(area[b]), thickness[a], thickness[b],
        thickness[a] - thickness[b], np.abs(thickness[a] - thickness[b]),
        along[:, 2] - thickness[a], along[:, 2] - thickness[b],
        red_inside[a], red_inside[b], support - red_inside[a], support - red_inside[b],
        long_[a], flat[a], long_[b], flat[b], np.linalg.norm(center[a] - center[b], axis=1),
        similar.max(axis=1), (similar > 0.5).sum(axis=1), np.full(len(a), np.log(len(ids))),
        support - support.mean(), n_neighbors[a], n_neighbors[b], along])
    return X, ids[a], ids[b]


def _merge(a, b, alive, *tables):
    """Merge segment b into a. Each (k, k, ...) or (k, ...) table holds sums, so add them."""
    for t in tables:
        t[a] += t[b]
        if t.ndim > 2:
            t[:, a] += t[:, b]
            t[a, a] = t[b] = t[:, b] = 0
    alive[b] = False


# ---------------------------------------------------------------- removing cuts
def score_cuts(net, X):
    """Score per cut, 0 to 1. net comes from train_correction_network, or None for support only."""
    if net is None:
        return X[:, 0]
    h0 = np.clip((X - net["mean"]) / net["std"], -6, 6)
    total = 0.0
    for (w1, b1), (w2, b2) in net["members"]:
        total = total + (np.maximum(h0 @ w1.T + b1, 0) @ w2.T + b2)[:, 0]
    return 1.0 / (1.0 + np.exp(-total / len(net["members"])))


def remove_cuts(labels, sums, net, level):
    """
    Merge segments across the lowest scoring cut, score again, and repeat until every cut
    scores at least `level` (0 keeps all).  sums: from part_sums()
    """
    parts, borders = (t.copy() for t in sums)
    alive = np.ones(len(parts), dtype=bool)
    owner = np.arange(len(parts))
    while level > 0:
        X, a, b = cut_features(parts, borders, alive)
        if len(a) == 0:
            break
        score = score_cuts(net, X)
        i = int(score.argmin())
        if score[i] >= level:
            break
        _merge(a[i], b[i], alive, parts, borders)
        owner[owner == b[i]] = a[i]
    return np.unique(owner[labels], return_inverse=True)[1]


# ---------------------------------------------------------------- training
def separation(face_labels, humans, k):
    """(k, k) share of face pairs from two segments that people put in different parts."""
    size = np.bincount(face_labels, minlength=k).astype(float)
    together = np.zeros((k, k))
    for h in humans:
        c = np.zeros((k, int(h.max()) + 1))
        np.add.at(c, (face_labels, h), 1)
        together += c @ c.T / len(humans)
    return 1.0 - together / np.maximum(np.outer(size, size), 1)


def cut_examples(sums, separated, rng, repeats=4):
    """
    Training examples from one segmentation: its cuts, and the cuts left after merging in
    a mostly sensible but random order, as the network meets those too.
    Returns (features, target, weight), with weights that sum to 1.
    """
    out = []
    for _ in range(repeats):
        parts, borders = (t.copy() for t in sums)
        pairs = np.outer(parts[:, 0], parts[:, 0]) + 1e-24
        target = np.stack([pairs * separated, pairs], axis=2)
        alive = np.ones(len(parts), dtype=bool)
        noise = rng.choice([0.1, 0.3, 0.6])
        while True:
            X, a, b = cut_features(parts, borders, alive)
            if len(a) == 0:
                break
            y = target[a, b, 0] / target[a, b, 1]
            out.append((X, y, np.sqrt(parts[a, 0] * parts[b, 0])))
            if alive.sum() <= 2:
                break
            i = int((y + rng.normal(0, noise, len(y))).argmin())
            _merge(a[i], b[i], alive, parts, borders, target)
    if not out:
        return None
    X, y, w = (np.concatenate([o[j] for o in out]).astype(np.float32) for j in range(3))
    return X, y, w / w.sum()


def train_correction_network(train, val, seed, epochs=60, patience=8):
    """train, val: lists of cut_examples() results. Returns the network for score_cuts()."""
    (X, y, w), (Xv, yv, wv) = ([np.concatenate([e[j] for e in part]) for j in range(3)]
                               for part in (train, val))
    mean, std = X.mean(axis=0), X.std(axis=0) + 1e-6
    X, Xv = (torch.from_numpy(np.clip((q - mean) / std, -6, 6).astype(np.float32)) for q in (X, Xv))
    y, yv = torch.from_numpy(y), torch.from_numpy(yv)
    w, wv = torch.from_numpy(w / w.mean()), torch.from_numpy(wv / wv.mean())

    def loss_fn(net, x, target, weight):
        return (weight * nn.functional.binary_cross_entropy_with_logits(
            net(x).squeeze(1), target, reduction="none")).mean()

    members, losses = [], []
    for m in range(MEMBERS):
        torch.manual_seed(seed + m)
        net = nn.Sequential(nn.Linear(X.shape[1], HIDDEN), nn.ReLU(), nn.Dropout(0.2),
                            nn.Linear(HIDDEN, 1))
        opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-2)
        best, best_state, bad = float("inf"), None, 0
        for _ in range(epochs):
            net.train()
            order = torch.randperm(len(X))
            for s in range(0, len(X), 2048):
                i = order[s:s + 2048]
                opt.zero_grad()
                loss_fn(net, X[i], y[i], w[i]).backward()
                opt.step()
            net.eval()
            with torch.no_grad():
                loss = loss_fn(net, Xv, yv, wv).item()
            if loss < best:
                best, bad = loss, 0
                best_state = [(layer.weight.detach().numpy().astype(float).copy(),
                               layer.bias.detach().numpy().astype(float).copy())
                              for layer in (net[0], net[3])]
            else:
                bad += 1
                if bad >= patience:
                    break
        members.append(best_state)
        losses.append(best)
    print(f"  {len(X)} training examples, val loss {np.mean(losses):.4f} ({MEMBERS} networks)")
    return {"mean": mean, "std": std, "members": members}
