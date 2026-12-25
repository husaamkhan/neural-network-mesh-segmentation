"""
Train, validate and test a per-vertex mesh boundary classifier
on the Princeton Segmentation Benchmark.

Input:  per-vertex features: max and min principal curvature and local thickness, plus how each differs
        from the surrounding vertices at two scales (see build_features)
Target: fraction of human segmentations that put a boundary at the vertex (0 to 1),
        optionally blurred over neighboring vertices (--blur-rings)
Model:  inputs -> hidden (ReLU) -> 1, trained with Adam and BCEWithLogitsLoss

Evaluation reports strict per-vertex metrics and tolerant metrics, where a
prediction within --tol-rings edges of a true boundary counts as a match.

The cutoff saved with the model is the one whose finished segmentations are closest
to the human ones on the validation meshes. To redo only that step for an existing
model, run: python src/train.py --tune-only
"""
import argparse
import multiprocessing
import os
import random
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import torch
from scipy import sparse
from scipy.stats import rankdata
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from feature_processing import (base_values, build_features, feature_names,
                                principal_curvatures_scaled, vertex_adjacency)
from segmentation import segment_closed

ROOT = Path(__file__).resolve().parent.parent
MESH_DIR = ROOT / "dataset" / "meshes"
SEG_DIR = ROOT / "dataset" / "segmentations" / "Benchmark"
CACHE_DIR = ROOT / "dataset" / "cache"
MODEL_PATH = ROOT / "models" / "boundary_mlp.pt"
DIAG_DIR = ROOT / "diagnostics"

# Share of vertices predicted as boundary, tried when searching for a threshold
SWEEP_FRACTIONS = [0.002, 0.005, 0.01, 0.02, 0.03, 0.05, 0.08, 0.12, 0.20]
# The same, when choosing the cutoff used for segmentation. Closing loops works best with
# a more generous boundary than exact vertex matching does
SEG_SWEEP_FRACTIONS = [0.03, 0.05, 0.07, 0.09, 0.11, 0.13, 0.16, 0.20]


# ---------------------------------------------------------------- features
def compute_features(off_path):
    """
    Return (faces, features).
      faces:    (m, 3) int array
      features: (n, 2) float32 array, columns = [mean curvature, local thickness]
    """
    import feature_processing as fp

    _, F, curv, thick = fp.load_mesh_data(str(off_path))
    return F, np.column_stack([curv, thick]).astype(np.float32)


# ---------------------------------------------------------------- labels
def boundary_target(faces, n_verts, seg_dir):
    """Fraction of .seg files in which each vertex touches faces from 2+ segments."""
    hits = np.zeros(n_verts, dtype=np.float32)
    used = 0
    verts = faces.reshape(-1)
    for seg in sorted(seg_dir.glob("*.seg")):
        labels = np.loadtxt(seg, dtype=np.int64)
        if labels.shape[0] != faces.shape[0]:
            print(f"  skip {seg}: {labels.shape[0]} labels vs {faces.shape[0]} faces")
            continue
        face_labels = np.repeat(labels, 3)  # lines up with verts
        lo = np.full(n_verts, np.iinfo(np.int64).max)
        hi = np.full(n_verts, np.iinfo(np.int64).min)
        np.minimum.at(lo, verts, face_labels)
        np.maximum.at(hi, verts, face_labels)
        hits += hi > lo  # unreferenced vertices have hi < lo, so they count as 0
        used += 1
    return hits / used if used else None


# ---------------------------------------------------------------- mesh graph
def read_mesh(mesh_id):
    """Return (vertices, faces) for a mesh."""
    import igl

    return igl.read_triangle_mesh(str(MESH_DIR / f"{mesh_id}.off"))


def blur_target(y, A, rings):
    """Average each vertex's target with its neighbors, repeated `rings` times."""
    deg = np.asarray(A.sum(axis=1)).ravel()
    out = y.astype(np.float32)
    for _ in range(rings):
        out = (out + A @ out) / (1.0 + deg)
    return out.astype(np.float32)


def dilate(mask, A, rings):
    """Boolean mask grown by `rings` edges along the mesh."""
    v = mask.astype(np.float32)
    for _ in range(rings):
        v = np.minimum(v + A @ v, 1.0)
    return v > 0


# ---------------------------------------------------------------- data
def category(mesh_id):
    return (mesh_id - 1) // 20  # benchmark groups meshes in blocks of 20 per category


def load_mesh(mesh_id):
    """Return (x, y) for one mesh, computing and caching on first use."""
    cache = CACHE_DIR / f"{mesh_id}.npz"
    if cache.exists():
        d = np.load(cache)
        return d["x"], d["y"]
    try:
        faces, x = compute_features(MESH_DIR / f"{mesh_id}.off")
    except Exception as e:  # e.g. thickness grid too large
        print(f"  mesh {mesh_id}: feature computation failed ({e}), skipped")
        return None
    y = boundary_target(faces, x.shape[0], SEG_DIR / str(mesh_id))
    if y is None:
        print(f"  mesh {mesh_id}: no usable .seg files, skipped")
        return None
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    # Write to a temp file first so an interrupted run never leaves a broken cache file
    tmp = CACHE_DIR / f"{mesh_id}.tmp.npz"
    np.savez(tmp, x=x, y=y)
    os.replace(tmp, cache)
    return x, y


def _cache_one(mesh_id):
    """Worker: compute and cache one mesh. Returns (mesh_id, success)."""
    return mesh_id, load_mesh(mesh_id) is not None


def load_curvatures(mesh_id, V, F):
    """Return (n, 2) array [max, min principal curvature], computing and caching on first use."""
    path = CACHE_DIR / f"{mesh_id}.pc.npy"
    if path.exists():
        pc = np.load(path)
        if len(pc) == len(V):
            return pc
    pc = np.column_stack(principal_curvatures_scaled(V, F)).astype(np.float32)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    tmp = CACHE_DIR / f"{mesh_id}.pc.tmp.npy"
    np.save(tmp, pc)
    os.replace(tmp, path)
    return pc


def _curvature_one(mesh_id):
    """Worker: compute and cache principal curvatures for one mesh."""
    V, F = read_mesh(mesh_id)
    load_curvatures(mesh_id, V, F)
    return mesh_id


def _run_pool(func, todo, workers, label):
    done = 0
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futures = [ex.submit(func, i) for i in todo]
        for fut in as_completed(futures):
            out = fut.result()
            mesh_id, ok = out if isinstance(out, tuple) else (out, True)
            done += 1
            print(f"  [{done}/{len(todo)}] mesh {mesh_id} {label if ok else 'skipped'}")


def build_cache(ids, workers):
    """Compute and cache thickness features and principal curvatures, in parallel."""
    # Stop each worker's math libraries from also spawning threads (avoids oversubscription)
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(var, "1")
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    todo = [i for i in ids if not (CACHE_DIR / f"{i}.npz").exists()]
    if todo:
        print(f"computing thickness for {len(todo)} meshes with {workers} workers...")
        _run_pool(_cache_one, todo, workers, "ok")
    else:
        print("all thickness features already cached")

    todo = [i for i in ids if (CACHE_DIR / f"{i}.npz").exists()
            and not (CACHE_DIR / f"{i}.pc.npy").exists()]
    if todo:
        print(f"computing principal curvatures for {len(todo)} meshes with {workers} workers...")
        _run_pool(_curvature_one, todo, workers, "ok")
    else:
        print("all principal curvatures already cached")


def split_ids(ids, seed, train_frac=0.7, val_frac=0.15):
    """Split meshes per category so every split has every category."""
    by_cat = {}
    for i in ids:
        by_cat.setdefault(category(i), []).append(i)
    rng = random.Random(seed)
    train, val, test = [], [], []
    for _, group in sorted(by_cat.items()):
        rng.shuffle(group)
        n_tr = round(len(group) * train_frac)
        n_va = round(len(group) * val_frac)
        train += group[:n_tr]
        val += group[n_tr:n_tr + n_va]
        test += group[n_tr + n_va:]
    return train, val, test


def stack(ids, name, blur_rings, keep_graph, use_neighbors):
    """
    Load all meshes in `ids` into one set of arrays.
      x:   features (see build_features)   y:  raw target (used for all metrics)
      yt:  training target (raw target, blurred over neighbors if blur_rings > 0)
      cat: category per vertex   A:  block-diagonal vertex adjacency (if keep_graph)
    """
    xs, ys, yts, cats, graphs = [], [], [], [], []
    dropped = 0
    for i in ids:
        out = load_mesh(i)
        if out is None:
            continue
        x, y = out
        V, faces = read_mesh(i)
        n = len(V)
        if n != len(x):
            print(f"  mesh {i}: {n} vertices in file vs {len(x)} cached, skipped")
            continue
        A = vertex_adjacency(faces, n)
        yt = blur_target(y, A, blur_rings) if blur_rings > 0 else y
        pc = load_curvatures(i, V, faces)
        x = base_values(x[:, 1], pc[:, 0], pc[:, 1])  # cached column 1 is thickness
        ok = np.isfinite(x).all(axis=1)  # drop vertices with NaN/inf features
        dropped += int((~ok).sum())
        x = build_features(V, A, x, use_neighbors)
        xs.append(x[ok])
        ys.append(y[ok])
        yts.append(yt[ok])
        cats.append(np.full(ok.sum(), category(i)))
        if keep_graph:
            graphs.append(A if ok.all() else A[ok][:, ok])
    data = {
        "x": np.concatenate(xs),
        "y": np.concatenate(ys),
        "yt": np.concatenate(yts),
        "cat": np.concatenate(cats),
        "A": sparse.block_diag(graphs, format="csr") if keep_graph else None,
    }
    print(f"  {name}: {len(xs)} meshes, {len(data['y'])} vertices, "
          f"{dropped} dropped (non-finite features)")
    return data


# ---------------------------------------------------------------- metrics
def prf(pred, true):
    """Precision, recall, F1 for boolean numpy arrays."""
    tp = (pred & true).sum().item()
    fp = (pred & ~true).sum().item()
    fn = (~pred & true).sum().item()
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f


def tolerant_prf(pred, true, A, rings):
    """
    Precision, recall, F1 where near misses count as matches.
      precision: share of predicted vertices within `rings` edges of a true boundary vertex
      recall:    share of true boundary vertices within `rings` edges of a predicted vertex
    """
    true_near = dilate(true, A, rings)
    pred_near = dilate(pred, A, rings)
    n_pred, n_true = int(pred.sum()), int(true.sum())
    p = (pred & true_near).sum().item() / n_pred if n_pred else 0.0
    r = (true & pred_near).sum().item() / n_true if n_true else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f


def curve_metrics(scores, true, quick=False):
    """
    Threshold-free metrics for a score per vertex (higher = more likely boundary).
      ap:       average precision (area under the precision-recall curve).
                A model with no skill gets about the base rate.
      auc:      ROC AUC. 0.5 means no skill, 1.0 is perfect.
      best_f1:  highest F1 over all possible thresholds, and best_thr the score for it.
    """
    n, n_pos = len(true), int(true.sum())
    if n_pos == 0 or n_pos == n:
        nan = float("nan")
        return {"ap": nan, "auc": nan, "best_f1": nan, "best_thr": nan}
    order = np.argsort(-scores, kind="stable")
    t = true[order]
    tp = np.cumsum(t)
    precision = tp / np.arange(1, n + 1)
    ap = float(precision[t].sum() / n_pos)
    if quick:
        return {"ap": ap}
    recall = tp / n_pos
    f1 = 2 * precision * recall / (precision + recall + 1e-12)
    b = int(f1.argmax())
    auc = (rankdata(scores)[true].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * (n - n_pos))
    return {"ap": ap, "auc": float(auc), "best_f1": float(f1[b]),
            "best_thr": float(scores[order[b]])}


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


# ---------------------------------------------------------------- model / training
def make_model(hidden, n_inputs):
    if hidden == 0:  # logistic regression baseline
        return nn.Linear(n_inputs, 1)
    return nn.Sequential(nn.Linear(n_inputs, hidden), nn.ReLU(), nn.Linear(hidden, 1))


@torch.no_grad()
def predict_logits(model, x, device, batch=65536):
    model.eval()
    out = [model(torch.from_numpy(x[i:i + batch]).to(device)).squeeze(1).cpu()
           for i in range(0, len(x), batch)]
    return torch.cat(out).numpy()


def evaluate(model, x, yt, loss_fn, device):
    logits = predict_logits(model, x, device)
    loss = loss_fn(torch.from_numpy(logits).to(device), torch.from_numpy(yt).to(device))
    return loss.item(), logits


def fit(model, data, loss_fn, device, args, verbose=True):
    """
    Train with Adam and early stopping on validation loss. Loads the best weights.
    data = (x_train, target_train, x_val, target_val, raw_target_val)
    """
    x_tr, yt_tr, x_va, yt_va, y_va = data
    true_va = y_va >= 0.5
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    loader = DataLoader(TensorDataset(torch.from_numpy(x_tr), torch.from_numpy(yt_tr)),
                        batch_size=args.batch_size, shuffle=True)

    best_loss, best_state, bad_epochs = float("inf"), None, 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0.0
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            loss = loss_fn(model(xb).squeeze(1), yb)
            loss.backward()
            opt.step()
            total += loss.item() * len(xb)
        train_loss = total / len(x_tr)

        val_loss, logits = evaluate(model, x_va, yt_va, loss_fn, device)
        if verbose:
            p, r, f = prf(logits >= 0, true_va)  # logit >= 0 is probability >= 0.5
            ap = curve_metrics(logits, true_va, quick=True)["ap"]
            print(f"epoch {epoch:3d}  train {train_loss:.4f}  val {val_loss:.4f}  "
                  f"strict P {p:.3f} R {r:.3f} F1 {f:.3f}  AP {ap:.4f}")

        if val_loss < best_loss:
            best_loss, bad_epochs = val_loss, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad_epochs += 1
            if bad_epochs >= args.patience:
                if verbose:
                    print(f"early stop, best val loss {best_loss:.4f}")
                break

    model.load_state_dict(best_state)
    return best_state


# ---------------------------------------------------------------- diagnostics
def base_rate_report(splits, blurred=None):
    print("\n=== BASE RATES (share of vertices that are boundaries) ===")
    for name, y in splits.items():
        print(f"  {name:5s} vertices {len(y):9d}  mean target {y.mean():.4f}  "
              f"target > 0: {(y > 0).mean():.4f}  target >= 0.5: {(y >= 0.5).mean():.4f}")
    print("  'true boundary' in all metrics below means raw target >= 0.5")
    if blurred is not None:
        print(f"  training target after blurring: mean {blurred.mean():.4f}")


def feature_report(x, y, names):
    """Compare feature distributions for boundary vs non-boundary vertices (train)."""
    print("\n=== FEATURE DISTRIBUTIONS, train set (percentiles) ===")
    true = y >= 0.5
    qs = [5, 25, 50, 75, 95]
    for j, name in enumerate(names):
        print(f"  {name}:")
        for label, mask in (("boundary", true), ("non-boundary", ~true)):
            vals = np.percentile(x[mask, j], qs)
            print(f"    {label:13s}" + "  ".join(f"p{q}={v:9.3f}" for q, v in zip(qs, vals)))
    print("  If the boundary and non-boundary rows are nearly the same, that feature "
          "alone cannot separate them.")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("  (matplotlib not installed, skipping histogram image)")
        return
    ncols = min(4, len(names))
    nrows = -(-len(names) // ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(4 * ncols, 3.5 * nrows), squeeze=False)
    axes = axes.ravel()
    for ax in axes[len(names):]:
        ax.axis("off")
    for j, ax in enumerate(axes[:len(names)]):
        lo, hi = np.percentile(x[:, j], [1, 99])
        bins = np.linspace(lo, hi, 80)
        ax.hist(x[~true, j], bins=bins, density=True, histtype="step", label="non-boundary")
        ax.hist(x[true, j], bins=bins, density=True, histtype="step", label="boundary")
        ax.set_xlabel(names[j], fontsize=7)
        ax.legend(fontsize=7)
    fig.tight_layout()
    DIAG_DIR.mkdir(parents=True, exist_ok=True)
    path = DIAG_DIR / "feature_hist.png"
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print(f"  saved histograms to {path}")


def single_feature_report(x, y, name, names):
    """How well does each feature alone rank boundary vertices?"""
    print(f"\n=== SINGLE-FEATURE BASELINES ({name} set, strict) ===")
    true = y >= 0.5
    print(f"  base rate {true.mean():.4f} (AP of a model with no skill is about this)")
    for j, fname in enumerate(names):
        best = max(
            ((curve_metrics(sign * x[:, j], true), sign) for sign in (1, -1)),
            key=lambda t: t[0]["ap"],
        )
        m, sign = best
        direction = "high" if sign > 0 else "low"
        print(f"  {fname:52s} ({direction} = boundary)  AP {m['ap']:.4f}  AUC {m['auc']:.3f}")


def split_report(name, logits, y):
    """Strict per-vertex results."""
    true = y >= 0.5
    base = true.mean()
    m = curve_metrics(logits, true)
    p, r, f = prf(logits >= 0, true)
    print(f"  {name:5s} base {base:.4f} | at 0.5: P {p:.3f} R {r:.3f} F1 {f:.3f} | "
          f"AP {m['ap']:.4f} ({m['ap'] / base:.1f}x base) AUC {m['auc']:.3f} | "
          f"best F1 {m['best_f1']:.3f}")
    return m


def tolerant_ap(logits, y, A, rings):
    """AP where a vertex counts as positive if it is within `rings` edges of a true boundary."""
    near = dilate(y >= 0.5, A, rings)
    return curve_metrics(logits, near, quick=True)["ap"], near.mean()


def threshold_sweep(logits, y, A, rings):
    """Tolerant precision/recall/F1 when the top `frac` of vertices are predicted as boundary."""
    true = y >= 0.5
    rows = []
    for frac in SWEEP_FRACTIONS:
        thr = float(np.quantile(logits, 1 - frac))
        p, r, f = tolerant_prf(logits >= thr, true, A, rings)
        rows.append((frac, thr, p, r, f))
    return rows


def tolerant_section(title, val_logits, test_logits, va, te, rings, show_table):
    """Pick a threshold on validation by tolerant F1, then report it on test. Returns threshold."""
    print(f"\n=== {title} (match = within {rings} rings) ===")
    rows = threshold_sweep(val_logits, va["y"], va["A"], rings)
    if show_table:
        print("  validation sweep (top share of vertices flagged as boundary):")
        print("    flagged   prob thr   tol P   tol R   tol F1")
        for frac, thr, p, r, f in rows:
            print(f"    {frac:7.3f}   {sigmoid(thr):8.3f}  {p:6.3f}  {r:6.3f}  {f:7.3f}")
    frac, thr, _, _, val_f = max(rows, key=lambda r: r[4])
    print(f"  chosen on validation: flag top {frac:.3f}, probability threshold "
          f"{sigmoid(thr):.3f}, tolerant F1 {val_f:.3f}")

    true = te["y"] >= 0.5
    pred = test_logits >= thr
    sp, sr, sf = prf(pred, true)
    tp, tr, tf = tolerant_prf(pred, true, te["A"], rings)
    print(f"  test, strict:   P {sp:.3f}  R {sr:.3f}  F1 {sf:.3f}")
    print(f"  test, tolerant: P {tp:.3f}  R {tr:.3f}  F1 {tf:.3f}   "
          f"(flagged {pred.mean():.4f} of vertices)")
    va_ap, va_base = tolerant_ap(val_logits, va["y"], va["A"], rings)
    te_ap, te_base = tolerant_ap(test_logits, te["y"], te["A"], rings)
    print(f"  tolerant AP (positives = vertices near a true boundary): "
          f"val {va_ap:.4f} (base {va_base:.4f}), test {te_ap:.4f} (base {te_base:.4f})")
    return thr


# ---------------------------------------------------------------- segmentation cutoff
def rand_error(a, b):
    """1 - Rand index: share of face pairs that two labelings group differently (0 = same)."""
    n, k = len(a), int(b.max()) + 1
    both = np.bincount(a * k + b).astype(float)
    na, nb = np.bincount(a).astype(float), np.bincount(b).astype(float)
    return ((na ** 2).sum() + (nb ** 2).sum() - 2 * (both ** 2).sum()) / (n * (n - 1))


def mesh_logits(model, ckpt, mesh_id, device):
    """Boundary score per vertex from the cached features (-inf where features are not finite)."""
    x, _ = load_mesh(mesh_id)
    V, F = read_mesh(mesh_id)
    raw = base_values(x[:, 1], *load_curvatures(mesh_id, V, F).T)
    ok = np.isfinite(raw).all(axis=1)
    x = build_features(V, vertex_adjacency(F, len(V)), raw, ckpt["use_neighbors"])
    x = ((x - ckpt["mean"]) / ckpt["std"]).astype(np.float32)
    logits = np.full(len(x), -np.inf, dtype=np.float32)
    logits[ok] = predict_logits(model, x[ok], device)
    return logits


def _segmentation_errors(job):
    """Worker: mean Rand error against all human segmentations, for each threshold."""
    mesh_id, logits, thresholds = job
    V, F = read_mesh(mesh_id)
    A = vertex_adjacency(F, len(V))
    humans = [np.loadtxt(p, dtype=np.int64) for p in sorted((SEG_DIR / str(mesh_id)).glob("*.seg"))]
    humans = [np.unique(h, return_inverse=True)[1] for h in humans if len(h) == len(F)]
    errors = []
    for thr in thresholds:
        a, b, c = segment_closed(V, A, logits, thr, verbose=False)[F].T
        faces = np.where(b == c, b, a)  # majority label of the face's three vertices
        errors.append(np.mean([rand_error(faces, h) for h in humans]))
    return errors


def segmentation_threshold(model, ckpt, val_ids, test_ids, device, workers):
    """Pick the cutoff with the lowest segmentation error on validation, then report test."""
    print("\n=== SEGMENTATION CUTOFF (1 - Rand index against humans, lower is better) ===")
    val = {i: mesh_logits(model, ckpt, i, device) for i in val_ids if load_mesh(i) is not None}
    test = {i: mesh_logits(model, ckpt, i, device) for i in test_ids if load_mesh(i) is not None}
    pooled = np.concatenate(list(val.values()))
    thresholds = [float(np.quantile(pooled, 1 - f)) for f in SEG_SWEEP_FRACTIONS]
    # spawn: forking after torch has started its threads can hang
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as ex:
        errors = np.mean(list(ex.map(_segmentation_errors,
                                     [(i, z, thresholds) for i, z in val.items()])), axis=0)
        print("    flagged   prob thr   val error")
        for frac, thr, e in zip(SEG_SWEEP_FRACTIONS, thresholds, errors):
            print(f"    {frac:7.3f}   {sigmoid(thr):8.3f}   {e:9.4f}")
        thr = thresholds[int(errors.argmin())]
        test_err = np.mean(list(ex.map(_segmentation_errors,
                                       [(i, z, [thr]) for i, z in test.items()])))
    print(f"  chosen on validation: probability threshold {sigmoid(thr):.3f}, "
          f"val error {errors.min():.4f}, test error {test_err:.4f}")
    return thr


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hidden", type=int, default=16)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--batch-size", type=int, default=4096)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--blur-rings", type=int, default=2,
                    help="blur training targets over this many rings (0 = no blur)")
    ap.add_argument("--tol-rings", type=int, default=2,
                    help="tolerance in edges for tolerant precision/recall")
    ap.add_argument("--workers", type=int, default=max(1, min(8, (os.cpu_count() or 2) // 2)),
                    help="processes for the first-run feature computation")
    ap.add_argument("--base-features-only", action="store_true",
                    help="use only curvature and thickness (no neighbor-based features)")
    ap.add_argument("--no-baseline", action="store_true",
                    help="skip training the logistic regression baseline")
    ap.add_argument("--tune-only", action="store_true",
                    help="keep the saved model and only choose its segmentation cutoff again")
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ids = sorted(int(p.stem) for p in MESH_DIR.glob("*.off") if p.stem.isdigit())
    train_ids, val_ids, test_ids = split_ids(ids, args.seed)
    print(f"meshes: {len(train_ids)} train, {len(val_ids)} val, {len(test_ids)} test")

    build_cache(ids, args.workers)
    if args.tune_only:
        ckpt = torch.load(MODEL_PATH, map_location="cpu", weights_only=False)
        model = make_model(ckpt["hidden"], ckpt["n_inputs"]).to(device)
        model.load_state_dict(ckpt["state"])
        thr = segmentation_threshold(model, ckpt, val_ids, test_ids, device, args.workers)
        torch.save({**ckpt, "threshold": thr}, MODEL_PATH)
        print(f"saved cutoff to {MODEL_PATH}")
        return
    print("loading cached features and mesh connectivity...")
    use_neighbors = not args.base_features_only
    names = feature_names(use_neighbors)
    n_inputs = len(names)
    print(f"{n_inputs} input features")
    tr = stack(train_ids, "train", args.blur_rings, False, use_neighbors)
    va = stack(val_ids, "val", args.blur_rings, True, use_neighbors)
    te = stack(test_ids, "test", args.blur_rings, True, use_neighbors)

    base_rate_report({"train": tr["y"], "val": va["y"], "test": te["y"]},
                     blurred=tr["yt"] if args.blur_rings > 0 else None)
    feature_report(tr["x"], tr["y"], names)

    # Standardize with training stats only
    mean, std = tr["x"].mean(axis=0), tr["x"].std(axis=0) + 1e-8
    for d in (tr, va, te):
        d["x"] = ((d["x"] - mean) / std).astype(np.float32)

    single_feature_report(va["x"], va["y"], "validation", names)

    # Boundaries are rare, so weight them up in the loss
    pos = float(tr["yt"].mean())
    pos_weight = torch.tensor([(1 - pos) / pos], device=device)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    print(f"\npos_weight: {pos_weight.item():.1f}  blur rings: {args.blur_rings}  "
          f"tolerance rings: {args.tol_rings}")

    # ---- main model
    print(f"\n=== TRAINING {args.hidden}-hidden network ===")
    data = (tr["x"], tr["yt"], va["x"], va["yt"], va["y"])
    model = make_model(args.hidden, n_inputs).to(device)
    best_state = fit(model, data, loss_fn, device, args)
    ckpt = {"state": best_state, "hidden": args.hidden, "mean": mean, "std": std,
            "n_inputs": n_inputs, "use_neighbors": use_neighbors}
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    torch.save(ckpt, MODEL_PATH)

    # ---- strict results: train vs val vs test
    print("\n=== STRICT RESULTS (exact vertex match, against raw targets) ===")
    rng = np.random.default_rng(args.seed)
    sub = rng.choice(len(tr["x"]), size=min(len(tr["x"]), 1_000_000), replace=False)
    train_logits = predict_logits(model, tr["x"][sub], device)
    val_logits = predict_logits(model, va["x"], device)
    test_logits = predict_logits(model, te["x"], device)
    split_report("train", train_logits, tr["y"][sub])
    split_report("val", val_logits, va["y"])
    split_report("test", test_logits, te["y"])
    print("  AP much higher than base rate means the model has real signal.")
    print("  train much better than val means overfitting to specific meshes.")

    # ---- tolerant results
    thr = tolerant_section("TOLERANT RESULTS", val_logits, test_logits, va, te,
                           args.tol_rings, show_table=True)
    # Save the segmentation cutoff (as a logit) with the model so predict.py can use it.
    # `thr` above is only used for the vertex-level reports
    seg_thr = segmentation_threshold(model, ckpt, val_ids, test_ids, device, args.workers)
    torch.save({**ckpt, "threshold": seg_thr}, MODEL_PATH)

    # ---- baseline: logistic regression
    if not args.no_baseline:
        print("\n=== BASELINE: logistic regression (no hidden layer) ===")
        torch.manual_seed(args.seed)
        base_model = make_model(0, n_inputs).to(device)
        fit(base_model, data, loss_fn, device, args, verbose=False)
        bv = predict_logits(base_model, va["x"], device)
        bt = predict_logits(base_model, te["x"], device)
        split_report("val", bv, va["y"])
        split_report("test", bt, te["y"])
        tolerant_section("BASELINE TOLERANT RESULTS", bv, bt, va, te,
                         args.tol_rings, show_table=False)
        print("  If this matches the network, the hidden layer is not what limits "
              "performance.")

    # ---- per category (test, main model, validation-chosen threshold)
    print("\n=== PER CATEGORY (test, tolerant, validation-chosen threshold) ===")
    for c in np.unique(te["cat"]):
        m = te["cat"] == c
        true = te["y"][m] >= 0.5
        pred = test_logits[m] >= thr
        A_c = te["A"][m][:, m]
        p, r, f = tolerant_prf(pred, true, A_c, args.tol_rings)
        ap_c, _ = tolerant_ap(test_logits[m], te["y"][m], A_c, args.tol_rings)
        print(f"  meshes {c * 20 + 1:3d}-{c * 20 + 20:3d}  base {true.mean():.4f}  "
              f"tol P {p:.3f}  tol R {r:.3f}  tol F1 {f:.3f}  tol AP {ap_c:.4f}")


if __name__ == "__main__":
    main()
