"""
Train, validate and test a per-vertex mesh boundary classifier
on the Princeton Segmentation Benchmark.

Input:  per-vertex features [mean curvature, local thickness] (scale-independent)
Target: fraction of human segmentations that put a boundary at the vertex (0 to 1)
Model:  2 -> hidden (ReLU) -> 1, trained with Adam and BCEWithLogitsLoss

Also prints diagnostics: base rates, threshold-free metrics (AP, AUC), train vs
validation vs test results, single-feature and logistic regression baselines,
and feature distributions for boundary vs non-boundary vertices.
"""
import argparse
import os
import random
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import torch
from scipy.stats import rankdata
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parent.parent
MESH_DIR = ROOT / "dataset" / "meshes"
SEG_DIR = ROOT / "dataset" / "segmentations" / "Benchmark"
CACHE_DIR = ROOT / "dataset" / "cache"
MODEL_PATH = ROOT / "models" / "boundary_mlp.pt"
DIAG_DIR = ROOT / "diagnostics"

FEATURES = ["mean curvature", "local thickness"]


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


def build_cache(ids, workers):
    """Compute and cache features for all meshes not cached yet, in parallel."""
    todo = [i for i in ids if not (CACHE_DIR / f"{i}.npz").exists()]
    if not todo:
        print("all features already cached")
        return
    print(f"computing features for {len(todo)} meshes with {workers} workers...")
    # Stop each worker's math libraries from also spawning threads (avoids oversubscription)
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(var, "1")
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    done = 0
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futures = [ex.submit(_cache_one, i) for i in todo]
        for fut in as_completed(futures):
            mesh_id, ok = fut.result()
            done += 1
            print(f"  [{done}/{len(todo)}] mesh {mesh_id} {'ok' if ok else 'skipped'}")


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


def stack(ids, name):
    xs, ys, cats = [], [], []
    dropped = 0
    for i in ids:
        out = load_mesh(i)
        if out is None:
            continue
        x, y = out
        ok = np.isfinite(x).all(axis=1)  # drop vertices with NaN/inf features
        dropped += int((~ok).sum())
        xs.append(x[ok])
        ys.append(y[ok])
        cats.append(np.full(ok.sum(), category(i)))
    print(f"  {name}: {len(xs)} meshes, {sum(len(a) for a in ys)} vertices, "
          f"{dropped} dropped (non-finite features)")
    return np.concatenate(xs), np.concatenate(ys), np.concatenate(cats)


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
def make_model(hidden):
    if hidden == 0:  # logistic regression baseline
        return nn.Linear(2, 1)
    return nn.Sequential(nn.Linear(2, hidden), nn.ReLU(), nn.Linear(hidden, 1))


@torch.no_grad()
def predict_logits(model, x, device, batch=65536):
    model.eval()
    out = [model(torch.from_numpy(x[i:i + batch]).to(device)).squeeze(1).cpu()
           for i in range(0, len(x), batch)]
    return torch.cat(out).numpy()


def evaluate(model, x, y, loss_fn, device):
    logits = predict_logits(model, x, device)
    loss = loss_fn(torch.from_numpy(logits).to(device), torch.from_numpy(y).to(device))
    return loss.item(), logits


def fit(model, data, loss_fn, device, args, verbose=True):
    """Train with Adam and early stopping on validation loss. Loads the best weights."""
    x_tr, y_tr, x_va, y_va = data
    true_va = y_va >= 0.5
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    loader = DataLoader(TensorDataset(torch.from_numpy(x_tr), torch.from_numpy(y_tr)),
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

        val_loss, logits = evaluate(model, x_va, y_va, loss_fn, device)
        if verbose:
            p, r, f = prf(logits >= 0, true_va)  # logit >= 0 is probability >= 0.5
            ap = curve_metrics(logits, true_va, quick=True)["ap"]
            print(f"epoch {epoch:3d}  train {train_loss:.4f}  val {val_loss:.4f}  "
                  f"P {p:.3f} R {r:.3f} F1 {f:.3f}  AP {ap:.4f}")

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
def base_rate_report(splits):
    print("\n=== BASE RATES (share of vertices that are boundaries) ===")
    for name, y in splits.items():
        print(f"  {name:5s} vertices {len(y):9d}  mean target {y.mean():.4f}  "
              f"target > 0: {(y > 0).mean():.4f}  target >= 0.5: {(y >= 0.5).mean():.4f}")
    print("  'true boundary' in all metrics below means target >= 0.5")


def feature_report(x, y):
    """Compare feature distributions for boundary vs non-boundary vertices (train)."""
    print("\n=== FEATURE DISTRIBUTIONS, train set (percentiles) ===")
    true = y >= 0.5
    qs = [5, 25, 50, 75, 95]
    for j, name in enumerate(FEATURES):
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
    fig, axes = plt.subplots(1, len(FEATURES), figsize=(10, 4))
    for j, ax in enumerate(axes):
        lo, hi = np.percentile(x[:, j], [1, 99])
        bins = np.linspace(lo, hi, 80)
        ax.hist(x[~true, j], bins=bins, density=True, histtype="step", label="non-boundary")
        ax.hist(x[true, j], bins=bins, density=True, histtype="step", label="boundary")
        ax.set_xlabel(FEATURES[j])
        ax.legend()
    fig.tight_layout()
    DIAG_DIR.mkdir(parents=True, exist_ok=True)
    path = DIAG_DIR / "feature_hist.png"
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print(f"  saved histograms to {path}")


def single_feature_report(x, y, name):
    """How well does each feature alone rank boundary vertices?"""
    print(f"\n=== SINGLE-FEATURE BASELINES ({name} set) ===")
    true = y >= 0.5
    print(f"  base rate {true.mean():.4f} (AP of a model with no skill is about this)")
    for j, fname in enumerate(FEATURES):
        best = max(
            ((curve_metrics(sign * x[:, j], true), sign) for sign in (1, -1)),
            key=lambda t: t[0]["ap"],
        )
        m, sign = best
        direction = "high" if sign > 0 else "low"
        print(f"  {fname:15s} ({direction} values = boundary)  AP {m['ap']:.4f}  AUC {m['auc']:.3f}")


def split_report(name, logits, y):
    true = y >= 0.5
    base = true.mean()
    m = curve_metrics(logits, true)
    p, r, f = prf(logits >= 0, true)
    print(f"  {name:5s} base {base:.4f} | at 0.5: P {p:.3f} R {r:.3f} F1 {f:.3f} | "
          f"AP {m['ap']:.4f} ({m['ap'] / base:.1f}x base) AUC {m['auc']:.3f} | "
          f"best F1 {m['best_f1']:.3f}")
    return m


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hidden", type=int, default=16)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--batch-size", type=int, default=4096)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=max(1, min(8, (os.cpu_count() or 2) // 2)),
                    help="processes for the first-run feature computation")
    ap.add_argument("--no-baseline", action="store_true",
                    help="skip training the logistic regression baseline")
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ids = sorted(int(p.stem) for p in MESH_DIR.glob("*.off") if p.stem.isdigit())
    train_ids, val_ids, test_ids = split_ids(ids, args.seed)
    print(f"meshes: {len(train_ids)} train, {len(val_ids)} val, {len(test_ids)} test")

    build_cache(ids, args.workers)
    print("loading cached features...")
    x_tr, y_tr, _ = stack(train_ids, "train")
    x_va, y_va, _ = stack(val_ids, "val")
    x_te, y_te, c_te = stack(test_ids, "test")

    base_rate_report({"train": y_tr, "val": y_va, "test": y_te})
    feature_report(x_tr, y_tr)

    # Standardize with training stats only
    mean, std = x_tr.mean(axis=0), x_tr.std(axis=0) + 1e-8
    def norm(a):
        return ((a - mean) / std).astype(np.float32)
    x_tr, x_va, x_te = norm(x_tr), norm(x_va), norm(x_te)

    single_feature_report(x_va, y_va, "validation")

    # Boundaries are rare, so weight them up in the loss
    pos = float(y_tr.mean())
    pos_weight = torch.tensor([(1 - pos) / pos], device=device)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    print(f"\npos_weight: {pos_weight.item():.1f}")

    # ---- main model
    print(f"\n=== TRAINING {args.hidden}-hidden network ===")
    model = make_model(args.hidden).to(device)
    best_state = fit(model, (x_tr, y_tr, x_va, y_va), loss_fn, device, args)
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state": best_state, "hidden": args.hidden,
                "mean": mean, "std": std}, MODEL_PATH)

    # ---- results: train vs val vs test
    print("\n=== RESULTS (threshold 0.5, plus threshold-free metrics) ===")
    rng = np.random.default_rng(args.seed)
    sub = rng.choice(len(x_tr), size=min(len(x_tr), 1_000_000), replace=False)
    train_logits = predict_logits(model, x_tr[sub], device)
    val_logits = predict_logits(model, x_va, device)
    test_logits = predict_logits(model, x_te, device)
    split_report("train", train_logits, y_tr[sub])
    val_m = split_report("val", val_logits, y_va)
    split_report("test", test_logits, y_te)
    print("  AP much higher than base rate means the model has real signal.")
    print("  train much better than val means overfitting to specific meshes.")

    # ---- threshold chosen on validation, applied to test
    thr = val_m["best_thr"]
    p, r, f = prf(test_logits >= thr, y_te >= 0.5)
    print(f"\n=== TEST at the threshold that maximizes F1 on validation ===")
    print(f"  threshold (probability) {sigmoid(thr):.3f}:  P {p:.3f}  R {r:.3f}  F1 {f:.3f}")

    # ---- baseline: logistic regression
    if not args.no_baseline:
        print("\n=== BASELINE: logistic regression (no hidden layer) ===")
        torch.manual_seed(args.seed)
        base_model = make_model(0).to(device)
        fit(base_model, (x_tr, y_tr, x_va, y_va), loss_fn, device, args, verbose=False)
        split_report("val", predict_logits(base_model, x_va, device), y_va)
        split_report("test", predict_logits(base_model, x_te, device), y_te)
        print("  If this matches the network, the hidden layer is not what limits "
              "performance.")

    # ---- per category (test)
    print("\n=== PER CATEGORY (test, threshold 0.5) ===")
    for c in np.unique(c_te):
        m = c_te == c
        true = y_te[m] >= 0.5
        p, r, f = prf(test_logits[m] >= 0, true)
        ap_c = curve_metrics(test_logits[m], true, quick=True)["ap"]
        print(f"  meshes {c * 20 + 1:3d}-{c * 20 + 20:3d}  base {true.mean():.4f}  "
              f"P {p:.3f}  R {r:.3f}  F1 {f:.3f}  AP {ap_c:.4f}")


if __name__ == "__main__":
    main()
