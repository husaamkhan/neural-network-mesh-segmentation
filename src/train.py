"""
Train, validate and test a per-vertex mesh boundary classifier
on the Princeton Segmentation Benchmark.

Input:  per-vertex features [mean curvature, local thickness] (scale-independent)
Target: fraction of human segmentations that put a boundary at the vertex (0 to 1)
Model:  2 -> hidden (ReLU) -> 1, trained with Adam and BCEWithLogitsLoss
"""
import argparse
import os
import random
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parent.parent
MESH_DIR = ROOT / "dataset" / "meshes"
SEG_DIR = ROOT / "dataset" / "segmentations" / "Benchmark"
CACHE_DIR = ROOT / "dataset" / "cache"
MODEL_PATH = ROOT / "models" / "boundary_mlp.pt"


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


def stack(ids):
    xs, ys, cats = [], [], []
    for i in ids:
        out = load_mesh(i)
        if out is None:
            continue
        x, y = out
        ok = np.isfinite(x).all(axis=1)  # drop vertices with NaN/inf features
        xs.append(x[ok])
        ys.append(y[ok])
        cats.append(np.full(ok.sum(), category(i)))
    return np.concatenate(xs), np.concatenate(ys), np.concatenate(cats)


# ---------------------------------------------------------------- model / eval
def make_model(hidden):
    return nn.Sequential(nn.Linear(2, hidden), nn.ReLU(), nn.Linear(hidden, 1))


@torch.no_grad()
def evaluate(model, x, y, loss_fn, device, batch=65536):
    model.eval()
    logits = torch.cat([model(x[i:i + batch].to(device)).squeeze(1)
                        for i in range(0, len(x), batch)])
    loss = loss_fn(logits, y.to(device)).item()
    pred = (torch.sigmoid(logits) >= 0.5).cpu()
    true = y >= 0.5  # "most people put a boundary here"
    return loss, pred, true


def prf(pred, true):
    tp = (pred & true).sum().item()
    fp = (pred & ~true).sum().item()
    fn = (~pred & true).sum().item()
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f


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
    x_tr, y_tr, _ = stack(train_ids)
    x_va, y_va, _ = stack(val_ids)
    x_te, y_te, c_te = stack(test_ids)

    # Standardize with training stats only
    mean, std = x_tr.mean(axis=0), x_tr.std(axis=0) + 1e-8
    def norm(a):
        return torch.from_numpy((a - mean) / std).float()
    x_tr, x_va, x_te = norm(x_tr), norm(x_va), norm(x_te)
    y_tr, y_va, y_te = (torch.from_numpy(a).float() for a in (y_tr, y_va, y_te))

    # Boundaries are rare, so weight them up in the loss
    pos = y_tr.mean().item()
    pos_weight = torch.tensor([(1 - pos) / pos], device=device)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    print(f"train vertices: {len(y_tr)}, mean target: {pos:.4f}, "
          f"pos_weight: {pos_weight.item():.1f}")

    model = make_model(args.hidden).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    loader = DataLoader(TensorDataset(x_tr, y_tr), batch_size=args.batch_size, shuffle=True)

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

        val_loss, pred, true = evaluate(model, x_va, y_va, loss_fn, device)
        p, r, f = prf(pred, true)
        print(f"epoch {epoch:3d}  train {train_loss:.4f}  val {val_loss:.4f}  "
              f"P {p:.3f} R {r:.3f} F1 {f:.3f}")

        if val_loss < best_loss:
            best_loss, bad_epochs = val_loss, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad_epochs += 1
            if bad_epochs >= args.patience:
                print(f"early stop, best val loss {best_loss:.4f}")
                break

    model.load_state_dict(best_state)
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state": best_state, "hidden": args.hidden,
                "mean": mean, "std": std}, MODEL_PATH)

    # ---- test
    test_loss, pred, true = evaluate(model, x_te, y_te, loss_fn, device)
    p, r, f = prf(pred, true)
    print(f"\nTEST  loss {test_loss:.4f}  P {p:.3f}  R {r:.3f}  F1 {f:.3f}")
    print("per category:")
    for c in np.unique(c_te):
        m = torch.from_numpy(c_te == c)
        p, r, f = prf(pred[m], true[m])
        print(f"  meshes {c * 20 + 1:3d}-{c * 20 + 20:3d}  P {p:.3f}  R {r:.3f}  F1 {f:.3f}")


if __name__ == "__main__":
    main()
