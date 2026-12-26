"""
Segment a mesh into parts with the trained boundary model.

Usage (from the project root):
    python src/predict.py 47                    # a benchmark mesh by number
    python src/predict.py path/to/mesh.off      # any .off mesh
    python src/predict.py 47 --split            # also save every part as its own mesh
    python src/predict.py 47 --boundary         # also save the predicted boundary (debugging)

Outputs go to predictions/<name>/ , with one value per point of the .ply files in the .npy files:
    <name>_prob.npy        boundary probability per vertex
    <name>_prob.ply        mesh colored by probability (blue = low, red = high)
    <name>_segments.npy    segment label per vertex
    <name>_segments.ply    mesh colored by segment
    parts/<name>_part<label>.ply   one closed mesh per segment, holes filled    (with --split)
    <name>_boundary.ply    predicted boundary vertices in red, before gaps are closed:
                           what the segmentation starts from    (with --boundary)
    source.txt             the mesh these results belong to. Another mesh with the same name
                           gets <name>_2, and so on
Open the .ply files in MeshLab, Blender, or any viewer that shows vertex colors.
"""
import argparse
import glob
from pathlib import Path

import numpy as np
import torch
from scipy.sparse.csgraph import connected_components

import feature_processing as fp
from feature_processing import build_features, vertex_adjacency
from correction_network import part_sums, remove_cuts
from segmentation import segment_closed
from split_parts import split_parts
from train import MESH_DIR, MODEL_PATH, ROOT, dilate, face_labels, make_model, number, sigmoid


# ---------------------------------------------------------------- model
def resolve_mesh(arg):
    """A mesh number means dataset/meshes/<number>.off, anything else is a path."""
    if arg.isdigit():
        return MESH_DIR / f"{arg}.off"
    return Path(arg)


def load_model(path):
    # weights_only=False because the checkpoint also holds numpy arrays (mean, std)
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model = make_model(ckpt["hidden"], ckpt.get("n_inputs", 2), ckpt.get("layers", 1))
    model.load_state_dict(ckpt["state"])
    model.eval()
    return model, ckpt


def predict_mesh(model, ckpt, mesh_path):
    """
    Return (V, F, A, x, logits) for one mesh, with the input features x before
    standardizing. Vertices with non-finite features get logit -inf.
    """
    V, F = fp.read_triangles(mesh_path)
    raw = fp.base_values(fp.local_thickness_scaled(V, F), *fp.principal_curvatures_scaled(V, F))
    ok = np.isfinite(raw).all(axis=1)
    A = vertex_adjacency(F, len(V))
    x = build_features(V, A, raw, ckpt.get("use_neighbors", False))
    if ckpt.get("use_directional", False):
        x = np.hstack([x, fp.directional_features(V, F, raw)])
    if ckpt.get("spin_basis") is not None:
        x = np.hstack([x, fp.spin_features(fp.spin_images(V, F), ckpt["spin_basis"])])
    if x.shape[1] != ckpt["n_inputs"]:
        raise SystemExit(f"model expects {ckpt['n_inputs']} features but this code builds "
                         f"{x.shape[1]}: retrain with train.py")
    scaled = ((x - ckpt["mean"]) / ckpt["std"]).astype(np.float32)
    logits = np.full(len(x), -np.inf, dtype=np.float32)
    with torch.no_grad():
        logits[ok] = model(torch.from_numpy(scaled[ok])).squeeze(1).numpy()
    if (~ok).any():
        print(f"warning: {int((~ok).sum())} vertices had non-finite features (set to probability 0)")
    return V, F, A, x, logits


def choose_threshold(logits, ckpt, args):
    """Return the threshold as a logit. Priority: --top-fraction, --threshold, saved, 0.5."""
    if args.top_fraction is not None:
        return float(np.quantile(logits[np.isfinite(logits)], 1 - args.top_fraction))
    if args.threshold is not None:
        p = np.clip(args.threshold, 1e-12, 1 - 1e-12)  # 0 and 1 have no finite logit
        return float(np.log(p / (1 - p)))
    if ckpt.get("threshold") is not None:
        return float(ckpt["threshold"])
    print("warning: no saved threshold in the model file (retrain to get one). "
          "Using probability 0.5, which can mark far too few or too many vertices. "
          "Try --top-fraction 0.1.")
    return 0.0


# ---------------------------------------------------------------- segmentation
def segment_from_boundary(boundary, A, close_rings, min_fraction):
    """
    Rough segmentation from a boolean boundary mask.
      1. Grow the boundary by `close_rings` edges to close small gaps.
      2. Remove it and find the connected pieces of what is left.
      3. Pieces smaller than `min_fraction` of all vertices are treated as noise.
      4. Boundary and noise vertices join the nearest remaining piece.
    Works well only if the predicted boundary forms closed loops.
    """
    n = len(boundary)
    band = dilate(boundary, A, close_rings) if close_rings > 0 else boundary.copy()
    keep = ~band
    if not keep.any():
        return np.zeros(n, dtype=np.int64)

    n_comp, comp = connected_components(A[keep][:, keep], directed=False)
    sizes = np.bincount(comp, minlength=n_comp)
    small = sizes < max(1, int(min_fraction * n))

    labels = np.full(n, -1, dtype=np.int64)
    labels[keep] = comp
    noise = np.zeros(n, dtype=bool)
    noise[keep] = small[comp]
    labels[noise] = -1
    if (labels < 0).all():
        return np.zeros(n, dtype=np.int64)

    # Spread labels outward one ring at a time until every vertex has one
    coo = A.tocoo()
    r, c = coo.row, coo.col
    while (labels < 0).any():
        sel = (labels[r] < 0) & (labels[c] >= 0)
        if not sel.any():
            break
        labels[r[sel]] = labels[c[sel]]
    labels[labels < 0] = 0  # vertices not connected to any piece
    _, labels = np.unique(labels, return_inverse=True)
    return labels


# ---------------------------------------------------------------- output
def output_folder(out_dir, mesh_path):
    """
    Folder for the results, named after the mesh. source.txt inside says which mesh it belongs
    to, so that another mesh with the same name gets a folder of its own: <name>_2, <name>_3...
    """
    source = mesh_path.resolve()
    if source.is_relative_to(ROOT):  # still right after moving the project
        source = source.relative_to(ROOT)
    folder, n = out_dir / mesh_path.stem, 1
    while (folder / "source.txt").exists() and (folder / "source.txt").read_text() != str(source):
        n += 1
        folder = out_dir / f"{mesh_path.stem}_{n}"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "source.txt").write_text(str(source))
    return folder


def remove_optional(folder, name):
    """Delete what --split and --boundary saved in an earlier run: it would not match this one."""
    (folder / f"{name}_boundary.ply").unlink(missing_ok=True)
    for old in (folder / "parts").glob(f"{glob.escape(name)}_part*.ply"):
        old.unlink()
    if (folder / "parts").is_dir() and not any((folder / "parts").iterdir()):
        (folder / "parts").rmdir()


def heat_colors(prob):
    """Blue (low) to red (high), scaled by the 99.5th percentile of the probabilities."""
    top = np.percentile(prob, 99.5)
    t = np.clip(prob / top, 0, 1) if top > 0 else np.zeros_like(prob)
    return np.column_stack([255 * t, np.zeros_like(t), 255 * (1 - t)]).astype(np.uint8)


def write_ply(path, V, F, colors):
    with open(path, "w") as f:
        f.write("ply\nformat ascii 1.0\n")
        f.write(f"element vertex {len(V)}\n")
        f.write("property float x\nproperty float y\nproperty float z\n")
        f.write("property uchar red\nproperty uchar green\nproperty uchar blue\n")
        f.write(f"element face {len(F)}\nproperty list uchar int vertex_indices\n")
        f.write("end_header\n")
        np.savetxt(f, np.column_stack([V, colors]), fmt="%.9g %.9g %.9g %d %d %d")
        np.savetxt(f, np.column_stack([np.full(len(F), 3), F]), fmt="%d %d %d %d")


def write_parts(folder, name, V, F, labels, palette):
    """Save every segment as a closed mesh of its own, in its color from <name>_segments.ply."""
    folder.mkdir(exist_ok=True)
    parts, n_filled, n_bent, n_open = split_parts(V, F, face_labels(F, labels))
    for label, points, faces in parts:
        write_ply(folder / f"{name}_part{label}.ply", points, faces,
                  np.tile(palette[label], (len(points), 1)))
    print(f"split into {len(parts)} parts, {n_filled} holes filled, saved to {folder}")
    if n_bent:
        print(f"  holes that bend too much for a flat filling: {n_bent} (closed, but not flat)")
    if n_open:
        print(f"  openings left because the mesh already had them: {n_open}")


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description="Predict mesh boundaries with the trained model.")
    ap.add_argument("mesh", help="benchmark mesh number (e.g. 47) or path to an .off file")
    ap.add_argument("--model", type=Path, default=MODEL_PATH)
    ap.add_argument("--threshold", type=number(float, 0, 1), default=None,
                    help="boundary probability cutoff (0 to 1), overrides the saved one")
    ap.add_argument("--top-fraction", type=number(float, 0, 1), default=None,
                    help="flag this share of vertices as boundary instead (e.g. 0.03)")
    ap.add_argument("--split", action="store_true",
                    help="also save every part as its own mesh file, with the holes left by "
                         "the cuts filled")
    ap.add_argument("--boundary", action="store_true",
                    help="also save the predicted boundary the segmentation starts from, "
                         "for debugging")
    ap.add_argument("--segment-method", choices=["closed", "simple"], default="closed",
                    help="closed: complete gaps in the boundary so every segment is enclosed; "
                         "simple: remove the boundary and take the connected pieces")
    ap.add_argument("--max-gap", type=number(float, 0), default=0.3,
                    help="closed method: largest boundary gap to close, as a fraction of mesh size")
    ap.add_argument("--cut-level", type=number(float, 0, 1), default=None,
                    help="closed method: remove cuts that score below this (0 to 1, 0 keeps all). "
                         "Default: the value saved with the model")
    ap.add_argument("--close-rings", type=number(int, 0), default=1,
                    help="simple method: grow the boundary by this many rings before segmenting")
    ap.add_argument("--min-segment", type=number(float, 0, 1), default=0.01,
                    help="segments smaller than this share of vertices are merged away")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "predictions")
    args = ap.parse_args()

    mesh_path = resolve_mesh(args.mesh)
    if not mesh_path.exists():
        raise SystemExit(f"mesh not found: {mesh_path}")
    if not args.model.exists():
        raise SystemExit(f"model not found: {args.model} (run train.py first)")

    model, ckpt = load_model(args.model)
    print(f"computing features for {mesh_path.name} (thickness can take a while)...")
    V, F, A, x, logits = predict_mesh(model, ckpt, mesh_path)

    prob = sigmoid(logits).astype(np.float32)
    thr = choose_threshold(logits, ckpt, args)
    boundary = logits >= thr
    print(f"{len(V)} vertices, threshold probability {sigmoid(thr):.3f}, "
          f"{boundary.sum()} flagged as boundary ({100 * boundary.mean():.1f}%)")

    out = output_folder(args.out_dir, mesh_path)
    name = out.name
    remove_optional(out, name)

    np.save(out / f"{name}_prob.npy", prob)
    write_ply(out / f"{name}_prob.ply", V, F, heat_colors(prob))
    if args.boundary:
        colors = np.full((len(V), 3), 200, dtype=np.uint8)
        colors[boundary] = (220, 30, 30)
        write_ply(out / f"{name}_boundary.ply", V, F, colors)

    if args.segment_method == "closed":
        labels = segment_closed(V, A, logits, thr, max_gap=args.max_gap,
                                min_fraction=args.min_segment)
        level = args.cut_level
        if level is None:  # models from before the correction network call it min_support
            level = ckpt.get("cut_level", ckpt.get("min_support", 0.0))
        if level > 0:
            n_before = int(labels.max()) + 1
            labels = remove_cuts(labels, part_sums(labels, V, F, A, x, logits, thr),
                                 ckpt.get("correction_network"), level)
            print(f"removing unlikely cuts: {n_before} segments -> {int(labels.max()) + 1}")
    else:
        labels = segment_from_boundary(boundary, A, args.close_rings, args.min_segment)
    k = int(labels.max()) + 1
    rng = np.random.default_rng(0)
    palette = rng.integers(60, 256, size=(k, 3)).astype(np.uint8)
    np.save(out / f"{name}_segments.npy", labels)
    write_ply(out / f"{name}_segments.ply", V, F, palette[labels])
    print(f"segmentation: {k} segments, saved to {out}")
    if args.split:
        write_parts(out / "parts", name, V, F, labels, palette)


if __name__ == "__main__":
    main()
