# Neural Network Mesh Segmentation

This project implements a neural network that takes a 3D model and splits it into its natural parts by identifying the borders at which the different parts meet. It learned where to cut from examples that people divided by hand, taken from the [Princeton Segmentation Benchmark](https://segeval.cs.princeton.edu/). It can color the parts on the model or save each one as its own file.

## Dependencies

- Python 3 (built and tested with 3.13)
- NumPy
- SciPy
- PyTorch
- IGL

The test script requires `trimesh`, but this is not required for running the program.
A graphics card is not required.

Dependencies can be installed with the command:
```bash
pip install numpy scipy torch libigl
```

## Usage

Run everything from the project folder. The trained model is not included, so train it once before your first prediction. Results are saved in `predictions/<name>/`, where `<name>_segments.ply` is the model with its parts colored. You can open it using 3D rendering software such as MeshLab or Blender. If another mesh has the same name, its results go in `<name>_2`.

```bash
python src/train.py                      # train the model
python src/predict.py 47                 # segment a mesh from the dataset, by number
python src/predict.py path/to/mesh.off   # segment your own mesh
python src/predict.py 47 --split         # also save each part as its own file
```

**Options for `predict.py`**

| Option | What it does | Default |
|---|---|---|
| `--split` | Save each part as its own mesh, with the holes filled | off |
| `--boundary` | Save the predicted boundary, for debugging | off |
| `--cut-level` | How sure the model must be to keep a cut (0 to 1); higher gives fewer parts | saved with the model |
| `--threshold` | How sure the model must be to mark a boundary point (0 to 1) | saved with the model |
| `--top-fraction` | Mark this share of points as boundary instead of using a threshold | off |
| `--min-segment` | Merge parts smaller than this share of the mesh | 0.01 |
| `--max-gap` | Largest boundary gap to close, as a share of the mesh size | 0.3 |
| `--segment-method` | `closed` closes the gaps in the boundary, `simple` only thickens it | `closed` |
| `--close-rings` | How much `simple` thickens the boundary | 1 |
| `--model` | Model file to use | `models/boundary_mlp.pt` |
| `--out-dir` | Where to save the results | `predictions/` |

**Options for `train.py`**

| Option | What it does | Default |
|---|---|---|
| `--hidden` | Size of each hidden layer in the network | 64 |
| `--layers` | Number of hidden layers | 1 |
| `--epochs` | Most passes over the training data | 100 |
| `--patience` | Stop after this many passes without improvement | 10 |
| `--lr` | Learning rate | 0.001 |
| `--batch-size` | Points per training step | 4096 |
| `--seed` | Random seed, which also decides the training and test meshes | 0 |
| `--workers` | Number of processes to run at once | half the CPU cores, up to 8 |
| `--blur-rings` | How far to soften the human boundaries for training | 0 |
| `--boundary-weight` | Extra weight for boundary points in training, which are rare (0 = none, 1 = balanced) | 0 |
| `--spin-patterns` | Amount of detail kept from each spin image (up to 64, 0 = no spin images) | 16 |
| `--tol-rings` | How close a boundary point must be to count as correct in the reports | 2 |
| `--tune-only` | Keep the trained model and only choose its cutoffs again | off |
| `--no-correction-network` | Do not train the network that removes bad cuts | off |
| `--no-directional` | Leave out the directional features | off |
| `--base-features-only` | Use only curvature and thickness, without directional features or spin images | off |
| `--no-baseline` | Skip the simple model trained for comparison | off |

## How it works

The program measures how curved and how thick the shape is around every point of the mesh. It also makes spin images, which are small pictures of the surface around each point. A small neural network uses all of this to mark the points where a person would likely cut. These marks often have gaps, so the next step closes them into full loops, which divide the mesh into parts. A second small network then checks each cut and removes the ones people would probably not make. If you ask for separate files, each part is cut out and its holes are covered with a flat surface.
