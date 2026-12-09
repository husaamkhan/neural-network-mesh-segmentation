import igl
import numpy as np
from scipy import ndimage

vertices = None
faces = None
mean_curvatures = None



def voxelize(V, F, resolution):
    # Voxel size: longest side of the bounding box split into `resolution` voxels
    vmin = V.min(axis=0)
    vmax = V.max(axis=0)
    h = (vmax - vmin).max() / resolution

    # Pad so the mesh never touches the grid edge
    pad = 2
    origin = vmin - pad * h
    dims = np.ceil((vmax - vmin) / h).astype(int) + 2 * pad + 1

    # Voxel center positions
    idx = np.indices(dims).reshape(3, -1).T
    centers = origin + idx * h

    # Inside/outside test (winding number near 1 means inside)
    w = igl.fast_winding_number(V, F, centers)
    inside = (w > 0.5).reshape(dims)

    return inside, origin, h


def voxel_local_thickness(inside):
    # Distance from each inside voxel to the nearest outside voxel (in voxels)
    dist = ndimage.distance_transform_edt(inside)

    thickness = np.zeros(inside.shape)

    # For each radius r: a ball of radius r fits at any voxel with dist >= r.
    # Every voxel within r of such a center is covered by a ball of that size.
    # Radii increase, so later (larger) balls overwrite smaller ones.
    for r in np.arange(1.0, dist.max() + 0.5, 0.5):
        centers = dist >= r
        if not centers.any():
            break
        dist_to_centers = ndimage.distance_transform_edt(~centers)
        covered = (dist_to_centers <= r) & inside
        thickness[covered] = 2.0 * r - 1.0  # diameter, corrected for voxel offset

    return thickness  # in voxels


def sample_at_vertices(field, inside, origin, h, V):
    # Vertices sit on the surface, between inside and outside voxels.
    # Copy each outside voxel's value from its nearest inside voxel so
    # interpolation near the surface does not mix in zeros.
    _, nearest = ndimage.distance_transform_edt(~inside, return_indices=True)
    filled = field[tuple(nearest)]

    # Vertex positions in voxel coordinates, then trilinear interpolation
    coords = ((V - origin) / h).T
    return ndimage.map_coordinates(filled, coords, order=1, mode="nearest")


def compute_local_thickness(V, F, resolution=128):
    inside, origin, h = voxelize(V, F, resolution)
    thickness_vox = voxel_local_thickness(inside)
    thickness = thickness_vox * h  # convert to mesh units
    return sample_at_vertices(thickness, inside, origin, h, V)


def compute_mean_curvature(V, F):
    # Mean curvature is the average of principal curvatures K1 and K2
    _, _, K1, K2, _ = igl.principal_curvature(V, F)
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
