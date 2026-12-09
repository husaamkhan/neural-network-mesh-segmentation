import igl

vertices = None
faces = None
mean_curvatures = None


def load_mesh_data(filepath):
    global vertices
    global faces
    global mean_curvatures

    # Load in triangle mesh and store its vertices and faces
    vertices, faces = igl.read_triangle_mesh(filepath)

    # Calculate mean curvatures by getting principal curvatures K1 and K2, and
    # computing mean
    _, _, K1, K2, _ = igl.principal_curvature(
        vertices, faces
    )

    mean_curvatures = (K1 + K2) / 2

