import numpy as np

def apply_homogeneous_transform(T: list, points: list) -> np.ndarray:
    """
    Returns transformed points with shape (3,) or (N, 3).
    """
    # Write code here
    pass
    import numpy as np


def apply_homogeneous_transform(T: list, points: list) -> np.ndarray:
    """
    Returns transformed points with shape (3,) or (N, 3).
    """
    T_arr = np.asarray(T, dtype=float)
    pts_arr = np.asarray(points, dtype=float)

    is_single_point = pts_arr.ndim == 1
    pts_2d = pts_arr.reshape(1, 3) if is_single_point else pts_arr.reshape(-1, 3)

    # Convert 3D points (N, 3) to homogeneous coordinates (N, 4)
    ones = np.ones((pts_2d.shape[0], 1), dtype=float)
    pts_hom = np.hstack([pts_2d, ones])

    # Apply T: (4, 4) @ (4, N) -> (4, N), then transpose to (N, 4)
    transformed_hom = (T_arr @ pts_hom.T).T

    # Dehomogenize (safe for both rigid/affine w=1 and projective transforms)
    w = transformed_hom[:, 3:4]
    transformed = np.divide(
        transformed_hom[:, :3],
        w,
        out=np.zeros_like(transformed_hom[:, :3]),
        where=w != 0,
    )

    return transformed[0] if is_single_point else transformed
