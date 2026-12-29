"""ARX X5 kinematics from X5A.urdf. Joint targets go through EvalEnv.take_action."""

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation


def fk(q):
    # Link6 wrt the installation frame. Parallel elbow axes in X5A.urdf.
    T = np.eye(4)
    for t, rotation, axis, angle in zip(
        (
            (0, 0, 0.0605),
            (0.02, 0, 0.04),
            (-0.264, 0, 0),
            (0.245, 0, -0.056),
            (0.06775, 0.0005, -0.0865),
            (0.02895, 0, 0.0865),
        ),
        (0, 0, 3.1416, 0, 0, -3.1416),
        np.eye(3)[[2, 1, 1, 1, 2, 0]],
        q,
    ):
        T[:3, 3] += T[:3, :3] @ t
        R = Rotation.from_rotvec(axis * angle)
        if rotation:
            R = Rotation.from_rotvec([rotation, 0, 0]) * R
        T[:3, :3] = T[:3, :3] @ R.as_matrix()
    return T


def solve(base, goal, seed):
    target = np.linalg.inv(base) @ goal

    def error(q):
        T = fk(q)
        rot = Rotation.from_matrix(T[:3, :3].T @ target[:3, :3]).as_rotvec()
        return np.r_[T[:3, 3] - target[:3, 3], 0.15 * rot]

    # Near the folded home pose a direct solve easily chooses the wrong elbow.
    q = np.array(seed, float)
    if np.linalg.norm(q) < 0.05:
        q = np.array([-0.6, 1.1, 0.8, 0.3, -0.6, 0.0])
        if target[1, 3] > 0:
            q[[0, 4]] *= -1
    result = least_squares(error, q, max_nfev=45, gtol=1e-9)
    if np.linalg.norm(result.fun) > 0.0005 or abs(result.x[5]) > 3.14:
        raise ValueError(f"Unreachable X5 pose, residual {result.fun}, joints {result.x}")
    return result.x
