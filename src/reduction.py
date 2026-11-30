"""Shared-index trajectory reconstruction errors at recorded times."""
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

# Normalization scales for position, orientation, force and torque.
LIMITS = np.array([0.003, np.deg2rad(2), 0.50, 0.08])


def errors(t, x, kept):
    """Column-wise errors: position norm, orientation angle, force/torque norms."""
    y = np.column_stack([np.interp(t, t[kept], x[kept, i]) for i in range(13)])
    rotation = Rotation.from_quat(x[:, 3:7])
    reconstructed = Slerp(t[kept], rotation[kept])(t)
    return np.column_stack([
        np.linalg.norm(x[:, :3] - y[:, :3], axis=1),
        (rotation.inv() * reconstructed).magnitude(),
        np.linalg.norm(x[:, 7:10] - y[:, 7:10], axis=1),
        np.linalg.norm(x[:, 10:] - y[:, 10:], axis=1),
    ])


def edge_errors(t, x, start, ends):
    """Evaluate all candidate segments from one start, including interior samples."""
    index = np.arange(start, ends[-1] + 1)
    weight = np.clip((t[index] - t[start]) / (t[ends, None] - t[start]), 0, 1)
    q = x[:, 3:7]
    dot = q[ends] @ q[start]
    aligned = q[ends] * np.where(dot >= 0, 1, -1)[:, None]
    angle = np.arccos(np.clip(np.abs(dot), 0, 1))
    a = (1 - weight) * angle[:, None]
    b = weight * angle[:, None]
    interpolated = (
        ((1 - weight) * np.sinc(a / np.pi))[..., None] * q[start]
        + (weight * np.sinc(b / np.pi))[..., None] * aligned[:, None, :]
    ) / np.sinc(angle[:, None, None] / np.pi)
    # Quaternion chord length avoids loss of precision near zero rotation.
    delta = np.minimum(
        np.linalg.norm(interpolated - q[index], axis=2),
        np.linalg.norm(interpolated + q[index], axis=2),
    )
    values = [None, 4 * np.arcsin(np.clip(delta / 2, 0, 1)), None, None]
    for column, block in [(0, slice(0, 3)), (2, slice(7, 10)), (3, slice(10, 13))]:
        estimate = x[start, block] + weight[..., None] * (x[ends, block] - x[start, block])[:, None]
        values[column] = np.linalg.norm(estimate - x[index, block], axis=2)
    result = np.stack(values, axis=-1)
    result[(index >= ends[:, None]) | (index == start)] = 0
    return result
