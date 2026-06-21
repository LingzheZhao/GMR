import numpy as np
from scipy.spatial.transform import Rotation as R


def quat2mat(quat_wxyz: np.ndarray) -> np.ndarray:
    """
    Convert batch of quaternions (w, x, y, z) to rotation matrices (3x3).
    Args:
        quat_wxyz: (N, 4) array of quaternions (w, x, y, z)
    Returns:
        rot_mats: (N, 3, 3) array of rotation matrices
    """
    r = R.from_quat(quat_wxyz, scalar_first=True)
    return r.as_matrix()


def mat2quat(rot_mats: np.ndarray) -> np.ndarray:
    """
    Convert batch of rotation matrices to quaternions (w, x, y, z).
    Args:
        rot_mats: (N, 3, 3) array of rotation matrices
    Returns:
        quats: (N, 4) array of quaternions (w, x, y, z)
    """
    r = R.from_matrix(rot_mats)
    return r.as_quat(scalar_first=True)


def quat2euler(
    quat_wxyz: np.ndarray, order: str = "xyz", degrees: bool = False
) -> np.ndarray:
    """
    Convert batch of quaternions (w, x, y, z) to Euler angles.
    Args:
        quat_wxyz: (N, 4) array of quaternions (w, x, y, z)
        order: Euler sequence, e.g. 'xyz', 'zyx'
        degrees: If True, return angles in degrees
    Returns:
        eulers: (N, 3) Euler angles
    """
    r = R.from_quat(quat_wxyz, scalar_first=True)
    return r.as_euler(order, degrees=degrees)


def euler2quat(
    eulers: np.ndarray, order: str = "xyz", degrees: bool = False
) -> np.ndarray:
    """
    Convert batch of Euler angles to quaternions (w, x, y, z).
    Args:
        eulers: (N, 3) array of Euler angles
        order: Euler sequence, e.g. 'xyz', 'zyx'
        degrees: If True, input angles are in degrees
    Returns:
        quats: (N, 4) array of quaternions (w, x, y, z)
    """
    r = R.from_euler(order, eulers, degrees=degrees)
    return r.as_quat(scalar_first=True)


def mat2euler(
    rot_mats: np.ndarray, order: str = "xyz", degrees: bool = False
) -> np.ndarray:
    """
    Convert batch of rotation matrices to Euler angles.
    Args:
        rot_mats: (N, 3, 3) array of rotation matrices
        order: Euler sequence, e.g. 'xyz', 'zyx'
        degrees: If True, return angles in degrees
    Returns:
        eulers: (N, 3) Euler angles
    """
    r = R.from_matrix(rot_mats)
    return r.as_euler(order, degrees=degrees)


def euler2mat(
    eulers: np.ndarray, order: str = "xyz", degrees: bool = False
) -> np.ndarray:
    """
    Convert batch of Euler angles to rotation matrices.
    Args:
        eulers: (N, 3) array of Euler angles
        order: Euler sequence, e.g. 'xyz', 'zyx'
        degrees: If True, input angles are in degrees
    Returns:
        rot_mats: (N, 3, 3) array of rotation matrices
    """
    r = R.from_euler(order, eulers, degrees=degrees)
    return r.as_matrix()


def vec_norm(x, axis=1, eps=1e-8):
    norm = np.linalg.norm(x, axis=axis, keepdims=True)
    return x / np.clip(norm, eps, None)


def base2navi(base2world: np.ndarray) -> np.ndarray:
    x_proj = base2world[:, 0]
    x_proj /= np.linalg.norm(x_proj)
    z_axis = np.array([0.0, 0.0, 1.0])
    y_axis = np.cross(z_axis, x_proj)
    y_axis /= np.linalg.norm(y_axis)
    x_axis = np.cross(y_axis, z_axis)
    return np.column_stack((x_axis, y_axis, z_axis))


def batch_base2navi(base2world: np.ndarray) -> np.ndarray:
    x_proj = base2world[..., :3, 0]
    x_proj = x_proj / np.linalg.norm(x_proj, axis=-1, keepdims=True)
    z_axis = np.array([0.0, 0.0, 1.0])
    y_axis = np.cross(z_axis, x_proj)
    y_axis = y_axis / np.linalg.norm(y_axis, axis=-1, keepdims=True)
    x_axis = np.cross(y_axis, z_axis)
    return np.stack((x_axis, y_axis, np.broadcast_to(z_axis, x_axis.shape)), axis=-1)


def skew(v: np.ndarray) -> np.ndarray:
    """Return the skew-symmetric matrix of a 3D vector."""
    # This function is correct.
    return np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])


def adjoint_transform(rot: np.ndarray, pos: np.ndarray) -> np.ndarray:
    """
    Compute the Adjoint matrix of a homogeneous transform [rot pos; 0 1].

    Parameters
    ----------
    rot : (3,3) ndarray
        Rotation matrix.
    pos : (3,) ndarray
        Translation vector.

    Returns
    -------
    Ad : (6,6) ndarray
        Adjoint matrix.
    """
    # This function is correct.
    Ad = np.zeros((6, 6))
    Ad[:3, :3] = rot
    Ad[3:, 3:] = rot
    Ad[3:, :3] = skew(pos) @ rot
    return Ad


def twist_in_other_frame(
    vel_c2a: np.ndarray,
    pos_c2a: np.ndarray,
    rot_b2a: np.ndarray,
    pos_b2a: np.ndarray,
) -> np.ndarray:
    """
    Express the twist of frame_c in frame_b using the adjoint transform.

    This is the corrected function.

    Parameters
    ----------
    vel_c2a : (6,) ndarray
        Twist of frame_c expressed in frame_a, [ω; v].
        ω = angular velocity (3,).
        v = linear velocity of frame_c's origin (3,).
    pos_c2a : (3,) ndarray
        Position of frame_c's origin in frame_a ("c in a").
    rot_b2a : (3,3) ndarray
        Rotation from frame_b to frame_a (maps b-vectors to a-vectors).
    pos_b2a : (3,) ndarray
        Position of frame_b's origin in frame_a ("b in a").

    Returns
    -------
    (6,) ndarray
        Twist of frame_c, expressed in frame_b's coordinates. The linear
        velocity component is for the origin of frame_b.
    """
    vel_ang_a = vel_c2a[:3]
    vel_lin_c_origin_in_a = vel_c2a[3:]

    # v_a_origin = v_c_origin - ω × p_c_in_a
    vel_lin_a_origin_in_a = vel_lin_c_origin_in_a - np.cross(vel_ang_a, pos_c2a)
    spatial_vel_c2a = np.hstack([vel_ang_a, vel_lin_a_origin_in_a])

    rot_a2b = rot_b2a.T
    pos_a2b = -rot_a2b @ pos_b2a

    # Compute the Adjoint matrix for T_a2b
    Ad_a2b = adjoint_transform(rot_a2b, pos_a2b)

    # Apply the adjoint to the *correct spatial twist*
    vel_c_in_b = Ad_a2b @ spatial_vel_c2a
    return vel_c_in_b



def batch_skew(v: np.ndarray) -> np.ndarray:
    """
    Return the skew-symmetric matrix of a batch of 3D vectors.

    Parameters
    ----------
    v : (N, 3) ndarray
            A batch of N vectors.

    Returns
    -------
    (N, 3, 3) ndarray
            A batch of N skew-symmetric matrices.
    """
    # Ensure input is a batch of vectors
    if v.ndim == 1:
        v = v[np.newaxis, :]

    batch_size = v.shape[0]
    S = np.zeros((batch_size, 3, 3))
    S[:, 0, 1] = -v[:, 2]
    S[:, 0, 2] = v[:, 1]
    S[:, 1, 0] = v[:, 2]
    S[:, 1, 2] = -v[:, 0]
    S[:, 2, 0] = -v[:, 1]
    S[:, 2, 1] = v[:, 0]
    return S


def batch_adjoint_transform(rot: np.ndarray, pos: np.ndarray) -> np.ndarray:
    """
    Compute the Adjoint matrix for a batch of homogeneous transforms.

    Parameters
    ----------
    rot : (N, 3, 3) ndarray
            Batch of N rotation matrices.
    pos : (N, 3) ndarray
            Batch of N translation vectors.

    Returns
    -------
    Ad : (N, 6, 6) ndarray
            Batch of N Adjoint matrices.
    """
    batch_size = rot.shape[0]
    Ad = np.zeros((batch_size, 6, 6))

    # Top-left and bottom-right quadrants are the rotation matrix
    Ad[:, :3, :3] = rot
    Ad[:, 3:, 3:] = rot

    # Bottom-left quadrant is [p]R
    # Use einsum for batched matrix multiplication: (N,3,3) @ (N,3,3) -> (N,3,3)
    pos_skew = batch_skew(pos)
    Ad[:, 3:, :3] = np.einsum("nij,njk->nik", pos_skew, rot)

    return Ad


def batch_twist_in_other_frame(
    vel_c2a: np.ndarray,
    pos_c2a: np.ndarray,
    rot_b2a: np.ndarray,
    pos_b2a: np.ndarray,
) -> np.ndarray:
    """
    Express the twist of frame_c in frame_b for a batch of transforms.

    Parameters
    ----------
    vel_c2a : (N, 6) ndarray
            Batch of twists of frame_c expressed in frame_a, [ω; v].
    pos_c2a : (N, 3) ndarray
            Batch of positions of frame_c's origin in frame_a.
    rot_b2a : (N, 3, 3) ndarray
            Batch of rotations from frame_b to frame_a.
    pos_b2a : (N, 3) ndarray
            Batch of positions of frame_b's origin in frame_a.

    Returns
    -------
    (N, 6) ndarray
            Batch of twists of frame_c, expressed in frame_b's coordinates.
    """
    # Decompose the input twist
    vel_ang_a = vel_c2a[:, :3]
    vel_lin_c_origin_in_a = vel_c2a[:, 3:]

    # Shift the linear velocity from frame_c's origin to frame_a's origin.
    # np.cross is already vectorized for batch operations.
    # v_a_origin = v_c_origin - ω × p_c_in_a
    vel_lin_a_origin_in_a = vel_lin_c_origin_in_a - np.cross(vel_ang_a, pos_c2a)

    # Reassemble the spatial velocity (twist at the origin of frame_a)
    spatial_vel_c2a = np.concatenate([vel_ang_a, vel_lin_a_origin_in_a], axis=1)

    # Compute the inverse transformation from a to b (T_a2b)
    # Transpose last two dimensions for batched matrix transpose
    rot_a2b = rot_b2a.transpose(0, 2, 1)
    # Einsum for batched matrix-vector product: (N,3,3) @ (N,3) -> (N,3)
    pos_a2b = -np.einsum("nij,nj->ni", rot_a2b, pos_b2a)

    # Compute the Adjoint matrix for the batch of T_a2b transforms
    Ad_a2b = batch_adjoint_transform(rot_a2b, pos_a2b)

    # Apply the adjoint to the batch of spatial twists
    # Einsum for batched matrix-vector product: (N,6,6) @ (N,6) -> (N,6)
    vel_c_in_b = np.einsum("nij,nj->ni", Ad_a2b, spatial_vel_c2a)

    return vel_c_in_b


