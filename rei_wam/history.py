"""LIBERO history in chronological order, aligned with the four observed RGB frames."""

import numpy as np


def observed_indices(centers, episode_starts):
    """Reuse the first observation when less than four frames are available."""
    centers = np.asarray(centers)
    return np.maximum(centers[:, None] + np.arange(-3, 1), episode_starts[centers, None])


def robot_state(obs):
    """Match the export's XYZ, axis-angle and two finger coordinates."""
    quat = np.array(obs["robot0_eef_quat"], dtype=np.float64)
    # LIBERO Spatial stores wrist rotations around +X and can exceed pi.
    # Choose the same quaternion sign instead of folding at pi.
    if quat[0] < 0:
        quat *= -1
    norm = np.linalg.norm(quat[:3])
    angle = 2 * np.arctan2(norm, quat[3])
    rotvec = quat[:3] * (angle / max(norm, 1e-12))
    return np.concatenate((obs["robot0_eef_pos"], rotvec, obs["robot0_gripper_qpos"])).astype(
        np.float32
    )
