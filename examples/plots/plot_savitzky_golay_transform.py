"""
==============================
Savitzky-Golay Filter on SE(3)
==============================

We smooth a noisy pose trajectory offline with the geometric Savitzky-Golay
filter on SE(3) and simultaneously estimate twists. In contrast to filtering
positions and orientations separately, rotation and translation are coupled:
the filter fits a polynomial in exponential coordinates to a window of poses.

The estimated twists are spatial twists (omega, v). Note that the linear
part v of a spatial twist is not the velocity of the origin of the moving
frame. If you need that, request body twists (twist_frame='body'), whose
linear part is the velocity of the origin expressed in the moving frame.
"""

import matplotlib.pyplot as plt
import numpy as np

import pytransform3d.transformations as pt
from pytransform3d.trajectories import (
    plot_trajectory,
    pqs_from_transforms,
    savitzky_golay_transforms,
    transforms_from_exponential_coordinates,
)

# %%
# Ground Truth and Noisy Measurements
# -----------------------------------
# The ground truth is T(t) = exp(phi(t)) with oscillating exponential
# coordinates phi(t), so the spatial twist is V(t) = J(phi(t)) phi_dot(t),
# where J is the left Jacobian of SE(3). We perturb each pose with noise in
# exponential coordinates.
rng = np.random.default_rng(0)
dt = 0.01
t = np.arange(250) * dt
lambda0 = np.array([0.2, -0.1, 0.3, 0.2, 0.1, 0.0])
lambda1 = np.array([0.6, 0.4, 1.2, 0.5, -0.4, 0.3])
phis = lambda0 + lambda1 * np.sin(2.0 * np.pi * 0.4 * t)[:, np.newaxis]
phi_dots = lambda1 * 0.8 * np.pi * np.cos(2.0 * np.pi * 0.4 * t)[:, np.newaxis]
A2Bs_true = transforms_from_exponential_coordinates(phis)
twists_true = np.array(
    [
        pt.left_jacobian_SE3(p).dot(pd)
        for p, pd in zip(phis, phi_dots, strict=True)
    ]
)
noise = rng.normal(scale=0.02, size=phis.shape)
A2Bs_noisy = transforms_from_exponential_coordinates(noise) @ A2Bs_true

# %%
# Filtering
# ---------
A2Bs_smooth, twists, twist_derivatives = savitzky_golay_transforms(
    A2Bs_noisy, window_length=41, polyorder=3, dt=dt
)

# %%
# Smoothed Trajectory
# -------------------
# The noisy positions are shown as dots, the smoothed trajectory with a few
# coordinate frames.
plt.figure(figsize=(6, 6))
ax = plot_trajectory(
    P=pqs_from_transforms(A2Bs_smooth), n_frames=8, s=0.04, lw=2, c="k"
)
ax.scatter(*A2Bs_noisy[:, :3, 3].T, s=3, c="C1")
center = 0.5 * (
    A2Bs_noisy[:, :3, 3].min(axis=0) + A2Bs_noisy[:, :3, 3].max(axis=0)
)
radius = 0.6 * np.ptp(A2Bs_noisy[:, :3, 3], axis=0).max()
ax.set_xlim((center[0] - radius, center[0] + radius))
ax.set_ylim((center[1] - radius, center[1] + radius))
ax.set_zlim((center[2] - radius, center[2] + radius))
plt.show()

# %%
# Twists
# ------
fig, axes = plt.subplots(2, 1, sharex=True, figsize=(8, 6))
for i in range(3):
    axes[0].plot(t, twists[:, i], c=f"C{i}", label=rf"$\omega_{i + 1}$")
    axes[0].plot(t, twists_true[:, i], c="k", ls="--", lw=1)
    axes[1].plot(t, twists[:, 3 + i], c=f"C{i}", label=f"$v_{i + 1}$")
    axes[1].plot(t, twists_true[:, 3 + i], c="k", ls="--", lw=1)
axes[0].set_title(
    "Spatial twist: Savitzky-Golay (solid), ground truth (dashed)"
)
axes[0].set_ylabel("Angular [rad/s]")
axes[1].set_ylabel("Linear [m/s]")
axes[1].set_xlabel("Time [s]")
axes[0].legend(loc="upper right", ncol=3)
axes[1].legend(loc="upper right", ncol=3)
plt.tight_layout()
plt.show()
