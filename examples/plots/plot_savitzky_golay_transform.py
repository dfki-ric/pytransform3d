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
linear part is the velocity of the origin expressed in the moving frame, or
compute it from the spatial twist as v + omega x p, as we do below.
"""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

import pytransform3d.plot_utils as ppu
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
phase = np.array([0.0, 0.0, 0.0, 0.0, 0.5 * np.pi, 0.25 * np.pi])
arg = 2.0 * np.pi * 0.4 * t[:, np.newaxis] + phase
phis = lambda0 + lambda1 * np.sin(arg)
phi_dots = lambda1 * 0.8 * np.pi * np.cos(arg)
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
# Results
# -------
# On the left, the noisy positions are gray dots, the ground truth is
# dashed, and the smoothed trajectory is drawn in blue with a few coordinate
# frames. On the right, we show the estimated twists at a few points in time
# as arrows: the velocity of the origin v + omega x p (blue) and the angular
# velocity omega (orange, drawn at a smaller scale). Thin black arrows
# indicate the ground truth.
P_true = A2Bs_true[:, :3, 3]
P_noisy = A2Bs_noisy[:, :3, 3]
P_smooth = A2Bs_smooth[:, :3, 3]
center = 0.5 * (P_noisy.min(axis=0) + P_noisy.max(axis=0))
radius = 0.55 * np.ptp(P_noisy, axis=0).max()


def origin_velocities(twists, P):
    return twists[:, 3:] + np.cross(twists[:, :3], P)


def set_limits(ax):
    ax.set_xlim((center[0] - radius, center[0] + radius))
    ax.set_ylim((center[1] - radius, center[1] + radius))
    ax.set_zlim((center[2] - radius, center[2] + radius))
    ax.set_box_aspect((1, 1, 1))
    ax.view_init(elev=20, azim=-60)


fig = plt.figure(figsize=(11, 5.5))

ax = fig.add_subplot(121, projection="3d")
ax.set_title("Pose trajectory")
ax.scatter(*P_noisy.T, s=4, c="0.5", alpha=0.4, label="Noisy")
ax.plot(*P_true.T, c="k", ls="--", lw=1, label="Ground truth")
plot_trajectory(
    ax=ax,
    P=pqs_from_transforms(A2Bs_smooth),
    n_frames=10,
    s=0.08,
    show_direction=False,
    lw=2,
    c="tab:blue",
    label="Savitzky-Golay",
)
set_limits(ax)
ax.legend(loc="upper left")

ax = fig.add_subplot(122, projection="3d")
ax.set_title("Twist: origin velocity and angular velocity")
ax.plot(*P_smooth.T, c="tab:blue", lw=1, alpha=0.5)
velocities = origin_velocities(twists, P_smooth)
velocities_true = origin_velocities(twists_true, P_true)
for i in range(15, len(t) - 15, 30):
    for vectors, vectors_true, scale, color in [
        (velocities, velocities_true, 0.15, "tab:blue"),
        (twists[:, :3], twists_true[:, :3], 0.06, "tab:orange"),
    ]:
        ppu.plot_vector(
            ax,
            P_true[i],
            vectors_true[i],
            s=scale,
            arrowstyle="-|>",
            color="k",
            lw=1,
        )
        ppu.plot_vector(
            ax,
            P_smooth[i],
            vectors[i],
            s=scale,
            arrowstyle="-|>",
            color=color,
            lw=2.5,
            alpha=0.85,
        )
set_limits(ax)
ax.legend(
    handles=[
        Line2D([], [], c="tab:blue", lw=3, label="Origin velocity"),
        Line2D([], [], c="tab:orange", lw=3, label="Angular velocity"),
        Line2D([], [], c="k", lw=1, label="Ground truth"),
    ],
    loc="upper left",
)
fig.subplots_adjust(left=0.0, right=0.97, bottom=0.03, top=0.93, wspace=0.1)
plt.show()
