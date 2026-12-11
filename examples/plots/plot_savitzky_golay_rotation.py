"""
===========================================
Savitzky-Golay Filter for Rotations Offline
===========================================

We smooth a noisy orientation trajectory offline with the geometric
Savitzky-Golay filter on SO(3) and simultaneously estimate angular
velocities. The filter fits a polynomial in the tangent space of SO(3) to a
window of samples centered at each sample. This gives much better angular
velocity estimates than finite differences of the noisy samples.
"""

import matplotlib.pyplot as plt
import numpy as np

import pytransform3d.batch_rotations as pbr
import pytransform3d.plot_utils as ppu
import pytransform3d.rotations as pr
from pytransform3d.trajectories import savitzky_golay_quaternions

# %%
# Ground Truth and Noisy Measurements
# -----------------------------------
# The ground truth is R(t) = exp(phi(t)), where the components of phi(t)
# oscillate with different phases, so that the orientation moves along a
# closed loop. The angular velocity in the global frame is
# omega(t) = J(phi(t)) phi_dot(t), where J is the left Jacobian of SO(3). We
# add rotational noise of about 2 degrees to each sample.
rng = np.random.default_rng(42)
dt = 0.01
t = np.arange(300) * dt
lambda0 = np.array([0.3, -0.2, 0.5])
lambda1 = np.array([1.0, 0.7, -0.5])
phase = np.array([0.0, 0.5 * np.pi, 0.25 * np.pi])
arg = 2.0 * np.pi * 0.5 * t[:, np.newaxis] + phase
phis = lambda0 + lambda1 * np.sin(arg)
phi_dots = lambda1 * np.pi * np.cos(arg)
Q_true = np.array([pr.quaternion_from_compact_axis_angle(p) for p in phis])
omegas_true = np.array(
    [
        pr.left_jacobian_SO3(p).dot(pd)
        for p, pd in zip(phis, phi_dots, strict=True)
    ]
)
Q_noise = np.array(
    [
        pr.quaternion_from_compact_axis_angle(e)
        for e in rng.normal(scale=0.03, size=phis.shape)
    ]
)
Q_noisy = pbr.batch_concatenate_quaternions(Q_noise, Q_true)

# %%
# Filtering
# ---------
# The window covers 0.51 seconds. A polynomial of order 3 can follow the
# oscillation within each window.
Q_smooth, omegas, omega_dots = savitzky_golay_quaternions(
    Q_noisy, window_length=51, polyorder=3, dt=dt
)
omegas_fd = pr.quaternion_gradient(Q_noisy, dt)

# %%
# Results
# -------
# On the left, we represent each orientation by the tip of its rotated
# x-axis on the unit sphere: noisy samples are gray dots, the ground truth is
# dashed, and the Savitzky-Golay estimate is the solid blue line. Small
# coordinate frames show the smoothed orientation at a few points in time.
# On the right, we plot the angular velocity vectors omega(t) as points in
# 3D, so that their tips trace a curve. Finite differences of the noisy
# samples scatter widely, whereas the Savitzky-Golay estimate closely
# follows the ground truth.
R_true = pbr.matrices_from_quaternions(Q_true)
R_noisy = pbr.matrices_from_quaternions(Q_noisy)
R_smooth = pbr.matrices_from_quaternions(Q_smooth)

fig = plt.figure(figsize=(11, 5.5))

ax = fig.add_subplot(121, projection="3d")
ax.set_title("Orientation: trace of rotated x-axis")
ppu.plot_sphere(ax, radius=1.0, n_steps=24, alpha=0.08, color="k")
ax.scatter(*R_noisy[:, :, 0].T, s=4, c="0.5", alpha=0.4, label="Noisy")
ax.plot(*R_true[:, :, 0].T, c="k", ls="--", lw=1, label="Ground truth")
ax.plot(*R_smooth[:, :, 0].T, c="tab:blue", lw=2, label="Savitzky-Golay")
for i in range(0, 200, 25):
    pr.plot_basis(ax, R=R_smooth[i], p=R_smooth[i, :, 0], s=0.15, lw=1.5)
ax.set_xlim((-1, 1))
ax.set_ylim((-1, 1))
ax.set_zlim((-1, 1))
ax.set_xticks([-1, 0, 1])
ax.set_yticks([-1, 0, 1])
ax.set_zticks([-1, 0, 1])
ax.set_box_aspect((1, 1, 1))
ax.view_init(elev=25, azim=10)
ax.legend(loc="upper left")

ax = fig.add_subplot(122, projection="3d")
ax.set_title("Angular velocity $\\omega$ [rad/s]")
center = 0.5 * (omegas_true.min(axis=0) + omegas_true.max(axis=0))
radius = 0.65 * np.ptp(omegas_true, axis=0).max()
inside = np.all(np.abs(omegas_fd - center) < radius, axis=1)
ax.scatter(
    *omegas_fd[inside].T, s=4, c="0.5", alpha=0.4, label="Finite differences"
)
ax.plot(*omegas_true.T, c="k", ls="--", lw=1, label="Ground truth")
ax.plot(*omegas.T, c="tab:blue", lw=2, label="Savitzky-Golay")
ax.set_xlim((center[0] - radius, center[0] + radius))
ax.set_ylim((center[1] - radius, center[1] + radius))
ax.set_zlim((center[2] - radius, center[2] + radius))
ax.set_box_aspect((1, 1, 1))
ax.set_xlabel("$\\omega_1$")
ax.set_ylabel("$\\omega_2$")
ax.set_zlabel("$\\omega_3$")
ax.view_init(elev=50, azim=70)
ax.legend(loc="upper left")
plt.tight_layout()
plt.show()
