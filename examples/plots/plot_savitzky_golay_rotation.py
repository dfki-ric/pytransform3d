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

import pytransform3d.rotations as pr
from pytransform3d.trajectories import savitzky_golay_quaternions

# %%
# Ground Truth and Noisy Measurements
# -----------------------------------
# The ground truth is R(t) = exp(phi(t)), where phi(t) oscillates. The
# angular velocity in the global frame is omega(t) = J(phi(t)) phi_dot(t),
# where J is the left Jacobian of SO(3). We add rotational noise of about 3
# degrees to each sample.
rng = np.random.default_rng(42)
dt = 0.01
t = np.arange(300) * dt
lambda0 = np.array([0.3, -0.2, 0.5])
lambda1 = np.array([0.8, 0.5, -0.3])
phis = lambda0 + lambda1 * np.sin(2.0 * np.pi * 0.5 * t)[:, np.newaxis]
phi_dots = lambda1 * np.pi * np.cos(2.0 * np.pi * 0.5 * t)[:, np.newaxis]
Q_true = np.array([pr.quaternion_from_compact_axis_angle(p) for p in phis])
omegas_true = np.array(
    [
        pr.left_jacobian_SO3(p).dot(pd)
        for p, pd in zip(phis, phi_dots, strict=True)
    ]
)
Q_noisy = np.array(
    [
        pr.concatenate_quaternions(
            pr.quaternion_from_compact_axis_angle(
                rng.normal(scale=0.05, size=3)
            ),
            q,
        )
        for q in Q_true
    ]
)

# %%
# Filtering
# ---------
# The window covers 0.31 seconds. A polynomial of order 3 can follow the
# oscillation within each window.
Q_smooth, omegas, omega_dots = savitzky_golay_quaternions(
    Q_noisy, window_length=31, polyorder=3, dt=dt
)
omegas_fd = pr.quaternion_gradient(Q_noisy, dt)

# %%
# Results
# -------
# The upper row shows the quaternion components, the lower row shows the
# angular velocities.
fig, axes = plt.subplots(2, 1, sharex=True, figsize=(8, 7))
for i, name in enumerate("wxyz"):
    axes[0].plot(t, Q_noisy[:, i], c=f"C{i}", alpha=0.3, lw=1)
    axes[0].plot(t, Q_smooth[:, i], c=f"C{i}", label=f"$q_{name}$")
    axes[0].plot(t, Q_true[:, i], c="k", ls="--", lw=1)
axes[0].set_ylabel("Quaternion")
axes[0].set_title("Noisy (light), smoothed (solid), ground truth (dashed)")
axes[0].legend(loc="upper right", ncol=4)
for i in range(3):
    axes[1].plot(t, omegas_fd[:, i], c=f"C{i}", alpha=0.3, lw=1)
    axes[1].plot(t, omegas[:, i], c=f"C{i}", label=rf"$\omega_{i + 1}$")
    axes[1].plot(t, omegas_true[:, i], c="k", ls="--", lw=1)
axes[1].set_ylim(-4, 4)
axes[1].set_ylabel("Angular velocity [rad/s]")
axes[1].set_title(
    "Finite differences (light), Savitzky-Golay (solid), "
    "ground truth (dashed)"
)
axes[1].legend(loc="upper right", ncol=3)
axes[1].set_xlabel("Time [s]")
plt.tight_layout()
plt.show()
