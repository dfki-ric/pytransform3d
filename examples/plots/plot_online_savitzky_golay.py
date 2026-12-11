"""
============================
Online Savitzky-Golay Filter
============================

For feedback control, we need smoothed estimates of the current state and
its derivatives online, i.e., only from past samples. The online
Savitzky-Golay filters fit a polynomial to the most recent samples and
evaluate it at the newest sample. Hence, they do not introduce a delay, but
their estimates are noisier than those of a centered Savitzky-Golay filter,
which needs future samples and is only suitable for offline processing.

In this example, we stream a noisy orientation trajectory sample by sample
and compare the online filter
(:class:`~pytransform3d.trajectories.SavitzkyGolayQuaternionFilter`) with
the offline filter
(:func:`~pytransform3d.trajectories.savitzky_golay_quaternions`). We also
show what happens if we use the centered filter online: each estimate is
only available half a window later.

In addition, we stream positions with irregular timestamps to
:class:`~pytransform3d.trajectories.SavitzkyGolayPositionFilter`. The
filter uses the actual time offsets of the samples, so the velocity
estimates are not affected by jitter of the sampling interval.
"""

import matplotlib.pyplot as plt
import numpy as np

import pytransform3d.rotations as pr
from pytransform3d.trajectories import (
    SavitzkyGolayPositionFilter,
    SavitzkyGolayQuaternionFilter,
    savitzky_golay_quaternions,
)

rng = np.random.default_rng(1)

# %%
# Orientations Sampled at a Constant Rate
# ---------------------------------------
# The orientation rotates back and forth about a fixed axis with additional
# noise. We feed it to the online filter sample by sample.
dt = 0.01
t = np.arange(200) * dt
axis = pr.norm_vector(np.array([1.0, 1.0, 0.0]))
angles = np.sin(2.0 * np.pi * t)
omegas_true = 2.0 * np.pi * np.cos(2.0 * np.pi * t)[:, np.newaxis] * axis
Q = np.array(
    [
        pr.quaternion_from_compact_axis_angle(
            a * axis + rng.normal(scale=0.02, size=3)
        )
        for a in angles
    ]
)

window_length = 21
online = SavitzkyGolayQuaternionFilter(window_length, polyorder=2)
online_results = [online(q, ti) for q, ti in zip(Q, t, strict=True)]
Q_online = np.array([r[0] for r in online_results])
omegas_online = np.array([r[1] for r in online_results])

Q_offline, omegas_offline, _ = savitzky_golay_quaternions(
    Q, window_length, polyorder=2, dt=dt
)
delay = (window_length // 2) * dt


def angle_about_axis(Q):
    return np.array(
        [pr.compact_axis_angle_from_quaternion(q).dot(axis) for q in Q]
    )


fig, axes = plt.subplots(2, 1, sharex=True, figsize=(8, 7))
axes[0].plot(t, angle_about_axis(Q), c="0.7", label="Noisy samples")
axes[0].plot(t, angles, c="k", ls="--", lw=1, label="Ground truth")
axes[0].plot(t, angle_about_axis(Q_online), label="Online (causal)")
axes[0].plot(t, angle_about_axis(Q_offline), label="Offline (centered)")
axes[0].plot(
    t + delay,
    angle_about_axis(Q_offline),
    label="Centered filter used online",
)
axes[0].set_ylabel("Angle [rad]")
axes[0].legend(loc="lower left", ncol=2)
axes[1].plot(t, omegas_true.dot(axis), c="k", ls="--", lw=1)
axes[1].plot(t, omegas_online.dot(axis), c="C0")
axes[1].plot(t, omegas_offline.dot(axis), c="C1")
axes[1].plot(t + delay, omegas_offline.dot(axis), c="C2")
axes[1].set_ylabel("Angular velocity [rad/s]")
axes[1].set_xlabel("Time [s]")
plt.tight_layout()
plt.show()

# %%
# Positions with Irregular Timestamps
# -----------------------------------
# The sampling interval varies between 2 and 18 ms. We compare the online
# filter with actual timestamps to the same filter that assumes a constant
# sampling interval.
times = np.cumsum(rng.uniform(0.002, 0.018, size=200))
positions_true = np.column_stack(
    (np.sin(2.0 * np.pi * times), np.cos(np.pi * times), times)
)
velocities_true = np.column_stack(
    (
        2.0 * np.pi * np.cos(2.0 * np.pi * times),
        -np.pi * np.sin(np.pi * times),
        np.ones_like(times),
    )
)
positions = positions_true + rng.normal(scale=0.002, size=positions_true.shape)

with_timestamps = SavitzkyGolayPositionFilter(window_length=15, polyorder=2)
constant_dt = SavitzkyGolayPositionFilter(
    window_length=15, polyorder=2, dt=np.mean(np.diff(times))
)
velocities = np.array(
    [with_timestamps(p, ti)[1] for p, ti in zip(positions, times, strict=True)]
)
velocities_constant_dt = np.array([constant_dt(p)[1] for p in positions])

plt.figure(figsize=(8, 4))
plt.plot(
    times, velocities_true[:, 0], c="k", ls="--", lw=1, label="Ground truth"
)
plt.plot(
    times, velocities_constant_dt[:, 0], c="0.6", label="Assuming constant dt"
)
plt.plot(times, velocities[:, 0], label="Actual timestamps")
plt.ylim(-10, 10)
plt.xlabel("Time [s]")
plt.ylabel("Velocity x [m/s]")
plt.legend(loc="lower left")
plt.tight_layout()
plt.show()
