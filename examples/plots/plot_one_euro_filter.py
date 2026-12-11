"""
=========
1€ Filter
=========

Tracking data of a human hand (e.g., for teleoperation) is noisy. At rest,
the noise appears as jitter. A low-pass filter with a low cutoff frequency
removes the jitter, but introduces lag during fast motions. The 1€ filter
adapts its cutoff frequency to the speed of the signal: low at rest (less
jitter), high during fast motions (less lag).

We simulate a hand tracking stream at about 90 Hz with irregular timestamps
that alternates between rest phases and fast motions. We compare the raw
samples, a low-pass filter with fixed cutoff frequency (1€ filter with
beta=0, i.e., repeated SLERP towards the new sample with a smoothing factor
that depends on the time between samples), and the 1€ filter with beta > 0
for orientations
(:class:`~pytransform3d.trajectories.OneEuroQuaternionFilter`) and positions
(:class:`~pytransform3d.trajectories.OneEuroPositionFilter`).
"""

import matplotlib.pyplot as plt
import numpy as np

import pytransform3d.rotations as pr
from pytransform3d.trajectories import (
    OneEuroPositionFilter,
    OneEuroQuaternionFilter,
)

# %%
# Simulated Hand Tracking
# -----------------------
# The hand rests, rotates quickly by 90 degrees about a fixed axis and moves
# by 30 cm within 0.3 seconds, rests again, and moves back.
rng = np.random.default_rng(2)
times = np.cumsum(rng.uniform(0.008, 0.014, size=400))


def smoothstep(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


profile = smoothstep((times - 1.0) / 0.3) - smoothstep((times - 2.8) / 0.3)
axis = pr.norm_vector(np.array([0.2, 1.0, 0.3]))
angles_true = 0.5 * np.pi * profile
positions_true = np.column_stack((0.3 * profile, 0.1 * profile, 0.0 * profile))

Q = np.array(
    [
        pr.quaternion_from_compact_axis_angle(
            a * axis + rng.normal(scale=0.01, size=3)
        )
        for a in angles_true
    ]
)
positions = positions_true + rng.normal(scale=0.002, size=positions_true.shape)

# %%
# Filtering
# ---------
# We follow the tuning procedure of Casiez et al.: first, we set beta to 0 and
# decrease min_cutoff until the jitter at rest is acceptable (0.5 Hz). Then,
# we increase beta until the lag during fast motions is acceptable. For
# comparison, we also show a low-pass filter with a higher fixed cutoff
# frequency (5 Hz), which has less lag but more jitter.
filters = {
    "beta=0, min_cutoff=0.5 Hz": (
        OneEuroQuaternionFilter(min_cutoff=0.5, beta=0.0),
        OneEuroPositionFilter(min_cutoff=0.5, beta=0.0),
    ),
    "beta=0, min_cutoff=5 Hz": (
        OneEuroQuaternionFilter(min_cutoff=5.0, beta=0.0),
        OneEuroPositionFilter(min_cutoff=5.0, beta=0.0),
    ),
    "1€, min_cutoff=0.5 Hz": (
        OneEuroQuaternionFilter(min_cutoff=0.5, beta=1.5),
        OneEuroPositionFilter(min_cutoff=0.5, beta=20.0),
    ),
}
results = {}
for name, (rotation_filter, position_filter) in filters.items():
    results[name] = (
        np.array(
            [rotation_filter(q, t) for q, t in zip(Q, times, strict=True)]
        ),
        np.array(
            [
                position_filter(p, t)
                for p, t in zip(positions, times, strict=True)
            ]
        ),
    )


def angle_about_axis(Q):
    return np.degrees(
        [pr.compact_axis_angle_from_quaternion(q).dot(axis) for q in Q]
    )


# %%
# Results
# -------
# The left column shows the whole stream, the right column zooms into the
# first rest phase, in which you can see the jitter.
fig, axes = plt.subplots(
    2, 2, figsize=(10, 7), gridspec_kw={"width_ratios": [2, 1]}
)
rest = times < 0.9
for col, mask in enumerate([np.ones_like(times, dtype=bool), rest]):
    axes[0, col].plot(
        times[mask], angle_about_axis(Q[mask]), c="0.7", label="Raw"
    )
    axes[1, col].plot(times[mask], 100.0 * positions[mask, 0], c="0.7")
    for name, (Q_filtered, positions_filtered) in results.items():
        axes[0, col].plot(
            times[mask], angle_about_axis(Q_filtered[mask]), label=name
        )
        axes[1, col].plot(times[mask], 100.0 * positions_filtered[mask, 0])
    axes[1, col].set_xlabel("Time [s]")
axes[0, 0].set_ylabel("Rotation angle [deg]")
axes[1, 0].set_ylabel("Position x [cm]")
axes[0, 0].set_title("Stream")
axes[0, 1].set_title("Rest phase (zoom)")
axes[0, 0].legend(loc="upper left")
plt.tight_layout()
plt.show()
