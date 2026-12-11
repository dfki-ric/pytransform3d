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
for positions
(:class:`~pytransform3d.trajectories.OneEuroPositionFilter`) and orientations
(:class:`~pytransform3d.trajectories.OneEuroQuaternionFilter`).
"""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

import pytransform3d.batch_rotations as pbr
import pytransform3d.plot_utils as ppu
import pytransform3d.rotations as pr
from pytransform3d.trajectories import (
    OneEuroPositionFilter,
    OneEuroQuaternionFilter,
)

# %%
# Simulated Hand Tracking
# -----------------------
# The hand rests, reaches 30 cm forward along an arc within 0.3 seconds while
# it rotates by 90 degrees, rests again, and moves back.
rng = np.random.default_rng(2)
times = np.cumsum(rng.uniform(0.008, 0.014, size=400))


def smoothstep(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


profile = smoothstep((times - 1.0) / 0.3) - smoothstep((times - 2.8) / 0.3)
axis = pr.norm_vector(np.array([0.2, 1.0, 0.3]))
angles_true = 0.5 * np.pi * profile
positions_true = np.column_stack(
    (0.3 * profile, 0.15 * profile, 0.1 * np.sin(np.pi * profile))
)
Q_true = np.array(
    [pr.quaternion_from_compact_axis_angle(a * axis) for a in angles_true]
)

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
    "Low-pass, 0.5 Hz": (
        OneEuroQuaternionFilter(min_cutoff=0.5, beta=0.0),
        OneEuroPositionFilter(min_cutoff=0.5, beta=0.0),
        "tab:orange",
    ),
    "Low-pass, 5 Hz": (
        OneEuroQuaternionFilter(min_cutoff=5.0, beta=0.0),
        OneEuroPositionFilter(min_cutoff=5.0, beta=0.0),
        "tab:green",
    ),
    "1€, min. 0.5 Hz": (
        OneEuroQuaternionFilter(min_cutoff=0.5, beta=1.5),
        OneEuroPositionFilter(min_cutoff=0.5, beta=20.0),
        "tab:blue",
    ),
}
results = {}
for name, (rotation_filter, position_filter, color) in filters.items():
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
        color,
    )

# %%
# Plotting Functions
# ------------------
# Each figure has two panels. The left panel shows the whole stream. At a few
# time instants during the first fast motion, we mark the true value (black)
# and the output of each filter at the same time (colored), connected by thin
# lines, so that the lag becomes visible. The right panel zooms into the
# first rest phase, in which you can see the jitter.
instants = np.searchsorted(times, [1.1, 1.22])
rest = (times > 0.4) & (times < 0.95)
legend_handles = [
    Line2D([], [], c="0.5", marker=".", ls="", label="Raw"),
    Line2D([], [], c="k", ls="--", lw=1, label="Ground truth"),
] + [
    Line2D([], [], c=color, lw=2, label=name)
    for name, (_, _, color) in results.items()
]


def set_limits(ax, X, margin):
    """Tight limits with equal scaling of all axes."""
    lo = X.min(axis=0) - margin
    hi = X.max(axis=0) + margin
    ax.set_xlim((lo[0], hi[0]))
    ax.set_ylim((lo[1], hi[1]))
    ax.set_zlim((lo[2], hi[2]))
    ax.set_box_aspect(hi - lo)


def plot_stream(ax, X_raw, X_true, X_filtered):
    ax.scatter(*X_raw.T, s=3, c="0.5", alpha=0.3)
    ax.plot(*X_true.T, c="k", ls="--", lw=1)
    for X, color in X_filtered:
        ax.plot(*X.T, c=color, lw=1.5)
    for i in instants:
        for X, color in X_filtered:
            ax.plot(*np.vstack((X_true[i], X[i])).T, c=color, lw=0.8)
            ax.scatter(
                *X[i], c=color, s=30, edgecolors="k", lw=0.5, depthshade=False
            )
        ax.scatter(*X_true[i], c="k", s=20, depthshade=False)


def plot_rest(ax, X_raw, X_true, X_filtered, unit):
    """Zoom into the rest phase: a cube centered at the true value."""
    center = X_true[0]
    ax.scatter(*X_raw[rest].T, s=6, c="0.5", alpha=0.5)
    for X, color in X_filtered:
        ax.plot(*X[rest].T, c=color, lw=1.5)
    ax.scatter(*center, c="k", s=40, marker="x", depthshade=False)
    radius = np.abs(X_raw[rest] - center).max()
    ax.set_xlim((center[0] - radius, center[0] + radius))
    ax.set_ylim((center[1] - radius, center[1] + radius))
    ax.set_zlim((center[2] - radius, center[2] + radius))
    ax.set_box_aspect((1, 1, 1))
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.set_major_locator(MaxNLocator(4))
    ax.set_xlabel(f"x{unit}")
    ax.set_ylabel(f"y{unit}")
    ax.set_zlabel(f"z{unit}")


# %%
# Positions
# ---------
# The low-pass filter with a high cutoff frequency (green) follows the fast
# motion, but jitters at rest almost as much as the raw samples. The
# low-pass filter with a low cutoff frequency (orange) is smooth at rest, but
# lags behind and cuts the corner of the arc. The 1€ filter (blue) combines
# the best of both. Positions are given in centimeters.
P_filtered = [(100.0 * P, c) for _, P, c in results.values()]
fig = plt.figure(figsize=(11, 5.5))
ax = fig.add_subplot(121, projection="3d")
ax.set_title("Position: fast reaching motions")
plot_stream(ax, 100.0 * positions, 100.0 * positions_true, P_filtered)
set_limits(ax, 100.0 * positions_true, margin=1.0)
ax.set_xlabel("x [cm]")
ax.set_ylabel("y [cm]")
ax.set_zlabel("z [cm]")
ax.view_init(elev=30, azim=-60)
ax = fig.add_subplot(122, projection="3d")
ax.set_title("Position: jitter at rest (zoom)")
plot_rest(
    ax, 100.0 * positions, 100.0 * positions_true, P_filtered, unit=" [cm]"
)
ax.view_init(elev=25, azim=-70)
fig.legend(handles=legend_handles, loc="lower center", ncol=5)
fig.subplots_adjust(left=0.0, right=0.97, bottom=0.1, top=0.93, wspace=0.1)
plt.show()

# %%
# Orientations
# ------------
# We represent each orientation by the tip of its rotated x-axis on the unit
# sphere. The coordinate frames show the true orientation at the start and
# at the end of the first motion.
x_raw = pbr.matrices_from_quaternions(Q)[:, :, 0]
x_true = pbr.matrices_from_quaternions(Q_true)[:, :, 0]
x_filtered = [
    (pbr.matrices_from_quaternions(Q_filtered)[:, :, 0], c)
    for Q_filtered, _, c in results.values()
]
fig = plt.figure(figsize=(11, 5.5))
ax = fig.add_subplot(121, projection="3d")
ax.set_title("Orientation: fast rotations")
ppu.plot_sphere(ax, radius=1.0, n_steps=24, alpha=0.08, color="k")
for q in (Q_true[0], Q_true[-180]):
    pr.plot_basis(ax, R=pr.matrix_from_quaternion(q), lw=1.5, alpha=0.6)
plot_stream(ax, x_raw, x_true, x_filtered)
ax.set_xlim((-1, 1))
ax.set_ylim((-1, 1))
ax.set_zlim((-1, 1))
ax.set_box_aspect((1, 1, 1))
ax.view_init(elev=20, azim=75)
ax = fig.add_subplot(122, projection="3d")
ax.set_title("Orientation: jitter at rest (zoom)")
plot_rest(ax, x_raw, x_true, x_filtered, unit="")
ax.view_init(elev=15, azim=20)
fig.legend(handles=legend_handles, loc="lower center", ncol=5)
fig.subplots_adjust(left=0.0, right=0.97, bottom=0.1, top=0.93, wspace=0.1)
plt.show()
