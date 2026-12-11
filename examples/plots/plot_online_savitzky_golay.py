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

In this example, we stream a noisy 3D path sample by sample and compare the
online filter
(:class:`~pytransform3d.trajectories.SavitzkyGolayPositionFilter`) with the
offline filter
(:func:`~pytransform3d.trajectories.savitzky_golay_positions`). We also show
what happens if we use the centered filter online: each estimate is only
available half a window later. The online filters for orientations
(:class:`~pytransform3d.trajectories.SavitzkyGolayQuaternionFilter`) and
poses (:class:`~pytransform3d.trajectories.SavitzkyGolayTransformFilter`)
behave in the same way.

In addition, we stream positions with irregular timestamps. The online
filter uses the actual time offsets of the samples, so the velocity
estimates are not affected by jitter of the sampling interval.
"""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

import pytransform3d.plot_utils as ppu
from pytransform3d.trajectories import (
    SavitzkyGolayPositionFilter,
    savitzky_golay_positions,
)

rng = np.random.default_rng(1)


def path(t):
    """Ground truth path and its velocity."""
    w = 2.0 * np.pi * 0.5
    p = np.column_stack(
        (0.4 * np.sin(w * t), 0.2 * np.sin(2.0 * w * t), 0.3 * np.cos(w * t))
    )
    v = np.column_stack(
        (
            0.4 * w * np.cos(w * t),
            0.4 * w * np.cos(2.0 * w * t),
            -0.3 * w * np.sin(w * t),
        )
    )
    return p, v


def set_limits(ax, P, margin=0.1):
    center = 0.5 * (P.min(axis=0) + P.max(axis=0))
    radius = 0.5 * np.ptp(P, axis=0).max() + margin
    ax.set_xlim((center[0] - radius, center[0] + radius))
    ax.set_ylim((center[1] - radius, center[1] + radius))
    ax.set_zlim((center[2] - radius, center[2] + radius))
    ax.set_box_aspect((1, 1, 1))


# %%
# Positions Sampled at a Constant Rate
# ------------------------------------
# A point moves along a closed 3D curve. We add noise to its position and
# feed the samples to the online filter one by one.
dt = 0.01
t = np.arange(200) * dt
P_true, V_true = path(t)
P = P_true + rng.normal(scale=0.01, size=P_true.shape)

window_length = 21
online = SavitzkyGolayPositionFilter(window_length, polyorder=2)
online_results = [online(p, ti) for p, ti in zip(P, t, strict=True)]
P_online = np.array([r[0] for r in online_results])

P_offline = savitzky_golay_positions(P, window_length, polyorder=2, dt=dt)[0]

# %%
# The centered filter needs half a window of future samples, so if we used
# it online, at time t we would only know its estimate for the time t - delay.
half_window = window_length // 2
P_centered_online = np.vstack(
    (np.full((half_window, 3), np.nan), P_offline[:-half_window])
)

# %%
# Each panel shows the noisy samples (gray), the ground truth (dashed), and
# the estimate that is available at each time. At a few time instants, we
# connect the true position (black dot) to the estimate available at the
# same time (colored dot). The online filter has no delay, but it is noisier.
# The centered filter is smooth and accurate offline, but used online it
# trails behind the true position.
instants = [45, 90, 130, 175]
methods = [
    ("Online (causal)", P_online, "tab:orange"),
    ("Offline (centered)", P_offline, "tab:blue"),
    ("Centered used online", P_centered_online, "tab:green"),
]
fig = plt.figure(figsize=(14, 5))
for k, (title, P_estimate, color) in enumerate(methods):
    ax = fig.add_subplot(1, 3, k + 1, projection="3d")
    ax.set_title(title)
    ax.scatter(*P.T, s=4, c="0.5", alpha=0.3)
    ax.plot(*P_true.T, c="k", ls="--", lw=1)
    ax.plot(*P_estimate.T, c=color, lw=2)
    for i in instants:
        ax.plot(*np.vstack((P_true[i], P_estimate[i])).T, c="k", lw=1)
        ax.scatter(*P_true[i], c="k", s=25, depthshade=False)
        ax.scatter(
            *P_estimate[i], c=color, s=40, edgecolors="k", depthshade=False
        )
    set_limits(ax, P_true, margin=0.02)
    ax.view_init(elev=25, azim=-50)
fig.legend(
    handles=[
        Line2D([], [], c="0.5", marker=".", ls="", label="Noisy samples"),
        Line2D([], [], c="k", ls="--", lw=1, label="Ground truth"),
        Line2D([], [], c="k", marker="o", ls="", label="True position at t"),
        Line2D(
            [],
            [],
            c="0.7",
            marker="o",
            mec="k",
            ls="",
            label="Estimate available at t",
        ),
    ],
    loc="lower center",
    ncol=4,
)
fig.subplots_adjust(left=0.0, right=1.0, bottom=0.08, top=0.95, wspace=0.0)
plt.show()

# %%
# Positions with Irregular Timestamps
# -----------------------------------
# The sampling interval varies between 2 and 18 ms. We compare the online
# filter with actual timestamps to the same filter that assumes a constant
# sampling interval. The arrows show the estimated velocities (thin black
# arrows: ground truth). If we ignore the actual timestamps, the velocity
# estimates jump around.
times = np.cumsum(rng.uniform(0.002, 0.018, size=200))
P_true, V_true = path(times)
P = P_true + rng.normal(scale=0.002, size=P_true.shape)

with_timestamps = SavitzkyGolayPositionFilter(window_length=15, polyorder=2)
constant_dt = SavitzkyGolayPositionFilter(
    window_length=15, polyorder=2, dt=np.mean(np.diff(times))
)
V = np.array(
    [with_timestamps(p, ti)[1] for p, ti in zip(P, times, strict=True)]
)
V_constant_dt = np.array([constant_dt(p)[1] for p in P])

fig = plt.figure(figsize=(11, 5.5))
for k, (title, V_estimate, color) in enumerate(
    [
        ("Assuming constant dt", V_constant_dt, "tab:red"),
        ("Actual timestamps", V, "tab:orange"),
    ]
):
    ax = fig.add_subplot(1, 2, k + 1, projection="3d")
    ax.set_title(title)
    ax.plot(*P_true.T, c="k", ls="--", lw=1)
    for i in range(20, len(times), 12):
        ppu.plot_vector(
            ax, P_true[i], V_true[i], s=0.2, arrowstyle="-|>", color="k", lw=1
        )
        ppu.plot_vector(
            ax,
            P_true[i],
            V_estimate[i],
            s=0.2,
            arrowstyle="-|>",
            color=color,
            lw=1.5,
            alpha=0.8,
        )
    set_limits(ax, P_true)
    ax.view_init(elev=25, azim=-50)
    ax.legend(
        handles=[
            Line2D([], [], c="k", ls="--", lw=1, label="Ground truth path"),
            Line2D([], [], c="k", lw=1, label="True velocity"),
            Line2D([], [], c=color, lw=2, label="Estimated velocity"),
        ],
        loc="upper left",
    )
fig.subplots_adjust(left=0.0, right=1.0, bottom=0.02, top=0.93, wspace=0.0)
plt.show()
