"""
=====================
Animate the 1€ Filter
=====================

We stream a simulated hand tracking pose with rest phases and fast reaching
motions to a low-pass filter with a fixed low cutoff frequency and to the
1€ filter (:class:`~pytransform3d.trajectories.OneEuroTransformFilter`).
The raw measurement jitters at rest, the low-pass filter is smooth at rest
but lags behind during fast motions, and the 1€ filter is smooth at rest and
follows fast motions. Each panel shows the current pose as a coordinate
frame, a fading trail of recent positions, the ground truth path (dashed),
and the current true position (black dot).
"""

import matplotlib.animation as animation
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgba
from matplotlib.ticker import MaxNLocator
from mpl_toolkits.mplot3d.art3d import Line3DCollection

import pytransform3d.rotations as pr
import pytransform3d.transformations as pt
from pytransform3d.plot_utils import Frame
from pytransform3d.trajectories import OneEuroTransformFilter


def smoothstep(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def simulate_hand(rng, n_samples=330):
    """Hand tracking stream at about 90 Hz with irregular timestamps."""
    times = np.cumsum(rng.uniform(0.008, 0.014, size=n_samples))
    profile = smoothstep((times - 0.7) / 0.3) - smoothstep((times - 2.2) / 0.3)
    axis = pr.norm_vector(np.array([0.2, 1.0, 0.3]))
    positions = np.column_stack(
        (0.3 * profile, 0.15 * profile, 0.1 * np.sin(np.pi * profile))
    )
    A2Bs_true = np.array(
        [
            pt.transform_from(
                pr.matrix_from_compact_axis_angle(0.5 * np.pi * s * axis), p
            )
            for s, p in zip(profile, positions, strict=True)
        ]
    )
    A2Bs_raw = np.array(
        [
            pt.transform_from_exponential_coordinates(
                np.hstack(
                    (
                        rng.normal(scale=0.05, size=3),
                        rng.normal(scale=0.006, size=3),
                    )
                )
            )
            @ A2B
            for A2B in A2Bs_true
        ]
    )
    return times, A2Bs_true, A2Bs_raw


def update(step, samples_per_step, n_trail, A2Bs_true, estimates, artists):
    i = (step + 1) * samples_per_step
    alphas = np.linspace(0.0, 1.0, n_trail - 1)
    for (_, A2Bs, color), (frame, trail, dot) in zip(
        estimates, artists, strict=True
    ):
        frame.set_data(A2Bs[i])
        P = A2Bs[max(0, i - n_trail + 1) : i + 1, :3, 3]
        trail.set_segments(np.stack((P[:-1], P[1:]), axis=1))
        rgba = np.tile(to_rgba(color), (len(P) - 1, 1))
        rgba[:, 3] = alphas[len(alphas) - len(P) + 1 :]
        trail.set_color(rgba)
        dot.set_data_3d(*A2Bs_true[i, :3, 3, np.newaxis])
    return [a for group in artists for a in group]


if __name__ == "__main__":
    rng = np.random.default_rng(2)
    times, A2Bs_true, A2Bs_raw = simulate_hand(rng)

    low_pass = OneEuroTransformFilter(min_cutoff=0.5)
    one_euro = OneEuroTransformFilter(
        min_cutoff=0.5, beta=1.5, beta_translation=20.0
    )
    estimates = [
        ("Raw measurement", A2Bs_raw, "0.5"),
        (
            "Low-pass, 0.5 Hz",
            np.array(
                [
                    low_pass(A2B, t)
                    for A2B, t in zip(A2Bs_raw, times, strict=True)
                ]
            ),
            "tab:orange",
        ),
        (
            "1€ filter",
            np.array(
                [
                    one_euro(A2B, t)
                    for A2B, t in zip(A2Bs_raw, times, strict=True)
                ]
            ),
            "tab:blue",
        ),
    ]

    fig = plt.figure(figsize=(12, 3.8))
    P_true = A2Bs_true[:, :3, 3]
    lo = P_true.min(axis=0) - 0.06
    hi = P_true.max(axis=0) + 0.06
    artists = []
    for k, (title, A2Bs, color) in enumerate(estimates):
        ax = fig.add_subplot(1, 3, k + 1, projection="3d")
        ax.set_title(title, color=color if k > 0 else "k")
        ax.plot(*P_true.T, c="k", ls="--", lw=0.8, alpha=0.5)
        frame = Frame(A2Bs[0], s=0.03, lw=2)
        frame.add_frame(ax)
        trail = Line3DCollection([], lw=3)
        ax.add_collection(trail)
        (dot,) = ax.plot([], [], [], "o", c="k", ms=4)
        artists.append((frame, trail, dot))
        ax.set_xlim((lo[0], hi[0]))
        ax.set_ylim((lo[1], hi[1]))
        ax.set_zlim((lo[2], hi[2]))
        ax.set_box_aspect(hi - lo, zoom=1.1)
        for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
            axis.set_major_locator(MaxNLocator(3))
        ax.tick_params(labelsize=7, pad=0)
        ax.set_xlabel("x [m]", fontsize=8, labelpad=-4)
        ax.set_ylabel("y [m]", fontsize=8, labelpad=-4)
        ax.view_init(elev=30, azim=-60)
    fig.subplots_adjust(
        left=0.0, right=0.97, bottom=0.04, top=0.92, wspace=0.08
    )

    samples_per_step = 4
    n_frames = len(times) // samples_per_step - 1
    anim = animation.FuncAnimation(
        fig,
        update,
        n_frames,
        fargs=(samples_per_step, 20, A2Bs_true, estimates, artists),
        interval=1000 * samples_per_step * np.mean(np.diff(times)),
        blit=False,
    )

    plt.show()
