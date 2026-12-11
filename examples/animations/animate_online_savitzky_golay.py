"""
====================================
Animate Online Savitzky-Golay Filter
====================================

We stream a noisy pose trajectory sample by sample to the online
Savitzky-Golay filter
(:class:`~pytransform3d.trajectories.SavitzkyGolayTransformFilter`), which
estimates the current pose and twist only from past samples. We compare it
to the centered Savitzky-Golay filter
(:func:`~pytransform3d.trajectories.savitzky_golay_transforms`) used online:
the centered filter needs half a window of future samples, so its estimate
for a time is only available half a window later and trails behind.

Each panel shows the estimated pose as a coordinate frame with a fading
trail, the velocity of its origin (thick arrow) and its angular velocity
(purple arrow), the ground truth path (dashed), and the current true
position and velocity (black).
"""

import matplotlib.animation as animation
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgba
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
from mpl_toolkits.mplot3d.art3d import Line3DCollection

import pytransform3d.rotations as pr
import pytransform3d.transformations as pt
from pytransform3d.plot_utils import Arrow3D, Frame
from pytransform3d.trajectories import (
    SavitzkyGolayTransformFilter,
    savitzky_golay_transforms,
)


def simulate(rng, dt, n_samples):
    """Noisy pose trajectory along a closed curve."""
    t = np.arange(n_samples) * dt
    w = np.pi
    P = np.column_stack(
        (0.4 * np.sin(w * t), 0.2 * np.sin(2.0 * w * t), 0.3 * np.cos(w * t))
    )
    V = np.column_stack(
        (
            0.4 * w * np.cos(w * t),
            0.4 * w * np.cos(2.0 * w * t),
            -0.3 * w * np.sin(w * t),
        )
    )
    A2Bs_true = np.array(
        [
            pt.transform_from(
                pr.matrix_from_compact_axis_angle(
                    [0.4 * np.sin(w * ti), 0.3 * np.cos(w * ti), w * ti]
                ),
                p,
            )
            for ti, p in zip(t, P, strict=True)
        ]
    )
    A2Bs_noisy = np.array(
        [
            pt.transform_from_exponential_coordinates(
                np.hstack(
                    (
                        rng.normal(scale=0.03, size=3),
                        rng.normal(scale=0.008, size=3),
                    )
                )
            )
            @ A2B
            for A2B in A2Bs_true
        ]
    )
    return t, A2Bs_true, V, A2Bs_noisy


def world_velocities(A2Bs, body_twists):
    """Angular velocity and velocity of the origin in the world frame."""
    R = A2Bs[:, :3, :3]
    return (
        np.einsum("nij,nj->ni", R, body_twists[:, :3]),
        np.einsum("nij,nj->ni", R, body_twists[:, 3:]),
    )


def set_arrow(arrow, start, direction, scale):
    end = start + scale * direction
    arrow.set_data(*np.column_stack((start, end)))


def update(step, samples_per_step, n_trail, truth, estimates, artists):
    i = (step + 1) * samples_per_step
    A2Bs_true, V_true = truth
    alphas = np.linspace(0.0, 1.0, n_trail - 1)
    for (_, A2Bs, omegas, V, color), artist in zip(
        estimates, artists, strict=True
    ):
        frame, trail, dot, arrow_v, arrow_omega, arrow_true = artist
        P = A2Bs[max(0, i - n_trail + 1) : i + 1, :3, 3]
        frame.set_data(A2Bs[i])
        trail.set_segments(np.stack((P[:-1], P[1:]), axis=1))
        rgba = np.tile(to_rgba(color), (len(P) - 1, 1))
        rgba[:, 3] = alphas[len(alphas) - len(P) + 1 :]
        trail.set_color(rgba)
        p_true = A2Bs_true[i, :3, 3]
        dot.set_data_3d(*p_true[:, np.newaxis])
        set_arrow(arrow_v, A2Bs[i, :3, 3], V[i], 0.12)
        set_arrow(arrow_omega, A2Bs[i, :3, 3], omegas[i], 0.05)
        set_arrow(arrow_true, p_true, V_true[i], 0.12)
    return [a for group in artists for a in group]


if __name__ == "__main__":
    rng = np.random.default_rng(1)
    dt = 0.01
    t, A2Bs_true, V_true, A2Bs_noisy = simulate(rng, dt, n_samples=200)

    window_length = 21
    online = SavitzkyGolayTransformFilter(
        window_length, polyorder=2, twist_frame="body"
    )
    results = [online(A2B, ti) for A2B, ti in zip(A2Bs_noisy, t, strict=True)]
    A2Bs_online = np.array([r[0] for r in results])
    twists_online = np.array([r[1] for r in results])

    A2Bs_centered, twists_centered, _ = savitzky_golay_transforms(
        A2Bs_noisy, window_length, polyorder=2, dt=dt, twist_frame="body"
    )
    # The estimate for time t is only available at t + delay. Before the
    # first estimate is available, we show the first sample.
    half_window = window_length // 2
    A2Bs_delayed = np.empty_like(A2Bs_centered)
    A2Bs_delayed[half_window:] = A2Bs_centered[:-half_window]
    A2Bs_delayed[:half_window] = A2Bs_noisy[0]
    twists_delayed = np.zeros_like(twists_centered)
    twists_delayed[half_window:] = twists_centered[:-half_window]

    estimates = [
        ("Online (causal)", A2Bs_online)
        + world_velocities(A2Bs_online, twists_online)
        + ("tab:orange",),
        (
            f"Centered used online (delay {half_window * dt:.1f} s)",
            A2Bs_delayed,
        )
        + world_velocities(A2Bs_delayed, twists_delayed)
        + ("tab:green",),
    ]

    fig = plt.figure(figsize=(10, 5.2))
    P_true = A2Bs_true[:, :3, 3]
    center = 0.5 * (P_true.min(axis=0) + P_true.max(axis=0))
    radius = 0.5 * np.ptp(P_true, axis=0).max() + 0.08
    artists = []
    for k, (title, A2Bs, _, _, color) in enumerate(estimates):
        ax = fig.add_subplot(1, 2, k + 1, projection="3d")
        ax.set_title(title, color=color)
        ax.plot(*P_true.T, c="k", ls="--", lw=0.8, alpha=0.5)
        frame = Frame(A2Bs[0], s=0.05, lw=2)
        frame.add_frame(ax)
        trail = Line3DCollection([], lw=3)
        ax.add_collection(trail)
        (dot,) = ax.plot([], [], [], "o", c="k", ms=4)
        arrows = []
        for c, lw in ((color, 3), ("tab:purple", 2), ("k", 1)):
            arrow = Arrow3D(
                [0, 0],
                [0, 0],
                [0, 0],
                mutation_scale=15,
                lw=lw,
                arrowstyle="-|>",
                color=c,
            )
            ax.add_artist(arrow)
            arrows.append(arrow)
        artists.append((frame, trail, dot, *arrows))
        ax.set_xlim((center[0] - radius, center[0] + radius))
        ax.set_ylim((center[1] - radius, center[1] + radius))
        ax.set_zlim((center[2] - radius, center[2] + radius))
        ax.set_box_aspect((1, 1, 1))
        for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
            axis.set_major_locator(MaxNLocator(3))
        ax.tick_params(labelsize=7, pad=0)
        ax.set_xlabel("x [m]", fontsize=8, labelpad=-4)
        ax.set_ylabel("y [m]", fontsize=8, labelpad=-4)
        ax.set_zlabel("z [m]", fontsize=8, labelpad=-4)
        ax.view_init(elev=25, azim=-50)
        ax.legend(
            handles=[
                Line2D([], [], c=color, lw=3, label="Velocity"),
                Line2D([], [], c="tab:purple", lw=2, label="Angular velocity"),
                Line2D(
                    [], [], c="k", lw=1, marker="o", ms=4, label="Ground truth"
                ),
            ],
            loc="upper left",
        )
    fig.subplots_adjust(left=0.0, right=1.0, bottom=0.0, top=0.93, wspace=0.0)

    samples_per_step = 2
    n_frames = len(t) // samples_per_step - 1
    anim = animation.FuncAnimation(
        fig,
        update,
        n_frames,
        fargs=(
            samples_per_step,
            20,
            (A2Bs_true, V_true),
            estimates,
            artists,
        ),
        interval=1000 * samples_per_step * dt,
        blit=False,
    )

    plt.show()
