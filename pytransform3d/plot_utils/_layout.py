"""Layout utilities for matplotlib."""

from __future__ import annotations

from typing import TYPE_CHECKING

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

if TYPE_CHECKING:  # pragma: no cover
    from mpl_toolkits.mplot3d import Axes3D


def make_3d_axis(
    ax_s: float, pos: int = 111, unit: str | None = None, n_ticks: int = 5
) -> Axes3D:
    """Generate new 3D axis.

    Parameters
    ----------
    ax_s : float, optional (default: 1)
        Scaling of the new matplotlib 3d axis

    pos : int, optional (default: 111)
        Position indicator (nrows, ncols, plot_number)

    unit : str, optional (default: None)
        Unit of axes. For example, 'm', 'cm', 'km', ...
        The unit will be shown in the axis label, for example,
        as 'X [m]'.

    n_ticks : int, optional (default: 5)
        Number of ticks on each axis

    Returns
    -------
    ax : Matplotlib 3d axis
        New axis
    """
    try:
        ax = plt.subplot(pos, projection="3d", aspect="equal")
    except NotImplementedError:
        # HACK: workaround for bug in new matplotlib versions (ca. 3.02):
        # "It is not currently possible to manually set the aspect"
        ax = plt.subplot(pos, projection="3d")

    if unit is None:
        xlabel = "X"
        ylabel = "Y"
        zlabel = "Z"
    else:
        xlabel = f"X [{unit}]"
        ylabel = f"Y [{unit}]"
        zlabel = f"Z [{unit}]"

    plt.setp(
        ax,
        xlim=(-ax_s, ax_s),
        ylim=(-ax_s, ax_s),
        zlim=(-ax_s, ax_s),
        xlabel=xlabel,
        ylabel=ylabel,
        zlabel=zlabel,
    )

    for axis in [ax.xaxis, ax.yaxis, ax.zaxis]:
        axis.set_major_locator(MaxNLocator(n_ticks))

    try:
        for axis in [ax.xaxis, ax.yaxis, ax.zaxis]:
            axis.pane.set_color("white")
    except AttributeError:  # pragma: no cover
        # fallback for older versions of matplotlib, deprecated since v3.1
        for axis in [ax.w_xaxis, ax.w_yaxis, ax.w_zaxis]:
            axis.pane.set_color("white")

    return ax


def remove_frame(
    ax: Axes3D,
    left: float = 0.0,
    bottom: float = 0.0,
    right: float = 1.0,
    top: float = 1.0,
):
    """Remove axis and scale bbox.

    Parameters
    ----------
    ax : Matplotlib 3d axis
        Axis from which we remove the frame

    left : float, optional (default: 0)
        Position of left border (between 0 and 1)

    bottom : float, optional (default: 0)
        Position of bottom border (between 0 and 1)

    right : float, optional (default: 1)
        Position of right border (between 0 and 1)

    top : float, optional (default: 1)
        Position of top border (between 0 and 1)
    """
    ax.axis("off")
    plt.subplots_adjust(left=left, bottom=bottom, right=right, top=top)
