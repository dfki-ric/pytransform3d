.. _filtering:

=================================
Filtering Positions and Rotations
=================================

Measured positions, orientations, and poses are noisy, e.g., from motion
capture, visual tracking, or hand tracking. :mod:`pytransform3d.trajectories`
provides three families of filters, each for vectors in
:math:`\mathbb{R}^3` (positions), for rotations in SO(3) (unit quaternions),
and for poses in SE(3) (transformation matrices):

* the **centered Savitzky-Golay filter** for offline post-processing,
* the **causal (online) Savitzky-Golay filter** for state and derivative
  estimation in control loops, and
* the **1€ filter** for interactive input with a human in the loop.

------------------------
Jitter and Lag Trade-Off
------------------------

Every filter trades noise reduction against responsiveness. A filter that
averages over a long time removes noise (jitter) well, but its output
follows changes of the signal late (lag). Offline, we can avoid lag by using
samples from the future as well as from the past (centered filters). Online,
only past samples are available, so a causal filter either lags behind or
extrapolates, which amplifies noise.

----------------------------
Which Filter for Which Task?
----------------------------

.. list-table::
   :header-rows: 1
   :widths: 25 25 25 25

   * - Use case
     - R^3
     - SO(3)
     - SE(3)
   * - Offline post-processing (motion capture, logs, demonstrations):
       lowest noise, velocities and accelerations
     - :func:`~pytransform3d.trajectories.savitzky_golay_positions`
     - :func:`~pytransform3d.trajectories.savitzky_golay_quaternions`
     - :func:`~pytransform3d.trajectories.savitzky_golay_transforms`
   * - Online control that needs the current state and its derivatives
       without delay
     - :class:`~pytransform3d.trajectories.SavitzkyGolayPositionFilter`
     - :class:`~pytransform3d.trajectories.SavitzkyGolayQuaternionFilter`
     - :class:`~pytransform3d.trajectories.SavitzkyGolayTransformFilter`
   * - Interactive input with a human in the loop (teleoperation, virtual
       reality, hand or head tracking)
     - :class:`~pytransform3d.trajectories.OneEuroPositionFilter`
     - :class:`~pytransform3d.trajectories.OneEuroQuaternionFilter`
     - :class:`~pytransform3d.trajectories.OneEuroTransformFilter`

In addition, :func:`~pytransform3d.trajectories.savitzky_golay_pqs` filters
positions and quaternions independently (R^3 x SO(3)), and all batch
Savitzky-Golay functions have the option ``mode='causal'`` to compute offline
what the online filter would compute.

**Centered Savitzky-Golay filter.** Each sample is estimated from a window
of samples centered at it. This gives the lowest noise and no systematic
delay, but needs half a window of future samples. Used online, its output
would be delayed by half a window. Use it for offline processing only.

**Causal Savitzky-Golay filter.** Each sample is estimated from the window
that ends at it: the least-squares polynomial [3]_ is evaluated at the newest
sample, so there is no group delay for signals that the polynomial can
represent. The
estimates at the end of a window are noisier than at its center, and they
overshoot when the signal changes faster than the polynomial can follow. Use
it in control loops that need velocities and accelerations.

**1€ filter.** An adaptive first-order low-pass filter [1]_. Its cutoff
frequency grows with the speed of the signal: at rest, a low cutoff frequency
removes jitter; during fast motions, a high cutoff frequency reduces lag. It
is easy to tune and very cheap. It does not predict, does not compensate
latency, and its internal velocity estimate only adapts the cutoff
frequency; it is not meant to be used as a derivative. Use it for interactive
input that a human watches or controls, not for derivative estimation.

Examples:

* :ref:`sphx_glr__auto_examples_plots_plot_savitzky_golay_rotation.py`
* :ref:`sphx_glr__auto_examples_plots_plot_savitzky_golay_transform.py`
* :ref:`sphx_glr__auto_examples_plots_plot_online_savitzky_golay.py`
* :ref:`sphx_glr__auto_examples_plots_plot_one_euro_filter.py`

.. figure:: ../_auto_examples/plots/images/sphx_glr_plot_one_euro_filter_001.png
    :width: 80%
    :align: center

    Simulated 3D hand path with rest phases and fast reaching motions. Left:
    colored dots mark the output of each filter at the same time instants as
    the true position (black). A low-pass filter with a low fixed cutoff
    frequency (beta=0, orange) lags and cuts the corner of the arc. Right:
    zoom into a rest phase. A low-pass filter with a high cutoff frequency
    (green) jitters almost as much as the raw samples (gray). The 1€ filter
    (blue) does neither.

---------------------
Geometric Formulation
---------------------

Rotations and poses do not form a vector space, so we cannot average or fit
polynomials to their components directly (e.g., quaternions or rotation
matrices would not stay normalized or orthonormal, and Euler angles have
singularities and discontinuities). Instead, all filters work in the tangent
space of the group at a reference sample, in which we can use vector
operations, and map the result back to the group.

**Savitzky-Golay filters** [2]_ [3]_ fit a polynomial
:math:`\boldsymbol{\rho}(\tau) = \sum_k \boldsymbol{\rho}_k \tau^k / k!`
to the differences :math:`\log(\boldsymbol{T}_i \boldsymbol{T}_c^{-1})`
between the samples of a window and a reference sample :math:`c` (the center
of the window or its newest sample) by linear least squares. The model is
:math:`\boldsymbol{T}(t_c + \tau) = \exp(\boldsymbol{\rho}(\tau))
\boldsymbol{T}_c`, i.e., perturbations are applied from the left (in the
global frame), which is the convention of pytransform3d. The smoothed sample
is :math:`\exp(\boldsymbol{\rho}_0) \boldsymbol{T}_c`, its velocity is
:math:`\boldsymbol{J}(\boldsymbol{\rho}_0) \boldsymbol{\rho}_1`, and its
acceleration is :math:`(D\boldsymbol{J}(\boldsymbol{\rho}_0) \cdot
\boldsymbol{\rho}_1) \boldsymbol{\rho}_1 + \boldsymbol{J}(\boldsymbol{\rho}_0)
\boldsymbol{\rho}_2`, where :math:`\boldsymbol{J}` is the left Jacobian of
SO(3) or SE(3).

Consequently, angular velocities are expressed in the global frame
(:math:`\dot{\boldsymbol{R}} = [\boldsymbol{\omega}] \boldsymbol{R}`) and
twists :math:`(\boldsymbol{\omega}, \boldsymbol{v})` are spatial twists
(:math:`\dot{\boldsymbol{T}} \boldsymbol{T}^{-1} = [\mathcal{V}]`) by
default. Be careful: the linear part of a spatial twist is
:math:`\boldsymbol{v} = \dot{\boldsymbol{p}} - \boldsymbol{\omega} \times
\boldsymbol{p}`, which is not the velocity :math:`\dot{\boldsymbol{p}}` of
the origin of the moving frame. Body twists
(:math:`\boldsymbol{T}^{-1} \dot{\boldsymbol{T}} = [\mathcal{V}_b]`,
``twist_frame='body'``) are related by the adjoint,
:math:`\mathcal{V}_b = Ad_{\boldsymbol{T}^{-1}} \mathcal{V}_s`; their linear
part is :math:`\boldsymbol{R}^T \dot{\boldsymbol{p}}`. Since
:math:`ad_{\mathcal{V}} \mathcal{V} = \boldsymbol{0}`, the time derivatives
of twists are related by the same adjoint. The SE(3) filters couple rotation
and translation, in contrast to filtering on R^3 x SO(3) with
:func:`~pytransform3d.trajectories.savitzky_golay_pqs`. The result does not
depend on the unit of length: scaling all positions scales the smoothed
positions and the linear parts of the twists accordingly.

**1€ filters** compute the velocity from the difference between the new
sample and the previous filtered sample in the body frame, e.g.,
:math:`\log(\hat{\boldsymbol{q}}_{prev}^{-1} \boldsymbol{q}) \cdot r` for
rotations, where :math:`r` is the sampling rate, low-pass filter it, compute
the cutoff frequency from its norm, and move the filtered sample towards the
new sample along the geodesic: SLERP for rotations and ScLERP (screw linear
interpolation) for poses. For rotations, the norm of the angular velocity
does not depend on the frame. For poses, the linear part of the body twist
is approximately the velocity of the origin of the moving frame expressed in
the moving frame, and there is a separate parameter ``beta_translation``,
because angular and linear speed have different units. For vectors, we use
the norm of the velocity vector to compute one cutoff frequency for all
components, which makes the filter independent of the orientation of the
coordinate frame; ``per_axis=True`` filters each component independently
like the reference implementation of the 1€ filter.

With ``beta=0``, the 1€ filter on SO(3) is the popular quaternion low-pass
filter ``q_hat = quaternion_slerp(q_hat, q, alpha, shortest_path=True)``,
but alpha is computed from the time between samples, so the filter behaves
consistently when the sampling rate varies.

------
Tuning
------

**1€ filter.** Casiez et al. [1]_ suggest a two-step procedure:

1. Set ``beta=0`` and keep the input at rest. Decrease ``min_cutoff`` (in Hz)
   until the jitter is acceptable.
2. Move fast. Increase ``beta`` until the lag is acceptable.

``d_cutoff`` (cutoff frequency for the velocity, default 1 Hz) rarely needs
to be changed. The unit of ``beta`` is Hz per unit of speed, e.g., s Hz / rad
for rotations and s Hz / m for translations in meters. Hence, the value of
``beta`` depends on the units of your data.

**Savitzky-Golay filter.** The window length (in samples, multiplied by the
sampling interval it gives the window duration) and the polynomial order
determine the trade-off. Longer windows and lower orders reduce noise, but
cannot follow fast changes of the signal. The polynomial order should be at
least 2 if you need accelerations. Choose the window duration in relation to
the time scale of the motion that you want to preserve, e.g., a fraction of
the period of the fastest oscillation. Causal filters need a shorter window
or a lower order than centered filters for the same noise level, because
extrapolation to the end of the window amplifies noise.

--------------------------------------
Timestamps and Variable Sampling Rates
--------------------------------------

The batch Savitzky-Golay functions assume a constant sampling interval
``dt``. The online filters take a timestamp with each sample: the online
Savitzky-Golay filters fit the polynomial to the actual time offsets of the
buffered samples, and the 1€ filters compute their smoothing factors from
the actual time between samples. Without timestamps, they use a constant
interval ``dt`` (Savitzky-Golay) or rate ``freq`` (1€) given to the
constructor. Timestamps must be strictly increasing.

-------------------------
Quaternion Sign Ambiguity
-------------------------

The quaternions :math:`\boldsymbol{q}` and :math:`-\boldsymbol{q}`
represent the same rotation. None of the filters depends on the signs of the
input quaternions: they always use the shortest rotation between two
samples. The Savitzky-Golay filters return quaternions in the hemisphere of
the corresponding input quaternions. The 1€ filter returns a continuous
sequence of quaternions, each in the hemisphere of the previous output.
You can use
:func:`~pytransform3d.batch_rotations.smooth_quaternion_trajectory` to make
the signs of a sequence of quaternions continuous.

----------------------------
Startup and Loss of Tracking
----------------------------

The first sample passes through all online filters unchanged. The online
Savitzky-Golay filters use all available samples while their buffer is not
full yet and reduce the polynomial order accordingly, so the first velocity
is zero and the first acceleration is only estimated from the third sample
on. In mode ``'causal'``, the batch functions handle the first samples in
the same way, so they compute exactly what the online filters would compute
and never use future samples. In mode ``'centered'``, the batch functions
estimate the first and last half window from the closest complete window.
When tracking is lost and recovered, call ``reset()`` on
online filters. Otherwise, the filter would interpolate between the last
pose before and the first pose after the gap.

-----------
Limitations
-----------

* The rotation between any two samples that are compared by a filter (two
  samples in the same Savitzky-Golay window, or a new sample and the
  previous filtered sample of a 1€ filter) must be less than :math:`\pi`.
  Otherwise, the logarithmic map takes the shorter way around. Hence, the
  window duration of a Savitzky-Golay filter must be short in comparison to
  the rotational speed.
* The 1€ filters on SO(3) and SE(3) are our own generalizations. Casiez et
  al. only mention that rotation axis and angle can be filtered separately
  and did not evaluate a filter on rotations or poses. For rotations about a
  fixed axis and for pure translations, our filters are equivalent to the
  original scalar and vector filters.
* Polynomials only model the signal locally. When the signal contains
  abrupt changes (e.g., impacts), the Savitzky-Golay filters smooth them out,
  and the causal filter overshoots.

----------
References
----------

.. [1] Casiez, G., Roussel, N., Vogel, D. (2012). 1€ filter: a simple
   speed-based low-pass filter for noisy input in interactive systems. In
   Proceedings of the SIGCHI Conference on Human Factors in Computing Systems
   (CHI), pp. 2527-2530, doi: 10.1145/2207676.2208639.

.. [2] Jongeneel, M. J., Saccon, A. (2022). Geometric Savitzky-Golay
   Filtering of Noisy Rotations on SO(3) with Simultaneous Angular Velocity
   and Acceleration Estimation. In IEEE/RSJ International Conference on
   Intelligent Robots and Systems (IROS), pp. 2962-2968,
   doi: 10.1109/IROS47612.2022.9981409.

.. [3] Savitzky, A., Golay, M. J. E. (1964). Smoothing and Differentiation of
   Data by Simplified Least Squares Procedures. Analytical Chemistry, 36(8),
   pp. 1627-1639, doi: 10.1021/ac60214a047.
