"""Normal and truncated-Normal distributions with spline-controlled parameters.

These are conditional distributions: the mean and width are smooth functions
of another coordinate ``x`` (usually phi1), so they can describe, for example,
how a stream's track in phi2 or proper motion changes along the stream.
"""

__all__ = ["NormalSpline", "TruncatedNormalSpline"]

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import numpyro.distributions as dist
from jax import lax
from jax.typing import ArrayLike
from jax_cosmo.scipy.interpolate import InterpolatedUnivariateSpline

from .convolved import log_normal_convolved, log_truncated_normal_convolved

def _clip_preserve_gradients(x, min_, max_):
    return x + lax.stop_gradient(jnp.clip(x, min_, max_) - x)


class NormalSpline(dist.Distribution):
    r"""A Normal distribution whose loc and scale are splines in another coordinate.

    .. math::

        p(y \mid x) = \mathcal{N}\big(y \mid \mu(x), \sigma(x)\big),

    where :math:`\mu(x)` and :math:`\sigma(x)` are interpolating splines
    through the values ``loc_vals`` and ``scale_vals`` at ``knots``. The
    distribution is conditional on ``x``: its batch shape is ``x.shape``.

    Parameters
    ----------
    loc_vals : array_like
        Loc values at the knot locations, shape ``(n_knots,)``. A scalar gives
        a constant loc.
    scale_vals : array_like
        Scale (standard deviation) values at the knot locations, shape
        ``(n_knots,)``. A scalar gives a constant scale.
    knots : array_like
        Spline knot locations, shape ``(n_knots,)``.
    x : array_like
        Values at which to evaluate the splines (e.g. the phi1 of each star).
    spline_k : int or dict, optional
        Degree of the spline. Either one integer, or a dict with keys
        ``"loc"`` and ``"scale"`` giving the degree of each spline.
    clip_locs, clip_scales : tuple of (float or None, float or None), optional
        ``(min, max)`` bounds that the evaluated loc and scale splines are
        clipped into. The clip is "straight-through": the forward value is
        clipped but gradients pass as if it were not.

    Notes
    -----
    The loc spline uses ``endpoints="not-a-knot"``; the scale spline uses the
    ``jax_cosmo`` default end conditions.
    """

    support = dist.constraints.real

    def __init__(
        self,
        loc_vals: ArrayLike,
        scale_vals: ArrayLike,
        knots: ArrayLike,
        x: ArrayLike,
        spline_k: int | dict[str, int] = 3,
        clip_locs: tuple[float | None, float | None] = (None, None),
        clip_scales: tuple[float | None, float | None] = (None, None),
    ) -> None:
        x = jnp.asarray(x)
        super().__init__(batch_shape=x.shape, event_shape=())

        self.knots = jnp.array(knots)
        self.clip_locs = tuple(clip_locs)
        self.clip_scales = tuple(clip_scales)

        if not isinstance(spline_k, dict):
            spline_k = {"loc": spline_k, "scale": spline_k}
        self.spline_k = spline_k
        self.x = x
        self.loc_vals = jnp.array(loc_vals)
        self.scale_vals = jnp.array(scale_vals)

        # TODO: probably a way to vmap here instead...
        if self.loc_vals.ndim == 0:
            self._loc_spl = lambda _: self.loc_vals
        else:
            self._loc_spl = InterpolatedUnivariateSpline(
                self.knots,
                self.loc_vals,
                k=self.spline_k["loc"],
                endpoints="not-a-knot",  # TODO: make this customizable?
            )

        if self.scale_vals.ndim == 0:
            self._scale_spl = lambda _: self.scale_vals
        else:
            self._scale_spl = InterpolatedUnivariateSpline(
                self.knots,
                self.scale_vals,
                k=self.spline_k["scale"],
                #endpoints="not-a-knot",  # TODO: make this customizable?
            )

    def _make_helper_dist(self, x: ArrayLike | None = None) -> dist.Normal:
        x = self.x if x is None else x
        return dist.Normal(
            loc=_clip_preserve_gradients(self._loc_spl(x), *self.clip_locs),
            scale=_clip_preserve_gradients(self._scale_spl(x), *self.clip_scales),
        )

    def sample(
        self,
        key: jax.Array,
        sample_shape: Any = (),
        x: ArrayLike | None = None,
    ) -> jax.Array | Any:
        """Draw samples from the distribution.

        Parameters
        ----------
        key : jax.Array
            JAX random key.
        sample_shape : tuple, optional
            Leading sample shape.
        x : array_like, optional
            Values at which to evaluate the splines. If not provided, the
            ``x`` given at initialization is used.

        Returns
        -------
        jax.Array
            Samples with shape ``(*sample_shape, *x.shape)``.
        """
        helper = self._make_helper_dist(x)
        return helper.sample(key=key, sample_shape=sample_shape)

    def log_prob(self, value: ArrayLike, x: ArrayLike | None = None) -> jax.Array | Any:
        """Evaluate the log probability density.

        Parameters
        ----------
        value : array_like
            Values to evaluate, broadcastable against ``x``.
        x : array_like, optional
            Values at which to evaluate the splines. If not provided, the
            ``x`` given at initialization is used.

        Returns
        -------
        jax.Array
            Log density of each value.
        """
        helper = self._make_helper_dist(x)
        return helper.log_prob(value)

    def log_prob_convolved(
        self, value: ArrayLike, err: ArrayLike, x: ArrayLike | None = None
    ) -> jax.Array:
        """Log density convolved with per-value Gaussian measurement errors.

        This is ``Normal(loc(x), sqrt(scale(x)**2 + err**2))``. The spline
        ``scale`` stays the intrinsic width. The model uses this in place of
        per-star ``:modeldata`` latents; see `thalweg.distributions.convolved`.

        Parameters
        ----------
        value : array_like
            Observed values.
        err : array_like
            Gaussian measurement uncertainty of each value.
        x : array_like, optional
            Values at which to evaluate the splines. If not provided, the
            ``x`` given at initialization is used.

        Returns
        -------
        jax.Array
            Log density of each value.
        """
        helper = self._make_helper_dist(x)
        return log_normal_convolved(value, helper.loc, helper.scale, err)


class TruncatedNormalSpline(NormalSpline):
    """A truncated Normal whose loc and scale are splines in another coordinate.

    Like `NormalSpline`, but truncated to ``[low, high]``.

    Parameters
    ----------
    loc_vals : array_like
        Loc values at the knot locations.
    scale_vals : array_like
        Scale (standard deviation) values at the knot locations.
    knots : array_like
        Spline knot locations.
    x : array_like
        Values at which to evaluate the splines.
    low, high : float, optional
        Truncation bounds. ``None`` means unbounded on that side.
    spline_k : int or dict, optional
        Degree of the spline. Either one integer, or a dict with keys
        ``"loc"`` and ``"scale"``.
    clip_locs, clip_scales : tuple of (float or None, float or None), optional
        Straight-through clipping bounds for the evaluated loc and scale (see
        `NormalSpline`).

    Notes
    -----
    When both bounds are set, the evaluated loc is additionally clipped
    (straight-through) into ``[low - 3 scale, high + 3 scale]``. Far outside
    the window the truncated-Normal normalization underflows to zero and
    produces infinite log densities and NaN gradients; within this margin it
    is safe.
    """

    def __init__(
        self,
        loc_vals: ArrayLike,
        scale_vals: ArrayLike,
        knots: ArrayLike,
        x: ArrayLike,
        low: Any | None = None,
        high: Any | None = None,
        spline_k: int | dict[str, int] = 3,
        clip_locs: tuple[float | None, float | None] = (None, None),
        clip_scales: tuple[float | None, float | None] = (None, None),
    ) -> None:
        super().__init__(
            loc_vals=loc_vals,
            scale_vals=scale_vals,
            knots=knots,
            x=x,
            spline_k=spline_k,
        )

        self.low = low
        self.high = high

        self.clip_locs = tuple(clip_locs)
        self.clip_scales = tuple(clip_scales)

    def _make_helper_dist(self, x: ArrayLike | None = None) -> dist.Normal:
        x = self.x if x is None else x
        loc = _clip_preserve_gradients(self._loc_spl(x), *self.clip_locs)
        scale = _clip_preserve_gradients(self._scale_spl(x), *self.clip_scales)

        # --- fix for "FloatingPointError: invalid value (nan) encountered
        # in mul" during SVI, verified against real production data ---
        # `clip_locs` (set by the caller, e.g. (-10, 10) for a Uniform(-10,
        # 10) prior on loc_vals) and `low`/`high` (the truncation window,
        # e.g. a narrow data/polygon-derived pm range) are independent and
        # can be very different sizes. During SVI, `loc` (this spline's
        # interpolated mean) is only constrained by `clip_locs`, so nothing
        # stops it from being pushed -- via an Adam step, especially after a
        # huge early loss -- to a value many `scale`s outside [low, high]
        # even though `clip_locs` itself was respected.
        #
        # When that happens, `dist.TruncatedNormal(loc, scale, low, high)`'s
        # normalizing constant Z = CDF(high) - CDF(low) (evaluated in the
        # *standardized*, i.e. (x - loc) / scale, frame) underflows to
        # exactly 0.0 in float arithmetic once loc is far enough outside
        # [low, high] relative to scale. That makes log_prob evaluate to
        # +inf (not -inf!) instead of a large-but-finite negative number,
        # and autodiff resolves the resulting 0/0 in d(log Z)/d(loc) as NaN.
        # That NaN then poisons every parameter sharing this mixture
        # component on the very next Adam step -- this is exactly the
        # observed bug: step 1 loss=-inf (since Trace_ELBO's loss = -ELBO,
        # and ELBO -> +inf when log_prob -> +inf), then step 2 loss=nan,
        # with every `pm2` guide parameter (loc_vals, scale_vals,
        # mixing_distribution, and even the unrelated per-datapoint
        # `:modeldata` sites, since they share the same guide param
        # gradient step) going NaN simultaneously.
        #
        # Reproduced directly: `TruncatedNormal(loc=-10, scale=0.1, low=-5,
        # high=5).log_prob(0.0)` gives `log_prob=inf`, `grad_loc=nan`,
        # `grad_scale=nan`; the same call with `loc` clipped into [-5, 5]
        # first gives a finite (if large, since it's a genuinely unlikely
        # configuration) loss and finite gradients.
        #
        # NOTE: this used to hard-clip `loc` into exactly [low, high]. That
        # over-corrected: a `loc` sitting just outside [low, high] is a
        # completely legitimate fit (e.g. a boundary-pinned/tail-like
        # component, which is exactly what fit_truncated_mixture's
        # unconstrained per-knot optimization can and does converge to --
        # nothing keeps its `loc` inside the truncation window). Verified by
        # direct comparison against a raw scipy.stats.truncnorm evaluation
        # using the same loc/scale/weights: hard-clipping `loc` into
        # [low, high] measurably distorts the density (diff ~0.08 at some
        # grid points in a realistic test case) relative to what was
        # actually fit, which was showing up as "the model doesn't look
        # right at the knots" even though the per-knot fit itself was fine.
        # The actual failure mode above only triggers when `loc` is *many*
        # scales outside [low, high] (the original reproduction used 50
        # scales) -- so clip into a wide, scale-relative margin around
        # [low, high] instead of the window itself. This still makes
        # catastrophic excursions impossible (preventing the NaN), while no
        # longer deforming legitimate fits that are only modestly outside
        # the window.
        #
        # Margin calibration: directly scanned where Z actually underflows
        # to 0 at the float32 precision JAX runs at by default here (not
        # float64) -- log_prob/grad are finite out to ~5.4 scales past the
        # boundary, and blow up (log_prob=inf, grad=nan) at ~5.5 scales and
        # beyond. (The "50 scales" in the original reproduction was just
        # what the production bug happened to hit, not the actual minimal
        # threshold -- it's roughly 10x more headroom than actually needed.)
        # 3 scales of margin stays safely clear of that ~5.5-scale cliff
        # while comfortably covering realistic per-knot fits, which are
        # rarely pushed more than a couple of scales past the window.
        if self.low is not None and self.high is not None:
            margin = 3.0 * scale
            loc = _clip_preserve_gradients(loc, self.low - margin, self.high + margin)

        return dist.TruncatedNormal(
            loc=loc,
            scale=scale,
            low=self.low,
            high=self.high,
        )

    def log_prob_convolved(
        self, value: ArrayLike, err: ArrayLike, x: ArrayLike | None = None
    ) -> jax.Array:
        """Exact log density convolved with per-value Gaussian measurement errors.

        See `thalweg.distributions.convolved`. Uses the same clipped loc and
        scale as `log_prob` (including the NaN-guard margin).

        Parameters
        ----------
        value : array_like
            Observed values. These may lie outside ``[low, high]``.
        err : array_like
            Gaussian measurement uncertainty of each value.
        x : array_like, optional
            Values at which to evaluate the splines.

        Returns
        -------
        jax.Array
            Log density of each value.
        """
        helper = self._make_helper_dist(x)
        base = getattr(helper, "base_dist", helper)  # plain Normal if untruncated
        return log_truncated_normal_convolved(
            value, base.loc, base.scale, err, low=self.low, high=self.high
        )

    @property
    def support(self):
        """numpyro.distributions.constraints.Constraint: ``[low, high]``."""
        if self.low is None and self.high is None:
            return dist.constraints.real
        elif self.low is None:
            return dist.constraints.less_than(self.high)
        elif self.high is None:
            return dist.constraints.greater_than(self.low)
        else:
            return dist.constraints.interval(self.low, self.high)
