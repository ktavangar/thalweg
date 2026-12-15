"""A Dirichlet distribution whose concentrations vary smoothly with another coordinate."""

__all__ = ["DirichletSpline"]

from typing import Any

import jax
import jax.numpy as jnp
import numpyro.distributions as dist
from jax.typing import ArrayLike
from jax_cosmo.scipy.interpolate import InterpolatedUnivariateSpline


def eval_spline(knots: jax.Array, vals: jax.Array, x: jax.Array, k: int):
    """Evaluate an interpolating spline through ``(knots, vals)`` at ``x``.

    Parameters
    ----------
    knots : jax.Array
        Knot locations, shape ``(n_knots,)``.
    vals : jax.Array
        Spline values at the knots, shape ``(n_knots,)``.
    x : jax.Array
        Points at which to evaluate the spline.
    k : int
        Spline degree.

    Returns
    -------
    jax.Array
        Spline values at ``x``, same shape as ``x``.

    Notes
    -----
    Uses ``jax_cosmo``'s ``InterpolatedUnivariateSpline`` with
    ``endpoints="not-a-knot"``.
    """
    spl = InterpolatedUnivariateSpline(knots, vals, k=k, endpoints="not-a-knot")
    return spl(x)


class DirichletSpline(dist.Dirichlet):
    r"""A Dirichlet distribution with spline-controlled concentrations.

    Each concentration parameter :math:`\alpha_j(x)` is an interpolating
    spline through values at fixed knots, evaluated at conditioning values
    ``x`` (e.g. phi1). Non-positive spline values are replaced by the
    smallest positive float.

    Parameters
    ----------
    concentration_vals : array_like
        Concentration values at the knot locations, shape
        ``(n_components, n_knots)``.
    knots : array_like
        Spline knot locations, shape ``(n_knots,)``.
    x : array_like
        Values at which to evaluate the splines.
    spline_k : int, optional
        Degree of the spline.
    validate_args : bool, optional
        Passed to `numpyro.distributions.Dirichlet`.

    Raises
    ------
    ValueError
        If ``concentration_vals`` is not two-dimensional.
    """

    def __init__(
        self,
        concentration_vals: ArrayLike,
        knots: ArrayLike,
        x: ArrayLike,
        spline_k: int = 3,
        *,
        validate_args=None,
    ):
        # Should have shape (n_knots, )
        self.knots = jnp.array(knots)

        # Can have any shape
        self.x = jnp.array(x)

        self.spline_k = int(spline_k)

        # Should have shape (n_components, n_knots)
        self.concentration_vals = jnp.array(concentration_vals)
        if jnp.ndim(concentration_vals) != 2:
            msg = "`concentration_vals` must be two dimensional."
            raise ValueError(msg)

        self._spl = jax.vmap(eval_spline, in_axes=(None, 0, None, None))
        conc = self._spl(self.knots, self.concentration_vals, self.x, self.spline_k)

        super().__init__(
            concentration=self._clean_conc(conc),
            validate_args=validate_args,
        )

    @staticmethod
    def _clean_conc(conc):
        # TODO: need to make sure conc values are > 0 -- either do this by passing
        # values through a transform, like sigmoid? Or like here, where we just
        # threshold:
        fl = jnp.float64 if jax.config.jax_enable_x64 else jnp.float32
        return jnp.where(conc > 0, conc, jnp.finfo(fl).tiny).T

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
            Shape of the sample.
        x : array_like, optional
            Values at which to evaluate the splines. If not provided, the
            ``x`` given at initialization is used.

        Returns
        -------
        jax.Array
            Samples on the simplex.
        """
        if x is None:
            return super().sample(key, sample_shape)

        conc = self._spl(self.knots, self.concentration_vals, x, self.spline_k)
        obj = dist.Dirichlet(concentration=self._clean_conc(conc))
        return obj.sample(key, sample_shape)

    def log_prob(self, value: ArrayLike, x: ArrayLike | None = None) -> jax.Array | Any:
        """Evaluate the log probability density.

        Parameters
        ----------
        value : array_like
            Points on the simplex.
        x : array_like, optional
            Values at which to evaluate the splines. If not provided, the
            ``x`` given at initialization is used.

        Returns
        -------
        jax.Array
            Log density of each value.
        """
        if x is None:
            return super().log_prob(value)

        conc = self._spl(self.knots, self.concentration_vals, x, self.spline_k)
        obj = dist.Dirichlet(concentration=self._clean_conc(conc))
        return obj.log_prob(value)
