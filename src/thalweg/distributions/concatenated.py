"""Glue independent distributions together into one multi-dimensional distribution.

`ConcatenatedDistributions` treats a list of independent distributions as one
distribution whose event is the concatenation of their events. The matching
`ConcatenatedConstraints` (its support) and `ConcatenatedTransforms` (the
bijection to that support, registered with numpyro's ``biject_to``) let
numpyro handle it like any other distribution, for example in an
`~numpyro.infer.autoguide` or when it is the prior of a parameter.
"""

__all__ = ["ConcatenatedDistributions"]

import jax
import jax.numpy as jnp
import numpyro.distributions as dist
from jax.typing import ArrayLike
from numpyro.distributions.constraints import Constraint
from numpyro.distributions.transforms import Transform, biject_to

from thalweg.utils import slice_along_axis


class ConcatenatedDistributions(dist.Distribution):
    r"""A product of independent distributions with a concatenated event.

    For component distributions :math:`p_1, \dots, p_M` with event sizes
    :math:`n_1, \dots, n_M`, a value :math:`\boldsymbol{x}` of length
    :math:`\sum_m n_m` is split into consecutive blocks and

    .. math::

        \ln p(\boldsymbol{x}) = \sum_{m=1}^{M} \ln p_m(\boldsymbol{x}_m).

    Parameters
    ----------
    dists : list of numpyro.distributions.Distribution
        The component distributions. A scalar-event distribution takes one
        slot; a distribution with ``event_shape=(n,)`` takes ``n`` slots.

    Notes
    -----
    The batch shape is the broadcast of the components' batch shapes.
    Conditional data (e.g. the ``x`` of a spline distribution) is not
    passed through; it must already be stored in each component.
    """

    def __init__(self, dists: list[dist.Distribution]) -> None:

        self._dists = dists

        # Set up the distribution support
        self._sizes = [
            dist_.event_shape[0] if dist_.event_shape else 1 for dist_ in dists
        ]
        self._support = ConcatenatedConstraints(
            [dist_.support for dist_ in dists],
            sizes=self._sizes,
        )

        super().__init__(
            batch_shape=jnp.broadcast_shapes(*[dist_.batch_shape for dist_ in dists]),
            event_shape=(sum(self._sizes),),
        )

    @property
    def support(self):
        """ConcatenatedConstraints: The concatenation of the components' supports."""
        return self._support

    def component_log_probs(self, value: ArrayLike) -> jax.Array:
        """Compute the log probability of each component distribution.

        Parameters
        ----------
        value : array_like
            Values with shape ``(..., sum(sizes))``.

        Returns
        -------
        jax.Array
            Shape ``(..., M)``: one log probability per component distribution.

        Notes
        -----
        This ignores conditional data (see the class notes).
        """
        value = jnp.asarray(value)

        # TODO: maybe need better logic here?
        pre_shape = self.batch_shape if self.batch_shape != () else value.shape[:-1]

        lps = []

        i = 0
        for dist_, size in zip(self._dists, self._sizes, strict=True):
            this_value = value[..., i : i + size]
            shape = (*pre_shape, size) if size > 1 else pre_shape
            lp = dist_.log_prob(this_value.reshape(shape))
            lps.append(lp.reshape((*pre_shape, 1)))
            i += size

        return jnp.concatenate(lps, axis=-1)

    def log_prob(self, value: ArrayLike) -> jax.Array:
        """Compute the log probability of the concatenated distribution.

        Parameters
        ----------
        value : array_like
            Values with shape ``(..., sum(sizes))``.

        Returns
        -------
        jax.Array
            The sum of the component log probabilities, shape ``(...)``.
        """
        return jnp.sum(self.component_log_probs(value), axis=-1)

    def sample(
        self,
        key: jax.Array,
        sample_shape: tuple | None = None,
    ) -> jax.Array:
        """Sample from the concatenated distribution.

        Parameters
        ----------
        key : jax.Array
            JAX random key.
        sample_shape : tuple, optional
            Leading sample shape.

        Returns
        -------
        jax.Array
            Samples with shape ``(*sample_shape, *batch_shape, sum(sizes))``.

        Notes
        -----
        Unlike in numpyro, not passing in a ``sample_shape`` may return more
        than one sample. If one of the component distributions has a batch
        shape, this returns a batch of samples. For example, with any of the
        spline conditional distributions (e.g., `NormalSpline`), the returned
        sample shape follows the shape of ``x`` in that distribution.
        """
        keys = jax.random.split(key, len(self._dists))

        sample_shape = (
            self.batch_shape
            if sample_shape is None or sample_shape == ()
            else (*sample_shape, *self.batch_shape)
        )
        final_shapes = [(*sample_shape, size) for size in self._sizes]

        all_samples = []
        for key_, dist_, shape in zip(keys, self._dists, final_shapes, strict=True):
            this_sample_shape = (
                sample_shape if dist_.batch_shape == () else sample_shape[:-1]
            )
            samples = dist_.sample(key_, sample_shape=this_sample_shape).reshape(shape)
            all_samples.append(samples)

        return jnp.concatenate(all_samples, axis=-1).reshape((*sample_shape, -1))


class ConcatenatedConstraints(Constraint):
    """A concatenation of independent constraints along the last axis.

    This is the support of a `ConcatenatedDistributions`. A value satisfies
    the constraint if every block satisfies its own constraint.

    Parameters
    ----------
    constraints : list of numpyro.distributions.constraints.Constraint
        One constraint per block.
    sizes : list of int, optional
        Length of each block along the last axis.
    """

    def __init__(
        self,
        constraints: list[Constraint],
        sizes: list[int] | None = None,
    ):
        self.constraints = constraints

        # validate event dims are the same
        # assert all(c.event_dim == constraints[0].event_dim for c in constraints)

        self.sizes = sizes
        super().__init__()

    @property
    def event_dim(self):
        """int: Always ``-1``; blocks are laid out along the last axis."""
        # # We just grab the first constraint, because all event dims should be the same
        # return self.constraints[0].event_dim

        # TODO: can we safely assume this?
        return -1

    def __call__(self, value):
        """Check every block of ``value`` against its constraint.

        Parameters
        ----------
        value : jax.Array
            Values with shape ``(..., sum(sizes))``.

        Returns
        -------
        jax.Array
            Boolean array with shape ``(...)``.
        """
        assert value.shape[self.event_dim] == sum(self.sizes)

        # Same shape-normalization issue as `ConcatenatedTransforms.
        # log_abs_det_jacobian` (see the comment there): a scalar
        # (event_dim=0) constraint's boolean result retains the sliced
        # trailing "size" axis (e.g. shape (..., 1) for a size-1
        # coordinate), but a vector-valued (event_dim>=1) constraint (e.g. a
        # `real_vector`-support coordinate like a 2D CMD term) already
        # reduces over that axis, returning shape (...,) with no trailing
        # axis at all. Concatenating these directly raises a shape error, so
        # normalize every per-coordinate result down to a single boolean
        # per coordinate (shape `(*pre_shape, 1)`) before concatenating.
        pre_shape = value.shape[:-1]

        i = 0
        results = []
        for constraint, size in zip(self.constraints, self.sizes, strict=True):
            this_value = slice_along_axis(value, slc=(i, i + size), axis=self.event_dim)
            result = constraint(this_value)

            extra_dims = jnp.ndim(result) - len(pre_shape)
            if extra_dims > 0:
                result = jnp.all(result, axis=tuple(range(-extra_dims, 0)))
            results.append(jnp.reshape(result, (*pre_shape, 1)))
            i += size
        results = jnp.concatenate(results, axis=self.event_dim)
        return results.all(axis=self.event_dim)

    def __repr__(self):
        return f"{self.__class__.__name__[1:]}({len(self.constraints)} constraints"

    def feasible_like(self, prototype):
        """Return a feasible value for each constraint, stacked on the last axis."""
        return jnp.stack(
            [constraint.feasible_like(prototype) for constraint in self.constraints], -1
        )

    def tree_flatten(self):
        return (self.constraints, self.sizes), (("constraints", "sizes"),)

    def __eq__(self, other):
        if not isinstance(other, ConcatenatedConstraints):
            return False

        return all(
            c1 == c2
            for c1, c2 in zip(self.constraints, other.constraints, strict=False)
        )


class ConcatenatedTransforms(Transform):
    """Apply a different numpyro transform to each block of a concatenated array.

    This is the bijection from unconstrained space to a
    `ConcatenatedConstraints` support. It is registered with
    ``numpyro.distributions.transforms.biject_to``.

    Parameters
    ----------
    transforms : list of numpyro.distributions.transforms.Transform
        The transforms to concatenate, one per block.
    axis : int, optional
        The axis to concatenate over.
    sizes : list of int, optional
        Length of each block along the concatenating axis. Defaults to 1 for
        every block.
    """

    def __init__(
        self,
        transforms: list[Transform],
        axis: int = 0,
        sizes: list[int] | None = None,
    ) -> None:
        self.transforms = transforms
        for t in self.transforms:
            assert isinstance(t, Transform)

        self.axis = int(axis)
        self.sizes = sizes if sizes is not None else [1] * len(self.transforms)
        assert len(self.sizes) == len(self.transforms)

    @property
    def size(self) -> int:
        """int: Total length along the concatenating axis."""
        return sum(self.sizes)

    def _iter_transforms(self):
        i = 0
        for trans, size in zip(self.transforms, self.sizes, strict=False):
            yield i, trans, size
            i += size

    def __call__(self, x: jax.Array) -> jax.Array:
        """Apply each transform to its block of ``x`` and concatenate the results."""
        assert x.shape[self.axis] == self.size

        vals = []
        for i, trans, size in self._iter_transforms():
            vals.append(trans(slice_along_axis(x, (i, i + size), axis=-1)))
        return jnp.concatenate(vals, axis=self.axis)

    def _inverse(self, y: jax.Array) -> jax.Array:
        assert y.shape[self.axis] == self.size

        vals = []
        for i, trans, size in self._iter_transforms():
            vals.append(trans.inv(slice_along_axis(y, (i, i + size), axis=-1)))
        return jnp.concatenate(vals, axis=self.axis)

    def tree_flatten(self):
        return (self.transforms, self.axis, self.sizes), (
            ("transforms", "axis", "sizes"),
            {},
        )

    def log_abs_det_jacobian(self, x, y, intermediates=None):
        """Log absolute Jacobian determinant, one entry per block.

        Parameters
        ----------
        x, y : jax.Array
            Input and output of the transform, shape ``(..., size)``.
        intermediates : optional
            Passed on to each block's transform.

        Returns
        -------
        jax.Array
            Shape ``(..., n_blocks)``.
        """
        # As in `ConcatenatedDistributions.component_log_probs`, we want
        # exactly one scalar jacobian contribution per *coordinate* (not per
        # underlying array element), regardless of that coordinate's own
        # `size`. For an ordinary scalar (event_dim=0) sub-transform, `trans`
        # returns a jacobian with the same trailing "size" axis as `xx`/`yy`
        # (e.g. shape (..., 1) for a size-1 coordinate) -- but for a
        # vector-valued coordinate whose bijector has event_dim >= 1 (e.g. a
        # `real_vector`-support coordinate like a 2D CMD term), numpyro's
        # transform machinery already reduces/sums over that consumed event
        # axis, so `trans.log_abs_det_jacobian` returns a jacobian *without*
        # a trailing "size" axis at all. Naively concatenating these
        # differently-ranked outputs raises a shape error, so we normalize
        # each contribution to shape `(*pre_shape, 1)` first: sum away any
        # leftover trailing axes beyond `pre_shape`, then add back a unit
        # axis for concatenation.
        pre_shape = x.shape[:-1]

        jacs = []
        for i, trans, size in self._iter_transforms():
            xx = slice_along_axis(x, (i, i + size))
            yy = slice_along_axis(y, (i, i + size))
            jac = trans.log_abs_det_jacobian(xx, yy, intermediates=intermediates)

            extra_dims = jnp.ndim(jac) - len(pre_shape)
            if extra_dims > 0:
                jac = jnp.sum(jac, axis=tuple(range(-extra_dims, 0)))
            jacs.append(jnp.reshape(jac, (*pre_shape, 1)))

        return jnp.concatenate(jacs, axis=self.axis)


@biject_to.register(ConcatenatedConstraints)
def _transform_to_concatenated(constraint):
    transforms = [biject_to(c) for c in constraint.constraints]
    return ConcatenatedTransforms(transforms, sizes=constraint.sizes, axis=-1)
