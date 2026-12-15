"""Model components and mixture models.

A `ModelComponent` is a probability density over a set of named coordinates
(e.g. ``phi1``, ``phi2``, ``pm1``, a color-magnitude pair), built from one
distribution per coordinate (or per group of coordinates modeled jointly).
Parameters of those distributions are either fixed values or numpyro sample
sites with priors. A `ComponentMixtureModel` combines several components
(e.g. background, stream, off-track) into a per-star mixture likelihood that
can be fit with numpyro (SVI or MCMC).
"""

__all__ = ["ModelMixin", "ModelComponent", "ComponentMixtureModel", "FromDist"]

import copy
from abc import abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass
from itertools import chain
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import matplotlib.axes as mpl_axes
import numpy as np
import numpyro
import numpyro.distributions as dist
from jax.typing import ArrayLike
from jax_ext.integrate import ln_simpson
from numpyro.handlers import seed

from ._typing import CoordinateName
from .distributions.convolved import convolved_log_prob
from .distributions.gmm import IndependentGMM
from .plot import _plot_projections
from .utils import get_coord_from_data_dict


@dataclass(frozen=True)
class FromDist:
    """A marker for use as a value in ``coord_parameters[coord][arg]``.

    Instead of being sampled fresh (like a raw value, a `dist.Distribution`,
    or a `numpyro.sample(**val)` dict would be), this tells `make_dists` to
    reuse the *already-constructed* distribution object for another
    coordinate of the same component, built earlier in the same
    `make_dists()` call.

    This is intra-component, cross-coordinate parameter sharing -- e.g. a
    "pm1|phi1" conditional coordinate reusing the exact sampled mixture
    weights/locs/scales of a "phi1" marginal coordinate's distribution
    object, rather than resampling an independent copy of them. (This is
    different from `ComponentMixtureModel`'s `tied_coordinates`, which
    shares a whole coordinate's distribution *across components*.)

    Parameters
    ----------
    coord_name
        The name of the sibling coordinate to pull the distribution object
        from. That coordinate must appear *earlier* than the coordinate
        using this marker in `coord_distributions` (dict insertion order
        controls the build order in `make_dists`), or a `KeyError` is
        raised.
    """

    coord_name: CoordinateName


def _valid_mask_key(name: str) -> str:
    """Key in ``data`` holding a ragged coordinate's full-length boolean mask.

    E.g. ``"pm1" -> "pm1_valid"``. A coordinate whose array is shorter than the
    full sample (because some stars have no measurement) must come with this
    mask, which is ``True`` at the positions of the stars that do have it, in
    the same order as the ragged array.
    """
    return f"{name}_valid"


def _per_star_log_prob(d: dist.Distribution, value: jax.Array, n: int) -> jax.Array:
    """``d.log_prob(value)`` as a flat (n,) array, one entry per star.

    Scalar coordinates whose distribution has a length-1 event (e.g. a D=1
    `IndependentGMM` for "phi1") are given a trailing axis first.
    """
    if value.ndim == 1 and len(d.event_shape) == 1 and d.event_shape[0] == 1:
        value = value[:, None]
    lp = jnp.asarray(d.log_prob(value))
    if lp.size != n:
        msg = (
            f"log_prob returned shape {lp.shape} for {n} stars; expected one "
            "value per star."
        )
        raise ValueError(msg)
    return lp.reshape(n)


class ModelMixin:
    """Shared functionality for components and mixtures: grid evaluation and plotting.

    Subclasses implement `evaluate_on_2d_grids`; this mixin builds the 2D
    grids and the model and residual plots on top of it.
    """

    def _get_grids_2d(
        self,
        grids_1d: dict[str, ArrayLike],
        grid_coord_names: list[tuple[str, str]],
    ) -> dict[tuple[str, str], list[jax.Array]]:
        """Make 2D meshgrids for each coordinate pair from 1D grids.

        Takes a dictionary of 1D grids and returns a dictionary of 2D grids for each
        pair of coordinates in grid_coord_names, which will be used to evaluate and plot
        the model in 2D projections.
        """
        grids_2d = {}
        for name_pair in grid_coord_names:
            for name in name_pair:
                if name not in grids_1d:
                    msg = (
                        f"You must specify a 1D grid for the component '{name}' via "
                        "the grids_1d argument"
                    )
                    raise ValueError(msg)
            grids_2d[name_pair] = jnp.meshgrid(*[grids_1d[name] for name in name_pair])

        return grids_2d

    @abstractmethod
    def evaluate_on_2d_grids(
        self, pars, grids, grid_coord_names, x_coord_name
    ) -> tuple[
        dict[tuple[str, str], list[jax.Array]], dict[tuple[str, str], jax.Array]
    ]:
        """Evaluate the model's log density on 2D grids (implemented by subclasses).

        Returns
        -------
        grids_2d : dict
            Meshgrids of the bin edges, keyed by coordinate pair.
        ln_ps : dict
            Log density at the bin centers, keyed by coordinate pair.
        """

    def plot_model_projections(
        self,
        pars: dict[str, Any],
        grids: dict[str, ArrayLike],
        ndata: dict[str, Any] = None, #for scaling to data when making data+model+residual plots
        grid_coord_names: list[tuple[str, str]] | None = None,
        x_coord_name: str | None = None,
        axes: mpl_axes.Axes | None = None,
        label: bool = True,
        pcolormesh_kwargs: dict | None = None,
    ):
        """Plot the model evaluated on 2D grids.

        Parameters
        ----------
        pars : dict
            A dictionary of parameter values for the model component.
        grids : dict
            A dictionary of 1D grids for each coordinate in the model component. The
            keys should be the names of the coordinates you want to evaluate the model
            on, and must always contain the x coordinate.
        grid_coord_names
            A list of tuples of coordinate names to evaluate the model on. The default
            is to pair the x coordinate with each other coordinate in the model
            component. For example, if the model component has coordinates "phi1",
            "phi2", and "pm1", the default grid_coord_names would be [("phi1", "phi2"),
            ("phi1", "pm1")].
        x_coord_name
            The name of the x coordinate to use for evaluating the model. If None, the
            default x coordinate will be used, which is taken to be the 0th coordinate
            name in the specified "coord_distributions".
        axes : matplotlib.axes.Axes or array of Axes, optional
            A matplotlib axes object to plot the model on. If None, a new figure and
            axes will be created.
        label : bool, optional
            Whether to add labels to the axes.
        pcolormesh_kwargs : dict, optional
            Keyword arguments to pass to the matplotlib.pcolormesh() function.
        ndata : float or dict, optional
            If not given, the plotted quantity is the probability density.
            Otherwise either a single scalar (used to scale every coordinate pair's model
            density into expected counts), or a dict to look up a per-pair/per-
            coordinate scalar from -- keyed either by the full `name_pair` tuple
            (e.g. `("phi1", "pm1")`) or by just the non-x coordinate name (e.g.
            `"pm1"`). A dict is required when calling this with multiple
            `grid_coord_names` at once and the coordinates don't all have the
            same number of valid stars (e.g. under a "ragged" per-coordinate
            `data` dict, where some coordinates have fewer valid measurements
            than others).

        Returns
        -------
        fig : matplotlib.figure.Figure
            The figure.
        axes : numpy.ndarray
            Array of axes, one per coordinate pair.
        pcms : list of matplotlib.collections.QuadMesh
            The pcolormesh artists.
        """
        grids, ln_ps = self.evaluate_on_2d_grids(
            pars=pars,
            grids=grids,
            grid_coord_names=grid_coord_names,
            x_coord_name=x_coord_name,
        )

        if ndata is None:
            ims = {k: np.exp(v) for k, v in ln_ps.items()}

        else:
            # Compute the bin area for each 2D grid cell for a cheap integral...
            bin_area = {
                k: np.abs(np.diff(grid1[0])[None] * np.diff(grid2[:, 0])[:, None])
                for k, (grid1, grid2) in grids.items()
            }

            def _ndata_for(name_pair):
                if not isinstance(ndata, Mapping):
                    return ndata
                if name_pair in ndata:
                    return ndata[name_pair]
                if name_pair[1] in ndata:
                    return ndata[name_pair[1]]
                msg = (
                    f"No ndata entry found for coordinate pair {name_pair!r} (or "
                    f"its non-x coordinate {name_pair[1]!r}). Pass either a single "
                    "scalar ndata to use for every pair, or a dict keyed by the "
                    "pair or by the non-x coordinate name."
                )
                raise KeyError(msg)

            ln_ns = {
                k: ln_p + np.log(_ndata_for(k)) + np.log(bin_area[k])
                for k, ln_p in ln_ps.items()
            }
            ims = {k: np.exp(v) for k, v in ln_ns.items()}

        return _plot_projections(
            grids=grids,
            ims=ims,
            axes=axes,
            label=label,
            pcolormesh_kwargs=pcolormesh_kwargs,
        )

    def plot_residual_projections(
        self,
        data: dict[str, Any],
        pars: dict[str, Any],
        grids: dict[str, ArrayLike],
        grid_coord_names: list[tuple[str, str]] | None = None,
        x_coord_name: str | None = None,
        axes: mpl_axes.Axes | None = None,
        label: bool = True,
        pcolormesh_kwargs: dict | None = None,
        smooth: int | float | None = 1.0,
        x_data: dict[str, Any] | None = None,
    ):
        """Plot model minus data, binned on the same 2D grids.

        The model density is converted to expected counts per bin (using the
        number of data points for each coordinate pair) and the data
        histogram is subtracted.

        Parameters
        ----------
        data : dict
            A dictionary of data arrays, where the keys are the names of the coordinates
            in the model component. Coordinates are allowed to be "ragged" (i.e. not
            all the same length) -- for example, if some stars are missing a
            radial_velocity measurement and were dropped for that coordinate rather
            than sentinel-filled.
        pars : dict
            A dictionary of parameter values for the model component.
        grids : dict
            A dictionary of 1D grids for each coordinate in the model component. The
            keys should be the names of the coordinates you want to evaluate the model
            on, and must always contain the x coordinate.
        grid_coord_names : list of tuple of str, optional
            A list of tuples of coordinate names to evaluate the model on. The default
            is to pair the x coordinate with each other coordinate in the model
            component. For example, if the model component has coordinates "phi1",
            "phi2", and "pm1", the default grid_coord_names would be [("phi1", "phi2"),
            ("phi1", "pm1")].
        x_coord_name : str, optional
            The name of the x coordinate to use for evaluating the model. If None, the
            default x coordinate will be used, which is taken to be the 0th coordinate
            name in the specified "coord_distributions".
        axes : matplotlib.axes.Axes or array of Axes, optional
            A matplotlib axes object to plot the residuals on. If None, a new figure and
            axes will be created.
        label : bool, optional
            Whether to add labels to the axes.
        pcolormesh_kwargs : dict, optional
            Keyword arguments to pass to the matplotlib.pcolormesh() function. The
            default colormap is ``coolwarm_r`` with symmetric limits from the
            1st/99th percentile of the residuals.
        smooth : float or None, optional
            The standard deviation of the Gaussian kernel to use for smoothing the
            residuals. If None, no smoothing is applied.
        x_data : dict, optional
            Optional per-coordinate override for the x-axis array used both for
            binning the data histogram and for normalizing the model counts (the
            "N_data" used to convert the model's probability density into expected
            counts). Callers with "ragged" `data` (see above) should pass a dict
            mapping each non-x coordinate name -> the x-array that is actually
            aligned, element-for-element, with `data[coord_name]` (e.g. that
            coordinate's own valid-star phi1 subsample). If a coordinate is missing
            from `x_data` (or `x_data` is None), this falls back to `data[x_name]`
            directly, which is only correct when every coordinate's array shares a
            common length/ordering.

        Returns
        -------
        fig : matplotlib.figure.Figure
            The figure.
        axes : numpy.ndarray
            Array of axes, one per coordinate pair.
        pcms : list of matplotlib.collections.QuadMesh
            The pcolormesh artists.
        """
        from scipy.ndimage import gaussian_filter

        grids_2d, ln_ps = self.evaluate_on_2d_grids(
            pars=pars,
            grids=grids,
            grid_coord_names=grid_coord_names,
            x_coord_name=x_coord_name,
        )

        # Compute the bin area for each 2D grid cell for a cheap integral...
        bin_area = {
            k: np.abs(np.diff(grid1[0])[None] * np.diff(grid2[:, 0])[:, None])
            for k, (grid1, grid2) in grids_2d.items()
        }

        resid_ims = {}
        resid = None  # kept as the last pair's *pre-smoothing* residual, matching
        # the original (pre-ragged) implementation's percentile-based vmin/vmax
        for name_pair, ln_p in ln_ps.items():
            x_vals = (
                x_data[name_pair[1]]
                if x_data is not None and name_pair[1] in x_data
                else data[name_pair[0]]
            )
            y_vals = data[name_pair[1]]

            # Each coordinate pair gets its own N_data (rather than one shared
            # N_data for every pair) since, under a ragged `data` dict, different
            # coordinates can have different numbers of valid stars.
            N_data = len(y_vals)

            ln_n = ln_p + np.log(N_data) + np.log(bin_area[name_pair])
            model_im = np.exp(ln_n)

            # get the number density: density=True is the prob density, so need to
            # multiply back in the total number of data points
            H_data, *_ = np.histogram2d(
                x_vals,
                y_vals,
                bins=(grids[name_pair[0]], grids[name_pair[1]]),
            )
            data_im = H_data.T

            resid = model_im - data_im
            resid_ims[name_pair] = resid

            if smooth is not None:
                resid_ims[name_pair] = gaussian_filter(resid_ims[name_pair], smooth)

        if pcolormesh_kwargs is None:
            pcolormesh_kwargs = {}
        pcolormesh_kwargs.setdefault("cmap", "coolwarm_r")
        # TODO: based on residuals of last coordinate pair, but should use all residuals
        v = np.abs(np.nanpercentile(resid, [1, 99])).max()
        pcolormesh_kwargs.setdefault("vmin", -v)
        pcolormesh_kwargs.setdefault("vmax", v)

        return _plot_projections(
            grids=grids_2d,
            ims=resid_ims,
            axes=axes,
            label=label,
            pcolormesh_kwargs=pcolormesh_kwargs,
        )


@jax.tree_util.register_pytree_node_class
class CoordinateMapping(dict):
    """A dict that JAX can flatten when its keys mix strings and tuples.

    `ModelComponent` stores its per-coordinate distributions and parameters
    in dicts whose keys are coordinate names: strings such as ``"phi1"`` or
    tuples such as ``("phi1", "phi2")`` for joint coordinates. JAX's default
    dict flattening sorts keys with ``<``, which fails for mixed key types
    (https://github.com/jax-ml/jax/issues/15358). This subclass registers its
    own flattening, which sorts tuple keys by their first element.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    def tree_flatten(self):
        """Flatten into (values, keys) for JAX, with keys in a stable order."""
        sorted_keys = sorted(
            self.keys(), key=lambda k: k[0] if isinstance(k, tuple) else k
        )
        return (tuple(self[k] for k in sorted_keys), sorted_keys)

    @classmethod
    def tree_unflatten(cls, aux_data, children):
        """Rebuild the mapping from the keys and values made by `tree_flatten`."""
        tmp = cls()
        for k, v in zip(aux_data, children, strict=True):
            tmp[k] = v
        return tmp


class ModelComponent(eqx.Module, ModelMixin):
    r"""One component of a density model: a product of per-coordinate distributions.

    The component's density over coordinates :math:`\boldsymbol{x}` is

    .. math::

        p(\boldsymbol{x}) = \prod_c p_c(x_c \mid \theta_c),

    where each factor :math:`p_c` is the distribution given for coordinate
    (or joint coordinate) :math:`c` in ``coord_distributions``. Conditional
    distributions (e.g. a spline in phi1) get their conditioning values
    through the arrays they are built with, so the factors can depend on
    each other.

    Calling the component inside a numpyro model (``component(data, err)``)
    creates the parameter sample sites and the likelihood. Parameter sites
    are named ``"<component>:<coordinate>:<parameter>"``, e.g.
    ``"stream:phi2:loc_vals"``; joint coordinates are joined with ``-``.

    Parameters
    ----------
    name : str
        The name of the model component (usually 'background', 'stream', or
        'offtrack'). Cannot contain ``":"``.
    coord_distributions : dict
        The distribution class (or any callable returning a numpyro
        distribution) for each coordinate. Keys are coordinate names: a
        string such as ``"phi1"``, or a tuple such as ``("phi1", "phi2")``
        for coordinates modeled jointly. Coordinate names cannot contain
        ``"-"`` or ``":"``. The insertion order sets the build order in
        `make_dists`.
    coord_parameters : dict
        The arguments for each distribution in ``coord_distributions``, with
        the same keys. Each value is a dict mapping argument name to one of:

        - a fixed value (number or array), passed as is;
        - a `numpyro.distributions.Distribution`, used as the prior of a new
          sample site;
        - a dict of keyword arguments for `numpyro.sample` (e.g.
          ``{"fn": dist.Uniform(-5, 5), "sample_shape": (n_knots,)}``);
        - a `FromDist` marker, to reuse another coordinate's distribution
          object;
        - a tuple ``(wrapper, value)``, where ``wrapper`` is a callable applied
          to the value above (e.g. to wrap mixture weights in
          ``dist.Categorical``).
    default_x_coord : str, optional
        The default x coordinate for grid evaluation and plotting. Defaults
        to the first coordinate in ``coord_distributions`` (or the first
        element of it, if it is a joint coordinate).
    conditional_data : dict, optional
        For each coordinate whose distribution needs extra data at
        evaluation time, a dict mapping the distribution's keyword argument
        to the name of the coordinate that supplies it, e.g.
        ``{"phi2": {"x": "phi1"}}``. This is used when sampling from the
        component and when evaluating it on grids, and sets the
        `ModelComponent.sample` order.

    Raises
    ------
    ValueError
        If the keys of ``coord_distributions`` and ``coord_parameters``
        differ, if ``conditional_data`` has circular dependencies, or if a
        name contains a forbidden character.

    See Also
    --------
    ComponentMixtureModel : Combine components into a mixture.
    """

    name: str
    coord_distributions: dict[CoordinateName, Any]
    coord_parameters: dict[
        CoordinateName, dict[str, dist.Distribution | tuple | ArrayLike | dict]
    ]
    default_x_coord: str | None = None
    conditional_data: dict[CoordinateName, dict[str, str]] = eqx.field(default=None)
    _coord_names: list[str] = eqx.field(init=False)
    _sample_order: list[CoordinateName] = eqx.field(init=False)

    def __init__(
        self,
        name,
        coord_distributions,
        coord_parameters,
        default_x_coord=None,
        conditional_data=None,
    ):
        self.name = name
        self.coord_distributions = CoordinateMapping(coord_distributions)
        self.coord_parameters = CoordinateMapping(coord_parameters)
        self.default_x_coord = default_x_coord
        # NOTE: conditional_data can also have coordinate names (str or tuple) as
        # keys (e.g. a joint coordinate like ("bp_rp", "phot_g_mean_mag") may itself
        # require conditional data). It must be wrapped in the same pytree-safe
        # CoordinateMapping as coord_distributions/coord_parameters above --
        # otherwise, as soon as any tuple keys are mixed in with string keys, JAX's
        # default dict pytree flattening (which sorts keys with the builtin `<`)
        # raises a TypeError when this Module is flattened (e.g. whenever a bound
        # method of this instance, such as self._make_sample_order, is accessed,
        # since equinox flattens `self` to construct the BoundMethod pytree). See
        # CoordinateMapping's docstring / https://github.com/jax-ml/jax/issues/15358
        self.conditional_data = CoordinateMapping(
            conditional_data if conditional_data is not None else {}
        )

        # def __post_init__(self):
        # Validate that the keys (i.e. coordinate names) in coord_distributions and
        # coord_parameters are the same
        if set(self.coord_distributions.keys()) != set(self.coord_parameters.keys()):
            msg = "Keys in coord_distributions and coord_parameters must match"
            raise ValueError(msg)

        if self.default_x_coord is None:
            self.default_x_coord = next(iter(self.coord_distributions.keys()))
            if not isinstance(self.default_x_coord, str):
                self.default_x_coord = self.default_x_coord[0]

        self._coord_names = []
        for coord_name in self.coord_distributions:
            if isinstance(coord_name, tuple):
                self._coord_names.extend(coord_name)
            else:
                self._coord_names.append(coord_name)

        # This is used to specify any extra data that is required for evaluating the
        # log-probability of a coordinate's probability distribution. For example, a
        # spline-enabled distribution might require the phi1 data to evaluate the spline
        # at the phi1 values
        if self.conditional_data is None:
            self.conditional_data = {}

        # Validate that there are no circular dependencies:
        _pairs = []
        for coord_name in self.coord_distributions:
            for val in self.conditional_data.get(coord_name, {}).values():
                _pairs.append((coord_name, val))
        for _pair in _pairs:
            if _pair[::-1] in _pairs:
                msg = f"Circular dependency: {_pair}"
                raise ValueError(msg)
        self._sample_order = self._make_sample_order()

        # Validate that coordinate names can't have "-" and component, coordinate, and
        # parameter names can't have ":"
        if any("-" in name for name in self._coord_names):
            msg = "Coordinate names can't contain '-'"
            raise ValueError(msg)

        if any(":" in name for name in self._coord_names) or ":" in self.name:
            msg = "Coordinate names and component names can't contain ':'"
            raise ValueError(msg)

    @property
    def coord_names(self):
        """All coordinate names (a list of str), with joint coordinates expanded."""
        return self._coord_names

    def _make_numpyro_name(
        self, coord_name: CoordinateName, arg_name: str | None = None
    ) -> str:
        """Make the numpyro site name for a component, coordinate and parameter.

        Parameters
        ----------
        coord_name
            The name of the coordinate in the component. If a coordinate can only be
            modeled as a joint, pass a tuple of strings.
        arg_name
            The name of the parameter used in the model component for the coordinate.
        """
        if isinstance(coord_name, tuple):
            coord_name = "-".join(coord_name)

        name = f"{self.name}:{coord_name}"
        if arg_name is None:
            return name
        return f"{name}:{arg_name}"

    def _expand_numpyro_name(self, numpyro_name: str) -> tuple[str, str | tuple, str]:
        """Split a numpyro site name into component, coordinate and parameter names.

        Parameters
        ----------
        numpyro_name
            The name of the parameter in the numpyro model, i.e. the name of a parameter
            specified with numpyro.sample(). In the context of this model, this should
            be something like "background:phi2:loc", where the model is named
            "background", the coordinate is named "phi2", and the parameter is named
            "loc".
        """
        bits = numpyro_name.split(":")
        return (
            bits[0],
            tuple(bits[1].split("-")) if "-" in bits[1] else bits[1],
            bits[2],
        )

    def pack_params(self, pars: dict[CoordinateName, Any]) -> dict[str, Any]:
        """Flatten nested parameters into a dict keyed by numpyro site name.

        Parameters
        ----------
        pars : dict
            A dictionary of parameters where the keys are the names of the coordinates
            in the model component and the values are dictionaries of the parameters for
            each coordinate.

        Returns
        -------
        dict
            Parameters keyed by ``"<component>:<coordinate>:<parameter>"``.

        See Also
        --------
        expand_numpyro_params : The inverse operation.
        """
        packed_pars: dict[str, Any] = {}

        for coord_name, sub_pars in pars.items():
            for arg_name, val in sub_pars.items():
                numpyro_name = self._make_numpyro_name(coord_name, arg_name)
                packed_pars[numpyro_name] = val

        return packed_pars

    def expand_numpyro_params(
        self, pars: dict[str, Any], skip_invalid: bool = False
    ) -> dict[str | tuple, Any]:
        """Convert a flat dict of numpyro parameters into a nested dict.

        Parameters
        ----------
        pars : dict
            A dictionary of numpyro parameters where the keys are the names of the
            parameters created with numpyro.sample().
        skip_invalid : bool, optional
            Skip keys that are not of the form
            ``"<component>:<coordinate>:<parameter>"`` instead of raising.

        Returns
        -------
        dict
            ``{coordinate: {parameter: value}}`` for this component.

        See Also
        --------
        pack_params : The inverse operation.
        """
        expanded_pars: dict[str, dict] = {}
        for k, v in pars.items():
            try:
                name, coord_name, arg_name = self._expand_numpyro_name(k)
            except Exception as e:
                if not skip_invalid:
                    raise e
                continue

            if name not in expanded_pars:
                expanded_pars[name] = {}
            if coord_name not in expanded_pars[name]:
                expanded_pars[name][coord_name] = {}
            expanded_pars[name][coord_name][arg_name] = v

        return expanded_pars[name]

    def make_dists(
        self,
        pars: dict[CoordinateName, Any] | None = None,
        dists: dict[CoordinateName, dist.Distribution] | None = None,
        ) -> dict[str | tuple, Any]:
        """Make a dictionary of distributions for each coordinate in the component.

        Inside a numpyro model this creates the parameter sample sites. With
        ``pars``, the given values are used instead, which is how a fitted
        model is evaluated.

        Parameters
        ----------
        pars : dict, optional
            Parameter values to use instead of sampling, structured as
            ``{coord_name: {arg_name: value}}``, where ``arg_name`` is the
            name of the distribution's argument. Arguments not given here
            fall back to ``coord_parameters``.
        dists : dict, optional
            Already-built distributions for some coordinates (e.g. tied from
            another component). These coordinates are not rebuilt.

        Returns
        -------
        dict
            ``{coord_name: distribution}`` for every coordinate, in the order
            of ``coord_distributions``.

        Raises
        ------
        KeyError
            If a `FromDist` refers to a coordinate that is not built yet.
        """
        pars = pars if pars is not None else {}
        dists = dists if dists is not None else {}

        for coord_name, Distribution in self.coord_distributions.items():
            kwargs = {}

            if coord_name in dists:
                continue

            for arg, val in self.coord_parameters.get(coord_name, {}).items():
                numpyro_name = self._make_numpyro_name(coord_name, arg)

                # Note: passing in a tuple as a value is a way to wrap the value in a
                # function or outer distribution, for example for a mixture model
                if isinstance(val, tuple) and callable(val[0]):
                    wrapper, val = val  # noqa: PLW2901
                else:
                    wrapper = lambda x: x  # noqa: E731

                if isinstance(val, FromDist):
                    # Reuse an already-built sibling coordinate's distribution
                    # object (see `FromDist`'s docstring) instead of sampling
                    # anything -- this never creates a numpyro sample site, so
                    # `val.coord_name` must have already been built earlier in
                    # this same `make_dists()` call (i.e. it must come earlier
                    # in `coord_distributions`' insertion order).
                    if val.coord_name not in dists:
                        msg = (
                            f"Coordinate {coord_name!r} references "
                            f"{val.coord_name!r} via FromDist, but "
                            f"{val.coord_name!r} hasn't been built yet in this "
                            "make_dists() call -- it must appear earlier than "
                            f"{coord_name!r} in coord_distributions."
                        )
                        raise KeyError(msg)
                    par = dists[val.coord_name]
                elif arg in pars.get(coord_name, {}):
                    # If an argument is passed in the pars dictionary, use that value.
                    # This is useful, for example, for constructing the coordinate
                    # distributions once a model is optimized or sampled, so you can
                    # pass in parameter values to evaluate the model.
                    par = pars[coord_name][arg]
                elif isinstance(val, dict):
                    par = numpyro.sample(numpyro_name, **val)
                elif isinstance(val, dist.Distribution):
                    par = numpyro.sample(numpyro_name, val)
                else:
                    par = val
                kwargs[arg] = wrapper(par)

            dists[coord_name] = Distribution(**kwargs)

        return {k: dists[k] for k in self.coord_distributions}

    def _make_conditional_data(
        self, data: dict[str, ArrayLike]
    ) -> dict[CoordinateName, dict]:
        conditional_data: dict[CoordinateName, dict] = {}
        for coord_name in self.coord_distributions:
            data_map = self.conditional_data.get(coord_name, {})

            conditional_data[coord_name] = {}
            for key, val in data_map.items():
                # NOTE: behavior - if key is missing from data, we pass None
                conditional_data[coord_name][key] = get_coord_from_data_dict(val, data)

        return conditional_data

    def _make_sample_order(self) -> list[CoordinateName]:
        sample_order = []

        conditional_data = {
            k: list(set(v.values())) for k, v in self.conditional_data.items()
        }

        # First, any coord or coord pair not in conditional_data can be done first:
        for coord_name in self.coord_distributions:
            if coord_name not in self.conditional_data:
                sample_order.append(coord_name)
                conditional_data.pop(coord_name, None)

        for _ in range(128):  # NOTE: max 128 iterations
            flat_sample_order = list(
                chain(*[(s,) if isinstance(s, str) else s for s in sample_order])
            )
            for coord_name, dependencies in conditional_data.items():
                if all(dep in flat_sample_order for dep in dependencies):
                    sample_order.append(coord_name)
                    conditional_data.pop(coord_name)
                    break

            if len(conditional_data) == 0:
                break

        else:
            msg = "Circular dependency likely in conditional_data"
            raise ValueError(msg)

        return sample_order

    def __call__(
        self, data: dict[str, ArrayLike], err: dict[str, ArrayLike] | None = None
    ) -> None:
        """Add this component's sample sites and likelihood to a numpyro model.

        Each coordinate is scored separately. Coordinates with measurement
        errors in ``err`` use the error-convolved density (see
        `thalweg.distributions.convolved`).

        Parameters
        ----------
        data : dict
            Observed values keyed by coordinate name.
        err : dict, optional
            Gaussian measurement errors keyed by coordinate name. Joint
            coordinates do not support errors.
        """
        if err is None:
            err = {}

        dists = self.make_dists()
        for coord_name, dist_ in dists.items():
            if isinstance(coord_name, tuple):
                _data = jnp.stack([data[k] for k in coord_name], axis=-1)
                _data_err = None  # TODO: we don't support errors for joint coordinates
            else:
                _data = jnp.asarray(data[coord_name])
                _data_err = err.get(coord_name, None)
            
            numpyro_name = self._make_numpyro_name(coord_name)
            if _data_err is not None:
                # ANALYTIC ERROR CONVOLUTION (replaces the old per-star latents).
                # Instead of sampling a latent true value per star
                # ("<component>:<coord>:modeldata") and scoring the observation
                # with Normal(true, err), the latent is integrated out exactly:
                # each Gaussian-family density is convolved with N(0, err) (see
                # thalweg/distributions/convolved.py). The fitted scale
                # parameters are still intrinsic (deconvolved) widths. This removes
                # two guide parameters per star and the sampling noise they add,
                # so SVI converges in fewer steps and works with 1 particle.
                lp = convolved_log_prob(dist_, _data, jnp.asarray(_data_err))
                numpyro.factor(f"{numpyro_name}-obs", jnp.sum(lp))
            else:
                numpyro.sample(f"{numpyro_name}-obs", dist_, obs=_data)

            # TODO: what to do if user wants to model number density?
            # Compute the log of the effective volume integral, used in the poisson
            # process likelihood
            # ln_n = obj.ln_number_density(data)
            # numpyro.factor(f"{cls.name}-factor-V", -obj.get_N())
            # numpyro.factor(f"{cls.name}-factor-ln_n", ln_n.sum())
            # numpyro.factor(f"{cls.name}-factor-extra_prior", obj.extra_ln_prior(pars))

    def sample(
        self,
        key: jax.Array,
        sample_shape: Any = (),
        pars: dict[CoordinateName, Any] | None = None,
        dists: dict[CoordinateName, dist.Distribution] | None = None,
    ) -> dict[CoordinateName, jax.Array]:
        """Sample from the model component.

        If no parameters ``pars`` are passed, the parameters are drawn from
        the prior first. All of the coordinate distributions must be
        sample-able for this to work. Coordinates are sampled in dependency
        order, so conditional distributions get the values sampled for the
        coordinates they depend on.

        Parameters
        ----------
        key : jax.Array
            A JAX random key.
        sample_shape : tuple, optional
            The shape of the samples to draw. Conditional coordinates take
            their shape from the coordinates they depend on.
        pars : dict, optional
            A dictionary of parameters for the model component.
        dists : dict, optional
            Already-built distributions for some coordinates.

        Returns
        -------
        dict
            Samples keyed by coordinate name.
        """
        if pars is None:
            dists_ = seed(self.make_dists, key)(dists=dists)
        else:
            dists_ = self.make_dists(pars=pars, dists=dists)

        keys = jax.random.split(key, len(self.coord_distributions))

        samples: dict[CoordinateName, jax.Array] = {}
        for coord_name, key_ in zip(self._sample_order, keys, strict=True):
            extra_data = self._make_conditional_data(samples)
            shape = sample_shape if len(extra_data[coord_name]) == 0 else ()
            samples[coord_name] = dists_[coord_name].sample(
                key_, shape, **extra_data[coord_name]
            )

        return {k: samples[k] for k in self.coord_distributions}

    def evaluate_on_2d_grids(
        self,
        pars: dict[str, Any],
        grids: dict[str, ArrayLike],
        grid_coord_names: list[tuple[str, str]] | None = None,
        x_coord_name: str | None = None,
        dists: dict[CoordinateName, dist.Distribution] | None = None,
    ):
        """Evaluate the log-density on 2D grids that share the same x coordinate.

        For example, in the context of a stream model, the x coordinate would
        likely be the "phi1" coordinate. If the x coordinate is only modeled
        jointly with another coordinate, its marginal is computed by
        integrating over the other one.

        Parameters
        ----------
        pars : dict
            A dictionary of parameter values for the model component.
        grids : dict
            A dictionary of 1D grids for each coordinate in the model component. The
            keys should be the names of the coordinates you want to evaluate the model
            on, and must always contain the x coordinate. These are bin
            edges; the density is evaluated at the bin centers.
        grid_coord_names : list of tuple of str, optional
            A list of tuples of coordinate names to evaluate the model on. The default
            is to pair the x coordinate with each other coordinate in the model
            component. For example, if the model component has coordinates "phi1",
            "phi2", and "pm1", the default grid_coord_names would be [("phi1", "phi2"),
            ("phi1", "pm1")].
        x_coord_name : str, optional
            The name of the x coordinate to use for evaluating the model. If None, the
            default x coordinate will be used, which is taken to be the 0th coordinate
            name in the specified "coord_distributions".
        dists : dict, optional
            Already-built distributions for some coordinates.

        Returns
        -------
        grids_2d : dict
            Meshgrids of the bin edges, keyed by coordinate pair.
        ln_ps : dict
            Joint log density of the pair at the bin centers, keyed by pair.

        Raises
        ------
        ValueError
            If a coordinate name is not in the component, or the pairs do not
            all share the x coordinate.
        """
        x_coord_name = self.default_x_coord if x_coord_name is None else x_coord_name

        if x_coord_name not in self._coord_names:
            msg = f"{x_coord_name} is not a valid coordinate name"
            raise ValueError(msg)

        if grid_coord_names is None:
            # Pair the x coordinate with each other coordinate in the model component
            grid_coord_names = [
                (x_coord_name, coord_name) for coord_name in self._coord_names[1:]
            ]

        for name_pair in grid_coord_names:
            if name_pair[0] != x_coord_name:
                # TODO: we could make this more general, but then some logic below needs
                # to become more general
                msg = (
                    "We currently only support evaluating on 2D grids with the same x "
                    "coordinate axis for all grids"
                )
                raise ValueError(msg)

        # validate grid_coord_names
        for name_pair in grid_coord_names:
            for name in name_pair:
                if name not in self._coord_names:
                    msg = f"{name} is not a valid coordinate name"
                    raise ValueError(msg)

        # First we have to check if the model component for the x coordinate is in a
        # joint distribution with another coordinate. If it is, we need to evaluate the
        # joint distribution on the grid and compute the marginal distribution for x --
        # which requires that joint pair's own 2D grid below, *regardless* of whether
        # the caller's `grid_coord_names` happens to include it. For example, calling
        # this with `grid_coord_names=[("phi1", "pm1")]` on a component where "phi1" is
        # only defined jointly as ("phi1", "phi2") (e.g. the offtrack component's
        # spatial term) still needs the ("phi1", "phi2") grid to compute the phi1
        # marginal.
        x_joint_name_pair = None
        if x_coord_name not in self.coord_distributions:
            # At this point, x_coord_name is definitely a valid coord name, but it
            # doesn't exist as a string key in coord_distributions - it must be in a
            # joint:
            for x_joint_name_pair in self.coord_distributions:
                if x_coord_name in x_joint_name_pair:
                    break

        # NOTE: `grids_2d` (below) is returned to the caller and is what downstream
        # plotting code (`plot.py::_plot_projections`, via `plot_model_projections`)
        # iterates over via `list(grids.keys())` to decide what to actually plot -- so
        # it must contain *only* the caller's originally-requested `grid_coord_names`,
        # never the extra `x_joint_name_pair` grid computed just above for internal use.
        # Merging it in here caused an `IndexError` in `_plot_projections` (an extra,
        # unrequested pair showed up in `grids.keys()`, and it tried to index a
        # single-Axes `axes` object at position 1). So we build that pair's grid
        # separately, below, rather than folding it into `grids_2d`.
        grids_2d = self._get_grids_2d(grids, grid_coord_names)

        # Extra data to pass to log_prob() for each coordinate:
        grid_cs = {k: 0.5 * (grids[k][:-1] + grids[k][1:]) for k in grids}
        conditional_data = self._make_conditional_data(grid_cs)

        # Make the distributions for each coordinate:
        dists = self.make_dists(pars=pars, dists=dists)

        if x_joint_name_pair is not None:
            # Evaluate the joint distribution on the grids -- reuse the grid already
            # in `grids_2d` if the caller happened to request this exact pair too,
            # otherwise compute it separately (see NOTE above for why this must not
            # be merged into the returned `grids_2d` dict).
            if x_joint_name_pair in grids_2d:
                x_joint_grid1, x_joint_grid2 = grids_2d[x_joint_name_pair]
            else:
                ((x_joint_grid1, x_joint_grid2),) = self._get_grids_2d(
                    grids, [x_joint_name_pair]
                ).values()
            grid1_c = 0.5 * (x_joint_grid1[:-1, :-1] + x_joint_grid1[1:, 1:])
            grid2_c = 0.5 * (x_joint_grid2[:-1, :-1] + x_joint_grid2[1:, 1:])

            ln_p = dists[x_joint_name_pair].log_prob(
                jnp.stack((grid1_c, grid2_c), axis=-1),
                **conditional_data[x_joint_name_pair],
            )

            # Integrates over the other coordinate to get the marginal distribution for
            # x:
            # Log-space trapezoid rule (positive weights). ln_simpson's even-N
            # last-interval (Cartwright) correction has a negative weight and returns
            # NaN where the density falls steeply toward the grid edge (e.g. the
            # off-track (phi1, phi2) term beyond the node lattice), which blanked whole
            # phi1 columns of the kinematic model panels.
            ln_p_x = _ln_trapezoid(ln_p, grid2_c, axis=0)
            x_grid = grid1_c

        else:
            # Otherwise, we can just evaluate the model on the x coordinate grid:
            grid = grids[x_coord_name]
            x_grid = 0.5 * (grid[:-1] + grid[1:])
            ln_p_x = dists[x_coord_name].log_prob(
                x_grid, **conditional_data[x_coord_name]
            )

        evals = {}
        for name_pair in grid_coord_names:
            grid1, grid2 = grids_2d[name_pair]

            # grid edges passed in, but we evaluate at grid centers:
            grid1_c = 0.5 * (grid1[:-1, :-1] + grid1[1:, 1:])
            grid2_c = 0.5 * (grid2[:-1, :-1] + grid2[1:, 1:])

            # Evaluate the model on the grid
            if name_pair in self.coord_distributions:
                # It's a joint distribution:
                evals[name_pair] = dists[name_pair].log_prob(
                    jnp.stack((grid1_c, grid2_c), axis=-1),
                    **conditional_data[name_pair],
                )
            else:
                # It's an independent distribution from the x_coord_name:
                ln_p_y = dists[name_pair[1]].log_prob(
                    grid2_c, **conditional_data[name_pair[1]]
                )
                evals[name_pair] = ln_p_x + ln_p_y

        return grids_2d, evals

    ###################################################################################
    # Methods that can be overridden in subclasses:
    #
    def extra_ln_prior(self, pars: dict[str, Any]):
        """Return an extra log-prior term (zero here; override in a subclass).

        This is useful for adding custom priors or regularizations that are
        not part of the coordinate distributions.

        Parameters
        ----------
        pars : dict
            Parameter values.

        Returns
        -------
        float or jax.Array
            The extra log-prior.
        """
        return 0.0


def _ln_trapezoid(ln_y, x, axis=0):
    """Log of the trapezoid-rule integral of exp(ln_y) over x along `axis`.

    ``x`` has the same shape as ``ln_y``.
    """
    ln_y = jnp.moveaxis(jnp.asarray(ln_y), axis, 0)
    x = jnp.moveaxis(jnp.asarray(x), axis, 0)
    dx = jnp.diff(x, axis=0)
    w = jnp.zeros_like(x).at[:-1].add(0.5 * dx).at[1:].add(0.5 * dx)
    return jax.scipy.special.logsumexp(ln_y, b=w, axis=0)


class ComponentMixtureModel(eqx.Module, ModelMixin):
    r"""A mixture of `ModelComponent` objects with a per-star mixture likelihood.

    For each star :math:`n`,

    .. math::

        \ln \mathcal{L}_n = \ln \sum_k \pi_k \prod_c p_{k,c}(x_{n,c}),

    where :math:`\pi_k` are the mixing probabilities and the product runs
    over the coordinates star :math:`n` has. Calling the mixture inside a
    numpyro model creates a ``"mixture-probs"`` site, all components'
    parameter sites, and the likelihood factor.

    Parameters
    ----------
    mixing_probs : numpyro.distributions.Distribution or array_like
        The distribution of the mixing probabilities for the components in
        the mixture model. Can be any numpyro ``Distribution`` with
        ``event_shape == (n_components,)`` and
        ``support == constraints.simplex`` (e.g. ``dist.Dirichlet``, or a
        ``dist.TransformedDistribution`` built from
        ``StickBreakingTransform``), or a plain fixed array of shape
        ``(n_components,)``.
    components : list of ModelComponent
        The model components that make up the mixture model. Names must be
        unique, and every component must have the same coordinate names.
    tied_coordinates : dict, optional
        Coordinates to share between components. A key is the name of a
        model component in the mixture, and the value is a dictionary
        mapping a coordinate name (or joint name) in that component to the
        name of the component to take it from. For example,
        ``tied_coordinates={"offtrack": {"pm1": "stream"}}`` means that the
        "offtrack" component uses the "pm1" distribution of the "stream"
        component (same distribution object, same parameters).

    Attributes
    ----------
    coord_names : tuple of str
        The coordinate names shared by all components.

    Raises
    ------
    ValueError
        If the components are invalid, the number of mixing probabilities
        does not match, a tied component is unknown, or the ties are
        circular.
    """

    mixing_probs: dist.Distribution | ArrayLike
    components: list[ModelComponent]
    tied_coordinates: dict[str, dict[str, str]] = eqx.field(default=None)

    coord_names: tuple[str] = eqx.field(init=False)
    _tied_order: list[str] = eqx.field(init=False)
    _components: dict[str, ModelComponent] = eqx.field(init=False)

    def __post_init__(self):
        """Validate the components and tied coordinates and set up the build order."""
        # Some validation of the input bits:
        coord_names = None
        for component in self.components:
            if not isinstance(component, ModelComponent):
                msg = "All components must be instances of ModelComponent"
                raise ValueError(msg)

            if coord_names is None:
                coord_names = tuple(component.coord_names)
            elif tuple(component.coord_names) != coord_names:
                msg = "All components must have the same coordinate names"
                raise ValueError(msg)
        self.coord_names = coord_names

        if len({component.name for component in self.components}) != len(
            self.components
        ):
            msg = "All components must have unique names"
            raise ValueError(msg)
        self._components = {component.name: component for component in self.components}

        mix_shape = (
            self.mixing_probs.event_shape[0]
            if isinstance(self.mixing_probs, dist.Distribution)
            else self.mixing_probs.shape[0]
        )

        if mix_shape != len(self.components):
            msg = (
                "The mixing distribution must have the same number of components as "
                "the model."
            )
            raise ValueError(msg)

        # Validate tied coordinates:
        self.tied_coordinates = (
            self.tied_coordinates if self.tied_coordinates is not None else {}
        )
        # Tied coordinates may be plain names ("pm1") or joint coordinates given
        # as a tuple of names (e.g. ("PS_g", "PS_r")), matching the keys of
        # the components' `coord_distributions`.
        for component_name, coords in self.tied_coordinates.items():
            if component_name not in self._components:
                msg = (
                    f"Component '{component_name}' passed in to tied_coordinates not "
                    "found in the mixture model"
                )
                raise ValueError(msg)

            for coord_name in coords:
                is_name = isinstance(coord_name, str)
                is_joint = isinstance(coord_name, tuple) and all(
                    isinstance(c, str) for c in coord_name
                )
                if not (is_name or is_joint):
                    msg = (
                        "Tied coordinates must be a coordinate name or a tuple of "
                        "coordinate names (joint coordinate)"
                    )
                    raise TypeError(msg)

        # Check for circular dependencies and set up order of components to create dists
        # for:
        self._tied_order = self._make_tied_order(self.tied_coordinates)

    @property
    def component_names(self) -> tuple[str, ...]:
        """The component names (a tuple of str), in the order they were given."""
        return tuple(self._components.keys())

    def _make_tied_order(
        self, tied_coordinates: dict[str, dict[str, str]]
    ) -> list[str]:
        """Order the components so that tied coordinates are built before use.

        Parameters
        ----------
        tied_coordinates
            A dictionary of tied coordinates, where a key should be the name of a model
            component in the mixture, and the value should be a dictionary with keys as
            the names of the coordinates in the model component and values as the names
            of the other model component to tie that coordinate to. For example,
            tied_coordinates={"offtrack": {"pm1": "stream}} means that for the model
            component named "offtrack", use the "pm1" coordinate from the "stream" model
            component.
        """
        tied_coordinates = copy.deepcopy(tied_coordinates)
        dependencies = {k: list(set(v.values())) for k, v in tied_coordinates.items()}

        tied_order = []

        # First, any component with no dependencies can be done first:
        for name in self.component_names:
            if name not in dependencies:
                tied_order.append(name)

        for _ in range(128):  # NOTE: max 128 iterations, arbitrary
            for name in tied_coordinates:
                if all(dep in tied_order for dep in dependencies[name]):
                    tied_order.append(name)
                    tied_coordinates.pop(name, None)
                    break

            if len(tied_coordinates) == 0:
                break

        else:
            msg = "Circular dependency likely in tied_coordinates"
            raise ValueError(msg)

        return tied_order

    def _make_component_dists(
        self,
    ) -> dict[str, dict[CoordinateName, dist.Distribution]]:
        """Build the per-coordinate distributions for every component.

        Unlike the old `_make_concatenated`, this does *not* glue each
        component's per-coordinate distributions together into a single
        joint `ConcatenatedDistributions` object -- it just returns the
        per-coordinate distributions directly, keyed by component name and
        then by coordinate name (preserving tuple keys for joint
        coordinates, e.g. `CMD_COORD`). This is what lets `__call__` below
        build one `MixtureGeneral` *per coordinate*, each with its own
        independently-sized `numpyro.plate`, instead of one plate shared
        across every coordinate.
        """
        # Deal with tied coordinates here across components:
        all_dists: dict[str, dict[CoordinateName, dist.Distribution]] = {}
        for component_name in self._tied_order:
            component = self._components[component_name]
            tied_map = self.tied_coordinates.get(component_name, {})

            override_dists = {
                override_coord: all_dists[dep][override_coord]
                for override_coord, dep in tied_map.items()
            }

            ## Having forced the offtrack proper motions (for example) to be identical
            ##  to the stream proper motions, make_dists will create the distributions
            ##  including numpyro.sample. This should be equivalent to creating an if
            ##  statement where for tied coordinates (or fixed coordinates),
            ##  we can get the numpyro_name here and do numpyro.deterministic for that parameter.
            ##  This adds the flexibility of being able to have "loosely tied" coordinates
            ##  i.e. where the tied coordinates are not identical, but are related in some way.

            all_dists[component_name] = component.make_dists(dists=override_dists)

        return all_dists

    def __getitem__(self, key: str) -> ModelComponent:
        """Return the component with the given name."""
        return self._components[key]

    def _full_size(self, data: dict[str, ArrayLike]) -> int:
        """Return the number of stars in the full sample.

        This is the length of any coordinate in ``data`` that has no
        ``<coord>_valid`` mask (i.e. is not ragged).
        """
        for name in self.coord_names:
            if name in data and _valid_mask_key(name) not in data:
                return int(jnp.shape(data[name])[0])
        msg = (
            "Could not determine the full sample size: every coordinate in "
            "`data` is ragged. At least one coordinate (e.g. phi1) must be "
            "present for every star."
        )
        raise ValueError(msg)

    def __call__(
        self, data: dict[str, ArrayLike], err: dict[str, ArrayLike] | None = None
    ) -> None:
        r"""Add the mixture's sample sites and likelihood to a numpyro model.

        The likelihood is a proper per-star mixture: for each star,

        .. math::

            \ln L_n = \mathrm{logsumexp}_k \Big[\ln \pi_k + \sum_c \ln p_k(x_{n,c})\Big]

        where the sum runs over the coordinates that star actually has. Each
        component evaluates its *own* coordinate keys, so one component can
        model ("phi1", "phi2") jointly while another models "phi1" and "phi2"
        separately; no marginalization or regrouping happens.

        Ragged data: a coordinate may be missing from `data` (skipped
        entirely), or cover only the stars that have it. A ragged
        coordinate's array must be accompanied by a full-length boolean mask
        under ``data[f"{coord}_valid"]`` (see `_valid_mask_key`); stars
        without the coordinate simply get no term for it. Any conditioning
        arrays (e.g. a spline's ``x``) are baked into the distributions when
        the components are built, and must already be aligned with each
        coordinate's own array.

        Measurement errors: for each coordinate in ``err``, every component's
        density for that coordinate is analytically convolved with the
        per-star Gaussian error,
        :math:`p_k(x_\mathrm{obs}) = \int p_k(t)\, \mathcal{N}(x_\mathrm{obs} \mid t, \epsilon)\, \mathrm{d}t`
        (exact for the (truncated) Normal families used here; see
        ``thalweg.distributions.convolved``). The fitted scales are
        intrinsic (deconvolved) widths. Joint (tuple) coordinates don't
        support errors.

        Parameters
        ----------
        data : dict
            Coordinate name -> observed values, plus ``<coord>_valid`` masks
            for ragged coordinates.
        err : dict, optional
            Coordinate name -> per-star measurement errors, aligned with
            ``data[coord]``. Coordinates without an entry are treated as
            exact.
        """
        err = err if err is not None else {}
        if isinstance(self.mixing_probs, dist.Distribution):
            probs = numpyro.sample("mixture-probs", self.mixing_probs)
        else:  # a fixed array of mixing probabilities, as the docstring allows
            probs = numpyro.deterministic("mixture-probs", jnp.asarray(self.mixing_probs))
        all_dists = self._make_component_dists()
        n_full = self._full_size(data)

        # Shared per-coordinate observed values, errors and full-length masks:
        values: dict[str, jax.Array] = {}
        masks: dict[str, jax.Array | None] = {}
        errs: dict[str, jax.Array | None] = {}
        for name in self.coord_names:
            if name not in data:
                continue
            x = jnp.asarray(data[name])
            mask = data.get(_valid_mask_key(name))
            if mask is None and x.shape[0] != n_full:
                msg = (
                    f"Coordinate {name!r} has {x.shape[0]} values but the full "
                    f"sample has {n_full} stars. Pass a full-length boolean mask "
                    f"as data[{_valid_mask_key(name)!r}] for ragged coordinates."
                )
                raise ValueError(msg)
            masks[name] = None if mask is None else jnp.asarray(mask, dtype=bool)

            # ANALYTIC ERROR CONVOLUTION: the observed values are used directly,
            # and coordinates with errors are scored below with each
            # component's density convolved with N(0, err) (see
            # thalweg/distributions/convolved.py). The fitted scales
            # are intrinsic (deconvolved) widths.
            values[name] = x
            e = err.get(name)
            errs[name] = None if e is None else jnp.asarray(e)

        # Per-component, per-star total log density:
        component_lps = []
        for component_name in self.component_names:
            total = jnp.zeros(n_full)
            for key, d in all_dists[component_name].items():
                names = key if isinstance(key, tuple) else (key,)
                if not all(k in values for k in names):
                    continue
                key_masks = [masks[k] for k in names]
                if len({m is None for m in key_masks}) > 1:
                    msg = (
                        f"Joint coordinate {key!r} mixes ragged and full-length "
                        "coordinates; this isn't supported."
                    )
                    raise NotImplementedError(msg)
                # NOTE: ragged sub-coordinates of a joint key are assumed to
                # share the same valid-star mask; the first one is used.
                mask = key_masks[0]
                value = (
                    jnp.stack([values[k] for k in names], axis=-1)
                    if isinstance(key, tuple)
                    else values[key]
                )
                key_err = None if isinstance(key, tuple) else errs.get(key)
                if key_err is None:
                    lp = _per_star_log_prob(d, value, value.shape[0])
                else:
                    # Error-convolved density (replaces scoring a latent value).
                    lp = jnp.reshape(convolved_log_prob(d, value, key_err), value.shape[0])
                if mask is None:
                    total = total + lp
                else:
                    idx = jnp.flatnonzero(mask, size=lp.shape[0])
                    total = total.at[idx].add(lp)
            component_lps.append(total)

        ln_probs = jnp.log(jnp.asarray(probs))
        ln_like = jax.scipy.special.logsumexp(
            jnp.stack(component_lps, axis=0) + ln_probs[:, None], axis=0
        )
        numpyro.factor("mixture-ln_like", ln_like.sum())

    def pack_params(
        self, pars: dict[str, dict[CoordinateName, dict]]
    ) -> dict[str, Any]:
        """Flatten nested parameters into a dict keyed by numpyro site name.

        Parameters
        ----------
        pars : dict
            A dictionary of parameters where the keys are the names of the components in
            the model and the values are dictionaries of the parameters for each
            coordinate in the component.

        Returns
        -------
        dict
            Parameters keyed by ``"<component>:<coordinate>:<parameter>"``.
        """
        packed_pars = {}
        for component_name, component_pars in pars.items():
            packed_pars.update(
                self._components[component_name].pack_params(component_pars)
            )
        return packed_pars

    def expand_numpyro_params(
        self, pars: dict[str, Any], skip_invalid: bool = False
    ) -> dict[str, dict[CoordinateName, Any]]:
        """Convert a flat dict of numpyro parameters into a nested dict.

        Tied coordinates are filled in from the component they are tied to.
        Keys that do not belong to any component (e.g. ``"mixture-probs"``)
        are kept at the top level.

        Parameters
        ----------
        pars : dict
            A dictionary of numpyro parameters where the keys are the names of the
            parameters created with numpyro.sample().
        skip_invalid : bool, optional
            Skip component keys that cannot be parsed instead of raising.

        Returns
        -------
        dict
            ``{component: {coordinate: {parameter: value}}}``, plus any
            non-component keys.
        """
        pars = copy.deepcopy(pars)

        expanded_pars: dict[str, dict] = {}
        for component_name in self._tied_order:
            component = self._components[component_name]
            tied_map = self.tied_coordinates.get(component.name, {})
            component_pars = {}
            for key in list(pars.keys()):  # convert to list because we change dict keys
                if key.startswith(f"{component.name}:"):
                    component_pars[key] = pars.pop(key)
            expanded_pars[component.name] = component.expand_numpyro_params(
                component_pars, skip_invalid=skip_invalid
            )

            # TODO(adrn): duplicated code
            for override_coord, dep in tied_map.items():
                # First, we set with the parameters from the coord_parameters, then
                # update values from the tied component
                expanded_pars[component.name][override_coord] = copy.deepcopy(
                    self._components[dep].coord_parameters[override_coord]
                )
                expanded_pars[component.name][override_coord].update(
                    expanded_pars[dep][override_coord]
                )

        expanded_pars.update(pars)
        return expanded_pars

    def evaluate_on_2d_grids(
        self,
        pars: dict[str, Any],
        grids: dict[str, ArrayLike],
        grid_coord_names: list[tuple[str, str]] | None = None,
        x_coord_name: str | None = None,
    ):
        """Evaluate the mixture's log density on 2D grids sharing an x coordinate.

        Each component is evaluated with `ModelComponent.evaluate_on_2d_grids`
        and the results are combined, weighted by ``pars["mixture-probs"]``.

        Parameters
        ----------
        pars : dict
            Parameters, either flat (numpyro site names, as returned by an
            optimizer or guide) or already expanded by
            `expand_numpyro_params`. Must contain ``"mixture-probs"``.
        grids : dict
            1D bin edges for each coordinate, keyed by coordinate name.
        grid_coord_names : list of tuple of str, optional
            Coordinate pairs to evaluate; see
            `ModelComponent.evaluate_on_2d_grids`.
        x_coord_name : str, optional
            The shared x coordinate.

        Returns
        -------
        grids_2d : dict
            Meshgrids of the bin edges, keyed by coordinate pair.
        ln_ps : dict
            Mixture log density at the bin centers, keyed by pair.
        """
        # Crude way of detecting if pars are already expanded or not:
        if all(name in pars for name in self.component_names):
            expanded_pars = pars
        else:
            expanded_pars = self.expand_numpyro_params(pars)

        # Deal with tied coordinates here across components:
        # TODO(adrn): duplicated code
        component_dists: dict[str, dict[CoordinateName, dist.Distribution]] = {}
        dists: dict[str, dict] = {}
        for component_name in self._tied_order:
            tied_map = self.tied_coordinates.get(component_name, {})

            dists[component_name] = {
                override_coord: component_dists[dep][override_coord]
                for override_coord, dep in tied_map.items()
            }

            component_dists[component_name] = self._components[
                component_name
            ].make_dists(
                pars=expanded_pars[component_name],
                dists=dists.get(component_name, {}),
            )

        terms: dict[str, list[jax.Array]] = {}
        for component in self.components:
            # TODO: need to override dists here too, but damn that interface sucks
            all_grids, component_terms = component.evaluate_on_2d_grids(
                pars=expanded_pars[component.name],
                grids=grids,
                grid_coord_names=grid_coord_names,
                x_coord_name=x_coord_name,
                dists=dists.get(component.name, {}),
            )
            for k, v in component_terms.items():
                if k not in terms:
                    terms[k] = []
                terms[k].append(v)

        # use "mixture-probs" to weight the component terms
        terms = {
            k: jax.scipy.special.logsumexp(
                jnp.array(v).T, axis=-1, b=pars["mixture-probs"]
            ).T
            for k, v in terms.items()
        }
        return all_grids, terms
