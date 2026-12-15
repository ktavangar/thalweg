"""Small array and data-dictionary helpers used across thalweg."""

from typing import Any

import jax
import jax.numpy as jnp

from ._typing import CoordinateName


def make_grid(low, high, step, pad_num=0, arange=True):
    """Make a 1D grid from ``low`` to ``high``, optionally padded on both ends.

    Parameters
    ----------
    low, high : float
        Grid limits (before padding).
    step : float or int
        Grid spacing. With ``arange=False`` and an integer ``step``, this is
        instead the number of grid points.
    pad_num : int, optional
        Number of extra ``step``-sized intervals to add beyond each limit.
    arange : bool, optional
        If ``True`` (default), or if ``step`` is not an integer, use
        ``jnp.arange`` (``high`` is included). Otherwise use
        ``jnp.linspace`` with ``step`` points.

    Returns
    -------
    jax.Array
        The grid.
    """
    if arange or not isinstance(step, int):
        return jnp.arange(low - pad_num * step, high + pad_num * step + step, step)

    return jnp.linspace(low - pad_num * step, high + pad_num * step, step)


def get_coord_from_data_dict(
    name: CoordinateName, data: dict[CoordinateName, Any]
) -> Any:
    """Retrieve a named coordinate or name pair from a dictionary of data.

    This handles a case where the data dict contains a joint coordinate, like (phi1,
    phi2), and we just want to get the phi1 data, for example.

    Parameters
    ----------
    name : str or tuple of str
        Coordinate name (or joint name) to look up.
    data : dict
        Data keyed by coordinate name. Joint coordinates are stored with a
        tuple key and a trailing axis indexing the sub-coordinates.

    Returns
    -------
    array_like or None
        ``data[name]`` if present; otherwise the matching column of the first
        joint key containing ``name``; otherwise ``None``.
    """
    for key in data:
        if name == key:
            return data[key]
        elif isinstance(key, tuple) and name in key:
            break
    else:
        return None

    idx = key.index(name)
    return data[key][..., idx]


def slice_along_axis(arr: jax.Array, slc: int | tuple | slice, axis=-1) -> jax.Array:
    """Dynamically slice the input array along an axis.

    Parameters
    ----------
    arr : jax.Array
        The data array to slice.
    slc : int, tuple, or slice
        A specification of how to slice: a tuple/list is unpacked into
        ``slice(*slc)``; anything else is passed as ``slice(slc)`` (so an int
        ``n`` means the first ``n`` entries).
    axis : int, optional
        The axis to slice over.

    Returns
    -------
    jax.Array
        The sliced array.
    """
    shape = jnp.shape(arr)
    axis = axis + len(shape) if axis < 0 else axis
    slc = slice(*slc) if isinstance(slc, tuple | list) else slice(slc)

    all_slice = len(shape) * [
        slice(None),
    ]
    all_slice[axis] = slc

    return arr[tuple(all_slice)]


def atleast_2d(arr: jax.Array, axis: int = 0) -> jax.Array:
    """Ensure that the input array has at least 2 dimensions.

    Parameters
    ----------
    arr : jax.Array
        Input array.
    axis : int, optional
        Where to insert the new axis for a 1D input.

    Returns
    -------
    jax.Array
        A scalar becomes shape ``(1, 1)``, a 1D array gets a new axis at
        ``axis``, and anything else is returned unchanged.
    """
    if len(jnp.shape(arr)) == 0:
        return jnp.atleast_2d(arr)
    elif len(jnp.shape(arr)) == 1:
        return jnp.expand_dims(arr, axis)
    return arr
