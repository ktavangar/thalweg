"""NumPyro optimizers that wrap ``jaxopt``'s SciPy minimizers.

These need the optional ``jaxopt`` package. They are not imported by
``thalweg.distributions``; import them from ``thalweg.distributions.optim``.
"""

from numpyro.optim import _NumPyroOptim
from numpyro_ext.optim import _jaxopt_wrapper


class CustomJAXOptMinimize(_NumPyroOptim):
    """A NumPyro-compatible optimizer built using ``jaxopt.ScipyMinimize``.

    Each call to `eval_and_update` runs a full ``ScipyMinimize`` solve, so a
    single SVI "step" converges to a (local) optimum.

    Parameters
    ----------
    loss_scale_factor : float, optional
        Multiply the loss by this before minimizing (useful to bring large
        log-likelihoods to order unity).
    **kwargs
        Passed directly to ``jaxopt.ScipyMinimize`` (e.g. ``method``,
        ``maxiter``).

    Raises
    ------
    ImportError
        If ``jaxopt`` is not installed.
    """

    def __init__(self, loss_scale_factor=1.0, **kwargs):
        try:
            import jaxopt  # noqa
        except ImportError:
            msg = "jaxopt must be installed to use JAXOptMinimize"
            raise ImportError(msg)

        super().__init__(_jaxopt_wrapper)
        self.solver_kwargs = {} if kwargs is None else kwargs
        self._loss_scale = loss_scale_factor

    def eval_and_update(self, fn, in_state):
        """Minimize ``fn`` starting from the parameters in ``in_state``.

        Parameters
        ----------
        fn : callable
            Function returning ``(loss, aux)``; ``aux`` must be ``None``.
        in_state : tuple
            The optimizer state.

        Returns
        -------
        tuple
            ``((loss, None), new_state)``, as numpyro expects.
        """
        from jaxopt import ScipyMinimize

        def loss(p):
            out, aux = fn(p)
            if aux is not None:
                msg = "JAXOptMinimize does not support models with mutable states."
                raise ValueError(msg)
            return out * self._loss_scale

        solver = ScipyMinimize(fun=loss, **self.solver_kwargs)
        out_state = solver.run(self.get_params(in_state))
        return (out_state.state.fun_val, None), (in_state[0] + 1, out_state)


class CustomJAXOptBoundedMinimize(_NumPyroOptim):
    """A NumPyro-compatible optimizer built using ``jaxopt.ScipyBoundedMinimize``.

    Parameters
    ----------
    loss_scale_factor : float, optional
        Multiply the loss by this before minimizing.
    bounds : tuple, optional
        ``(lower, upper)`` bounds, as pytrees matching the parameters. Passed
        to ``ScipyBoundedMinimize.run``.
    **kwargs
        Passed directly to ``jaxopt.ScipyBoundedMinimize``.

    Raises
    ------
    ImportError
        If ``jaxopt`` is not installed.
    """

    def __init__(self, loss_scale_factor=1.0, bounds=None, **kwargs):
        try:
            import jaxopt  # noqa
        except ImportError:
            msg = "jaxopt must be installed"
            raise ImportError(msg)

        super().__init__(_jaxopt_wrapper)
        self.solver_kwargs = {} if kwargs is None else kwargs
        self._loss_scale = loss_scale_factor
        self.bounds = bounds

    def eval_and_update(self, fn, in_state):
        """Minimize ``fn`` within ``bounds``, starting from ``in_state``.

        Parameters
        ----------
        fn : callable
            Function returning ``(loss, aux)``; ``aux`` must be ``None``.
        in_state : tuple
            The optimizer state.

        Returns
        -------
        tuple
            ``((loss, None), new_state)``, as numpyro expects.
        """
        from jaxopt import ScipyBoundedMinimize

        def loss(p):
            out, aux = fn(p)
            if aux is not None:
                msg = "JAXOptMinimize does not support models with mutable states."
                raise ValueError(msg)
            return out * self._loss_scale

        solver = ScipyBoundedMinimize(fun=loss, **self.solver_kwargs)
        out_state = solver.run(self.get_params(in_state), bounds=self.bounds)
        return (out_state.state.fun_val, None), (in_state[0] + 1, out_state)
