Installation
============

Requirements
------------

- Python 3.11 or later (jax 0.8 and newer need it).
- setuptools older than version 81. thalweg uses splines from ``jax_cosmo``,
  which imports ``pkg_resources``, and setuptools removed ``pkg_resources`` in
  version 81. thalweg's dependencies already include ``setuptools<81``, so
  ``pip install`` normally handles this. If your environment ends up with a
  newer setuptools anyway, ``import thalweg`` fails with::

     ModuleNotFoundError: No module named 'pkg_resources'

  Fix it by installing an older setuptools into the same environment:

  .. code-block:: bash

     python -m pip install "setuptools<81"

  With setuptools 80, the import prints a ``UserWarning`` that
  ``pkg_resources is deprecated``. The warning is harmless.
- jax and jaxlib 0.8 or newer but older than 0.12, and numpyro older than 0.22. Newer versions
  validate distribution parameters more strictly, and parts of thalweg fail
  with them. These upper bounds are also in thalweg's dependencies, so
  ``pip install`` picks compatible versions. To fix an existing environment:

  .. code-block:: bash

     python -m pip install "jax>=0.8,<0.12" "jaxlib>=0.8,<0.12" "numpyro<0.22"

From GitHub
-----------

.. code-block:: bash

   python -m pip install "thalweg @ git+https://github.com/ktavangar/thalweg.git"

To use a fixed version (for example the one a paper used), add the tag or
commit after ``@``:

.. code-block:: bash

   python -m pip install "thalweg @ git+https://github.com/ktavangar/thalweg.git@aau-spur-paper"

From a clone
------------

.. code-block:: bash

   git clone https://github.com/ktavangar/thalweg.git
   cd thalweg
   python -m pip install -e ".[test]"

The ``test`` extra installs pytest; run the tests with ``python -m pytest``.
To build this documentation, install the ``docs`` extra and run Sphinx:

.. code-block:: bash

   python -m pip install -e ".[docs]"
   sphinx-build -b html docs docs/_build/html

Dependencies
------------

These are installed automatically:

- `jax <https://docs.jax.dev>`_ and jaxlib
- `numpyro <https://num.pyro.ai>`_ and `numpyro_ext <https://github.com/dfm/numpyro-ext>`_
- `equinox <https://docs.kidger.site/equinox/>`_
- `flowjax <https://danielward27.github.io/flowjax/>`_ (normalizing flows)
- `jax_cosmo <https://github.com/DifferentiableUniverseInitiative/jax_cosmo>`_ (splines)
- `jax_ext <https://github.com/adrn/jax-ext>`_ (installed from GitHub)
- numpy, scipy, astropy

matplotlib is needed for the plotting functions. The optional
``thalweg.distributions.optim`` module needs ``jaxopt``.

JAX uses 32-bit floats by default. The examples in this documentation turn on
64-bit floats before building a model:

.. code-block:: python

   import numpyro
   numpyro.enable_x64()

The old package name
--------------------

Code written for ``stream-membership`` can still ``import stream_membership``:
the name is an alias for ``thalweg`` and is installed with it. See
:ref:`saving-loading`.
