# thalweg
(formerly known as stream-membership in Tavangar & Price-Whelan (2025))

Modeling stellar stream membership with probabilistic models

> **Under construction:** thalweg and its documentation are still being
> developed. The API may change without notice.

Name origin: The "thalweg" of a river or stream refers to the path traced by
the lowest point in the river bed. We felt this made it an appropriate name
for code that recovers the kinematic tracks of stellar streams

## Installation

thalweg needs Python 3.11 or later and `setuptools<81`. `jax_cosmo` imports
`pkg_resources`, which setuptools 81 removed. The pin is in thalweg's
dependencies, but if `import thalweg` fails with
`ModuleNotFoundError: No module named 'pkg_resources'`, run
`pip install "setuptools<81"` in the same environment.
It also needs jax and jaxlib 0.8 to 0.11 (`>=0.8,<0.12`) and `numpyro<0.22`, because newer
versions validate distribution parameters more strictly. These pins are in the
dependencies too.

```bash
pip install git+https://github.com/ktavangar/thalweg
```

`pip install ".[test]"` and `pip install ".[docs]"` add the test and
documentation dependencies. The old import name `stream_membership` still
works (it is an alias of `thalweg`), so older code and pickled fits load
unchanged.

## Documentation

The documentation is in `docs/`: installation, a quickstart, a user guide
(model components, parameters and priors, the distributions, selection
functions, flows, SVI fitting, saving and loading), a tutorial notebook and
the API reference. Build it with

```bash
pip install ".[docs]"
sphinx-build -b html docs docs/_build/html
```
