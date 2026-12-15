# thalweg
(formerly known as stream-membership in Tavangar & Price-Whelan (2025))

Modeling stellar stream membership with probabilistic models

Name origin: The "thalweg" of a river or stream refers to the path traced by
the lowest point in the river bed. We felt this made it an appropriate name
for code that recovers the kinematic tracks of stellar streams

## Installation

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
