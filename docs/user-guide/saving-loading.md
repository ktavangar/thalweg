(saving-loading)=
# Saving, loading and the `stream_membership` alias

## Saving fits

Models, guides and SVI results are ordinary Python objects (equinox modules
and numpyro objects), and can be pickled. Because some distributions hold
lambdas or JAX-compiled functions, use
[cloudpickle](https://github.com/cloudpipe/cloudpickle) rather than the
standard `pickle`:

```python
import cloudpickle

with open("fit.pkl", "wb") as f:
    cloudpickle.dump({"svi_results": result, "guide": guide}, f)

with open("fit.pkl", "rb") as f:
    saved = cloudpickle.load(f)
```

The guide holds the model, including fixed arrays such as the data used for
the conditioning `x` of spline distributions, so a saved guide can be large.
{class}`~thalweg.distributions.PrecomputedAnchors` does not save its cache;
it is recomputed when first used after loading.

Saving only the parameters (e.g. `guide.median(result.params)`, a dict of
arrays) with `numpy.savez` is lighter and does not depend on the code
version, but you then need the code that builds the model to use them.

A pickle refers to classes by their module path, so it can only be loaded
with a version of thalweg that still has those classes. For results that go
into a paper, record the thalweg commit (e.g. pin it in a requirements file).

## The `stream_membership` alias

thalweg used to be called `stream-membership` (import name
`stream_membership`). Installing thalweg also installs a small
`stream_membership` package that maps every `stream_membership` module to
the matching `thalweg` module, so

- old code (`from stream_membership import ModelComponent`) still runs, and
- fits pickled under the old name (which refer to e.g.
  `stream_membership.model.ComponentMixtureModel`) still load.

New code should import `thalweg`.
