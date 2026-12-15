# Fitting with SVI and numpyro

A {class}`~thalweg.ComponentMixtureModel` (or a single
{class}`~thalweg.ModelComponent`) is a numpyro model: a callable that takes
`data` and optional `err` and creates sample sites. Any numpyro inference
method works with it.

## MAP with SVI

The most common workflow is to find the maximum a posteriori parameters with
an `AutoDelta` guide:

```python
import jax
import numpyro
from numpyro.infer import SVI, Trace_ELBO
from numpyro.infer.autoguide import AutoDelta

guide = AutoDelta(model, init_loc_fn=numpyro.infer.init_to_value(values=init))
svi = SVI(model, guide, numpyro.optim.Adam(1e-2), Trace_ELBO())
result = svi.run(jax.random.PRNGKey(0), 5000, data=data, err=err)

map_params = guide.median(result.params)
```

`init` is a dict of starting values keyed by site name (see
{doc}`parameters`). Good starting values matter: the likelihood of a narrow
stream in a large field has many local optima. Useful strategies:

- Fit the components one at a time first, e.g. the background alone on data
  away from the stream, then the stream + background mixture, then add the
  off-track component, starting each stage from the previous one.
- Start the stream track from a literature track or a simple selection of
  likely members.
- Plot the model at the initial values (below) before fitting.

## Posterior approximations

For uncertainties, use a guide with a distribution, e.g. `AutoNormal`
(independent Gaussians) or `AutoLowRankMultivariateNormal` (correlations),
initialized at the MAP. Then draw posterior samples:

```python
from numpyro.infer.autoguide import AutoLowRankMultivariateNormal

guide = AutoLowRankMultivariateNormal(
    model, init_loc_fn=numpyro.infer.init_to_value(values=map_params)
)
svi = SVI(model, guide, numpyro.optim.Adam(1e-3), Trace_ELBO())
result = svi.run(jax.random.PRNGKey(1), 10000, data=data, err=err)
samples = guide.sample_posterior(jax.random.PRNGKey(2), result.params, sample_shape=(500,))
```

MCMC (`numpyro.infer.NUTS`) also works, but is slow for models with many
parameters.

Because measurement errors are integrated analytically (no per-star
latents), one ELBO particle is usually enough.

## Membership probabilities

The probability that star $n$ belongs to component $k$ is

$$
P(k \mid x_n) = \frac{\pi_k\, p_k(x_n)}{\sum_j \pi_j\, p_j(x_n)}.
$$

Build each component's distributions from the fitted parameters and sum the
log densities over coordinates:

```python
import jax.numpy as jnp

pars = model.expand_numpyro_params(map_params)
ln_terms = []
for name in model.component_names:
    dists = model[name].make_dists(pars=pars[name])
    ln_p = 0.0
    for coord, d in dists.items():
        value = (jnp.stack([data[c] for c in coord], axis=-1)
                 if isinstance(coord, tuple) else data[coord])
        ln_p = ln_p + d.log_prob(value)
    ln_terms.append(ln_p)

ln_w = jnp.log(map_params["mixture-probs"])[:, None]
ln_terms = jnp.stack(ln_terms) + ln_w
prob = jnp.exp(ln_terms - jax.scipy.special.logsumexp(ln_terms, axis=0))
p_stream = prob[model.component_names.index("stream")]
```

This sketch assumes every star has every coordinate and ignores tied
coordinates and measurement errors. With ties, build the distributions in
the mixture's order and pass the tied ones through the `dists` argument of
`make_dists`; with errors, use
{func}`thalweg.distributions.convolved_log_prob`. Averaging the
probabilities over posterior samples gives membership probabilities that
include the parameter uncertainty.

## Plotting

Components and mixtures can draw their density in 2D projections that share
the x coordinate (usually $\phi_1$). Grids are bin *edges*; the density is
evaluated at bin centers.

```python
grids = {
    "phi1": jnp.linspace(-60, 0, 121),
    "phi2": jnp.linspace(-5, 5, 81),
    "pm1": jnp.linspace(-15, 10, 101),
}
fig, axes, _ = model.plot_model_projections(map_params, grids=grids)
fig, axes, _ = model.plot_residual_projections(data, map_params, grids=grids)

from thalweg.plot import plot_data_projections
fig, axes, _ = plot_data_projections(data, grids=grids)
```

`plot_model_projections` shows the probability density, or expected counts
per bin if you pass `ndata` (the number of stars).
`plot_residual_projections` shows model minus data counts, smoothed with a
Gaussian filter (`smooth`, in bins). For ragged coordinates pass `x_data`
so that each coordinate is binned against the $\phi_1$ of the stars that have
it. The underlying arrays come from
{meth}`~thalweg.ComponentMixtureModel.evaluate_on_2d_grids`.

If the x coordinate is only modeled jointly (e.g. an off-track component
with a `("phi1", "phi2")` grid), its marginal is computed by integrating
the joint density over the other coordinate on the grid.
