# Quickstart

This page fits a two-component model (background + stream) to a small mock
data set. It runs in a minute or two on a laptop CPU. The code is a single script
if you copy the blocks in order.

## Mock data

A uniform background, plus a stream with a curved track in $\phi_2$ and a
proper-motion track $\mu_{\phi_1}$ that changes linearly along the stream.
Data are a dict of arrays, one entry per coordinate.

```python
import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
from numpyro.infer import SVI, Trace_ELBO
from numpyro.infer.autoguide import AutoDelta

from thalweg import ComponentMixtureModel, ModelComponent
from thalweg.distributions import NormalSpline, TruncatedNormalSpline

numpyro.enable_x64()

# --- mock data: a uniform background plus a curved, narrow stream ---------
phi1_lim, phi2_lim = (-60.0, 0.0), (-5.0, 5.0)
rng = np.random.default_rng(42)
n_bkg, n_stream = 4000, 600

bkg = {
    "phi1": rng.uniform(*phi1_lim, n_bkg),
    "phi2": rng.uniform(*phi2_lim, n_bkg),
}
bkg["pm1"] = rng.normal(-2.0, 3.0, n_bkg)

s_phi1 = rng.uniform(*phi1_lim, n_stream)
stream = {
    "phi1": s_phi1,
    "phi2": 0.002 * (s_phi1 + 30) ** 2 - 1.0 + rng.normal(0, 0.3, n_stream),
    "pm1": -8.0 + 0.05 * (s_phi1 + 30) + rng.normal(0, 0.3, n_stream),
}
data = {k: jnp.asarray(np.concatenate([bkg[k], stream[k]])) for k in bkg}
keep = (data["phi2"] > phi2_lim[0]) & (data["phi2"] < phi2_lim[1])
data = {k: v[keep] for k, v in data.items()}
```

## Model components

Each component gives one distribution per coordinate (`coord_distributions`)
and the arguments of those distributions (`coord_parameters`). An argument
that is a numpyro distribution becomes a fitted parameter with that prior; a
plain value stays fixed.

The stream's $\phi_2$ and $\mu_{\phi_1}$ are conditional on $\phi_1$: their
means and widths are splines through values at `knots`, evaluated at each
star's $\phi_1$ (`"x": data["phi1"]`). `conditional_data` records that
dependence, so the component can also be sampled and evaluated on grids.

```python
# --- model components -----------------------------------------------------
knots = jnp.linspace(*phi1_lim, 7)

background = ModelComponent(
    name="background",
    coord_distributions={
        "phi1": dist.Uniform,
        "phi2": dist.Uniform,
        "pm1": dist.Normal,
    },
    coord_parameters={
        "phi1": {"low": phi1_lim[0], "high": phi1_lim[1]},
        "phi2": {"low": phi2_lim[0], "high": phi2_lim[1]},
        "pm1": {"loc": dist.Normal(0.0, 5.0), "scale": dist.HalfNormal(5.0)},
    },
)

stream_model = ModelComponent(
    name="stream",
    coord_distributions={
        "phi1": dist.Uniform,
        "phi2": TruncatedNormalSpline,
        "pm1": NormalSpline,
    },
    coord_parameters={
        "phi1": {"low": phi1_lim[0], "high": phi1_lim[1]},
        "phi2": {
            "loc_vals": dist.Uniform(*phi2_lim).expand([knots.size]),
            "scale_vals": dist.HalfNormal(1.0).expand([knots.size]),
            "knots": knots,
            "x": data["phi1"],
            "low": phi2_lim[0],
            "high": phi2_lim[1],
            "clip_scales": (1e-3, None),
        },
        "pm1": {
            "loc_vals": dist.Uniform(-15, 5).expand([knots.size]),
            "scale_vals": dist.HalfNormal(1.0),
            "knots": knots,
            "x": data["phi1"],
            "clip_scales": (1e-3, None),
        },
    },
    conditional_data={"phi2": {"x": "phi1"}, "pm1": {"x": "phi1"}},
)

model = ComponentMixtureModel(
    dist.Dirichlet(jnp.ones(2)), components=[background, stream_model]
)
```

## Fit

`ComponentMixtureModel` is a numpyro model: call it with the data and fit it
with any numpyro inference method. Here we find the maximum a posteriori
(MAP) parameters with SVI and an `AutoDelta` guide, starting from values
packed into numpyro's flat parameter names with `pack_params`.

```python
# --- fit with SVI (MAP) ---------------------------------------------------
init = model.pack_params({
    "background": {"pm1": {"loc": 0.0, "scale": 3.0}},
    "stream": {
        "phi2": {"loc_vals": jnp.zeros(knots.size), "scale_vals": jnp.full(knots.size, 0.5)},
        "pm1": {"loc_vals": jnp.full(knots.size, -8.0), "scale_vals": 0.5},
    },
})
init["mixture-probs"] = jnp.array([0.8, 0.2])

guide = AutoDelta(model, init_loc_fn=numpyro.infer.init_to_value(values=init))
svi = SVI(model, guide, numpyro.optim.Adam(1e-2), Trace_ELBO())
result = svi.run(jax.random.PRNGKey(0), 3000, data=data, progress_bar=False)

params = guide.median(result.params)
print("stream fraction:", params["mixture-probs"][1], " true:", n_stream / (n_bkg + n_stream))
print("stream pm1 scale:", params["stream:pm1:scale_vals"])
print("stream phi2 track at knots:", np.round(params["stream:phi2:loc_vals"], 2))
print("true phi2 track at knots:  ", np.round(0.002 * (np.asarray(knots) + 30) ** 2 - 1, 2))
```

```text
stream fraction: 0.1302419966483772  true: 0.13043478260869565
stream pm1 scale: 0.3002484168912184
stream phi2 track at knots: [ 0.77 -0.17 -0.8  -1.04 -0.83 -0.22  0.9 ]
true phi2 track at knots:   [ 0.8 -0.2 -0.8 -1.  -0.8 -0.2  0.8]
```

The fitted parameters are keyed by `"<component>:<coordinate>:<parameter>"`,
plus `"mixture-probs"` for the mixture weights.

## Membership probabilities

The probability that a star belongs to the stream is its stream term divided
by the sum over components. `make_dists` builds each component's
distributions from fitted parameters.

```python
# --- membership probabilities ----------------------------------------------
pars = model.expand_numpyro_params(params)
ln_p = {}
for name in model.component_names:
    dists = model[name].make_dists(pars=pars[name])
    ln_p[name] = sum(d.log_prob(data[c]) for c, d in dists.items())
w = params["mixture-probs"]
ln_num = jnp.log(w[1]) + ln_p["stream"]
ln_den = jnp.logaddexp(jnp.log(w[0]) + ln_p["background"], ln_num)
p_stream = jnp.exp(ln_num - ln_den)
print("N with p_stream > 0.5:", int((p_stream > 0.5).sum()))
```

```text
N with p_stream > 0.5: 618
```

## Plot the model

```python
fig, axes, _ = model.plot_model_projections(params, grids={
    "phi1": jnp.linspace(*phi1_lim, 121),
    "phi2": jnp.linspace(*phi2_lim, 81),
    "pm1": jnp.linspace(-15, 10, 101),
})
fig.savefig("quickstart_model.png", dpi=80)
```

```{image} ../_static/quickstart_model.png
:alt: The fitted model density in phi1-phi2 and phi1-pm1.
:width: 100%
```

## Next steps

- {doc}`../user-guide/concepts` explains components, joint and conditional
  coordinates, tied coordinates and missing data.
- {doc}`../user-guide/distributions` lists the available distributions.
- {doc}`../user-guide/fitting` covers guides, initialization, membership
  probabilities and plots in more detail.
- The {doc}`../tutorials/index` add an off-track component on a grid of nodes.
