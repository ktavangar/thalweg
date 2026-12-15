# Parameters, packing and priors

## Specifying parameters

Each value in `coord_parameters[coord]` is one argument of that coordinate's
distribution. It can be:

A fixed value
: A number or array, passed to the distribution unchanged (e.g. `knots`,
  `low`, `high`, the conditioning array `x`).

A numpyro distribution
: The argument becomes a fitted parameter with this prior. Use `.expand()`
  for vector parameters, e.g. one value per spline knot:
  `dist.Normal(0, 2).expand([n_knots])`.

A dict
: Keyword arguments for `numpyro.sample`, for when you need more than a
  prior, e.g. `{"fn": dist.Normal(0, 1), "infer": {...}}`.

`FromDist(other_coord)`
: Reuse the distribution object already built for another coordinate of the
  same component (see {doc}`concepts`).

A tuple `(wrapper, value)`
: `value` is any of the above, and `wrapper` is a callable applied to it
  before it is passed on. This is mostly used for mixture weights: a
  Dirichlet-distributed weight vector wrapped into a categorical
  distribution,

  ```python
  "mixing_distribution": (dist.Categorical, dist.Dirichlet(jnp.ones(n_nodes))),
  ```

## Parameter names

Every fitted parameter is a numpyro sample site named

```text
<component>:<coordinate>:<argument>
```

for example `stream:phi2:loc_vals` or `background:pm1:scale`. For a joint
coordinate the coordinate names are joined with `-`, e.g.
`offtrack:phi1-phi2:mixing_distribution`. The mixture weights are
`mixture-probs`.

These flat names are what numpyro guides, optimizers and samplers use. To go
between them and nested dicts:

- {meth}`ComponentMixtureModel.pack_params <thalweg.ComponentMixtureModel.pack_params>`
  takes `{component: {coordinate: {argument: value}}}` and returns
  `{"component:coordinate:argument": value}`. Useful for initial values.
- {meth}`ComponentMixtureModel.expand_numpyro_params <thalweg.ComponentMixtureModel.expand_numpyro_params>`
  does the reverse, fills in tied coordinates from the component they are
  tied to, and keeps non-component keys (such as `mixture-probs`) at the top
  level.

`ModelComponent` has the same two methods for a single component.

```python
init = model.pack_params({
    "stream": {"phi2": {"loc_vals": jnp.zeros(7), "scale_vals": jnp.full(7, 0.5)}},
})
init["mixture-probs"] = jnp.array([0.9, 0.1])

guide = AutoDelta(model, init_loc_fn=numpyro.infer.init_to_value(values=init))
```

Sites not given in `init` fall back to the guide's default initialization.

## Evaluating with given parameters

{meth}`~thalweg.ModelComponent.make_dists` builds a component's
distributions. Inside a numpyro model it creates the sample sites; outside,
pass parameter values to evaluate a fitted model:

```python
pars = model.expand_numpyro_params(map_params)
stream_dists = model["stream"].make_dists(pars=pars["stream"])
ln_p_phi2 = stream_dists["phi2"].log_prob(data["phi2"])
```

Arguments missing from `pars` fall back to the fixed values in
`coord_parameters`.

## Priors and regularization

Priors are the distributions in `coord_parameters`. For a penalty that is not
a prior on a single argument (for example smoothness between neighbouring
spline knots), subclass `ModelComponent` and override
{meth}`~thalweg.ModelComponent.extra_ln_prior`, or add a `numpyro.factor` in
your own numpyro model that calls the mixture.

## Keeping parameters in range

Spline-based distributions evaluate their splines between knots, where the
values are not directly constrained by the priors. Several distributions
therefore take `clip_*` arguments (e.g. `clip_scales=(1e-3, None)`), which
clip the evaluated spline values into a range. The clipping is
"straight-through": the forward value is clipped, but gradients flow as if it
were not, so the optimizer is not stuck at the boundary.
