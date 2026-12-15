# Normalizing-flow densities

Some densities have too much structure for a parametric model: the color-
magnitude distribution of foreground stars is the usual example.
{class}`~thalweg.distributions.FlowDensity` wraps a normalizing flow from
[flowjax](https://danielward27.github.io/flowjax/) so it can be used as a
coordinate distribution.

The flow is **frozen**: its weights are not numpyro parameters and are not
updated when the model is fit. Train it first, on data that represent the
component (for the background, stars away from the stream), then load it.

```python
import jax
import jax.numpy as jnp
from flowjax.distributions import Normal
from flowjax.flows import masked_autoregressive_flow
from flowjax.train import fit_to_data

from thalweg.distributions import FlowDensity

# x: (N, 2) standardized (color, magnitude) of background stars
# cond: (N, 1) their phi1, also standardized
key, sub = jax.random.split(jax.random.PRNGKey(0))
flow = masked_autoregressive_flow(sub, base_dist=Normal(jnp.zeros(2)), cond_dim=1)
flow, losses = fit_to_data(key, flow, data=(x, cond), learning_rate=1e-3)

cmd_density = FlowDensity(flow, x=phi1_std)  # phi1 standardized as in training
```

A conditional flow needs the conditioning array `x` (one value per star);
an unconditional flow takes no `x`. `x` can have shape `(N,)` or
`(N, *flow.cond_shape)`.

Flows are easiest to train on standardized inputs (zero mean, unit
variance). If you do that, either standardize the model's data the same way,
or wrap the flow so it takes raw values and adds the log-Jacobian of the
standardization.

In a component, use it like any other distribution, with the flow and `x`
as fixed parameters:

```python
coord_distributions = {("bp_rp", "g"): FlowDensity, ...}
coord_parameters = {("bp_rp", "g"): {"flow": flow, "x": phi1_std}, ...}
```

Adding `conditional_data={("bp_rp", "g"): {"x": "phi1"}}` lets the component
pass $\phi_1$ when it is sampled or evaluated on grids. Those values are the
raw coordinate values, so this only works directly if the flow was trained on
raw (not standardized) $\phi_1$, or is wrapped to standardize its input.
