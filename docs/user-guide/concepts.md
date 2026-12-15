# Concepts

## Coordinates and data

A thalweg model describes the density of stars in a set of named
**coordinates**: for example `"phi1"` and `"phi2"` (sky position in a frame
aligned with the stream), `"pm1"` and `"pm2"` (proper motions in that frame),
`"rv"`, or photometric bands. Data are passed as a dict of arrays keyed by
coordinate name:

```python
data = {"phi1": phi1, "phi2": phi2, "pm1": pm1}
```

Coordinate names are arbitrary strings, except that they cannot contain `-`
or `:` (these are used to build parameter names, see {doc}`parameters`).

## Model components

A {class}`~thalweg.ModelComponent` is one population of stars (the field
background, the stream, an off-track feature). Its density is a product of
one distribution per coordinate,

$$
p(\boldsymbol{x}) = \prod_c p_c(x_c \mid \theta_c),
$$

where the factors can depend on other coordinates (see below). A component is
defined by three dicts with the same keys:

`coord_distributions`
: The distribution for each coordinate: a numpyro distribution class (such
  as `dist.Normal`) or one of the classes in {mod}`thalweg.distributions`.

`coord_parameters`
: The arguments passed to each distribution. Each argument is either fixed
  (a number or array) or a fitted parameter (given as its prior). See
  {doc}`parameters` for all the forms.

`conditional_data` (optional)
: Which coordinates a conditional distribution depends on, e.g.
  `{"phi2": {"x": "phi1"}}` means the `x` argument of the `phi2` distribution
  is the `phi1` coordinate.

```python
import numpyro.distributions as dist
from thalweg import ModelComponent
from thalweg.distributions import TruncatedNormalSpline

stream = ModelComponent(
    name="stream",
    coord_distributions={"phi1": dist.Uniform, "phi2": TruncatedNormalSpline},
    coord_parameters={
        "phi1": {"low": -60.0, "high": 0.0},
        "phi2": {
            "loc_vals": dist.Uniform(-5, 5).expand([7]),
            "scale_vals": dist.HalfNormal(1.0).expand([7]),
            "knots": knots,
            "x": data["phi1"],
            "low": -5.0,
            "high": 5.0,
        },
    },
    conditional_data={"phi2": {"x": "phi1"}},
)
```

### Conditional coordinates

Most stream properties change along the stream, so most distributions in
{mod}`thalweg.distributions` are conditional on another coordinate `x`
(usually $\phi_1$). For example a {class}`~thalweg.distributions.NormalSpline`
has

$$
p(\phi_2 \mid \phi_1) = \mathcal{N}\big(\phi_2 \mid \mu(\phi_1), \sigma(\phi_1)\big),
$$

where $\mu$ and $\sigma$ are splines through values at fixed knots. The
conditioning values are given when the distribution is built (the `x`
argument, normally the data array, as above). They can also be passed to
`log_prob(value, x=...)` and `sample(key, shape, x=...)`, which is what
`conditional_data` is for: when a component is sampled
({meth}`~thalweg.ModelComponent.sample`) or evaluated on a grid
({meth}`~thalweg.ModelComponent.evaluate_on_2d_grids`), the component
supplies `x` from the coordinate named in `conditional_data`. It also uses
`conditional_data` to decide the order in which coordinates are sampled, and
rejects circular dependencies.

### Joint coordinates

Coordinates that are modeled jointly use a tuple as the key, e.g.
`("phi1", "phi2")` for a 2D grid of Gaussian nodes on the sky, or
`("g", "r")` for a color-magnitude density. The data for a joint coordinate
are still given as separate arrays (`data["phi1"]`, `data["phi2"]`); the
model stacks them.

Different components can split the same coordinates differently: one
component can model `("phi1", "phi2")` jointly while another models `"phi1"`
and `"phi2"` separately. The mixture evaluates each component on its own
keys.

### Sharing a distribution within a component

{class}`~thalweg.FromDist` reuses a distribution already built for another
coordinate of the same component, instead of creating new parameters. A
typical use is a conditional distribution that needs the actual mixture
object of a sibling coordinate:

```python
from thalweg import FromDist
from thalweg.distributions import IndependentGMM, TruncatedNormalGMMConditional

coord_distributions = {
    ("phi1", "phi2"): IndependentGMM,
    "pm1": TruncatedNormalGMMConditional,
}
coord_parameters = {
    ("phi1", "phi2"): {...},
    "pm1": {"conditioning_dist": FromDist(("phi1", "phi2")), ...},
}
```

The referenced coordinate must come earlier in `coord_distributions` (dict
order is the build order).

## Mixture models

A {class}`~thalweg.ComponentMixtureModel` combines components with mixing
probabilities $\pi_k$:

$$
\ln \mathcal{L} = \sum_n \ln \sum_k \pi_k \prod_c p_{k,c}(x_{n,c}).
$$

```python
from thalweg import ComponentMixtureModel

model = ComponentMixtureModel(
    dist.Dirichlet(jnp.ones(3)),
    components=[background, stream, offtrack],
    tied_coordinates={"offtrack": {"pm1": "stream"}},
)
```

All components must have the same set of coordinate names, and unique
component names. The mixing probabilities are either a distribution on the
simplex (a fitted parameter named `"mixture-probs"`) or a fixed array.

### Tied coordinates

`tied_coordinates` makes one component use another component's distribution
for a coordinate: above, the off-track component uses exactly the stream's
proper-motion track (same distribution object, same parameters). The order in
which components are built follows from the ties; circular ties are an error.
Tied parameters appear only once in the numpyro model, under the component
they come from.

### Missing data

Not every star has every coordinate (for example, only some stars have a
radial velocity). A coordinate can then be **ragged**: its array has one
entry per star that has the measurement, and a full-length boolean mask
`data["<coord>_valid"]` marks which stars those are.

```python
data = {
    "phi1": phi1,               # every star
    "phi2": phi2,               # every star
    "rv": rv[has_rv],           # only stars with a radial velocity
    "rv_valid": has_rv,         # full-length mask
}
```

Stars without the coordinate get no term for it. Any conditioning array for
that coordinate (e.g. the `x` of its spline) must be aligned with the ragged
array, not the full sample. At least one coordinate must be present for every
star. A coordinate left out of `data` entirely is skipped.

### Measurement errors

Pass per-star Gaussian uncertainties as a second dict:

```python
model(data, err={"pm1": pm1_err, "pm2": pm2_err})
```

Instead of adding a latent "true" value per star, thalweg integrates the
error analytically: each density is convolved with $\mathcal{N}(0, \epsilon_n)$.
This is exact for the Normal and truncated-Normal families (see
{mod}`thalweg.distributions.convolved`), and the fitted widths stay intrinsic
(deconvolved) widths. Distributions that support this have a
`log_prob_convolved` method; plain `dist.Normal` and `dist.TruncatedNormal`
are handled too. Joint coordinates do not support errors.

## `CoordinateMapping`

Components store their per-coordinate dicts as
{class}`~thalweg.model.CoordinateMapping`, a `dict` subclass that JAX can
flatten even when string and tuple keys are mixed. You normally do not need
to use it directly.
