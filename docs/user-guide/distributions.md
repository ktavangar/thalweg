# Distributions

All of these are in {mod}`thalweg.distributions` and behave like numpyro
distributions (`log_prob`, `sample`, `support`). Conditional distributions
take an `x` argument (usually $\phi_1$) and accept a new `x` in `log_prob`
and `sample`. The **err** column says whether the distribution supports the
analytic measurement-error convolution described in {doc}`concepts`.

Any numpyro distribution (`dist.Uniform`, `dist.Normal`,
`dist.TruncatedNormal`, ...) can also be used for a coordinate.

## Spline-conditional distributions

For tracks and widths that change along the stream.

| Distribution | Density | err |
| --- | --- | --- |
| {class}`~thalweg.distributions.NormalSpline` | Normal with spline loc and scale | yes |
| {class}`~thalweg.distributions.TruncatedNormalSpline` | the same, truncated to `[low, high]` | yes |
| {class}`~thalweg.distributions.Normal1DSplineMixture` | mixture of Normals, all parameters splines; weights fixed or splines | yes |
| {class}`~thalweg.distributions.TruncatedNormal1DSplineMixture` | the same, truncated | yes |
| {class}`~thalweg.distributions.DirichletSpline` | Dirichlet with spline concentrations | no |

`Normal1DSplineMixture` is useful for backgrounds that are not Gaussian (e.g.
a proper-motion distribution with a broad halo and a narrower disk
population). With `ordered_scales=True` (the default) the component widths
are built as increasing sums in quadrature, which stops components from
swapping places.

## Mixtures on fixed nodes

For densities with a lot of structure, such as the off-track component.

| Distribution | Density | err |
| --- | --- | --- |
| {class}`~thalweg.distributions.IndependentGMM` | D-dimensional mixture of axis-aligned truncated Normals | no |
| {class}`~thalweg.distributions.ScalarTruncatedNormalGMM` | vectorized 1D truncated-Normal mixture | no |
| {class}`~thalweg.distributions.TruncatedNormalGMMConditional` | 1D mixture weighted by a star's responsibilities under another `IndependentGMM` | yes |

A typical off-track component puts an `IndependentGMM` on a lattice of nodes
in `("phi1", "phi2")` with free weights, and gives each node its own proper
motion through `TruncatedNormalGMMConditional` (sharing the lattice with
`FromDist`). When the node positions and widths are fixed,
{class}`~thalweg.distributions.PrecomputedAnchors` caches the per-star node
densities so they are not recomputed at every step.

## Bounded backgrounds

Slowly varying densities on a fixed interval, typically the background in
$\phi_2$ across the stream's field.

| Distribution | Density | err |
| --- | --- | --- |
| {class}`~thalweg.distributions.LinearGradient1D` | linear density on `[low, high]`; `a = 0` is uniform | no |
| {class}`~thalweg.distributions.LinearGradientSpline` | the same, tilt is a spline in `x` | no |
| {class}`~thalweg.distributions.LinearGradientSplineWithGap` | the same, renormalized for a band removed from the data, and for circular masked regions | no |
| {class}`~thalweg.distributions.QuadraticGradientSplineWithGap` | adds a curvature term | no |

The "gap" versions are for fitting the background on data where the stream's
own footprint was cut out: the density is renormalized for the missing band
(`gap_renormalize=True`). Turn that off (`gap_renormalize=False`) when the
same parameters are evaluated on the full data, including the band.
`mask_circles` handles holes cut around, e.g., globular clusters and dwarf
galaxies.

## Photometry

| Distribution | Density | err |
| --- | --- | --- |
| {class}`~thalweg.distributions.IsochroneCMD` | single-population isochrone at a $\phi_1$-dependent distance, with color scatter and a luminosity function | no |
| {class}`~thalweg.distributions.FlowDensity` | a pretrained, frozen normalizing flow (see {doc}`flows`) | no |

`IsochroneCMD` is a physical model of the stream's color-magnitude
distribution. Its value is a pair of apparent magnitudes (e.g. `("g", "r")`
as a joint coordinate). It shifts a fixed isochrone track by a distance
modulus polynomial in $\phi_1$ plus a fitted offset (constant, or a spline
with {func}`~thalweg.distributions.dm_offset_curve`), scatters the color by
`color_scale`, and, given the track's initial masses, weights magnitudes by
the luminosity function of an IMF (Kroupa by default). It can be corrected
for survey incompleteness with a selection function, see
{doc}`selection-functions`.

The background CMD is usually a `FlowDensity` trained on off-stream stars.

## Utilities

- {class}`~thalweg.distributions.ConcatenatedDistributions` stacks
  independent distributions into one with a concatenated event.
- {mod}`thalweg.distributions.convolved` has the error-convolved log
  densities, and {func}`~thalweg.distributions.convolved_log_prob`, which
  picks the right one for a distribution.
- {mod}`thalweg.distributions.optim` wraps jaxopt's SciPy minimizers as
  numpyro optimizers (needs `jaxopt`).

## Writing a new distribution

A new distribution needs to subclass `numpyro.distributions.Distribution`
and implement `log_prob` and `support` (and `sample` if you want to sample
from the model). For a conditional distribution, follow the convention
above: take the conditioning array `x` in `__init__`, set
`batch_shape=x.shape`, and accept an optional `x` in `log_prob` and `sample`.
To support measurement errors, add `log_prob_convolved(value, err, x=None)`.
