# Selection functions

Survey catalogs are incomplete at faint magnitudes, and how faint they go
changes across the sky. A density that is fit directly to the observed stars
(like a background flow trained on off-stream data) already includes this
incompleteness. A *physical* model of the true population, like
{class}`~thalweg.distributions.IsochroneCMD`, does not, and has to be
multiplied by the probability $S$ that a star is observed:

$$
p_\mathrm{obs}(m, c \mid \phi_1, \phi_2) =
  \frac{p_\mathrm{true}(m, c \mid \phi_1)\, S(m, \phi_1, \phi_2)}{Z(\phi_1, \phi_2)},
\qquad
Z = \int p_\mathrm{true}(M)\, S(M + \mu(\phi_1), \phi_1, \phi_2)\, \mathrm{d}M,
$$

where $\mu(\phi_1)$ is the distance modulus. The normalization $Z$ depends on
the fitted distance, so it is recomputed during the fit (by quadrature on a
coarse grid in $\phi_1, \phi_2$, interpolated to each star).

## `MagLimSelectionFunction`

{class}`~thalweg.distributions.MagLimSelectionFunction` is a logistic
completeness curve around a limiting magnitude that varies across the sky,

$$
S(m, \phi_1, \phi_2) = \mathrm{sigmoid}\left(\frac{m_\mathrm{lim}(\phi_1, \phi_2) - m}{w}\right).
$$

$m_\mathrm{lim}$ is tabulated on a coarse grid of $(\phi_1, \phi_2)$ nodes and
interpolated bilinearly; the width $w$ is the same everywhere. Build it
once from the survey's depth maps or artificial-star tests:

```python
from thalweg.distributions import IsochroneCMD, MagLimSelectionFunction

selfn = MagLimSelectionFunction(
    phi1_nodes=phi1_nodes,       # increasing, degrees
    phi2_nodes=phi2_nodes,
    mlim_grid=mlim,              # shape (len(phi1_nodes), len(phi2_nodes))
    width=0.15,
    mag_min=16.0,
    mag_max=23.5,
)
```

and pass it to `IsochroneCMD` together with the stars' $\phi_2$:

```python
"cmd_coord": {
    ...,
    "selection_function": selfn,
    "phi2": data["phi2"],
}
```

## Custom selection functions

`IsochroneCMD` only needs an object with

- `log_S(mag, phi1, phi2)`, the log completeness, and
- `phi1_nodes` and `phi2_nodes`, which set the grid on which $Z$ is computed.

So any completeness model can be used, for example the product of two
catalogs' completeness when the sample is a crossmatch. If the object also
has `hard_min` and/or `hard_max` attributes (hard magnitude limits of the
sample) and a `log_S_smooth(mag, phi1, phi2)` method (the completeness
without those limits), the hard limits are integrated exactly in $Z$, so $Z$
stays smooth as the distance modulus changes.

Sampling from `IsochroneCMD` always draws from the true (pre-selection)
population; apply the selection yourself for mock catalogs.
