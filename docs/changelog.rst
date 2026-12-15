Changelog
=========

Unreleased
----------

- Full API documentation: numpy-style docstrings for every public class and
  function, and this documentation site (user guide, quickstart, API
  reference, tutorial).

``aau-spur-paper``
------------------

The version used for the ATLAS-Aliqa Uma spur paper (git tag
``aau-spur-paper``, December 2026). The package was renamed from
``stream-membership`` to ``thalweg`` for this version, with
``stream_membership`` kept as an alias. It includes, among others:

- analytic convolution of (truncated) Normal densities with Gaussian
  measurement errors;
- ragged (missing) coordinates via ``<coord>_valid`` masks;
- ``IsochroneCMD`` with a luminosity function, distance-modulus offset
  splines and selection functions (``MagLimSelectionFunction``);
- ``FlowDensity`` for pretrained normalizing flows;
- ``LinearGradient1D`` and its spline and gap-renormalized versions;
- ``TruncatedNormalGMMConditional`` and ``PrecomputedAnchors`` for
  off-track lattices;
- spline mixtures with spline mixing weights (``mixing_vals``).

``stream-membership``
---------------------

Earlier versions, under the name ``stream-membership``, as used in Tavangar
& Price-Whelan (2025).
