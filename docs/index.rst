thalweg
=======

.. warning::

   **Under construction.** thalweg and this documentation are still being
   developed. Pages may be incomplete, and the API may change between
   versions without notice. To reproduce published results, install the
   version a paper used (see :doc:`getting-started/install`). For questions
   or problems, open an issue on
   `GitHub <https://github.com/ktavangar/thalweg/issues>`_.

**thalweg** builds probabilistic density models of stellar streams and fits
them to data with `JAX <https://docs.jax.dev>`_ and
`numpyro <https://num.pyro.ai>`_. A model is a mixture of components (for
example a background, a stream, and an "off-track" component for spurs and
other features away from the main track). Each component is a product of
distributions over the observed coordinates: sky position, proper motions,
radial velocity and photometry. Most of the distributions are conditional:
their parameters are smooth splines along the stream (in :math:`\phi_1`).

thalweg was previously called ``stream-membership`` (Tavangar & Price-Whelan
2025). The name comes from rivers: the thalweg is the line of lowest
elevation along a river bed, the path the water follows. Here it is the track
a stream's stars follow.

thalweg is most useful for:

#. creating a density model of a stellar stream;
#. obtaining posterior distributions of stream properties (track, width,
   density along the stream, in position, proper motion and photometry);
#. computing membership probabilities for individual stars;
#. finding and characterizing off-track or non-Gaussian features, such as
   spurs, kinks and gaps.

It is designed for characterizing known streams rather than discovering new
ones, and works best for streams with sky positions and proper motions (for
example from Gaia).

.. note::

   Off-track features (like the GD-1 spur) are particularly interesting
   because they are hard to make without an interaction with a massive
   perturber such as a dark matter subhalo, while over- and under-densities
   along the track have many possible causes. See
   `Bonaca & Price-Whelan (2024) <https://ui.adsabs.harvard.edu/abs/2024arXiv240519410B/abstract>`_
   for a review of streams as probes of the Milky Way and dark matter.

.. toctree::
   :maxdepth: 2
   :caption: Getting started

   getting-started/install
   getting-started/quickstart

.. toctree::
   :maxdepth: 2
   :caption: User guide

   user-guide/index

.. toctree::
   :maxdepth: 1
   :caption: Tutorials

   tutorials/index

.. toctree::
   :maxdepth: 2
   :caption: Reference

   api/index
   changelog
