"""thalweg: probabilistic density models for stellar streams.

The main classes are `ModelComponent` (a density over several coordinates,
built from per-coordinate distributions) and `ComponentMixtureModel` (a
mixture of components, e.g. background + stream + off-track). The
distributions used to build components are in `thalweg.distributions`.
"""

from .model import *  # noqa: F403

VERSION = "v0.1"
