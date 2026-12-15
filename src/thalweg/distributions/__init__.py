"""Probability distributions for building thalweg model components.

Every distribution here is a numpyro-compatible distribution (or, for
`MagLimSelectionFunction`, a fixed helper object). Many are *conditional*:
their parameters are splines in another coordinate ``x`` (usually phi1), which
is set at construction and can be overridden in ``log_prob``/``sample``.
"""

from .convolved import *
from .concatenated import *
from .dirichlet_spline import *
from .flow import *
from .gmm import *
from .gmm_conditional import *
from .isochrone_cmd import *
from .linear_gradient import *
from .normal_spline import *
from .selection_function import *
from .spline_mixture import *
