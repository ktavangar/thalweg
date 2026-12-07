"""Compatibility alias for the old package name.

stream-membership was renamed to ``thalweg``. ``import stream_membership`` (and any
``stream_membership.<submodule>``) returns the corresponding ``thalweg`` module, so code
written for the old name and fits pickled with it (which refer to classes such as
``stream_membership.model.ComponentMixtureModel``) still load. New code should import
``thalweg``.
"""
import importlib
import pkgutil
import sys

import thalweg

sys.modules[__name__] = thalweg
for _info in pkgutil.walk_packages(thalweg.__path__, "thalweg."):
    _mod = importlib.import_module(_info.name)
    sys.modules["stream_membership" + _info.name[len("thalweg"):]] = _mod
